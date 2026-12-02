"""G2 gripper contact geometry (``robocoliseum.contact_geometry``, default ``'off'``).

本模块位于 level-1（robot 层），仅保留纯机器人几何数据、标定常量与数学计算，
零导入 ``perception`` 或 ``runtime`` 层。

``'off'`` changes nothing (the ARX-only ``robot_contact_overlay`` stays in the G2
catalogue, never usable: it requires a measured ARX link6 pose). ``'registered'``
registers the G2 omnipicker contact geometry below so that ``robot_contact_overlay``,
``geometry_query`` ``gripper_relative`` and ``depth_query`` grasp/place candidates
work on G2, and ``robot_information`` states the registered geometry. It is a
model-visible condition. Every registered number and rule below is
stated in model-visible text (``robot_information`` ``contact_geometry``, the
``depth_query`` help ``contact_model`` and the tool definitions). Like
``motion_extensions.py``, this module is not part of ``actor_source.SOURCE_FILES``;
the published callers import it lazily and only when the switch is not ``'off'``.

Frame. Every length is in metres in the *gripper frame*: origin at the gripper
centre ``gripper_{l,r}_center_link`` = native flange ``arm_{l,r}_end_link`` +
``[0, 0, gripper_center_offset_m]`` in flange axes, axes equal to the flange axes
(the centre link has the flange orientation). +z is the approach axis (palm to
fingertips); the two fingers move along x (jaw closing axis); y runs across the
finger width. The jaw plane (the plane the fingers move in) is x-z.

Provenance (developer record; none of it enters model text):

- Centre offset 0.14845 m and orientation: a check in the running simulator (Fabric world
  poses of ``gripper_*_center_link`` in ``arm_*_end_link``: [0, 0, 0.148450] m,
  rotation <= 2e-5 deg, both arms, 421 observations).
  The value is ``robocoliseum.gripper_center_offset_m``.
- Jaw axis: the runtime robot USD of the G2 OmniPicker (read with pxr, no
  simulation): ``idx91_ee_r_joint`` /
  ``idx51_ee_l_joint`` and ``idx92``/``idx52`` centre joints compose to an identity
  rotation flange -> centre; the finger cranks ``idx81/idx41 *_outer_joint1`` and
  ``idx71/idx31 *_inner_joint1`` pivot at (-0.0195, 0, -0.08658) and
  (+0.0195, 0, -0.08658) in the gripper frame about an axis within 0.75 deg of -y,
  so the fingers move in the x-z plane, symmetrically about x = 0, on both arms.
- Closed pads (gripper command 0 rad): the USD authored rest pose (all finger joints
  0, the native closed state; the four-bar closes to 0.56 mm). Finger meshes
  (``gripper_r_{inner,outer}_link{3,4}`` visual meshes, which are also the PhysX
  colliders, voxelised at 0.25 mm) transformed into the gripper frame: the two
  finger faces touch (gap <= 1 mm) on x = 0 for z in [-0.0095, +0.0105]; the
  fingertip is the distal end of that patch. Finger widths along y over the patch:
  59.1 mm for the x<0 finger (``outer``), 21.1 mm for the x>0 finger (``inner``).
- Fully open (command -0.785 rad, measured q -0.7777 rad): native readback of all
  16 finger joint positions in the same simulator check (outer/inner joint1 +-0.7777,
  joint3 +-0.062, joint4 +-0.034, joint0 -+0.4455 rad) through the same USD chain and
  meshes (loop closure 0.033 mm): fingertips at (-0.0672, 0.0008, -0.0027) and
  (+0.0673, -0.0006, -0.0025). Open-jaw gap profile ``OPEN_GAP_PROFILE_M``: the
  inner-face gap between the two open fingers (x>0 finger min x minus x<0 finger
  max x) in 2 mm slices (z +- 1 mm) from z = -0.048 (the narrowest gap, 0.0820 m)
  to the open fingertip slice z = -0.002 (0.1340 m), from the same USD probe of the
  running simulator (not shipped; loop closure 0.033 mm, tips within 0.3 mm of the
  values above). Intermediate jaw angles are not modelled.
- Grasp-candidate opening rule: the owner places gripper_center ``grasp_depth_m``
  below the visible section top, so the section top is at gripper z =
  -grasp_depth_m and the object lies at z >= -grasp_depth_m. The open fingers
  beside it are the profile slices with z >= -grasp_depth_m - 0.001 (slice
  half-width); the default ``max_opening_m`` is the narrowest of those gaps, or the
  fingertip slice gap when the open fingertips end above the section top
  (grasp_depth_m < 0.001). The model may pass any ``max_opening_m`` up to the
  fingertip gap; each candidate reports the rule's ``open_jaw_gap_m``.
- Wrist-camera check (developer note): the gripper centre stays fixed in each wrist
  camera to 0.8 um over all recorded poses. That shows the FK pose and the camera
  extrinsics are mutually consistent; it does not test the 0.14845 m offset (any
  flange-fixed point stays fixed in a flange-mounted camera). Only the native
  readback measures the offset.
- The measured G2 gripper state ``q_rad`` is the inner joint1 angle (-0.785 open,
  0 closed; v2 recordings show -0.785 open and about -0.23 closed on a block).
"""
from __future__ import annotations

import math

import numpy as np

MODES = ("off", "registered")
OVERLAY_TOOL = "robot_contact_overlay"
CONTACT_MODEL_ID = "g2_omnipicker_contact_v1"

# 已注册的夹爪几何（夹爪坐标系，单位：米；数据来源见模块文档）
CLOSED_PAD_Z_M = (-0.0095, 0.0105)
FINGER_WIDTH_M = {"x_negative_finger": 0.0591, "x_positive_finger": 0.0211}
OPEN_MEASURED_Q_RAD = -0.7777
OPEN_FINGERTIPS_M = {"x_negative_finger": (-0.0672, 0.0008, -0.0027),
                     "x_positive_finger": (0.0673, -0.0006, -0.0025)}
# (z, gap) 米：全开状态下按 2 mm 切片（z +- OPEN_GAP_SLICE_HALF_M）测得的两指内侧间距
OPEN_GAP_SLICE_HALF_M = 0.001
OPEN_GAP_PROFILE_M = (
    (-0.048, 0.0820), (-0.046, 0.0825), (-0.044, 0.0841), (-0.042, 0.0893), (-0.040, 0.0968), (-0.038, 0.0928),
    (-0.036, 0.0943), (-0.034, 0.0973), (-0.032, 0.1008), (-0.030, 0.1031), (-0.028, 0.1052), (-0.026, 0.1066),
    (-0.024, 0.1079), (-0.022, 0.1087), (-0.020, 0.1093), (-0.018, 0.1099), (-0.016, 0.1106), (-0.014, 0.1148),
    (-0.012, 0.1176), (-0.010, 0.1205), (-0.008, 0.1238), (-0.006, 0.1284), (-0.004, 0.1316), (-0.002, 0.1340))
OPEN_TIP_GAP_M = OPEN_GAP_PROFILE_M[-1][1]
# 闭合参考点 contact_depth_m：从夹爪中心沿手掌方向（-z）的距离（米），对应 q=0 闭合指垫范围
CONTACT_REGIONS = {"gripper_center": 0.0, "closed_fingertip": -CLOSED_PAD_Z_M[1],
                   "closed_pad_proximal": -CLOSED_PAD_Z_M[0]}
MIN_CONTACT_DEPTH_M, MAX_CONTACT_DEPTH_M = -CLOSED_PAD_Z_M[1], -CLOSED_PAD_Z_M[0]
APPROACH_ARROW_M = 0.06
CANDIDATE_KINDS = frozenset({"grasp_candidates", "place_candidates"})
# G2 grasp_candidates max_opening_m：上限为全开指尖间距；默认值依赖 grasp_depth_m，因此不在 schema 中写固定默认值
MAX_OPENING_SCHEMA = dict(type="number", minimum=.005, maximum=OPEN_TIP_GAP_M)
# 姿态检查的四元数归一化容差（与 robot/model/geometry.py flange_relative 保持一致）
QUATERNION_NORM_TOLERANCE = 1e-3
MEASURED_POSE_KINDS = ("measurement", "forward_kinematics")


def open_jaw_gap_m(grasp_depth_m):
    """计算物体顶部位于 gripper_center 上方 ``grasp_depth_m`` 处时的最窄全开夹爪间距。"""
    beside = [gap for z, gap in OPEN_GAP_PROFILE_M if z >= -grasp_depth_m - OPEN_GAP_SLICE_HALF_M]
    return min(beside) if beside else OPEN_TIP_GAP_M


# ------------------------------------------------------------------ 开关配置

def _config(runtime):
    return getattr(runtime, "config", runtime)


def mode(runtime):
    """返回当前生效模式：非 RoboColiseum 或未配置时返回 'off'。"""
    config = _config(runtime)
    if getattr(getattr(config, "backend", None), "environment", None) != "robocoliseum":
        return "off"
    value = getattr(getattr(config, "robocoliseum", None), "contact_geometry", "off")
    return value if value in MODES else "off"


def registered(runtime):
    return mode(runtime) == "registered"


def center_offset_m(runtime):
    return float(_config(runtime).robocoliseum.gripper_center_offset_m)


def _fmt(value):
    return format(float(value), ".6g")


def model_record(offset_m):
    """返回模型可见的已注册几何记录（仅含物理含义与单位）。"""
    narrowest = min(OPEN_GAP_PROFILE_M, key=lambda row: row[1])
    return dict(
        gripper_center=f"flange (arm_{{l,r}}_end_link) + [0, 0, {_fmt(offset_m)}] m in flange axes, flange orientation; "
                       "equals robot_action tool_offset_local_m=[0, 0, %s]" % _fmt(offset_m),
        gripper_frame="origin gripper_center, flange axes: +z approach (palm to fingertips), x jaw closing axis "
                      "(the fingers move along +-x in the x-z jaw plane), y across the finger width",
        closed_pad_z_m=list(CLOSED_PAD_Z_M),
        closed_pads="at gripper q 0 rad (closed) the two finger pads touch on x=0 over closed_pad_z_m; the closed "
                    "fingertip is the distal end (+z)",
        finger_width_m=dict(FINGER_WIDTH_M),
        open_measured_q_rad=OPEN_MEASURED_Q_RAD,
        open_fingertips_m={key: list(value) for key, value in OPEN_FINGERTIPS_M.items()},
        open_gap_profile_m=[list(row) for row in OPEN_GAP_PROFILE_M],
        open_jaw=("at q open_measured_q_rad (fully open) the fingers swing outward and back: fingertips at "
                  "open_fingertips_m; open_gap_profile_m lists [z, gap] = the inner-face gap between the open "
                  f"fingers in 2 mm slices (z +-{_fmt(OPEN_GAP_SLICE_HALF_M)}), narrowest {_fmt(narrowest[1])} at z "
                  f"{_fmt(narrowest[0])}, {_fmt(OPEN_TIP_GAP_M)} at the fingertip slice"),
        grasp_candidate_opening=(
            "depth_query grasp_candidates puts gripper_center grasp_depth_m below the visible section; its default "
            "max_opening_m is open_jaw_gap_m = the narrowest open_gap_profile_m gap with z >= -grasp_depth_m-"
            f"{_fmt(OPEN_GAP_SLICE_HALF_M)} (the open fingers beside the object), or {_fmt(OPEN_TIP_GAP_M)} when none"),
        limitation="Static robot geometry at q 0 and at the fully open q only; between them the fingers lie on "
                   "neither reference. References do not certify contact, clearance, collision or retention.")


# ------------------------------------------------------------------ 运动学与姿态数学

def _rotation(quaternion_xyzw):
    from ...model.roboprobe_pose import quat_to_matrix
    q = np.asarray(quaternion_xyzw, dtype=float)
    return quat_to_matrix(np.r_[q[3], q[:3]])


def _quaternion_xyzw(rotation):
    """由合法旋转矩阵计算单位四元数 [x, y, z, w]（保证 w >= 0）。"""
    r = np.asarray(rotation, dtype=float)
    trace = float(np.trace(r))
    if trace > 0:
        s = math.sqrt(trace + 1.) * 2
        q = [(r[2, 1]-r[1, 2])/s, (r[0, 2]-r[2, 0])/s, (r[1, 0]-r[0, 1])/s, s/4]
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1. + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        q = [s/4, (r[0, 1]+r[1, 0])/s, (r[0, 2]+r[2, 0])/s, (r[2, 1]-r[1, 2])/s]
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1. + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        q = [(r[0, 1]+r[1, 0])/s, s/4, (r[1, 2]+r[2, 1])/s, (r[0, 2]-r[2, 0])/s]
    else:
        s = math.sqrt(1. + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        q = [(r[0, 2]+r[2, 0])/s, (r[1, 2]+r[2, 1])/s, s/4, (r[1, 0]-r[0, 1])/s]
    q = np.asarray(q) / np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


def measured_gripper(state, arm, frame_id, source_kinds=MEASURED_POSE_KINDS):
    """从允许读取的 G2 状态中提取 ``(flange_position, rotation, measured_q_rad)``，无效时返回 None。"""
    from .contract import TCP
    record = (state or {}).get("arms", {}).get(arm, {})
    pose = record.get("ee_pose", {})
    if (not isinstance(pose, dict) or pose.get("frame_id") != frame_id or pose.get("tcp_config_id") != TCP
            or pose.get("source_kind") not in source_kinds):
        return None
    try:
        position = np.asarray(pose["position_m"], dtype=float)
        quaternion = np.asarray(pose["quaternion_xyzw"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() \
            or not np.isfinite(quaternion).all() or abs(float(np.linalg.norm(quaternion)) - 1.) > QUATERNION_NORM_TOLERANCE:
        return None
    q = (record.get("gripper") or {}).get("q_rad")
    jaw = float(q[0]) if isinstance(q, list) and len(q) == 1 and type(q[0]) in (int, float) else None
    return position, _rotation(quaternion), jaw


def resolve_selection(selection):
    """解析单臂接触点选择 ``{contact_region, contact_depth_m}``，默认 gripper_center。"""
    if not isinstance(selection, dict) or set(selection) - {"contact_region", "contact_depth_m"}:
        raise ValueError("contact_overlay_invalid_contact_selection")
    if len(selection) > 1:
        raise ValueError("contact_region_and_contact_depth_m_are_mutually_exclusive")
    if "contact_region" in selection:
        region = selection["contact_region"]
        if not isinstance(region, str) or region not in CONTACT_REGIONS:
            raise ValueError("invalid_contact_region")
        return dict(contact_region=region, contact_depth_m=CONTACT_REGIONS[region])
    if "contact_depth_m" in selection:
        depth = selection["contact_depth_m"]
        if type(depth) not in (int, float) or not math.isfinite(depth):
            raise ValueError("invalid_contact_depth_m: requires a finite number")
        if not MIN_CONTACT_DEPTH_M <= depth <= MAX_CONTACT_DEPTH_M:
            raise ValueError("invalid_contact_depth_m: outside the closed-jaw finger-pad span")
        return dict(contact_region="custom", contact_depth_m=float(depth))
    return dict(contact_region="gripper_center", contact_depth_m=0.)


def g2_pose(center, yaw_deg, offset_m):
    """构造俯视 G2 姿态，使其夹爪轴（法兰 x）绕 base_link +z 指向 ``yaw_deg``。"""
    yaw = math.radians(yaw_deg)
    x = np.array([math.cos(yaw), math.sin(yaw), 0.])
    z = np.array([0., 0., -1.])
    rotation = np.column_stack((x, np.cross(z, x), z))
    center = np.asarray(center, dtype=float)
    return dict(grasp_position_m=center.tolist(), quaternion_xyzw=_quaternion_xyzw(rotation),
                tool_offset_local_m=[0., 0., float(offset_m)],
                flange_position_m=(center - offset_m * z).tolist(),
                jaw_axis_world=x.tolist(), approach_axis_world=z.tolist())
