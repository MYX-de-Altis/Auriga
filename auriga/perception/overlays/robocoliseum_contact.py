"""RoboColiseum G2 接触几何的 level-2 感知适配器（overlay 渲染与 depth 候选姿态模型）。

本模块位于 level-2（perception 层），只向下导入 ``robot`` 与同层 ``perception`` 模块，
不依赖 ``runtime`` 层。
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from ...robot.backends.robocoliseum.contact_geometry import (
    APPROACH_ARROW_M,
    CANDIDATE_KINDS,
    CLOSED_PAD_Z_M,
    CONTACT_REGIONS,
    MAX_OPENING_SCHEMA,
    OPEN_FINGERTIPS_M,
    OPEN_MEASURED_Q_RAD,
    _fmt,
    center_offset_m,
    g2_pose,
    measured_gripper,
    model_record,
    open_jaw_gap_m,
    resolve_selection,
)

# ------------------------------------------------------------------ overlay

COLORS = {"gripper_center": (30, 220, 250), "closed_fingertip": (240, 170, 30), "closed_pad_proximal": (90, 210, 70),
          "open_fingertip": (200, 200, 200), "selected": (255, 255, 255), "requested": (210, 60, 240)}
LABELS = {"gripper_center": "center", "closed_fingertip": "closed-jaw tip", "closed_pad_proximal": "closed-jaw pad base"}


def _synchronized(observation, frame, state):
    """校验同一正式采集：sim_step/step_domain 一致，或无物理步时 capture_id 一致。"""
    step, domain = observation.get("sim_step"), observation.get("step_domain")
    if step is not None:
        return bool(domain) and all(value.get("sim_step") == step and value.get("step_domain") == domain
                                    for value in (frame, state))
    capture = observation.get("capture_id")
    return capture is not None and all(value.get("capture_id") == capture for value in (frame, state))


def render_overlay(camera, image_bgr, *, offset_m, arms=("left", "right"), selections=None, targets=None):
    """返回已注册 G2 的 ``(new_bgr_image, metadata)``；输入保持不变。"""
    from .contact_overlay import _vector, draw_references
    from ...robot.model.geometry import array, transform
    if (not isinstance(arms, (tuple, list)) or not 1 <= len(arms) <= 2
            or any(not isinstance(arm, str) or arm not in ("left", "right") for arm in arms) or len(set(arms)) != len(arms)):
        raise ValueError("contact_overlay_requires_unique_left_right_arms")
    selections = {} if selections is None else selections
    targets = {} if targets is None else targets
    if any(not isinstance(value, dict) or set(value) - set(arms) for value in (selections, targets)):
        raise ValueError("contact_overlay_options_require_selected_arms")
    observation, frame, state = camera["observation"], camera["frame"], camera["state"]
    if observation.get("world_kind") != "observed":
        raise ValueError("contact_overlay_requires_observed_image")
    if not _synchronized(observation, frame, state):
        raise ValueError("contact_overlay_requires_synchronized_proprioception")
    if frame.get("pixel_transform", "identity") != "identity":
        raise ValueError("contact_overlay_requires_original_image_coordinates")
    width, height = camera["width"], camera["height"]
    if (type(width) is not int or type(height) is not int or width <= 0 or height <= 0
            or not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
            or image_bgr.shape != (height, width, 3)):
        raise ValueError("contact_overlay_original_rgb_size_mismatch")
    transform(camera["T"])
    intrinsic = array(camera["K"], (3, 3))
    if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0 or not np.allclose(intrinsic[2], [0, 0, 1]):
        raise ValueError("contact_overlay_invalid_intrinsics")
    reference_frame = camera["reference_frame_id"]
    output = image_bgr.copy()
    points, lines, result_arms = [], [], {}

    def add(arm, name, position, source, color, label=None, marker="circle"):
        points.append(dict(arm=arm, reference=name, position_m=np.asarray(position, dtype=float).tolist(),
                           source_kind=source, label=label, marker=marker, color_bgr=color))
        return len(points) - 1

    measured = "derived_from_measured_flange_pose"
    closed_jaw = "measured_flange_pose_with_closed_jaw_geometry"
    for arm in arms:
        spec = resolve_selection(selections.get(arm, {}))
        gripper = measured_gripper(state, arm, reference_frame)
        if gripper is None:
            raise ValueError("contact_overlay_requires_measured_g2_flange_pose:" + arm)
        flange, rotation, jaw = gripper
        approach, jaw_axis = rotation[:, 2], rotation[:, 0]
        center = flange + offset_m * approach
        prefix = "L" if arm == "left" else "R"
        references = {}
        for region, depth in CONTACT_REGIONS.items():
            position = center - depth * approach
            source = measured if region == "gripper_center" else closed_jaw
            index = add(arm, region, position, source, COLORS[region], f"{prefix} {LABELS[region]}")
            references[region] = dict(contact_depth_m=depth, position_m=position.tolist(), point_index=index,
                                      source_kind=source)
        tips = {}
        for finger, local in OPEN_FINGERTIPS_M.items():
            position = center + rotation @ np.asarray(local)
            tips[finger] = add(arm, "open_fingertip_" + finger, position, "registered_open_jaw_geometry",
                               COLORS["open_fingertip"])
        lines.append(dict(arm=arm, kind="jaw_axis_open_fingertips", start=tips["x_negative_finger"],
                          end=tips["x_positive_finger"], source_kind="registered_open_jaw_geometry",
                          color_bgr=COLORS["open_fingertip"]))
        selected = center - spec["contact_depth_m"] * approach
        selected_source = measured if spec["contact_depth_m"] == 0. else closed_jaw
        current_index = add(arm, "selected", selected, selected_source, COLORS["selected"],
                            f'{prefix} selected ({spec["contact_region"]})', "ring")
        current_end = add(arm, "actual_approach_end", selected + APPROACH_ARROW_M * approach, measured, COLORS["selected"])
        lines.append(dict(arm=arm, kind="actual_approach", start=current_index, end=current_end,
                          source_kind=measured, color_bgr=COLORS["selected"]))
        entry = dict(selected_contact=spec, measured_flange_position_m=flange.tolist(),
                     gripper_center_position_m=center.tolist(), measured_jaw_q_rad=jaw,
                     jaw_references_q_rad=dict(closed=0., fully_open=OPEN_MEASURED_Q_RAD),
                     actual_references=references, actual_selected_position_m=selected.tolist(),
                     actual_selected_point_index=current_index, actual_approach_axis_world=approach.tolist(),
                     jaw_axis_world=jaw_axis.tolist(),
                     open_fingertip_point_indices=[tips["x_negative_finger"], tips["x_positive_finger"]])
        if arm in targets:
            target = targets[arm]
            if (not isinstance(target, dict) or "position_m" not in target
                    or set(target) - {"position_m", "approach_axis_world"}):
                raise ValueError("contact_overlay_invalid_requested_target")
            wanted = _vector(target["position_m"], 3, "requested_position")
            target_index = add(arm, "requested_selected", wanted, "caller_request", COLORS["requested"],
                               f"{prefix} REQUESTED selected", "cross")
            entry.update(requested_selected_position_m=wanted.tolist(), requested_point_index=target_index,
                         selected_position_error_m=float(np.linalg.norm(selected - wanted)),
                         target_semantics="caller requested selected reference; not a measured object or arrival claim")
            if "approach_axis_world" in target:
                wanted_axis = _vector(target["approach_axis_world"], 3, "requested_approach")
                norm = float(np.linalg.norm(wanted_axis))
                if norm <= 1e-9:
                    raise ValueError("contact_overlay_requested_approach_must_be_nonzero")
                wanted_axis = wanted_axis / norm
                target_end = add(arm, "requested_approach_end", wanted + APPROACH_ARROW_M * wanted_axis,
                                 "caller_request", COLORS["requested"])
                lines.append(dict(arm=arm, kind="requested_approach", start=target_index, end=target_end,
                                  source_kind="caller_request", color_bgr=COLORS["requested"]))
                entry["requested_approach_axis_world"] = wanted_axis.tolist()
        result_arms[arm] = entry
    draw_references(camera, output, points, lines, {arm: result_arms[arm]["actual_selected_point_index"] for arm in arms})
    metadata = dict(world_kind="observed", observation_id=observation["observation_id"],
        camera_id=frame["camera_id"], frame_id=reference_frame, image_frame_id=frame.get("frame_id"),
        sim_step=observation.get("sim_step"), step_domain=observation.get("step_domain"),
        original_rgb_ref=deepcopy(frame.get("rgb_ref")), width=width, height=height,
        original_image_coordinates=True, image_resized=False,
        source_kind="derived_from_permitted_measured_robot_pose_registered_g2_geometry_and_disclosed_camera_calibration",
        camera_pose_source=camera.get("pose_source"), arms=result_arms, points=points, arrows=lines, approach_arrow_length_m=APPROACH_ARROW_M,
        physics_advanced=False, executed_native_steps=0, executed_control_steps=0,
        semantics="gripper_center and the jaw/approach axes use the same-capture measured flange pose (formal FK "
                  "of measured joints); closed-jaw references are where the pads are at q 0 and open-fingertip "
                  "points where the tips are at the fully open q, so at any other measured_jaw_q_rad the fingers lie "
                  "on neither; requested labels use only caller inputs",
        limitation="Projection does not infer objects, certify contact/retention/free space, or resolve visual "
                   "occlusion. In-image means camera frustum only.")
    return output, metadata


# --------------------------------------------------------- depth_query 适配钩子

def depth_help(kind, result, runtime):
    """已注册 G2 的 depth_query help/skill_help（DepthRuntime.query 钩子）。"""
    if kind == "skill_help":
        return dict(result, status="unsupported", enabled=False,
                    reason="depth_skills_use_arx_motion_tools_unavailable_on_g2")
    queries = dict(result.get("queries", {}))
    queries.update(
        grasp_candidates=("region fields (observation_id, camera_id, roi or target_id), optional count 1..3, "
                          "max_opening_m (default open_jaw_gap_m at grasp_depth_m, see contact_model), clearance_m, "
                          "grasp_depth_m, approach_height_m; returns top-down G2 gripper_center poses"),
        place_candidates=("region fields, held_dimensions_m, grasp_offset_m (object centre to gripper_center), "
                          "optional yaw_deg (jaw axis), count, margin_m, support_gap_m; returns top-down G2 poses"))
    unsupported = {key: value for key, value in dict(result.get("unsupported_queries", {})).items()
                   if key not in CANDIDATE_KINDS}
    unsupported["skill_help"] = "depth_skills_use_arx_motion_tools_unavailable_on_g2"
    return dict(result, queries=queries, unsupported_queries=unsupported,
                contact_model=model_record(center_offset_m(runtime)),
                limits=("Visible geometry only; no raw point clouds, contact or task truth. Candidate poses are top-down "
                        "hypotheses from the registered G2 gripper geometry for the queried observation."))


def contact_model(runtime):
    """已注册 G2 的接触模型（DepthRuntime._engine_for_scene 钩子）。"""
    return G2ContactModel(center_offset_m(runtime))


class G2ContactModel:
    """面向 G2 观测的 ``DepthGeometryTools.contact_model``。

    请求校验、截面搜索、支撑面搜索、缓存与结果结构仍由 ``DepthGeometryTools`` 负责；
    本模型仅判定适用观测、提供 G2 ``max_opening_m`` 约束与默认值，并为候选点填充 G2 姿态。
    """

    def __init__(self, offset_m):
        self.offset_m = float(offset_m)

    @staticmethod
    def supports(camera):
        from ...robot.backends.robocoliseum.contract import FRAME, ROBOT, TCP
        return (camera["observation"].get("robot_model_id") == ROBOT and camera["reference_frame_id"] == FRAME
                and camera["state"].get("tcp_config_id") == TCP)

    @staticmethod
    def parameter(request, name):
        from ..depth import depth_geometry as owner
        if name != "max_opening_m":
            return owner._parameter(request, name)
        return owner._number(request[name], name, MAX_OPENING_SCHEMA["minimum"], MAX_OPENING_SCHEMA["maximum"])

    def grasp(self, request, region, owner_grasp):
        from ..depth import depth_geometry as owner
        gap = open_jaw_gap_m(owner._parameter(request, "grasp_depth_m"))
        requested = "max_opening_m" in request
        opening = self.parameter(request, "max_opening_m") if requested else gap
        value = owner_grasp(request, region, opening=opening)
        value["candidates"] = [_g2_grasp(candidate, self.offset_m) for candidate in value["candidates"]]
        value.update(max_opening_m=opening, max_opening_source="request" if requested else "open_jaw_gap_m",
                     open_jaw_gap_m=gap)
        value["assumptions"].append(
            "gripper_center is placed grasp_depth_m below the visible section; open_jaw_gap_m is the narrowest "
            "fully open finger gap beside it (registered open-gap profile). The closed pads span "
            f"{_fmt(CLOSED_PAD_Z_M[0])}..+{_fmt(CLOSED_PAD_Z_M[1])} m along the approach axis about gripper_center.")
        value["pose_convention"] = POSE_CONVENTION
        return value

    def place(self, value):
        value["candidates"] = [_g2_place(candidate, self.offset_m) for candidate in value["candidates"]]
        value["pose_convention"] = POSE_CONVENTION
        return value


POSE_CONVENTION = (
    "grasp_position_m is gripper_center in base_link metres; quaternion_xyzw is the top-down native flange "
    "orientation (approach +z points down, jaw axis flange x along jaw_axis_world); flange_position_m = "
    "grasp_position_m - R*tool_offset_local_m. robot_action accepts grasp_position_m with tool_offset_local_m, "
    "or the flange position_m. Rotating 180 deg about the approach axis gives the same jaw line.")


def _g2_grasp(candidate, offset_m):
    yaw = candidate["angles_deg"][2]
    pose = g2_pose(candidate["grasp_position_m"], yaw, offset_m)
    approach = np.asarray(candidate["approach_position_m"], dtype=float)
    return dict(**pose, approach_position_m=approach.tolist(),
                approach_flange_position_m=(approach + [0., 0., offset_m]).tolist(),
                jaw_yaw_deg=yaw, observed_width_m=candidate["observed_width_m"],
                opening_margin_m=candidate["opening_margin_m"])


def _g2_place(candidate, offset_m):
    yaw = candidate["angles_deg"][2]
    pose = g2_pose(candidate["grasp_position_m"], yaw, offset_m)
    return dict(**pose, object_center_m=candidate["object_center_m"], jaw_yaw_deg=yaw,
                support_gap_m=candidate["support_gap_m"], footprint_margin_m=candidate["footprint_margin_m"])
