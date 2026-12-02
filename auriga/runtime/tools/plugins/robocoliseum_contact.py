"""RoboColiseum G2 接触几何的 level-4 工具插件（目录文案改写、overlay 处理、robot_information 与 gripper_relative）。

本模块位于 level-4（runtime 层），只向下导入 ``robot``、``perception``、``core`` 与同层 ``runtime`` 模块。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np

from ....core.contracts import canonical
from ....core.tool_output import ToolResponse
from ....robot.backends.robocoliseum.contact_geometry import (
    MAX_CONTACT_DEPTH_M,
    MAX_OPENING_SCHEMA,
    MIN_CONTACT_DEPTH_M,
    OPEN_TIP_GAP_M,
    OVERLAY_TOOL,
    _fmt,
    center_offset_m,
    measured_gripper,
    mode,
    model_record,
    open_jaw_gap_m,
    registered,
)
from ..definitions import _with_input_guide

# ----------------------------------------------------------- 目录与工具定义钩子

OVERLAY_DESCRIPTION = (
    "Draw the G2 gripper contact references from the measured robot pose on a saved calibrated RGB image, without "
    "moving or advancing time. Per arm: gripper_center (flange + [0, 0, {offset}] m in flange axes, the robot_action "
    "TCP), the closed-jaw fingertip and pad base (where the pads are at gripper q 0, not at the current q) along the "
    "approach axis, the selected reference with a 0.06 m approach arrow (+z), and the fully-open fingertips (where "
    "they are at the open q) joined by the jaw axis (x); the reply states the measured jaw q. Optional "
    "selections maps arms to contact_region OR contact_depth_m; optional targets maps arms to a requested "
    "selected-reference position_m and approach_axis_world. Labels separate measured and requested positions. Robot "
    "geometry only: no object, contact, clearance or occlusion inference. Uses original image coordinates; useful to "
    "check a grasp target, yaw or approach against the image.")
OVERLAY_FIELDS = {
    "observation_id": "Saved observation ID whose RGB image and robot state are drawn (same capture).",
    "camera_id": "Calibrated camera of that observation: head, hand_left or hand_right.",
    "arms": "Optional unique left/right arms to draw; default both. selections/targets may name only these arms.",
    "selections": ("Optional arm-to-selection map. Each arm chooses contact_region=gripper_center (default), "
                   "closed_fingertip (closed-jaw pad distal end, {tip} m beyond the centre along +z) or "
                   "closed_pad_proximal ({prox} m behind it) OR contact_depth_m={lo}..{hi} metres from gripper_center "
                   "toward the palm (-z) on the closed-jaw pad span; never both."),
    "targets": ("Optional arm-to-requested-target map. Each target requires position_m=[x,y,z] in base_link metres of "
                "the selected reference (not the flange); optional approach_axis_world=[x,y,z] is a nonzero base_link "
                "direction. A target is caller input, never a measured object position."),
}


def overlay_definition(definition, offset_m):
    """生成已注册 G2 的 robot_contact_overlay 工具定义（保持输入形状与输出契约）。"""
    item = deepcopy(definition)
    item["description"] = OVERLAY_DESCRIPTION.format(offset=_fmt(offset_m))
    fields = {key: text.format(tip=_fmt(-MIN_CONTACT_DEPTH_M), prox=_fmt(MAX_CONTACT_DEPTH_M),
                               lo=_fmt(MIN_CONTACT_DEPTH_M), hi=_fmt(MAX_CONTACT_DEPTH_M))
              for key, text in OVERLAY_FIELDS.items()}
    schema = item["inputSchema"]
    for key, text in fields.items():
        schema["properties"][key]["description"] = text
    schema["examples"] = [dict(observation_id="obs_1", camera_id="head", arms=["left"],
                               selections=dict(left=dict(contact_region="closed_fingertip")))]
    item["description"] += (" Examples (replace IDs/pixels with actual saved evidence): "
                            + " ; ".join(canonical(example) for example in schema["examples"]))
    return _with_input_guide(item)


# 针对已注册 G2 的共享 depth_query 文案句子级改写（与 runtime/tools/definitions.py 对应）。
_DEPTH_TEXT = (
    ("Grasp/place candidates and the fixed skill_help catalogue require registered ARX contact geometry; G2 returns "
     "unsupported for those operations.",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
    ("Grasp/place candidates and skill_help require registered ARX contact geometry.",
     "Grasp/place candidates use the registered G2 gripper geometry; skill_help returns unsupported on G2."),
)
G2_YAW = ("place_candidates only: optional jaw-axis yaw -180..180 degrees about base_link +z, default 0 (jaw axis along "
          "base_link +x); it also rotates the held_dimensions_m footprint box. Returned poses are top-down G2 flange "
          "orientations.")
G2_MAX_OPENING = ("grasp_candidates only: optional widest observed section width in metres plus 2*clearance_m "
                  "that a candidate may have, 0.005..{max} (the open G2 fingertip gap). Default: open_jaw_gap_m, the "
                  "narrowest gap between the fully open fingers beside the object, i.e. over the open-gap slices at "
                  "z >= -grasp_depth_m-0.001 in the gripper frame (the fingertip gap {max} if none); {d10} at the "
                  "default grasp_depth_m 0.01, {d40} at 0.04. Profile: depth_query help contact_model. Not a grasp "
                  "verification.")

# 生成字段说明前的分隔标记（与 runtime/tools/definitions._with_input_guide 一致）
GUIDE_MARKER = "\nInput field guide (use only fields applicable to the selected mode/kind):\n"


def _rewrite(text, table):
    for old, new in table:
        text = text.replace(old, new)
    return text


def depth_definition(definition):
    """生成已注册 G2 的 depth_query 工具定义（改写候选文案与 G2 夹爪开口范围）。"""
    item = deepcopy(definition)
    head, marker, _ = item["description"].partition(GUIDE_MARKER)
    item["description"] = _rewrite(head, _DEPTH_TEXT)
    request = item["inputSchema"]["properties"]["request"]
    if "description" in request:
        request["description"] = _rewrite(request["description"], _DEPTH_TEXT)
    for branch in request.get("oneOf", []):
        properties = branch.get("properties", {})
        kind = properties.get("kind", {})
        if "description" in kind:
            kind["description"] = _rewrite(kind["description"], _DEPTH_TEXT)
        if kind.get("const") == "grasp_candidates" and "max_opening_m" in properties:
            properties["max_opening_m"] = dict(MAX_OPENING_SCHEMA, description=G2_MAX_OPENING.format(
                max=_fmt(OPEN_TIP_GAP_M), d10=_fmt(open_jaw_gap_m(.01)), d40=_fmt(open_jaw_gap_m(.04))))
        if kind.get("const") == "place_candidates" and "yaw_deg" in properties:
            properties["yaw_deg"] = dict(properties["yaw_deg"], description=G2_YAW)
    return _with_input_guide(item) if marker else item


# 针对已注册 G2 的 robot_information 文案句子级改写
_INFORMATION_TEXT = (
    ("Gripper/scoop contact geometry is not calibrated.",
     "The G2 gripper contact geometry is registered (contact_geometry); scoop contact geometry is not calibrated."),
    ("This IK-only URDF does not provide calibrated gripper/scoop contact offsets or task-object collision geometry.",
     "This IK-only URDF does not provide gripper/scoop contact offsets or task-object collision geometry; the "
     "registered G2 gripper geometry is returned as contact_geometry in default and all."),
)


def robot_information_result(runtime, section, result):
    """已注册 G2 的 robot_information 回执改写（Harness.robot_information 钩子）。"""
    if not registered(runtime) or not isinstance(result, dict) or not result.get("available"):
        return result
    result = dict(result)
    if isinstance(result.get("geometry_scope"), str):
        result["geometry_scope"] = _rewrite(result["geometry_scope"], _INFORMATION_TEXT)
    if section in ("default", "all"):
        result["contact_geometry"] = model_record(center_offset_m(runtime))
    return result


def adjust_specs(specs, runtime):
    """builtins 钩子（开关非 'off' 时）：原地改写本开关负责的 G2 工具目录项。"""
    if mode(runtime) != "registered":
        return specs
    offset = center_offset_m(runtime)
    result = []
    for spec in specs:
        name = spec.definition["name"]
        if name == OVERLAY_TOOL:
            spec = replace(spec, definition=overlay_definition(spec.definition, offset), handler=_overlay_handler(runtime))
        elif name == "depth_query":
            spec = replace(spec, definition=depth_definition(spec.definition))
        elif name == "robot_information":
            spec = replace(spec, definition=dict(spec.definition, description=_rewrite(
                spec.definition["description"], _INFORMATION_TEXT)))
        result.append(spec)
    return result


def _overlay_handler(runtime):
    def invoke(context, arguments, correlation):
        from ....perception.overlays.robocoliseum_contact import render_overlay
        from ...actions.inspection import contact_overlay
        offset = center_offset_m(runtime)

        def renderer(camera, image, **options):
            return render_overlay(camera, image, offset_m=offset, **options)
        content = contact_overlay(runtime, arguments, correlation, structured=True, renderer=renderer)
        return ToolResponse(content, data=deepcopy(content[0].value), data_projection="contact_overlay")
    return invoke


# ------------------------------------------------------ geometry_query 钩子

def _round(vector):
    return [round(float(x), 5) for x in vector]


def attach_gripper_relative(runtime, request, result):
    """在每个 ``flange_relative`` 条目旁补充 ``gripper_relative``（geometry_query 钩子）。

    保持 ``robot/model/geometry.py`` 零改动（其 sha256 作为 ``implementation_digest``）。
    """
    if not registered(runtime):
        return result
    if request.get("kind") == "help":
        if isinstance(result.get("relative_coordinates"), str):
            result = dict(result, relative_coordinates=(
                "G2 results add gripper_relative from the registered gripper geometry: grasp_position_m is gripper_center "
                f"(flange + [0, 0, {_fmt(center_offset_m(runtime))}] m in flange axes), jaw_midplane_normal the jaw "
                "closing axis (flange x), approach_axis flange +z, point_in_gripper_frame_m the point in the gripper "
                "frame (flange axes at gripper_center). flange_relative keeps the native flange: flange_position_m and "
                "point_minus_flange_reference_m in the calibrated reference frame, point_in_flange_frame_m in flange axes. "
                "All are metres. The references do not certify contact or clearance."))
        return result
    value = result.get("value")
    if not isinstance(value, dict) or not isinstance(value.get("flange_relative"), dict) or "gripper_relative" in value:
        return result
    ids = request.get("observation_ids") or [request.get("observation_id")]
    try:
        camera = runtime.geometry.camera(runtime.identity, ids[0], request["camera_id"])
    except (KeyError, TypeError, ValueError, IndexError):
        return result
    offset = center_offset_m(runtime)
    relative, flanges = {}, dict(value["flange_relative"])
    for arm, entry in value["flange_relative"].items():
        # 接受与 robot/model/geometry.py flange_relative 相同的姿态来源类型
        gripper = measured_gripper(camera["state"], arm, result.get("frame_id"),
                                   ("measurement", "forward_kinematics", "estimate"))
        if gripper is None or entry.get("flange_position_m") is None:
            continue
        flange, rotation, _ = gripper
        if not np.allclose(flange, entry["flange_position_m"], atol=1e-9):
            continue
        center = flange + offset * rotation[:, 2]
        item = dict(grasp_position_m=_round(center), jaw_midplane_normal=_round(rotation[:, 0]),
                    approach_axis=_round(rotation[:, 2]))
        delta = entry.get("point_minus_flange_reference_m")
        if delta is not None:
            point = flange + np.asarray(delta, dtype=float)
            world = point - center
            item.update(point_minus_grasp_world_m=_round(world), point_in_gripper_frame_m=_round(rotation.T @ world),
                        distance_from_grasp_m=round(float(np.linalg.norm(world)), 5))
        relative[arm] = item
        if "contact_geometry" in entry:
            flanges[arm] = dict(entry, contact_geometry="registered_see_gripper_relative")
    if not relative:
        return result
    value = dict(value, flange_relative=flanges, gripper_relative=relative)
    return dict(result, value=value)
