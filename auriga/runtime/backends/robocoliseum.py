"""RoboColiseum 环境运行期适配器（工具目录贡献、接触几何、派发记账、合规与提示契约）。"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from .base import (
    ActorContext,
    ContactGeometryHooks,
    ContinuationPolicy,
    EnvironmentAdapter,
    G2_CONTINUATION,
    ToolContribution,
)


def _contact_model(runtime):
    from ...perception.overlays import robocoliseum_contact as cg_perception
    return cg_perception.contact_model(runtime)


def _depth_help(kind, result, runtime):
    from ...perception.overlays import robocoliseum_contact as cg_perception
    return cg_perception.depth_help(kind, result, runtime)


def _robot_information_result(runtime, section, result):
    from ..tools.plugins import robocoliseum_contact as cg_runtime
    return cg_runtime.robot_information_result(runtime, section, result)


def _attach_gripper_relative(runtime, request, result):
    from ..tools.plugins import robocoliseum_contact as cg_runtime
    return cg_runtime.attach_gripper_relative(runtime, request, result)


_G2_CONTACT_HOOKS = ContactGeometryHooks(
    contact_model=_contact_model,
    depth_help=_depth_help,
    robot_information_result=_robot_information_result,
    attach_gripper_relative=_attach_gripper_relative,
)

_OBSERVATION_CONTRACT = (
    "Formal RGB and robot proprioception are available. Depth and camera calibration "
    "are usable only where supplied in the same formal observation; missing fields remain unavailable. "
    "Metric queries return the calibrated reference frame, normally base_link, in metres. "
    "Neither segmentation nor depth provides hidden object state, contact truth or task scores."
)


class RoboColiseumAdapter(EnvironmentAdapter):
    """RoboColiseum 环境的运行期适配实现。"""

    environment = "robocoliseum"

    @staticmethod
    def _modify_definition(name: str, definition: dict, config) -> dict:
        if name == "robot_wait":
            from ...robot.backends.robocoliseum.wait_contract import wait_definition
            definition = wait_definition(config)
        if name == "robot_information":
            definition = deepcopy(definition)
            definition["inputSchema"]["properties"]["section"]["enum"] = [
                "default", "kinematics", "control", "all", "calibration",
            ]
            definition["inputSchema"]["properties"].pop("resource_id", None)
            definition["inputSchema"]["examples"] = [{}, {"section": "calibration"}, {"section": "kinematics"}]
            definition["description"] = (
                "Read G2 robot-only kinematics and native command conventions without moving. "
                "default supplies the IK URDF and interface conventions; kinematics supplies its parsed joint tree; "
                "control supplies units and solver objective; all repeats the full reference. calibration reads the latest "
                "formal camera calibration, preserving unavailable cameras. This IK-only URDF does not provide calibrated "
                "gripper/scoop contact offsets or task-object collision geometry. Omit robot_id for the current robot."
            )
        return definition

    @staticmethod
    def _extra_specs(runtime, config) -> tuple:
        from ..tools.plugins.segmented_surface import make_tool
        specs = [make_tool(runtime)]
        rc = getattr(config, "robocoliseum", None)
        if getattr(rc, "chassis_control", False):
            from ..actions.robocoliseum_base_move import make_tool as make_base_move_tool
            specs.append(make_base_move_tool(runtime))
        return tuple(specs)

    @staticmethod
    def _postprocess_specs(specs: list, runtime, config) -> list:
        rc = getattr(config, "robocoliseum", None)
        if getattr(rc, "contact_geometry", "off") != "off":
            from ..tools.plugins.robocoliseum_contact import adjust_specs
            return adjust_specs(specs, runtime)
        return specs

    def contribute_tools(self, runtime, config) -> ToolContribution:
        from ..actions.robocoliseum import make_tool
        return ToolContribution(
            in_place_replacements=(make_tool(runtime),),
            extra_specs=self._extra_specs(runtime, config),
            definition_modifier=self._modify_definition,
            spec_postprocessor=self._postprocess_specs,
        )

    def contact_geometry_hooks(self, runtime, config) -> ContactGeometryHooks | None:
        if getattr(getattr(config, "robocoliseum", None), "contact_geometry", "off") == "registered":
            return _G2_CONTACT_HOOKS
        return None

    def program_default_timeout(self, name: str, config) -> float | None:
        rc = getattr(config, "robocoliseum", None)
        if name == "robot_action" and getattr(rc, "default_timeout_policy", "fixed") == "rows":
            return min(300., rc.action_timeout_s)
        return None

    def after_execute(self, harness, result: dict, correlation: dict | None) -> None:
        rc = getattr(harness.config, "robocoliseum", None)
        if not getattr(rc, "dispatch_accounting", False):
            return
        reader = getattr(harness.robot, "dispatch_counters", None)
        counters = reader() if callable(reader) else None
        if counters is not None:
            harness.store.event(
                "dispatch.counters",
                dict(
                    counters,
                    action_id=(result.get("request") or {}).get("action_id"),
                    native_steps_used=harness.native_action_count if harness.native_budget_known else None,
                ),
                correlation or {},
            )

    def bind_robot(self, robot, harness) -> None:
        robot.on_episode_end = harness._native_progress

    def continuation_policy(self, config) -> ContinuationPolicy:
        return ContinuationPolicy(G2_CONTINUATION, home_reminder=False)

    def validate_launch(self, config, *, resume: bool, replay: bool) -> dict:
        if getattr(config.robocoliseum, "submission_compliance", False) and not (resume or replay):
            memory_root = Path(config.features.grasp_memory_dir).expanduser()
            if memory_root.is_dir() and any(memory_root.iterdir()):
                raise ValueError(
                    "submission_compliance_requires_fresh_grasp_memory: pass an empty per-episode --grasp-memory-dir"
                )
        from ...core.submission_host_guard import launch_record as submission_file_access
        return {"submission_file_access": None if replay else submission_file_access(config)}

    def validate_archived_notes(self, config, archived_task_notes, *, resume: bool) -> None:
        if resume and getattr(config.robocoliseum, "submission_compliance", False):
            from ...core.submission_compliance import archived_notes_violations
            names = archived_notes_violations(archived_task_notes)
            if names:
                raise ValueError("submission_compliance_forbids:" + ",".join(names))

    def task_rules(self, task: str, config, *, benchmark: bool, facts=None, default_loader=None):
        return None, None

    def task_text(self, robot, config, rules_text: str | None) -> tuple[str | None, dict]:
        rc = config.robocoliseum
        records, parts = {}, []
        if rc.forward_segments:
            reader = getattr(robot, "public_task_segments", None)
            segments = reader() if callable(reader) else None
            records["public_task_segments"] = dict(
                segments=segments,
                delivered=bool(segments),
                source="genie36_params_segments",
            )
            if segments:
                parts.append(
                    "Step descriptions sent by the simulator with this task (public authored text, in order; "
                    "they describe the intended steps, not the scoring rules, and may leave out checked details):\n"
                    + "\n".join(f"{index}. {text}" for index, text in enumerate(segments, 1))
                )
        if parts:
            rules_text = "\n".join(([rules_text] if rules_text else []) + parts)
        return rules_text, records

    def build_actor_context(self, harness, config, *, observation_profile: str, handoff: dict,
                            rules_text: str | None) -> ActorContext:
        from ..actions.robocoliseum import PROGRAM_RUN_LIBRARIES_NOTE, instructions as g2_instructions

        rc = config.robocoliseum
        execution_contract = g2_instructions()
        if rc.chunk_dispatch:
            from ...robot.backends.robocoliseum.dispatch_budget import instructions as dispatch_instructions
            execution_contract += "\n" + dispatch_instructions(
                rc.keepalive_hold_s if rc.keepalive_notice else 0.,
                rc.keepalive_notice_version,
            )
            if rc.inference_physics_note:
                from ...robot.backends.robocoliseum.dispatch_budget import physics_note
                execution_contract += " " + physics_note()
        elif rc.inference_physics_note:
            from ...robot.backends.robocoliseum.dispatch_budget import physics_note
            execution_contract += "\n" + physics_note()
        if rc.s2_manipulation_guidance:
            from ...robot.backends.robocoliseum.s2_guidance import instructions as s2_guidance_instructions
            execution_contract += "\n" + s2_guidance_instructions(rc.s2_manipulation_guidance_version)
        if rc.program_run_libraries_note:
            execution_contract += "\n" + PROGRAM_RUN_LIBRARIES_NOTE
        if rc.chassis_control:
            from ...robot.backends.robocoliseum.embodiments.wbc import instructions as base_move_instructions
            execution_contract += "\n" + base_move_instructions(rc)
        return ActorContext(
            observation_contract=_OBSERVATION_CONTRACT,
            contract_overrides=dict(execution=execution_contract),
            handoff_text=handoff["text"],
        )

    def manifest_extensions(self, workbench) -> dict:
        if getattr(workbench, "submission_file_access", None) is not None:
            return {"submission_file_access": workbench.submission_file_access}
        return {}
