"""RoboCasa365 环境运行期适配器（工具插件、提示契约、续写策略与串行试次清单扩展）。"""
from __future__ import annotations

from .base import (
    ActorContext,
    BENCHMARK_CONTINUATION,
    ContinuationPolicy,
    EnvironmentAdapter,
    NEUTRAL_CONTINUATION,
)


class RoboCasaAdapter(EnvironmentAdapter):
    """RoboCasa365 环境的运行期适配实现。"""

    environment = "robocasa"

    def states_episode_terminal(self, config=None) -> bool:
        """默认 RoboCasa 契约不声明环境终态；仅技术报告冻结契约保留该句。"""
        return bool(config is not None and config.robocasa.legacy_observation_contract)

    def configured_tool_specs(self, config, owner=None) -> tuple:
        """构建 RoboCasa365 工具规格列表（延迟绑定至所属 Workbench 的 Harness）。"""
        from ...robot.backends.robocasa.binding import get_robocasa_robot
        from ..tools.plugins.robocasa import RoboCasaToolPort, make_robocasa_tools

        settings = config.robocasa
        cameras = get_robocasa_robot(config.backend.robot_model_id).camera_ids(
            settings.cameras,
            legacy_navview_camera=settings.legacy_navview_camera,
        )
        report_texts = settings.legacy_observation_contract

        def harness():
            if owner is None:
                raise RuntimeError("robocasa_tools_owner_not_bound")
            return owner.harness

        specs = make_robocasa_tools(
            RoboCasaToolPort.bind(harness),
            cameras=cameras,
            world_maps=settings.world_points,
            task_queries=settings.legacy_task_queries,
            report_texts=report_texts,
            stage_steps=settings.stage_step_receipts,
            step_limit=settings.horizon == "official",
            step_estimates=settings.preview_step_estimates,
            speed_control=settings.speed_control,
            step_economy=settings.step_economy,
            carry_safety=settings.carry_safety,
        )
        if settings.object_table:
            from ...perception.external.robocasa_object_table import ObjectTableSettings, ObjectTableState, handle
            from ..tools.plugins.robocasa_object_table import make_robocasa_object_table_tool

            table = ObjectTableSettings(
                settings.sam_endpoint,
                settings.sam_timeout_s,
                settings.object_table_max_rows,
                cameras,
            )
            state = ObjectTableState()
            specs.append(make_robocasa_object_table_tool(
                lambda arguments, correlation: handle(harness(), state, table, arguments, correlation),
                cameras=cameras,
                report_texts=report_texts,
            ))
        return tuple(specs)

    def continuation_policy(self, config) -> ContinuationPolicy:
        if config.robocasa.legacy_continuation:
            return ContinuationPolicy(BENCHMARK_CONTINUATION, unbudgeted_recovery=True)
        return ContinuationPolicy(NEUTRAL_CONTINUATION, neutral_recovery=True)

    def task_rules(self, task: str, config, *, benchmark: bool, facts=None, default_loader=None):
        if benchmark and config.robocasa.public_task_rules:
            from ...cortex.context.public_task_rules import robocasa_public_task_rules
            return robocasa_public_task_rules(task), None
        return None, None

    def build_actor_context(self, harness, config, *, observation_profile: str, handoff: dict,
                            rules_text: str | None) -> ActorContext:
        from ...core.observation_policy import has_calibration
        from ...cortex.context import robocasa_guidance

        settings = config.robocasa
        if settings.legacy_observation_contract:
            # 技术报告冻结契约沿用共享 ARX 执行分段、交接策略与报告版引导文案。
            suffix = (
                "\n\n" + robocasa_guidance.report_guidance(
                    request_limit=config.model.max_completed_responses,
                    object_table=settings.object_table,
                )
                if settings.guidance else ""
            )
            return ActorContext(
                observation_contract=robocasa_guidance.REPORT_OBSERVATION_CONTRACT,
                contract_overrides={},
                handoff_text=handoff["text"],
                instructions_suffix=suffix,
            )
        catalog = {tool["name"]: tool for tool in harness.tool_registry.catalog(harness, role="actor")}
        world_points = robocasa_guidance.world_point_tools(catalog)
        observation_contract = robocasa_guidance.observation_contract(
            [camera["camera_id"] for camera in (harness.latest or {}).get("cameras") or ()],
            world_points=world_points,
            calibration=has_calibration(observation_profile),
        )
        suffix = ""
        if settings.guidance:
            suffix = "\n\n" + robocasa_guidance.guidance(
                request_limit=config.model.max_completed_responses,
                object_table="object_table" in world_points,
                world_points={"back_project_batch", "query_world_map", "robot_action target_px"} <= set(world_points),
                task_rules=bool(rules_text),
            )
        return ActorContext(
            observation_contract=observation_contract,
            contract_overrides=dict(
                task=robocasa_guidance.TASK_INSTRUCTIONS,
                execution=robocasa_guidance.EXECUTION_INSTRUCTIONS,
            ),
            handoff_text=None,
            instructions_suffix=suffix,
        )

    def startup_briefing(self, instructions: str, robot_information: dict, config=None) -> tuple[str, list[str]]:
        if config is not None and config.robocasa.legacy_observation_contract:
            return super().startup_briefing(instructions, robot_information, config)
        return instructions, ["harness_instructions", "task", "task_notes"]

    def manifest_extensions(self, workbench) -> dict:
        if not workbench.sequential_trial:
            return {}
        run = workbench.config.run
        return {
            "trial_index": run.trial_index,
            "trial_protocol": dict(
                protocol=workbench.config.robocasa.trial_protocol,
                trial_index=run.trial_index,
                inherited_artifact=run.inherited_artifact,
                inherited_artifact_sha256=run.inherited_artifact_sha256,
            ),
        }
