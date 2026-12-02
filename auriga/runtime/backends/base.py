"""Layer 4 环境运行期适配插件基类、数据契约与续写策略。

本模块位于 ``runtime``（Layer 4），只向下依赖 ``core(0)``、``robot(1)``、``perception(2)``、
``cortex(3)`` 与同层 ``runtime(4)``，严禁导入 ``apps(5)``。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


BENCHMARK_CONTINUATION = "任务还没完成，请继续。"
# 依据当前观察和回执继续，不断言任务是否已完成。
NEUTRAL_CONTINUATION = "请依据当前观察和工具回执继续。"
# RoboColiseum（backend.environment='robocoliseum'）：不断言任务状态，提示可自主调用 robot_wait。
G2_CONTINUATION = "尚未收到环境终态。请依据当前观察和工具回执继续判断；需要落稳或等待原生检查时，可自主调用 robot_wait。"


@dataclass(frozen=True)
class ContinuationPolicy:
    """单次运行的通用续写策略，由组装层按配置一次性确定并记录在任务提示中。"""

    text: str | None = BENCHMARK_CONTINUATION
    unbudgeted_recovery: bool = False
    neutral_recovery: bool = False
    home_reminder: bool = True

    def __post_init__(self):
        if (type(self.unbudgeted_recovery) is not bool or type(self.neutral_recovery) is not bool
                or type(self.home_reminder) is not bool):
            raise ValueError("invalid_continuation_policy")
        if self.text is None:
            if self.unbudgeted_recovery or self.neutral_recovery or not self.home_reminder:
                raise ValueError("invalid_continuation_policy")
            return
        if not isinstance(self.text, str) or not self.text.strip() or (self.unbudgeted_recovery and self.neutral_recovery):
            raise ValueError("invalid_continuation_policy")


@dataclass(frozen=True)
class ToolContribution:
    """环境适配器向工具注册表声明的贡献集合，显式区分原位替换与末尾追加以保持目录顺序稳定。"""

    in_place_replacements: tuple[Any, ...] = ()
    appended_replacements: tuple[Any, ...] = ()
    extra_specs: tuple[Any, ...] = ()
    definition_modifier: Callable[[str, dict, Any], dict] | None = None
    spec_postprocessor: Callable[[list[Any], Any, Any], list[Any]] | None = None


@dataclass(frozen=True)
class ContactGeometryHooks:
    """环境提供的可选接触几何回调集合（depth / robot_information / geometry_query）。"""

    contact_model: Callable[[Any], Any] | None = None
    depth_help: Callable[[str, dict, Any], dict] | None = None
    robot_information_result: Callable[[Any, str, dict], dict] | None = None
    attach_gripper_relative: Callable[[Any, dict, dict], dict] | None = None


@dataclass(frozen=True)
class ActorContext:
    """环境适配器为 actor 启动指令构造的契约分段。"""

    observation_contract: str
    contract_overrides: dict[str, Any] = field(default_factory=dict)
    handoff_text: str | None = None
    instructions_suffix: str = ""


class EnvironmentAdapter:
    """环境运行期适配器基类（默认实现即 RoboDojo 与未注册环境的历史行为）。"""

    environment: str = "default"

    def states_episode_terminal(self, config=None) -> bool:
        """提示词是否声明环境会在终态自动结束执行。"""
        return True

    def configured_tool_specs(self, config, owner=None) -> tuple[Any, ...]:
        """由 Workbench / CLI 在启动阶段额外注入的工具规格（置于内建工具之后）。"""
        return ()

    def contribute_tools(self, runtime, config) -> ToolContribution:
        """向 ``create_registry`` 声明原位替换、定义改写与追加工具规格。"""
        return ToolContribution()

    def contact_geometry_hooks(self, runtime, config) -> ContactGeometryHooks | None:
        """返回接触几何回调对象，或 None 表示使用共享默认几何逻辑。"""
        return None

    def program_default_timeout(self, name: str, config) -> float | None:
        """覆盖程序调用工具时的默认超时（秒）；None 表示回退到工具 schema 默认值。"""
        return None

    def after_execute(self, harness, result: dict, correlation: dict | None) -> None:
        """``Harness.execute`` 正常返回后的环境私密记账钩子（不改变模型可见回执）。"""
        return None

    def bind_robot(self, robot, harness) -> None:
        """在 ``Harness`` 构造后建立环境特定的 robot 回调绑定。"""
        return None

    def continuation_policy(self, config) -> ContinuationPolicy:
        """返回本次运行的续写策略。"""
        return ContinuationPolicy()

    def validate_launch(self, config, *, resume: bool, replay: bool) -> dict[str, Any]:
        """启动前环境合规校验，返回需要挂到 Workbench 的额外启动记录。"""
        return {}

    def validate_archived_notes(self, config, archived_task_notes, *, resume: bool) -> None:
        """恢复运行时校验归档 task_notes 的环境合规约束。"""
        return None

    def task_rules(self, task: str, config, *, benchmark: bool, facts=None, default_loader=None) -> tuple[Any, Any]:
        """返回 ``(public_task_rules, instruction_override)``。"""
        from ...cortex.context.public_task_rules import public_task_rules
        from ...cortex.context.task_instruction_overrides import task_instruction_override
        from ...robot.backends.factory import facts as backend_facts

        resolved = facts if facts is not None else backend_facts(getattr(getattr(config, "backend", None), "environment", None))
        if not (benchmark and resolved.public_task_rules):
            return None, None
        loader = default_loader if default_loader is not None else public_task_rules
        return loader(task), task_instruction_override(task, config.features.task_instruction_overrides)

    def task_text(self, robot, config, rules_text: str | None) -> tuple[str | None, dict[str, Any]]:
        """对基准任务提示词中的规则文本做环境级补充，并返回需记入 prompt_record 的附加字段。"""
        return rules_text, {}

    def build_actor_context(self, harness, config, *, observation_profile: str, handoff: dict,
                            rules_text: str | None) -> ActorContext:
        """构建观测契约、执行契约覆写、交接文本与尾部指导文本。"""
        from ...core.observation_policy import allows_depth, has_calibration
        from ...cortex.context.actor_instructions import (
            CALIBRATED_OBSERVATION_INSTRUCTIONS,
            LEGACY_OBSERVATION_INSTRUCTIONS,
        )
        from ...perception.depth.depth_runtime import INSTRUCTIONS as DEPTH_INSTRUCTIONS

        observation_contract = (
            DEPTH_INSTRUCTIONS if allows_depth(observation_profile)
            else CALIBRATED_OBSERVATION_INSTRUCTIONS if has_calibration(observation_profile)
            else LEGACY_OBSERVATION_INSTRUCTIONS
        )
        return ActorContext(
            observation_contract=observation_contract,
            contract_overrides={},
            handoff_text=handoff["text"],
        )

    def startup_briefing(self, instructions: str, robot_information: dict, config=None) -> tuple[str, list[str]]:
        """拼接启动期 robot_information 简报，返回 ``(final_instructions, section_order)``。"""
        from ...robot.model.robot_information import robot_information_text

        geometry_guidance = (
            "The original URDF is supplied above. Read its STL/GLB meshes from the native ZIP with client.artifact "
            "using resource_ref when you need surface geometry. "
            if "urdf" in robot_information and robot_information.get("reference", {}).get("geometry", {}).get("resource_ref")
            else ""
        )
        full = (
            robot_information_text(robot_information)
            + "\n\nHarness instructions\n" + instructions
            + "\n" + geometry_guidance
            + "Calibration, when available, is anchored to its observation, not a substitute for current measured motion. "
              "robot_information can repeat these inputs, calibration rereads the latest published camera/base calibration, "
              "and section=all returns the detailed physical reference. "
              "geometry_image is an optional illustrative drawing, not live visual evidence."
        )
        return full, ["robot_information", "harness_instructions", "task", "task_notes"]

    def extra_source_hash_paths(self, package_root: Path) -> tuple[Path, ...]:
        """需要额外纳入运行源码哈希快照的非 Python 数据文件路径。"""
        return ()

    def manifest_extensions(self, workbench) -> dict[str, Any]:
        """写入 ``manifest.json`` 的环境特定扩展字段。"""
        return {}
