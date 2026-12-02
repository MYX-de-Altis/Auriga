"""Layer 1 后端静态事实协议（纯后端/机器人声明，零上层依赖）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from .process import NativeFailure


@dataclass(frozen=True)
class BackendFacts:
    """后端类在不启动仿真器进程时对外声明的静态事实表。

    所有字段均为纯后端或机器人契约声明，不包含任何 perception / cortex / runtime / apps
    运行期对象或导入。未声明的字段保持 RoboDojo 历史默认语义。
    """

    environment: str | None = None
    benchmark_name: str = "RoboDojo"
    arx_operation_notes: bool = True
    public_task_rules: bool = True
    actor_harness_source: bool = True
    actor_harness_source_files: tuple[str, ...] = ()
    native_failures: tuple[NativeFailure, ...] = ()
    read_native_verdict: Callable[[Any], Any] | None = None
    chain_artifacts: tuple[str, ...] = ()
    finish_trial_timeout_s: Callable[[int], float] | None = None
    run_provenance: tuple[str, str] | None = None
    relay_transport_evidence: bool = False
    relay_pinned_status_retry: bool = False
    model_budget_frozen_before_requests: bool = False
    per_robot_frames: bool = False
    query_disclosure: Mapping[str, str] | None = None
    cross_arm_handoff: bool = True
    native_count_after_unconfirmed: str = "kept"

    @classmethod
    def from_backend(cls, backend, *, environment: str | None = None) -> "BackendFacts":
        """从后端类提取强类型静态事实；``backend`` 为 None 时返回默认事实。"""
        if backend is None:
            return cls(environment=environment)
        declared = getattr(backend, "backend_facts", None)
        if isinstance(declared, cls):
            return declared
        provenance = getattr(backend, "run_provenance", None)
        read_verdict = getattr(backend, "read_native_verdict", None)
        finish_timeout = getattr(backend, "finish_trial_timeout_s", None)
        return cls(
            environment=environment,
            benchmark_name=getattr(backend, "benchmark_name", "RoboDojo"),
            arx_operation_notes=bool(getattr(backend, "arx_operation_notes", True)),
            public_task_rules=bool(getattr(backend, "public_task_rules", True)),
            actor_harness_source=bool(getattr(backend, "actor_harness_source", True)),
            actor_harness_source_files=tuple(getattr(backend, "actor_harness_source_files", ())),
            native_failures=tuple(getattr(backend, "native_failures", ())),
            read_native_verdict=read_verdict if callable(read_verdict) else None,
            chain_artifacts=tuple(getattr(backend, "chain_artifacts", ())),
            finish_trial_timeout_s=finish_timeout if callable(finish_timeout) else None,
            run_provenance=tuple(provenance) if provenance is not None else None,
            relay_transport_evidence=bool(getattr(backend, "relay_transport_evidence", False)),
            relay_pinned_status_retry=bool(getattr(backend, "relay_pinned_status_retry", False)),
            model_budget_frozen_before_requests=bool(getattr(backend, "model_budget_frozen_before_requests", False)),
            per_robot_frames=bool(getattr(backend, "per_robot_frames", False)),
            query_disclosure=getattr(backend, "query_disclosure", None),
            cross_arm_handoff=bool(getattr(backend, "cross_arm_handoff", True)),
            native_count_after_unconfirmed=getattr(backend, "native_count_after_unconfirmed", "kept"),
        )
