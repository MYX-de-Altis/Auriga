"""Layer 4 环境运行期适配插件注册表与统一入口。"""
from __future__ import annotations

from types import MappingProxyType

from .base import (
    BENCHMARK_CONTINUATION,
    G2_CONTINUATION,
    NEUTRAL_CONTINUATION,
    ActorContext,
    ContactGeometryHooks,
    ContinuationPolicy,
    EnvironmentAdapter,
    ToolContribution,
)


def _robodojo() -> EnvironmentAdapter:
    from .robodojo import RoboDojoAdapter
    return RoboDojoAdapter()


def _robocasa() -> EnvironmentAdapter:
    from .robocasa import RoboCasaAdapter
    return RoboCasaAdapter()


def _robocoliseum() -> EnvironmentAdapter:
    from .robocoliseum import RoboColiseumAdapter
    return RoboColiseumAdapter()


# 环境名 -> 适配器惰性工厂；仅在实际使用该环境时导入具体适配模块。
ENVIRONMENT_ADAPTERS = MappingProxyType({
    "robodojo": _robodojo,
    "robocasa": _robocasa,
    "robocoliseum": _robocoliseum,
})

_DEFAULT_ADAPTER = EnvironmentAdapter()
_ADAPTER_CACHE: dict[str, EnvironmentAdapter] = {}


def resolve_environment(source=None) -> str | None:
    """从环境名、Config 或 Harness/Runtime 对象中提取 ``backend.environment``。"""
    if source is None or isinstance(source, str):
        return source
    config = getattr(source, "config", source)
    environment = getattr(getattr(config, "backend", None), "environment", None)
    return environment if isinstance(environment, str) else None


def get_adapter(source=None) -> EnvironmentAdapter:
    """获取指定环境/配置/运行期对应的无状态 ``EnvironmentAdapter`` 实例。"""
    environment = resolve_environment(source)
    if environment is None:
        return _DEFAULT_ADAPTER
    cached = _ADAPTER_CACHE.get(environment)
    if cached is not None:
        return cached
    loader = ENVIRONMENT_ADAPTERS.get(environment)
    if loader is None:
        return _DEFAULT_ADAPTER
    adapter = loader()
    _ADAPTER_CACHE[environment] = adapter
    return adapter


__all__ = [
    "ActorContext",
    "BENCHMARK_CONTINUATION",
    "ContactGeometryHooks",
    "ContinuationPolicy",
    "ENVIRONMENT_ADAPTERS",
    "EnvironmentAdapter",
    "G2_CONTINUATION",
    "NEUTRAL_CONTINUATION",
    "ToolContribution",
    "get_adapter",
    "resolve_environment",
]
