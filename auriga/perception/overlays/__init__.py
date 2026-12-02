"""Drawings of disclosed robot references on original observed RGB."""
from __future__ import annotations


def _robocoliseum_depth_contact(harness):
    config = getattr(harness, "config", None)
    if getattr(getattr(config, "robocoliseum", None), "contact_geometry", "off") != "registered":
        return None, None
    from . import robocoliseum_contact
    return robocoliseum_contact.contact_model, robocoliseum_contact.depth_help


# 环境名 -> 感知层深度接触几何回调解析器（供直接构造 DepthRuntime 时按需惰性解析）。
_DEPTH_CONTACT_RESOLVERS = {
    "robocoliseum": _robocoliseum_depth_contact,
}


def resolve_depth_contact(harness):
    """按运行环境惰性解析 ``(contact_model_factory, depth_help_fn)``，未配置返回 ``(None, None)``。"""
    config = getattr(harness, "config", None)
    environment = getattr(getattr(config, "backend", None), "environment", None)
    resolver = _DEPTH_CONTACT_RESOLVERS.get(environment)
    return resolver(harness) if resolver is not None else (None, None)
