"""Harness variant for ``robocoliseum.dispatch_accounting`` (default off).

With the switch on, the Workbench composes ``DispatchAccountingMixin`` over the base ``Harness``: a private
``dispatch.counters`` event follows every action. Nothing model-visible changes; with the switch off (or outside
RoboColiseum) the base ``Harness`` is used unchanged.
"""
from .harness import Harness


class DispatchAccountingMixin:
    """``robocoliseum.dispatch_accounting``: a private ``dispatch.counters`` event after every action (Bridge
    dispatch and keepalive totals, native steps). Storage only; nothing model-visible changes."""

    def execute(self, action, correlation=None):
        result = super().execute(action, correlation)
        reader = getattr(self.robot, "dispatch_counters", None)
        counters = reader() if callable(reader) else None
        if counters is not None:
            self.store.event("dispatch.counters", dict(counters, action_id=(result.get("request") or {}).get("action_id"),
                                                       native_steps_used=self.native_action_count
                                                       if self.native_budget_known else None),
                             correlation or {})
        return result


def _compose(base, rc):
    mixins = []
    if getattr(rc, "dispatch_accounting", False):
        mixins.append(DispatchAccountingMixin)
    if not mixins:
        return base, {}
    return type("DispatchAccounting" + base.__name__, (*mixins, base), {}), {}


def harness_class(config):
    """(class, extra kwargs) for the configuration; the base Harness when dispatch accounting is off."""
    if config.backend.environment != "robocoliseum":
        return Harness, {}
    return _compose(Harness, getattr(config, "robocoliseum", None))
