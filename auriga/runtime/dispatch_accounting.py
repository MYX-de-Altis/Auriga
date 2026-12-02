"""兼容封装：``robocoliseum.dispatch_accounting`` 已统一收拢到 ``EnvironmentAdapter.after_execute``。

``Harness.execute`` 现直接通过环境适配器触发私密 ``dispatch.counters`` 事件，不再在运行期
通过 ``type(...)`` 动态生成子类；本模块保留 ``harness_class`` 与 ``DispatchAccountingMixin``
供既有单测与调用方平滑兼容。
"""
from .harness import Harness


class DispatchAccountingMixin:
    """历史混入类兼容符号；主线执行路径由 ``RoboColiseumAdapter.after_execute`` 负责记账。"""


def harness_class(config):
    """返回 ``(Harness, {})``；派发记账由 ``Harness.execute`` 委托给环境适配器执行。"""
    return Harness, {}
