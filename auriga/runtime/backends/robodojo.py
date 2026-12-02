"""RoboDojo 环境运行期适配器（直接沿用基类默认实现）。"""
from __future__ import annotations

from .base import EnvironmentAdapter


class RoboDojoAdapter(EnvironmentAdapter):
    """RoboDojo 环境的标准适配器实现。"""

    environment = "robodojo"
