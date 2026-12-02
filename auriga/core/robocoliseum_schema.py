"""RoboColiseum 具身配置与动作形态的纯 core 层契约与校验规则。

不导入任何 robot/perception/cortex/runtime/apps 模块：
- 仅导入 core 层时即可完成全部配置组合与动作形态校验；
- robot.backends.robocoliseum.embodiments 加载后可向下注册实时解析器，
  复用同一套校验逻辑并兼容单测对 SPECS 的动态替换。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

LEGACY_PROFILES = ("g2_omnipicker", "g2_crsb_90d")
WBC_PROFILE = "g2_crsb_90d"
WBC_ROBOT_CONFIG = "G2_crsB_90d_wbc.json"

# 受 embodiment 能力门控的配置开关（单一真相源，供 core.config 与 embodiments 共用）。
OMNIPICKER_GEOMETRY_SWITCHES = ("contact_geometry",)
MOTION_EXTENSION_SWITCHES = ("ik_seeds", "ik_alternatives", "pinch_point")
MOTION_REPORT_SWITCHES = (
    "grasp_settle_rows", "grasp_outcome_receipts", "motion_risk_report",
    "ik_jaw_symmetry", "jaw_axis_report", "blocked_contact_receipts",
)
_OFF = {
    "contact_geometry": ("off",),
    "ik_seeds": ("single",),
    "ik_jaw_symmetry": ("off",),
    "grasp_settle_rows": (0,),
}

WUJI_PRESETS = ("power", "pinch")
WUJI_REPLY_TIMEOUT_S = {"libuipc": 120., "newton": 660., "mujoco": 60.}
WUJI_KEEPALIVE_MARGIN_S = 5.
G1_TOOL_OFFSET_M = 0.14308

_embodiment_resolver = None


def _config_error(reason):
    from .config import ConfigError
    return ConfigError(reason)


def profile_of(rc):
    """读取 RoboColiseumConfig 的具身配置名，缺失时回落默认 G2 配置。"""
    return getattr(rc, "embodiment_profile", LEGACY_PROFILES[0]) or LEGACY_PROFILES[0]


def is_wbc_config(rc):
    """判断配置是否指向 G2 crsB 90d 全身控制（wbc）底盘机器人。"""
    return (getattr(rc, "embodiment_profile", None) == WBC_PROFILE
            and getattr(rc, "native_robot_config", None) == WBC_ROBOT_CONFIG)


def validate_wbc_config(rc):
    """校验底盘控制开关必须搭配 wbc 机器人配置与 chunk_dispatch。"""
    if (rc.chassis_control or rc.chassis_engage_hold) and not is_wbc_config(rc):
        raise _config_error("chassis_control_requires_g2_crsb_90d_wbc")
    if rc.chassis_control and not rc.chunk_dispatch:
        raise _config_error("chassis_control_requires_chunk_dispatch")


def _switch_on(rc, name):
    value = getattr(rc, name)
    return value not in _OFF.get(name, (False,))


def _no_check(rc):
    return None


def _check_g1_config(rc):
    if abs(float(rc.gripper_center_offset_m) - G1_TOOL_OFFSET_M) > 1e-9:
        raise _config_error("g1_omnipicker_requires_gripper_center_offset_m_0.14308")


def _check_arx_agilex_config(rc):
    if (float(rc.gripper_wire_open_rad), float(rc.gripper_wire_closed_rad)) != (0., -.91):
        raise _config_error("gripper_wire_options_are_g2_crsb_90d_only")


def _check_wuji_config(rc):
    preset = getattr(rc, "hand_synergy_preset", "power")
    if preset not in WUJI_PRESETS:
        raise _config_error("wuji_hand_synergy_preset_unknown:" + str(preset))
    runtime = getattr(rc, "native_runtime", "isaac") or "isaac"
    rows = getattr(rc, "native_episode_rows", None)
    if runtime == "isaac":
        if rows is not None:
            raise _config_error("native_episode_rows_requires_native_runtime")
        return
    if rows is None:
        raise _config_error("native_runtime_requires_native_episode_rows:" + runtime)
    if not getattr(rc, "chunk_dispatch", False):
        raise _config_error("native_runtime_requires_chunk_dispatch:" + runtime)
    keepalive = float(getattr(rc, "keepalive_hold_s", 0.))
    limit = WUJI_REPLY_TIMEOUT_S[runtime] - WUJI_KEEPALIVE_MARGIN_S
    if keepalive >= limit or runtime in ("libuipc", "mujoco") and keepalive <= 0:
        raise _config_error(f"keepalive_hold_s_must_be_below_native_reply_timeout:{runtime}:{limit:g}")


@dataclass(frozen=True)
class EmbodimentContract:
    """纯数据具身契约，覆盖配置校验与动作维度校验所需的全部最小元数据。"""
    profile: str
    native_robot_configs: tuple[str, ...]
    arm_dof: int
    waist_joints: tuple[str, ...] = ()
    head_joints: tuple[str, ...] = ()
    chassis: bool = False
    omnipicker_geometry: bool = False
    motion_features: bool = False
    check_config: Callable = _no_check


_G2_WAIST = ("idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3", "idx04_body_joint4", "idx05_body_joint5")
_G2_HEAD = ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")

EMBODIMENT_CONTRACTS = {
    "g2_omnipicker": EmbodimentContract(
        profile="g2_omnipicker",
        native_robot_configs=("G2_omnipicker.json", "G2_omnipicker_scoop.json"),
        arm_dof=7, waist_joints=_G2_WAIST, head_joints=_G2_HEAD,
        chassis=True, omnipicker_geometry=True, motion_features=True,
    ),
    "g2_crsb_90d": EmbodimentContract(
        profile="g2_crsb_90d",
        native_robot_configs=("G2_crsB_90d.json", "G2_crsB_90d_wbc.json"),
        arm_dof=7, waist_joints=_G2_WAIST, head_joints=_G2_HEAD,
        chassis=True, omnipicker_geometry=False, motion_features=True,
    ),
    "g1_omnipicker": EmbodimentContract(
        profile="g1_omnipicker",
        native_robot_configs=("G1_omnipicker.json",),
        arm_dof=7,
        waist_joints=("idx02_body_joint2", "idx01_body_joint1"),
        head_joints=("idx11_head_joint1", "idx12_head_joint2"),
        chassis=False, omnipicker_geometry=False, motion_features=False,
        check_config=_check_g1_config,
    ),
    "arx": EmbodimentContract(
        profile="arx",
        native_robot_configs=("arx.json",),
        arm_dof=6,
        chassis=False, omnipicker_geometry=False, motion_features=False,
        check_config=_check_arx_agilex_config,
    ),
    "agilex": EmbodimentContract(
        profile="agilex",
        native_robot_configs=("agilex.json",),
        arm_dof=6,
        chassis=False, omnipicker_geometry=False, motion_features=False,
        check_config=_check_arx_agilex_config,
    ),
    "g2_crsb_wuji": EmbodimentContract(
        profile="g2_crsb_wuji",
        native_robot_configs=("G2_crsB_wuji.json",),
        arm_dof=7, waist_joints=_G2_WAIST, head_joints=_G2_HEAD,
        chassis=False, omnipicker_geometry=False, motion_features=False,
        check_config=_check_wuji_config,
    ),
}


def register_embodiment_resolver(resolver):
    """由 robot 层 embodiments 包在加载时向下注册实时 spec 解析器。"""
    global _embodiment_resolver
    _embodiment_resolver = resolver


def resolve_embodiment_contract(profile):
    """按配置名解析具身契约：已注册解析器优先，未加载 robot 层时回落内置纯数据表。"""
    if _embodiment_resolver is not None:
        return _embodiment_resolver(profile)
    found = EMBODIMENT_CONTRACTS.get(profile)
    if found is None:
        raise _config_error("embodiment_profile_unknown:" + str(profile))
    return found


def validate_embodiment_spec(rc, found):
    """针对已解析的具身契约/spec 执行通用配置项门控与专属 check_config。"""
    if rc.native_robot_config not in found.native_robot_configs:
        raise _config_error("embodiment_profile_native_robot_config_mismatch")
    if not found.omnipicker_geometry:
        for name in OMNIPICKER_GEOMETRY_SWITCHES:
            if _switch_on(rc, name):
                raise _config_error(f"{name}_requires_omnipicker_geometry:{found.profile}")
    if not found.motion_features:
        for name in MOTION_EXTENSION_SWITCHES + MOTION_REPORT_SWITCHES:
            if _switch_on(rc, name):
                raise _config_error(f"{name}_unavailable_on_profile:{found.profile}")
    found.check_config(rc)


def validate_embodiment_config(rc):
    """RoboColiseumConfig.__post_init__ 使用的非 legacy 具身配置校验入口。"""
    validate_embodiment_spec(rc, resolve_embodiment_contract(profile_of(rc)))
