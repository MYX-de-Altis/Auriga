"""Season II embodiment registry (``robocoliseum.embodiment_profile``).

Each robot module (``g2``, ``g1``, ``arx_agilex``, ``wuji``, ``wbc``) owns a
``SPECS`` dict {profile: EmbodimentSpec}; modules are imported lazily. A profile
listed in ``PROFILE_MODULES`` whose module has no spec yet is a stub: choosing it
raises ``ConfigError('embodiment_profile_not_available:<profile>')``.

The legacy profiles ``g2_omnipicker`` and ``g2_crsb_90d`` are never active specs
(:func:`active_spec` returns None): every consumer keeps its unchanged code for
them, so their payloads, replies, schemas and texts stay byte-identical by
construction. Their specs in ``g2.py`` serve the equivalence tests.

This package is not part of ``actor_source.SOURCE_FILES``; published modules
import it lazily and only for a non-legacy profile.
"""
from __future__ import annotations

from importlib import import_module
import json
from pathlib import Path

LEGACY_PROFILES = ("g2_omnipicker", "g2_crsb_90d")
MODULES = ("g2", "g1", "arx_agilex", "wuji", "wbc")
# Profile -> owning module (robocoliseum.embodiment_profile choices beyond the legacy two).
PROFILE_MODULES = {
    "g2_omnipicker": "g2", "g2_crsb_90d": "g2",
    "g1_omnipicker": "g1", "arx": "arx_agilex", "agilex": "arx_agilex", "g2_crsb_wuji": "wuji",
}
PACKAGE = Path("source/geniesim_benchmark/src/geniesim_benchmark")


def _config_error(reason):
    from .....core.config import ConfigError
    return ConfigError(reason)


def _module(name):
    if name not in MODULES:
        raise _config_error("embodiment_module_unknown:" + str(name))
    return import_module(f"{__name__}.{name}")


def specs():
    """Union of every module's SPECS (imports every module)."""
    result = {}
    for name in MODULES:
        result.update(getattr(_module(name), "SPECS", {}))
    return result


def spec(profile):
    """The EmbodimentSpec of ``profile``; ConfigError when unknown or still a stub."""
    module = PROFILE_MODULES.get(profile)
    if module is None:
        raise _config_error("embodiment_profile_unknown:" + str(profile))
    found = getattr(_module(module), "SPECS", {}).get(profile)
    if found is None:
        raise _config_error("embodiment_profile_not_available:" + profile)
    return found


def profile_of(rc):
    return getattr(rc, "embodiment_profile", LEGACY_PROFILES[0]) or LEGACY_PROFILES[0]


def active_spec(rc):
    """None for the legacy profiles (consumers keep today's code); the spec otherwise."""
    profile = profile_of(rc)
    if profile in LEGACY_PROFILES:
        return None
    found = spec(profile)
    # A robot module may specialise its spec to the configuration (wuji: synergy preset, native runtime).
    bind = getattr(_module(PROFILE_MODULES[profile]), "bind", None)
    return bind(found, rc) if callable(bind) else found


def _sdk_file(reference, sdk):
    return Path(sdk) / reference[len("sdk:"):]


def native_robot_files(native_root, native_robot_config):
    """(robot config dict, absolute native URDF path) of a Genie robot_cfg basename."""
    if Path(native_robot_config).name != native_robot_config:
        raise ValueError("g2_native_robot_config_requires_basename")
    config_root = Path(native_root) / PACKAGE / "app/robot_cfg"
    native = json.loads((config_root / native_robot_config).read_text())
    urdf = (config_root / native["robot"]["urdf_name"].lstrip("/")).resolve()
    if not urdf.is_relative_to(config_root.resolve()):
        raise ValueError("g2_native_urdf_outside_robot_config")
    return native, urdf


def control_files(rc, native_root):
    """{control_binding, ik_solver_config, ik_urdf} that the backend loads for ``rc``.

    The one resolver shared by ``backend.start`` and
    ``apps/robocoliseum/protocol.auriga_control_files``, so deployment pins equal the
    loaded files. For the legacy profiles this is exactly the previous
    ``auriga_control_files`` dict: IK-SDK ``G2_NO_GRIPPER.urdf`` (``g2_crsb_90d``: the
    native robot config's URDF) unless ``ik_urdf`` is set, and ``ik_solver_config`` or
    the IK-SDK ``g2_solver.yaml``. For a spec, ``ik_urdf``/``ik_solver_config`` options
    still win; otherwise the spec's ``sdk:<file>``/``native`` references are resolved.
    """
    binding = getattr(rc, "control_binding", None)
    sdk = Path(rc.ik_sdk) if getattr(rc, "ik_sdk", None) else Path(native_root) / PACKAGE / "utils/IK-SDK"
    found = active_spec(rc)
    paths = {"control_binding": Path(binding) if binding else None,
             "ik_solver_config": Path(rc.ik_solver_config) if getattr(rc, "ik_solver_config", None) else sdk / "g2_solver.yaml",
             "ik_urdf": sdk / "G2_NO_GRIPPER.urdf"}
    if found is None:
        if getattr(rc, "ik_urdf", None):
            paths["ik_urdf"] = Path(rc.ik_urdf)
        elif profile_of(rc) == "g2_crsb_90d":
            config_root = Path(native_root) / PACKAGE / "app/robot_cfg"
            native = json.loads((config_root / rc.native_robot_config).read_text())
            paths["ik_urdf"] = config_root / native["robot"]["urdf_name"].lstrip("/")
        return paths
    if not getattr(rc, "ik_solver_config", None) and found.ik_solver_config is not None:
        paths["ik_solver_config"] = _sdk_file(found.ik_solver_config, sdk)
    if getattr(rc, "ik_urdf", None):
        paths["ik_urdf"] = Path(rc.ik_urdf)
    elif found.ik_urdf == "native":
        paths["ik_urdf"] = native_robot_files(native_root, rc.native_robot_config)[1]
    else:
        paths["ik_urdf"] = _sdk_file(found.ik_urdf, sdk)
    return paths


# Config switches each spec capability gates (validate()).
OMNIPICKER_GEOMETRY_SWITCHES = ("contact_geometry",)
MOTION_EXTENSION_SWITCHES = ("ik_seeds", "ik_alternatives", "pinch_point")
MOTION_REPORT_SWITCHES = ("grasp_settle_rows", "grasp_outcome_receipts", "motion_risk_report", "ik_jaw_symmetry",
                          "jaw_axis_report", "blocked_contact_receipts")
_OFF = {"contact_geometry": ("off",), "ik_seeds": ("single",), "ik_jaw_symmetry": ("off",),
        "grasp_settle_rows": (0,)}


def _switch_on(rc, name):
    value = getattr(rc, name)
    return value not in _OFF.get(name, (False,))


def validate(rc):
    """RoboColiseumConfig.__post_init__ hook for a non-legacy profile (fail closed)."""
    found = spec(profile_of(rc))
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
