"""验证 core 层配置与动作契约在不导入 robot/cortex 的情况下独立完成全部校验，并与实现层契约一致。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]


def _run_isolated(code):
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


class StandaloneCoreDecouplingTests(unittest.TestCase):
    def test_core_config_validates_without_importing_robot_or_cortex(self):
        with tempfile.TemporaryDirectory() as directory:
            memory_dir = str(Path(directory) / "episode-memory")
            script = f"""
import json, sys
from auriga.core.config import Config, ConfigError

def expect_error(fn, expected_prefix):
    try:
        fn()
    except ConfigError as err:
        assert str(err).startswith(expected_prefix), (str(err), expected_prefix)
        return
    raise AssertionError("expected ConfigError: " + expected_prefix)

# 1. Season II 具身配置与 wbc 校验
Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "g1_omnipicker", "native_robot_config": "G1_omnipicker.json", "gripper_center_offset_m": 0.14308, "contact_geometry": "off"}}}})
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "g1_omnipicker", "native_robot_config": "G1_omnipicker.json", "contact_geometry": "off"}}}}), "g1_omnipicker_requires_gripper_center_offset_m_0.14308")
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "arx", "native_robot_config": "arx.json", "gripper_wire_open_rad": 0.1}}}}), "gripper_wire_options_are_g2_crsb_90d_only")
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "arx", "native_robot_config": "G2_omnipicker.json"}}}}), "embodiment_profile_native_robot_config_mismatch")
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "g2_crsb_wuji", "native_robot_config": "G2_crsB_wuji.json", "native_runtime": "newton"}}}}), "native_runtime_requires_native_episode_rows:newton")
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d.json", "chassis_control": True, "chunk_dispatch": True}}}}), "chassis_control_requires_g2_crsb_90d_wbc")
expect_error(lambda: Config.from_dict({{"backend": {{"environment": "robocoliseum"}}, "robocoliseum": {{"embodiment_profile": "g2_crsb_90d", "native_robot_config": "G2_crsB_90d_wbc.json", "chassis_control": True}}}}), "chassis_control_requires_chunk_dispatch")

# 2. RoboCasa public_task_rules 启动校验
base = {{"backend": {{"environment": "robocasa", "robot_model_id": "panda-omron"}},
        "features": {{"grasp_memory_dir": {memory_dir!r}}},
        "robocasa": {{"public_task_rules": True}}}}
Config.from_dict({{**base, "run": {{"benchmark": True, "task": "OpenDrawer"}}}}).validate_launch()
expect_error(lambda: Config.from_dict({{**base, "run": {{"benchmark": True, "task": "NotATarget50Task"}}}}).validate_launch(), "robocasa_public_task_rules_unavailable:NotATarget50Task:")

upper = sorted(m for m in sys.modules if m.startswith(("auriga.robot", "auriga.cortex", "auriga.perception", "auriga.runtime", "auriga.apps")))
print(json.dumps({{"upper": upper}}))
"""
            result = _run_isolated(script)
            self.assertEqual(result["upper"], [])

    def test_core_contracts_validates_robocoliseum_without_importing_robot(self):
        script = """
import json, sys
from auriga.core.contracts import validate_action

identity = {"run_id": "r", "episode_id": "e", "env_instance_id": "env", "env_generation": 1}

def make_action(dof, extra=None):
    cmd = {
        "left_arm": {"kind": "JOINT_ABS", "values": [[0.0] * dof]},
        "right_arm": {"kind": "JOINT_ABS", "values": [[0.0] * dof]},
        "left_effector": [[-0.5]],
        "right_effector": [[-0.5]],
    }
    if extra:
        cmd.update(extra)
    return {
        "schema_version": "0.1", **identity, "world_kind": "observed",
        "type": "RoboColiseumAction", "action_id": "a1", "based_on_observation_id": "obs-1",
        "mode": "absolute", "frame_id": "base_link", "tcp_config_id": "G2_omnipicker/native-eef",
        "timeout_s": 2.0, "command": cmd,
    }

caps_g2 = {"frame_id": "base_link", "tcp_config_id": "G2_omnipicker/native-eef", "robot_model_id": "G2_omnipicker"}
validate_action(make_action(7), identity, "obs-1", caps_g2)

caps_wbc = {**caps_g2, "body_control": {"chassis": True}}
validate_action(make_action(7, {"wheels": {"kind": "POSE_DELTA", "values": [[0.1, 0.0, 0.0]]}}), identity, "obs-1", caps_wbc)

caps_arx = {"frame_id": "base_link", "tcp_config_id": "G2_omnipicker/native-eef",
            "robot_model_id": "ARX_one", "robocoliseum_action": {"embodiment_profile": "arx"}}
validate_action(make_action(6), identity, "obs-1", caps_arx)
try:
    validate_action(make_action(6, {"waist": {"values": [[0.0] * 5]}}), identity, "obs-1", caps_arx)
    raise AssertionError("expected g2_waist_not_on_this_robot")
except ValueError as err:
    assert str(err) == "g2_waist_not_on_this_robot", str(err)

caps_g1 = {"frame_id": "base_link", "tcp_config_id": "G2_omnipicker/native-eef",
           "robot_model_id": "G1_omnipicker", "robocoliseum_action": {"embodiment_profile": "g1_omnipicker"}}
validate_action(make_action(7, {"waist": {"values": [[0.8, 0.4]]}, "head": {"values": [[0.0, 0.2]]}}), identity, "obs-1", caps_g1)

upper = sorted(m for m in sys.modules if m.startswith(("auriga.robot", "auriga.cortex", "auriga.perception", "auriga.runtime", "auriga.apps")))
print(json.dumps({"upper": upper}))
"""
        result = _run_isolated(script)
        self.assertEqual(result["upper"], [])

    def test_builtin_embodiment_contracts_match_robot_specs(self):
        from auriga.core.robocoliseum_schema import EMBODIMENT_CONTRACTS
        from auriga.robot.backends.robocoliseum.embodiments import specs

        robot_specs = specs()
        self.assertEqual(set(EMBODIMENT_CONTRACTS), set(robot_specs))
        for profile, spec in robot_specs.items():
            contract = EMBODIMENT_CONTRACTS[profile]
            with self.subTest(profile=profile):
                self.assertEqual(contract.profile, spec.profile)
                self.assertEqual(contract.native_robot_configs, spec.native_robot_configs)
                self.assertEqual(contract.arm_dof, spec.arm_dof)
                self.assertEqual(contract.waist_joints, spec.waist_joints)
                self.assertEqual(contract.head_joints, spec.head_joints)
                self.assertEqual(contract.chassis, spec.chassis)
                self.assertEqual(contract.omnipicker_geometry, spec.omnipicker_geometry)
                self.assertEqual(contract.motion_features, spec.motion_features)


if __name__ == "__main__":
    unittest.main()
