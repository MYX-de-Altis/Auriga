"""Season II receipt refinements, each behind a default-off switch: grasp_outcome_version,
motion_risk_near_reference, ik_jaw_symmetry_after_preview and the grasp_settle text without chunk_dispatch."""
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import motion_report
from auriga.robot.backends.robocoliseum.kinematics import ARM_JOINTS
from test_robocoliseum_motion_report import (CLOSED, OPEN, YawKinematics, action_for, arm_model, joint_command,
                                             make_backend)
from test_robocoliseum_protocol import request


def settings(**rc):
    return motion_report.Settings(Config.from_dict({"backend": {"environment": "robocoliseum"},
                                                    "robocoliseum": rc}).robocoliseum)


class ConfigTests(unittest.TestCase):
    def test_new_options_default_to_previous_behaviour(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.grasp_outcome_version, rc.motion_risk_near_reference, rc.ik_jaw_symmetry_after_preview,
                          rc.grasp_empty_gap_rad),
                         ("v1", "route_end", False, .02))
        for key, value in (("grasp_outcome_version", "v2"), ("motion_risk_near_reference", "descent")):
            self.assertEqual(getattr(Config.from_dict({"backend": {"environment": "robocoliseum"},
                                                       "robocoliseum": {key: value}}).robocoliseum, key), value)
            with self.assertRaises(Exception):
                Config.from_dict({"backend": {"environment": "robocoliseum"}, "robocoliseum": {key: "v9"}})
        self.assertFalse(settings(grasp_outcome_version="v2", motion_risk_near_reference="descent",
                                  ik_jaw_symmetry_after_preview=True).active)


class GraspOutcomeThresholdTests(unittest.TestCase):
    """A CTEK 90d holding a coin read wire -0.8912/-0.8893 (Auriga gap 0.018/0.016)."""

    def outcome(self, gap, **rc):
        latest = request()
        latest["params"]["states"]["gripper_states"] = [CLOSED - gap, OPEN]
        report = motion_report.grasp_outcomes(settings(grasp_outcome_receipts=True, **rc),
                                              joint_command([[0.]*7]*60, [CLOSED]*60), 60, [OPEN, OPEN],
                                              latest["params"])
        return report, report["arms"]["left"]

    def test_default_threshold_labels_the_held_coin_empty(self):
        for gap in (.018, .016):
            self.assertEqual(self.outcome(gap)[1]["outcome"], "closed_to_limit_empty")

    def test_measured_threshold_separates_empty_closes_from_thin_holds(self):
        for gap in (.018, .016, .0063, .0073):  # coin (90d); pen, scraper (OmniPicker)
            _, entry = self.outcome(gap, grasp_empty_gap_rad=.003)
            self.assertEqual((entry["outcome"], entry["thin_object_ambiguous"]), ("stalled_holding_at", True), gap)
        for gap in (.0, .0004, .001):  # settled empty closes on both robots
            self.assertEqual(self.outcome(gap, grasp_empty_gap_rad=.003)[1]["outcome"], "closed_to_limit_empty", gap)

    def test_v2_semantics_do_not_claim_an_empty_jaw(self):
        v1, _ = self.outcome(.01)
        self.assertEqual(v1["semantics"], motion_report.GRASP_SEMANTICS)
        self.assertIn("so it holds nothing", v1["semantics"])
        v2, entry = self.outcome(.01, grasp_outcome_version="v2", grasp_empty_gap_rad=.003)
        self.assertEqual(v2["semantics"], motion_report.GRASP_SEMANTICS_V2)
        self.assertNotIn("so it holds nothing", v2["semantics"])
        self.assertIn("a paper-thin object can still be held", v2["semantics"])
        self.assertEqual({key: value for key, value in v2.items() if key != "semantics"},
                         {key: value for key, value in self.outcome(.01, grasp_empty_gap_rad=.003)[0].items()
                          if key != "semantics"})


class GraspSettleTextTests(unittest.TestCase):
    def preview(self, **rc):
        robot = make_backend(self, grasp_settle_rows=20, **rc)
        return robot.preview_motion(action_for(joint_command([[0.]*7]*2, [CLOSED, CLOSED])))["grasp_settle"]

    def test_text_names_the_dispatch_cost_without_chunk_dispatch(self):
        chunked, rows = self.preview(chunk_dispatch=True), self.preview()
        self.assertTrue(chunked["semantics"].endswith("of this route and cost no extra dispatch."))
        self.assertIn("each added row is sent as its own reply, so each costs one dispatch", rows["semantics"])
        self.assertEqual({k: v for k, v in chunked.items() if k != "semantics"},
                         {k: v for k, v in rows.items() if k != "semantics"})


class NearReferenceTests(unittest.TestCase):
    def report(self, rows, grips, **rc):
        return motion_report.route_risk(settings(motion_risk_report=True, **rc), motion_report.ChainFK(arm_model()),
                                        joint_command(rows, grips), request()["params"])

    def test_level_wrist_turn_is_near_contact_only_under_route_end(self):
        rows = [[0.]*6 + [3.*k/20] for k in range(1, 21)]  # 172 degrees about the flange axis, height unchanged
        old = self.report(rows, [OPEN]*20)
        self.assertEqual([(w["arm"], w["kind"]) for w in old["warnings"]], [("left", "large_motion_near_contact")])
        new = self.report(rows, [OPEN]*20, motion_risk_near_reference="descent")
        self.assertEqual(new["warnings"], [])
        self.assertEqual(new["arms"]["left"]["near_contact"]["reference_z_m"], {})
        self.assertIn("only when the route ends at least near_m below its start", new["semantics"])
        self.assertNotIn("only when the route ends", old["semantics"])

    def test_a_descending_route_keeps_its_end_reference(self):
        class DescendingFK:
            """Joint 1 lowers the flange 0.3 m per rad, joint 7 turns it about its z axis."""
            available = True

            def flange(self, side, values):
                matrix = np.eye(4)
                matrix[:3, :3] = Rotation.from_euler("z", values[ARM_JOINTS[side][6]]).as_matrix()
                matrix[2, 3] = 1. - .3*values[ARM_JOINTS[side][0]]
                return matrix
        # Descend 0.3 m, then turn the wrist 172 degrees at the bottom.
        rows = [[k/10] + [0.]*6 for k in range(1, 11)] + [[1.] + [0.]*5 + [3.*k/10] for k in range(1, 11)]
        for reference in ("route_end", "descent"):
            report = motion_report.route_risk(settings(motion_risk_report=True, motion_risk_near_reference=reference),
                                              DescendingFK(), joint_command(rows, [OPEN]*20), request()["params"])
            left = report["arms"]["left"]
            self.assertAlmostEqual(left["gripper_center_z_m"]["start"] - left["gripper_center_z_m"]["end"], .3, places=3)
            self.assertEqual(list(left["near_contact"]["reference_z_m"]), ["route_end"], reference)
            self.assertIn(("left", "large_motion_near_contact"), [(w["arm"], w["kind"]) for w in report["warnings"]])


class LimitedYawKinematics(YawKinematics):
    """Left joint 4 limited to [5, 7]: the chain seed (3.0) solves yaw 0.06 out of limits, the joint-limit
    centre seed (6.0) solves the same pose at 6.34 inside them; the flipped pose (3.2) is refused from both."""
    arm_limits = [(-4., 4.)]*3 + [(5., 7.)] + [(-4., 4.)]*10


class JawAfterPreviewTests(unittest.TestCase):
    YAW = 3.2 - math.pi

    def payload(self):
        payload = request()
        payload["params"]["states"]["arm_joint_states"] = [.4, .2, .8, 3., 0., 0., 0., .4, -.2, .8, 0., 0., 0., 0.]
        return payload

    def eef(self):
        quat = Rotation.from_euler("z", self.YAW).as_quat().tolist()
        return dict(left_arm=dict(kind="EEF_ABS", values=[[.4, .2, .7, *quat]]*2),
                    right_arm=dict(kind="EEF_ABS", values=[[.4, -.2, .8, 0., 0., 0., 1.]]*2),
                    left_effector=[[OPEN]]*2, right_effector=[[OPEN]]*2)

    def test_default_reports_the_chain_seed_verdict_of_a_rescued_request(self):
        robot = make_backend(self, LimitedYawKinematics(), self.payload(), ik_seeds="multi", ik_jaw_symmetry="report")
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["status"], "admissible")
        [entry] = preview["jaw_symmetry"]["rows"]
        self.assertFalse(entry["requested"]["admissible"])
        self.assertNotIn("requested_admissibility", preview["jaw_symmetry"])

    def test_after_preview_reports_the_full_preview_verdict(self):
        robot = make_backend(self, LimitedYawKinematics(), self.payload(), ik_seeds="multi", ik_jaw_symmetry="report",
                             ik_jaw_symmetry_after_preview=True)
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["status"], "admissible")
        jaw = preview["jaw_symmetry"]
        [entry] = jaw["rows"]
        self.assertTrue(entry["requested"]["admissible"])
        self.assertFalse(entry["flipped"]["admissible"])
        self.assertEqual((jaw["requested_admissibility"], jaw["flipped_rows"], entry["chosen"]),
                         ("full_preview", 0, "requested"))
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], self.YAW + 2*math.pi, places=6)

    def test_after_preview_keeps_the_request_when_the_flipped_pose_moves_less(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="report",
                             ik_jaw_symmetry_after_preview=True)
        preview = robot.preview_motion(action_for(self.eef()))
        jaw = preview["jaw_symmetry"]
        [entry] = jaw["rows"]
        self.assertTrue(entry["flipped"]["admissible"])
        self.assertLess(entry["flipped"]["max_joint_change_rad"], entry["requested"]["max_joint_change_rad"])
        self.assertEqual((preview["status"], jaw["requested_admissibility"], jaw["flipped_rows"], entry["chosen"]),
                         ("admissible", "full_preview", 0, "requested"))
        self.assertAlmostEqual(preview["command"]["left_arm"]["values"][-1][3], self.YAW, places=6)

    def test_default_order_is_unchanged(self):
        robot = make_backend(self, YawKinematics(), self.payload(), ik_jaw_symmetry="report")
        preview = robot.preview_motion(action_for(self.eef()))
        self.assertEqual(preview["jaw_symmetry"]["flipped_rows"], 0)
        self.assertNotIn("requested_admissibility", preview["jaw_symmetry"])


if __name__ == "__main__":
    unittest.main()
