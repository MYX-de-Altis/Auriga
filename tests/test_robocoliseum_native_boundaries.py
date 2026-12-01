"""Native diagnostics: active OpenCV lenses and the pause audit."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from auriga.apps.robocoliseum.native_diagnostics import (
    install_pause_diagnostics, projection_check, read_active_lens,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/robocoliseum/native-opencv-lens.json"


def opencv_fixture():
    coefficients = [-.12, .03, .002, -.003, -.01, .01, -.004, .002, .01, -.003, .004, -.002]
    lens = dict(status="available", model="opencv_pinhole", image_size=[1280, 960],
                fx=1024., fy=1000., cx=640., cy=480., coefficients=coefficients,
                applied_api="OmniLensDistortionOpenCvPinholeAPI", source="active_render_camera_schema")
    projection = np.asarray([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, -.1], [0, 0, -1, 0]], dtype=float)
    renderer = dict(cameraModel="pinhole", cameraProjection=projection.T.tolist(),
        cameraViewTransform=np.eye(4).tolist(), renderProductResolution=[640, 480],
        metersPerSceneUnit=1., cameraOpenCVFx=0., cameraOpenCVFy=0., activeLens=lens)
    formal = dict(available=True, model="opencv_pinhole", width=640, height=480,
        fx=512., fy=500., cx=320., cy=240., distortion=list(coefficients),
        optical_to_frame=np.diag([1., -1., -1., 1.]).tolist())
    return renderer, formal


class ActiveLensTests(unittest.TestCase):
    def test_real_old_record_is_not_recertified_from_formal_calibration(self):
        recorded = json.loads(FIXTURE.read_text())
        result = projection_check(recorded["renderer"], recorded["formal_calibration"],
                                  recorded["base_world_fabric"], clock_aligned=recorded["clock_aligned"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "independent_active_opencv_lens_unavailable")
        # Legacy camera_params zeros must never replace the active lens settings.
        self.assertEqual(recorded["renderer"]["cameraOpenCVFx"], 0)
        self.assertGreater(recorded["formal_calibration"]["fx"], 300)

    def test_active_opencv_reference_uses_twelve_coefficients_and_image_scaling(self):
        renderer, formal = opencv_fixture()
        result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
        self.assertTrue(result["passed"], result)
        self.assertLess(result["max_error_px"], 1e-9)
        self.assertEqual(result["threshold_px"], 2.)

    def test_missing_public_distortion_cannot_be_assumed_zero(self):
        renderer, formal = opencv_fixture()
        formal.pop("distortion")
        result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
        self.assertIsNone(result["passed"])
        self.assertEqual(result["reason"], "formal_opencv_distortion_unavailable")

    def test_wrong_formal_focal_distortion_and_pose_are_independently_rejected(self):
        for kind in ("focal", "distortion", "pose"):
            with self.subTest(kind=kind):
                renderer, formal = opencv_fixture()
                if kind == "focal":
                    formal["fy"] = 800.
                elif kind == "distortion":
                    formal["distortion"] = [0.]*12
                else:
                    formal["optical_to_frame"][0][3] = .02
                result = projection_check(renderer, formal, np.eye(4).tolist(), clock_aligned=True)
                self.assertFalse(result["passed"], result)
                self.assertGreater(result["max_error_px"], 2.)

    def test_readback_reads_camera_schema_without_formal_payload(self):
        renderer, _ = opencv_fixture()
        lens = renderer["activeLens"]
        prefix = "omni:lensdistortion:opencvPinhole:"
        attributes = {"omni:lensdistortion:model": "opencvPinhole", prefix+"imageSize": lens["image_size"]}
        attributes.update({prefix+key: lens[key] for key in ("fx", "fy", "cx", "cy")})
        names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
        attributes.update({prefix+key: value for key, value in zip(names, lens["coefficients"])})
        prim = SimpleNamespace(IsValid=lambda: True,
            GetAppliedSchemas=lambda: ["OmniLensDistortionOpenCvPinholeAPI"],
            GetAttribute=lambda name: SimpleNamespace(Get=lambda: attributes.get(name)))
        api = SimpleNamespace(robot_interface=SimpleNamespace(parameters={"camera": {"path": "/camera"}}))
        result = read_active_lens(api, "camera", stage=SimpleNamespace(GetPrimAtPath=lambda path: prim))
        self.assertEqual(result["coefficients"], lens["coefficients"])
        self.assertEqual(result["fx"], 1024.)
        attributes.pop(prefix+"s1")
        missing = read_active_lens(api, "camera", stage=SimpleNamespace(GetPrimAtPath=lambda path: prim))
        self.assertEqual(missing["status"], "unavailable")


class PauseAuditTests(unittest.TestCase):
    def test_pause_audit_anchors_to_owner_ack_not_a_later_sample(self):
        class Core:
            def __init__(self):
                self.physics_paused = False
                self.ui_builder = SimpleNamespace(my_world=SimpleNamespace(current_time=1.))
            def pause_physics(self):
                self.physics_paused = True
                self.ui_builder.my_world.current_time = 2.1  # A fault after ack at 2.0.
                return dict(clock="paused", confirmation="main_loop_timeline_commit", simulation_time_s=2., simulation_step=120)
            def resume_physics(self):
                self.physics_paused = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"diagnostics.jsonl"
            install_pause_diagnostics(SimpleNamespace(APICore=Core), path)
            api = Core()
            api.pause_physics()
            api.resume_physics()
            value = json.loads(path.read_text())
        self.assertEqual(value["before"]["time_s"], 2.)
        self.assertEqual(value["pause_transition_time_s"], 1.)
        self.assertFalse(value["passed"])
        self.assertAlmostEqual(value["simulation_time_delta_s"], .1)
        self.assertEqual(value["pause_boundary"], "owner_confirmed")


if __name__ == "__main__":
    unittest.main()
