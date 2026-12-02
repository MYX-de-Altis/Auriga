"""SAM masks use the actual stored lens model without altering image pixels; the object_table tool reports a missing
saved observation or artifact, an unconfigured or failing SAM service and a malformed SAM reply as 'unavailable' with a
reason, and lets internal errors propagate."""
import base64
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from auriga.core.storage.store import Store
from auriga.perception.depth import segmented_surface
from auriga.perception.depth.segmented_surface import lift_mask, segmentation_masks
from auriga.runtime.tools.plugins.segmented_surface import make_tool


class SegmentedLensTests(unittest.TestCase):
    def test_distorted_mask_pixel_roundtrips_through_measured_lens(self):
        k = np.array([[300., 0., 320.], [0., 305., 240.], [0., 0., 1.]])
        d = np.array([.15, -.04, .003, -.002, .005, .001, -.002, .001, .0003, -.0002, .0001, .0002])
        mask = np.zeros((480, 640), bool)
        mask[120, 500] = True
        result = lift_mask(mask, np.full(mask.shape, .8), np.ones(mask.shape, bool), k, np.eye(4), d)
        point = np.array(result['centre_m'])
        projected, _ = cv2.projectPoints(point.reshape(1, 3), np.zeros(3), np.zeros(3), k, d)
        np.testing.assert_allclose(projected.reshape(2), [500., 120.], atol=.01)
        self.assertAlmostEqual(point[2], .8)
        naive = np.linalg.inv(k) @ [500., 120., 1.] * .8
        self.assertGreater(float(np.linalg.norm(point-naive)), .01)
        self.assertEqual(result['point_count'], 1)

    def test_zero_depth_and_invalid_mask_samples_are_not_fabricated(self):
        result = lift_mask(np.ones((2, 2), bool), np.zeros((2, 2)), np.ones((2, 2), bool), np.eye(3), np.eye(4), np.zeros(12))
        self.assertFalse(result['available'])
        self.assertEqual(result['point_count'], 0)

    def test_unknown_lens_vector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unsupported_or_nonfinite'):
            lift_mask(np.ones((2, 2), bool), np.ones((2, 2)), np.ones((2, 2), bool), np.eye(3), np.eye(4), [1., 2.])


WIDTH, HEIGHT = 4, 2
K = [[2., 0., 2.], [0., 2., 1.], [0., 0., 1.]]


def mask_b64(mask):
    return base64.b64encode(np.packbits(np.asarray(mask, bool).reshape(-1)).tobytes()).decode('ascii')


class Reply:
    """urlopen() stand-in: a context manager whose read() returns the SAM reply bytes."""
    def __init__(self, body):
        self.body = body if isinstance(body, bytes) else json.dumps(body).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


class ObjectTableToolTests(unittest.TestCase):
    """make_tool(runtime).handler against a real core Store holding a saved RGB-D frame."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(Path(temporary.name) / 'store', dict(run_id='run', episode_id='ep', env_instance_id='env',
                                                               env_generation=1))
        self.addCleanup(self.store.close)
        depth = np.full((HEIGHT, WIDTH), .5, np.float32)
        stream = io.BytesIO()
        np.savez(stream, depth=depth, valid=np.ones((HEIGHT, WIDTH), bool))
        self.frame = dict(width=WIDTH, height=HEIGHT, rgb_ref=self.store.put_artifact(b'rgb', 'rgb', 'image/png'),
                          depth_ref=self.store.put_artifact(stream.getvalue(), 'depth', 'application/octet-stream'),
                          depth_kind='z', depth_unit='m', depth_shape=[HEIGHT, WIDTH], depth_clip_m=[.01, 5.])
        self.sam = SimpleNamespace(sam_endpoint=None, sam_timeout_s=5.)

        def camera(identity, observation_id, camera_id):
            if observation_id != 'obs-1':
                raise KeyError(observation_id)          # how the core Store reports an unknown record
            return dict(frame=self.frame, K=K, T=np.eye(4).tolist(), D=[], reference_frame_id='base_link')
        self.runtime = SimpleNamespace(identity={}, store=self.store, geometry=SimpleNamespace(camera=camera),
                                       config=SimpleNamespace(robocoliseum=self.sam))
        self.tool = make_tool(self.runtime)

    def call(self, observation_id='obs-1', **extra):
        args = dict(observation_id=observation_id, camera_id='head', labels=['cup'], **extra)
        return self.tool.handler(None, args, {})

    def base(self, observation_id='obs-1'):
        return dict(observation_id=observation_id, camera_id='head', physical_steps_executed=0,
                    geometry_scope='visible mask surface only; no hidden object pose or task success')

    def test_saved_observation_failures_and_missing_service_stay_unavailable(self):
        # sam_endpoint null (the Season II evaluated configuration): resolved, validated, then not configured.
        self.assertEqual(self.call().data, dict(self.base(), status='unavailable', reason='sam_service_not_configured'))
        self.assertEqual(self.call('obs-unknown').data,
                         dict(self.base('obs-unknown'), status='unavailable', reason="'obs-unknown'"))
        for field, reference in (('depth_ref', 'artifact:missing-depth'), ('rgb_ref', 'artifact:missing-rgb')):
            with self.subTest(field=field):
                self.frame[field], saved = reference, self.frame[field]
                self.assertEqual(self.call().data, dict(self.base(), status='unavailable',
                                                        reason=repr(reference.removeprefix('artifact:'))))
                self.frame[field] = saved
        self.frame['depth_kind'] = 'range'
        self.assertEqual(self.call().data['reason'], 'invalid_depth_semantics')

    def test_malformed_sam_reply_is_unavailable_with_a_reason(self):
        self.sam.sam_endpoint = 'http://sam.invalid'
        ok = dict(status='ok', image_size=[WIDTH, HEIGHT])
        cases = ((b'not json', 'Expecting value'),
                 ([], 'segmentation_reply_malformed:AttributeError:'),
                 (dict(ok, phrases=[dict(phrase='cup', instances=[dict(score=.9)])]),
                  "segmentation_reply_malformed:KeyError:'mask_b64'"),
                 (dict(ok, phrases=[dict(phrase='cup', instances=[dict(mask_b64='***', score=.9)])]),
                  'segmentation_reply_malformed:Error:'),
                 (dict(ok, phrases=[dict(phrase='cup', instances=5)]), 'segmentation_reply_malformed:TypeError:'),
                 (dict(ok, phrases=['cup']), 'segmentation_reply_malformed:AttributeError:'),
                 (dict(status='ok', image_size=[HEIGHT, WIDTH]), 'segmentation_image_or_status_mismatch'),
                 (dict(ok, phrases=[dict(phrase='bowl', instances=[])]), 'segmentation_label_mismatch'),
                 (dict(ok, phrases=[dict(phrase='cup', instances=[dict(mask_b64='', score=.9)])]),
                  'segmentation_mask_truncated'))
        for reply, reason in cases:
            with self.subTest(reason=reason), patch.object(segmented_surface.urllib.request, 'urlopen',
                                                           return_value=Reply(reply)):
                data = self.call().data
                self.assertEqual((data['status'], data['physical_steps_executed']), ('unavailable', 0))
                self.assertTrue(data['reason'].startswith(reason), data['reason'])
        with patch.object(segmented_surface.urllib.request, 'urlopen', side_effect=OSError('connection refused')):
            self.assertEqual(self.call().data['reason'], 'connection refused')

    def test_wellformed_reply_is_lifted_and_internal_errors_propagate(self):
        self.sam.sam_endpoint = 'http://sam.invalid'
        mask = np.zeros((HEIGHT, WIDTH), bool)
        mask[1, 3] = True
        reply = dict(status='ok', image_size=[WIDTH, HEIGHT], phrases=[dict(phrase='cup', instances=[
            dict(mask_b64=mask_b64(mask), score=.8)])])
        with patch.object(segmented_surface.urllib.request, 'urlopen', return_value=Reply(reply)) as urlopen:
            data = self.call(max_per_label=1).data
        self.assertEqual(urlopen.call_args.args[0].full_url, 'http://sam.invalid/segment')
        self.assertEqual((data['status'], data['frame_id'], len(data['surfaces'])), ('available', 'base_link', 1))
        surface = data['surfaces'][0]
        self.assertEqual((surface['label'], surface['mask_confidence'], surface['point_count']), ('cup', .8, 1))
        np.testing.assert_allclose(surface['centre_m'], [.25, 0., .5])
        # A Harness defect inside the lift (here a TypeError) is not reported as an unavailable service.
        with patch.object(segmented_surface.urllib.request, 'urlopen', return_value=Reply(reply)), \
                patch.object(segmented_surface, 'lift_mask', side_effect=TypeError('internal_defect')):
            with self.assertRaisesRegex(TypeError, 'internal_defect'):
                self.call(max_per_label=2)

    def test_segmentation_masks_decodes_packed_masks_in_reply_order(self):
        first, second = np.eye(HEIGHT, WIDTH, dtype=bool), np.ones((HEIGHT, WIDTH), bool)
        reply = dict(status='ok', image_size=[WIDTH, HEIGHT], phrases=[
            dict(phrase='cup', instances=[dict(mask_b64=mask_b64(first), score=.9),
                                          dict(mask_b64=mask_b64(second), score=.4)]),
            dict(phrase='lid', instances=[dict(mask_b64=mask_b64(second), score=.7)])])
        masks = segmentation_masks(reply, ['cup', 'lid'], 1, WIDTH, HEIGHT)
        self.assertEqual([(phrase, score) for phrase, score, _ in masks], [('cup', .9), ('lid', .7)])
        np.testing.assert_array_equal(masks[0][2], first)
        self.assertEqual(segmentation_masks(dict(status='ok', image_size=[2, 1], phrases=[dict(
            phrase='cup', instances=[dict(mask_b64='gA==', score=.9)])]), ['cup'], 5, 2, 1)[0][2].tolist(), [[True, False]])


if __name__ == '__main__':
    unittest.main()
