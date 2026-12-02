"""Lift model-selected SAM masks using only a saved formal RGB-D observation.

The SAM HTTP contract is shared with Auriga-Robocasa. No native scene or evaluator
query is involved. Results describe visible surfaces, not complete object poses.
"""
import base64
import binascii
import json
import urllib.request

import numpy as np

from ...core.contracts import digest
from .depth_capture import validate_depth_archive


def lift_mask(mask, depth, valid, k, transform, distortion=None):
    """Return visible surface bounds in the calibrated reference frame, metres."""
    if mask.shape != depth.shape or mask.shape != valid.shape:
        raise ValueError('segmentation_depth_shape_mismatch')
    rows, cols = np.nonzero(mask & valid & np.isfinite(depth) & (depth > 0))
    if not len(rows):
        return dict(available=False, reason='mask_has_no_valid_depth', point_count=0)
    z = depth[rows, cols]
    from .depth_geometry import _unproject
    coefficients = np.asarray([] if distortion is None else distortion, dtype=float)
    if coefficients.ndim != 1 or coefficients.size not in (0, 4, 5, 8, 12, 14) or not np.isfinite(coefficients).all():
        raise ValueError('unsupported_or_nonfinite_opencv_distortion')
    camera = dict(K=np.asarray(k, dtype=float), D=coefficients, T=np.asarray(transform, dtype=float))
    # Mask pixels remain in the original distorted RGB raster. Invert the
    # same observation's lens model before multiplying by optical-axis depth.
    points = _unproject(camera, np.stack((cols, rows), axis=1), z)
    centre = np.median(points, axis=0)
    low, high = points.min(axis=0), points.max(axis=0)
    return dict(available=True, centre_m=centre.tolist(), min_m=low.tolist(), max_m=high.tolist(),
                extent_m=(high-low).tolist(), point_count=len(points),
                centroid_pixel_xy=[float(np.median(cols)), float(np.median(rows))])


def segmentation_masks(answer, labels, max_per_label, width, height):
    """Decode a SAM /segment reply into [(phrase, score, mask)], in reply order.

    answer: the decoded JSON reply, {status:'ok', image_size:[width, height], phrases:[{phrase, instances:[{mask_b64,
    score}]}]}; mask_b64 is the bit-packed (numpy.packbits) row-major mask of the RGB raster.
    labels: the phrases requested from SAM; every reply phrase must be one of them.
    max_per_label: instances kept per phrase (count); later instances are ignored.
    width, height: the RGB raster of the saved observation, pixels.
    Returns mask as a bool array of shape (height, width) and score as SAM sent it (match confidence, [0,1]).

    A reply of the wrong status or image size, an unrequested phrase or a truncated mask raises ValueError with that
    reason. A reply that is not this shape at all (a missing key, a wrong JSON type, invalid base64) raises
    ValueError('segmentation_reply_malformed:<error type>:<error>'). The object_table tool reports either as status
    'unavailable' with the reason.

    >>> segmentation_masks({'status': 'ok', 'image_size': [2, 1], 'phrases': [{'phrase': 'cup', 'instances': [
    ...     {'mask_b64': 'gA==', 'score': .9}]}]}, ['cup'], 5, 2, 1)[0][2].tolist()
    [[True, False]]
    """
    try:
        if answer.get('status') != 'ok' or answer.get('image_size') != [width, height]:
            raise ValueError('segmentation_image_or_status_mismatch')
        masks, count = [], height * width
        for phrase in answer.get('phrases', []):
            if phrase.get('phrase') not in labels:
                raise ValueError('segmentation_label_mismatch')
            for instance in phrase.get('instances', [])[:max_per_label]:
                bits = np.unpackbits(np.frombuffer(base64.b64decode(instance['mask_b64'], validate=True), dtype=np.uint8))
                if bits.size < count:
                    raise ValueError('segmentation_mask_truncated')
                masks.append((phrase['phrase'], instance['score'], bits[:count].reshape(height, width).astype(bool)))
        return masks
    except (AttributeError, KeyError, TypeError, binascii.Error) as error:
        raise ValueError(f'segmentation_reply_malformed:{type(error).__name__}:{error}') from error


def segment_and_lift(geometry, identity, store, args, *, sam_endpoint, sam_timeout_s):
    """基于已保存的正式 RGB-D 观测执行 SAM 分割并反投影可见表面，返回纯结构化字典。"""
    base = dict(observation_id=args['observation_id'], camera_id=args['camera_id'],
                physical_steps_executed=0, geometry_scope='visible mask surface only; no hidden object pose or task success')

    def unavailable(error):
        return dict(base, status='unavailable', reason=str(error)[:200])

    # 已保存观测校验：未知观测/标定/产物或元数据异常返回 status='unavailable' 及原因。
    try:
        camera = geometry.camera(identity, args['observation_id'], args['camera_id'])
        frame = camera['frame']
        if frame.get('depth_available') is False:
            return dict(base, status='unavailable', reason=frame['depth_unavailable_reason'])
        _, depth_bytes = store.resolve_artifact(frame['depth_ref'])
        depth, valid = validate_depth_archive(depth_bytes, frame)
        _, rgb = store.resolve_artifact(frame['rgb_ref'])
        if not sam_endpoint:
            return dict(base, status='unavailable', reason='sam_service_not_configured')
    except (ValueError, KeyError, OSError, TypeError) as error:
        return unavailable(error)
    # SAM 服务调用：传输失败、响应格式错误或无效深度/畸变返回 unavailable，其余内部异常直接抛出。
    try:
        key = digest([frame['rgb_ref'], frame['depth_ref'], args])
        cached = store.read_state('segmented_surface', key)
        if cached is not None:
            return cached
        body = dict(image_b64=base64.b64encode(rgb).decode('ascii'), phrases=args['labels'],
                    threshold=args.get('score_threshold', .5), max_per_phrase=args.get('max_per_label', 5),
                    max_queue_s=sam_timeout_s)
        request = urllib.request.Request(sam_endpoint.rstrip('/')+'/segment',
            data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}, method='POST')
        with urllib.request.urlopen(request, timeout=sam_timeout_s) as response:
            answer = json.loads(response.read())
        masks = segmentation_masks(answer, args['labels'], args.get('max_per_label', 5), frame['width'],
                                   frame['height'])
        distortion = camera.get('D')
        surfaces = [dict(label=phrase, mask_confidence=score,
                         **lift_mask(mask, depth, valid, camera['K'], camera['T'], distortion))
                    for phrase, score, mask in masks]
        result = dict(base, status='available', frame_id=camera['reference_frame_id'], surfaces=surfaces)
        store.set_state('segmented_surface', key, result)
        return result
    except (ValueError, OSError) as error:
        return unavailable(error)
