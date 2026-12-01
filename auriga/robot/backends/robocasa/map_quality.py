"""World-map helpers of the object table (robocasa.object_table): the validity rule of a world-map entry and the pixel
order of the published images.

Pure numpy: a world map is HxWx3 world metres, pixel-aligned with the published image (row 0 = top).
"""
from __future__ import annotations

import numpy as np

PIXEL_ORDER = "[row, col], row 0 = top of the published image"


def valid_world(world):
    """RPent's validity rule for a world-map entry: finite and not the all-zero placeholder."""
    world = np.asarray(world, float)
    return np.isfinite(world).all(axis=-1) & (np.abs(world.sum(axis=-1)) > 1e-6)
