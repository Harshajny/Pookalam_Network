"""Renderer-only phyllotaxis. Fractal features never enter a classifier."""

from __future__ import annotations

import math

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def phyllotaxis_points(n: int, scale: float, rotation: float, cx: float, cy: float):
    pts = []
    for i in range(n):
        r = scale * math.sqrt(i + 1)
        theta = i * GOLDEN_ANGLE + rotation
        pts.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    return pts
