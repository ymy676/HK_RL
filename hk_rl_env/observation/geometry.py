"""Axis-aligned box geometry used by the observation builder.

Everything here works on the producer convention: ``x``/``y`` is the world-space
bottom-left corner of an axis-aligned rectangle and ``w``/``h`` its size.  That
convention is stated in the mod README and implemented by every block the mod writes
(``PlayerStateReader``, ``BossStateReader``, ``ThreatSystem``, ``TerrainSystem``), so
the helpers below are exact rather than approximate.

Nothing here invents geometry: an unreadable box (a ``NaN`` corner) yields ``0.0`` for
derived quantities, and the caller records the missing field in the validity bitmask.
"""

from __future__ import annotations

import math
from typing import Iterable

__all__ = [
    "Box",
    "center",
    "is_valid_box",
    "intersection_area",
    "overlap_ratio",
    "edge_distance",
    "nearest_point_delta",
    "contains_point",
]

#: ``(x, y, w, h)`` -- bottom-left corner plus size, all in world units.
Box = tuple[float, float, float, float]


def is_valid_box(box: Box | None) -> bool:
    if box is None:
        return False
    x, y, w, h = box
    return not any(math.isnan(v) for v in (x, y, w, h))


def center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return (x + w / 2.0, y + h / 2.0)


def intersection_area(a: Box, b: Box) -> float:
    """Area of the intersection of two boxes; 0.0 when they do not overlap."""
    if not is_valid_box(a) or not is_valid_box(b):
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = min(ax + aw, bx + bw) - max(ax, bx)
    dy = min(ay + ah, by + bh) - max(ay, by)
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return dx * dy


def overlap_ratio(a: Box, b: Box) -> float:
    """Intersection area divided by ``b``'s area, clipped to [0, 1].

    The reference box is the second argument so the meaning is explicit at the call
    site: ``overlap_ratio(threat_box, player_box)`` is "how much of the player this
    threat covers".
    """
    if not is_valid_box(a) or not is_valid_box(b):
        return 0.0
    _, _, bw, bh = b
    denominator = bw * bh
    if denominator <= 0.0:
        return 0.0
    return min(1.0, max(0.0, intersection_area(a, b) / denominator))


def edge_distance(a: Box, b: Box) -> float:
    """Shortest distance between two boxes; 0.0 when they touch or overlap."""
    if not is_valid_box(a) or not is_valid_box(b):
        return 0.0
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(bx - (ax + aw), ax - (bx + bw), 0.0)
    dy = max(by - (ay + ah), ay - (by + bh), 0.0)
    return math.hypot(dx, dy)


def nearest_point_delta(box: Box, point: tuple[float, float]) -> tuple[float, float]:
    """``point - clamp(point, box)``: the vector from the closest point on ``box``.

    Zero when the point is inside the box.  Used to expose "how far and in which
    direction is the nearest part of this wall", which is the geometry a movement or
    collision reasoner needs, without asserting anything about the wall's semantics.
    """
    if not is_valid_box(box) or any(math.isnan(v) for v in point):
        return (0.0, 0.0)
    x, y, w, h = box
    px, py = point
    cx = min(max(px, x), x + w)
    cy = min(max(py, y), y + h)
    return (px - cx, py - cy)


def contains_point(box: Box, point: tuple[float, float]) -> bool:
    if not is_valid_box(box) or any(math.isnan(v) for v in point):
        return False
    x, y, w, h = box
    px, py = point
    return x <= px <= x + w and y <= py <= y + h


def bounding_box(boxes: Iterable[Box]) -> Box | None:
    """Union AABB of several boxes, or None when none are valid."""
    valid = [b for b in boxes if is_valid_box(b)]
    if not valid:
        return None
    x0 = min(b[0] for b in valid)
    y0 = min(b[1] for b in valid)
    x1 = max(b[0] + b[2] for b in valid)
    y1 = max(b[1] + b[3] for b in valid)
    return (x0, y0, x1 - x0, y1 - y0)