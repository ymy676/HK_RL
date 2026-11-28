"""Stage 5 of the state pipeline: structured observation construction.

Public surface:

* :func:`make_spec` / :class:`ObservationSpec` -- the documented observation contract
  (shapes, bounds, feature order and per-feature documentation).
* :class:`ObservationBuilder` -- canonical state to fixed-shape numeric observation.
* :func:`~hk_rl_env.observation.spec.make_spec().describe` -- machine-readable feature
  table, used by the docs generator and by the tests.

There is deliberately no encoder, embedding or network here.
"""

from __future__ import annotations

from .builder import BuildStats, ObservationBuilder
from .geometry import (
    Box,
    center,
    edge_distance,
    intersection_area,
    nearest_point_delta,
    overlap_ratio,
)
from .normalization import categorical, one_hot, scaled
from .spec import FeatureSegment, ObservationSpec, make_spec

__all__ = [
    "ObservationBuilder",
    "ObservationSpec",
    "BuildStats",
    "FeatureSegment",
    "make_spec",
    "Box",
    "center",
    "edge_distance",
    "intersection_area",
    "nearest_point_delta",
    "overlap_ratio",
    "categorical",
    "one_hot",
    "scaled",
]