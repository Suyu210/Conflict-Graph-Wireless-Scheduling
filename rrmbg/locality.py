"""Exact max-sum messages and local certificates for weighted path graphs.

This module studies the hard-conflict, additive-weight model on a path. It does
not assume that the full CGWS candidate graph is a path or has correlation decay.
A message is the opportunity cost of excluding the neighboring endpoint of a
subpath. Its update is ``m_out = max(0, weight - m_in)``.
"""
from __future__ import annotations

import operator
from collections.abc import Sequence

import numpy as np


Weights = Sequence[float] | np.ndarray


def _weights_array(weights: Weights) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1:
        raise ValueError("weights must be a one-dimensional sequence")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("weights must be finite and nonnegative")
    return values


def _boundary(value: float, name: str) -> float:
    value = float(value)
    if np.isnan(value) or value < 0:
        raise ValueError(f"{name} must be nonnegative (positive infinity is allowed)")
    return value


def path_messages(
    weights: Weights,
    left_boundary: float = 0.0,
    right_boundary: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return left and right incoming messages, excluding each receiving vertex.

    ``left[i]`` summarizes vertices strictly to the left of ``i``; ``right[i]``
    summarizes vertices strictly to its right. The nonnegative boundary messages
    enter from outside the supplied path, so ``left[0] = left_boundary`` and
    ``right[-1] = right_boundary``. Zero represents a free physical endpoint.
    Positive infinity forces the adjacent endpoint to remain unselected, as when
    its exterior neighbor is fixed selected. Other finite boundary values are
    opportunity costs, not selection probabilities.

    Finite nonnegative weights need not be bounded by one. Time and storage are
    O(n); an empty path returns two empty arrays.
    """
    values = _weights_array(weights)
    left_cost = _boundary(left_boundary, "left_boundary")
    right_cost = _boundary(right_boundary, "right_boundary")
    left = np.empty(values.size, dtype=float)
    right = np.empty(values.size, dtype=float)
    message = left_cost
    for i, weight in enumerate(values):
        left[i] = message
        message = max(0.0, float(weight) - message)
    message = right_cost
    for i in range(values.size - 1, -1, -1):
        right[i] = message
        message = max(0.0, float(values[i]) - message)
    return left, right


def path_advantages(
    weights: Weights,
    left_boundary: float = 0.0,
    right_boundary: float = 0.0,
) -> np.ndarray:
    """Return exact forced-in minus forced-out optimum values for all vertices.

    Boundary costs are deducted when the corresponding endpoint is selected;
    exterior constants cancel in these differences. The result is
    ``D[i] = weights[i] - left[i] - right[i]``. A negative value favors exclusion;
    zero is a tie. Positive infinity at a boundary gives ``-inf`` for its forced-
    excluded endpoint. The signs do not define a joint selection rule in ties.
    """
    values = _weights_array(weights)
    left, right = path_messages(values, left_boundary, right_boundary)
    return values - left - right


def path_mwis_value(
    weights: Weights,
    left_boundary: float = 0.0,
    right_boundary: float = 0.0,
) -> float:
    """Return the exact maximum independent-set value by a two-state path DP.

    The endpoint penalties have the same meaning as in ``path_messages``. On a
    singleton both penalties apply to that one vertex. The empty set is feasible,
    so the optimum is nonnegative, including for an empty path. Time is O(n) and
    the dynamic program uses O(1) additional storage beyond input validation.
    """
    values = _weights_array(weights)
    left_cost = _boundary(left_boundary, "left_boundary")
    right_cost = _boundary(right_boundary, "right_boundary")
    excluded, included = 0.0, -np.inf
    for i, weight in enumerate(values):
        adjusted = float(weight)
        if i == 0:
            adjusted -= left_cost
        if i == values.size - 1:
            adjusted -= right_cost
        excluded, included = max(excluded, included), excluded + adjusted
    return float(max(excluded, included))


def local_advantage_interval(
    weights: Weights,
    root: int,
    radius: int,
    weight_upper: float = 1.0,
    known_ends: bool = True,
) -> tuple[float, float]:
    """Bound the root's exact advantage using only its radius-K path window.

    All weights must lie in ``[0, weight_upper]``. The bound also assumes every
    unknown exterior weight lies in this interval. At each cut edge, the unknown
    incoming max-sum message is consequently in ``[0, weight_upper]``. If a window
    reaches an actual path endpoint and ``known_ends`` is true, that endpoint's
    exterior message is exactly zero instead. With ``known_ends=False``, both
    array ends are treated as cuts into an unknown extension.

    Propagate each interval by
    ``[L, U] -> [max(0, w-U), max(0, w-L)]`` toward the root. Left and right
    messages exclude the root, whose advantage is ``w_root - left - right``.
    This deterministic certificate makes no independence or decay assumption.
    The returned interval encloses the free-end full-path advantage, nests as
    radius increases, and collapses for a full window with known endpoints.

    Validation scans O(n) weights; the message calculation uses O(min(n, K))
    time and O(1) additional storage. Bounds are mathematical real-arithmetic
    bounds, evaluated in floating point without outward rounding.
    """
    values = _weights_array(weights)
    root = operator.index(root)
    radius = operator.index(radius)
    upper = float(weight_upper)
    if not np.isfinite(upper) or upper < 0:
        raise ValueError("weight_upper must be finite and nonnegative")
    if np.any(values > upper):
        raise ValueError("weights exceed weight_upper")
    if not 0 <= root < values.size:
        raise IndexError("root must index a vertex in the path")
    if radius < 0:
        raise ValueError("radius must be nonnegative")

    lo = max(0, root - radius)
    hi = min(values.size - 1, root + radius)
    left_lo = 0.0
    left_hi = 0.0 if known_ends and lo == 0 else upper
    for i in range(lo, root):
        weight = float(values[i])
        left_lo, left_hi = max(0.0, weight - left_hi), max(0.0, weight - left_lo)

    right_lo = 0.0
    right_hi = 0.0 if known_ends and hi == values.size - 1 else upper
    for i in range(hi, root, -1):
        weight = float(values[i])
        right_lo, right_hi = max(0.0, weight - right_hi), max(0.0, weight - right_lo)

    weight = float(values[root])
    return weight - left_hi - right_hi, weight - left_lo - right_lo
