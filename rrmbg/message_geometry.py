"""Boundary influence of exact max-plus count messages.

All matrices here are finite: no hard capacity or impossible separator state is
encoded in them. Constrained sequential schedules live in local_scheduler.py.
"""
from __future__ import annotations

import operator
import numpy as np

from .resource_chain import ChainInstance, block_tables


def _matrix(value):
    result = np.asarray(value, dtype=float)
    if result.ndim != 2 or min(result.shape) < 1 or not np.isfinite(result).all():
        raise ValueError("a nonempty finite matrix is required")
    return result


def maxplus_product(left, right):
    """Compose finite max-plus maps: (P Q)[i,k] = max_j(P[i,j]+Q[j,k])."""
    left, right = _matrix(left), _matrix(right)
    if left.shape[1] != right.shape[0]:
        raise ValueError("matrix inner dimensions must agree")
    return np.max(left[:, :, None] + right[None, :, :], axis=1)


def projective_diameter(matrix) -> float:
    """Maximum oscillation of row differences; zero iff additive rank one.

    This equals the largest Hilbert/projective distance between outputs of the
    associated max-plus map over all finite input messages. Rectangular matrices
    and a single row or column are supported.
    """
    matrix = _matrix(matrix)
    differences = matrix[:, None, :] - matrix[None, :, :]
    return float(np.max(np.ptp(differences, axis=2)))


def transfer_tables(instance: ChainInstance):
    """Return finite T[b,a,r] = max_l(A[b,l,r] - phi(a+l))."""
    counts = np.arange(instance.users_per_block + 1)
    costs = instance.penalty(counts[:, None] + counts[None, :])
    tables = block_tables(instance)
    return np.max(tables[:, None, :, :] - costs[None, :, :, None], axis=2)


def _product(matrices):
    result = matrices[0].copy()
    for matrix in matrices[1:]:
        result = maxplus_product(result, matrix)
    return result


def segment_transfer(instance: ChainInstance, start: int, stop: int):
    """Transfer through the nonempty half-open segment [start,stop)."""
    start, stop = operator.index(start), operator.index(stop)
    if not 0 <= start < stop <= instance.n_blocks:
        raise ValueError("require 0 <= start < stop <= number of blocks")
    segment = ChainInstance(instance.weights[start:stop], instance.eta,
                            instance.lam, instance.threshold)
    return _product(transfer_tables(segment))


def boundary_profiles(instance: ChainInstance, block: int, radius: int,
                      known_ends: bool = True):
    """Return L[a,l_root] and R[r_root,b] for the observed nonroot arms.

    Each profile includes every penalty on its arm, including the resource shared
    with the root, but no root rewards. Exterior contributions are not included.
    A known physical end restricts its external count to zero. Empty arms retain
    the boundary cost E(a,l)=-phi(a+l); their influence need not be zero.
    """
    block, radius = operator.index(block), operator.index(radius)
    if not 0 <= block < instance.n_blocks or radius < 0:
        raise ValueError("valid block and nonnegative radius are required")
    if not isinstance(known_ends, (bool, np.bool_)):
        raise TypeError("known_ends must be boolean")
    start, stop = max(0, block-radius), min(instance.n_blocks, block+radius+1)
    segment = ChainInstance(instance.weights[start:stop], instance.eta,
                            instance.lam, instance.threshold)
    tables = transfer_tables(segment)
    pivot = block-start
    counts = np.arange(instance.users_per_block+1)
    edge = -instance.penalty(counts[:, None]+counts[None, :])
    left = edge.copy() if pivot == 0 else maxplus_product(_product(tables[:pivot]), edge)
    right = edge.copy() if pivot == len(tables)-1 else maxplus_product(
        _product(tables[pivot+1:]), edge)
    if known_ends and start == 0:
        left = left[:1, :]
    if known_ends and stop == instance.n_blocks:
        right = right[:, :1]
    return left, right


def influence_bound(instance: ChainInstance, block: int, radius: int,
                    known_ends: bool = True) -> tuple[float, float]:
    """Return the two diameters whose sum bounds every root-advantage envelope."""
    left, right = boundary_profiles(instance, block, radius, known_ends)
    return projective_diameter(left), projective_diameter(right.T)


def nonlocal_pair(radius: int, coupling: float = .2, delta: float = .05,
                  dummy_reward: float = .9):
    """Same-size q=2 soft-penalty chains with indistinguishable local roots.

    Block count is 2*radius+3, root is radius+1, user 1, option LR (3).
    User 0 has only a positive L reward M>3J. User 1 has only LR rewards:
    J internally, J/2 at the right end and J/2 +/- delta at the left end.
    eta=0, lambda=J, threshold=2. Both endpoints are outside the root's radius.

    Dummy L is always optimal. After its fixed reward is removed, the objective
    is sum_b w_b*x_b - J*sum_b x_b*x_(b+1). The two exact root advantages are
    (-1)**(radius+1)*delta and its negative. All rewards remain in [0,1].
    """
    radius = operator.index(radius)
    coupling, delta, dummy_reward = map(float, (coupling, delta, dummy_reward))
    if (radius < 0 or not all(np.isfinite([coupling, delta, dummy_reward]))
            or not 0 < delta < coupling/2 or not 3*coupling < dummy_reward <= 1):
        raise ValueError("require K>=0, 0<delta<J/2 and 3J<M<=1")
    n_blocks = 2*radius+3
    weights = np.zeros((n_blocks, 2, 3))
    weights[:, 0, 0] = dummy_reward
    weights[:, 1, 2] = coupling
    weights[-1, 1, 2] = coupling/2
    high, low = weights.copy(), weights.copy()
    high[0, 1, 2], low[0, 1, 2] = coupling/2+delta, coupling/2-delta
    return (ChainInstance(high, lam=coupling, threshold=2),
            ChainInstance(low, lam=coupling, threshold=2))


def cut_reset_certificate(instance: ChainInstance, cut: int):
    """Best fixed interior count and its worst strict margin over boundaries.

    cut lies in 1,...,B-1. Return (count, margin, profile_diameter).
    A positive margin proves a fixed cut count and additive rank-one profile.
    """
    cut = operator.index(cut)
    if not 0 < cut < instance.n_blocks:
        raise ValueError("cut must be strictly inside the segment")
    matrices = transfer_tables(instance)
    counts = np.arange(instance.users_per_block+1)
    edge = -instance.penalty(counts[:, None]+counts[None, :])
    left = _product(matrices[:cut])
    right = maxplus_product(_product(matrices[cut:]), edge)
    scores = left[:, :, None]+right[None, :, :]
    margins = []
    for state in counts:
        other = np.delete(scores, state, axis=1)
        margins.append(float(np.min(scores[:, state, :]-np.max(other, axis=1))))
    state = int(np.argmax(margins))
    return state, margins[state], projective_diameter(np.max(scores, axis=1))


def two_block_reset_witness():
    """A robust two-block reset though neither one-block profile resets.

    eta=.18, lambda=.8, tau=2. Each single-block diameter is .44; the joint
    diameter is zero, and its fixed internal count 1 has margin .28.
    Perturbing all 12 rewards by at most .03 preserves positive joint margin
    (.28-8*.03=.04) and nonzero one-block diameters (.44-8*.03=.20).
    """
    return ChainInstance(
        [[[.4, .9, .1], [.9, .4, .1]], [[.4, .9, .1], [.9, .4, .1]]],
        eta=.18, lam=.8, threshold=2,
    )
