"""Sequential local decisions with conditional resource-count certificates.

The chain model is unchanged: one option per user, shared resources, and finite
convex load penalties. Allowed-option masks carry every earlier decision into
later messages. Exactness and loss bounds refer to real arithmetic; numerical
checks use ordinary floating point without outward rounding.
"""
from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np

from .resource_chain import ChainInstance, _boundary_values, evaluate_assignment


TOL = 1e-10
OPTION_ORDER = (3, 1, 2)


@dataclass(frozen=True)
class Decision:
    block: int
    user: int
    option: int
    radius: int
    lower: float
    upper: float
    selected: bool
    loss_bound: float
    blocks_visited: int
    evaluated_radii: tuple[int, ...]
    sign_certified: bool
    full_window: bool


@dataclass(frozen=True)
class ScheduleResult:
    choices: np.ndarray
    objective: float
    loss_bound: float | None
    decisions: tuple[Decision, ...] = ()
    full_fallback_count: int = 0
    blocks_visited: int = 0
    method: str = ""

    @property
    def decision_count(self) -> int:
        return len(self.decisions)

    @property
    def max_radius(self) -> int:
        return max((d.radius for d in self.decisions), default=0)


def _allowed(instance: ChainInstance, allowed: np.ndarray | None) -> np.ndarray:
    shape = (*instance.weights.shape[:2], 4)
    if allowed is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(allowed)
    if mask.shape != shape or mask.dtype != np.dtype(bool):
        raise ValueError("allowed must be a boolean array of shape (blocks, users, 4)")
    if np.any(~np.any(mask, axis=2)):
        raise ValueError("every user must have at least one allowed option")
    return mask.copy()


def _block_table(weights: np.ndarray, allowed: np.ndarray, trace: bool = False):
    """Count-conditioned rewards, optionally retaining per-user predecessors."""
    q = len(weights)
    table = np.full((q + 1, q + 1), -np.inf)
    table[0, 0] = 0.0
    parents = np.full((q, q + 1, q + 1), -1, dtype=np.int8) if trace else None
    for user, rewards in enumerate(weights):
        updated = np.full_like(table, -np.inf)
        for option in (3, 1, 2, 0):
            if not allowed[user, option]:
                continue
            left, right = int(option in (1, 3)), int(option in (2, 3))
            reward = 0.0 if option == 0 else rewards[option - 1]
            target = updated[left:left + user + 1, right:right + user + 1]
            proposal = table[:user + 1, :user + 1] + reward
            if trace:
                witness = parents[user, left:left + user + 1, right:right + user + 1]
                witness[proposal > target] = option
            np.maximum(target, proposal, out=target)
        table = updated
    return table, parents


def constrained_block_tables(instance: ChainInstance, allowed: np.ndarray | None = None) -> np.ndarray:
    """Build exact tables under allowed choices in O(B*q**3) time."""
    mask = _allowed(instance, allowed)
    return np.array([_block_table(weights, permitted)[0]
                     for weights, permitted in zip(instance.weights, mask)])


def exact_constrained_value(instance: ChainInstance, allowed: np.ndarray | None = None) -> float:
    """Exact full-chain optimum conditional on a nonempty allowed mask."""
    return float(_boundary_values(instance, constrained_block_tables(instance, allowed))[0, 0])


def exact_schedule(instance: ChainInstance, allowed: np.ndarray | None = None) -> ScheduleResult:
    """Solve once by chain dynamic programming and recover a full assignment.

    This reference is not sequential forced-branch enumeration. Block tables
    cost O(B*q**3); forward chain messages and their predecessors cost O(B*q**2).
    Reconstructing each block's choices costs O(q**3). Total time is O(B*q**3),
    and storage is O(B*q**2 + q**3), including the tables and local traceback.
    """
    mask = _allowed(instance, allowed)
    tables = constrained_block_tables(instance, mask)
    q, b_count = instance.users_per_block, instance.n_blocks
    counts = np.arange(q + 1)
    cost = instance.penalty(counts[:, None] + counts[None, :])
    predecessor = np.full((b_count, q + 1), -1, dtype=int)
    left_load = np.empty((b_count, q + 1), dtype=int)
    scores = tables[0] - cost[0, :, None]
    left_load[0] = np.argmax(scores, axis=0)
    message = np.max(scores, axis=0)
    for block in range(1, b_count):
        incoming = message[:, None] - cost
        previous = np.argmax(incoming, axis=0)
        scores = tables[block] + np.max(incoming, axis=0)[:, None]
        left_load[block] = np.argmax(scores, axis=0)
        predecessor[block] = previous[left_load[block]]
        message = np.max(scores, axis=0)
    final_values = message - cost[:, 0]
    right = int(np.argmax(final_values))
    optimum = float(final_values[right])
    choices = np.empty(instance.weights.shape[:2], dtype=int)
    for block in range(b_count - 1, -1, -1):
        left = int(left_load[block, right])
        previous_right = int(predecessor[block, right])
        _, parents = _block_table(instance.weights[block], mask[block], trace=True)
        for user in range(q - 1, -1, -1):
            option = int(parents[user, left, right])
            if option < 0:
                raise AssertionError("Traceback reached an impossible count state")
            choices[block, user] = option
            left -= int(option in (1, 3))
            right -= int(option in (2, 3))
        right = previous_right
    objective = evaluate_assignment(instance, choices)
    if not np.isclose(objective, optimum, atol=TOL, rtol=1e-12):
        raise AssertionError("Recovered assignment disagrees with its DP value")
    return ScheduleResult(choices, objective, 0.0, method="exact_dp")


def _envelope(instance, tables, selected, excluded, block, radius):
    start = max(0, block - radius)
    stop = min(instance.n_blocks, block + radius + 1)
    window = tables[start:stop].copy()
    window[block - start] = selected
    included_values = _boundary_values(instance, window)
    window[block - start] = excluded
    differences = included_values - _boundary_values(instance, window)
    if start == 0:
        differences = differences[:1, :]
    if stop == instance.n_blocks:
        differences = differences[:, :1]
    return float(np.min(differences)), float(np.max(differences)), stop - start


def local_schedule(
    instance: ChainInstance,
    radius_cap: int | None = None,
    allowed: np.ndarray | None = None,
) -> ScheduleResult:
    """Fix users in block/user order, testing LR, L, then R against exclusion.

    None expands windows through radii 0,1,2,4,... until a strict sign is known
    or the whole chain is observed. An integer cap ends expansion at that radius
    and chooses by the envelope midpoint (ties select the candidate). If only
    one user option remains, it is fixed without a branch comparison.

    A chosen-in branch loses at most max(0,-lower); chosen-out loses at most
    max(0,upper). Midpoint choices minimize these two bounds and incur no more
    than half the interval width. Their sum bounds initial optimum minus final
    schedule value by telescoping the conditional optima after each decision.
    Masks are copied, so callers' inputs are unchanged.

    blocks_visited counts block-table visits over BOTH conditional message
    sweeps at every evaluated radius. It excludes table construction and is an
    information-work proxy, not measured runtime. full_fallback_count counts
    decisions whose final window covers the whole chain, including single-block
    cases. At most 3*B*q decisions give O(B**2*q**4) worst-case time; exact DP is
    the more efficient full-information reference for this chain model.
    """
    if radius_cap is not None:
        radius_cap = operator.index(radius_cap)
        if radius_cap < 0:
            raise ValueError("radius_cap must be nonnegative")
    mask = _allowed(instance, allowed)
    tables = constrained_block_tables(instance, mask)
    decisions = []
    for block in range(instance.n_blocks):
        max_radius = max(block, instance.n_blocks - 1 - block)
        cap = max_radius if radius_cap is None else min(radius_cap, max_radius)
        for user in range(instance.users_per_block):
            for option in OPTION_ORDER:
                if np.count_nonzero(mask[block, user]) == 1:
                    break
                if not mask[block, user, option]:
                    continue
                included_mask = mask[block].copy()
                included_mask[user] = False
                included_mask[user, option] = True
                excluded_mask = mask[block].copy()
                excluded_mask[user, option] = False
                selected_table = _block_table(instance.weights[block], included_mask)[0]
                excluded_table = _block_table(instance.weights[block], excluded_mask)[0]
                radius, visited, radii = 0, 0, []
                while True:
                    lower, upper, length = _envelope(
                        instance, tables, selected_table, excluded_table, block, radius
                    )
                    radii.append(radius)
                    visited += 2 * length
                    certified = lower > TOL or upper < -TOL
                    if certified or radius == cap:
                        break
                    radius = min(cap, max(1, 2 * radius))
                selected = (lower + upper) / 2 >= 0
                loss = max(0.0, -lower) if selected else max(0.0, upper)
                mask[block] = included_mask if selected else excluded_mask
                tables[block] = selected_table if selected else excluded_table
                decisions.append(Decision(
                    block, user, option, radius, lower, upper, selected, loss,
                    visited, tuple(radii), certified, radius == max_radius,
                ))
    if np.any(np.sum(mask, axis=2) != 1):
        raise AssertionError("Every user must finish with one fixed option")
    choices = np.argmax(mask, axis=2)
    return ScheduleResult(
        choices, evaluate_assignment(instance, choices),
        float(sum(d.loss_bound for d in decisions)), tuple(decisions),
        sum(d.full_window for d in decisions), sum(d.blocks_visited for d in decisions),
        "adaptive_local" if radius_cap is None else f"local_cap_{radius_cap}",
    )


def reward_greedy(instance: ChainInstance) -> ScheduleResult:
    """Choose each user's largest raw reward, ignoring resource penalties.

    This equals global reward ordering with only per-user exclusion. Off wins
    an all-zero reward tie. It is a simple feasible reward-only baseline.
    """
    rewards = np.concatenate((np.zeros((*instance.weights.shape[:2], 1)),
                              instance.weights), axis=2)
    choices = np.argmax(rewards, axis=2)
    return ScheduleResult(choices, evaluate_assignment(instance, choices), None,
                          method="reward_greedy")


def marginal_greedy(instance: ChainInstance) -> ScheduleResult:
    """Repeatedly choose the largest positive full-objective marginal gain.

    Start with all users off; after selection a user cannot switch options.
    Marginal gains include both pair and aggregate penalties. The vectorized scan
    costs O((B*q)**2) time and is a correctness baseline, not an optimized heap
    implementation. No approximation guarantee is claimed.
    """
    choices = np.zeros(instance.weights.shape[:2], dtype=int)
    loads = np.zeros(instance.n_blocks + 1, dtype=int)
    available = np.ones(instance.weights.shape[:2], dtype=bool)
    while True:
        delta = instance.penalty(loads + 1) - instance.penalty(loads)
        left, right = delta[:-1, None], delta[1:, None]
        gains = np.stack((instance.weights[:, :, 2] - left - right,
                          instance.weights[:, :, 0] - left,
                          instance.weights[:, :, 1] - right), axis=2)
        gains[~available] = -np.inf
        # C-order flattening preserves block/user order, followed by LR,L,R.
        flat = int(np.argmax(gains))
        if gains.flat[flat] <= 0:
            break
        block, user, index = np.unravel_index(flat, gains.shape)
        option = OPTION_ORDER[index]
        choices[block, user] = option
        available[block, user] = False
        if option in (1, 3):
            loads[block] += 1
        if option in (2, 3):
            loads[block + 1] += 1
    return ScheduleResult(choices, evaluate_assignment(instance, choices), None,
                          method="marginal_greedy")
