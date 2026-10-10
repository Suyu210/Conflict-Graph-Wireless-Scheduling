"""Exact resource-count messages for a chain of scheduling blocks.

Each block has q distinct users. A user chooses off, L, R, or LR, using neither,
the left, the right, or both adjacent resources. At most one option is chosen per
user. All resource loads incur the same convex penalty. This tractable model
retains shared resources and aggregate interference without assuming decay.
"""
from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np


Forced = tuple[int, int, int, bool]


@dataclass(frozen=True)
class ChainInstance:
    """Weights have shape (blocks, users_per_block, 3), ordered L, R, LR.

    ``threshold`` may be any finite nonnegative real number. A resource carrying
    k actions costs eta*k*(k-1)/2 + lam*max(0, k-threshold)**2. Weights and penalty
    parameters are finite and nonnegative. The copied weight array is read-only.
    """

    weights: np.ndarray
    eta: float = 0.0
    lam: float = 0.0
    threshold: float = 2.0

    def __post_init__(self):
        values = np.array(self.weights, dtype=float, copy=True)
        if values.ndim != 3 or values.shape[2] != 3 or min(values.shape[:2]) < 1:
            raise ValueError("weights must have shape (B, q, 3), with B and q positive")
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("weights must be finite and nonnegative")
        values.setflags(write=False)
        object.__setattr__(self, "weights", values)
        for name in ("eta", "lam", "threshold"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            object.__setattr__(self, name, value)

    @property
    def n_blocks(self) -> int:
        return self.weights.shape[0]

    @property
    def users_per_block(self) -> int:
        return self.weights.shape[1]

    def penalty(self, load):
        """Evaluate the resource penalty for a nonnegative integer load."""
        k = np.asarray(load)
        if not np.issubdtype(k.dtype, np.integer) or np.any(k < 0):
            raise ValueError("load must contain nonnegative integers")
        k = k.astype(float)
        return self.eta * k * (k - 1) / 2 + self.lam * np.maximum(
            0.0, k - self.threshold
        ) ** 2


def _candidate(instance: ChainInstance, block, user, option):
    block, user, option = map(operator.index, (block, user, option))
    if not 0 <= block < instance.n_blocks:
        raise IndexError("block must index an existing block")
    if not 0 <= user < instance.users_per_block:
        raise IndexError("user must index a user within its block")
    if option not in (1, 2, 3):
        raise ValueError("option must be 1 (L), 2 (R), or 3 (LR)")
    return block, user, option


def _forced(instance: ChainInstance, forced: Forced | None):
    if forced is None:
        return None
    if len(forced) != 4:
        raise ValueError("forced must be (block, user, option, selected)")
    block, user, option = _candidate(instance, *forced[:3])
    selected = forced[3]
    if not isinstance(selected, (bool, np.bool_)):
        raise TypeError("selected must be a boolean")
    return block, user, option, bool(selected)


def _count(value, q: int, name: str) -> int:
    value = operator.index(value)
    if not 0 <= value <= q:
        raise ValueError(f"{name} must lie between 0 and users_per_block")
    return value


def block_tables(instance: ChainInstance, forced: Forced | None = None) -> np.ndarray:
    """Return maximum block rewards conditional on exact left/right loads.

    The result A has shape (B, q+1, q+1). Impossible entries equal -infinity;
    resource penalties are applied later, after combining adjacent blocks.
    Forced exclusion removes only the given option, leaving the user's other
    options and off available. Building the tables costs O(B*q**3) time and
    O(B*q**2) storage, using a user-by-user dynamic program rather than 4**q
    enumeration.
    """
    forced = _forced(instance, forced)
    q = instance.users_per_block
    tables = np.full((instance.n_blocks, q + 1, q + 1), -np.inf)
    for b, weights in enumerate(instance.weights):
        table = np.full((q + 1, q + 1), -np.inf)
        table[0, 0] = 0.0
        for u, rewards in enumerate(weights):
            options = range(4)
            if forced is not None and forced[:2] == (b, u):
                option, selected = forced[2:]
                options = [option] if selected else [o for o in range(4) if o != option]
            updated = np.full_like(table, -np.inf)
            for option in options:
                left = int(option in (1, 3))
                right = int(option in (2, 3))
                reward = 0.0 if option == 0 else rewards[option - 1]
                target = updated[left:left + u + 1, right:right + u + 1]
                np.maximum(target, table[:u + 1, :u + 1] + reward, out=target)
            table = updated
        tables[b] = table
    return tables


def _boundary_values(instance: ChainInstance, tables: np.ndarray) -> np.ndarray:
    """Maximize the window objective for every pair of external loads.

    Rows index left external loads and columns right external loads. An exterior
    assignment contributes additional constant terms, which are not included.
    Count messages have q+1 states. Propagating all left boundaries together
    takes O(B*q**3) time and O(q**3) temporary storage after table construction.
    """
    counts = np.arange(instance.users_per_block + 1)
    cost = instance.penalty(counts[:, None] + counts[None, :])
    # axes: left external count, first block left count, first block right count
    message = np.max(tables[0][None, :, :] - cost[:, :, None], axis=1)
    for table in tables[1:]:
        # Eliminate previous right count, then this block's left count.
        incoming = np.max(message[:, :, None] - cost[None, :, :], axis=1)
        message = np.max(incoming[:, :, None] + table[None, :, :], axis=1)
    return np.max(message[:, :, None] - cost[None, :, :], axis=1)


def exact_value(
    instance: ChainInstance,
    forced: Forced | None = None,
    left_count: int = 0,
    right_count: int = 0,
) -> float:
    """Return the exact optimum, including every resource's penalty once.

    External counts are the number of actions selected in the neighboring
    exterior block that use the boundary resource. Boundary-resource penalties
    are included even if all internal users choose off. The default zero counts
    represent physical chain endpoints. No exterior rewards or other exterior
    resource penalties are included.
    """
    left = _count(left_count, instance.users_per_block, "left_count")
    right = _count(right_count, instance.users_per_block, "right_count")
    return float(_boundary_values(instance, block_tables(instance, forced))[left, right])


def candidate_advantage(instance: ChainInstance, block: int, user: int, option: int) -> float:
    """Return optimum with this candidate selected minus optimum excluding it."""
    candidate = _candidate(instance, block, user, option)
    return exact_value(instance, (*candidate, True)) - exact_value(
        instance, (*candidate, False)
    )


def local_advantage_interval(
    instance: ChainInstance,
    block: int,
    user: int,
    option: int,
    radius: int,
    known_ends: bool = True,
) -> tuple[float, float]:
    """Enclose the exact full-chain advantage from a block-radius window.

    At each cut, enumerate exterior loads 0,...,q. A known physical endpoint has
    load zero; with known_ends=False both ends are treated as possible cuts.
    For every SAME boundary pair (a,b), compute V_in(a,b)-V_out(a,b), then return
    its minimum and maximum. Exterior rewards and penalties form a shared C(a,b).
    The inequality min(V_in-V_out) <= max(C+V_in)-max(C+V_out)
    <= max(V_in-V_out) proves containment without any decay assumption.

    Intervals nest as radius grows and collapse at the full chain with known
    endpoints. Floating-point arithmetic is used without outward rounding.
    """
    block, user, option = _candidate(instance, block, user, option)
    radius = operator.index(radius)
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if not isinstance(known_ends, (bool, np.bool_)):
        raise TypeError("known_ends must be a boolean")
    start, stop = max(0, block - radius), min(instance.n_blocks, block + radius + 1)
    window = ChainInstance(instance.weights[start:stop], instance.eta,
                           instance.lam, instance.threshold)
    candidate = (block - start, user, option)
    differences = _boundary_values(window, block_tables(window, (*candidate, True)))
    differences -= _boundary_values(window, block_tables(window, (*candidate, False)))
    if known_ends and start == 0:
        differences = differences[:1, :]
    if known_ends and stop == instance.n_blocks:
        differences = differences[:, :1]
    return float(np.min(differences)), float(np.max(differences))


def evaluate_assignment(
    instance: ChainInstance,
    choices: np.ndarray,
    left_count: int = 0,
    right_count: int = 0,
) -> float:
    """Directly evaluate choices (B,q), each 0=off, 1=L, 2=R, or 3=LR.

    Each array entry specifies one user's complete choice, so user exclusivity
    holds by construction. This evaluator performs no dynamic programming.
    """
    choices = np.asarray(choices)
    if choices.shape != instance.weights.shape[:2]:
        raise ValueError("choices must have shape (blocks, users_per_block)")
    if not np.issubdtype(choices.dtype, np.integer) or np.any((choices < 0) | (choices > 3)):
        raise ValueError("choices must contain integers 0, 1, 2, or 3")
    left = _count(left_count, instance.users_per_block, "left_count")
    right = _count(right_count, instance.users_per_block, "right_count")
    rewards = np.concatenate((np.zeros((*choices.shape, 1)), instance.weights), axis=2)
    reward = np.take_along_axis(rewards, choices[:, :, None], axis=2).sum()
    loads = np.zeros(instance.n_blocks + 1, dtype=int)
    loads[:-1] += np.sum((choices == 1) | (choices == 3), axis=1)
    loads[1:] += np.sum((choices == 2) | (choices == 3), axis=1)
    loads[0] += left
    loads[-1] += right
    return float(reward - np.sum(instance.penalty(loads)))


def outside_values(instance: ChainInstance, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Return exact left/right exterior value profiles for one receiving block.

    A profile is indexed by that block's load on the corresponding resource.
    Each exterior optimum includes the shared boundary resource penalty, so
    ``max(A + left[:, None] + right[None, :])`` reconstructs the full optimum.
    At a physical endpoint the profile is ``-phi(load)``, not identically zero.
    The block tables are constructed once and each exterior subchain traversed
    once. No rewards or choices from the receiving block enter its profiles.
    """
    block, _, _ = _candidate(instance, block, 0, 1)
    tables = block_tables(instance)
    endpoint = -instance.penalty(np.arange(instance.users_per_block + 1))
    left = endpoint.copy() if block == 0 else _boundary_values(
        instance, tables[:block]
    )[0, :]
    right = endpoint.copy() if block == instance.n_blocks - 1 else _boundary_values(
        instance, tables[block + 1:]
    )[:, 0]
    return left, right


def dominant_block_states(instance: ChainInstance) -> list[tuple[int, int] | None]:
    """Find blocks with one strictly best load state for every exterior pair.

    A state (l,r) is reported only if it uniquely maximizes
    ``A(l,r)-phi(a+l)-phi(r+b)`` for all exterior counts a,b in 0,...,q.
    Strictness means an absolute score margin greater than 1e-10. This finite
    sufficient criterion identifies blocks that isolate the decisions on their
    two sides through fixed loads. It makes no assertion that every separator
    must satisfy this criterion. Ties and near-ties conservatively return None.
    Testing all pairs and states costs O(B*q**4) time after table construction.
    """
    counts = np.arange(instance.users_per_block + 1)
    costs = instance.penalty(counts[:, None] + counts[None, :])
    states = []
    for table in block_tables(instance):
        fixed = None
        dominant = True
        for a in counts:
            for b in counts:
                scores = table - costs[a, :, None] - costs[b, None, :]
                flat = scores.ravel()
                top_two = np.partition(flat, -2)[-2:]
                state = tuple(int(i) for i in np.unravel_index(np.argmax(flat), table.shape))
                if top_two[1] - top_two[0] <= 1e-10 or (fixed is not None and state != fixed):
                    dominant = False
                    break
                fixed = state
            if not dominant:
                break
        states.append(fixed if dominant else None)
    return states
