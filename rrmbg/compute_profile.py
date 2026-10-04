from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

import numpy as np

from .algorithms import _incidence_matrices
from .graph import ConflictModel
from .synthetic import Candidate, PUCCH_SU


@dataclass(frozen=True)
class ComputeProfile:
    """Handcrafted operation estimates; these are not hardware counters.

    Categories overlap with the detailed workload columns and should not be
    summed across the two taxonomies. Matrix-shaped boolean work is not evidence
    of GPU execution or tensor-core use.
    """
    algorithm: str
    scalar_ops: float
    vector_ops: float
    tensor_ops: float
    mac_ops: float = 0.0
    matrix_element_ops: float = 0.0
    reduction_ops: float = 0.0
    mask_element_ops: float = 0.0
    scalar_branch_ops: float = 0.0
    sort_comparisons: float = 0.0

    @property
    def total_ops(self) -> float:
        return self.scalar_ops + self.vector_ops + self.tensor_ops

    @property
    def scalar_share(self) -> float:
        return self.scalar_ops / self.total_ops if self.total_ops else 0.0

    @property
    def vector_share(self) -> float:
        return self.vector_ops / self.total_ops if self.total_ops else 0.0

    @property
    def tensor_share(self) -> float:
        return self.tensor_ops / self.total_ops if self.total_ops else 0.0

    @property
    def gpu_affinity(self) -> float:
        # Historical name for an uncalibrated shape index, not measured speedup.
        return self.tensor_share + 0.5 * self.vector_share

    def as_row(self) -> dict[str, float | str]:
        return {
            "algorithm": self.algorithm,
            "scalar_ops": self.scalar_ops,
            "vector_ops": self.vector_ops,
            "tensor_ops": self.tensor_ops,
            "total_ops": self.total_ops,
            "scalar_share": self.scalar_share,
            "vector_share": self.vector_share,
            "tensor_share": self.tensor_share,
            "gpu_affinity": self.gpu_affinity,
            "mac_ops": self.mac_ops,
            "matrix_element_ops": self.matrix_element_ops,
            "reduction_ops": self.reduction_ops,
            "mask_element_ops": self.mask_element_ops,
            "scalar_branch_ops": self.scalar_branch_ops,
            "sort_comparisons": self.sort_comparisons,
        }


def profile_first_fit(candidates: list[Candidate], model: ConflictModel) -> ComputeProfile:
    selected: list[int] = []
    adjacency = model.adjacency
    scalar_ops = 0.0
    scalar_branch_ops = 0.0
    sort_comparisons = len(candidates) * max(1.0, np.log2(max(2, len(candidates))))
    order = sorted(
        range(len(candidates)),
        key=lambda i: (
            0 if candidates[i].channel == PUCCH_SU else 1,
            candidates[i].start_prb,
            -candidates[i].weight,
        ),
    )
    scalar_ops += sort_comparisons

    for idx in order:
        feasible = True
        for chosen in selected:
            scalar_ops += 1.0
            scalar_branch_ops += 1.0
            if adjacency[idx, chosen]:
                feasible = False
                break
        if feasible:
            selected.append(idx)
            scalar_ops += 1.0
            scalar_branch_ops += 1.0

    return ComputeProfile(
        "first_fit",
        scalar_ops=scalar_ops,
        vector_ops=0.0,
        tensor_ops=0.0,
        scalar_branch_ops=scalar_branch_ops,
        sort_comparisons=sort_comparisons,
    )


def profile_greedy_weight(candidates: list[Candidate], model: ConflictModel) -> ComputeProfile:
    adjacency = model.adjacency
    active = np.ones(len(candidates), dtype=bool)
    scalar_ops = 0.0
    vector_ops = 0.0
    reduction_ops = 0.0
    mask_element_ops = 0.0
    scalar_branch_ops = 0.0

    while active.any():
        active_count = int(active.sum())
        vector_ops += active_count  # max over active weights
        vector_ops += len(candidates)  # row-mask update from adjacency[idx]
        reduction_ops += active_count
        mask_element_ops += len(candidates)
        scalar_ops += 2.0  # append and loop/bookkeeping
        scalar_branch_ops += 2.0
        active_indices = np.flatnonzero(active)
        weights = np.array([c.weight for c in candidates], dtype=float)
        idx = int(active_indices[np.argmax(weights[active_indices])])
        active[idx] = False
        active[adjacency[idx]] = False

    return ComputeProfile(
        "greedy_weight",
        scalar_ops=scalar_ops,
        vector_ops=vector_ops,
        tensor_ops=0.0,
        reduction_ops=reduction_ops,
        mask_element_ops=mask_element_ops,
        scalar_branch_ops=scalar_branch_ops,
    )


def profile_mask_matrix(candidates: list[Candidate]) -> ComputeProfile:
    num_candidates = len(candidates)
    user_incidence, prb_incidence = _incidence_matrices(candidates)
    num_users = user_incidence.shape[1]
    num_prbs = prb_incidence.shape[1]

    active = np.ones(num_candidates, dtype=bool)
    scalar_ops = 0.0
    vector_ops = 0.0
    tensor_ops = 0.0
    mac_ops = 0.0
    matrix_element_ops = 0.0
    reduction_ops = 0.0
    mask_element_ops = 0.0
    scalar_branch_ops = 0.0

    tensor_ops += num_candidates * (num_users + num_prbs)  # incidence setup
    matrix_element_ops += num_candidates * (num_users + num_prbs)
    weights = np.array([c.weight for c in candidates], dtype=float)

    while active.any():
        active_count = int(active.sum())
        vector_ops += num_candidates  # masked score
        vector_ops += active_count  # argmax over active candidates
        reduction_ops += active_count
        idx = int(np.argmax(np.where(active, weights, -np.inf)))

        # Matrix-vector conflict update over user and PRB incidence matrices.
        matvec_ops = num_candidates * num_users + num_candidates * num_prbs
        tensor_ops += matvec_ops
        mac_ops += matvec_ops
        matrix_element_ops += matvec_ops
        vector_ops += num_candidates  # combine and update active mask
        mask_element_ops += num_candidates
        scalar_ops += 2.0
        scalar_branch_ops += 2.0

        user_conflict = user_incidence @ user_incidence[idx]
        prb_conflict = prb_incidence @ prb_incidence[idx]
        active &= ~(user_conflict | prb_conflict)

    return ComputeProfile(
        "mask_matrix",
        scalar_ops=scalar_ops,
        vector_ops=vector_ops,
        tensor_ops=tensor_ops,
        mac_ops=mac_ops,
        matrix_element_ops=matrix_element_ops,
        reduction_ops=reduction_ops,
        mask_element_ops=mask_element_ops,
        scalar_branch_ops=scalar_branch_ops,
    )


def profile_greedy_wdr(candidates: list[Candidate], model: ConflictModel) -> ComputeProfile:
    adjacency = model.adjacency
    pressure = model.pressure
    active = np.ones(len(candidates), dtype=bool)
    weights = np.array([c.weight for c in candidates], dtype=float)
    scalar_ops = 0.0
    vector_ops = 0.0
    tensor_ops = 0.0
    mac_ops = 0.0
    matrix_element_ops = 0.0
    reduction_ops = 0.0
    mask_element_ops = 0.0
    scalar_branch_ops = 0.0

    while active.any():
        active_indices = np.flatnonzero(active)
        active_count = len(active_indices)
        tensor_ops += active_count * active_count  # active submatrix + degree reduction
        mac_ops += active_count * active_count
        matrix_element_ops += active_count * active_count
        reduction_ops += active_count * active_count
        vector_ops += active_count  # score and argmax
        vector_ops += len(candidates)  # row-mask update
        reduction_ops += active_count
        mask_element_ops += len(candidates)
        scalar_ops += 2.0
        scalar_branch_ops += 2.0

        active_pressure = pressure[np.ix_(active_indices, active_indices)]
        conflict_pressure = active_pressure.sum(axis=1)
        score = weights[active_indices] / (1.0 + conflict_pressure)
        idx = int(active_indices[np.argmax(score)])
        active[idx] = False
        active[adjacency[idx]] = False

    return ComputeProfile(
        "greedy_wdr",
        scalar_ops=scalar_ops,
        vector_ops=vector_ops,
        tensor_ops=tensor_ops,
        mac_ops=mac_ops,
        matrix_element_ops=matrix_element_ops,
        reduction_ops=reduction_ops,
        mask_element_ops=mask_element_ops,
        scalar_branch_ops=scalar_branch_ops,
    )


def profile_exact_mwis(candidates: list[Candidate], max_candidates: int = 26) -> ComputeProfile | None:
    n = len(candidates)
    if n > max_candidates:
        return None
    # Branch-and-bound is branchy and scalar-dominant. This is a conservative
    # upper-shape estimate, not an exact count of pruned nodes.
    scalar_ops = float((2**n) * max(1, n))
    return ComputeProfile(
        "exact_mwis",
        scalar_ops=scalar_ops,
        vector_ops=0.0,
        tensor_ops=0.0,
        scalar_branch_ops=scalar_ops,
    )


def profile_all_algorithms(
    candidates: list[Candidate],
    model: ConflictModel,
    include_exact: bool = False,
    exact_max_candidates: int = 26,
) -> list[ComputeProfile]:
    if include_exact and model.condition != "hard_binary":
        raise ValueError("Exact MWIS comparison is available only for hard_binary")
    profiles = [
        profile_first_fit(candidates, model),
        profile_mask_matrix(candidates),
        profile_greedy_weight(candidates, model),
        profile_greedy_wdr(candidates, model),
    ]
    if include_exact:
        exact = profile_exact_mwis(candidates, max_candidates=exact_max_candidates)
        if exact is not None:
            profiles.append(exact)
    return profiles


def summarize_profiles(profiles: list[ComputeProfile]) -> list[dict[str, float | str]]:
    grouped: dict[str, list[ComputeProfile]] = defaultdict(list)
    for profile in profiles:
        grouped[profile.algorithm].append(profile)

    rows: list[dict[str, float | str]] = []
    for algorithm, items in grouped.items():
        scalar_ops = mean(item.scalar_ops for item in items)
        vector_ops = mean(item.vector_ops for item in items)
        tensor_ops = mean(item.tensor_ops for item in items)
        rows.append(
            ComputeProfile(
                algorithm,
                scalar_ops,
                vector_ops,
                tensor_ops,
                mac_ops=mean(item.mac_ops for item in items),
                matrix_element_ops=mean(item.matrix_element_ops for item in items),
                reduction_ops=mean(item.reduction_ops for item in items),
                mask_element_ops=mean(item.mask_element_ops for item in items),
                scalar_branch_ops=mean(item.scalar_branch_ops for item in items),
                sort_comparisons=mean(item.sort_comparisons for item in items),
            ).as_row()
        )
    return sorted(rows, key=lambda row: str(row["algorithm"]))
