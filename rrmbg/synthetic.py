from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import ScenarioConfig


PUCCH_SU = "PUCCH_SU"
PUSCH_SU = "PUSCH_SU"
PUSCH_MU2 = "PUSCH_MU2"


@dataclass(frozen=True)
class Candidate:
    id: int
    slot: int
    users: tuple[int, ...]
    channel: str
    start_prb: int
    length: int
    weight: float
    rates: tuple[float, ...]
    rho: float = 0.0

    @property
    def end_prb(self) -> int:
        return self.start_prb + self.length

    @property
    def is_mu2(self) -> bool:
        return self.channel == PUSCH_MU2

    @property
    def is_pusch(self) -> bool:
        return self.channel in {PUSCH_SU, PUSCH_MU2}


@dataclass(frozen=True)
class UserState:
    channel_vectors: np.ndarray
    base_rates: np.ndarray
    priorities: np.ndarray
    correlations: np.ndarray


def make_user_state(config: ScenarioConfig, rng: np.random.Generator) -> UserState:
    channel_vectors = rng.normal(size=(config.num_users, config.channel_dim))
    norms = np.linalg.norm(channel_vectors, axis=1, keepdims=True)
    channel_vectors = channel_vectors / np.maximum(norms, 1e-12)

    # Laptop-friendly synthetic rate surrogate. This is not a PHY simulator.
    sinr_linear = rng.lognormal(mean=0.0, sigma=0.55, size=config.num_users)
    base_rates = np.log2(1.0 + sinr_linear)
    priorities = rng.integers(1, 4, size=config.num_users).astype(float)
    correlations = np.abs(channel_vectors @ channel_vectors.T)
    np.fill_diagonal(correlations, 1.0)

    return UserState(
        channel_vectors=channel_vectors,
        base_rates=base_rates,
        priorities=priorities,
        correlations=correlations,
    )


def generate_slot_candidates(
    config: ScenarioConfig,
    user_state: UserState,
    slot: int,
    rng: np.random.Generator,
    previous_candidates: list[Candidate] | None = None,
    reuse_probability: float = 0.0,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    next_id = 0

    def add_candidate(
        users: Sequence[int],
        channel: str,
        start_prb: int,
        length: int,
        weight: float,
        rates: Sequence[float],
        rho: float = 0.0,
    ) -> None:
        nonlocal next_id
        candidates.append(
            Candidate(
                id=next_id,
                slot=slot,
                users=tuple(int(u) for u in users),
                channel=channel,
                start_prb=int(start_prb),
                length=int(length),
                weight=float(weight),
                rates=tuple(float(r) for r in rates),
                rho=float(rho),
            )
        )
        next_id += 1

    for user in range(config.num_users):
        for _ in range(config.pucch_candidates_per_user):
            length = 1
            start = int(rng.integers(0, config.num_prbs - length + 1))
            weight = config.control_weight * user_state.priorities[user]
            add_candidate([user], PUCCH_SU, start, length, weight, [0.0])

        for _ in range(config.pusch_candidates_per_user):
            max_len = max(2, min(6, config.num_prbs // 4))
            length = int(rng.integers(2, max_len + 1))
            start = int(rng.integers(0, config.num_prbs - length + 1))
            rate = user_state.base_rates[user] * length
            fairness_factor = 1.0 / (0.8 + 0.2 * user_state.priorities[user])
            weight = rate * fairness_factor
            add_candidate([user], PUSCH_SU, start, length, weight, [rate])

    pair_set: set[tuple[int, int]] = set()
    for user in range(config.num_users):
        order = np.argsort(user_state.correlations[user])
        partners = [int(p) for p in order if p != user and user_state.correlations[user, p] <= config.rho_max]
        for partner in partners[: config.top_k_partners_per_user]:
            pair_set.add(tuple(sorted((user, partner))))

    for user_a, user_b in sorted(pair_set):
        rho = float(user_state.correlations[user_a, user_b])
        max_len = max(2, min(6, config.num_prbs // 4))
        length = int(rng.integers(2, max_len + 1))
        start = int(rng.integers(0, config.num_prbs - length + 1))
        rate_a = user_state.base_rates[user_a] * length
        rate_b = user_state.base_rates[user_b] * length
        weight = (rate_a + rate_b) * (1.0 - config.lambda_corr * rho)
        add_candidate([user_a, user_b], PUSCH_MU2, start, length, weight, [rate_a, rate_b], rho)

    if previous_candidates and reuse_probability > 0.0:
        candidates = reuse_previous_candidate_shapes(
            candidates,
            previous_candidates,
            slot,
            rng,
            reuse_probability,
        )

    return candidates


def reuse_previous_candidate_shapes(
    candidates: list[Candidate],
    previous_candidates: list[Candidate],
    slot: int,
    rng: np.random.Generator,
    reuse_probability: float,
) -> list[Candidate]:
    updated = list(candidates)
    limit = min(len(updated), len(previous_candidates))
    for idx in range(limit):
        if rng.random() >= reuse_probability:
            continue
        prev = previous_candidates[idx]
        updated[idx] = Candidate(
            id=idx,
            slot=slot,
            users=prev.users,
            channel=prev.channel,
            start_prb=prev.start_prb,
            length=prev.length,
            weight=prev.weight,
            rates=prev.rates,
            rho=prev.rho,
        )
    return updated
