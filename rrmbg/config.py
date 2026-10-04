from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    num_users: int
    num_prbs: int
    num_slots: int
    seeds: int
    channel_dim: int = 4
    pusch_candidates_per_user: int = 2
    pucch_candidates_per_user: int = 1
    top_k_partners_per_user: int = 2
    rho_max: float = 0.5
    lambda_corr: float = 0.5
    control_weight: float = 1.0
    condition: str = "hard_binary"
    soft_interference_lambda: float = 0.18
    higher_order_lambda: float = 0.35
    higher_order_threshold: int = 2
    candidate_reuse_probability: float = 0.0


PRESETS: dict[str, ScenarioConfig] = {
    "toy": ScenarioConfig("toy", num_users=5, num_prbs=12, num_slots=10, seeds=1),
    "default-a": ScenarioConfig("default-a", num_users=10, num_prbs=24, num_slots=30, seeds=3),
    "default-b": ScenarioConfig("default-b", num_users=15, num_prbs=36, num_slots=30, seeds=3),
    "default-c": ScenarioConfig("default-c", num_users=20, num_prbs=52, num_slots=50, seeds=3),
    "stretch": ScenarioConfig("stretch", num_users=30, num_prbs=52, num_slots=50, seeds=3),
}

CONDITIONS = {"hard_binary", "soft_interference", "higher_order"}
GRAPH_UPDATES = {"full", "incremental"}


@dataclass(frozen=True)
class DistributedScenarioConfig:
    name: str
    num_cells: int
    users_per_cell: int
    num_prbs: int
    num_slots: int
    seeds: int
    topology: str = "center6"
    condition: str = "higher_order"
    channel_dim: int = 4
    pusch_candidates_per_user: int = 1
    pucch_candidates_per_user: int = 1
    top_k_partners_per_user: int = 1
    rho_max: float = 0.5
    lambda_corr: float = 0.5
    control_weight: float = 1.0
    soft_interference_lambda: float = 0.18
    higher_order_lambda: float = 0.35
    higher_order_threshold: int = 3
    candidate_reuse_probability: float = 0.8
    inter_cell_lambda: float = 0.22
    neighbor_coupling: float = 0.65
    coordination_rounds: int = 2
    one_hop_latency_ms: float = 0.35
    communication_budgets_bytes: tuple[int, ...] = (0, 512, 2048, 8192, 32768)
    boundary_vertex_bytes: int = 32
    boundary_edge_bytes: int = 16
    mask_value_bytes: int = 2
    hard_conflict_penalty: float = 100.0


DISTRIBUTED_PRESETS: dict[str, DistributedScenarioConfig] = {
    "distributed-c": DistributedScenarioConfig(
        name="distributed-c",
        num_cells=7,
        users_per_cell=8,
        num_prbs=52,
        num_slots=24,
        seeds=2,
    )
}
