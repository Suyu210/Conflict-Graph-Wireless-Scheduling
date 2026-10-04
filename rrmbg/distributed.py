from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
from statistics import mean
from time import perf_counter

import numpy as np

from .algorithms import greedy_wdr, mask_matrix
from .config import DistributedScenarioConfig, ScenarioConfig
from .graph import ConflictModel, PairRelation, candidate_pair_relation, prb_overlap_count
from .metrics import jain_index
from .synthetic import Candidate, PUSCH_MU2, PUSCH_SU, generate_slot_candidates, make_user_state


@dataclass(frozen=True)
class CellCandidate:
    cell: int
    local_index: int
    candidate: Candidate


@dataclass(frozen=True)
class BoundaryExchange:
    topk_per_neighbor: int
    visible_pairs: frozenset[tuple[int, int]]
    boundary_vertices: int
    boundary_edges: int
    bytes_per_round: int
    effective_rounds: int
    messages_per_round: int

    @property
    def bytes_per_slot(self) -> int:
        return self.bytes_per_round * self.effective_rounds

    @property
    def messages_per_slot(self) -> int:
        return self.messages_per_round * self.effective_rounds


def run_distributed_coordination_sweep(
    config: DistributedScenarioConfig,
) -> list[dict[str, float | str | int]]:
    rows: list[dict[str, float | str | int]] = []
    neighbors = build_cell_neighbors(config.num_cells, config.topology)
    directed_neighbor_count = sum(len(items) for items in neighbors.values())

    for seed in range(config.seeds):
        rng = np.random.default_rng(seed)
        local_config = make_local_config(config)
        user_states = [make_user_state(local_config, np.random.default_rng(seed * 1009 + cell)) for cell in range(config.num_cells)]
        previous_by_cell: list[list[Candidate] | None] = [None for _ in range(config.num_cells)]

        for slot in range(config.num_slots):
            candidates_by_cell: list[list[Candidate]] = []
            for cell in range(config.num_cells):
                cell_rng = np.random.default_rng(seed * 100000 + slot * 997 + cell)
                candidates = generate_slot_candidates(
                    local_config,
                    user_states[cell],
                    slot,
                    cell_rng,
                    previous_candidates=previous_by_cell[cell],
                    reuse_probability=config.candidate_reuse_probability,
                )
                candidates_by_cell.append(candidates)
                previous_by_cell[cell] = candidates

            local_models = [
                _build_local_model(candidates_by_cell[cell], local_config, user_states[cell])
                for cell in range(config.num_cells)
            ]
            global_candidates = flatten_cell_candidates(candidates_by_cell)
            global_model = build_global_conflict_model(global_candidates, local_config, user_states, config, neighbors)

            centralized_start = perf_counter()
            centralized_result = greedy_wdr([item.candidate for item in global_candidates], global_model)
            centralized_compute_ms = (perf_counter() - centralized_start) * 1000.0
            centralized_selected = _selected_by_cell_from_global(global_candidates, centralized_result.selected)
            centralized_metrics = evaluate_distributed_selection(
                candidates_by_cell,
                centralized_selected,
                config,
                neighbors,
            )
            centralized_bytes, centralized_edges = estimate_centralized_bytes(global_candidates, global_model, config)
            central_objective = centralized_metrics["objective"]

            local_start = perf_counter()
            local_selected = {
                cell: set(greedy_wdr(candidates_by_cell[cell], local_models[cell]).selected)
                for cell in range(config.num_cells)
            }
            local_compute_ms = (perf_counter() - local_start) * 1000.0
            local_metrics = evaluate_distributed_selection(candidates_by_cell, local_selected, config, neighbors)
            local_objective = local_metrics["objective"]

            for budget in config.communication_budgets_bytes:
                rows.append(
                    _row(
                        config,
                        seed,
                        slot,
                        budget,
                        "local_only",
                        local_metrics,
                        local_compute_ms,
                        coordination_latency_ms=0.0,
                        bytes_per_slot=0,
                        messages_per_slot=0,
                        boundary_vertices=0,
                        boundary_edges=0,
                        effective_rounds=0,
                        central_objective=central_objective,
                        local_objective=local_objective,
                    )
                )

                rows.append(
                    _row(
                        config,
                        seed,
                        slot,
                        budget,
                        "centralized_conflict_graph",
                        centralized_metrics,
                        centralized_compute_ms,
                        coordination_latency_ms=2.0 * config.one_hop_latency_ms,
                        bytes_per_slot=centralized_bytes,
                        messages_per_slot=2 * config.num_cells,
                        boundary_vertices=len(global_candidates),
                        boundary_edges=centralized_edges,
                        effective_rounds=2,
                        central_objective=central_objective,
                        local_objective=local_objective,
                    )
                )

                graph_exchange = build_boundary_exchange(
                    global_candidates,
                    config,
                    neighbors,
                    budget,
                )
                graph_start = perf_counter()
                graph_selected = distributed_conflict_graph_selection(
                    candidates_by_cell,
                    local_models,
                    global_candidates,
                    graph_exchange,
                    config,
                    neighbors,
                )
                graph_compute_ms = (perf_counter() - graph_start) * 1000.0
                graph_metrics = evaluate_distributed_selection(candidates_by_cell, graph_selected, config, neighbors)
                rows.append(
                    _row(
                        config,
                        seed,
                        slot,
                        budget,
                        "distributed_conflict_graph",
                        graph_metrics,
                        graph_compute_ms,
                        coordination_latency_ms=graph_exchange.effective_rounds * config.one_hop_latency_ms,
                        bytes_per_slot=graph_exchange.bytes_per_slot,
                        messages_per_slot=graph_exchange.messages_per_slot,
                        boundary_vertices=graph_exchange.boundary_vertices,
                        boundary_edges=graph_exchange.boundary_edges,
                        effective_rounds=graph_exchange.effective_rounds,
                        central_objective=central_objective,
                        local_objective=local_objective,
                    )
                )

                mask_rounds, mask_bytes_per_round, mask_messages = estimate_mask_exchange(config, directed_neighbor_count, budget)
                mask_start = perf_counter()
                mask_selected = distributed_mask_matrix_selection(
                    candidates_by_cell,
                    local_models,
                    config,
                    neighbors,
                    effective_rounds=mask_rounds,
                )
                mask_compute_ms = (perf_counter() - mask_start) * 1000.0
                mask_metrics = evaluate_distributed_selection(candidates_by_cell, mask_selected, config, neighbors)
                rows.append(
                    _row(
                        config,
                        seed,
                        slot,
                        budget,
                        "distributed_mask_matrix",
                        mask_metrics,
                        mask_compute_ms,
                        coordination_latency_ms=mask_rounds * config.one_hop_latency_ms,
                        bytes_per_slot=mask_bytes_per_round * mask_rounds,
                        messages_per_slot=mask_messages * mask_rounds,
                        boundary_vertices=0,
                        boundary_edges=0,
                        effective_rounds=mask_rounds,
                        central_objective=central_objective,
                        local_objective=local_objective,
                    )
                )

    return rows


def summarize_distributed_rows(rows: list[dict[str, float | str | int]]) -> list[dict[str, float | str]]:
    grouped: dict[tuple[str, int], list[dict[str, float | str | int]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scheme"]), int(row["budget_bytes"]))].append(row)

    metrics = [
        "objective",
        "base_objective",
        "throughput",
        "utilization",
        "spatial_reuse",
        "jain_fairness",
        "selected_mu2",
        "inter_soft_penalty",
        "higher_order_penalty",
        "hard_conflict_count",
        "compute_ms",
        "coordination_latency_ms",
        "total_latency_ms",
        "bytes_per_slot",
        "messages_per_slot",
        "boundary_vertices",
        "boundary_edges",
        "effective_rounds",
        "quality_gap_to_centralized",
        "objective_gain_over_local",
        "objective_per_kb",
        "objective_gain_per_ms",
    ]
    summary: list[dict[str, float | str]] = []
    for (scheme, budget), group in grouped.items():
        item: dict[str, float | str] = {"scheme": scheme, "budget_bytes": float(budget)}
        for metric in metrics:
            values = [float(row[metric]) for row in group if math.isfinite(float(row[metric]))]
            if values:
                item[metric] = mean(values)
        summary.append(item)

    order = {
        "local_only": 0,
        "distributed_mask_matrix": 1,
        "distributed_conflict_graph": 2,
        "centralized_conflict_graph": 3,
    }
    return sorted(summary, key=lambda row: (float(row["budget_bytes"]), order.get(str(row["scheme"]), 99)))


def make_local_config(config: DistributedScenarioConfig) -> ScenarioConfig:
    return ScenarioConfig(
        name=f"{config.name}-local",
        num_users=config.users_per_cell,
        num_prbs=config.num_prbs,
        num_slots=config.num_slots,
        seeds=config.seeds,
        channel_dim=config.channel_dim,
        pusch_candidates_per_user=config.pusch_candidates_per_user,
        pucch_candidates_per_user=config.pucch_candidates_per_user,
        top_k_partners_per_user=config.top_k_partners_per_user,
        rho_max=config.rho_max,
        lambda_corr=config.lambda_corr,
        control_weight=config.control_weight,
        condition=config.condition,
        soft_interference_lambda=config.soft_interference_lambda,
        higher_order_lambda=config.higher_order_lambda,
        higher_order_threshold=config.higher_order_threshold,
        candidate_reuse_probability=config.candidate_reuse_probability,
    )


def build_cell_neighbors(num_cells: int, topology: str) -> dict[int, tuple[int, ...]]:
    if topology == "center6" and num_cells == 7:
        neighbors: dict[int, set[int]] = {cell: set() for cell in range(num_cells)}
        for cell in range(1, 7):
            neighbors[0].add(cell)
            neighbors[cell].add(0)
        ring = [1, 2, 3, 4, 5, 6]
        for left, right in zip(ring, ring[1:] + ring[:1]):
            neighbors[left].add(right)
            neighbors[right].add(left)
        return {cell: tuple(sorted(items)) for cell, items in neighbors.items()}

    neighbors = {cell: set() for cell in range(num_cells)}
    for cell in range(num_cells - 1):
        neighbors[cell].add(cell + 1)
        neighbors[cell + 1].add(cell)
    return {cell: tuple(sorted(items)) for cell, items in neighbors.items()}


def flatten_cell_candidates(candidates_by_cell: list[list[Candidate]]) -> list[CellCandidate]:
    flattened: list[CellCandidate] = []
    for cell, candidates in enumerate(candidates_by_cell):
        for local_index, candidate in enumerate(candidates):
            flattened.append(CellCandidate(cell=cell, local_index=local_index, candidate=candidate))
    return flattened


def build_global_conflict_model(
    global_candidates: list[CellCandidate],
    local_config: ScenarioConfig,
    user_states,
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
) -> ConflictModel:
    n = len(global_candidates)
    adjacency = np.zeros((n, n), dtype=bool)
    soft_penalty = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            relation = cell_pair_relation(global_candidates[i], global_candidates[j], local_config, user_states, config, neighbors)
            if relation.hard_conflict:
                adjacency[i, j] = True
                adjacency[j, i] = True
            if relation.soft_penalty:
                soft_penalty[i, j] = relation.soft_penalty
                soft_penalty[j, i] = relation.soft_penalty

    return ConflictModel(
        adjacency=adjacency,
        pressure=adjacency.astype(float) + soft_penalty,
        soft_penalty=soft_penalty,
        condition=config.condition,
    )


def cell_pair_relation(
    left: CellCandidate,
    right: CellCandidate,
    local_config: ScenarioConfig,
    user_states,
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
) -> PairRelation:
    if left.cell == right.cell:
        return candidate_pair_relation(left.candidate, right.candidate, local_config, user_states[left.cell])

    if right.cell not in neighbors[left.cell]:
        return PairRelation(False, 0.0)

    overlap_count = prb_overlap_count(left.candidate, right.candidate)
    if overlap_count <= 0 or not (left.candidate.is_pusch and right.candidate.is_pusch):
        return PairRelation(False, 0.0)

    if config.condition == "hard_binary":
        return PairRelation(True, 0.0)

    mu_factor = 1.0 + 0.15 * max(0, len(left.candidate.users) + len(right.candidate.users) - 2)
    penalty = config.inter_cell_lambda * config.neighbor_coupling * overlap_count * mu_factor
    return PairRelation(False, penalty)


def build_boundary_exchange(
    global_candidates: list[CellCandidate],
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
    budget_bytes: int,
) -> BoundaryExchange:
    directed_edges = sum(len(items) for items in neighbors.values())
    if budget_bytes <= 0 or directed_edges == 0:
        return BoundaryExchange(0, frozenset(), 0, 0, 0, 0, directed_edges)

    max_topk = min(10, max(1, budget_bytes // max(1, directed_edges * config.boundary_vertex_bytes)))
    best = BoundaryExchange(0, frozenset(), 0, 0, 0, 0, directed_edges)
    for topk in range(max_topk, 0, -1):
        exported = _top_boundary_by_directed_neighbor(global_candidates, neighbors, topk)
        visible_pairs = _visible_inter_pairs(global_candidates, exported, neighbors)
        boundary_vertices = sum(len(indices) for indices in exported.values())
        boundary_edges = len(visible_pairs)
        bytes_per_round = (
            boundary_vertices * config.boundary_vertex_bytes
            + boundary_edges * config.boundary_edge_bytes
        )
        if bytes_per_round <= 0:
            continue
        effective_rounds = min(config.coordination_rounds, budget_bytes // bytes_per_round)
        if effective_rounds > 0:
            best = BoundaryExchange(
                topk,
                frozenset(visible_pairs),
                boundary_vertices,
                boundary_edges,
                bytes_per_round,
                effective_rounds,
                directed_edges,
            )
            break
    return best


def distributed_conflict_graph_selection(
    candidates_by_cell: list[list[Candidate]],
    local_models: list[ConflictModel],
    global_candidates: list[CellCandidate],
    exchange: BoundaryExchange,
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
) -> dict[int, set[int]]:
    selected = {
        cell: set(greedy_wdr(candidates_by_cell[cell], local_models[cell]).selected)
        for cell in range(len(candidates_by_cell))
    }
    if exchange.effective_rounds == 0:
        return selected

    global_by_pair = {(item.cell, item.local_index): idx for idx, item in enumerate(global_candidates)}

    for _ in range(exchange.effective_rounds):
        price_by_candidate: dict[tuple[int, int], float] = defaultdict(float)
        selected_global = {
            global_by_pair[(cell, local_idx)]
            for cell, local_indices in selected.items()
            for local_idx in local_indices
        }
        for left_idx, right_idx in exchange.visible_pairs:
            if left_idx not in selected_global and right_idx not in selected_global:
                continue
            left = global_candidates[left_idx]
            right = global_candidates[right_idx]
            overlap = prb_overlap_count(left.candidate, right.candidate)
            if overlap <= 0:
                continue
            relation_penalty = config.hard_conflict_penalty if config.condition == "hard_binary" else (
                config.inter_cell_lambda * config.neighbor_coupling * overlap
            )
            if right_idx in selected_global:
                price_by_candidate[(left.cell, left.local_index)] += relation_penalty
            if left_idx in selected_global:
                price_by_candidate[(right.cell, right.local_index)] += relation_penalty

        for cell, candidates in enumerate(candidates_by_cell):
            adjusted = [
                replace(candidate, weight=max(0.0, candidate.weight - price_by_candidate.get((cell, idx), 0.0)))
                for idx, candidate in enumerate(candidates)
            ]
            selected[cell] = set(greedy_wdr(adjusted, local_models[cell]).selected)

    return selected


def distributed_mask_matrix_selection(
    candidates_by_cell: list[list[Candidate]],
    local_models: list[ConflictModel],
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
    effective_rounds: int,
) -> dict[int, set[int]]:
    selected = {
        cell: set(mask_matrix(candidates_by_cell[cell], local_models[cell]).selected)
        for cell in range(len(candidates_by_cell))
    }
    if effective_rounds == 0:
        return selected

    for _ in range(effective_rounds):
        neighbor_masks = _selected_neighbor_prb_masks(candidates_by_cell, selected, config.num_prbs, neighbors)
        next_selected: dict[int, set[int]] = {}
        for cell, candidates in enumerate(candidates_by_cell):
            allowed_indices = [
                idx
                for idx, candidate in enumerate(candidates)
                if not _candidate_hits_prb_mask(candidate, neighbor_masks[cell])
            ]
            if not allowed_indices:
                next_selected[cell] = set()
                continue
            filtered = [candidates[idx] for idx in allowed_indices]
            filtered_model = _submodel(local_models[cell], allowed_indices)
            result = mask_matrix(filtered, filtered_model)
            next_selected[cell] = {allowed_indices[idx] for idx in result.selected}
        selected = next_selected
    return selected


def evaluate_distributed_selection(
    candidates_by_cell: list[list[Candidate]],
    selected_by_cell: dict[int, set[int]],
    config: DistributedScenarioConfig,
    neighbors: dict[int, tuple[int, ...]],
) -> dict[str, float]:
    base_objective = 0.0
    throughput = 0.0
    selected_mu2 = 0
    selected_count = 0
    occupied_cell_prbs: set[tuple[int, int]] = set()
    pusch_prb_units = 0
    per_user = np.zeros(config.num_cells * config.users_per_cell, dtype=float)
    selected_refs: list[CellCandidate] = []

    for cell, local_indices in selected_by_cell.items():
        for local_idx in local_indices:
            candidate = candidates_by_cell[cell][local_idx]
            selected_refs.append(CellCandidate(cell, local_idx, candidate))
            base_objective += candidate.weight
            selected_count += 1
            if candidate.is_mu2:
                selected_mu2 += 1
            for prb in range(candidate.start_prb, candidate.end_prb):
                occupied_cell_prbs.add((cell, prb))
            if candidate.is_pusch:
                pusch_prb_units += candidate.length * len(candidate.users)
                for user, rate in zip(candidate.users, candidate.rates):
                    per_user[cell * config.users_per_cell + user] += rate

    inter_soft_penalty = 0.0
    hard_conflict_count = 0
    for pos, left in enumerate(selected_refs):
        for right in selected_refs[pos + 1 :]:
            if right.cell not in neighbors[left.cell]:
                continue
            overlap = prb_overlap_count(left.candidate, right.candidate)
            if overlap <= 0 or not (left.candidate.is_pusch and right.candidate.is_pusch):
                continue
            if config.condition == "hard_binary":
                hard_conflict_count += 1
            else:
                inter_soft_penalty += config.inter_cell_lambda * config.neighbor_coupling * overlap

    higher_penalty = _inter_cell_higher_order_penalty(selected_refs, config)
    objective = (
        base_objective
        - inter_soft_penalty
        - higher_penalty
        - config.hard_conflict_penalty * hard_conflict_count
    )
    denominator = max(1, config.num_cells * config.num_prbs)

    return {
        "objective": objective,
        "base_objective": base_objective,
        "throughput": throughput + float(per_user.sum()),
        "utilization": len(occupied_cell_prbs) / denominator,
        "spatial_reuse": pusch_prb_units / denominator,
        "jain_fairness": jain_index(per_user),
        "selected_mu2": float(selected_mu2),
        "selected_count": float(selected_count),
        "inter_soft_penalty": inter_soft_penalty,
        "higher_order_penalty": higher_penalty,
        "hard_conflict_count": float(hard_conflict_count),
    }


def estimate_centralized_bytes(
    global_candidates: list[CellCandidate],
    global_model: ConflictModel,
    config: DistributedScenarioConfig,
) -> tuple[int, int]:
    n = len(global_candidates)
    edge_count = int(np.triu(global_model.pressure > 0, k=1).sum())
    bytes_per_slot = n * config.boundary_vertex_bytes + edge_count * config.boundary_edge_bytes
    return bytes_per_slot, edge_count


def estimate_mask_exchange(
    config: DistributedScenarioConfig,
    directed_neighbor_count: int,
    budget_bytes: int,
) -> tuple[int, int, int]:
    bytes_per_round = directed_neighbor_count * config.num_prbs * config.mask_value_bytes
    if bytes_per_round <= 0 or budget_bytes < bytes_per_round:
        return 0, bytes_per_round, directed_neighbor_count
    return min(config.coordination_rounds, budget_bytes // bytes_per_round), bytes_per_round, directed_neighbor_count


def _row(
    config: DistributedScenarioConfig,
    seed: int,
    slot: int,
    budget: int,
    scheme: str,
    metrics: dict[str, float],
    compute_ms: float,
    coordination_latency_ms: float,
    bytes_per_slot: int,
    messages_per_slot: int,
    boundary_vertices: int,
    boundary_edges: int,
    effective_rounds: int,
    central_objective: float,
    local_objective: float,
) -> dict[str, float | str | int]:
    total_latency_ms = compute_ms + coordination_latency_ms
    quality_gap = max(0.0, central_objective - metrics["objective"]) / abs(central_objective) if abs(central_objective) > 1e-9 else 0.0
    gain_over_local = metrics["objective"] - local_objective
    objective_per_kb = metrics["objective"] / max(1.0, bytes_per_slot / 1024.0)
    gain_per_ms = gain_over_local / max(1e-9, total_latency_ms)
    return {
        "preset": config.name,
        "condition": config.condition,
        "seed": seed,
        "slot": slot,
        "budget_bytes": budget,
        "scheme": scheme,
        "num_cells": config.num_cells,
        "users_per_cell": config.users_per_cell,
        "objective": metrics["objective"],
        "base_objective": metrics["base_objective"],
        "throughput": metrics["throughput"],
        "utilization": metrics["utilization"],
        "spatial_reuse": metrics["spatial_reuse"],
        "jain_fairness": metrics["jain_fairness"],
        "selected_mu2": metrics["selected_mu2"],
        "selected_count": metrics["selected_count"],
        "inter_soft_penalty": metrics["inter_soft_penalty"],
        "higher_order_penalty": metrics["higher_order_penalty"],
        "hard_conflict_count": metrics["hard_conflict_count"],
        "compute_ms": compute_ms,
        "coordination_latency_ms": coordination_latency_ms,
        "total_latency_ms": total_latency_ms,
        "bytes_per_slot": bytes_per_slot,
        "messages_per_slot": messages_per_slot,
        "boundary_vertices": boundary_vertices,
        "boundary_edges": boundary_edges,
        "effective_rounds": effective_rounds,
        "quality_gap_to_centralized": quality_gap,
        "objective_gain_over_local": gain_over_local,
        "objective_per_kb": objective_per_kb,
        "objective_gain_per_ms": gain_per_ms,
    }


def _build_local_model(candidates: list[Candidate], local_config: ScenarioConfig, user_state) -> ConflictModel:
    from .graph import build_conflict_model

    return build_conflict_model(candidates, local_config, user_state)


def _selected_by_cell_from_global(
    global_candidates: list[CellCandidate],
    selected_global_indices: list[int],
) -> dict[int, set[int]]:
    selected: dict[int, set[int]] = defaultdict(set)
    for global_idx in selected_global_indices:
        item = global_candidates[global_idx]
        selected[item.cell].add(item.local_index)
    return dict(selected)


def _top_boundary_by_directed_neighbor(
    global_candidates: list[CellCandidate],
    neighbors: dict[int, tuple[int, ...]],
    topk: int,
) -> dict[tuple[int, int], set[int]]:
    by_cell: dict[int, list[tuple[int, CellCandidate]]] = defaultdict(list)
    for global_idx, item in enumerate(global_candidates):
        if item.candidate.is_pusch:
            by_cell[item.cell].append((global_idx, item))

    exported: dict[tuple[int, int], set[int]] = {}
    for cell, adjacent in neighbors.items():
        ranked = sorted(by_cell[cell], key=lambda pair: pair[1].candidate.weight, reverse=True)
        selected_indices = {idx for idx, _ in ranked[:topk]}
        for neighbor in adjacent:
            exported[(cell, neighbor)] = set(selected_indices)
    return exported


def _visible_inter_pairs(
    global_candidates: list[CellCandidate],
    exported: dict[tuple[int, int], set[int]],
    neighbors: dict[int, tuple[int, ...]],
) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for cell, adjacent in neighbors.items():
        for neighbor in adjacent:
            if cell >= neighbor:
                continue
            left_indices = exported.get((cell, neighbor), set())
            right_indices = exported.get((neighbor, cell), set())
            for left_idx in left_indices:
                for right_idx in right_indices:
                    left = global_candidates[left_idx]
                    right = global_candidates[right_idx]
                    if prb_overlap_count(left.candidate, right.candidate) > 0:
                        pairs.add((min(left_idx, right_idx), max(left_idx, right_idx)))
    return pairs


def _selected_neighbor_prb_masks(
    candidates_by_cell: list[list[Candidate]],
    selected: dict[int, set[int]],
    num_prbs: int,
    neighbors: dict[int, tuple[int, ...]],
) -> dict[int, np.ndarray]:
    masks = {cell: np.zeros(num_prbs, dtype=bool) for cell in range(len(candidates_by_cell))}
    for cell, adjacent in neighbors.items():
        for neighbor in adjacent:
            for idx in selected.get(neighbor, set()):
                candidate = candidates_by_cell[neighbor][idx]
                if candidate.is_pusch:
                    masks[cell][candidate.start_prb : candidate.end_prb] = True
    return masks


def _candidate_hits_prb_mask(candidate: Candidate, mask: np.ndarray) -> bool:
    return bool(candidate.is_pusch and mask[candidate.start_prb : candidate.end_prb].any())


def _submodel(model: ConflictModel, indices: list[int]) -> ConflictModel:
    idx = np.array(indices, dtype=int)
    adjacency = model.adjacency[np.ix_(idx, idx)]
    soft_penalty = model.soft_penalty[np.ix_(idx, idx)]
    pressure = model.pressure[np.ix_(idx, idx)]
    return ConflictModel(adjacency=adjacency, pressure=pressure, soft_penalty=soft_penalty, condition=model.condition)


def _inter_cell_higher_order_penalty(selected_refs: list[CellCandidate], config: DistributedScenarioConfig) -> float:
    if config.condition != "higher_order":
        return 0.0
    penalty = 0.0
    for prb in range(config.num_prbs):
        sharing = 0
        for item in selected_refs:
            candidate = item.candidate
            if candidate.is_pusch and candidate.start_prb <= prb < candidate.end_prb:
                sharing += 1
        excess = max(0, sharing - config.higher_order_threshold)
        penalty += config.higher_order_lambda * config.inter_cell_lambda * (excess * excess)
    return penalty
