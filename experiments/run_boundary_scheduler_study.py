"""Paired scheduling experiments on the original candidate-action model.

Time-limited trajectories are observations. A separate fixed-work replay gives
deterministic schedules and counters that can be reproduced exactly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass, replace
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.algorithms import greedy_wdr, exact_mwis
from rrmbg.config import PRESETS, ScenarioConfig
from rrmbg.synthetic import Candidate, UserState, make_user_state, generate_slot_candidates
from rrmbg.graph import build_conflict_model
from rrmbg.metrics import evaluate_solution
from rrmbg.boundary_scheduler import boundary_local_schedule, marginal_greedy

SEED = 20261011
PRESET_NAMES = ("toy", "default-a", "default-c", "stretch")
CONDITIONS = ("hard_binary", "soft_interference", "higher_order")
POLICIES = ("guided", "random", "cyclic")
METHODS = ("greedy_wdr", "marginal_greedy", "marginal_multistart",
           "boundary_guided", "boundary_random", "boundary_cyclic")
BUDGETS = (10.0, 25.0, 50.0)
TRIALS, REPLAYS = 12, 3
REGION_SIZE, NODE_LIMIT, WORK_REGIONS, TIMED_REGIONS = 14, 4096, 32, 512
TOL = 1e-8
SOURCES = ("rrmbg/algorithms.py", "rrmbg/config.py", "rrmbg/synthetic.py",
           "rrmbg/graph.py", "rrmbg/metrics.py", "rrmbg/boundary_scheduler.py",
           "experiments/run_boundary_scheduler_study.py")
TEXT_ARTIFACTS = ("snapshots.json", "timed_runs.jsonl", "checkpoints.csv",
                  "timing_summary.csv", "fixed_work_runs.jsonl",
                  "fixed_work_summary.csv", "oracle_references.csv",
                  "run_diagnostics.csv", "pilot.json")


def plain(value):
    if is_dataclass(value):
        return plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def canonical(value):
    return json.dumps(plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def text_hash(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def object_hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(plain(value), indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path, values):
    path.write_text("".join(canonical(value) + "\n" for value in values),
                    encoding="utf-8", newline="\n")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def csv_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_csv(path, rows):
    path.write_text(csv_text(rows), encoding="utf-8", newline="\n")


def assert_close(actual, expected, message):
    if not np.isfinite(float(actual)) or abs(float(actual) - float(expected)) > TOL:
        raise AssertionError(f"{message}: {actual} != {expected}")


def make_snapshot(preset, trial, role="main"):
    index = PRESET_NAMES.index(preset) if preset in PRESET_NAMES else 4
    config = (replace(PRESETS[preset], num_slots=1, seeds=1) if preset in PRESETS
              else ScenarioConfig("tiny-reference", 3, 8, 1, 1,
                                  top_k_partners_per_user=1))
    entropy = [SEED, {"main": 0, "oracle": 1, "pilot": 2}[role], index, trial]
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    start = time.perf_counter()
    state = make_user_state(config, rng)
    candidates = generate_slot_candidates(config, state, 0, rng)
    generation_ms = (time.perf_counter() - start) * 1000
    payload = {
        "snapshot_id": f"{role}/{preset}/{trial:02d}", "role": role,
        "preset": preset, "trial": trial, "seed_entropy": entropy,
        "config": plain(config), "user_state": plain(state),
        "candidates": plain(candidates),
    }
    return {**payload, "snapshot_sha256": object_hash(payload),
            "generation_ms": generation_ms}


def unpack_snapshot(snapshot, condition):
    config = replace(ScenarioConfig(**snapshot["config"]), condition=condition)
    data = snapshot["user_state"]
    state = UserState(**{key: np.asarray(value, dtype=float) for key, value in data.items()})
    candidates = [Candidate(**{**row, "users": tuple(row["users"]),
                              "rates": tuple(row["rates"])})
                  for row in snapshot["candidates"]]
    return candidates, state, config


def load_snapshot(snapshot, condition):
    candidates, state, config = unpack_snapshot(snapshot, condition)
    return candidates, build_conflict_model(candidates, config, state), config


def validate_selection(candidates, model, config, selected):
    if (len(selected) != len(set(selected))
            or any(not isinstance(i, int) or not 0 <= i < len(candidates) for i in selected)):
        raise AssertionError("Invalid candidate indices")
    metrics = evaluate_solution(candidates, selected, model, config)
    if metrics["conflict_count"] != 0:
        raise AssertionError("Hard-infeasible schedule")
    # Independently check the candidate identities used by the constraints.
    users = [u for i in selected for u in candidates[i].users]
    if len(users) != len(set(users)):
        raise AssertionError("Repeated user")
    if config.condition == "hard_binary":
        prbs = [r for i in selected for r in range(candidates[i].start_prb, candidates[i].end_prb)]
        if len(prbs) != len(set(prbs)):
            raise AssertionError("Repeated strict PRB")
    return metrics


def add_id_fields(result, candidates):
    result = plain(result)
    result["selected_ids"] = [candidates[i].id for i in result["selected"]]
    for event in result.get("events", []):
        event["selected_ids"] = [candidates[i].id for i in event["selected"]]
    return result


def one_shot(candidates, model, config, method):
    start = time.perf_counter()
    if method == "marginal_greedy":
        call_start = time.perf_counter()
        result = plain(marginal_greedy(candidates, model, config))
        offset = (call_start - start) * 1000
        for event in result["events"]:
            event["elapsed_ms"] += offset
        result["runtime_ms"] = (time.perf_counter() - start) * 1000
        return result
    result = greedy_wdr(candidates, model)
    elapsed = (time.perf_counter() - start) * 1000
    selected = list(result.selected)
    objective = evaluate_solution(candidates, selected, model, config)["objective"]
    return {
        "selected": selected, "objective": objective, "runtime_ms": elapsed,
        "events": [{"elapsed_ms": elapsed, "objective": objective,
                    "selected": selected, "kind": method}],
        "regions_attempted": 0, "regions_completed": 0, "nodes": 0,
        "accepted_steps": 0, "region_records": [], "stop_reason": "one_shot",
        "initial_wdr_ms": elapsed, "initialization_ms": elapsed,
        "preprocessing_ms": 0.0, "boundary_payload_bytes": 0,
        "feedback_payload_bytes": 0, "actual_network_bytes": 0,
    }


def multistart(candidates, model, config, seed, budget_ms):
    start = time.perf_counter()
    best, value, events, trials = [], 0.0, [], []
    attempt = 0
    while (time.perf_counter() - start) * 1000 < budget_ms:
        call_start = time.perf_counter()
        result = marginal_greedy(candidates, model, config,
                                priority_noise=0.0 if attempt == 0 else 0.25,
                                seed=seed + attempt)
        offset = (call_start - start) * 1000
        accepted = False
        # Every feasible partial greedy schedule is eligible, including a partial
        # restart whose final completion happens after the outer deadline.
        for event in result.events:
            elapsed = offset + event.elapsed_ms
            if elapsed <= budget_ms and event.objective > value + TOL:
                best, value = list(event.selected), float(event.objective)
                events.append({"elapsed_ms": elapsed, "objective": value,
                               "selected": best, "kind": "restart_improvement"})
                accepted = True
        elapsed = (time.perf_counter() - start) * 1000
        trials.append({"elapsed_ms": elapsed, "objective": float(result.objective),
                       "accepted": accepted, "selected": list(result.selected)})
        attempt += 1
    return {
        "selected": best, "objective": value,
        "runtime_ms": (time.perf_counter() - start) * 1000,
        "events": events, "restart_records": trials, "restart_trials": attempt,
        "regions_attempted": 0, "regions_completed": 0, "nodes": 0,
        "accepted_steps": len(events), "region_records": [],
        "stop_reason": "time_budget", "initial_wdr_ms": 0.0,
        "preprocessing_ms": 0.0, "boundary_payload_bytes": 0,
        "feedback_payload_bytes": 0, "actual_network_bytes": 0,
    }


def run_method(candidates, model, config, method, seed, timed):
    if method in ("greedy_wdr", "marginal_greedy"):
        return one_shot(candidates, model, config, method)
    if method == "marginal_multistart":
        return multistart(candidates, model, config, seed, max(BUDGETS))
    return plain(boundary_local_schedule(
        candidates, model, config, policy=method.removeprefix("boundary_"),
        max_regions=TIMED_REGIONS if timed else WORK_REGIONS,
        max_region_size=REGION_SIZE, node_limit=NODE_LIMIT, seed=seed,
        time_budget_ms=max(BUDGETS) if timed else None, detailed=True))


def deterministic(value):
    timing_names = {"elapsed_ms", "runtime_ms", "initial_wdr_ms", "preprocessing_ms"}
    if isinstance(value, dict):
        return {key: deterministic(item) for key, item in value.items()
                if key not in timing_names and not key.endswith("_ms")}
    if isinstance(value, list):
        return [deterministic(item) for item in value]
    return value


def validate_result(result, candidates, model, config):
    metrics = validate_selection(candidates, model, config, result["selected"])
    assert_close(metrics["objective"], result["objective"], "Final objective")
    if result["selected_ids"] != [candidates[i].id for i in result["selected"]]:
        raise AssertionError("Final candidate IDs do not match snapshot")
    previous_time, previous_value = -1.0, None
    for event in result["events"]:
        actual = validate_selection(candidates, model, config, event["selected"])
        assert_close(event["objective"], actual["objective"], "Trajectory objective")
        if event["selected_ids"] != [candidates[i].id for i in event["selected"]]:
            raise AssertionError("Trajectory candidate IDs do not match snapshot")
        if "elapsed_ms" in event:
            if not np.isfinite(event["elapsed_ms"]) or event["elapsed_ms"] < previous_time:
                raise AssertionError("Invalid trajectory clock")
            previous_time = event["elapsed_ms"]
        if previous_value is not None and event["objective"] < previous_value - TOL:
            raise AssertionError("Decreasing incumbent trajectory")
        previous_value = event["objective"]
    for region in result.get("region_records", []):
        before = validate_selection(candidates, model, config, region["before_selected"])
        after = validate_selection(candidates, model, config, region["after_selected"])
        outside = validate_selection(candidates, model, config, region["outside"])
        if set(region["outside"]) != set(region["before_selected"]) - set(region["region"]):
            raise AssertionError("Incorrect frozen outside selection")
        if set(region["after_selected"]) - set(region["region"]) != set(region["outside"]):
            raise AssertionError("A region step changed its frozen outside")
        assert_close(region["conditional_old_value"], before["objective"] - outside["objective"],
                     "Conditional old objective")
        assert_close(region["conditional_accepted_value"], after["objective"] - outside["objective"],
                     "Conditional accepted objective")
        assert_close(region["gap"], max(0.0, region["upper_bound"] - region["conditional_new_value"]),
                     "Local retained-frontier gap")
        if region["upper_bound"] < region["conditional_new_value"] - TOL:
            raise AssertionError("Invalid local upper bound")
        touched = set(r for i in region["region"] if candidates[i].is_pusch
                      for r in range(candidates[i].start_prb, candidates[i].end_prb))
        if config.condition != "higher_order":
            touched = set()
        expected_bytes = 13 * len(region["region"]) + 8 * len(touched)
        if region["boundary_payload_bytes"] != expected_bytes:
            raise AssertionError("Logical dispatch payload mismatch")
    if result.get("region_records"):
        regions = result["region_records"]
        if (result["regions_attempted"] != len(regions)
                or result["nodes"] != sum(r["nodes"] for r in regions)
                or result["regions_completed"] != sum(r["complete"] for r in regions)
                or result["accepted_steps"] != sum(r["accepted"] for r in regions)
                or result["boundary_payload_bytes"] != sum(r["boundary_payload_bytes"] for r in regions)):
            raise AssertionError("Whole-run work counters do not match recorded regions")
    for restart in result.get("restart_records", []):
        actual = validate_selection(candidates, model, config, restart["selected"])
        assert_close(restart["objective"], actual["objective"], "Restart objective")
    if result.get("actual_network_bytes", 0) != 0:
        raise AssertionError("This experiment contains no network transport")


def checkpoint_rows(records, snapshots):
    lookup = {s["snapshot_id"]: s for s in snapshots}
    cache, rows = {}, []
    for record in records:
        key = (record["snapshot_id"], record["condition"])
        if key not in cache:
            cache[key] = load_snapshot(lookup[key[0]], key[1])
        candidates, model, config = cache[key]
        result = record["result"]
        for budget in BUDGETS:
            available = [e for e in result["events"] if e["elapsed_ms"] <= budget]
            event = available[-1] if available else None
            selected = event["selected"] if event else []
            metrics = validate_selection(candidates, model, config, selected)
            completed = [r for r in result.get("region_records", []) if r["elapsed_ms"] <= budget]
            rows.append({
                "snapshot_id": record["snapshot_id"], "preset": record["preset"],
                "trial": record["trial"], "condition": record["condition"],
                "repeat": record["repeat"], "method": record["method"],
                "budget_ms": budget, "schedule_available": int(event is not None),
                "last_improvement_ms": event["elapsed_ms"] if event else 0.0,
                "selected_indices": json.dumps(selected, separators=(",", ":")),
                "selected_ids": json.dumps([candidates[i].id for i in selected], separators=(",", ":")),
                **metrics, "completed_region_records": len(completed),
                "whole_run_nodes": result.get("nodes", 0),
                "whole_run_ms": result["runtime_ms"],
                "shared_graph_ms": record["graph_build_ms"],
                "generation_ms": lookup[record["snapshot_id"]]["generation_ms"],
                "whole_run_preprocessing_ms": result.get("preprocessing_ms", 0.0),
                "whole_run_initial_wdr_ms": result.get("initial_wdr_ms", 0.0),
                "whole_run_boundary_payload_bytes": result.get("boundary_payload_bytes", 0),
                "whole_run_feedback_payload_bytes": result.get("feedback_payload_bytes", 0),
                "actual_network_bytes": 0,
                "stop_reason": result["stop_reason"],
            })
    by_key = {(r["snapshot_id"], r["condition"], r["repeat"], r["budget_ms"], r["method"]): r
              for r in rows}
    for row in rows:
        baseline = by_key[(row["snapshot_id"], row["condition"], row["repeat"],
                           row["budget_ms"], "greedy_wdr")]
        row["paired_wdr_objective"] = baseline["objective"]
        row["paired_gain"] = row["objective"] - baseline["objective"]
        row["paired_gain_pct"] = (100 * row["paired_gain"] / baseline["objective"]
                                  if baseline["objective"] > TOL else "")
    return rows



def run_diagnostics(records):
    wdr = {(r["snapshot_id"], r["condition"], r["repeat"]): r["result"]["objective"]
           for r in records if r["method"] == "greedy_wdr"}
    rows = []
    for record in records:
        result = record["result"]
        baseline = wdr[(record["snapshot_id"], record["condition"], record["repeat"])]
        events = [e for e in result["events"] if e["elapsed_ms"] <= max(BUDGETS)]
        value = events[-1]["objective"] if events else 0.0
        gain = value - baseline
        positive = [e for e in events if e["objective"] > baseline + TOL]
        reached = [e for e in events if e["objective"] >= baseline + .95 * gain - TOL] if gain > TOL else []
        regions = result.get("region_records", [])
        rows.append({
            "snapshot_id": record["snapshot_id"], "preset": record["preset"],
            "trial": record["trial"], "condition": record["condition"],
            "repeat": record["repeat"], "method": record["method"],
            "whole_run_ms": result["runtime_ms"],
            "deadline_overrun_ms": max(0.0, result["runtime_ms"] - max(BUDGETS))
                if record["method"] not in ("greedy_wdr", "marginal_greedy") else 0.0,
            "initialization_ms": result.get("initialization_ms", 0.0),
            "validation_ms": result.get("validation_ms", 0.0),
            "original_wdr_ms": result.get("initial_wdr_ms", 0.0),
            "preprocessing_ms": result.get("preprocessing_ms", 0.0),
            "region_build_ms": result.get("region_build_ms", 0.0),
            "region_solve_ms": result.get("region_solve_ms", 0.0),
            "full_evaluate_ms": result.get("full_evaluate_ms", 0.0),
            "shared_graph_ms": record["graph_build_ms"],
            "shared_model_bytes": record["shared_model_bytes"],
            "whole_run_nodes": result.get("nodes", 0),
            "whole_run_regions_attempted": result.get("regions_attempted", 0),
            "whole_run_regions_completed": result.get("regions_completed", 0),
            "accepted_steps": result.get("accepted_steps", 0),
            "restart_trials": result.get("restart_trials", 0),
            "first_positive_gain_ms": positive[0]["elapsed_ms"] if positive else "",
            "last_positive_gain_ms": positive[-1]["elapsed_ms"] if positive else "",
            "time_to_95pct_of_own_50ms_gain": reached[0]["elapsed_ms"] if reached else "",
            "on_time_final_gain": gain,
            "whole_run_boundary_payload_bytes": result.get("boundary_payload_bytes", 0),
            "whole_run_feedback_payload_bytes": result.get("feedback_payload_bytes", 0),
            "actual_network_bytes": 0, "stop_reason": result["stop_reason"],
            "mean_region_size": float(np.mean([len(r["region"]) for r in regions])) if regions else 0.0,
            "mean_interacting_outside": float(np.mean([r["boundary"]["interacting_outside_count"] for r in regions])) if regions else 0.0,
        })
    return rows


def timing_summary(rows):
    output = []
    for preset in PRESET_NAMES:
        for condition in CONDITIONS:
            for method in METHODS:
                for budget in BUDGETS:
                    group = [r for r in rows if (r["preset"], r["condition"], r["method"], r["budget_ms"])
                             == (preset, condition, method, budget)]
                    per_seed = [[r for r in group if r["trial"] == trial] for trial in range(TRIALS)]
                    gains = [np.mean([r["paired_gain"] for r in sample]) for sample in per_seed]
                    relative = [r["paired_gain_pct"] for r in group if r["paired_gain_pct"] != ""]
                    output.append({
                        "preset": preset, "condition": condition, "method": method,
                        "budget_ms": budget, "independent_snapshots": TRIALS,
                        "timing_replays": REPLAYS,
                        "mean_objective": float(np.mean([r["objective"] for r in group])),
                        "mean_paired_gain": float(np.mean(gains)),
                        "mean_paired_gain_pct": float(np.mean(relative)) if relative else "",
                        "wins": sum(g > TOL for g in gains),
                        "ties": sum(abs(g) <= TOL for g in gains),
                        "losses": sum(g < -TOL for g in gains),
                        "available_fraction": float(np.mean([r["schedule_available"] for r in group])),
                        "mean_throughput": float(np.mean([r["throughput"] for r in group])),
                        "mean_fairness": float(np.mean([r["jain_fairness"] for r in group])),
                        "median_whole_run_ms": float(np.median([r["whole_run_ms"] for r in group])),
                        "p90_whole_run_ms": float(np.quantile([r["whole_run_ms"] for r in group], .9)),
                        "median_shared_graph_ms": float(np.median([r["shared_graph_ms"] for r in group])),
                        "median_last_improvement_ms": float(np.median([r["last_improvement_ms"] for r in group])),
                    })
    return output


def fixed_summary(records, snapshots):
    lookup = {s["snapshot_id"]: s for s in snapshots}
    rows = []
    baseline_cache = {}
    for record in records:
        key = (record["snapshot_id"], record["condition"])
        candidates, model, config = load_snapshot(lookup[key[0]], key[1])
        if key not in baseline_cache:
            selected = greedy_wdr(candidates, model).selected
            baseline_cache[key] = evaluate_solution(candidates, selected, model, config)["objective"]
        result = record["result"]
        baseline = baseline_cache[key]
        rows.append({
            "snapshot_id": key[0], "preset": record["preset"], "trial": record["trial"],
            "condition": key[1], "method": record["method"],
            "objective": result["objective"], "wdr_objective": baseline,
            "gain": result["objective"] - baseline,
            "gain_pct": 100 * (result["objective"] - baseline) / baseline if baseline > TOL else "",
            "regions_attempted": result["regions_attempted"],
            "regions_completed": result["regions_completed"], "nodes": result["nodes"],
            "accepted_steps": result["accepted_steps"],
            "boundary_payload_bytes": result.get("boundary_payload_bytes", 0),
            "feedback_payload_bytes": result.get("feedback_payload_bytes", 0),
            "actual_network_bytes": 0, "stop_reason": result["stop_reason"],
        })
    return rows


def exhaustive_reference(candidates, model, config):
    if len(candidates) > 14:
        raise AssertionError("Tiny exhaustive guard exceeded")
    best, best_value, feasible = [], 0.0, 0
    for mask in range(1 << len(candidates)):
        selected = [i for i in range(len(candidates)) if mask & (1 << i)]
        if model.adjacency[np.ix_(selected, selected)].any():
            continue
        feasible += 1
        value = evaluate_solution(candidates, selected, model, config)["objective"]
        if value > best_value + TOL:
            best, best_value = selected, value
    return best, best_value, feasible


def oracle_rows(snapshots):
    rows = []
    for snapshot in snapshots:
        if snapshot["role"] != "oracle" and snapshot["preset"] != "toy":
            continue
        conditions = CONDITIONS if snapshot["role"] == "oracle" else ("hard_binary",)
        for condition in conditions:
            candidates, model, config = load_snapshot(snapshot, condition)
            if snapshot["role"] == "oracle":
                selected, value, feasible = exhaustive_reference(candidates, model, config)
                reference = "full_subset_enumeration"
            else:
                exact = exact_mwis(candidates, model)
                if exact is None:
                    raise AssertionError("Main toy exceeds exact MWIS guard")
                selected = list(exact.selected)
                value = evaluate_solution(candidates, selected, model, config)["objective"]
                feasible, reference = "", "original_exact_mwis"
            baseline = evaluate_solution(candidates, greedy_wdr(candidates, model).selected, model, config)["objective"]
            for method in ("greedy_wdr", "marginal_greedy", *[f"boundary_{p}" for p in POLICIES]):
                result = run_method(candidates, model, config, method, SEED + snapshot["trial"], False)
                result = add_id_fields(result, candidates)
                validate_result(result, candidates, model, config)
                if result["objective"] > value + TOL:
                    raise AssertionError("Heuristic exceeds matching exact reference")
                rows.append({
                    "snapshot_id": snapshot["snapshot_id"], "condition": condition,
                    "method": method, "reference": reference,
                    "num_candidates": len(candidates), "feasible_subsets": feasible,
                    "optimum": value, "objective": result["objective"],
                    "absolute_gap": max(0.0, value - result["objective"]),
                    "relative_gap": max(0.0, value - result["objective"]) / value if value > TOL else 0.0,
                    "wdr_objective": baseline,
                    "selected_indices": json.dumps(result["selected"], separators=(",", ":")),
                    "selected_ids": json.dumps(result["selected_ids"], separators=(",", ":")),
                    "optimal_selected_indices": json.dumps(selected, separators=(",", ":")),
                })
    return rows


def pilot():
    rows = []
    for preset in ("default-c", "stretch"):
        for trial in range(2):
            snapshot = make_snapshot(preset, trial, "pilot")
            for condition in ("hard_binary", "higher_order"):
                candidates, model, config = load_snapshot(snapshot, condition)
                for method in ("greedy_wdr", "marginal_greedy", "boundary_guided"):
                    result = run_method(candidates, model, config, method, SEED + trial, True)
                    rows.append({"preset": preset, "trial": trial, "condition": condition,
                                 "method": method, "num_candidates": len(candidates),
                                 "runtime_ms": result["runtime_ms"],
                                 "first_event_ms": result["events"][0]["elapsed_ms"] if result["events"] else None,
                                 "initial_wdr_ms": result.get("initial_wdr_ms", 0),
                                 "preprocessing_ms": result.get("preprocessing_ms", 0),
                                 "nodes": result.get("nodes", 0),
                                 "accepted_steps": result.get("accepted_steps", 0)})
    return {"role": "budget feasibility pilot only; excluded from held-out summaries",
            "seed_role": 2, "budgets_ms": list(BUDGETS),
            "source_sha256_lf": {name: text_hash(ROOT / name) for name in SOURCES}, "rows": rows}


def build_figure(out, summaries, fixed_records, snapshots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"greedy_wdr": "#636363", "marginal_greedy": "#A6761D",
              "marginal_multistart": "#7570B3", "boundary_guided": "#1B9E77",
              "boundary_random": "#D95F02", "boundary_cyclic": "#1F78B4"}
    labels = {"greedy_wdr": "Original WDR", "marginal_greedy": "True marginal",
              "marginal_multistart": "Marginal restarts", "boundary_guided": "Guided regions",
              "boundary_random": "Random regions", "boundary_cyclic": "Cyclic regions"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    titles = ("Hard conflicts", "Pair penalties", "Pair + aggregate penalties")
    for ax, condition, title in zip(axes[0], CONDITIONS, titles):
        for method in METHODS:
            group = [r for r in summaries if r["preset"] == "default-c"
                     and r["condition"] == condition and r["method"] == method]
            ax.plot(BUDGETS, [r["mean_paired_gain_pct"] for r in group], marker="o",
                    color=colors[method], label=labels[method], linewidth=1.5)
        ax.set(xscale="log", title=title, xlabel="Solver budget (ms)",
               ylabel="Gain over same-budget WDR (%)")
        ax.set_xticks(BUDGETS, [f"{b:g}" for b in BUDGETS])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axhline(0, color="#AAAAAA", linewidth=.7)
        ax.grid(alpha=.18)
    ax = axes[1, 0]
    fixed = fixed_summary(fixed_records, snapshots)
    for method in ("boundary_guided", "boundary_random", "boundary_cyclic"):
        group = [r for r in fixed if r["preset"] == "default-c" and r["condition"] == "higher_order"
                 and r["method"] == method]
        ax.scatter(np.mean([r["nodes"] for r in group]), np.mean([r["gain_pct"] for r in group]),
                   s=70, color=colors[method], label=labels[method])
    ax.set(title="Fixed work: 32 attempted regions", xlabel="Visited search nodes (mean)",
           ylabel="Objective gain over WDR (%)")
    ax.grid(alpha=.18)
    ax = axes[1, 1]
    for method in ("boundary_guided", "boundary_random", "boundary_cyclic"):
        group = [r for r in fixed_records if r["preset"] == "default-c"
                 and r["condition"] == "higher_order" and r["method"] == method]
        paths = []
        for record in group:
            result = record["result"]
            baseline = result["events"][0]["objective"]
            current, path = baseline, [0.0]
            for region in result["region_records"]:
                current += region["conditional_accepted_value"] - region["conditional_old_value"]
                path.append(100 * (current - baseline) / baseline)
            path.extend([path[-1]] * (WORK_REGIONS + 1 - len(path)))
            paths.append(path)
        ax.plot(range(WORK_REGIONS + 1), np.mean(paths, axis=0),
                color=colors[method], label=labels[method])
    ax.set(title="Accepted progress, fixed work", xlabel="Attempted regions",
           ylabel="Objective gain over WDR (%)")
    ax.grid(alpha=.18)
    ax = axes[1, 2]
    for method in METHODS:
        group = [r for r in summaries if r["preset"] == "default-c" and r["condition"] == "higher_order"
                 and r["method"] == method]
        if method in ("greedy_wdr", "marginal_greedy"):
            group = group[-1:]
        ax.plot([min(r["budget_ms"], r["median_whole_run_ms"]) for r in group],
                [r["mean_paired_gain_pct"] for r in group], marker="o",
                color=colors[method], label=labels[method])
    ax.set(xscale="log", title="Observed quality / solver-time frontier",
           xlabel="Budget or completed one-shot time (ms)", ylabel="Gain over WDR (%)")
    ax.grid(alpha=.18)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .01))
    fig.suptitle("Original CGWS candidates: paired scheduling improvements\n"
                 "Default-C, 12 independent snapshots, three CPU timing replays", fontsize=13)
    fig.tight_layout(rect=(0, .09, 1, .93))
    fig.savefig(out / "boundary_scheduling.png", dpi=180)
    plt.close(fig)


def generate(out, pilot_data=None):
    out.mkdir(parents=True, exist_ok=True)
    sources = {name: text_hash(ROOT / name) for name in SOURCES}
    snapshots = [make_snapshot(preset, trial) for preset in PRESET_NAMES for trial in range(TRIALS)]
    snapshots += [make_snapshot("tiny-reference", trial, "oracle") for trial in range(TRIALS)]
    if pilot_data is None:
        pilot_data = pilot()
    # Warm-up uses a disjoint pilot input. It does not contribute observations.
    warm = make_snapshot("default-c", 3, "pilot")
    wc, wm, wf = load_snapshot(warm, "higher_order")
    for method in METHODS:
        run_method(wc, wm, wf, method, SEED, True)
    order_rng = np.random.default_rng(np.random.SeedSequence([SEED, 99]))
    timed, fixed = [], []
    for index, snapshot in enumerate(s for s in snapshots if s["role"] == "main"):
        for ci, condition in enumerate(CONDITIONS):
            seed = SEED + index * 31 + ci
            for repeat in range(REPLAYS):
                candidates, state, config = unpack_snapshot(snapshot, condition)
                begin = time.perf_counter()
                model = build_conflict_model(candidates, config, state)
                graph_ms = (time.perf_counter() - begin) * 1000
                for position, method in enumerate(order_rng.permutation(METHODS)):
                    result = add_id_fields(run_method(candidates, model, config, str(method), seed, True), candidates)
                    validate_result(result, candidates, model, config)
                    timed.append({
                        "snapshot_id": snapshot["snapshot_id"], "snapshot_sha256": snapshot["snapshot_sha256"],
                        "preset": snapshot["preset"], "trial": snapshot["trial"], "condition": condition,
                        "repeat": repeat, "method": str(method), "method_position": position,
                        "algorithm_seed": seed, "graph_build_ms": graph_ms,
                        "shared_model_bytes": model.adjacency.nbytes + model.pressure.nbytes + model.soft_penalty.nbytes,
                        "result": result,
                    })
            for policy in POLICIES:
                method = f"boundary_{policy}"
                result = add_id_fields(run_method(candidates, model, config, method, seed, False), candidates)
                validate_result(result, candidates, model, config)
                fixed.append({"snapshot_id": snapshot["snapshot_id"],
                              "snapshot_sha256": snapshot["snapshot_sha256"],
                              "preset": snapshot["preset"], "trial": snapshot["trial"],
                              "condition": condition, "method": method, "algorithm_seed": seed,
                              "result": deterministic(result)})
        print(f"completed {index + 1}/48 snapshots", flush=True)
    rows = checkpoint_rows(timed, snapshots)
    summaries = timing_summary(rows)
    references = oracle_rows(snapshots)
    write_json(out / "snapshots.json", snapshots)
    write_json(out / "pilot.json", pilot_data)
    write_jsonl(out / "timed_runs.jsonl", timed)
    write_jsonl(out / "fixed_work_runs.jsonl", fixed)
    write_csv(out / "checkpoints.csv", rows)
    write_csv(out / "timing_summary.csv", summaries)
    write_csv(out / "run_diagnostics.csv", run_diagnostics(timed))
    write_csv(out / "fixed_work_summary.csv", fixed_summary(fixed, snapshots))
    write_csv(out / "oracle_references.csv", references)
    build_figure(out, summaries, fixed, snapshots)
    if sources != {name: text_hash(ROOT / name) for name in SOURCES}:
        raise AssertionError("Source changed during experiment")
    manifest = {
        "seed": SEED, "presets": list(PRESET_NAMES), "conditions": list(CONDITIONS),
        "independent_snapshots_per_preset": TRIALS, "timing_replays": REPLAYS,
        "budgets_ms": list(BUDGETS), "methods": list(METHODS),
        "max_region_size": REGION_SIZE, "nodes_per_region_cap": NODE_LIMIT,
        "fixed_work_regions": WORK_REGIONS, "timed_regions_cap": TIMED_REGIONS,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "processor": platform.processor(),
                        "verified_cpu": "Intel Core Ultra 9 185H, 16 cores / 22 logical processors",
                        "verified_gpu": "NVIDIA GeForce RTX 4060 Laptop GPU, 8 GiB, driver 591.59",
                        "gpu_execution": False},
        "budget_choice": "Disjoint pilot initially inspected 2/10/50 ms. Before equivalent vectorization of validation and interval checks, verified initialization took 2.54–7.43 ms and marginal greedy completed in 2.89–10.37 ms. Formal checkpoints were frozen at 10/25/50 ms before held-out runs; pilot.json records the post-optimization confirmation and pilot_before_optimization.json preserves the original measurements. No policy hyperparameter was selected on held-out quality.",
        "sampling": "One fresh user state and slot per independent snapshot; conditions share the exact candidates. Replays are timing observations, not extra independent samples. Pilot entropy role 2 is disjoint from main role 0 and tiny oracle role 1.",
        "timing": "One warmed CPU process; shuffled method order independently for every case and replay. Each boundary call includes unchanged WDR, preprocessing, search and incumbent validation. One 50 ms run supplies 10/25/50 ms trajectory prefixes; these are recorded incumbent timestamps, not a hard-real-time API guarantee. Late improvements are unavailable. Whole-run time may exceed budget while stopping an atomic operation. Original graph construction is timed separately on the same candidates; snapshot decoding is excluded; user-state/candidate generation is recorded separately. Reporting/verification/plots are outside solver timers. No CPU pinning or operating-system isolation.",
        "controls": "Original deterministic WDR is unchanged. True-marginal greedy uses the complete objective. Its restart wrapper uses positive-marginal priority noise 0.25 and keeps the best on-time schedule. Marginal and restart controls expose all valid partial-greedy events, including partial restarts that complete after the outer deadline; original WDR retains its unchanged one-shot interface. Guided/random/cyclic share initialization, boundary representation, local search kernel and caps.",
        "statistics": "Means and wins/ties/losses use the same 12 independent snapshots per preset/condition; three timing replays are averaged within snapshot for win counts. No pooled-significance or network-generalization claim. All conditions and negative outcomes are retained.",
        "communication": "No network transport is used: actual_network_bytes=0. Boundary/feedback bytes sum explicitly typed dispatch/reply summaries only for regions sent to the local solver, including repeats. Static region models, headers, synchronization and globally informed root selection are excluded from those bytes. Guided scoring of extra candidate regions uses the full in-memory model and is charged CPU time. These counts are neither transmitted traffic nor end-to-end distributed communication cost or a demonstrated saving.",
        "convergence": "Positive accepted improvements are monotone after initialization. Budget exhaustion or attempted-region caps do not prove a neighborhood optimum or global optimum. Local search bounds concern the fixed-outside subproblem only.",
        "verification": "Reconstruct every frozen snapshot from its seed; re-evaluate every recorded selection and trajectory through the original evaluator and independent user/strict-PRB checks; derive all checkpoint/summary tables again; replay fixed-work policies and tiny oracles. Preserve recorded wall-clock observations rather than expecting identical deadlines on rerun.",
        "hash_policy": "SHA-256 for UTF-8 source/text artifacts after CRLF and CR to LF normalization; binary PNG uses raw SHA-256.",
        "source_sha256_lf": sources,
        "artifact_sha256_lf": {name: text_hash(out / name) for name in
                               (*TEXT_ARTIFACTS, *(("pilot_before_optimization.json",)
                                  if (out / "pilot_before_optimization.json").exists() else ()))},
        "binary_sha256": {"boundary_scheduling.png": hashlib.sha256((out / "boundary_scheduling.png").read_bytes()).hexdigest()},
        "counts": {"snapshots": len(snapshots), "timed_runs": len(timed),
                   "checkpoints": len(rows), "fixed_work_runs": len(fixed),
                   "oracle_rows": len(references)},
    }
    write_json(out / "manifest.json", manifest)
    print("Generated paired boundary scheduling study.", flush=True)


def verify(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for name, digest in manifest["source_sha256_lf"].items():
        if text_hash(ROOT / name) != digest:
            raise AssertionError(f"Source hash mismatch: {name}")
    for name, digest in manifest["artifact_sha256_lf"].items():
        if text_hash(out / name) != digest:
            raise AssertionError(f"Artifact hash mismatch: {name}")
    for name, digest in manifest["binary_sha256"].items():
        if hashlib.sha256((out / name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Binary hash mismatch: {name}")
    snapshots = json.loads((out / "snapshots.json").read_text(encoding="utf-8"))
    lookup = {s["snapshot_id"]: s for s in snapshots}
    expected_snapshots = {f"main/{p}/{t:02d}" for p in PRESET_NAMES for t in range(TRIALS)}
    expected_snapshots |= {f"oracle/tiny-reference/{t:02d}" for t in range(TRIALS)}
    if set(lookup) != expected_snapshots or len(snapshots) != len(expected_snapshots):
        raise AssertionError("Snapshot coverage mismatch")
    for snapshot in snapshots:
        regenerated = make_snapshot(snapshot["preset"], snapshot["trial"], snapshot["role"])
        if regenerated["snapshot_sha256"] != snapshot["snapshot_sha256"]:
            raise AssertionError("Seed replay differs")
        payload = {k: v for k, v in snapshot.items() if k not in ("snapshot_sha256", "generation_ms")}
        if object_hash(payload) != snapshot["snapshot_sha256"]:
            raise AssertionError("Snapshot payload hash mismatch")
    timed, fixed = read_jsonl(out / "timed_runs.jsonl"), read_jsonl(out / "fixed_work_runs.jsonl")
    cache = {}
    for record in timed + fixed:
        key = (record["snapshot_id"], record["condition"])
        if key not in cache:
            cache[key] = load_snapshot(lookup[key[0]], key[1])
        candidates, model, config = cache[key]
        validate_result(record["result"], candidates, model, config)
        if record["snapshot_sha256"] != lookup[key[0]]["snapshot_sha256"]:
            raise AssertionError("Run snapshot mismatch")
    expected_keys = {(s["snapshot_id"], c, r, m) for s in snapshots if s["role"] == "main"
                     for c in CONDITIONS for r in range(REPLAYS) for m in METHODS}
    actual_keys = [(r["snapshot_id"], r["condition"], r["repeat"], r["method"]) for r in timed]
    if set(actual_keys) != expected_keys or len(actual_keys) != len(expected_keys):
        raise AssertionError("Timing coverage mismatch")
    expected_fixed = {(s["snapshot_id"], c, f"boundary_{p}")
                      for s in snapshots if s["role"] == "main"
                      for c in CONDITIONS for p in POLICIES}
    fixed_keys = [(r["snapshot_id"], r["condition"], r["method"]) for r in fixed]
    if set(fixed_keys) != expected_fixed or len(fixed_keys) != len(expected_fixed):
        raise AssertionError("Fixed-work coverage mismatch")
    replayed_baselines = {}
    for record in timed:
        if record["method"] not in ("greedy_wdr", "marginal_greedy"):
            continue
        key = (record["snapshot_id"], record["condition"], record["method"])
        if key not in replayed_baselines:
            candidates, model, config = cache[key[:2]]
            replayed_baselines[key] = add_id_fields(
                one_shot(candidates, model, config, record["method"]), candidates)
        replay = replayed_baselines[key]
        if (replay["selected"] != record["result"]["selected"]
                or [(e["selected"], e["objective"], e["kind"]) for e in replay["events"]]
                   != [(e["selected"], e["objective"], e["kind"]) for e in record["result"]["events"]]):
            raise AssertionError("Deterministic baseline selection replay differs")
    for index, record in enumerate(fixed):
        candidates, model, config = cache[(record["snapshot_id"], record["condition"])]
        replay = add_id_fields(run_method(candidates, model, config, record["method"],
                                        record["algorithm_seed"], False), candidates)
        if canonical(deterministic(replay)) != canonical(record["result"]):
            raise AssertionError(f"Fixed-work replay mismatch: {record['snapshot_id']} {record['method']}")
        if (index + 1) % 72 == 0:
            print(f"verified {index + 1}/{len(fixed)} fixed-work runs", flush=True)
    rows = checkpoint_rows(timed, snapshots)
    tables = {"checkpoints.csv": rows, "timing_summary.csv": timing_summary(rows),
              "run_diagnostics.csv": run_diagnostics(timed),
              "fixed_work_summary.csv": fixed_summary(fixed, snapshots),
              "oracle_references.csv": oracle_rows(snapshots)}
    for name, values in tables.items():
        if csv_text(values) != (out / name).read_text(encoding="utf-8"):
            raise AssertionError(f"Recomputed table mismatch: {name}")
    print("PASS: frozen inputs, original-objective selections, anytime prefixes, fixed-work replays, exact references, summaries and hashes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "boundary_scheduling")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.verify:
        verify(out)
    elif args.pilot:
        out.mkdir(parents=True, exist_ok=True)
        result = pilot()
        write_json(out / "pilot.json", result)
        print(json.dumps(result, indent=2))
    else:
        stored_pilot = out / "pilot.json"
        generate(out, json.loads(stored_pilot.read_text(encoding="utf-8")) if stored_pilot.exists() else None)


if __name__ == "__main__":
    main()
