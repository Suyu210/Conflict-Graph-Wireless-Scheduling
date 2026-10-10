"""Compare boundary-conditioned proposal batches with unchanged CGWS baselines.

Fixed region budgets and deadline-limited experiments are reported separately.
All executions are local. Protocol counters describe packed logical messages;
they are not observed network traffic or an estimate of network latency.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_boundary_scheduler_study import (
    CONDITIONS, PRESET_NAMES, canonical, load_snapshot, make_snapshot,
    object_hash, plain, text_hash, validate_selection, write_csv, write_json,
    unpack_snapshot,
)
from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_scheduler import boundary_local_schedule
from rrmbg.guarded_marginal import guarded_marginal
from rrmbg.batch_scheduler import boundary_batch_schedule
from rrmbg.config import PRESETS

SEED = 20261010
METHODS = (
    "greedy_wdr", "guarded_marginal", "boundary_guided", "boundary_random",
    "batch_single", "batch_commit_one", "batch_multi", "batch_thread4",
    "batch_unshared",
)
TIMED_METHODS = ("greedy_wdr", "guarded_marginal", "boundary_guided",
                 "boundary_random", "batch_single", "batch_multi", "batch_thread4")
SOURCES = (
    "rrmbg/algorithms.py", "rrmbg/graph.py", "rrmbg/metrics.py",
    "rrmbg/synthetic.py", "rrmbg/config.py", "rrmbg/boundary_scheduler.py",
    "rrmbg/guarded_marginal.py", "rrmbg/batch_scheduler.py",
    "experiments/run_boundary_scheduler_study.py",
    "experiments/run_batch_scheduler_study.py",
)
LABELS = {
    "greedy_wdr": "WDR", "guarded_marginal": "Guarded marginal",
    "boundary_guided": "Boundary B&B guided", "boundary_random": "Boundary B&B random",
    "batch_single": "Batch K=1", "batch_commit_one": "Batch K=8, commit=1",
    "batch_multi": "Batch K=8", "batch_thread4": "Batch K=8, 4 threads",
    "batch_unshared": "Batch K=8, repeated boundary",
}


def source_hashes():
    return {p: text_hash(ROOT / p) for p in SOURCES}


def independent_objective(candidates, selected, model, config):
    """Recompute the mathematical objective without evaluate_solution."""
    selected = list(selected)
    if len(selected) != len(set(selected)):
        raise AssertionError("Duplicate selection")
    if any(type(i) is not int or i < 0 or i >= len(candidates) for i in selected):
        raise AssertionError("Invalid position")
    if any(model.adjacency[i, j] for k, i in enumerate(selected) for j in selected[k+1:]):
        raise AssertionError("Hard conflict")
    weight = sum(candidates[i].weight for i in selected)
    soft = sum(float(model.soft_penalty[i, j])
               for k, i in enumerate(selected) for j in selected[k+1:])
    higher = 0.0
    if config.condition == "higher_order":
        load = [sum(candidates[i].is_pusch and candidates[i].start_prb <= r < candidates[i].end_prb
                    for i in selected) for r in range(config.num_prbs)]
        higher = config.higher_order_lambda * sum(max(0, k-config.higher_order_threshold)**2 for k in load)
    return float(weight-soft-higher)


def block_snapshot(trial, blocks=8):
    """Independent toy-sized blocks with separate users and PRB factors."""
    components = [make_snapshot("toy", 1000+trial*blocks+b) for b in range(blocks)]
    users, prbs = PRESETS["toy"].num_users, PRESETS["toy"].num_prbs
    states, candidates = [], []
    for b, source in enumerate(components):
        local, state, _ = unpack_snapshot(source, "hard_binary")
        states.append(state)
        for candidate in local:
            candidates.append(replace(candidate, id=len(candidates),
                                      users=tuple(u+b*users for u in candidate.users),
                                      start_prb=candidate.start_prb+b*prbs))
    correlations = np.zeros((users*blocks, users*blocks))
    for b, state in enumerate(states):
        correlations[b*users:(b+1)*users, b*users:(b+1)*users] = state.correlations
    config = replace(PRESETS["toy"], name="independent-blocks", num_users=users*blocks,
                     num_prbs=prbs*blocks, num_slots=1, seeds=1)
    payload = {"snapshot_id": f"structured/blocks-{blocks}/{trial:02d}",
               "role": "structured", "preset": f"blocks-{blocks}", "trial": trial,
               "seed_entropy": [SEED, 1, blocks, trial], "config": plain(config),
               "user_state": {"channel_vectors": np.concatenate([s.channel_vectors for s in states]).tolist(),
                              "base_rates": np.concatenate([s.base_rates for s in states]).tolist(),
                              "priorities": np.concatenate([s.priorities for s in states]).tolist(),
                              "correlations": correlations.tolist()},
               "candidates": plain(candidates),
               "component_snapshot_hashes": [s["snapshot_sha256"] for s in components]}
    return {**payload, "snapshot_sha256": object_hash(payload), "generation_ms": 0.0}


def call_method(candidates, model, config, method, seed, budget_ms):
    timed = budget_ms is not None
    if method == "greedy_wdr":
        return greedy_wdr(candidates, model)
    if method == "guarded_marginal":
        return guarded_marginal(candidates, model, config, time_budget_ms=budget_ms)
    if method.startswith("boundary_"):
        return boundary_local_schedule(candidates, model, config,
            policy=method.removeprefix("boundary_"), max_regions=512 if timed else 32,
            max_region_size=14, node_limit=4096, seed=seed,
            time_budget_ms=budget_ms, detailed=False)
    return boundary_batch_schedule(candidates, model, config,
        max_rounds=64 if timed else 4, max_regions_per_round=8, max_region_size=14,
        num_proposals=1 if method == "batch_single" else 8,
        commit_limit=1 if method == "batch_commit_one" else None,
        share_boundary=method != "batch_unshared", seed=seed,
        backend="thread" if method == "batch_thread4" else "serial",
        max_workers=4, time_budget_ms=budget_ms, detailed=True)


def measured_run(snapshot, candidates, model, config, method, replay, budget_ms, suite, seed):
    start = time.perf_counter()
    result = call_method(candidates, model, config, method, seed, budget_ms)
    call_ms = (time.perf_counter()-start)*1000
    validation_start = time.perf_counter()
    selected = [int(i) for i in result.selected]
    metrics = validate_selection(candidates, model, config, selected)
    objective = independent_objective(candidates, selected, model, config)
    if abs(objective-metrics["objective"]) > 1e-8:
        raise AssertionError("Objective evaluators disagree")
    if hasattr(result, "objective") and abs(objective-result.objective) > 1e-8:
        raise AssertionError("Returned objective disagrees with independent evaluator")
    validation_ms = (time.perf_counter()-validation_start)*1000
    complete_ms = (time.perf_counter()-start)*1000
    payload = plain(result)
    if payload.get("actual_network_bytes", 0) != 0:
        raise AssertionError("Local-only execution cannot report network traffic")
    events = payload.get("events", [])
    if any(events[i+1]["objective"]+1e-8 < events[i]["objective"] for i in range(len(events)-1)):
        raise AssertionError("Nonmonotone accepted trajectory")
    if not events:
        events = [{"elapsed_ms": complete_ms, "objective": objective, "kind": "initial_wdr"}]
    available = [event for event in events if budget_ms is None or event["elapsed_ms"] <= budget_ms]
    objective_by_budget = float(available[-1]["objective"]) if available else None
    initial_available = budget_ms is None or events[0]["elapsed_ms"] <= budget_ms
    return {"suite": suite, "snapshot_id": snapshot["snapshot_id"],
            "snapshot_sha256": snapshot["snapshot_sha256"], "preset": snapshot["preset"],
            "condition": config.condition, "trial": snapshot["trial"], "replay": replay,
            "method": method, "seed": seed, "budget_ms": budget_ms,
            "n_candidates": len(candidates), "objective": objective,
            "objective_by_budget": objective_by_budget,
            "initial_solution_available_by_budget": initial_available,
            "final_return_available_by_budget": budget_ms is None or complete_ms <= budget_ms,
            "selected": selected, "selected_ids": [candidates[i].id for i in selected],
            "call_wall_ms": call_ms, "external_validation_ms": validation_ms,
            "complete_wall_ms": complete_ms, "metrics": metrics, "result": payload}


def flatten(record, wdr_value):
    r = record["result"]
    batch = record["method"].startswith("batch_")
    legacy = record["method"].startswith("boundary_")
    logical_bytes = int(r.get("communication_bytes", 0)) if batch else None
    legacy_bytes = int(r.get("boundary_payload_bytes", 0)+r.get("feedback_payload_bytes", 0)) if legacy else None
    fields = {key: record[key] for key in ("suite", "snapshot_id", "preset", "condition", "trial",
              "replay", "method", "budget_ms", "n_candidates", "objective", "call_wall_ms",
              "external_validation_ms", "complete_wall_ms", "shared_graph_build_ms",
              "objective_by_budget", "initial_solution_available_by_budget",
              "final_return_available_by_budget")}
    fields.update({"wdr_objective": wdr_value,
        "gain_pct": 100*(record["objective"]-wdr_value)/max(abs(wdr_value), 1e-12),
        "gain_by_budget_pct": 100*(record["objective_by_budget"]-wdr_value)/max(abs(wdr_value), 1e-12) if record["objective_by_budget"] is not None else None,
        "selected": json.dumps(record["selected"], separators=(",", ":")),
        "logical_protocol_bytes": logical_bytes,
        "legacy_summary_payload_bytes": legacy_bytes,
        "actual_network_bytes": int(r.get("actual_network_bytes", 0)),
        "static_model_bytes_per_replica": r.get("static_model_bytes") if batch else None,
        "communication_encode_ms": r.get("communication_encode_ms") if batch else None,
        "request_messages": r.get("request_messages") if batch else None,
        "response_messages": r.get("response_messages") if batch else None,
        "commit_messages": r.get("commit_messages") if batch else None,
        "request_bytes": r.get("request_bytes") if batch else None,
        "response_bytes": r.get("response_bytes") if batch else None,
        "commit_bytes": r.get("commit_bytes") if batch else None,
        "rounds": r.get("rounds") if batch else None,
        "regions_attempted": r.get("regions_attempted", 0),
        "proposals": r.get("proposals") if batch else None,
        "scored_candidates": r.get("scored_candidates") if batch else None,
        "bnb_nodes": r.get("nodes") if legacy else None,
        "accepted_steps": r.get("accepted_steps", 0),
        "accepted_regions": sum(r.get("batch_sizes", [])) if batch else r.get("accepted_steps", 0),
        "max_batch_size": max(r.get("batch_sizes", []), default=0) if batch else None,
        "mean_batch_size": float(np.mean(r["batch_sizes"])) if batch and r.get("batch_sizes") else (0 if batch else None),
        "initial_wdr_ms": r.get("initial_wdr_ms", r.get("runtime_ms", 0)),
        "kernel_ms": r.get("kernel_ms") if batch else r.get("region_solve_ms"),
        "construction_ms": r.get("construction_ms") if batch else r.get("region_build_ms"),
        "arbitration_ms": r.get("arbitration_ms") if batch else None,
        "worker_total_ms": sum(r.get("worker_durations_ms", [])) if batch else None,
        "full_evaluate_ms": r.get("full_evaluate_ms", 0),
        "stop_reason": r.get("stop_reason", "one_shot"),
        "deadline_overshoot_ms": max(0.0, record["complete_wall_ms"]-record["budget_ms"]) if record["budget_ms"] is not None else 0.0,
    })
    return fields


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["suite"], row["preset"], row["condition"], row["method"], row["budget_ms"])].append(row)
    output = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(str(v) for v in item[0])):
        suite, preset, condition, method, budget = key
        item = {"suite": suite, "preset": preset, "condition": condition,
                "method": method, "budget_ms": budget, "runs": len(values),
                "snapshots": len({r["snapshot_id"] for r in values}),
                "mean_gain_pct": float(np.mean([r["gain_pct"] for r in values])),
                "min_gain_pct": min(r["gain_pct"] for r in values),
                "mean_objective": float(np.mean([r["objective"] for r in values])),
                "median_complete_ms": float(np.median([r["complete_wall_ms"] for r in values])),
                "p95_complete_ms": float(np.percentile([r["complete_wall_ms"] for r in values], 95)),
                "mean_call_ms": float(np.mean([r["call_wall_ms"] for r in values])),
                "improved_run_fraction": float(np.mean([r["gain_pct"] > 1e-8 for r in values])),
                "initial_available_by_budget_fraction": float(np.mean([r["initial_solution_available_by_budget"] for r in values])),
                "final_return_available_by_budget_fraction": float(np.mean([r["final_return_available_by_budget"] for r in values])),
                "mean_shared_graph_build_ms": float(np.mean([r["shared_graph_build_ms"] for r in values])),
                "mean_gain_by_budget_pct_available_only": float(np.mean([r["gain_by_budget_pct"] for r in values if r["gain_by_budget_pct"] is not None])) if any(r["gain_by_budget_pct"] is not None for r in values) else None}
        for field in ("logical_protocol_bytes", "legacy_summary_payload_bytes", "rounds", "proposals",
                      "scored_candidates", "bnb_nodes", "regions_attempted", "accepted_regions",
                      "max_batch_size", "mean_batch_size", "request_messages", "response_messages",
                      "commit_messages", "initial_wdr_ms", "kernel_ms", "construction_ms",
                      "arbitration_ms", "worker_total_ms", "full_evaluate_ms", "deadline_overshoot_ms"):
            observed = [r[field] for r in values if r[field] is not None]
            item["mean_"+field] = float(np.mean(observed)) if observed else None
        output.append(item)
    return output


def plot_from_csv(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (out/"runs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = dict(zip(METHODS, plt.cm.tab10.colors))
    def mean(group, field):
        return float(np.mean([float(r[field]) for r in group])) if group else float("nan")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for axis, condition in zip(axes, CONDITIONS):
        for method in METHODS:
            if method == "batch_unshared":
                continue
            group = [r for r in rows if r["suite"] == "fixed" and r["condition"] == condition and r["method"] == method]
            if not group:
                continue
            axis.scatter(np.median([float(r["complete_wall_ms"]) for r in group]), mean(group, "gain_pct"),
                         color=colors[method], label=LABELS[method], s=48)
        axis.set(xlabel="Median complete call + check (ms)", ylabel="Mean gain over WDR (%)", title=condition.replace("_", " "))
        axis.set_xscale("log")
        axis.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Original snapshots: fixed region budgets, measured local CPU time")
    fig.tight_layout(rect=(0, .15, 1, .94))
    fig.savefig(out/"quality_runtime.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for j, method in enumerate(("batch_multi", "batch_unshared")):
        vals = [mean([r for r in rows if r["suite"] == "fixed" and r["condition"] == c and r["method"] == method], "logical_protocol_bytes")/1024 for c in CONDITIONS]
        axes[0].bar(np.arange(3)+(j-.5)*.34, vals, .34, label=LABELS[method])
    axes[0].set(xticks=np.arange(3), xticklabels=[c.replace("_", "\n") for c in CONDITIONS], ylabel="Mean packed logical protocol (KiB)", title="Boundary sharing; actual network bytes = 0")
    axes[0].legend(fontsize=8)
    for j, suite in enumerate(("fixed", "structured")):
        group = [r for r in rows if r["suite"] == suite and r["method"] == "batch_multi"]
        axes[1].bar(j, mean(group, "mean_batch_size"), color=("#3274A1", "#E1812C")[j])
    axes[1].set(xticks=[0, 1], xticklabels=["Original graphs", "Independent blocks"], ylabel="Mean accepted batch width", title="Successful batches; calls with no batch count as 0")
    fig.tight_layout()
    fig.savefig(out/"communication_batches.png", dpi=180)
    plt.close(fig)
    timed = [r for r in rows if r["suite"] == "timed"]
    if timed:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        budgets = sorted({float(r["budget_ms"]) for r in timed})
        for method in TIMED_METHODS:
            groups = [[r for r in timed if r["method"] == method and float(r["budget_ms"]) == b] for b in budgets]
            axes[0].plot(budgets, [mean(g, "gain_pct") for g in groups], marker="o", label=LABELS[method], color=colors[method])
            axes[1].plot(budgets, [np.percentile([float(r["complete_wall_ms"]) for r in g], 95) for g in groups], marker="o", color=colors[method])
        axes[0].set(xlabel="Requested cooperative budget (ms)", ylabel="Mean gain over WDR (%)", title="Deadline-limited calls")
        axes[1].plot(budgets, budgets, "k--", linewidth=1, label="Budget")
        axes[1].set(xlabel="Requested cooperative budget (ms)", ylabel="95th-percentile complete time (ms)", title="Actual completion includes validation")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out/"timed_quality.png", dpi=180)
        plt.close(fig)


def run(out, trials=6, replays=2, structured_trials=4, timed_trials=3, budgets=(25.0, 50.0)):
    out.mkdir(parents=True, exist_ok=True)
    start_hashes = source_hashes()
    source = ROOT/"reports/boundary_scheduling/snapshots.json"
    original = json.loads(source.read_text(encoding="utf-8"))
    snapshots = [s for s in original if s["preset"] in PRESET_NAMES and s["trial"] < trials]
    if len(snapshots) != len(PRESET_NAMES)*trials:
        raise ValueError("Requested trials not available in frozen source snapshots")
    snapshots.extend(block_snapshot(i) for i in range(structured_trials))
    write_json(out/"snapshots.json", snapshots)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
        "seed": SEED, "trials_per_original_preset": trials, "replays": replays,
        "structured_trials": structured_trials, "independent_blocks": 8,
        "timed_trials": timed_trials, "budgets_ms": list(budgets), "methods": METHODS,
        "source_hashes": start_hashes, "input_source_sha256": text_hash(source),
        "execution": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
                      "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
                      "logical_cpu_count": os.cpu_count(), "thread_workers": 4,
                      "thread_pool": "cold pool constructed inside each call",
                      "actual_network_bytes": 0, "gpu_execution": False},
        "accounting": {"fixed_budget": "32 region attempts, max region size 14; proposal count and B&B node work differ",
            "batch": "4 rounds x 8 regions; K=1 or K=8; original WDR warm start included",
            "boundary": "32 regions, 4096 B&B node limit per region",
            "timed": "whole-call cooperative deadline; fixed maximum 512 regions; late returns recorded; objective_by_budget is null if no validated event is available",
            "graph": "shared_graph_build_ms records shared snapshot unpacking and graph construction once per case",
            "complete_wall_ms": "algorithm call including warm start and its validation, followed by independent external validation",
            "excluded": "candidate generation, graph construction, result serialization and file I/O",
            "protocol": "new batch packed logical request/response/commit counters; network not executed",
            "legacy_payload": "legacy boundary summary bytes reported in a separate column; not equivalent to complete protocol",
            "comparisons": "fixed-region budgets are not equal operation budgets; compare quality, counted work and measured wall time jointly"}}
    write_json(out/"manifest.json", manifest)
    records, wdr_values = [], {}
    stream_path = out/"runs.jsonl"
    with stream_path.open("w", encoding="utf-8", newline="\n") as stream:
        def execute(snapshot, candidates, model, config, suite, budget_ms, methods):
            seed = SEED+snapshot["trial"]*17+CONDITIONS.index(config.condition)*101
            for replay in range(replays):
                order = list(methods)
                np.random.default_rng(seed+replay*1009+(0 if budget_ms is None else int(budget_ms))).shuffle(order)
                for method in order:
                    record = measured_run(snapshot, candidates, model, config, method, replay, budget_ms, suite, seed)
                    record["shared_graph_build_ms"] = graph_build_ms
                    records.append(record)
                    stream.write(canonical(record)+"\n")
                stream.flush()
        for index, snapshot in enumerate(snapshots):
            suite = "structured" if snapshot["role"] == "structured" else "fixed"
            for condition in CONDITIONS:
                graph_start = time.perf_counter()
                candidates, model, config = load_snapshot(snapshot, condition)
                graph_build_ms = (time.perf_counter()-graph_start)*1000
                reference = greedy_wdr(candidates, model)
                wdr_values[(snapshot["snapshot_id"], condition)] = independent_objective(candidates, reference.selected, model, config)
                execute(snapshot, candidates, model, config, suite, None, METHODS)
                if (suite == "fixed" and snapshot["preset"] in ("default-c", "stretch")
                        and snapshot["trial"] < timed_trials and condition in ("hard_binary", "higher_order")):
                    for budget in budgets:
                        execute(snapshot, candidates, model, config, "timed", budget, TIMED_METHODS)
            print(f"Completed {index+1}/{len(snapshots)} snapshots ({len(records)} calls)", flush=True)
    if source_hashes() != start_hashes:
        raise RuntimeError("Source changed during experiment; rerun against a stable tree")
    rows = [flatten(r, wdr_values[(r["snapshot_id"], r["condition"])]) for r in records]
    write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows))
    plot_from_csv(out)
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
        calls=len(records), snapshots=len(snapshots), artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.iterdir()) if p.is_file() and p.name not in ("manifest.json", "verification.json")})
    write_json(out/"manifest.json", manifest)
    verify(out)


def verify(out):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise AssertionError("Incomplete run")
    expected_current = manifest.get("verification_source_hashes", manifest["source_hashes"])
    if source_hashes() != expected_current:
        raise AssertionError("Current source hashes changed")
    if "execution_runner_archive" in manifest:
        archive = out/manifest["execution_runner_archive"]
        runner_name = "experiments/run_batch_scheduler_study.py"
        if text_hash(archive) != manifest["source_hashes"][runner_name]:
            raise AssertionError("Archived execution runner does not match execution-time hash")
        if any(expected_current[name] != digest for name, digest in manifest["source_hashes"].items() if name != runner_name):
            raise AssertionError("Computational source changed after measured execution")
        import ast
        old_tree = ast.parse(archive.read_text(encoding="utf-8"))
        new_tree = ast.parse((ROOT/runner_name).read_text(encoding="utf-8"))
        old_functions = {n.name: ast.dump(n, include_attributes=False) for n in old_tree.body if isinstance(n, ast.FunctionDef)}
        new_functions = {n.name: ast.dump(n, include_attributes=False) for n in new_tree.body if isinstance(n, ast.FunctionDef)}
        allowed = {"plot_from_csv", "verify"}
        if any(old_functions.get(name) != body for name, body in new_functions.items() if name not in allowed):
            raise AssertionError("A measured or data-processing function changed after execution")
    for name, digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Artifact hash mismatch: {name}")
    snapshots = {s["snapshot_id"]: s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    models = {}
    rows, deterministic = [], {}
    paired = {}
    for line in (out/"runs.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = (record["snapshot_id"], record["condition"])
        if key not in models:
            candidates, model, config = load_snapshot(snapshots[key[0]], key[1])
            wdr = independent_objective(candidates, greedy_wdr(candidates, model).selected, model, config)
            models[key] = candidates, model, config, wdr
        candidates, model, config, wdr = models[key]
        value = independent_objective(candidates, record["selected"], model, config)
        if abs(value-record["objective"]) > 1e-8:
            raise AssertionError("Stored objective mismatch")
        if value < wdr-1e-8:
            raise AssertionError("WDR safeguard violated")
        if record["selected_ids"] != [candidates[i].id for i in record["selected"]]:
            raise AssertionError("Candidate identity mismatch")
        result = record["result"]
        events = result.get("events", [])
        for event in events:
            event_value = independent_objective(candidates, event["selected"], model, config)
            if abs(event_value-event["objective"]) > 1e-8:
                raise AssertionError("Event objective disagrees with its recorded selection")
        if record["method"].startswith("batch_"):
            if result["communication_bytes"] != sum(result[k] for k in ("request_bytes", "response_bytes", "commit_bytes")):
                raise AssertionError("Protocol totals disagree")
            cap = 512 if record["suite"] == "timed" else 32
            k = 1 if record["method"] == "batch_single" else 8
            if result["regions_attempted"] > cap or result["proposals"] > k*cap:
                raise AssertionError("Work cap exceeded")
            current = set(events[0]["selected"])
            for round_record in result["round_records"]:
                before = independent_objective(candidates, sorted(current), model, config)
                if abs(before-round_record["before_objective"]) > 1e-8:
                    raise AssertionError("Round start disagrees with reconstructed selection")
                proposals = round_record["accepted_proposals"]
                gain_sum = sum(p["gain"] for p in proposals)
                if abs(gain_sum-round_record["predicted_gain"]) > 1e-8:
                    raise AssertionError("Round predicted gain is not sum of accepted proposals")
                removed = {i for p in proposals for i in p["removed"]}
                added = {i for p in proposals for i in p["added"]}
                current = (current-removed) | added
                after = independent_objective(candidates, sorted(current), model, config)
                if abs(after-round_record["after_objective"]) > 1e-8 or abs(after-before-gain_sum) > 1e-8:
                    raise AssertionError("Parallel acceptance failed gain additivity")
            if sorted(current) != sorted(record["selected"]):
                raise AssertionError("Round reconstruction does not reach final selection")
        if record["suite"] != "timed":
            det_key = (*key, record["method"])
            selection = sorted(record["selected"])
            if det_key in deterministic and deterministic[det_key] != selection:
                raise AssertionError("Fixed-work replay changed selection")
            deterministic[det_key] = selection
            pair_key = (*key, record["replay"])
            paired.setdefault(pair_key, {})[record["method"]] = selection
        rows.append(flatten(record, wdr))
    for key, selections in paired.items():
        if not selections["batch_multi"] == selections["batch_thread4"] == selections["batch_unshared"]:
            raise AssertionError(f"Execution or wire-sharing variant changed fixed-work solution: {key}")
    from experiments.run_boundary_scheduler_study import csv_text
    if csv_text(rows) != (out/"runs.csv").read_text(encoding="utf-8"):
        raise AssertionError("CSV disagrees with raw records")
    if csv_text(summarize(rows)) != (out/"summary.csv").read_text(encoding="utf-8"):
        raise AssertionError("Summary disagrees with raw records")
    receipt = {"verified_utc": datetime.now(timezone.utc).isoformat(), "records": len(rows),
               "snapshot_conditions": len(models), "feasible_selections": len(rows),
               "independent_objective_matches": len(rows), "baseline_safeguards": len(rows),
               "deterministic_fixed_configurations": len(deterministic),
               "serial_thread_shared_equivalence_groups": len(paired),
               "source_hashes_match": True, "artifact_hashes_match": True,
               "csv_and_summary_reconstructed": True,
               "event_objectives_checked": True, "accepted_batches_reconstructed": True,
               "parallel_gain_additivity_checked": True, "bounded_work_checked": True,
               "actual_network_bytes": 0}
    # Verification receipts are command output; the public data remain research artifacts.
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "plot"))
    parser.add_argument("--out", type=Path, default=ROOT/"reports/batch_scheduling")
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--structured-trials", type=int, default=4)
    parser.add_argument("--timed-trials", type=int, default=3)
    parser.add_argument("--budgets", type=float, nargs="+", default=[25., 50.])
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.out)
    elif args.action == "plot":
        plot_from_csv(args.out)
    else:
        if not 1 <= args.trials <= 12 or args.replays < 1:
            parser.error("trials must be 1..12 and replays positive")
        run(args.out, args.trials, args.replays, args.structured_trials, args.timed_trials, tuple(args.budgets))


if __name__ == "__main__":
    main()