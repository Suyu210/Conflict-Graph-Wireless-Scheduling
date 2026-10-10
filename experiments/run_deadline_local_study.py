"""Deadline-aware local scheduling with measured, injected protocol latency.

The same 54 snapshots are retained. Fixed-work controls isolate stopping policy.
Timed experiments measure actual waits and returns; no network is used.
Joint service success requires both timely return and retained solution quality.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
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
    CONDITIONS, PRESET_NAMES, canonical, csv_text, load_snapshot, plain,
    text_hash, validate_selection, write_csv, write_json,
)
from experiments.run_batch_scheduler_study import independent_objective
from experiments.run_adaptive_batch_study import flatten as base_flatten
from experiments.run_local_adaptive_study import SOURCES as PREVIOUS_SOURCES
from rrmbg.algorithms import greedy_wdr
from rrmbg.guarded_marginal import guarded_marginal
from rrmbg.adaptive_batch_scheduler import adaptive_boundary_batch_schedule
from rrmbg.local_adaptive_scheduler import local_adaptive_boundary_batch_schedule
from rrmbg.deadline_local_scheduler import deadline_local_boundary_schedule

SEED = 20261010
METHODS = ("greedy_wdr", "guarded_marginal", "batch_fast_exchange", "batch_local_original",
           "batch_transport_legacy", "batch_deadline_reserved")
TIMED_METHODS = METHODS[-2:]
LABELS = {"greedy_wdr": "WDR", "guarded_marginal": "Guarded marginal",
          "batch_fast_exchange": "Fast fixed + exchange", "batch_local_original": "Original local compact",
          "batch_transport_legacy": "Legacy stopping + transport", "batch_deadline_reserved": "Reserved deadline"}
SOURCES = PREVIOUS_SOURCES+("rrmbg/deadline_local_scheduler.py", "experiments/run_deadline_local_study.py")
LOCAL_FIELDS = ("preparation_ms", "preparation_calls", "incumbent_value_evaluations", "cache_reuses",
                "generated_proposals", "transmitted_proposals", "worker_exchange_waves")
DEADLINE_FIELDS = ("injected_wait_ms", "planned_transport_ms", "transport_waves", "commit_notices",
    "deadline_packet_bytes", "admission_rejections", "refinement_guard_stops", "precommit_rejections", "late_batch_discards", "quota_reductions", "acceptance_reserve_ms", "return_reserve_ms", "commit_delay_ms", "worker_start_rejections")


def source_hashes():
    return {name: text_hash(ROOT/name) for name in SOURCES}


def call_method(candidates, model, config, method, seed, budget_ms, rtt_ms):
    if method == "greedy_wdr":
        return greedy_wdr(candidates, model)
    if method == "guarded_marginal":
        return guarded_marginal(candidates, model, config, time_budget_ms=budget_ms)
    kwargs = dict(max_rounds=64 if budget_ms is not None else 4, max_regions_per_round=8,
                  max_region_size=14, num_proposals=8, seed=seed, time_budget_ms=budget_ms,
                  backend="serial", detailed=True, packing="exchange", packing_pair_limit=4096,
                  pilot_proposals=2, deadline_guard=True)
    if method == "batch_fast_exchange":
        return adaptive_boundary_batch_schedule(candidates, model, config, **kwargs,
            allocation="fixed", proposal_budget_per_round=None)
    if method == "batch_local_original":
        return local_adaptive_boundary_batch_schedule(candidates, model, config, **kwargs,
            coordination="local", response_compaction=True, proposal_budget_per_round=40)
    return deadline_local_boundary_schedule(candidates, model, config, **kwargs,
        controller="reserved" if method == "batch_deadline_reserved" else "legacy",
        response_compaction=True, proposal_budget_per_round=40, rtt_bound_ms=rtt_ms)


def measured_run(snapshot, candidates, model, config, method, seed, replay, suite, budget, rtt, graph_ms):
    start = time.perf_counter()
    result = call_method(candidates, model, config, method, seed, budget, rtt)
    call_ms = (time.perf_counter()-start)*1000
    mark = time.perf_counter()
    selected = [int(i) for i in result.selected]
    metrics = validate_selection(candidates, model, config, selected)
    objective = independent_objective(candidates, selected, model, config)
    if abs(objective-metrics["objective"]) > 1e-8 or (hasattr(result, "objective") and abs(objective-result.objective) > 1e-8):
        raise AssertionError("Returned objective disagrees with independent evaluation")
    validation_ms = (time.perf_counter()-mark)*1000
    complete_ms = (time.perf_counter()-start)*1000
    payload = plain(result)
    events = payload.get("events", []) or [{"elapsed_ms": complete_ms, "objective": objective}]
    available = [event for event in events if budget is None or event["elapsed_ms"] <= budget]
    return {"suite": suite, "snapshot_id": snapshot["snapshot_id"], "snapshot_sha256": snapshot["snapshot_sha256"],
        "preset": snapshot["preset"], "condition": config.condition, "trial": snapshot["trial"],
        "replay": replay, "method": method, "seed": seed, "budget_ms": budget, "injected_rtt_ms": rtt,
        "n_candidates": len(candidates), "objective": objective, "initial_incumbent_ms": events[0]["elapsed_ms"],
        "objective_by_budget": available[-1]["objective"] if available else None,
        "initial_solution_available_by_budget": budget is None or events[0]["elapsed_ms"] <= budget,
        "final_return_available_by_budget": budget is None or complete_ms <= budget,
        "selected": selected, "selected_ids": [candidates[i].id for i in selected],
        "call_wall_ms": call_ms, "external_validation_ms": validation_ms,
        "complete_wall_ms": complete_ms, "shared_graph_build_ms": graph_ms, "metrics": metrics, "result": payload}


def flatten(record, wdr, reference):
    row = base_flatten(record, wdr)
    result = record["result"]
    batch = record["method"].startswith("batch_")
    row["injected_rtt_ms"] = record["injected_rtt_ms"]
    row["initial_incumbent_ms"] = record["initial_incumbent_ms"]
    for field in LOCAL_FIELDS+DEADLINE_FIELDS:
        row[field] = result.get(field) if batch else None
    if record["method"] == "batch_fast_exchange":
        row["generated_proposals"] = result["proposals"]
        row["transmitted_proposals"] = result["proposals"]
    row["controller"] = result.get("controller", "original")
    row["complete_overshoot_ms"] = max(0., record["complete_wall_ms"]-record["budget_ms"]) if record["budget_ms"] is not None else 0.
    row["compute_wall_without_injected_wait_ms"] = record["complete_wall_ms"]-result.get("injected_wait_ms", 0.)
    row["observed_return_and_check_ms"] = record["complete_wall_ms"]-result.get("runtime_ms", record["call_wall_ms"])
    dispatches = [item for item in result.get("round_budget_records", []) if item["phase"] == "dispatch"]
    row["mean_dispatch_acceptance_reserve_ms"] = float(np.mean([d["acceptance_reserve_ms"] for d in dispatches])) if dispatches else None
    row["mean_dispatch_worker_allowance_ms"] = float(np.mean([d["worker_allowance_ms"] for d in dispatches])) if dispatches else None
    row["fixed_local_reference_objective"] = reference
    row["reference_gain"] = reference-wdr
    row["quality_retention_of_reference_gain"] = (record["objective"]-wdr)/(reference-wdr) if reference > wdr+1e-9 else None
    row["returned_objective_available_by_budget"] = record["objective"] if record["final_return_available_by_budget"] else None
    for label, eta in (("90", .90), ("95", .95)):
        row["joint_success_"+label] = bool(record["final_return_available_by_budget"] and record["objective"]-wdr >= eta*max(0., reference-wdr)-1e-8)
    return row


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in ("suite", "preset", "condition", "method", "budget_ms", "injected_rtt_ms"))].append(row)
    output = []
    for key, group in sorted(groups.items(), key=lambda pair: str(pair[0])):
        summary = dict(zip(("suite", "preset", "condition", "method", "budget_ms", "injected_rtt_ms"), key))
        summary.update(runs=len(group), snapshots=len({r["snapshot_id"] for r in group}))
        for field in group[0]:
            data = [r[field] for r in group if r[field] is not None and isinstance(r[field], (int, float)) and not isinstance(r[field], bool)]
            if data and field not in ("trial", "replay", "budget_ms", "injected_rtt_ms"):
                summary["mean_"+field] = float(np.mean(data))
        times = [r["complete_wall_ms"] for r in group]
        summary.update(median_complete_ms=float(np.median(times)), p95_complete_ms=float(np.percentile(times, 95)),
            p99_complete_ms=float(np.percentile(times, 99)),
            final_return_hits=sum(r["final_return_available_by_budget"] for r in group),
            final_return_available_by_budget_fraction=float(np.mean([r["final_return_available_by_budget"] for r in group])),
            initial_available_by_budget_fraction=float(np.mean([r["initial_solution_available_by_budget"] for r in group])),
            joint_success_90_fraction=float(np.mean([r["joint_success_90"] for r in group])),
            joint_success_95_fraction=float(np.mean([r["joint_success_95"] for r in group])))
        output.append(summary)
    columns = list(dict.fromkeys(key for row in output for key in row))
    return [{key: row.get(key) for key in columns} for row in output]


def service_summary(rows):
    output, groups = [], defaultdict(list)
    for row in rows:
        if row["suite"] == "timed":
            groups[(row["method"], row["budget_ms"], row["injected_rtt_ms"])].append(row)
    for (method, budget, rtt), group in sorted(groups.items()):
        for label, eta in (("90", .90), ("95", .95)):
            returned = [r for r in group if r["final_return_available_by_budget"]]
            retention = [r["quality_retention_of_reference_gain"] for r in group if r["quality_retention_of_reference_gain"] is not None]
            available = [r["gain_by_budget_pct"] for r in group if r["gain_by_budget_pct"] is not None]
            output.append({"method": method, "budget_ms": budget, "injected_rtt_ms": rtt,
                "required_quality_fraction": eta, "runs": len(group),
                "timely_return_hits": len(returned), "timely_return_fraction": len(returned)/len(group),
                "joint_success_hits": sum(r["joint_success_"+label] for r in group),
                "joint_success_fraction": float(np.mean([r["joint_success_"+label] for r in group])),
                "zero_reference_gain_runs": sum(r["reference_gain"] <= 1e-9 for r in group),
                "mean_returned_gain_pct": float(np.mean([r["gain_pct"] for r in group])),
                "mean_on_time_gain_pct": float(np.mean([r["gain_pct"] for r in returned])) if returned else None,
                "mean_internal_gain_by_budget_pct": float(np.mean(available)) if available else None,
                "mean_quality_retention_positive_reference": float(np.mean(retention)) if retention else None,
                "median_complete_ms": float(np.median([r["complete_wall_ms"] for r in group])),
                "p95_complete_ms": float(np.percentile([r["complete_wall_ms"] for r in group], 95)),
                "p99_complete_ms": float(np.percentile([r["complete_wall_ms"] for r in group], 99)),
                "mean_worker_waves": float(np.mean([r["worker_exchange_waves"] or 0 for r in group])),
                "actual_network_bytes": 0})
    return output


def tolerance_summary(service_rows):
    output = []
    for method in TIMED_METHODS:
        for budget in sorted({r["budget_ms"] for r in service_rows}):
            for eta in (.90, .95):
                group = [r for r in service_rows if r["method"] == method and r["budget_ms"] == budget and r["required_quality_fraction"] == eta]
                good = [r["injected_rtt_ms"] for r in group if r["joint_success_fraction"] >= .9]
                output.append({"method": method, "budget_ms": budget, "required_quality_fraction": eta,
                    "required_joint_success_fraction": .9, "tested_rtts_ms": sorted(r["injected_rtt_ms"] for r in group),
                    "qualifying_rtts_ms": sorted(good), "largest_tested_qualifying_rtt_ms": max(good) if good else None,
                    "monotonicity_assumed": False})
    return output


def plot_from_csv(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((out/"runs.csv").open(encoding="utf-8", newline="")))
    services = list(csv.DictReader((out/"service_summary.csv").open(encoding="utf-8", newline="")))
    colors = dict(zip(METHODS, plt.cm.tab10.colors))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, condition in zip(axes, CONDITIONS):
        for method in METHODS:
            group = [r for r in rows if r["suite"] == "fixed" and r["condition"] == condition and r["method"] == method]
            axis.scatter(np.median([float(r["complete_wall_ms"]) for r in group]), np.mean([float(r["gain_pct"]) for r in group]), color=colors[method], label=LABELS[method], s=45)
        axis.set(xscale="log", xlabel="Median complete call + check (ms)", ylabel="Mean gain over WDR (%)", title=condition.replace("_", " "))
        axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Fixed work at zero injected latency")
    fig.tight_layout(rect=(0, .17, 1, .94))
    fig.savefig(out/"fixed_quality_runtime.png", dpi=180)
    plt.close(fig)
    budgets = sorted({float(r["budget_ms"]) for r in services})
    for filename, field, ylabel, title in (
        ("joint_service.png", "joint_success_fraction", "Timely return with at least 95% reference gain", "Measured joint service success; injected waits, no network"),
        ("deadline_completion.png", "p95_complete_ms", "95th percentile complete time (ms)", "Actual completion includes transport waits and independent validation"),
        ("latency_quality.png", "mean_returned_gain_pct", "Mean gain over WDR at actual return (%)", "Quality retained as tolerated worker latency increases")):
        fig, axes = plt.subplots(1, len(budgets), figsize=(5*len(budgets), 4.8), squeeze=False)
        for axis, budget in zip(axes[0], budgets):
            for method in TIMED_METHODS:
                group = sorted((r for r in services if r["method"] == method and float(r["budget_ms"]) == budget and float(r["required_quality_fraction"]) == .95), key=lambda r:float(r["injected_rtt_ms"]))
                axis.plot([float(r["injected_rtt_ms"]) for r in group], [float(r[field]) for r in group], marker="o", color=colors[method], label=LABELS[method])
            if field == "joint_success_fraction":
                axis.axhline(.9, color="gray", linestyle="--", linewidth=1)
                axis.set_ylim(-.03, 1.04)
            if field == "p95_complete_ms":
                axis.axhline(budget, color="gray", linestyle="--", linewidth=1)
            axis.set(xlabel="Injected worker round trip (ms)", ylabel=ylabel, title=f"Deadline {budget:g} ms")
            axis.grid(alpha=.2)
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, .11, 1, .93))
        fig.savefig(out/filename, dpi=180)
        plt.close(fig)


def run(out, trials=12, replays=3, structured_trials=4, larger_trials=2, timed_trials=3,
        budgets=(25., 50., 100.), rtts=(0., 2., 5., 10.)):
    out.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    source = ROOT/"reports/local_adaptive/snapshots.json"
    original = json.loads(source.read_text(encoding="utf-8"))
    snapshots = [s for s in original if (s["preset"] in PRESET_NAMES and s["trial"] < trials)
                 or (s["preset"] == "blocks-8" and s["trial"] < structured_trials)
                 or (s["preset"] == "blocks-16" and s["trial"] < larger_trials)]
    if len(snapshots) != 4*trials+structured_trials+larger_trials:
        raise ValueError("Requested frozen snapshots unavailable")
    write_json(out/"snapshots.json", snapshots)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "seed": SEED,
        "trials_per_original_preset": trials, "replays": replays, "structured8_trials": structured_trials,
        "structured16_trials": larger_trials, "timed_trials": timed_trials, "budgets_ms": list(budgets),
        "injected_worker_rtts_ms": list(rtts), "methods": METHODS, "source_hashes": hashes,
        "source_snapshots_sha256": text_hash(source),
        "execution": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "logical_cpu_count": os.cpu_count(),
            "backend": "serial NumPy", "actual_network_bytes": 0, "gpu_execution": False},
        "accounting": {"raw_storage": "Lossless gzip JSON Lines; complete event, round, deadline, and wire records",
            "fixed": "4 rounds, <=8 regions per round, region size14, K<=8, local quota40; all6methods use same54snapshots",
            "timed": "whole-call cooperative deadlines25/50/100ms; max64rounds; identical injected latency for reserved and legacy controls",
            "transport": "real blocking wait once per worker request-response wave and half RTT per successful commit notification; no network executes",
            "complete_wall_ms": "algorithm return plus independent validation; includes initial WDR, all preparation/computation/encoding/validation and injected waits",
            "graph": "shared graph construction separately measured; disk writes and serialization excluded from call timing",
            "protocol": "actual encoded logical bytes; static model deployment and real network excluded",
            "reference": "same-case fixed-work original local compact; quality thresholds apply to gain over WDR, including zero-reference-gain cases",
            "joint_service": "complete return by deadline AND at least90% or95% of same-case fixed-local gain; denominator includes every timed call",
            "latency_tolerance": "largest TESTED RTT with >=90% joint success; no interpolation or monotonicity assumption",
            "incumbents": "event timestamps are internally validated states; current synchronous API does not stream them; observed response is complete_wall_ms",
            "calibration": "predeclared deterministic reserve policy; no outcome-driven tuning or discarded measured seeds"}}
    write_json(out/"manifest.json", manifest)
    records, wdr_values, references = [], {}, {}
    with gzip.open(out/"runs.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        def execute(snapshot, candidates, model, config, suite, budget, rtt, graph_ms):
            seed = SEED+snapshot["trial"]*17+CONDITIONS.index(config.condition)*101
            for replay in range(replays):
                order = list(METHODS if budget is None or rtt == 0 else TIMED_METHODS)
                np.random.default_rng(seed+replay*1009+(0 if budget is None else int(budget))+int(rtt)*7919).shuffle(order)
                for method in order:
                    record = measured_run(snapshot, candidates, model, config, method, seed, replay, suite, budget, rtt, graph_ms)
                    records.append(record)
                    stream.write(canonical(record)+"\n")
                    if budget is None and method == "batch_local_original":
                        references[(snapshot["snapshot_id"], config.condition)] = record["objective"]
                stream.flush()
        for index, snapshot in enumerate(snapshots):
            suite = "structured16" if snapshot["preset"] == "blocks-16" else ("structured8" if snapshot["preset"] == "blocks-8" else "fixed")
            for condition in CONDITIONS:
                mark = time.perf_counter()
                candidates, model, config = load_snapshot(snapshot, condition)
                graph_ms = (time.perf_counter()-mark)*1000
                wdr_values[(snapshot["snapshot_id"], condition)] = independent_objective(candidates, greedy_wdr(candidates, model).selected, model, config)
                execute(snapshot, candidates, model, config, suite, None, 0., graph_ms)
                if suite == "fixed" and snapshot["preset"] in ("default-c", "stretch") and snapshot["trial"] < timed_trials and condition in ("hard_binary", "higher_order"):
                    settings = [(budget, rtt) for budget in budgets for rtt in rtts]
                    np.random.default_rng(SEED+index+CONDITIONS.index(condition)).shuffle(settings)
                    for budget, rtt in settings:
                        execute(snapshot, candidates, model, config, "timed", budget, rtt, graph_ms)
            print(f"Completed {index+1}/{len(snapshots)} snapshots ({len(records)} calls)", flush=True)
    if source_hashes() != hashes:
        raise RuntimeError("Source changed during measured execution")
    rows = [flatten(record, wdr_values[(record["snapshot_id"], record["condition"])], references[(record["snapshot_id"], record["condition"])]) for record in records]
    write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows))
    services = service_summary(rows)
    write_csv(out/"service_summary.csv", services)
    write_csv(out/"tolerance_summary.csv", tolerance_summary(services))
    plot_from_csv(out)
    artifact_names = ("snapshots.json", "runs.jsonl.gz", "runs.csv", "summary.csv", "service_summary.csv", "tolerance_summary.csv",
                      "fixed_quality_runtime.png", "joint_service.png", "deadline_completion.png", "latency_quality.png")
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(), calls=len(records), snapshots=len(snapshots),
        artifacts={name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in artifact_names})
    write_json(out/"manifest.json", manifest)
    verify(out)


def verify_deadline_trace(record, candidates, model, config, round_starts):
    result = record["result"]
    transport = result["transport_records"]
    if result["transport_waves"] != result["worker_exchange_waves"] or result["transport_waves"] != sum(t["phase"] == "worker_reply" for t in transport):
        raise AssertionError("Actual wait waves do not match dispatched waves")
    if result["commit_notices"] != sum(t["phase"] == "commit_notice" for t in transport):
        raise AssertionError("Commit notice waits do not reconstruct")
    for name, field in (("injected_wait_ms", "elapsed_ms"), ("planned_transport_ms", "planned_ms")):
        if abs(result[name]-sum(t[field] for t in transport)) > 1e-7:
            raise AssertionError("Transport duration totals do not reconstruct")
    previous = 0.
    for item in transport:
        expected = result["rtt_bound_ms"] if item["phase"] == "worker_reply" else result["commit_delay_ms"]
        duration = item["end_elapsed_ms"]-item["start_elapsed_ms"] if item["planned_ms"] > 0 else 0.
        if item["planned_ms"] != expected or abs(item["elapsed_ms"]-duration) > 1e-7:
            raise AssertionError("Transport event duration mismatch")
        if item["start_elapsed_ms"] < previous-1e-7 or item["end_elapsed_ms"] > record["call_wall_ms"]+1e-6:
            raise AssertionError("Transport timestamps are not within the actual call")
        previous = item["end_elapsed_ms"]
    extension = 44 if record["budget_ms"] is not None else 0
    if result["deadline_packet_bytes"] != extension*result["request_messages"]:
        raise AssertionError("Deadline request extension bytes mismatch")
    regions = result["region_records"]
    wire = result["proposal_transmission_records"]
    if len(regions) != len(wire):
        raise AssertionError("Region request count mismatch")
    for region, packet in zip(regions, wire):
        touched = {resource for i in region["region"] if candidates[i].is_pusch for resource in range(candidates[i].start_prb, candidates[i].end_prb)} if config.condition == "higher_order" else set()
        expected = 48+14*len(region["region"])+8*len(touched)+extension
        if packet["request_packets"] != 1 or packet["request_bytes"] != expected:
            raise AssertionError("Boundary and deadline request lengths do not reconstruct")
    attempts = result["commit_attempt_records"]
    if sum(a["recipients"] for a in attempts) != result["commit_messages"] or sum(a["recipients"]*a["packet_bytes"] for a in attempts) != result["commit_bytes"]:
        raise AssertionError("Sent commit packet accounting does not reconstruct")
    if sum(a["recipients"] > 0 for a in attempts) != result["commit_notices"]:
        raise AssertionError("Sent commit attempts do not match transport notices")
    for attempt in attempts:
        before_set = set(round_starts[attempt["round_id"]])
        before = independent_objective(candidates, sorted(before_set), model, config)
        proposed = sorted((before_set-set(attempt["removed"])) | set(attempt["added"]))
        after = independent_objective(candidates, proposed, model, config)
        if abs(before-attempt["objective_before"]) > 1e-8 or abs(after-attempt["objective_after"]) > 1e-8 or abs(after-before-attempt["conditional_gain"]) > 1e-8:
            raise AssertionError("A commit attempt fails independent objective reconstruction")
        if attempt["recipients"] and attempt["packet_bytes"] != 12+4*(len(attempt["removed"])+len(attempt["added"])):
            raise AssertionError("Encoded commit length mismatch")
        if attempt["accepted"]:
            completed = attempt["commit_complete_ms"]
            if completed is None or completed < attempt["validation_complete_ms"] or (record["budget_ms"] is not None and completed > record["budget_ms"]):
                raise AssertionError("Accepted commit did not finish validation and notice by its budget")
    for item in result["round_budget_records"]:
        if result["controller"] == "reserved" and item["phase"] in ("round_start", "dispatch"):
            expected = max(0., item["remaining_ms"]-item["rtt_reserve_ms"]-item["commit_reserve_ms"]-item["acceptance_reserve_ms"]-item["return_reserve_ms"])
            if abs(expected-item["worker_allowance_ms"]) > 1e-7:
                raise AssertionError("Worker allowance fails reserve decomposition")


def verify(out):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["source_hashes"] != source_hashes():
        raise AssertionError("Incomplete report or changed source")
    for name, digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Artifact changed: {name}")
    snapshots = {s["snapshot_id"]: s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    original = {s["snapshot_id"]: s for s in json.loads((ROOT/"reports/local_adaptive/snapshots.json").read_text(encoding="utf-8"))}
    if any(snapshot != original[key] for key, snapshot in snapshots.items()):
        raise AssertionError("A frozen input snapshot changed")
    if len(snapshots) == len(original) and text_hash(out/"snapshots.json") != manifest["source_snapshots_sha256"]:
        raise AssertionError("Full snapshot file differs from the prior frozen file")
    with gzip.open(out/"runs.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    references = {(r["snapshot_id"], r["condition"]): r["objective"] for r in records if r["suite"] != "timed" and r["method"] == "batch_local_original"}
    models, deterministic, paired, counters, rows = {}, {}, {}, {}, []
    event_count = round_count = wire_count = 0
    for record in records:
        key = (record["snapshot_id"], record["condition"])
        if key not in models:
            candidates, model, config = load_snapshot(snapshots[key[0]], key[1])
            wdr = independent_objective(candidates, greedy_wdr(candidates, model).selected, model, config)
            models[key] = candidates, model, config, wdr
        candidates, model, config, wdr = models[key]
        value = independent_objective(candidates, record["selected"], model, config)
        if abs(value-record["objective"]) > 1e-8 or value < wdr-1e-8:
            raise AssertionError("Objective mismatch or WDR safeguard failure")
        if record["selected_ids"] != [candidates[i].id for i in record["selected"]]:
            raise AssertionError("Candidate identity changed")
        result, budget = record["result"], record["budget_ms"]
        events = result.get("events", [])
        expected_initial = events[0]["elapsed_ms"] if events else record["complete_wall_ms"]
        if abs(record["initial_incumbent_ms"]-expected_initial) > 1e-9:
            raise AssertionError("Initial incumbent time mismatch")
        available = [e for e in events if budget is None or e["elapsed_ms"] <= budget]
        if not events and (budget is None or record["complete_wall_ms"] <= budget):
            available = [{"objective": value}]
        if record["objective_by_budget"] != (available[-1]["objective"] if available else None):
            raise AssertionError("Internal deadline quality mismatch")
        if record["final_return_available_by_budget"] != (budget is None or record["complete_wall_ms"] <= budget):
            raise AssertionError("Actual return deadline flag mismatch")
        previous_time, previous = -float("inf"), -float("inf")
        for event in events:
            objective = independent_objective(candidates, event["selected"], model, config)
            if abs(objective-event["objective"]) > 1e-8 or objective < previous-1e-8:
                raise AssertionError("Recorded event is not feasible and monotone")
            if event["elapsed_ms"] < previous_time or event["elapsed_ms"] > record["complete_wall_ms"]+1e-6:
                raise AssertionError("Event timestamp is outside the completed call")
            previous_time, previous = event["elapsed_ms"], objective
            event_count += 1
        if record["method"].startswith("batch_"):
            if result["communication_bytes"] != sum(result[name] for name in ("request_bytes", "response_bytes", "commit_bytes")) or result["actual_network_bytes"] != 0:
                raise AssertionError("Protocol accounting mismatch")
            region_cap = 512 if record["suite"] == "timed" else 32
            if result["regions_attempted"] > region_cap or result["proposals"] > 8*region_cap:
                raise AssertionError("Region or lane cap exceeded")
            if result["packing_pair_checks"] > 4096*result["rounds"]:
                raise AssertionError("Packing work cap exceeded")
            if record["method"] != "batch_fast_exchange":
                if result["worker_exchange_waves"] > result["rounds"] or result["generated_proposals"] != result["proposals"]:
                    raise AssertionError("One-wave or proposal accounting mismatch")
                if result["preparation_calls"] != result["incumbent_value_evaluations"]:
                    raise AssertionError("Incumbent value was not cached once per prepared region")
                transmissions = result["proposal_transmission_records"]
                if sum(len(item["generated"]) for item in transmissions) != result["generated_proposals"] or sum(len(item["transmitted"]) for item in transmissions) != result["transmitted_proposals"]:
                    raise AssertionError("Detailed proposal accounting does not reconstruct totals")
                for item in transmissions:
                    expected_bytes = 16*item["response_packets"]+sum(20+4*(len(p["removed"])+len(p["added"])) for p in item["transmitted"])
                    if expected_bytes != item["response_bytes"]:
                        raise AssertionError("Encoded response length mismatch")
                    ordered = sorted((p for p in item["generated"] if p["gain"] > 1e-10), key=lambda p:(-p["gain"], p["region_id"], p["proposal_id"]))
                    expected, seen = [], set()
                    for proposal in ordered:
                        support = (tuple(proposal["removed"]), tuple(proposal["added"]))
                        if support not in seen:
                            expected.append(proposal)
                            seen.add(support)
                    if expected != item["transmitted"]:
                        raise AssertionError("Compacted proposal stream is not canonical and lossless")
                    wire_count += 1
                for count, counter in (("response_bytes", "response_bytes"), ("request_bytes", "request_bytes"), ("response_packets", "response_messages"), ("request_packets", "request_messages")):
                    if sum(item[count] for item in transmissions) != result[counter]:
                        raise AssertionError("Packet byte/count totals do not reconstruct")
                quotas = defaultdict(int)
                for quota in result["quota_records"]:
                    quotas[quota["round_id"]] += quota["quota"]
                    if quota["generated"] > quota["quota"] or quota["transmitted"] > quota["generated"]:
                        raise AssertionError("A local worker exceeded its preauthorized quota")
                if any(total > 40 for total in quotas.values()):
                    raise AssertionError("A local round exceeded the 40-lane budget")
            current = set(events[0]["selected"])
            round_starts = {}
            for entry in result["round_records"]:
                round_starts[entry["round_id"]] = sorted(current)
                before = independent_objective(candidates, sorted(current), model, config)
                if abs(before-entry["before_objective"]) > 1e-8:
                    raise AssertionError("Round start mismatch")
                accepted = entry["accepted_proposals"]
                predicted = sum(p["gain"] for p in accepted)
                if abs(predicted-entry["predicted_gain"]) > 1e-8:
                    raise AssertionError("Predicted batch gain mismatch")
                for proposal in accepted:
                    individual = (current-set(proposal["removed"])) | set(proposal["added"])
                    gain = independent_objective(candidates, sorted(individual), model, config)-before
                    if gain <= 0 or abs(gain-proposal["gain"]) > 1e-8:
                        raise AssertionError("Individual proposal gain mismatch")
                current = (current-{i for p in accepted for i in p["removed"]}) | {i for p in accepted for i in p["added"]}
                after = independent_objective(candidates, sorted(current), model, config)
                if abs(after-entry["after_objective"]) > 1e-8 or abs(after-before-predicted) > 1e-8:
                    raise AssertionError("Accepted batch gains are not additive")
                round_count += 1
            if sorted(current) != sorted(record["selected"]):
                raise AssertionError("Reconstructed final selection differs")
            if record["method"] in TIMED_METHODS:
                verify_deadline_trace(record, candidates, model, config, round_starts)
        if record["suite"] != "timed":
            det_key = (*key, record["method"])
            selected = sorted(record["selected"])
            if det_key in deterministic and deterministic[det_key] != selected:
                raise AssertionError("Fixed-work replay changed selection")
            deterministic[det_key] = selected
            pair_key = (*key, record["replay"])
            paired.setdefault(pair_key, {})[record["method"]] = selected
            if record["method"].startswith("batch_"):
                counters.setdefault(pair_key, {})[record["method"]] = {name:result.get(name) for name in ("proposals", "scored_candidates", "generated_proposals", "transmitted_proposals", "worker_exchange_waves", "communication_bytes")}
        rows.append(flatten(record, wdr, references[key]))
    for pair_key, selections in paired.items():
        controls = ("batch_local_original", "batch_transport_legacy", "batch_deadline_reserved")
        if any(selections[method] != selections[controls[0]] for method in controls):
            raise AssertionError("Unbudgeted deadline control changed fixed-work selection")
        if any(counters[pair_key][method] != counters[pair_key][controls[0]] for method in controls):
            raise AssertionError("Unbudgeted deadline control changed computation or communication")
    services = service_summary(rows)
    for name, expected in (("runs.csv", rows), ("summary.csv", summarize(rows)), ("service_summary.csv", services), ("tolerance_summary.csv", tolerance_summary(services))):
        if csv_text(expected) != (out/name).read_text(encoding="utf-8"):
            raise AssertionError(f"Data table does not reconstruct: {name}")
    receipt = {"verified_utc": datetime.now(timezone.utc).isoformat(), "calls": len(rows), "case_conditions": len(models),
        "independent_objective_checks": len(rows), "wdr_safeguards": len(rows), "events_checked": event_count,
        "rounds_reconstructed": round_count, "wire_records_reconstructed": wire_count, "deterministic_configurations": len(deterministic),
        "unbudgeted_equivalence_groups": len(paired), "frozen_input_snapshots_equal": True,
        "source_and_artifact_hashes_match": True, "csv_service_and_tolerance_reconstructed": True, "actual_network_bytes": 0}
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "plot"))
    parser.add_argument("--out", type=Path, default=ROOT/"reports/deadline_local")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--structured-trials", type=int, default=4)
    parser.add_argument("--larger-trials", type=int, default=2)
    parser.add_argument("--timed-trials", type=int, default=3)
    parser.add_argument("--budgets", type=float, nargs="+", default=[25., 50., 100.])
    parser.add_argument("--rtts", type=float, nargs="+", default=[0., 2., 5., 10.])
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.out)
    elif args.action == "plot":
        plot_from_csv(args.out)
    else:
        if not 1 <= args.trials <= 12 or args.replays < 1 or not 0 <= args.structured_trials <= 4 or not 0 <= args.larger_trials <= 2 or any(b <= 0 for b in args.budgets) or any(r < 0 for r in args.rtts) or 0. not in args.rtts:
            parser.error("Invalid trial count, budget, or RTT list (zero RTT required)")
        run(args.out, args.trials, args.replays, args.structured_trials, args.larger_trials, args.timed_trials, tuple(args.budgets), tuple(args.rtts))


if __name__ == "__main__":
    main()
