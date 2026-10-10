"""One-wave local proposal allocation and boundary-cache reuse for CGWS.

The exact prior 54 snapshots are reused. Central cached execution preserves
its allocation policy; the local response-compaction pair isolates wire cost.
Measured CPU completion and analytic worker-latency sensitivity stay separate.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import gzip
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
from experiments.run_adaptive_batch_study import flatten as prior_flatten, summarize as prior_summarize
from rrmbg.algorithms import greedy_wdr
from rrmbg.guarded_marginal import guarded_marginal
from rrmbg.adaptive_batch_scheduler import adaptive_boundary_batch_schedule
from rrmbg.local_adaptive_scheduler import local_adaptive_boundary_batch_schedule

SEED = 20261010
METHODS = ("greedy_wdr", "guarded_marginal", "batch_fast_exchange", "batch_central_adaptive",
           "batch_cached_central", "batch_local_uncompressed", "batch_local_compact")
LABELS = {"greedy_wdr": "WDR", "guarded_marginal": "Guarded marginal",
          "batch_fast_exchange": "Fast fixed + exchange", "batch_central_adaptive": "Central adaptive",
          "batch_cached_central": "Cached central", "batch_local_uncompressed": "Local allocation",
          "batch_local_compact": "Local allocation + compact"}
SOURCES = ("rrmbg/algorithms.py", "rrmbg/graph.py", "rrmbg/metrics.py", "rrmbg/synthetic.py",
           "rrmbg/config.py", "rrmbg/boundary_scheduler.py", "rrmbg/guarded_marginal.py",
           "rrmbg/batch_scheduler.py", "rrmbg/adaptive_batch_scheduler.py", "rrmbg/local_adaptive_scheduler.py",
           "experiments/run_boundary_scheduler_study.py", "experiments/run_batch_scheduler_study.py",
           "experiments/run_adaptive_batch_study.py", "experiments/run_local_adaptive_study.py")
LOCAL_FIELDS = ("preparation_ms", "preparation_calls", "incumbent_value_evaluations", "cache_reuses",
                "generated_proposals", "transmitted_proposals", "worker_exchange_waves")


def source_hashes():
    return {name: text_hash(ROOT/name) for name in SOURCES}


def call_method(candidates, model, config, method, seed, budget_ms):
    if method == "greedy_wdr":
        return greedy_wdr(candidates, model)
    if method == "guarded_marginal":
        return guarded_marginal(candidates, model, config, time_budget_ms=budget_ms)
    kwargs = dict(max_rounds=64 if budget_ms is not None else 4, max_regions_per_round=8,
                  max_region_size=14, num_proposals=8, seed=seed, time_budget_ms=budget_ms,
                  backend="serial", detailed=True, packing="exchange", packing_pair_limit=4096,
                  pilot_proposals=2, deadline_guard=True)
    if method in ("batch_fast_exchange", "batch_central_adaptive"):
        return adaptive_boundary_batch_schedule(candidates, model, config, **kwargs,
            allocation="fixed" if method == "batch_fast_exchange" else "adaptive",
            proposal_budget_per_round=None)
    central = method == "batch_cached_central"
    return local_adaptive_boundary_batch_schedule(candidates, model, config, **kwargs,
        coordination="central" if central else "local",
        response_compaction=method == "batch_local_compact",
        proposal_budget_per_round=None if central else 40)


def measured_run(snapshot, candidates, model, config, method, seed, replay, suite, budget, graph_ms):
    start = time.perf_counter()
    result = call_method(candidates, model, config, method, seed, budget)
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
    available = [e for e in events if budget is None or e["elapsed_ms"] <= budget]
    return {"suite": suite, "snapshot_id": snapshot["snapshot_id"], "snapshot_sha256": snapshot["snapshot_sha256"],
        "preset": snapshot["preset"], "condition": config.condition, "trial": snapshot["trial"],
        "replay": replay, "method": method, "seed": seed, "budget_ms": budget,
        "n_candidates": len(candidates), "objective": objective,
        "initial_incumbent_ms": events[0]["elapsed_ms"],
        "objective_by_budget": available[-1]["objective"] if available else None,
        "initial_solution_available_by_budget": budget is None or events[0]["elapsed_ms"] <= budget,
        "final_return_available_by_budget": budget is None or complete_ms <= budget,
        "selected": selected, "selected_ids": [candidates[i].id for i in selected],
        "call_wall_ms": call_ms, "external_validation_ms": validation_ms,
        "complete_wall_ms": complete_ms, "shared_graph_build_ms": graph_ms,
        "metrics": metrics, "result": payload}


def flatten(record, wdr):
    row = prior_flatten(record, wdr)
    result = record["result"]
    new = record["method"] in ("batch_cached_central", "batch_local_uncompressed", "batch_local_compact")
    for name in LOCAL_FIELDS:
        row[name] = result.get(name, 0) if new else None
    if record["method"] in ("batch_fast_exchange", "batch_central_adaptive"):
        row["generated_proposals"] = result["proposals"]
        row["transmitted_proposals"] = result["proposals"]
        row["worker_exchange_waves"] = result["worker_exchange_waves"]
    row["initial_incumbent_ms"] = record["initial_incumbent_ms"]
    waves = row["worker_exchange_waves"] or 0
    for label, latency in (("0", 0.0), ("0_5", .5), ("2", 2.0), ("5", 5.0)):
        row["modeled_worker_latency_ms_L"+label] = record["complete_wall_ms"]+latency*waves
    row["response_compaction"] = result.get("response_compaction", False)
    row["coordination"] = result.get("coordination", "central" if record["method"].startswith("batch_") else "")
    return row


def summarize(rows):
    summaries = prior_summarize(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in ("suite", "preset", "condition", "method", "budget_ms"))].append(row)
    fields = LOCAL_FIELDS+("modeled_worker_latency_ms_L0", "modeled_worker_latency_ms_L0_5", "modeled_worker_latency_ms_L2", "modeled_worker_latency_ms_L5", "initial_incumbent_ms")
    for summary in summaries:
        group = groups[tuple(summary[key] for key in ("suite", "preset", "condition", "method", "budget_ms"))]
        summary["p99_complete_ms"] = float(np.percentile([r["complete_wall_ms"] for r in group], 99))
        for name in fields:
            data = [row[name] for row in group if row[name] is not None]
            summary["mean_"+name] = float(np.mean(data)) if data else None
    return summaries


def realtime_summary(rows):
    output = []
    for method in METHODS[2:]:
        group = [row for row in rows if row["suite"] == "fixed" and row["method"] == method]
        for latency in (0.0, .5, 2.0, 5.0):
            modeled = [row["complete_wall_ms"]+latency*row["worker_exchange_waves"] for row in group]
            for deadline in (25.0, 50.0, 100.0):
                available = [row for row, elapsed in zip(group, modeled) if elapsed <= deadline]
                output.append({"method": method, "assumed_worker_round_trip_ms": latency,
                    "modeled_deadline_ms": deadline, "runs": len(group),
                    "complete_return_hit_fraction": len(available)/len(group),
                    "mean_gain_pct_of_on_time_returns": float(np.mean([row["gain_pct"] for row in available])) if available else None,
                    "median_modeled_complete_ms": float(np.median(modeled)),
                    "p95_modeled_complete_ms": float(np.percentile(modeled, 95)),
                    "p99_modeled_complete_ms": float(np.percentile(modeled, 99)),
                    "median_internal_incumbent_ms": float(np.median([row["initial_incumbent_ms"] for row in group])),
                    "actual_network_bytes": 0})
    return output


def plot_from_csv(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = list(csv.DictReader((out/"runs.csv").open(encoding="utf-8", newline="")))
    colors = dict(zip(METHODS, plt.cm.tab10.colors))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    def group(suite, method, condition=None, budget=None):
        return [row for row in rows if row["suite"] == suite and row["method"] == method
                and (condition is None or row["condition"] == condition)
                and (budget is None or float(row["budget_ms"]) == budget)]
    def mean(items, field):
        data = [float(row[field]) for row in items if row[field] != ""]
        return float(np.mean(data)) if data else float("nan")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, condition in zip(axes, CONDITIONS):
        for method in METHODS:
            items = group("fixed", method, condition)
            axis.scatter(np.median([float(r["complete_wall_ms"]) for r in items]), mean(items, "gain_pct"), color=colors[method], s=48, label=LABELS[method])
        axis.set(xlabel="Median complete call + check (ms)", ylabel="Mean gain over WDR (%)", title=condition.replace("_", " "))
        axis.set_xscale("log")
        axis.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Original snapshots: measured quality and complete local execution")
    fig.tight_layout(rect=(0, .14, 1, .94))
    fig.savefig(out/"quality_runtime.png", dpi=180)
    plt.close(fig)
    algorithms = METHODS[2:]
    short = ["Fast fixed", "Central", "Cached central", "Local", "Local compact"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, field, label in zip(axes, ("logical_protocol_bytes", "worker_exchange_waves", "transmitted_proposals"),
            ("Mean packed logical protocol (KiB)", "Mean request-response waves per call", "Mean transmitted proposal records per call")):
        values = [mean(group("fixed", method), field) for method in algorithms]
        if field == "logical_protocol_bytes":
            values = [value/1024 for value in values]
        axis.bar(np.arange(5), values, color=[colors[m] for m in algorithms])
        axis.set_xticks(np.arange(5), short, rotation=25, ha="right")
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Online protocol: encoded bytes, feedback waves, and proposal records")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out/"communication.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for method in algorithms:
        items = group("fixed", method)
        axes[0].plot([0, .5, 2, 5], [mean(items, "modeled_worker_latency_ms_L"+key) for key in ("0", "0_5", "2", "5")], marker="o", color=colors[method], label=LABELS[method])
        axes[1].scatter(mean(items, "generated_proposals"), mean(items, "transmitted_proposals"), s=55, color=colors[method])
    axes[0].set(xlabel="Assumed latency per request-response wave L (ms)", ylabel="Mean CPU time + L x waves (ms)", title="Analytic sensitivity; network was not executed")
    axes[1].set(xlabel="Mean locally generated proposal lanes", ylabel="Mean transmitted proposal records", title="Generation work and wire payload are separate")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .15, 1, 1))
    fig.savefig(out/"latency_sensitivity.png", dpi=180)
    plt.close(fig)
    if any(row["suite"] == "timed" for row in rows):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
        budgets = sorted({float(row["budget_ms"]) for row in rows if row["suite"] == "timed"})
        for method in METHODS:
            groups = [group("timed", method, budget=b) for b in budgets]
            axes[0].plot(budgets, [mean(g, "gain_pct") for g in groups], marker="o", color=colors[method], label=LABELS[method])
            axes[1].plot(budgets, [np.percentile([float(row["complete_wall_ms"]) for row in g], 95) for g in groups], marker="o", color=colors[method])
        axes[1].plot(budgets, budgets, "k--", linewidth=1)
        axes[0].set(xlabel="Requested cooperative budget (ms)", ylabel="Mean returned gain over WDR (%)", title="Quality at actual return")
        axes[1].set(xlabel="Requested cooperative budget (ms)", ylabel="95th-percentile complete time (ms)", title="Completion includes independent validation")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .15, 1, 1))
        fig.savefig(out/"deadline_quality.png", dpi=180)
        plt.close(fig)


def run(out, trials=12, replays=3, structured_trials=4, larger_trials=2, timed_trials=3, budgets=(25., 50.)):
    out.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    source = ROOT/"reports/adaptive_batch/snapshots.json"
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
        "methods": METHODS, "source_hashes": hashes, "source_snapshots_sha256": text_hash(source),
        "execution": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "logical_cpu_count": os.cpu_count(),
            "backend": "serial NumPy", "actual_network_bytes": 0, "gpu_execution": False},
        "accounting": {"raw_storage": "Lossless gzip JSON Lines preserves complete events, proposals and wire records; flat CSV remains plain text", "fixed": "4 rounds, at most 8 regions per round, max region size 14, K<=8 per region",
            "central": "unchanged pilot shortlist policy and nominal round cap R*K; effective refinement on highest-ranked half",
            "local": "preauthorized balanced region quotas, total cap 40 per round; pilot and refinement inside one worker call",
            "compaction": "only compact local transmits positive unique-support proposals; central and uncompressed local keep full proposal records",
            "controls": "central cached versus central adaptive preserves allocation and fixed selections; local compact versus uncompressed preserves all computation and fixed selections",
            "timed": "25/50 ms cooperative whole-call budgets; at most 64 rounds; actual return and late time recorded",
            "complete_wall_ms": "WDR warm start, cache setup, worker computation, protocol encoding and internal/external validation included",
            "graph": "snapshot unpacking and graph construction are shared, separately measured",
            "excluded": "serialization, disk output, figure generation and shared graph construction",
            "protocol": "actual lengths of encoded logical request/response/commit packets; no network executed; static model deployment excluded",
            "latency_sensitivity": "analytic T_cpu + L*worker_exchange_waves, L=0,0.5,2,5 ms; excludes bandwidth, deployment and commit-delivery delays; not a network measurement",
            "realtime": "realtime_summary.csv evaluates full-return availability at 25/50/100 ms under analytic worker-latency assumptions; on-time quality is conditional on completed calls",
            "incumbents": "initial_incumbent_ms and improvement times are internally validated states; the synchronous API does not stream them; observable response is complete_wall_ms"}}
    write_json(out/"manifest.json", manifest)
    records, wdr_values = [], {}
    with gzip.open(out/"runs.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        def execute(snapshot, candidates, model, config, suite, budget, graph_ms):
            seed = SEED+snapshot["trial"]*17+CONDITIONS.index(config.condition)*101
            for replay in range(replays):
                order = list(METHODS)
                np.random.default_rng(seed+replay*1009+(0 if budget is None else int(budget))).shuffle(order)
                for method in order:
                    record = measured_run(snapshot, candidates, model, config, method, seed, replay, suite, budget, graph_ms)
                    records.append(record)
                    stream.write(canonical(record)+"\n")
                stream.flush()
        for index, snapshot in enumerate(snapshots):
            suite = "structured16" if snapshot["preset"] == "blocks-16" else ("structured8" if snapshot["preset"] == "blocks-8" else "fixed")
            for condition in CONDITIONS:
                mark = time.perf_counter()
                candidates, model, config = load_snapshot(snapshot, condition)
                graph_ms = (time.perf_counter()-mark)*1000
                wdr_values[(snapshot["snapshot_id"], condition)] = independent_objective(candidates, greedy_wdr(candidates, model).selected, model, config)
                execute(snapshot, candidates, model, config, suite, None, graph_ms)
                if suite == "fixed" and snapshot["preset"] in ("default-c", "stretch") and snapshot["trial"] < timed_trials and condition in ("hard_binary", "higher_order"):
                    for budget in budgets:
                        execute(snapshot, candidates, model, config, "timed", budget, graph_ms)
            print(f"Completed {index+1}/{len(snapshots)} snapshots ({len(records)} calls)", flush=True)
    if source_hashes() != hashes:
        raise RuntimeError("Source changed during measured execution")
    rows = [flatten(r, wdr_values[(r["snapshot_id"], r["condition"])]) for r in records]
    write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows))
    write_csv(out/"realtime_summary.csv", realtime_summary(rows))
    plot_from_csv(out)
    artifact_names = ("snapshots.json", "runs.jsonl.gz", "runs.csv", "summary.csv", "realtime_summary.csv", "quality_runtime.png",
                      "communication.png", "latency_sensitivity.png", "deadline_quality.png")
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(), calls=len(records), snapshots=len(snapshots),
        artifacts={name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in artifact_names if (out/name).is_file()})
    write_json(out/"manifest.json", manifest)
    verify(out)


def verify(out):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["source_hashes"] != source_hashes():
        raise AssertionError("Incomplete report or changed source")
    for name, digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Artifact changed: {name}")
    snapshots = {s["snapshot_id"]: s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    original = {s["snapshot_id"]: s for s in json.loads((ROOT/"reports/adaptive_batch/snapshots.json").read_text(encoding="utf-8"))}
    if any(snapshot != original[key] for key, snapshot in snapshots.items()):
        raise AssertionError("A frozen input snapshot changed")
    if len(snapshots) == len(original) and text_hash(out/"snapshots.json") != manifest["source_snapshots_sha256"]:
        raise AssertionError("Full snapshot file differs from the prior frozen file")
    models, deterministic, paired, rows = {}, {}, {}, []
    counters = {}
    event_count = round_count = wire_count = 0
    with gzip.open(out/"runs.jsonl.gz", "rt", encoding="utf-8") as stream:
        raw_lines = stream.read().splitlines()
    for line in raw_lines:
        record = json.loads(line)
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
        result = record["result"]
        events = result.get("events", [])
        expected_initial = events[0]["elapsed_ms"] if events else record["complete_wall_ms"]
        if abs(record["initial_incumbent_ms"]-expected_initial) > 1e-9:
            raise AssertionError("Initial incumbent time mismatch")
        previous_time = -float("inf")
        previous = -float("inf")
        for event in events:
            objective = independent_objective(candidates, event["selected"], model, config)
            if abs(objective-event["objective"]) > 1e-8 or objective < previous-1e-8:
                raise AssertionError("Recorded event is not feasible and monotone")
            if event["elapsed_ms"] < previous_time or event["elapsed_ms"] > record["complete_wall_ms"]+1e-6:
                raise AssertionError("Event timestamps are not ordered within the completed call")
            previous_time = event["elapsed_ms"]
            previous = objective
            event_count += 1
        if record["method"].startswith("batch_"):
            if result["communication_bytes"] != sum(result[name] for name in ("request_bytes", "response_bytes", "commit_bytes")) or result["actual_network_bytes"] != 0:
                raise AssertionError("Protocol accounting mismatch")
            region_cap = 512 if record["suite"] == "timed" else 32
            if result["regions_attempted"] > region_cap or result["proposals"] > 8*region_cap:
                raise AssertionError("Region or lane cap exceeded")
            if result["packing_pair_checks"] > 4096*result["rounds"]:
                raise AssertionError("Packing work cap exceeded")
            if record["method"].startswith("batch_local") and result["worker_exchange_waves"] > result["rounds"]:
                raise AssertionError("Local policy used more than one worker wave per round")
            if record["method"] in ("batch_cached_central", "batch_local_uncompressed", "batch_local_compact"):
                if result["transmitted_proposals"] > result["generated_proposals"] or result["generated_proposals"] != result["proposals"]:
                    raise AssertionError("Generated and transmitted proposal accounting mismatch")
                if result["preparation_calls"] != result["incumbent_value_evaluations"]:
                    raise AssertionError("Incumbent value was not cached once per prepared region")
                transmissions = result["proposal_transmission_records"]
                if sum(len(item["generated"]) for item in transmissions) != result["generated_proposals"] or sum(len(item["transmitted"]) for item in transmissions) != result["transmitted_proposals"]:
                    raise AssertionError("Detailed proposal accounting does not reconstruct totals")
                for item in transmissions:
                    expected_bytes = 16*item["response_packets"]+sum(20+4*(len(proposal["removed"])+len(proposal["added"])) for proposal in item["transmitted"])
                    if expected_bytes != item["response_bytes"]:
                        raise AssertionError("Encoded response length mismatch")
                    if result["response_compaction"]:
                        ordered = sorted((proposal for proposal in item["generated"] if proposal["gain"] > 1e-10), key=lambda proposal: (-proposal["gain"], proposal["region_id"], proposal["proposal_id"]))
                        expected, seen = [], set()
                        for proposal in ordered:
                            support = (tuple(proposal["removed"]), tuple(proposal["added"]))
                            if support not in seen:
                                expected.append(proposal)
                                seen.add(support)
                        if expected != item["transmitted"]:
                            raise AssertionError("Compacted proposal stream is not canonical and lossless")
                    elif item["generated"] != item["transmitted"]:
                        raise AssertionError("Uncompressed response omitted a generated proposal")
                    wire_count += 1
                if sum(item["response_bytes"] for item in transmissions) != result["response_bytes"] or sum(item["request_bytes"] for item in transmissions) != result["request_bytes"]:
                    raise AssertionError("Packet byte totals do not reconstruct")
                if sum(item["response_packets"] for item in transmissions) != result["response_messages"] or sum(item["request_packets"] for item in transmissions) != result["request_messages"]:
                    raise AssertionError("Packet counts do not reconstruct")
                if record["method"].startswith("batch_local"):
                    quotas = defaultdict(int)
                    for quota in result["quota_records"]:
                        quotas[quota["round_id"]] += quota["quota"]
                        if quota["generated"] > quota["quota"] or quota["transmitted"] > quota["generated"]:
                            raise AssertionError("A local worker exceeded its preauthorized quota")
                    if any(total > 40 for total in quotas.values()):
                        raise AssertionError("A local round exceeded the 40-lane budget")
            current = set(events[0]["selected"])
            for entry in result["round_records"]:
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
        if record["suite"] != "timed":
            det_key = (*key, record["method"])
            selected = sorted(record["selected"])
            if det_key in deterministic and deterministic[det_key] != selected:
                raise AssertionError("Fixed-work replay changed selection")
            deterministic[det_key] = selected
            pair_key = (*key, record["replay"])
            paired.setdefault(pair_key, {})[record["method"]] = selected
            if record["method"].startswith("batch_"):
                counters.setdefault(pair_key, {})[record["method"]] = {name: result.get(name) for name in
                    ("proposals", "scored_candidates", "communication_bytes", "request_messages", "response_messages", "worker_exchange_waves")}
        rows.append(flatten(record, wdr))
    for pair_key, selections in paired.items():
        if selections["batch_central_adaptive"] != selections["batch_cached_central"]:
            raise AssertionError("Cached central control changed fixed-work choice")
        if selections["batch_local_uncompressed"] != selections["batch_local_compact"]:
            raise AssertionError("Response compaction changed fixed-work choice")
        checks = counters[pair_key]
        if checks["batch_central_adaptive"] != checks["batch_cached_central"]:
            raise AssertionError("Cache-only control changed computation or protocol counters")
        if any(checks["batch_local_uncompressed"][name] != checks["batch_local_compact"][name]
               for name in ("proposals", "scored_candidates", "request_messages", "response_messages", "worker_exchange_waves")):
            raise AssertionError("Wire compaction changed worker computation or message waves")
        if checks["batch_local_compact"]["communication_bytes"] > checks["batch_local_uncompressed"]["communication_bytes"]:
            raise AssertionError("Compaction increased logical protocol bytes")
    if csv_text(rows) != (out/"runs.csv").read_text(encoding="utf-8") or csv_text(summarize(rows)) != (out/"summary.csv").read_text(encoding="utf-8"):
        raise AssertionError("Data tables do not reconstruct from raw records")
    if csv_text(realtime_summary(rows)) != (out/"realtime_summary.csv").read_text(encoding="utf-8"):
        raise AssertionError("Real-time sensitivity table does not reconstruct")
    receipt = {"verified_utc": datetime.now(timezone.utc).isoformat(), "calls": len(rows), "case_conditions": len(models),
        "independent_objective_checks": len(rows), "wdr_safeguards": len(rows), "events_checked": event_count,
        "rounds_reconstructed": round_count, "wire_records_reconstructed": wire_count, "deterministic_configurations": len(deterministic),
        "cached_central_equivalence_groups": len(paired), "local_compaction_equivalence_groups": len(paired),
        "frozen_input_snapshots_equal": True, "source_and_artifact_hashes_match": True,
        "csv_and_summary_reconstructed": True, "actual_network_bytes": 0}
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "plot"))
    parser.add_argument("--out", type=Path, default=ROOT/"reports/local_adaptive")
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--replays", type=int, default=3)
    parser.add_argument("--structured-trials", type=int, default=4)
    parser.add_argument("--larger-trials", type=int, default=2)
    parser.add_argument("--timed-trials", type=int, default=3)
    parser.add_argument("--budgets", type=float, nargs="+", default=[25., 50.])
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.out)
    elif args.action == "plot":
        plot_from_csv(args.out)
    else:
        if not 1 <= args.trials <= 12 or args.replays < 1 or not 0 <= args.structured_trials <= 4 or not 0 <= args.larger_trials <= 2:
            parser.error("Requested frozen trial counts are out of range")
        run(args.out, args.trials, args.replays, args.structured_trials, args.larger_trials, args.timed_trials, tuple(args.budgets))


if __name__ == "__main__":
    main()