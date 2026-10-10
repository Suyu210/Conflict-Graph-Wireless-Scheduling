"""Adaptive local proposal budgets and compatible exchange packing for CGWS.

The original batch scheduler and all original snapshots remain unchanged.
Fixed-region work, observed deadlines, and structured instances are separate
comparisons. Local protocol bytes are counted; no network is executed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
    CONDITIONS, PRESET_NAMES, canonical, load_snapshot, plain, text_hash,
    validate_selection, write_csv, write_json, csv_text,
)
from experiments.run_batch_scheduler_study import (
    independent_objective, block_snapshot, flatten as base_flatten,
    summarize as base_summarize,
)
from rrmbg.algorithms import greedy_wdr
from rrmbg.guarded_marginal import guarded_marginal
from rrmbg.batch_scheduler import boundary_batch_schedule
from rrmbg.adaptive_batch_scheduler import adaptive_boundary_batch_schedule

SEED = 20261010
METHODS = (
    "greedy_wdr", "guarded_marginal", "batch_original", "batch_fast_greedy",
    "batch_fast_exchange", "batch_adaptive_greedy", "batch_adaptive_exchange",
)
LABELS = {
    "greedy_wdr": "WDR", "guarded_marginal": "Guarded marginal",
    "batch_original": "Original batch K=8", "batch_fast_greedy": "Fast fixed K=8",
    "batch_fast_exchange": "Fast fixed + exchange", "batch_adaptive_greedy": "Adaptive proposals",
    "batch_adaptive_exchange": "Adaptive + exchange",
}
SOURCES = (
    "rrmbg/algorithms.py", "rrmbg/graph.py", "rrmbg/metrics.py", "rrmbg/synthetic.py",
    "rrmbg/config.py", "rrmbg/boundary_scheduler.py", "rrmbg/guarded_marginal.py",
    "rrmbg/batch_scheduler.py", "rrmbg/adaptive_batch_scheduler.py",
    "experiments/run_boundary_scheduler_study.py", "experiments/run_batch_scheduler_study.py",
    "experiments/run_adaptive_batch_study.py",
)
EXTRA_FIELDS = ("pilot_ms", "refinement_ms", "packing_ms", "pilot_proposals", "refinement_proposals",
                "packing_improvements", "packing_pair_checks", "deadline_guard_stops", "worker_exchange_waves",
                "allocation_ms", "refined_regions", "bound_closed_regions",
                "supplemental_request_messages", "supplemental_request_bytes")


def source_hashes():
    return {name: text_hash(ROOT/name) for name in SOURCES}


def call_method(candidates, model, config, method, seed, budget_ms):
    if method == "greedy_wdr":
        return greedy_wdr(candidates, model)
    if method == "guarded_marginal":
        return guarded_marginal(candidates, model, config, time_budget_ms=budget_ms)
    kwargs = dict(max_rounds=64 if budget_ms is not None else 4, max_regions_per_round=8,
                  max_region_size=14, num_proposals=8, seed=seed, time_budget_ms=budget_ms,
                  backend="serial", detailed=True)
    if method == "batch_original":
        return boundary_batch_schedule(candidates, model, config, **kwargs)
    return adaptive_boundary_batch_schedule(candidates, model, config, **kwargs,
        allocation="adaptive" if "adaptive" in method else "fixed",
        packing="exchange" if "exchange" in method else "greedy",
        pilot_proposals=2, proposal_budget_per_round=None,
        packing_pair_limit=4096, deadline_guard=True)


def measured_run(snapshot, candidates, model, config, method, seed, replay, suite, budget_ms, graph_ms):
    start = time.perf_counter()
    result = call_method(candidates, model, config, method, seed, budget_ms)
    call_ms = (time.perf_counter()-start)*1000
    validation_start = time.perf_counter()
    selected = [int(i) for i in result.selected]
    metrics = validate_selection(candidates, model, config, selected)
    objective = independent_objective(candidates, selected, model, config)
    if abs(objective-metrics["objective"]) > 1e-8:
        raise AssertionError("Independent objective disagrees")
    if hasattr(result, "objective") and abs(objective-result.objective) > 1e-8:
        raise AssertionError("Returned objective disagrees")
    validation_ms = (time.perf_counter()-validation_start)*1000
    complete_ms = (time.perf_counter()-start)*1000
    payload = plain(result)
    events = payload.get("events", [])
    if not events:
        events = [{"elapsed_ms": complete_ms, "objective": objective, "kind": "initial_wdr"}]
    available = [event for event in events if budget_ms is None or event["elapsed_ms"] <= budget_ms]
    by_budget = available[-1]["objective"] if available else None
    return {"suite": suite, "snapshot_id": snapshot["snapshot_id"],
        "snapshot_sha256": snapshot["snapshot_sha256"], "preset": snapshot["preset"],
        "condition": config.condition, "trial": snapshot["trial"], "replay": replay,
        "method": method, "seed": seed, "budget_ms": budget_ms, "n_candidates": len(candidates),
        "objective": objective, "objective_by_budget": by_budget,
        "initial_solution_available_by_budget": budget_ms is None or events[0]["elapsed_ms"] <= budget_ms,
        "final_return_available_by_budget": budget_ms is None or complete_ms <= budget_ms,
        "selected": selected, "selected_ids": [candidates[i].id for i in selected],
        "call_wall_ms": call_ms, "external_validation_ms": validation_ms,
        "complete_wall_ms": complete_ms, "shared_graph_build_ms": graph_ms,
        "metrics": metrics, "result": payload}


def flatten(record, wdr):
    row = base_flatten(record, wdr)
    result = record["result"]
    batch = record["method"].startswith("batch_")
    adaptive = record["method"] not in ("greedy_wdr", "guarded_marginal", "batch_original")
    for key in EXTRA_FIELDS:
        row[key] = result.get(key, 0) if adaptive else None
    sizes = result.get("batch_sizes", [])
    rounds = result.get("rounds", 0)
    if batch and not adaptive:
        row["worker_exchange_waves"] = rounds
    row.update({"worker_request_response_messages": result.get("request_messages", 0)+result.get("response_messages", 0) if batch else None,
                "successful_commit_rounds": len(sizes) if batch else None,
                "accepted_regions_per_all_rounds": sum(sizes)/rounds if rounds else (0.0 if batch else None),
                "peak_proposals_per_round": max(result.get("proposals_per_round", []), default=0) if adaptive else None,
                "allocation": result.get("allocation", "fixed" if batch else ""),
                "packing": result.get("packing", "greedy" if batch else ""),
                "throughput": record["metrics"]["throughput"],
                "jain_fairness": record["metrics"]["jain_fairness"]})
    events = result.get("events", [])
    improving = [event for event in events[1:] if event["objective"] > events[0]["objective"]+1e-8]
    row["first_improvement_ms"] = improving[0]["elapsed_ms"] if improving else None
    row["last_improvement_ms"] = improving[-1]["elapsed_ms"] if improving else None
    return row


def summarize(rows):
    result = base_summarize(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["suite"], row["preset"], row["condition"], row["method"], row["budget_ms"])].append(row)
    fields = EXTRA_FIELDS+("worker_request_response_messages", "successful_commit_rounds", "accepted_regions_per_all_rounds", "peak_proposals_per_round",
                           "throughput", "jain_fairness", "first_improvement_ms", "last_improvement_ms")
    for summary in result:
        group = grouped[tuple(summary[key] for key in ("suite", "preset", "condition", "method", "budget_ms"))]
        for field in fields:
            observed = [row[field] for row in group if row[field] is not None]
            summary["mean_"+field] = float(np.mean(observed)) if observed else None
    return result


def plot_from_csv(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (out/"runs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    colors = dict(zip(METHODS, plt.cm.tab10.colors))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    def group(suite, method, condition=None, budget=None):
        return [row for row in rows if row["suite"] == suite and row["method"] == method
                and (condition is None or row["condition"] == condition)
                and (budget is None or float(row["budget_ms"]) == budget)]
    def mean(items, field):
        valid = [float(row[field]) for row in items if row[field] != ""]
        return float(np.mean(valid)) if valid else float("nan")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, condition in zip(axes, CONDITIONS):
        for method in METHODS:
            items = group("fixed", method, condition)
            if not items:
                continue
            axis.scatter(np.median([float(row["complete_wall_ms"]) for row in items]), mean(items, "gain_pct"),
                         s=48, color=colors[method], label=LABELS[method])
        axis.set(xlabel="Median complete call + check (ms)", ylabel="Mean gain over WDR (%)", title=condition.replace("_", " "))
        axis.set_xscale("log")
        axis.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Original snapshots: quality and measured completion time")
    fig.tight_layout(rect=(0, .14, 1, .94))
    fig.savefig(out/"quality_runtime.png", dpi=180)
    plt.close(fig)
    algorithms = METHODS[2:]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for position, field in enumerate(("proposals", "logical_protocol_bytes", "kernel_ms")):
        values = [mean(group("fixed", method), field) for method in algorithms]
        if field == "logical_protocol_bytes":
            values = [value/1024 for value in values]
        axes[position].bar(np.arange(len(algorithms)), values, color=[colors[m] for m in algorithms])
        axes[position].set_xticks(np.arange(len(algorithms)), ["Original", "Fast fixed", "Fast + exch.", "Adaptive", "Adapt. + exch."], rotation=28, ha="right")
        axes[position].set_ylabel({"proposals": "Mean evaluated proposal lanes per call",
            "logical_protocol_bytes": "Mean packed logical protocol (KiB)", "kernel_ms": "Mean local proposal kernel time (ms)"}[field])
        axes[position].grid(axis="y", alpha=.2)
    fig.suptitle("Original snapshots: counted work, protocol volume, and kernel time")
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out/"work_communication.png", dpi=180)
    plt.close(fig)
    if any(row["suite"] == "timed" for row in rows):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
        budgets = sorted({float(row["budget_ms"]) for row in rows if row["suite"] == "timed"})
        for method in METHODS:
            groups = [group("timed", method, budget=budget) for budget in budgets]
            axes[0].plot(budgets, [mean(items, "gain_pct") for items in groups], marker="o", color=colors[method], label=LABELS[method])
            axes[1].plot(budgets, [np.percentile([float(row["complete_wall_ms"]) for row in items], 95) for items in groups], marker="o", color=colors[method])
        axes[1].plot(budgets, budgets, "k--", linewidth=1)
        axes[0].set(xlabel="Requested cooperative budget (ms)", ylabel="Mean returned gain over WDR (%)", title="Quality at actual return")
        axes[1].set(xlabel="Requested cooperative budget (ms)", ylabel="95th-percentile complete time (ms)", title="Completion includes independent validation")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .15, 1, 1))
        fig.savefig(out/"deadline_quality.png", dpi=180)
        plt.close(fig)
    suites = [s for s in ("structured8", "structured16") if any(row["suite"] == s for row in rows)]
    if suites:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
        for index, method in enumerate(algorithms):
            offset = (index-2)*.15
            items = [group(suite, method) for suite in suites]
            axes[0].bar(np.arange(len(suites))+offset, [mean(g, "gain_pct") for g in items], .15, color=colors[method], label=LABELS[method])
            axes[1].bar(np.arange(len(suites))+offset, [mean(g, "accepted_regions_per_all_rounds") for g in items], .15, color=colors[method])
        for axis in axes:
            axis.set_xticks(np.arange(len(suites)), [s.replace("structured", "Independent blocks: ") for s in suites])
        axes[0].set_ylabel("Mean gain over WDR (%)")
        axes[1].set_ylabel("Accepted regions / all executed rounds")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.suptitle("Separate structural instances: joint-acceptance opportunities")
        fig.tight_layout(rect=(0, .16, 1, .94))
        fig.savefig(out/"structured_packing.png", dpi=180)
        plt.close(fig)


def run(out, trials=12, replays=3, structured_trials=4, larger_trials=2, timed_trials=3, budgets=(25., 50.)):
    out.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    source = ROOT/"reports/batch_scheduling/snapshots.json"
    original = json.loads(source.read_text(encoding="utf-8"))
    snapshots = [s for s in original if (s["preset"] in PRESET_NAMES and s["trial"] < trials)
                 or (s["preset"] == "blocks-8" and s["trial"] < structured_trials)]
    if len([s for s in snapshots if s["preset"] in PRESET_NAMES]) != len(PRESET_NAMES)*trials:
        raise ValueError("Original snapshot trials unavailable")
    snapshots += [block_snapshot(i, blocks=16) for i in range(larger_trials)]
    write_json(out/"snapshots.json", snapshots)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "running", "seed": SEED,
        "trials_per_original_preset": trials, "replays": replays, "structured8_trials": structured_trials,
        "structured16_trials": larger_trials, "timed_trials": timed_trials, "budgets_ms": list(budgets),
        "methods": METHODS, "source_hashes": hashes, "source_snapshots_sha256": text_hash(source),
        "execution": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
            "logical_cpu_count": os.cpu_count(), "backend": "serial NumPy", "actual_network_bytes": 0,
            "gpu_execution": False},
        "accounting": {"fixed": "4 rounds x up to 8 regions, max region size 14, max K=8 lanes per region",
            "adaptive": "2 pilot lanes per region; refine at most the highest-ranked half with remaining upper-bound gap; K<=8 per region and round cap R*K",
            "interaction": "one request-response wave per fixed round; adaptive refinement needs a second wave after pilot feedback when performed",
            "packing": "greedy versus bounded compatible exchange with at most 4096 pair checks per round",
            "timed": "25/50 ms whole-call cooperative budgets; at most 64 rounds; new variants enable deadline guard",
            "complete_wall_ms": "original WDR warm start, internal validation and final independent external validation included",
            "graph": "snapshot unpacking and graph construction shared across methods; measured separately",
            "excluded": "snapshot generation, serialization, disk output and plotting",
            "protocol": "packed logical online request/response/commit bytes with cached static model, not network traffic",
            "replays": "same algorithm seed across three independent calls; method order deterministically shuffled",
            "zero_progress": "successful_commit_rounds counts only rounds with accepted proposals; rounds includes all executed rounds"}}
    write_json(out/"manifest.json", manifest)
    records, wdr_values = [], {}
    with (out/"runs.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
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
                wdr = greedy_wdr(candidates, model)
                wdr_values[(snapshot["snapshot_id"], condition)] = independent_objective(candidates, wdr.selected, model, config)
                execute(snapshot, candidates, model, config, suite, None, graph_ms)
                if suite == "fixed" and snapshot["preset"] in ("default-c", "stretch") and snapshot["trial"] < timed_trials and condition in ("hard_binary", "higher_order"):
                    for budget in budgets:
                        execute(snapshot, candidates, model, config, "timed", budget, graph_ms)
            print(f"Completed {index+1}/{len(snapshots)} snapshots ({len(records)} calls)", flush=True)
    if source_hashes() != hashes:
        raise RuntimeError("Measured source changed during experiment")
    rows = [flatten(record, wdr_values[(record["snapshot_id"], record["condition"])]) for record in records]
    write_csv(out/"runs.csv", rows)
    write_csv(out/"summary.csv", summarize(rows))
    plot_from_csv(out)
    manifest.update(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(), calls=len(records), snapshots=len(snapshots),
        artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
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
    models, deterministic, equivalent, rows = {}, {}, {}, []
    events_checked = rounds_checked = 0
    for line in (out/"runs.jsonl").read_text(encoding="utf-8").splitlines():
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
            raise AssertionError("Identity mismatch")
        result = record["result"]
        events = result.get("events", [])
        previous = -float("inf")
        for event in events:
            objective = independent_objective(candidates, event["selected"], model, config)
            if abs(objective-event["objective"]) > 1e-8 or objective < previous-1e-8:
                raise AssertionError("Invalid recorded event")
            previous = objective
            events_checked += 1
        if record["method"].startswith("batch_"):
            if result["communication_bytes"] != sum(result[name] for name in ("request_bytes", "response_bytes", "commit_bytes")) or result["actual_network_bytes"] != 0:
                raise AssertionError("Protocol accounting mismatch")
            region_cap = 512 if record["suite"] == "timed" else 32
            if result["regions_attempted"] > region_cap or result["proposals"] > 8*region_cap:
                raise AssertionError("Region or lane cap exceeded")
            if record["method"] != "batch_original":
                if result["packing_pair_checks"] > 4096*result["rounds"]:
                    raise AssertionError("Packing work cap exceeded")
                if result["worker_exchange_waves"] > 2*result["rounds"]:
                    raise AssertionError("Worker wave count exceeds two per executed round")
                if result["proposals"] != result["pilot_proposals"]+result["refinement_proposals"]:
                    raise AssertionError("Pilot and refinement lane counts do not sum")
                if any(item["proposals"] > 8 or item["final_best_gain"] > item["upper_gain"]+1e-8
                       for item in result["region_allocation_records"]):
                    raise AssertionError("Local lane cap or gain upper bound violated")
            current = set(events[0]["selected"])
            for round_record in result["round_records"]:
                before = independent_objective(candidates, sorted(current), model, config)
                if abs(before-round_record["before_objective"]) > 1e-8:
                    raise AssertionError("Round start mismatch")
                proposals = round_record["accepted_proposals"]
                gain_sum = sum(p["gain"] for p in proposals)
                if abs(gain_sum-round_record["predicted_gain"]) > 1e-8:
                    raise AssertionError("Predicted batch gain mismatch")
                for proposal in proposals:
                    individual = (current-set(proposal["removed"])) | set(proposal["added"])
                    gain = independent_objective(candidates, sorted(individual), model, config)-before
                    if gain <= 0 or abs(gain-proposal["gain"]) > 1e-8:
                        raise AssertionError("Accepted proposal gain mismatch")
                current = (current-{i for p in proposals for i in p["removed"]}) | {i for p in proposals for i in p["added"]}
                after = independent_objective(candidates, sorted(current), model, config)
                if abs(after-round_record["after_objective"]) > 1e-8 or abs(after-before-gain_sum) > 1e-8:
                    raise AssertionError("Batch gain not additive")
                rounds_checked += 1
            if sorted(current) != sorted(record["selected"]):
                raise AssertionError("Final selection not reconstructed")
        if record["suite"] != "timed":
            det_key = (*key, record["method"])
            selected = sorted(record["selected"])
            if det_key in deterministic and deterministic[det_key] != selected:
                raise AssertionError("Fixed-work replay changed selection")
            deterministic[det_key] = selected
            if record["method"] in ("batch_original", "batch_fast_greedy"):
                equivalent.setdefault((*key, record["replay"]), {})[record["method"]] = selected
        rows.append(flatten(record, wdr))
    for selections in equivalent.values():
        if selections["batch_original"] != selections["batch_fast_greedy"]:
            raise AssertionError("Fixed fast kernel changed original selection")
    if csv_text(rows) != (out/"runs.csv").read_text(encoding="utf-8") or csv_text(summarize(rows)) != (out/"summary.csv").read_text(encoding="utf-8"):
        raise AssertionError("Data tables do not reconstruct from raw records")
    receipt = {"verified_utc": datetime.now(timezone.utc).isoformat(), "calls": len(rows), "case_conditions": len(models),
               "independent_objective_checks": len(rows), "wdr_safeguards": len(rows), "events_checked": events_checked,
               "rounds_reconstructed": rounds_checked, "deterministic_configurations": len(deterministic),
               "original_fast_equivalence_groups": len(equivalent), "source_and_artifact_hashes_match": True,
               "csv_and_summary_reconstructed": True, "actual_network_bytes": 0}
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "verify", "plot"))
    parser.add_argument("--out", type=Path, default=ROOT/"reports/adaptive_batch")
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
        if not 1 <= args.trials <= 12 or args.replays < 1 or not 0 <= args.structured_trials <= 4:
            parser.error("trials must be 1..12, replays positive, structured trials 0..4")
        run(args.out, args.trials, args.replays, args.structured_trials, args.larger_trials, args.timed_trials, tuple(args.budgets))


if __name__ == "__main__":
    main()