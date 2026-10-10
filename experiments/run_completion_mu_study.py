"""Full-stage completion budgets and MU certificate reuse experiments.

The fixed scheduling inputs and previous algorithms remain unchanged. Actual
return time includes transport emulation and independent caller checks.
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
from experiments.run_deadline_local_study import (
    SOURCES as PREVIOUS_SOURCES, flatten as prior_flatten, summarize,
    service_summary, verify_deadline_trace as prior_trace,
)
from rrmbg.algorithms import greedy_wdr
from rrmbg.graph import ConflictModel
from rrmbg.local_adaptive_scheduler import local_adaptive_boundary_batch_schedule
from rrmbg.deadline_local_scheduler import deadline_local_boundary_schedule
from rrmbg.completion_budget_scheduler import completion_budget_boundary_schedule
from rrmbg.mu_lease_scheduler import MULeaseCache, mu_lease_schedule

SEED = 20261010
METHODS = ("greedy_wdr", "batch_local_original", "batch_deadline_reserved", "batch_completion")
TIMED_METHODS = ("batch_transport_legacy", "batch_deadline_reserved", "batch_completion")
LABELS = {"greedy_wdr": "WDR", "batch_local_original": "Original local compact",
    "batch_transport_legacy": "Legacy transport", "batch_deadline_reserved": "RTT reserves",
    "batch_completion": "Full-stage completion"}
SOURCES = PREVIOUS_SOURCES+("rrmbg/completion_budget_scheduler.py", "rrmbg/mu_orthogonality.py", "rrmbg/mu_lease_scheduler.py", "experiments/run_completion_mu_study.py")
COMPLETION_FIELDS = ("packaging_ms", "external_validation_reserve_ms", "remaining_external_budget_ms",
    "construction_admission_rejections", "preparation_admission_rejections",
    "construction_truncated_regions", "preparation_truncated_regions", "record_assembly_ms")


def source_hashes():
    return {name: text_hash(ROOT/name) for name in SOURCES}


def call_method(candidates, model, config, method, seed, budget_ms, rtt_ms):
    if method == "greedy_wdr":
        return greedy_wdr(candidates, model)
    kwargs = dict(max_rounds=64 if budget_ms is not None else 4, max_regions_per_round=8,
        max_region_size=14, num_proposals=8, seed=seed, time_budget_ms=budget_ms,
        backend="serial", detailed=True, packing="exchange", packing_pair_limit=4096,
        pilot_proposals=2, deadline_guard=True, response_compaction=True, proposal_budget_per_round=40)
    if method == "batch_local_original":
        return local_adaptive_boundary_batch_schedule(candidates, model, config, **kwargs, coordination="local")
    if method == "batch_completion":
        return completion_budget_boundary_schedule(candidates, model, config, **kwargs, rtt_bound_ms=rtt_ms)
    return deadline_local_boundary_schedule(candidates, model, config, **kwargs,
        controller="reserved" if method == "batch_deadline_reserved" else "legacy", rtt_bound_ms=rtt_ms)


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
    row = prior_flatten(record, wdr, reference)
    result = record["result"]
    for field in COMPLETION_FIELDS:
        row[field] = result.get(field)
    return row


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
    colors = {"greedy_wdr": "tab:blue", "batch_local_original": "tab:red", "batch_transport_legacy": "tab:gray", "batch_deadline_reserved": "tab:orange", "batch_completion": "tab:green"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, condition in zip(axes, CONDITIONS):
        for method in METHODS:
            group = [r for r in rows if r["suite"] == "fixed" and r["condition"] == condition and r["method"] == method]
            axis.scatter(np.median([float(r["complete_wall_ms"]) for r in group]), np.mean([float(r["gain_pct"]) for r in group]), color=colors[method], label=LABELS[method], s=45)
        axis.set(xscale="log", xlabel="Median complete call + check (ms)", ylabel="Mean gain over WDR (%)", title=condition.replace("_", " "))
        axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Fixed work: preserved scheduling decisions")
    fig.tight_layout(rect=(0, .17, 1, .94))
    fig.savefig(out/"fixed_quality_runtime.png", dpi=180)
    plt.close(fig)
    budgets = sorted({float(r["budget_ms"]) for r in services})
    for filename, field, ylabel, title in (
        ("joint_service.png", "joint_success_fraction", "Timely return with at least 95% reference gain", "Joint service success with full-stage completion budgets"),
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
    source = ROOT/"reports/deadline_local/snapshots.json"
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
        "injected_worker_rtts_ms": list(rtts), "fixed_methods": METHODS, "timed_methods": TIMED_METHODS, "source_hashes": hashes,
        "source_snapshots_sha256": text_hash(source),
        "execution": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()), "logical_cpu_count": os.cpu_count(),
            "backend": "serial NumPy", "actual_network_bytes": 0, "gpu_execution": False},
        "accounting": {"raw_storage": "Lossless gzip JSON Lines; complete event, round, deadline, and wire records",
            "fixed": "4 rounds, <=8 regions per round, region size14, K<=8, local quota40; all four methods use the same 54 snapshots",
            "timed": "whole-call cooperative deadlines25/50/100ms; max64rounds; identical injected latency across three stopping controllers",
            "transport": "real blocking wait once per worker request-response wave and half RTT per successful commit notification; no network executes",
            "complete_wall_ms": "algorithm return plus independent validation; includes initial WDR, all preparation/computation/encoding/validation and injected waits",
            "graph": "shared graph construction separately measured; disk writes and serialization excluded from call timing",
            "protocol": "actual encoded logical bytes; static model deployment and real network excluded",
            "reference": "same-case fixed-work original local compact; quality thresholds apply to gain over WDR, including zero-reference-gain cases",
            "joint_service": "complete return by deadline AND at least90% or95% of same-case fixed-local gain; denominator includes every timed call",
            "latency_tolerance": "largest TESTED RTT with >=90% joint success; no interpolation or monotonicity assumption",
            "incumbents": "event timestamps are internally validated states; current synchronous API does not stream them; observed response is complete_wall_ms",
            "calibration": "predeclared deterministic reserve floors and within-call stage cost estimates; no outcome-driven tuning or discarded measured seeds"}}
    write_json(out/"manifest.json", manifest)
    records, wdr_values, references = [], {}, {}
    with gzip.open(out/"runs.jsonl.gz", "wt", encoding="utf-8", newline="\n") as stream:
        def execute(snapshot, candidates, model, config, suite, budget, rtt, graph_ms):
            seed = SEED+snapshot["trial"]*17+CONDITIONS.index(config.condition)*101
            for replay in range(replays):
                order = list(METHODS if budget is None else TIMED_METHODS)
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
    prior_trace(record, candidates, model, config, round_starts)
    result = record["result"]
    for item in result.get("phase_budget_records", []):
        expected = item["remaining_ms"] >= item["stage_estimate_ms"]+item["tail_reserve_ms"]
        if item["admitted"] != expected or item["observed_ms"] < 0:
            raise AssertionError("Full-stage admission does not match its recorded cost and tail reserve")
    if "packaging_ms" in result:
        if result["packaging_ms"] < 0 or result["runtime_ms"] > record["call_wall_ms"]+1e-6:
            raise AssertionError("Result packaging was not included in the reported runtime")
        expected = max(0., result["time_budget_ms"]-result["runtime_ms"]) if result["time_budget_ms"] is not None else None
        if result["remaining_external_budget_ms"] != expected:
            raise AssertionError("Remaining caller validation budget mismatch")


def verify(out):
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete" or manifest["source_hashes"] != source_hashes():
        raise AssertionError("Incomplete report or changed source")
    for name, digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest() != digest:
            raise AssertionError(f"Artifact changed: {name}")
    snapshots = {s["snapshot_id"]: s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    original = {s["snapshot_id"]: s for s in json.loads((ROOT/"reports/deadline_local/snapshots.json").read_text(encoding="utf-8"))}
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
        controls = ("batch_local_original", "batch_deadline_reserved", "batch_completion")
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



def channel_trajectory(snapshot, drift):
    """Independent unit-speed rotations; a replay repeats the same physical path."""
    initial = np.asarray(snapshot["user_state"]["channel_vectors"], dtype=float)
    seed = SEED+int(hashlib.sha256(snapshot["snapshot_id"].encode()).hexdigest()[:8], 16)
    orthogonal = []
    for user, channel in enumerate(initial):
        rng = np.random.default_rng(seed+7919*user)
        direction = rng.normal(size=len(channel))
        direction -= np.dot(direction, channel)*channel
        direction /= np.linalg.norm(direction)
        orthogonal.append(direction)
    orthogonal = np.asarray(orthogonal)
    def channels_at(absolute_ms):
        angle = drift*float(absolute_ms)
        return np.cos(angle)*initial+np.sin(angle)*orthogonal
    return channels_at


def restrict_model(candidates, model, allowed):
    """Rebuild pressure on the eligible principal submatrix."""
    allowed = list(allowed)
    adjacency = model.adjacency[np.ix_(allowed, allowed)]
    soft = model.soft_penalty[np.ix_(allowed, allowed)]
    return [candidates[i] for i in allowed], ConflictModel(adjacency, adjacency.astype(float)+soft, soft, model.condition)


def su_reference(candidates, model, config):
    allowed = [i for i, c in enumerate(candidates) if not c.is_mu2]
    subset, submodel = restrict_model(candidates, model, allowed)
    selected = [allowed[i] for i in greedy_wdr(subset, submodel).selected]
    return selected, independent_objective(candidates, selected, model, config)


def fresh_frame_reference(snapshot, candidates, model, config, channels_at, drift, start_ms, budget_ms, seed):
    channels = channels_at(start_ms)
    eligible = []
    for index, candidate in enumerate(candidates):
        if not candidate.is_mu2:
            eligible.append(index)
            continue
        group = channels[list(candidate.users)]
        gram = np.abs(group @ group.T)
        np.fill_diagonal(gram, 0.)
        bound = float(gram.sum(axis=1).max())+2*(len(candidate.users)-1)*drift*(budget_ms+1.)
        if bound <= .5:
            eligible.append(index)
    subset, submodel = restrict_model(candidates, model, eligible)
    answer = local_adaptive_boundary_batch_schedule(subset, submodel, config,
        max_rounds=4, max_regions_per_round=8, max_region_size=14, num_proposals=8,
        seed=seed, packing="exchange", packing_pair_limit=4096, pilot_proposals=2,
        coordination="local", response_compaction=True, proposal_budget_per_round=40, detailed=False)
    selected = [eligible[i] for i in answer.selected]
    selected_su, lower = su_reference(candidates, model, config)
    value = independent_objective(candidates, selected, model, config)
    if lower > value:
        selected, value = selected_su, lower
    return {"snapshot_id": snapshot["snapshot_id"], "condition": config.condition,
        "drift_per_ms": drift, "start_time_ms": start_ms, "budget_ms": budget_ms,
        "hold_ms": 1., "allowed_indices": eligible, "selected": selected,
        "objective": value, "su_selected": selected_su, "su_objective": lower}


def mu_reference_key(snapshot_id, condition, drift, budget, frame):
    return f"{snapshot_id}|{condition}|{drift:g}|{budget:g}|{frame}"


def mu_row(record):
    result, reference = record["result"], record["reference"]
    inner = result["solver_result"] or {}
    row = {key:record[key] for key in ("cohort", "snapshot_id", "condition", "trial", "replay", "frame", "policy", "budget_ms", "injected_rtt_ms", "drift_per_ms", "start_time_ms")}
    objective, lower, target = record["objective"], reference["su_objective"], reference["objective"]
    timely = record["complete_wall_ms"] <= record["budget_ms"]
    row.update(objective=objective, su_objective=lower, reference_objective=target,
        gain_over_su_pct=100*(objective-lower)/max(abs(lower), 1e-12),
        gain_over_original_wdr_pct=100*(objective-record["original_wdr_objective"])/max(abs(record["original_wdr_objective"]), 1e-12),
        reference_gain=target-lower,
        quality_retention=(objective-lower)/(target-lower) if target > lower+1e-9 else None,
        timely_return=timely, external_mu_valid=record["external_mu_valid"],
        joint_success_95=bool(timely and record["external_mu_valid"] and objective-lower >= .95*max(0.,target-lower)-1e-8),
        call_wall_ms=record["call_wall_ms"], external_validation_ms=record["external_validation_ms"],
        complete_wall_ms=record["complete_wall_ms"], complete_overshoot_ms=max(0.,record["complete_wall_ms"]-record["budget_ms"]),
        selected_mu_actions=record["selected_mu_actions"], mu_selected=record["selected_mu_actions"]>0,
        allowed_mu_actions=record["allowed_mu_actions"], total_mu_actions=record["total_mu_actions"],
        refreshed_groups=result["refreshed_groups"], reused_groups=result["reused_groups"], denied_groups=result["denied_groups"],
        refresh_skipped_budget=result["refresh_skipped_budget"], used_su_fallback=result["used_su_fallback"],
        final_removed_mu=len(result["final_removed_mu"]), fallback_reason=result["fallback_reason"],
        refresh_waves=len(result["refresh_records"]), refresh_messages=result["refresh_request_messages"]+result["refresh_response_messages"],
        refresh_bytes=result["refresh_request_bytes"]+result["refresh_response_bytes"], refresh_wait_ms=result["refresh_wait_ms"],
        scheduler_waves=inner.get("worker_exchange_waves",0), scheduler_messages=sum(inner.get(k,0) for k in ("request_messages","response_messages","commit_messages")),
        scheduler_bytes=inner.get("communication_bytes",0), scheduler_wait_ms=inner.get("injected_wait_ms",0),
        proposals=inner.get("proposals",0), scored_candidates=inner.get("scored_candidates",0),
        transmitted_proposals=inner.get("transmitted_proposals",0), total_logical_bytes=result["communication_bytes"],
        actual_network_bytes=0,
        objective_returned_by_budget=objective if timely and record["external_mu_valid"] else None,
        total_exchange_waves=len(result["refresh_records"])+inner.get("worker_exchange_waves",0),
        total_messages=result["refresh_request_messages"]+result["refresh_response_messages"]+sum(inner.get(k,0) for k in ("request_messages","response_messages","commit_messages")),
        commit_notices=inner.get("commit_notices",0),
        preparation_ms=result["preparation_ms"],refresh_cpu_ms=result["refresh_cpu_ms"],
        restriction_ms=result["restriction_ms"],solver_ms=result["solver_ms"],
        final_validation_ms=result["final_validation_ms"],packaging_ms=result["packaging_ms"])
    return row


def mu_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("cohort","policy","budget_ms","injected_rtt_ms","drift_per_ms"))
        for phase in ("whole_stream", "cold" if row["frame"] == 0 else "warm"):
            grouped[(*key,phase)].append(row)
    output=[]
    for key,group in sorted(grouped.items()):
        row=dict(zip(("cohort","policy","budget_ms","injected_rtt_ms","drift_per_ms","phase"),key))
        row.update(calls=len(group), streams=len({(r["snapshot_id"],r["condition"],r["replay"]) for r in group}),
            case_conditions=len({(r["snapshot_id"],r["condition"]) for r in group}),
            timely_return_hits=sum(r["timely_return"] for r in group), joint_success_95_hits=sum(r["joint_success_95"] for r in group),
            timely_return_fraction=float(np.mean([r["timely_return"] for r in group])),
            joint_success_95_fraction=float(np.mean([r["joint_success_95"] for r in group])),
            mu_selected_fraction=float(np.mean([r["mu_selected"] for r in group])),
            su_fallback_fraction=float(np.mean([r["used_su_fallback"] for r in group])),
            refresh_skipped_fraction=float(np.mean([r["refresh_skipped_budget"] for r in group])),
            external_mu_valid_fraction=float(np.mean([r["external_mu_valid"] for r in group])),
            zero_reference_gain_calls=sum(r["reference_gain"]<=1e-9 for r in group),
            median_complete_ms=float(np.median([r["complete_wall_ms"] for r in group])),
            p95_complete_ms=float(np.percentile([r["complete_wall_ms"] for r in group],95)),
            p99_complete_ms=float(np.percentile([r["complete_wall_ms"] for r in group],99)))
        for field in ("objective","gain_over_su_pct","gain_over_original_wdr_pct","quality_retention","complete_wall_ms",
            "external_validation_ms","selected_mu_actions","allowed_mu_actions","total_mu_actions","refreshed_groups","reused_groups","denied_groups",
            "refresh_waves","refresh_messages","refresh_bytes","refresh_wait_ms","scheduler_waves","scheduler_messages","scheduler_bytes","scheduler_wait_ms",
            "proposals","scored_candidates","transmitted_proposals","total_logical_bytes",
            "objective_returned_by_budget","total_exchange_waves","total_messages","commit_notices",
            "preparation_ms","refresh_cpu_ms","restriction_ms","solver_ms","final_validation_ms","packaging_ms"):
            data=[r[field] for r in group if r[field] is not None]
            row["mean_"+field]=float(np.mean(data)) if data else None
        for field in ("refresh_waves","refresh_messages","refresh_bytes","scheduler_waves","scheduler_messages","scheduler_bytes","total_logical_bytes","total_exchange_waves","total_messages"):
            row["sum_"+field]=sum(r[field] for r in group)
        output.append(row)
    return output


def mu_tolerance_summary(summaries):
    output=[]
    for policy in ("refresh","lease"):
        for budget in sorted({r["budget_ms"] for r in summaries if r["cohort"]=="slow"}):
            group=[r for r in summaries if r["cohort"]=="slow" and r["phase"]=="whole_stream" and r["policy"]==policy and r["budget_ms"]==budget]
            good=[r["injected_rtt_ms"] for r in group if r["joint_success_95_fraction"]>=.9]
            output.append(dict(policy=policy,budget_ms=budget,required_quality_fraction=.95,required_joint_success_fraction=.9,
                tested_rtts_ms=sorted(r["injected_rtt_ms"] for r in group),qualifying_rtts_ms=sorted(good),
                largest_tested_qualifying_rtt_ms=max(good) if good else None,monotonicity_assumed=False))
    return output


def measured_mu(snapshot, candidates, model, config, provider, cache, reference,
                cohort, drift, frame, policy, replay, budget, rtt, seed, original_wdr):
    physical_start = 150.*frame
    start = time.perf_counter()
    answer = mu_lease_schedule(candidates, model, config, cache=cache,
        snapshot_key=snapshot["snapshot_id"]+"|"+config.condition,
        channels_at=provider, start_time_ms=physical_start, time_budget_ms=budget,
        drift_per_ms=drift, policy=policy, refresh_rtt_ms=rtt, hold_ms=1.,
        scheduler_kwargs=dict(max_rounds=4, max_regions_per_round=8, max_region_size=14,
            num_proposals=8, pilot_proposals=2, proposal_budget_per_round=40,
            seed=seed, packing="exchange", packing_pair_limit=4096,
            response_compaction=True, rtt_bound_ms=rtt, detailed=True))
    call_ms = (time.perf_counter()-start)*1000.
    check_begin = time.perf_counter()
    selected = list(answer.selected)
    metrics = validate_selection(candidates, model, config, selected)
    objective = independent_objective(candidates, selected, model, config)
    if abs(objective-answer.objective)>1e-8 or abs(objective-metrics["objective"])>1e-8:
        raise AssertionError("MU returned objective does not independently reconstruct")
    selected_groups = sorted({tuple(sorted(candidates[i].users)) for i in selected if candidates[i].is_mu2})
    channel_check_ms = physical_start+(time.perf_counter()-start)*1000.
    channels = provider(channel_check_ms)
    external_grams=[]
    for group in selected_groups:
        vectors=channels[list(group)]
        gram=vectors.conj()@vectors.T
        off=np.abs(gram)
        np.fill_diagonal(off,0.)
        coupling=float(off.sum(axis=1).max())
        receiver=np.linalg.solve(gram,vectors.conj())
        external_grams.append(dict(users=list(group), coupling=coupling,
            eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),
            cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(group)),"fro"))))
    check_end_ms=physical_start+(time.perf_counter()-start)*1000.+1.
    leases={tuple(r.users):r for r in answer.final_validity_records}
    valid=all(g["coupling"]<=.5+1e-9 and g["eigenvalue_min"]>=.5-1e-9 and g["cancellation_residual"]<=1e-8 for g in external_grams)
    valid=valid and all(leases[g].initially_admissible and
        leases[g].coupling+leases[g].coupling_drift_per_ms*(check_end_ms-leases[g].sampled_at_ms)<=.5+1e-9 for g in selected_groups)
    validation_ms=(time.perf_counter()-check_begin)*1000.
    complete_ms=(time.perf_counter()-start)*1000.
    return dict(cohort=cohort,snapshot_id=snapshot["snapshot_id"],condition=config.condition,
        trial=snapshot["trial"],replay=replay,frame=frame,policy=policy,seed=seed,
        budget_ms=budget,injected_rtt_ms=rtt,drift_per_ms=drift,start_time_ms=physical_start,
        result=plain(answer),reference=reference,objective=objective,selected=selected,
        original_wdr_objective=original_wdr,call_wall_ms=call_ms,external_validation_ms=validation_ms,
        complete_wall_ms=complete_ms,external_mu_valid=bool(valid),
        external_channel_time_ms=channel_check_ms,external_use_end_ms=check_end_ms,
        external_receiver_records=external_grams,
        selected_mu_actions=sum(candidates[i].is_mu2 for i in selected),
        allowed_mu_actions=sum(candidates[i].is_mu2 for i in answer.allowed_indices),
        total_mu_actions=sum(c.is_mu2 for c in candidates))


def run_mu(out, replays=3, timed_trials=3, frames=6, budgets=(25.,50.,100.), rtts=(0.,2.,5.,10.)):
    out.mkdir(parents=True,exist_ok=True)
    hashes=source_hashes()
    source=ROOT/"reports/deadline_local/snapshots.json"
    snapshots=json.loads(source.read_text(encoding="utf-8"))
    (out/"snapshots.json").write_bytes(source.read_bytes())
    cases=[(s,c) for s in snapshots if s["preset"] in ("default-c","stretch") and s["trial"]<timed_trials for c in ("hard_binary","higher_order")]
    settings=[("slow",.0002,d,r) for d in budgets for r in rtts]
    settings += [(name,nu,50.,r) for name,nu in (("static",0.),("fast",.002)) for r in (0.,10.)]
    manifest=dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,
        source_hashes=hashes,source_snapshots_sha256=text_hash(source),replays=replays,
        frames_per_stream=frames,frame_interval_ms=150.,hold_ms=1.,timed_trials=timed_trials,
        settings=[dict(cohort=n,drift_per_ms=v,budget_ms=d,injected_rtt_ms=r) for n,v,d,r in settings],
        execution=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
            processor=os.environ.get("PROCESSOR_IDENTIFIER",platform.processor()),logical_cpu_count=os.cpu_count(),
            backend="serial NumPy",actual_network_bytes=0,gpu_execution=False),
        accounting=dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,proposal_budget_per_round=40,
            policies=["refresh","lease"],cold_and_warm="All six calls, including cold initialization, remain in whole-stream totals",
            channel_path="Per-user independent unit-circle rotation cos(nu*t)*h0+sin(nu*t)*q; q orthogonal to h0; t is exogenous frame start plus this call's elapsed time",
            unchanged="Candidate rewards, hard and soft matrices and original objective stay fixed; only MU validity changes",
            refresh="One actual blocking refresh RTT per batched CSI exchange; sample before wait; no actual network",
            scheduling="Same completion controller; one actual worker RTT plus half RTT for a sent commit notice",
            completion="Synchronous wrapper return plus independent caller objective, certificate and fresh receiver checks",
            reference="Nominal frame-start fresh certificate covering D+1ms; fixed four-round local search, safeguarded by SU-only WDR; reproducible reference, not optimum",
            joint95="All calls counted: complete within D, externally valid MU, and at least95% of reference gain over SU WDR",
            calibration="Predeclared reserve floors and in-stream high-water estimates; no measured results discarded or used to choose settings"))
    write_json(out/"manifest.json",manifest)
    references={}
    rows=[]
    calls=0
    with gzip.open(out/"runs.jsonl.gz","wt",encoding="utf-8",newline="\n") as stream:
        for index,(snapshot,condition) in enumerate(cases):
            candidates,model,config=load_snapshot(snapshot,condition)
            original_wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
            seed=SEED+snapshot["trial"]*17+CONDITIONS.index(condition)*101
            providers={nu:channel_trajectory(snapshot,nu) for _,nu,_,_ in settings}
            ordered=list(settings)
            np.random.default_rng(seed+index*101).shuffle(ordered)
            for cohort,drift,budget,rtt in ordered:
                provider=providers[drift]
                for frame in range(frames):
                    key=mu_reference_key(snapshot["snapshot_id"],condition,drift,budget,frame)
                    if key not in references:
                        references[key]=fresh_frame_reference(snapshot,candidates,model,config,provider,drift,frame*150.,budget,seed)
                for replay in range(replays):
                    caches={policy:MULeaseCache() for policy in ("refresh","lease")}
                    for frame in range(frames):
                        policies=["refresh","lease"]
                        np.random.default_rng(seed+replay*1009+frame*7919+int(rtt)).shuffle(policies)
                        ref=references[mu_reference_key(snapshot["snapshot_id"],condition,drift,budget,frame)]
                        for policy in policies:
                            record=measured_mu(snapshot,candidates,model,config,provider,caches[policy],ref,
                                cohort,drift,frame,policy,replay,budget,rtt,seed,original_wdr)
                            stream.write(canonical(record)+"\n")
                            rows.append(mu_row(record))
                            calls+=1
                    stream.flush()
            print(f"MU completed {index+1}/{len(cases)} case conditions ({calls} calls)",flush=True)
    if source_hashes()!=hashes:
        raise RuntimeError("Source changed during MU timing")
    with gzip.open(out/"references.jsonl.gz","wt",encoding="utf-8",newline="\n") as stream:
        for key,value in sorted(references.items()):
            stream.write(canonical(dict(key=key,reference=value))+"\n")
    summaries=mu_summary(rows)
    write_csv(out/"runs.csv",rows)
    write_csv(out/"summary.csv",summaries)
    write_csv(out/"tolerance_summary.csv",mu_tolerance_summary(summaries))
    plot_mu(out)
    names=("snapshots.json","runs.jsonl.gz","references.jsonl.gz","runs.csv","summary.csv","tolerance_summary.csv",
        "mu_joint_service.png","mu_communication.png","mu_drift_quality.png")
    manifest.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),calls=calls,
        case_conditions=len(cases),references=len(references),
        artifacts={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names})
    write_json(out/"manifest.json",manifest)
    verify_mu(out)


def verify_mu_inner(result,candidates,model,config,call_wall):
    events=result["events"]
    previous=-float("inf")
    previous_time=-1.
    for event in events:
        value=independent_objective(candidates,event["selected"],model,config)
        if abs(value-event["objective"])>1e-8 or value<previous-1e-8 or event["elapsed_ms"]<previous_time or event["elapsed_ms"]>call_wall+1e-6:
            raise AssertionError("MU inner event fails independent monotonicity or timing verification")
        previous,previous_time=value,event["elapsed_ms"]
    current=set(events[0]["selected"])
    round_starts={}
    for entry in result["round_records"]:
        round_starts[entry["round_id"]]=sorted(current)
        before=independent_objective(candidates,sorted(current),model,config)
        if abs(before-entry["before_objective"])>1e-8:
            raise AssertionError("MU inner round start mismatch")
        accepted=entry["accepted_proposals"]
        predicted=sum(p["gain"] for p in accepted)
        for proposal in accepted:
            proposed=(current-set(proposal["removed"]))|set(proposal["added"])
            gain=independent_objective(candidates,sorted(proposed),model,config)-before
            if gain<=0 or abs(gain-proposal["gain"])>1e-8:
                raise AssertionError("MU inner proposal gain mismatch")
        current=(current-{i for p in accepted for i in p["removed"]})|{i for p in accepted for i in p["added"]}
        after=independent_objective(candidates,sorted(current),model,config)
        if abs(predicted-entry["predicted_gain"])>1e-8 or abs(after-entry["after_objective"])>1e-8 or abs(after-before-predicted)>1e-8:
            raise AssertionError("MU inner batch gains are not additive")
    if sorted(current)!=sorted(result["selected"]) or abs(independent_objective(candidates,result["selected"],model,config)-result["objective"])>1e-8:
        raise AssertionError("MU inner final selection mismatch")
    wire=result["proposal_transmission_records"]
    for item in wire:
        expected_bytes=16*item["response_packets"]+sum(20+4*(len(p["removed"])+len(p["added"])) for p in item["transmitted"])
        if expected_bytes!=item["response_bytes"]:
            raise AssertionError("MU inner encoded response length mismatch")
        ordered=sorted((p for p in item["generated"] if p["gain"]>1e-10),key=lambda p:(-p["gain"],p["region_id"],p["proposal_id"]))
        expected,seen=[],set()
        for proposal in ordered:
            support=(tuple(proposal["removed"]),tuple(proposal["added"]))
            if support not in seen:
                expected.append(proposal)
                seen.add(support)
        if expected!=item["transmitted"]:
            raise AssertionError("MU inner wire compaction mismatch")
    for name,counter in (("response_bytes","response_bytes"),("request_bytes","request_bytes"),("response_packets","response_messages"),("request_packets","request_messages")):
        if sum(i[name] for i in wire)!=result[counter]:
            raise AssertionError("MU inner packet totals mismatch")
    if sum(len(i["generated"]) for i in wire)!=result["generated_proposals"] or sum(len(i["transmitted"]) for i in wire)!=result["transmitted_proposals"]:
        raise AssertionError("MU inner generated/transmitted totals mismatch")
    quotas=defaultdict(int)
    for item in result["quota_records"]:
        quotas[item["round_id"]]+=item["quota"]
        if item["generated"]>item["quota"] or item["transmitted"]>item["generated"]:
            raise AssertionError("MU inner worker exceeded quota")
    if any(v>40 for v in quotas.values()) or result["rounds"]>4 or result["regions_attempted"]>32 or result["proposals"]>160 or result["packing_pair_checks"]>4096*result["rounds"]:
        raise AssertionError("MU fixed work caps exceeded")
    if result["communication_bytes"]!=sum(result[k] for k in ("request_bytes","response_bytes","commit_bytes")) or result["actual_network_bytes"]!=0:
        raise AssertionError("MU inner total communication mismatch")
    verify_deadline_trace(dict(result=result,budget_ms=result["time_budget_ms"],call_wall_ms=call_wall),candidates,model,config,round_starts)
    return len(events),len(result["round_records"]),len(wire)


def verify_mu(out):
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"]!="complete" or manifest["source_hashes"]!=source_hashes():
        raise AssertionError("MU source changed or report incomplete")
    for name,digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:
            raise AssertionError(f"MU artifact changed: {name}")
    if text_hash(out/"snapshots.json")!=manifest["source_snapshots_sha256"] or text_hash(out/"snapshots.json")!=text_hash(ROOT/"reports/deadline_local/snapshots.json"):
        raise AssertionError("MU frozen snapshots changed")
    snapshots={s["snapshot_id"]:s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    with gzip.open(out/"references.jsonl.gz","rt",encoding="utf-8") as stream:
        references={v["key"]:v["reference"] for v in map(json.loads,stream)}
    models,providers,ledgers,last_frame={},{},{},{}
    rows=[]
    event_count=round_count=wire_count=refresh_count=receiver_count=0
    def problem(sid,condition):
        key=(sid,condition)
        if key not in models:
            candidates,model,config=load_snapshot(snapshots[sid],condition)
            selected,lower=su_reference(candidates,model,config)
            wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
            models[key]=(candidates,model,config,selected,lower,wdr)
        return models[key]
    def trajectory(sid,nu):
        key=(sid,nu)
        if key not in providers:
            providers[key]=channel_trajectory(snapshots[sid],nu)
        return providers[key]
    def certificate(provider,group,sample,nu):
        vectors=provider(sample)[list(group)]
        gram=np.abs(vectors.conj()@vectors.T)
        np.fill_diagonal(gram,0.)
        coupling=float(gram.sum(axis=1).max())
        kappa=2*(len(group)-1)*nu
        admitted=coupling<=.5
        expiry=sample+max(0.,(.5-coupling)/kappa) if kappa else (None if admitted else sample)
        return dict(sampled_at_ms=sample,expires_at_ms=expiry,coupling=coupling,coupling_drift_per_ms=kappa,initially_admissible=admitted)
    def covered(cert,use_end):
        return bool(cert and cert["initially_admissible"] and use_end>=cert["sampled_at_ms"] and cert["coupling"]+cert["coupling_drift_per_ms"]*(use_end-cert["sampled_at_ms"])<=.5)
    def close(a,b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-8)
    for ref in references.values():
        candidates,model,config,su,lower,_=problem(ref["snapshot_id"],ref["condition"])
        provider=trajectory(ref["snapshot_id"],ref["drift_per_ms"])
        end=ref["start_time_ms"]+ref["budget_ms"]+1.
        eligible=[i for i,c in enumerate(candidates) if not c.is_mu2 or covered(certificate(provider,tuple(sorted(c.users)),ref["start_time_ms"],ref["drift_per_ms"]),end)]
        if ref["allowed_indices"]!=eligible or ref["su_selected"]!=su or abs(ref["su_objective"]-lower)>1e-8 or any(i not in eligible for i in ref["selected"]):
            raise AssertionError("Fresh-at-frame reference eligibility mismatch")
        if abs(independent_objective(candidates,ref["selected"],model,config)-ref["objective"])>1e-8 or ref["objective"]<lower-1e-8:
            raise AssertionError("Fresh-at-frame reference objective mismatch")
    with gzip.open(out/"runs.jsonl.gz","rt",encoding="utf-8") as stream:
        for line in stream:
            record=json.loads(line)
            result=record["result"]
            sid,condition=record["snapshot_id"],record["condition"]
            candidates,model,config,su,lower,wdr=problem(sid,condition)
            provider=trajectory(sid,record["drift_per_ms"])
            reference=references[mu_reference_key(sid,condition,record["drift_per_ms"],record["budget_ms"],record["frame"])]
            if reference!=record["reference"] or abs(wdr-record["original_wdr_objective"])>1e-8:
                raise AssertionError("MU quality reference mismatch")
            key=tuple(record[k] for k in ("cohort","snapshot_id","condition","budget_ms","injected_rtt_ms","replay","policy"))
            if record["frame"]!=last_frame.get(key,-1)+1:
                raise AssertionError("MU cache stream is not in frame order")
            last_frame[key]=record["frame"]
            ledger=ledgers.setdefault(key,{})
            expected_groups={tuple(sorted(c.users)) for c in candidates if c.is_mu2}
            due={g for g in expected_groups if record["policy"]=="refresh" or not covered(ledger.get(g),result["planned_use_end_ms"])}
            refreshed=set()
            for refresh in result["refresh_records"]:
                groups={tuple(g) for g in refresh["groups"]}
                if groups!=due or refresh["request_bytes"]!=16+8*len(groups) or refresh["response_bytes"]!=16+25*len(groups):
                    raise AssertionError("MU refresh group set or codec length mismatch")
                if not record["start_time_ms"]<=refresh["sampled_at_ms"]<=refresh["completed_at_ms"]<=record["start_time_ms"]+record["call_wall_ms"]+1e-6 or refresh["planned_rtt_ms"]!=record["injected_rtt_ms"]:
                    raise AssertionError("MU refresh timestamp or injected RTT mismatch")
                for group in groups:
                    ledger[group]=certificate(provider,group,refresh["sampled_at_ms"],record["drift_per_ms"])
                refreshed.update(groups)
                refresh_count+=1
            avail=result["availability_records"]
            if {tuple(a["users"]) for a in avail}!=expected_groups:
                raise AssertionError("MU group availability coverage mismatch")
            eligible_groups=set()
            for item in avail:
                group=tuple(item["users"])
                cert=ledger.get(group)
                expected_eligible=covered(cert,result["availability_use_end_ms"]) and (record["policy"]=="lease" or group in refreshed)
                if item["eligible"]!=expected_eligible or item["refreshed"]!=(group in refreshed):
                    raise AssertionError("MU eligibility or renewal provenance mismatch")
                for field in ("sampled_at_ms","expires_at_ms","coupling","coupling_drift_per_ms"):
                    if not close(item[field],cert[field] if cert else None):
                        raise AssertionError("MU cached certificate differs from independently derived trajectory")
                if item["initially_admissible"]!=(cert["initially_admissible"] if cert else False):
                    raise AssertionError("MU certificate admission mismatch")
                if expected_eligible:
                    eligible_groups.add(group)
            allowed=[i for i,c in enumerate(candidates) if not c.is_mu2 or tuple(sorted(c.users)) in eligible_groups]
            if allowed!=result["allowed_indices"] or result["refreshed_groups"]!=len(refreshed) or result["reused_groups"]!=len(eligible_groups-refreshed) or result["denied_groups"]!=len(expected_groups-eligible_groups):
                raise AssertionError("MU allowlist or group totals mismatch")
            if sorted(result["su_selected"])!=sorted(su) or abs(result["su_objective"]-lower)>1e-8:
                raise AssertionError("MU common SU baseline mismatch")
            selected=result["selected"]
            validate_selection(candidates,model,config,selected)
            value=independent_objective(candidates,selected,model,config)
            if selected!=record["selected"] or abs(value-record["objective"])>1e-8 or abs(value-result["objective"])>1e-8 or value<lower-1e-8:
                raise AssertionError("MU final objective or SU safeguard mismatch")
            subc,submodel=restrict_model(candidates,model,allowed)
            inner=result["solver_result"]
            if inner is not None:
                counts=verify_mu_inner(inner,subc,submodel,config,record["call_wall_ms"])
                event_count+=counts[0];round_count+=counts[1];wire_count+=counts[2]
                mapped=[allowed[i] for i in inner["selected"]]
                if abs(independent_objective(candidates,mapped,model,config)-result["solver_objective"])>1e-8:
                    raise AssertionError("MU nested local-to-global mapping mismatch")
            for count,field in (("refresh_request_bytes","request_bytes"),("refresh_response_bytes","response_bytes")):
                if result[count]!=sum(r[field] for r in result["refresh_records"]):
                    raise AssertionError("MU refresh byte totals mismatch")
            if result["refresh_request_messages"]!=len(result["refresh_records"]) or result["refresh_response_messages"]!=len(result["refresh_records"]):
                raise AssertionError("MU refresh message totals mismatch")
            if abs(result["refresh_wait_ms"]-sum(r["measured_wait_ms"] for r in result["refresh_records"]))>1e-7 or result["communication_bytes"]!=result["refresh_request_bytes"]+result["refresh_response_bytes"]+(inner["communication_bytes"] if inner else 0) or result["actual_network_bytes"]!=0:
                raise AssertionError("MU total wait or communication mismatch")
            if result["runtime_ms"]>record["call_wall_ms"]+1e-6 or record["call_wall_ms"]>record["complete_wall_ms"] or result["actual_use_end_ms"]!=result["actual_use_time_ms"]+1.:
                raise AssertionError("MU synchronous completion timestamp mismatch")
            selected_groups={tuple(sorted(candidates[i].users)) for i in selected if candidates[i].is_mu2}
            if {tuple(r["users"]) for r in record["external_receiver_records"]}!=selected_groups:
                raise AssertionError("External receiver checks do not cover every selected MU group")
            if {tuple(r["users"]) for r in result["final_validity_records"]}!=selected_groups or any(not covered(ledger[g],result["final_certificate_check_end_ms"]) for g in selected_groups) or (selected_groups and result["actual_use_end_ms"]>result["final_certificate_check_end_ms"]):
                raise AssertionError("MU final certificate does not cover returned selection")
            for audit in result["receiver_records"]:
                group=tuple(audit["users"])
                vectors=provider(audit["sampled_at_ms"])[list(group)]
                gram=vectors.conj()@vectors.T
                off=np.abs(gram);np.fill_diagonal(off,0.)
                receiver=np.linalg.solve(gram,vectors.conj())
                expected=dict(coupling=float(off.sum(axis=1).max()),eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),
                    cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(group)),"fro")),noise_amplification=float(np.linalg.norm(receiver,"fro")**2))
                if any(not close(audit[field],v) for field,v in expected.items()) or not covered(ledger[group],audit["sampled_at_ms"]+1.) or not audit["certificate_valid"]:
                    raise AssertionError("Fresh receiver audit mismatch")
                receiver_count+=1
            external=all(covered(ledger[g],record["external_use_end_ms"]) for g in selected_groups)
            for audit in record["external_receiver_records"]:
                vectors=provider(record["external_channel_time_ms"])[audit["users"]]
                gram=vectors.conj()@vectors.T
                off=np.abs(gram);np.fill_diagonal(off,0.)
                receiver=np.linalg.solve(gram,vectors.conj())
                expected=dict(coupling=float(off.sum(axis=1).max()),eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(vectors)),"fro")))
                if any(not close(audit[field],v) for field,v in expected.items()):
                    raise AssertionError("External fresh receiver check mismatch")
                external=external and expected["coupling"]<=.5+1e-9 and expected["eigenvalue_min"]>=.5-1e-9 and expected["cancellation_residual"]<=1e-8
            if external!=record["external_mu_valid"] or record["selected_mu_actions"]!=sum(candidates[i].is_mu2 for i in selected) or record["allowed_mu_actions"]!=sum(candidates[i].is_mu2 for i in allowed):
                raise AssertionError("MU external validity or candidate count mismatch")
            rows.append(mu_row(record))
    summaries=mu_summary(rows)
    for name,expected in (("runs.csv",rows),("summary.csv",summaries),("tolerance_summary.csv",mu_tolerance_summary(summaries))):
        if csv_text(expected)!=(out/name).read_text(encoding="utf-8"):
            raise AssertionError(f"MU table does not reconstruct: {name}")
    if len(rows)!=manifest["calls"] or len(references)!=manifest["references"]:
        raise AssertionError("MU record totals mismatch")
    receipt=dict(calls=len(rows),references=len(references),independent_objectives=len(rows),
        inner_events_checked=event_count,inner_rounds_reconstructed=round_count,inner_wire_records_reconstructed=wire_count,
        refresh_exchanges_reconstructed=refresh_count,fresh_receivers_recomputed=receiver_count,
        independent_cache_streams=len(ledgers),frozen_sources_and_inputs_match=True,
        actual_network_bytes=0,tables_reconstruct=True)
    print(json.dumps(receipt,indent=2),flush=True)
    return receipt


def plot_mu(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader((out/"summary.csv").open(encoding="utf-8",newline="")))
    colors={"refresh":"tab:orange","lease":"tab:blue"}
    labels={"refresh":"Refresh every call","lease":"Reuse valid group leases"}
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    budgets=sorted({float(r["budget_ms"]) for r in rows if r["cohort"]=="slow"})
    fig,axes=plt.subplots(1,len(budgets),figsize=(5*len(budgets),4.8),squeeze=False)
    for axis,budget in zip(axes[0],budgets):
        for policy in ("refresh","lease"):
            group=sorted((r for r in rows if r["cohort"]=="slow" and r["phase"]=="whole_stream" and float(r["budget_ms"])==budget and r["policy"]==policy),key=lambda r:float(r["injected_rtt_ms"]))
            axis.plot([float(r["injected_rtt_ms"]) for r in group],[float(r["joint_success_95_fraction"]) for r in group],marker="o",color=colors[policy],label=labels[policy])
        axis.axhline(.9,color="gray",linestyle="--",linewidth=1)
        axis.set(xlabel="Injected refresh and worker RTT (ms)",ylabel="Timely + valid + 95% reference gain",title=f"Deadline {budget:g} ms",ylim=(-.03,1.04))
        axis.grid(alpha=.2)
    fig.legend(*axes[0][0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle("MU lease service: slow drift, all calls including cold start")
    fig.tight_layout(rect=(0,.10,1,.92));fig.savefig(out/"mu_joint_service.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for axis,field,title in zip(axes,("mean_refresh_waves","mean_scheduler_waves","mean_total_logical_bytes"),("Refresh exchanges per call","Scheduler exchanges per call","Total encoded bytes per call")):
        for policy in ("refresh","lease"):
            group=[r for r in rows if r["cohort"]=="slow" and r["policy"]==policy and float(r["budget_ms"])==max(budgets) and float(r["injected_rtt_ms"])==10.]
            values=[next((float(r[field]) for r in group if r["phase"]==phase),0.) for phase in ("cold","warm","whole_stream")]
            axis.plot(range(3),values,marker="o",color=colors[policy],label=labels[policy])
        axis.set(xticks=range(3),xticklabels=["Cold","Warm","All calls"],title=title)
        axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle(f"Both communication components: slow drift, D={max(budgets):g} ms, RTT=10 ms")
    fig.tight_layout(rect=(0,.10,1,.92));fig.savefig(out/"mu_communication.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for axis,field,title in zip(axes,("mean_gain_over_su_pct","mu_selected_fraction","mean_refresh_waves"),("Gain over SU WDR (%)","Calls selecting at least one MU action","Refresh exchanges per call")):
        for policy in ("refresh","lease"):
            values=[]
            for cohort in ("static","slow","fast"):
                group=[r for r in rows if r["cohort"]==cohort and r["phase"]=="whole_stream" and r["policy"]==policy and float(r["budget_ms"])==50. and float(r["injected_rtt_ms"])==10.]
                values.append(float(group[0][field]) if group else float("nan"))
            axis.plot(range(3),values,marker="o",color=colors[policy],label=labels[policy])
        axis.set(xticks=range(3),xticklabels=["Static","Slow","Fast"],title=title)
        axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle("Drift mechanism controls: D=50 ms, RTT=10 ms, all calls")
    fig.tight_layout(rect=(0,.10,1,.92));fig.savefig(out/"mu_drift_quality.png",dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run-budget","run-mu","verify","plot"))
    parser.add_argument("--out",type=Path,default=ROOT/"reports/completion_mu")
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--replays",type=int,default=3)
    parser.add_argument("--structured-trials",type=int,default=4)
    parser.add_argument("--larger-trials",type=int,default=2)
    parser.add_argument("--timed-trials",type=int,default=3)
    parser.add_argument("--frames",type=int,default=6)
    parser.add_argument("--budgets",type=float,nargs="+",default=[25.,50.,100.])
    parser.add_argument("--rtts",type=float,nargs="+",default=[0.,2.,5.,10.])
    args=parser.parse_args()
    if args.action=="run-budget":
        run(args.out,args.trials,args.replays,args.structured_trials,args.larger_trials,args.timed_trials,tuple(args.budgets),tuple(args.rtts))
    elif args.action=="run-mu":
        run_mu(args.out/"mu",args.replays,args.timed_trials,args.frames,tuple(args.budgets),tuple(args.rtts))
    elif args.action=="verify":
        if (args.out/"manifest.json").exists(): verify(args.out)
        if (args.out/"mu/manifest.json").exists(): verify_mu(args.out/"mu")
    else:
        if (args.out/"runs.csv").exists(): plot_from_csv(args.out)
        if (args.out/"mu/runs.csv").exists(): plot_mu(args.out/"mu")


if __name__=="__main__":
    main()
