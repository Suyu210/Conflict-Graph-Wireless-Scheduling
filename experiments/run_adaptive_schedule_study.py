"""Paired full-schedule experiments for adaptive local resource-count decisions."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.resource_chain import ChainInstance, evaluate_assignment
from rrmbg.local_scheduler import (
    exact_schedule, local_schedule, marginal_greedy, reward_greedy,
)

FAMILIES = {"uniform": (0.0, 1.0), "near_equal": (.95, 1.0)}
SCENARIOS = {"mixed": (.18, .35), "strong_mixed": (.18, .8)}
TOL = 1e-9
SOURCES = ["rrmbg/resource_chain.py", "rrmbg/local_scheduler.py",
           "tests/test_local_scheduler.py", "experiments/run_adaptive_schedule_study.py"]


def csv_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def digest(path, normalize_lf=False):
    content = path.read_bytes()
    if normalize_lf:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def mean_se(values):
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def methods(caps):
    return ["exact_dp", "reward_greedy", "marginal_greedy",
            *[f"cap_{cap}" for cap in caps], "adaptive"]


def run_method(instance, method):
    if method == "exact_dp":
        return exact_schedule(instance)
    if method == "reward_greedy":
        return reward_greedy(instance)
    if method == "marginal_greedy":
        return marginal_greedy(instance)
    return local_schedule(instance, None if method == "adaptive" else int(method[4:]))


def summarize(raw, config):
    summaries = []
    for family in FAMILIES:
        for n_blocks in config["lengths"]:
            for scenario in SCENARIOS:
                for method in methods(config["caps"]):
                    rows = [r for r in raw if r["family"] == family
                            and r["blocks"] == n_blocks and r["scenario"] == scenario
                            and r["method"] == method]
                    regret = [r["regret"] for r in rows]
                    bounds = [r["loss_bound"] for r in rows if r["loss_bound"] != ""]
                    summaries.append({
                        "family": family, "scenario": scenario, "blocks": n_blocks,
                        "method": method, "samples": len(rows),
                        "mean_objective": float(np.mean([r["objective"] for r in rows])),
                        "mean_regret": float(np.mean(regret)),
                        "regret_standard_error": mean_se(regret),
                        "mean_regret_per_user": float(np.mean([r["regret_per_user"] for r in rows])),
                        "mean_relative_regret": float(np.mean([r["relative_regret"] for r in rows])),
                        "mean_loss_bound": float(np.mean(bounds)) if bounds else "",
                        "mean_loss_bound_per_user": float(np.mean(bounds)) / (2*n_blocks) if bounds else "",
                        "mean_decision_count": float(np.mean([r["decision_count"] for r in rows])),
                        "mean_certified_count": float(np.mean([r["certified_count"] for r in rows])),
                        "mean_full_fallbacks": float(np.mean([r["full_fallbacks"] for r in rows])),
                        "mean_blocks_visited": float(np.mean([r["blocks_visited"] for r in rows])),
                        "mean_radius": float(np.mean([r["mean_radius"] for r in rows])),
                        "mean_max_radius": float(np.mean([r["max_radius"] for r in rows])),
                        "max_radius": max(r["max_radius"] for r in rows),
                        "median_elapsed_seconds": float(np.median([r["elapsed_seconds"] for r in rows])),
                    })
    return summaries


def run_study(config, progress=True):
    raw, traces = [], {}
    for family_index, (family, (low, high)) in enumerate(FAMILIES.items()):
        for n_blocks in config["lengths"]:
            weights = [np.random.default_rng(np.random.SeedSequence(
                [config["seed"], family_index, n_blocks, trial]
            )).uniform(low, high, (n_blocks, 2, 3)) for trial in range(config["samples"])]
            for scenario, (eta, lam) in SCENARIOS.items():
                for trial, rewards in enumerate(weights):
                    instance = ChainInstance(rewards, eta, lam, 2)
                    optimum = None
                    for method in methods(config["caps"]):
                        start = time.perf_counter()
                        result = run_method(instance, method)
                        elapsed = time.perf_counter() - start
                        if method == "exact_dp":
                            optimum = result.objective
                        choices = np.asarray(result.choices)
                        if (choices.shape != (n_blocks, 2)
                                or not np.issubdtype(choices.dtype, np.integer)
                                or np.any((choices < 0) | (choices > 3))):
                            raise AssertionError("Invalid schedule choices")
                        evaluated = evaluate_assignment(instance, choices)
                        if abs(evaluated-result.objective) > TOL:
                            raise AssertionError("Reported schedule value mismatch")
                        raw_regret = optimum - result.objective
                        if raw_regret < -TOL:
                            raise AssertionError("Schedule exceeds exact reference")
                        # Clamp only negative floating-point roundoff after validating it.
                        regret = max(0.0, raw_regret)
                        if result.loss_bound is not None and regret > result.loss_bound + TOL:
                            raise AssertionError("Schedule regret exceeds cumulative certificate")
                        if method in ("exact_dp", "adaptive") and abs(raw_regret) > TOL:
                            raise AssertionError("Exact/adaptive schedule is not optimal")
                        radii = [d.radius for d in result.decisions]
                        row = {
                            "family": family, "scenario": scenario, "blocks": n_blocks,
                            "trial": trial, "method": method, "eta": eta, "lam": lam,
                            "objective": result.objective, "optimum": optimum,
                            "regret": regret, "regret_per_user": regret/(2*n_blocks),
                            "relative_regret": regret/optimum,
                            "loss_bound": "" if result.loss_bound is None else result.loss_bound,
                            "decision_count": result.decision_count,
                            "certified_count": sum(d.sign_certified for d in result.decisions),
                            "full_fallbacks": result.full_fallback_count,
                            "blocks_visited": n_blocks if method == "exact_dp" else result.blocks_visited,
                            "mean_radius": float(np.mean(radii)) if radii else 0.0,
                            "max_radius": result.max_radius, "elapsed_seconds": elapsed,
                        }
                        raw.append(row)
                        if trial == 0 and n_blocks == 33 and scenario == "mixed":
                            traces.setdefault(family, {})[method] = {
                                "objective": result.objective, "optimum": optimum,
                                "loss_bound": result.loss_bound, "choices": choices.tolist(),
                                "decisions": [asdict(d) for d in result.decisions],
                            }
                if progress:
                    print(f"Completed {family}, {n_blocks} blocks, {scenario}", flush=True)
    return {"raw.csv": raw, "summary.csv": summarize(raw, config)}, traces


def make_figure(data, destination, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), constrained_layout=True)
    focus = 33 if 33 in config["lengths"] else config["lengths"][len(config["lengths"])//2]
    local_methods = [*[f"cap_{cap}" for cap in config["caps"]], "adaptive"]
    summaries = data["summary.csv"]
    largest = 0.0
    for family in FAMILIES:
        for scenario in SCENARIOS:
            rows = [next(r for r in summaries if r["family"] == family and r["scenario"] == scenario
                         and r["blocks"] == focus and r["method"] == method) for method in local_methods]
            label = ("U[0,1]" if family == "uniform" else "U[.95,1]") + ", " + scenario.replace("_", " ")
            line, = axes[0,0].plot(range(len(rows)), [r["mean_regret_per_user"] for r in rows],
                                  "o-", ms=4, label=label)
            x = [r["mean_regret_per_user"] for r in rows]
            y = [r["mean_loss_bound_per_user"] for r in rows]
            axes[0,1].scatter(x, y, s=28, color=line.get_color(), label=label)
            largest = max(largest, *x, *y)
    axes[0,0].set_xticks(range(len(local_methods)), [*map(str, config["caps"]), "adaptive"])
    axes[0,0].set(title=f"Complete-schedule regret ({focus} blocks)",
                  xlabel="Maximum local radius", ylabel="Mean regret per user")
    axes[0,0].set_ylim(bottom=-.0005)
    axes[0,1].plot([0, largest], [0, largest], "k--", lw=1, label="bound = regret")
    axes[0,1].set(title=f"Cumulative certificates ({focus} blocks)",
                  xlabel="Mean actual regret per user", ylabel="Mean certified bound per user")
    for method in methods(config["caps"]):
        work, runtimes = [], []
        for length in config["lengths"]:
            rows = [r for r in data["raw.csv"] if r["blocks"] == length and r["method"] == method]
            work.append(float(np.mean([r["blocks_visited"] for r in rows])))
            runtimes.append(1000*float(np.median([r["elapsed_seconds"] for r in rows])))
        label = {"exact_dp":"Exact DP", "reward_greedy":"Reward greedy",
                 "marginal_greedy":"Marginal greedy", "adaptive":"Adaptive exact"}.get(method,
                 method.replace("cap_", "Local cap "))
        line, = axes[1,1].plot(config["lengths"], runtimes, "o-", ms=3, label=label)
        if method not in ("reward_greedy", "marginal_greedy"):
            axes[1,0].plot(config["lengths"], work, "o-", ms=3, color=line.get_color(), label=label)
    axes[1,0].set(title="Conditional-message work", xlabel="Number of blocks",
                  ylabel="Mean block visits (log scale)", yscale="log")
    axes[1,1].set(title="Current CPU implementation: one observation per case",
                  xlabel="Number of blocks", ylabel="Median elapsed time (ms, log scale)", yscale="log")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7.5, ncol=2 if ax is axes[1,1] else 1)
    fig.suptitle("Local decisions: solution quality, certificates, and computational cost", fontsize=14)
    fig.supxlabel("Top: each weight family and penalty separately. Bottom: pooled across both families and penalties.\n"
                  "CPU timings include table construction and schedule recovery; these are unisolated observations, not a controlled benchmark.",
                  fontsize=8)
    fig.savefig(destination, metadata={"Software":"CGWS adaptive scheduling study"})
    plt.close(fig)


def compare_deterministic_csv(saved, generated, excluded):
    old = list(csv.DictReader(io.StringIO(saved)))
    new = list(csv.DictReader(io.StringIO(csv_text(generated))))
    clean = lambda rows: [{key:value for key,value in row.items() if key not in excluded} for row in rows]
    if clean(old) != clean(new):
        raise AssertionError("Deterministic CSV fields failed exact reproduction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/adaptive_scheduling"))
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--lengths", nargs="+", type=int, default=[17,33,65])
    parser.add_argument("--caps", nargs="+", type=int, default=[0,1,2,4])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest_path = args.out_dir/"manifest.json"
    recorded = json.loads(manifest_path.read_text(encoding="utf-8")) if args.verify else None
    config = recorded["config"] if recorded else {
        "samples":args.samples, "seed":args.seed, "lengths":sorted(set(args.lengths)),
        "caps":sorted(set(args.caps)),
    }
    if config["samples"] < 2 or config["seed"] < 0:
        parser.error("samples >= 2 and a nonnegative seed are required")
    if not config["lengths"] or min(config["lengths"]) < 1 or not config["caps"] or min(config["caps"]) < 0:
        parser.error("positive lengths and nonnegative radius caps are required")
    if args.verify:
        for name, expected in recorded["artifact_sha256"].items():
            if digest(args.out_dir/name) != expected:
                raise AssertionError(f"Recorded artifact fingerprint failed: {name}")
    data, traces = run_study(config)
    source_hashes = {name:digest(ROOT/name, normalize_lf=True) for name in SOURCES}
    trace_text = json.dumps(traces, indent=2) + "\n"
    if args.verify:
        if source_hashes != recorded["source_sha256_lf"]:
            raise AssertionError("Source fingerprints differ")
        for name, rows in data.items():
            compare_deterministic_csv((args.out_dir/name).read_text(encoding="utf-8"), rows,
                                      {"elapsed_seconds", "median_elapsed_seconds"})
        if (args.out_dir/"decision_traces.json").read_text(encoding="utf-8") != trace_text:
            raise AssertionError("Decision traces failed exact reproduction")
        print(f"VERIFIED: {len(data['raw.csv'])} schedules; deterministic CSV fields and traces match exactly. "
              "Original timing observations remain unchanged.")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in data.items():
        (args.out_dir/name).write_text(csv_text(rows), encoding="utf-8", newline="")
    (args.out_dir/"decision_traces.json").write_text(trace_text, encoding="utf-8", newline="")
    make_figure(data, args.out_dir/"adaptive_scheduling.png", config)
    import matplotlib
    artifacts = [*data, "decision_traces.json", "adaptive_scheduling.png"]
    command = (f"python experiments/run_adaptive_schedule_study.py --out-dir {args.out_dir.as_posix()} "
               f"--samples {config['samples']} --seed {config['seed']} "
               f"--lengths {' '.join(map(str,config['lengths']))} --caps {' '.join(map(str,config['caps']))}")
    manifest = {
        "study":"Complete schedules from adaptive local count-state certificates",
        "research_date_utc":"2026-10-07", "config":config,
        "model":{"users_per_block":2, "threshold":2, "option_order":["LR","L","R"],
                 "user_order":"block index, then user index", "final_choice":"last remaining option",
                 "tie_rule":"include tested candidate"},
        "families":{name:list(bounds) for name,bounds in FAMILIES.items()},
        "scenarios":{name:{"eta":value[0],"lam":value[1]} for name,value in SCENARIOS.items()},
        "methods":methods(config["caps"]),
        "sampling":"Independent arrays per family/length/trial. Both penalty scenarios and all algorithms reuse each array. Radius comparisons are paired; lengths are independently sampled.",
        "uncertainty":"Standard errors use the independent trials within each configuration. Method and penalty rows sharing a trial are not independent observations.",
        "reference":"One full-chain exact DP with traceback; all algorithms are evaluated on the identical complete objective.",
        "loss_certificate":"Sum of max(0,-lower) after inclusion and max(0,upper) after exclusion. At each step the envelope is conditioned on every earlier decision. Floating point, no outward rounding; validation tolerance 1e-9.",
        "regret":"max(0, reference minus returned value), after asserting any negative difference is no smaller than -1e-9. Per-user normalization divides by 2*blocks; relative normalization divides by the positive reference optimum.",
        "work_metric":"Local methods: block-table visits in both forced-branch message sweeps at every evaluated radius. Exact DP: B visits in its one forward chain pass. Greedy baselines: zero count-message visits, omitted from the work plot. This metric excludes table building and traceback and is not runtime.",
        "timing":"One perf_counter wall-clock observation per method per case, in fixed method order, including table construction and result recovery. No process isolation, warmup protocol, or repeated timing trials; this is a description of the current CPU implementation, not a controlled performance benchmark.",
        "verification":"Recompute every deterministic CSV field and decision trace exactly. Exclude elapsed_seconds and summary median_elapsed_seconds from reproduction comparisons; validate complete original CSV and figure hashes without replacing recorded timing observations.",
        "trace_selection":"Trial 0, 33 blocks, mixed penalties, both families; empty if 33 is not requested.",
        "validation":{"negative_regret_failures":0,"loss_certificate_failures":0,
                      "exact_or_adaptive_optimality_failures":0,"invalid_choices":0,"value_mismatches":0},
        "environment":{"python":platform.python_version(),"numpy":np.__version__,
                       "matplotlib":matplotlib.__version__,"platform":platform.system(),
                       "machine":platform.machine(),"processor":platform.processor()},
        "source_sha256_lf":source_hashes,
        "artifact_sha256":{name:digest(args.out_dir/name) for name in artifacts},
        "row_counts":{name:len(rows) for name,rows in data.items()},
        "commands":{"generate":command,"verify":f"python experiments/run_adaptive_schedule_study.py --out-dir {args.out_dir.as_posix()} --verify"},
    }
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8",newline="")
    print(json.dumps({"row_counts":manifest["row_counts"],"validation":manifest["validation"]},indent=2))


if __name__ == '__main__':
    main()
