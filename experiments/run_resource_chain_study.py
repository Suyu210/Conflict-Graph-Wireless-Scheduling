"""Exact count-state and locality study on chains of resource blocks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.resource_chain import (
    ChainInstance, block_tables, candidate_advantage, dominant_block_states,
    local_advantage_interval, outside_values,
)

SCENARIOS = {
    "no_penalty": (0.0, 0.0), "weak_mixed": (0.05, 0.05),
    "pair_only": (0.18, 0.0), "mixed": (0.18, 0.35),
    "strong_mixed": (0.18, 0.8),
}
FAMILIES = {"uniform": (0.0, 1.0), "near_equal": (0.95, 1.0)}
TOL = 1e-10


def csv_text(rows):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def mean_se(values):
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    centre = (p + z * z / (2 * count)) / denominator
    half = z * math.sqrt(p * (1-p) / count + z*z / (4*count*count)) / denominator
    return max(0.0, centre-half), min(1.0, centre+half)


def root_profile_difference(instance, block, user, option, left, right):
    root_instance = ChainInstance(instance.weights[block:block+1], instance.eta,
                                  instance.lam, instance.threshold)
    values = []
    for selected in (True, False):
        table = block_tables(root_instance, (0, user, option, selected))[0]
        values.append(float(np.max(table + left[:, None] + right[None, :])))
    return values[0] - values[1]


def first_marginal_profile(profile):
    counts = np.arange(len(profile))
    return profile[0] + counts * (profile[1] - profile[0])


def separator_probability(eta, lam):
    """Sufficient q=2, threshold=2, Uniform[0,1] reward event."""
    c = 2 * eta + lam
    if c >= 1:
        return None
    ell = 0.6 * (1-c)
    h = c + 0.7 * (1-c)
    return {"c": c, "low": ell, "high": h,
            "probability_lower_bound": 2 * (1-h)**2 * ell**4}


def run_study(config, progress=False):
    trials, summaries, representations = [], [], []
    for family_index, (family, (low, high)) in enumerate(FAMILIES.items()):
        for n_blocks in config["lengths"]:
            root = n_blocks // 2
            # Identical weights are reused across penalty scenarios.
            weight_sets = [
                np.random.default_rng(np.random.SeedSequence(
                    [config["seed"], family_index, n_blocks, trial]
                )).uniform(low, high, (n_blocks, 2, 3))
                for trial in range(config["samples"])
            ]
            for scenario, (eta, lam) in SCENARIOS.items():
                by_radius = {k: [] for k in config["radii"]}
                for trial, weights in enumerate(weight_sets):
                    instance = ChainInstance(weights, eta, lam, 2)
                    exact = candidate_advantage(instance, root, 0, 3)
                    left, right = outside_values(instance, root)
                    rebuilt = root_profile_difference(instance, root, 0, 3, left, right)
                    if abs(rebuilt-exact) > TOL:
                        raise AssertionError("Count-state reconstruction mismatch")
                    affine = root_profile_difference(
                        instance, root, 0, 3,
                        first_marginal_profile(left), first_marginal_profile(right),
                    )
                    separators = dominant_block_states(instance)
                    n_separators = sum(s is not None for j,s in enumerate(separators) if j != root)
                    representations.append({
                        "family": family, "scenario": scenario, "blocks": n_blocks,
                        "trial": trial, "exact_d": exact, "affine_d": affine,
                        "affine_absolute_error": abs(affine-exact),
                        "affine_opposite_strict_sign":
                            int((affine > TOL and exact < -TOL) or
                                (affine < -TOL and exact > TOL)),
                        "dominant_block_fraction": n_separators/(n_blocks-1),
                    })
                    previous = (-math.inf, math.inf)
                    for radius in config["radii"]:
                        lower, upper = local_advantage_interval(instance, root, 0, 3, radius)
                        width = max(0.0, upper-lower)
                        if not lower-TOL <= exact <= upper+TOL:
                            raise AssertionError("Exact advantage outside local envelope")
                        if lower < previous[0]-TOL or upper > previous[1]+TOL:
                            raise AssertionError("Local envelopes not nested")
                        previous = (lower, upper)
                        both = (
                            any(s is not None for s in separators[root-radius:root])
                            and any(s is not None for s in separators[root+1:root+radius+1])
                        )
                        if both and width > TOL:
                            raise AssertionError("Two separators did not cancel exterior dependence")
                        certified = int(lower > TOL or upper < -TOL)
                        if certified and ((lower > TOL and exact <= 0) or
                                          (upper < -TOL and exact >= 0)):
                            raise AssertionError("Incorrect sign certificate")
                        midpoint = (lower+upper)/2
                        row = {
                            "family": family, "scenario": scenario, "blocks": n_blocks,
                            "trial": trial, "radius": radius, "eta": eta, "lam": lam,
                            "exact_d": exact, "lower": lower, "upper": upper,
                            "width": width, "midpoint": midpoint,
                            "absolute_error": abs(midpoint-exact),
                            "sign_certified": certified,
                            "two_sided_separator": int(both),
                        }
                        trials.append(row)
                        by_radius[radius].append(row)
                for radius, rows in by_radius.items():
                    errors = [r["absolute_error"] for r in rows]
                    widths = [r["width"] for r in rows]
                    successes = sum(r["sign_certified"] for r in rows)
                    lower_ci, upper_ci = wilson(successes, len(rows))
                    event = separator_probability(eta, lam) if family == "uniform" else None
                    bound = ""
                    if event is not None:
                        p = event["probability_lower_bound"]
                        bound = (1+6*eta+6*lam) * min(1.0, 2*(1-p)**radius)
                    summaries.append({
                        "family": family, "scenario": scenario, "blocks": n_blocks,
                        "radius": radius, "samples": len(rows),
                        "mean_absolute_error": float(np.mean(errors)),
                        "error_standard_error": mean_se(errors),
                        "mean_interval_width": float(np.mean(widths)),
                        "width_standard_error": mean_se(widths),
                        "sign_certified_fraction": successes/len(rows),
                        "certificate_ci_low": lower_ci, "certificate_ci_high": upper_ci,
                        "two_sided_separator_fraction":
                            sum(r["two_sided_separator"] for r in rows)/len(rows),
                        "conservative_expected_width_bound": bound,
                    })
                if progress:
                    print(f"Completed {family}, {n_blocks} blocks, {scenario}", flush=True)
    example = ChainInstance(
        [[[0, .30, 0], [0, .25, 0]], [[.9, 0, 0], [.4, 0, 0]]],
        eta=0, lam=.2, threshold=2,
    )
    left, right = outside_values(example, 0)
    affine_right = first_marginal_profile(right)
    true_d = candidate_advantage(example, 0, 1, 2)
    linear_d = root_profile_difference(example, 0, 1, 2, left, affine_right)
    if not (abs(true_d+.05) < TOL and abs(linear_d-.05) < TOL):
        raise AssertionError("Fixed-price counterexample failed")
    counterexample = [{
        "incoming_count": k, "exact_continuation": float(right[k]),
        "linear_continuation": float(affine_right[k]),
        "true_root_advantage": true_d, "linear_root_advantage": linear_d,
    } for k in range(3)]
    return {
        "trials.csv": trials, "summary.csv": summaries,
        "representation.csv": representations, "fixed_price_counterexample.csv": counterexample,
    }


def make_figure(data, destination, focus):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 160})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
    for scenario in SCENARIOS:
        rows = [r for r in data["summary.csv"] if
                r["family"] == "uniform" and r["blocks"] == focus and r["scenario"] == scenario]
        xs = [r["radius"] for r in rows]
        label = scenario.replace("_", " ")
        axes[0,0].plot(xs, [r["mean_interval_width"] for r in rows], "o-", ms=3, label=label)
        near_equal_rows = [r for r in data["summary.csv"] if
                           r["family"] == "near_equal" and r["blocks"] == focus
                           and r["scenario"] == scenario]
        axes[0,1].plot([r["radius"] for r in near_equal_rows],
                      [r["mean_interval_width"] for r in near_equal_rows],
                      "o-", ms=3, label=label)
    keys = list(SCENARIOS)
    x = np.arange(len(keys))
    for index, family in enumerate(FAMILIES):
        errors, fractions = [], []
        for scenario in keys:
            rows = [r for r in data["representation.csv"] if r["family"] == family
                    and r["blocks"] == focus and r["scenario"] == scenario]
            errors.append(np.mean([r["affine_absolute_error"] for r in rows]))
            fractions.append(np.mean([r["dominant_block_fraction"] for r in rows]))
        offset = (-.19 if index == 0 else .19)
        label = "Uniform [0,1]" if family == "uniform" else "Uniform [0.95,1]"
        axes[1,0].bar(x+offset, errors, width=.36, label=label)
        axes[1,1].bar(x+offset, fractions, width=.36, label=label)
    axes[0,0].set(title=f"Uniform [0,1]: boundary uncertainty ({focus} blocks)",
                  xlabel="Observed block radius K", ylabel="Mean envelope width")
    axes[0,1].set(title=f"Uniform [0.95,1]: boundary uncertainty ({focus} blocks)",
                  xlabel="Observed block radius K", ylabel="Mean envelope width")
    axes[1,0].set(title="Compressing full-context count values to one price",
                  ylabel="Mean absolute root-advantage error")
    axes[1,1].set(title="Blocks with a boundary-independent best count state",
                  ylabel="Mean fraction of nonroot blocks")
    for ax in axes[1]:
        ax.set_xticks(x, [k.replace("_", "\n") for k in keys], fontsize=8)
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=-.02)
    axes[1,1].set_ylim(-.02,1.03)
    fig.suptitle(f"What must a resource message retain? — All panels: {focus} blocks", fontsize=15)
    fig.savefig(destination, metadata={"Software": "CGWS resource-chain study"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/resource_chain"))
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--lengths", nargs="+", type=int, default=[17,33,65])
    parser.add_argument("--radii", nargs="+", type=int, default=[0,1,2,4,6])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest_path = args.out_dir/"manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if args.verify else None
    config = manifest["config"] if manifest else {
        "samples":args.samples, "seed":args.seed, "lengths":sorted(set(args.lengths)),
        "radii":sorted(set(args.radii)),
    }
    if config["samples"] < 2 or config["seed"] < 0:
        parser.error("samples >= 2 and a nonnegative seed are required")
    if not config["radii"] or min(config["radii"]) < 0 or not config["lengths"]:
        parser.error("nonempty lengths and nonnegative radii are required")
    if any(n%2 == 0 or n//2 <= max(config["radii"]) for n in config["lengths"]):
        parser.error("Use odd block counts with every observed window away from both ends")
    result = run_study(config, progress=not args.verify)
    sources = {p:digest(ROOT/p) for p in
               ["rrmbg/resource_chain.py", "experiments/run_resource_chain_study.py"]}
    if args.verify:
        if sources != manifest["source_sha256_lf"]:
            raise AssertionError("Source fingerprints differ")
        for name, rows in result.items():
            if (args.out_dir/name).read_text(encoding="utf-8") != csv_text(rows):
                raise AssertionError(f"Exact CSV reproduction failed: {name}")
            if digest(args.out_dir/name) != manifest["artifact_sha256_lf"][name]:
                raise AssertionError(f"Artifact fingerprint failed: {name}")
        print(f"VERIFIED: {len(result['trials.csv'])} local measurements, "
              f"{len(result['representation.csv'])} full-context representation checks")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        (args.out_dir/name).write_text(csv_text(rows),encoding="utf-8",newline="")
    make_figure(result, args.out_dir/"resource_chain.png",config["lengths"][len(config["lengths"])//2])
    import matplotlib
    manifest = {
        "study":"Count-state messages and locality in a chain of resource blocks",
        "research_date_utc":"2026-10-07", "config":config,
        "model":{"users_per_block":2, "threshold":2, "active_options":["L","R","LR"],
                 "root_user":0,"root_option":"LR", "root_block":"central"},
        "scenarios":{k:{"eta":v[0],"lam":v[1]} for k,v in SCENARIOS.items()},
        "families":{k:list(v) for k,v in FAMILIES.items()},
        "sampling":"Independent weight arrays per family/length/trial; all penalty scenarios and radii reuse each array.",
        "representation_ablation":"Exact full-context outside profiles are replaced by the affine extension of their first marginal. This isolates representation loss, not limited information or a competitive learned scheduler.",
        "certificates":"Valid boundary envelopes, not necessarily tight over all admissible exterior graphs. Floating point with tolerance 1e-10, no outward rounding.",
        "uncertainty":"Monte Carlo standard errors of means and Wilson 95% intervals for root-sign proportions, computed within each configuration.",
        "theory_events":{k:separator_probability(*v) for k,v in SCENARIOS.items()},
        "validation":{"containment_failures":0,"incorrect_sign_certificates":0,
                      "non_nested_envelopes":0,"two_separator_failures":0,
                      "count_profile_reconstruction_failures":0},
        "environment":{"python":platform.python_version(),"numpy":np.__version__,
                       "matplotlib":matplotlib.__version__, "platform":platform.system()},
        "source_sha256_lf":sources,
        "artifact_sha256_lf":{name:digest(args.out_dir/name) for name in result},
        "row_counts":{name:len(rows) for name,rows in result.items()},
    }
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"row_counts":manifest["row_counts"],"validation":manifest["validation"]},indent=2))


if __name__ == "__main__":
    main()
