"""Reproduce the path-locality pilot with exact boundary intervals.

Run from the repository root. The pilot estimates a root's optimal-value
difference; it does not train a neural network or evaluate a wireless scheduler.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.locality import local_advantage_interval, path_advantages

FAMILIES = {
    "uniform": (0.0, 1.0),
    "near_equal_025": (0.75, 1.0),
    "near_equal_005": (0.95, 1.0),
    "equal": (1.0, 1.0),
}
LABELS = {
    "uniform": "Uniform [0, 1]",
    "near_equal_025": "Uniform [0.75, 1]",
    "near_equal_005": "Uniform [0.95, 1]",
    "equal": "Equal weights",
}
TOL = 1e-12


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def standard_error(values):
    return float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0


def wilson_interval(successes, count):
    # Descriptive 95% Monte Carlo interval for independent random paths.
    z = 1.959963984540054
    p = successes / count
    denom = 1.0 + z * z / count
    centre = (p + z * z / (2 * count)) / denom
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def run_study(config):
    trials, summary = [], []
    for family_index, (family, (low, high)) in enumerate(FAMILIES.items()):
        count = 1 if family == "equal" else config["samples"]
        for n in config["lengths"]:
            root = n // 2
            by_radius = {radius: [] for radius in config["radii"]}
            for trial in range(count):
                rng = np.random.default_rng(
                    np.random.SeedSequence([config["seed"], family_index, n, trial])
                )
                weights = rng.uniform(low, high, n) if low < high else np.ones(n)
                exact = float(path_advantages(weights)[root])
                previous = (-math.inf, math.inf)
                for radius in config["radii"]:
                    lower, upper = local_advantage_interval(weights, root, radius)
                    if not lower - TOL <= exact <= upper + TOL:
                        raise AssertionError("Exact advantage outside certified interval")
                    if lower < previous[0] - TOL or upper > previous[1] + TOL:
                        raise AssertionError("Intervals did not shrink with radius")
                    previous = (lower, upper)
                    midpoint = (lower + upper) / 2
                    certified = int(lower > TOL or upper < -TOL)
                    if certified and ((lower > TOL and exact <= 0) or (upper < -TOL and exact >= 0)):
                        raise AssertionError("Incorrect sign certificate")
                    row = {
                        "family": family, "n": n, "trial": trial, "radius": radius,
                        "exact_d": exact, "lower": lower, "upper": upper,
                        "midpoint": midpoint, "absolute_error": abs(midpoint - exact),
                        "width": max(0.0, upper - lower), "sign_certified": certified,
                    }
                    trials.append(row)
                    by_radius[radius].append(row)
            for radius, rows in by_radius.items():
                errors = [row["absolute_error"] for row in rows]
                widths = [row["width"] for row in rows]
                successes = sum(row["sign_certified"] for row in rows)
                rate = successes / count
                ci_low, ci_high = ((rate, rate) if family == "equal"
                                   else wilson_interval(successes, count))
                summary.append({
                    "family": family, "n": n, "radius": radius, "trials": count,
                    "mean_absolute_error": float(np.mean(errors)),
                    "error_standard_error": standard_error(errors),
                    "mean_interval_width": float(np.mean(widths)),
                    "width_standard_error": standard_error(widths),
                    "max_absolute_error": max(errors),
                    "sign_certified_fraction": rate,
                    "certificate_fraction_ci_low": ci_low,
                    "certificate_fraction_ci_high": ci_high,
                    "uniform_expected_width_bound":
                        2 * (5 / 6) ** (radius // 3) if family == "uniform" else "",
                    "uniform_expected_error_bound":
                        (5 / 6) ** (radius // 3) if family == "uniform" else "",
                })
    counterexamples = []
    for radius in config["radii"]:
        # Two extra versus three extra vertices on EACH side, beyond the
        # identical radius-K neighbourhood. Both visible endpoints have an
        # outside neighbour, so even their full degrees agree.
        values = []
        for tail in (2, 3):
            n = 2 * radius + 1 + 2 * tail
            weights = np.ones(n)
            root = n // 2
            exact = float(path_advantages(weights)[root])
            lower, upper = local_advantage_interval(weights, root, radius)
            values.append(exact)
            counterexamples.append({
                "radius": radius, "tail_length_each_side": tail, "n": n,
                "root": root, "exact_d": exact, "lower": lower, "upper": upper,
            })
        if sorted(values) != [-1.0, 1.0]:
            raise AssertionError("Equal-weight completion counterexample failed")
    return {"trials.csv": trials, "summary.csv": summary,
            "counterexamples.csv": counterexamples}


def make_figure(summary, destination, lengths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 140, "savefig.dpi": 160,
    })
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), constrained_layout=True)
    focus_n = lengths[len(lengths) // 2]
    colors = ["#267597", "#c2822e", "#9362a7", "#555555"]
    for family, color in zip(FAMILIES, colors):
        rows = [r for r in summary if r["family"] == family and r["n"] == focus_n]
        xs = [r["radius"] for r in rows]
        axes[0, 0].plot(xs, [r["mean_interval_width"] for r in rows],
                        "o-", ms=3, color=color, label=LABELS[family])
        axes[0, 1].plot(xs, [r["sign_certified_fraction"] for r in rows],
                        "o-", ms=3, color=color, label=LABELS[family])
    for n in lengths:
        rows = [r for r in summary if r["family"] == "uniform" and r["n"] == n]
        xs = [r["radius"] for r in rows]
        axes[1, 0].errorbar(
            xs, [r["mean_absolute_error"] for r in rows],
            yerr=[r["error_standard_error"] for r in rows],
            marker="o", ms=3, capsize=2, label=f"n = {n}",
        )
    rows = [r for r in summary if r["family"] == "uniform" and r["n"] == focus_n]
    xs = [r["radius"] for r in rows]
    axes[1, 1].plot(xs, [r["mean_interval_width"] for r in rows], "o-",
                    color=colors[0], label="Measured mean width")
    axes[1, 1].plot(xs, [r["uniform_expected_width_bound"] for r in rows], "--",
                    color="#b24742", label="Expected-width upper bound")
    titles = [
        f"Boundary uncertainty (n = {focus_n})",
        f"Certified root decisions (n = {focus_n})",
        "Scale check: Uniform [0, 1]",
        "A conservative analytical bound",
    ]
    ylabels = ["Mean interval width", "Fraction with a certified sign",
               "Mean absolute error (+/- 1 Monte Carlo SE)", "Mean interval width"]
    for ax, title, ylabel in zip(axes.flat, titles, ylabels):
        ax.set(title=title, xlabel="Observed radius K", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        ax.set_ylim(bottom=-0.025)
    axes[0, 1].set_ylim(-0.025, 1.025)
    fig.suptitle("How far must opportunity-cost information travel?", fontsize=15)
    fig.savefig(destination, metadata={"Software": "CGWS locality pilot"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/locality"))
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--lengths", type=int, nargs="+", default=[65, 129, 257, 513])
    parser.add_argument("--radii", type=int, nargs="+", default=[0, 1, 2, 4, 8, 12, 16, 24])
    parser.add_argument("--verify", action="store_true",
                        help="Recompute recorded trials and verify exact CSV and source hashes; do not write")
    args = parser.parse_args()
    manifest_path = args.out_dir / "manifest.json"
    if args.verify:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = manifest["config"]
    else:
        config = {
            "samples": args.samples, "seed": args.seed,
            "lengths": sorted(set(args.lengths)), "radii": sorted(set(args.radii)),
        }
    if config["samples"] < 2 or config["seed"] < 0:
        parser.error("samples must be at least two and seed must be nonnegative")
    if not config["lengths"] or not config["radii"] or min(config["radii"]) < 0:
        parser.error("lengths and nonnegative radii must be nonempty")
    if any(n < 3 or n % 2 == 0 or n // 2 <= max(config["radii"]) for n in config["lengths"]):
        parser.error("Use odd lengths with the root farther from both ends than every radius")
    result = run_study(config)
    source_paths = ["rrmbg/locality.py", "experiments/run_locality_study.py"]
    sources = {name: fingerprint(ROOT / name) for name in source_paths}
    if args.verify:
        if sources != manifest["source_sha256_lf"]:
            raise AssertionError("Source fingerprints differ from the recorded run")
        for name, rows in result.items():
            actual = (args.out_dir / name).read_text(encoding="utf-8")
            expected = csv_text(rows)
            if actual != expected:
                raise AssertionError(f"Deterministic rerun mismatch: {name}")
            if fingerprint(args.out_dir / name) != manifest["artifact_sha256_lf"][name]:
                raise AssertionError(f"Artifact fingerprint mismatch: {name}")
        print(f"VERIFIED: {len(result['trials.csv'])} exact trial rows; "
              f"{len(result['counterexamples.csv'])} boundary-completion rows")
        return
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in result.items():
        (args.out_dir / name).write_text(csv_text(rows), encoding="utf-8", newline="")
    make_figure(result["summary.csv"], args.out_dir / "locality_decay.png", config["lengths"])
    manifest = {
        "study": "Exact opportunity-cost locality on weighted paths",
        "research_date_utc": "2026-10-07",
        "config": config,
        "families": {k: list(v) for k, v in FAMILIES.items()},
        "design": "Independent paths per family, length and trial; one central root per path. Equal weights are one deterministic control per length. Radii share each path.",
        "uncertainty": "Sample standard errors for means; Wilson 95% intervals for certificate proportions. Descriptive Monte Carlo uncertainty, not a multiple-comparison test.",
        "boundary_model": "Unknown incoming messages in [0,1]; both actual ends outside all main-study windows.",
        "validation": {"interval_containment_failures": 0, "incorrect_sign_certificates": 0,
                       "non_nested_intervals": 0},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "matplotlib": __import__("matplotlib").__version__,
                        "platform": platform.system(), "machine": platform.machine()},
        "source_sha256_lf": sources,
        "artifact_sha256_lf": {name: fingerprint(args.out_dir / name) for name in result},
        "row_counts": {name: len(rows) for name, rows in result.items()},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(args.out_dir), "row_counts": manifest["row_counts"],
                      "validation": manifest["validation"]}, indent=2))


if __name__ == "__main__":
    main()
