"""Run or verify the CPU timing and modeled-operation experiment suite.

Run from any working directory. Relative output paths resolve against the
repository root. This script never reads a private baseline or requires a GPU.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import mean, median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from rrmbg.config import PRESETS
from rrmbg.experiment import run_compute_profiles, run_scenario, summarize_rows

TABLE_NAMES = ("computation_raw.csv", "computation_summary.csv", "computation_profiles.csv")
MODEL_FILES = ["algorithms", "compute_profile", "config", "experiment", "graph",
               "incremental_graph", "metrics", "synthetic"]
TIME_FIELDS = {"runtime_ms", "graph_build_ms"}
PROFILE_COUNTS = ("scalar_ops", "vector_ops", "tensor_ops", "total_ops", "mac_ops",
                  "matrix_element_ops", "reduction_ops", "mask_element_ops",
                  "scalar_branch_ops", "sort_comparisons")
PROFILE_FIELDS = PROFILE_COUNTS + ("scalar_share", "vector_share", "tensor_share", "gpu_affinity")
QUALITY = ("num_candidates", "objective", "base_objective", "throughput", "utilization",
           "spatial_reuse", "jain_fairness", "conflict_count", "soft_penalty",
           "higher_order_penalty", "selected_count", "selected_mu2")


def cases():
    """The 12 distinct retained configurations; duplicate historical aliases collapse."""
    yield replace(PRESETS["default-a"], name="default-a-hard_binary"), "full", False
    for condition in ("hard_binary", "soft_interference", "higher_order"):
        for reuse, update in ((0.0, "full"), (0.8, "full"), (0.8, "incremental")):
            name = f"default-c-{condition}"
            if reuse:
                name += "-reuse0.8"
            if update == "incremental":
                name += "-incremental"
            yield replace(PRESETS["default-c"], name=name, condition=condition,
                          candidate_reuse_probability=reuse), update, False
    yield replace(PRESETS["toy"], name="toy-hard_binary"), "full", True
    yield replace(PRESETS["toy"], name="toy-hard_binary-reuse0.8-incremental",
                  candidate_reuse_probability=0.8), "incremental", True


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_table(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def close(actual, expected, label: str) -> None:
    left, right = float(actual), float(expected)
    if math.isnan(left) and math.isnan(right):
        return
    if not math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError(f"{label}: {actual} differs from {expected}")


def build_summary(raw: list[dict], profiles: list[dict]) -> list[dict]:
    by_case = defaultdict(list)
    by_profile = defaultdict(list)
    for row in raw:
        by_case[row["case"]].append(row)
    for row in profiles:
        by_profile[(row["case"], row["algorithm"])].append(row)
    result = []
    for name, case_rows in by_case.items():
        for row in summarize_rows(case_rows):
            algorithm = row["algorithm"]
            timing = [float(r["runtime_ms"]) for r in case_rows if r["algorithm"] == algorithm]
            samples = by_profile[(name, algorithm)]
            counts = {key: mean(float(p[key]) for p in samples) for key in PROFILE_COUNTS}
            total = counts["total_ops"]
            shares = {f"{kind}_share": counts[f"{kind}_ops"] / total if total else 0.0
                      for kind in ("scalar", "vector", "tensor")}
            result.append({"case": name, **row,
                           "exact_gap": row.get("exact_gap", math.nan),
                           "cpu_observations": len(timing), "profile_observations": len(samples),
                           "runtime_median_ms": median(timing),
                           "runtime_p10_ms": float(np.quantile(timing, 0.1)),
                           "runtime_p90_ms": float(np.quantile(timing, 0.9)),
                           **counts, **shares,
                           "gpu_affinity": shares["tensor_share"] + 0.5 * shares["vector_share"]})
    return result


def cpu_description() -> str:
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    return platform.processor() or platform.machine()


def run(out: Path, repeats: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    raw, profile_rows, runs = [], [], []
    source_paths = [ROOT / "rrmbg" / f"{name}.py" for name in MODEL_FILES] + [Path(__file__)]
    source_hashes = {path.relative_to(ROOT).as_posix(): fingerprint(path) for path in source_paths}
    started = datetime.now(timezone.utc).isoformat()
    for config, update, exact in cases():
        begin = perf_counter()
        for repeat in range(repeats):
            raw.extend({"case": config.name, "repeat": repeat, **row} for row in
                       run_scenario(config, include_exact=exact, graph_update=update))
        profiles = run_compute_profiles(config, include_exact=exact, graph_update=update)
        width = 5 if exact else 4
        for index, profile in enumerate(profiles):
            instance = index // width
            profile_rows.append({"case": config.name, "condition": config.condition,
                                 "graph_update": update, "seed": instance // config.num_slots,
                                 "slot": instance % config.num_slots, **profile.as_row()})
        runs.append({"case": config.name, "configuration": asdict(config),
                     "graph_update": update, "include_exact": exact, "exact_max_candidates": 26,
                     "cpu_repeats": repeats, "elapsed_seconds": perf_counter() - begin})
        print(f"Completed {config.name}", flush=True)
    summary = build_summary(raw, profile_rows)
    for name, rows in zip(TABLE_NAMES, (raw, summary, profile_rows)):
        write_table(out / name, rows)
    # Check that the implementation remained unchanged while generating evidence.
    if any(fingerprint(ROOT / name) != digest for name, digest in source_hashes.items()):
        raise RuntimeError("A computation source changed while the suite ran")
    manifest = {
        "executed_utc": started,
        "command": f"python experiments/run_compute_review.py --repeats {repeats} --out-dir "
                   + (out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else "<output-directory>"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "os": platform.system(), "os_release": platform.release(),
                        "machine": platform.machine(), "cpu": cpu_description(),
                        "logical_cpus": os.cpu_count()},
        "timing_protocol": "Serial case order; repeated identical seed streams; no warm-up, CPU pinning, or process isolation. Each algorithm's timer excludes graph construction. Repeats do not create new random samples.",
        "profile_protocol": "One deterministic replay per configuration. Handcrafted counts; no hardware counters or GPU execution. Shares are ratios of mean category counts.",
        "hash_policy": "SHA-256 after CRLF-to-LF normalization",
        "runs": runs, "source_sha256": source_hashes,
        "table_sha256": {name: fingerprint(out / name) for name in TABLE_NAMES},
        "row_counts": {"raw": len(raw), "summary": len(summary), "profiles": len(profile_rows)},
    }
    (out / "computation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    verify(out)


def verify(out: Path) -> None:
    manifest = json.loads((out / "computation_manifest.json").read_text(encoding="utf-8"))
    expected_cases = {config.name: (config, update, exact) for config, update, exact in cases()}
    recorded = {row["case"]: row for row in manifest["runs"]}
    if len(manifest["runs"]) != 12 or recorded.keys() != expected_cases.keys():
        raise ValueError("Computation manifest must cover exactly the 12 configurations")
    required_sources = {f"rrmbg/{name}.py" for name in MODEL_FILES} | {"experiments/run_compute_review.py"}
    if set(manifest["source_sha256"]) != required_sources or set(manifest["table_sha256"]) != set(TABLE_NAMES):
        raise ValueError("Manifest fingerprints omit or add a source/table")
    for base, entries in ((ROOT, manifest["source_sha256"]), (out, manifest["table_sha256"])):
        for name, digest in entries.items():
            path = (base / name).resolve()
            if not path.is_relative_to(base.resolve()) or fingerprint(path) != digest:
                raise ValueError(f"Fingerprint mismatch: {name}")
    raw, summary, profiles = [read_table(out / name) for name in TABLE_NAMES]
    if manifest["row_counts"] != {"raw": len(raw), "summary": len(summary), "profiles": len(profiles)}:
        raise ValueError("Manifest row counts do not match the tables")
    raw_index, profile_index = {}, {}
    for rows, index, keys in ((raw, raw_index, ("case", "repeat", "seed", "slot", "algorithm")),
                               (profiles, profile_index, ("case", "seed", "slot", "algorithm"))):
        for row in rows:
            key = tuple(row[field] for field in keys)
            if key in index:
                raise ValueError(f"Duplicate observation {key}")
            index[key] = row
    expected_raw, expected_profile = set(), set()
    for name, (config, update, exact) in expected_cases.items():
        entry = recorded[name]
        if not isinstance(entry["cpu_repeats"], int) or entry["cpu_repeats"] < 1 or entry["exact_max_candidates"] != 26:
            raise ValueError(f"Invalid repetition count or exact cap: {name}")
        if entry["configuration"] != asdict(config) or entry["graph_update"] != update or entry["include_exact"] != exact:
            raise ValueError(f"Configuration mismatch: {name}")
        algorithms = {"first_fit", "mask_matrix", "greedy_weight", "greedy_wdr"}
        if exact:
            algorithms.add("exact_mwis")
        for seed in range(config.seeds):
            for slot in range(config.num_slots):
                for algorithm in algorithms:
                    tail = (str(seed), str(slot), algorithm)
                    expected_profile.add((name, *tail))
                    for repeat in range(entry["cpu_repeats"]):
                        expected_raw.add((name, str(repeat), *tail))
    if raw_index.keys() != expected_raw or profile_index.keys() != expected_profile:
        raise ValueError("Missing or unexpected CPU/profile observations")
    for (name, repeat, seed, slot, algorithm), row in raw_index.items():
        baseline = raw_index[(name, "0", seed, slot, algorithm)]
        for metric in QUALITY:
            close(row[metric], baseline[metric], f"Repeated quality {name} {metric}")
        close(row["conflict_count"], 0.0, "Hard feasibility")
        n = int(row["num_candidates"])
        close(float(row["graph_pair_evals"]) + float(row["graph_pair_reused"]), n * (n - 1) / 2,
              "Pair relation accounting")
        close(row["objective"], float(row["base_objective"]) - float(row["soft_penalty"])
              - float(row["higher_order_penalty"]), "Objective decomposition")
        config, update, _ = expected_cases[name]
        if row["condition"] != config.condition or row["graph_update"] != update:
            raise ValueError(f"Incorrect row labels: {name}")
        for metric in TIME_FIELDS:
            if not math.isfinite(float(row[metric])) or float(row[metric]) < 0:
                raise ValueError(f"Invalid CPU time: {name} {metric}")
        if name.endswith("-incremental") and name.startswith("default-c"):
            paired = raw_index[(name.removesuffix("-incremental"), repeat, seed, slot, algorithm)]
            for metric in QUALITY:
                close(row[metric], paired[metric], f"Full/incremental quality {metric}")
    for (name, seed, slot, algorithm), row in profile_index.items():
        config, update, _ = expected_cases[name]
        if row["condition"] != config.condition or row["graph_update"] != update:
            raise ValueError(f"Incorrect profile labels: {name}")
        for key in PROFILE_COUNTS:
            if not math.isfinite(float(row[key])) or float(row[key]) < 0:
                raise ValueError(f"Invalid operation count: {name} {key}")
        total = sum(float(row[f"{kind}_ops"]) for kind in ("scalar", "vector", "tensor"))
        close(row["total_ops"], total, "Profile total")
        for kind in ("scalar", "vector", "tensor"):
            close(row[f"{kind}_share"], float(row[f"{kind}_ops"]) / total if total else 0.0, "Profile share")
        close(row["gpu_affinity"], float(row["tensor_share"]) + 0.5 * float(row["vector_share"]), "Shape proxy")
        if algorithm == "exact_mwis":
            n = int(raw_index[(name, "0", seed, slot, algorithm)]["num_candidates"])
            close(row["scalar_ops"], (2 ** n) * max(1, n), "Exact search size estimate")
        if name.endswith("-incremental") and name.startswith("default-c"):
            paired = profile_index[(name.removesuffix("-incremental"), seed, slot, algorithm)]
            for metric in PROFILE_FIELDS:
                close(row[metric], paired[metric], f"Full/incremental solver profile {metric}")
    expected_summary = {(row["case"], row["algorithm"]): row for row in build_summary(raw, profiles)}
    if len(summary) != 50 or {(row["case"], row["algorithm"]) for row in summary} != expected_summary.keys():
        raise ValueError("Summary must contain the 50 case/algorithm rows")
    for row in summary:
        for key, value in expected_summary[(row["case"], row["algorithm"])].items():
            if isinstance(value, str):
                if row[key] != value:
                    raise ValueError(f"Incorrect summary label: {key}")
            else:
                close(row[key], value, f"Summary {row['case']} {key}")
    print(f"PASS: 12 cases; {len(raw)} CPU observations; {len(profiles)} profiles; 50 summaries.")
    print("PASS: repeated quality, three full/incremental pairs, profile arithmetic, summaries, and LF-normalized fingerprints.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/computation"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify", action="store_true", help="Check recorded files without rerunning experiments")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if args.verify:
        verify(out)
    else:
        run(out, args.repeats)


if __name__ == "__main__":
    main()
