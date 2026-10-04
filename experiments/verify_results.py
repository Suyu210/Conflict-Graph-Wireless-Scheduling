"""Read-only consistency checks for the committed CGWS evidence tables.

Run ``python experiments/verify_results.py`` from the repository root, or use
the script's absolute path from another working directory.
This checks recorded evidence; it does not rerun scheduling or certify that the
recorded source hashes prove how an experiment was executed.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
ALGORITHMS = {"first_fit", "mask_matrix", "greedy_weight", "greedy_wdr"}
SCHEMES = {
    "local_only", "centralized_conflict_graph",
    "distributed_conflict_graph", "distributed_mask_matrix",
}
BUDGETS = {0, 512, 2048, 8192, 32768}
CONDITIONS = ("hard_binary", "soft_interference", "higher_order")
SINGLE_RUNS = {
    "toy": ("hard_binary", "full", 1, 10),
    "default-c-hard_binary": ("hard_binary", "full", 3, 50),
    "default-c-soft_interference": ("soft_interference", "full", 3, 50),
    "default-c-higher_order": ("higher_order", "full", 3, 50),
    "default-c-higher_order-reuse0.8": ("higher_order", "full", 3, 50),
    "default-c-higher_order-reuse0.8-incremental": ("higher_order", "incremental", 3, 50),
}
QUALITY = (
    "num_candidates", "objective", "base_objective", "throughput",
    "utilization", "spatial_reuse", "jain_fairness", "conflict_count",
    "soft_penalty", "higher_order_penalty", "selected_count", "selected_mu2",
)


class VerificationError(ValueError):
    """A recorded result does not meet the published evidence contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def close(actual: float, expected: float, label: str) -> None:
    require(
        math.isfinite(actual) and math.isfinite(expected)
        and math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
        f"{label}: recorded {actual!r}, expected {expected!r}",
    )


def read_csv(name: str) -> list[dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    require(bool(rows), f"{name}: empty table")
    return rows


def row_key(row: dict[str, str], fields: tuple[str, ...]) -> tuple[str, ...]:
    # Summary budgets are written as floats, whereas raw budgets are integers.
    return tuple(format(float(row[field]), "g") if field == "budget_bytes" else row[field] for field in fields)


def index_rows(rows: list[dict[str, str]], fields: tuple[str, ...], label: str) -> dict:
    indexed = {}
    for row in rows:
        key = row_key(row, fields)
        require(key not in indexed, f"{label}: duplicate key {key}")
        indexed[key] = row
    return indexed


def same_metrics(left: dict, right: dict, fields: tuple[str, ...], label: str) -> None:
    require(left.keys() == right.keys(), f"{label}: unmatched row keys")
    for key, row in left.items():
        for field in fields:
            close(float(row[field]), float(right[key][field]), f"{label} {key} {field}")


def check_summary(prefix: str, raw: list[dict[str, str]], group_fields: tuple[str, ...]) -> None:
    summary = index_rows(read_csv(f"{prefix}_summary.csv"), group_fields, prefix)
    groups = {}
    for row in raw:
        groups.setdefault(row_key(row, group_fields), []).append(row)
    require(summary.keys() == groups.keys(), f"{prefix}: summary group coverage differs from raw data")
    for key, summary_row in summary.items():
        for field, value in summary_row.items():
            if field in group_fields:
                continue
            if field in {"condition", "graph_update"}:
                require(all(row[field] == value for row in groups[key]), f"{prefix} {key}: {field} mismatch")
                continue
            finite = [float(row[field]) for row in groups[key] if math.isfinite(float(row[field]))]
            require(bool(finite), f"{prefix} {key}: no finite values for summary {field}")
            close(float(value), mean(finite), f"{prefix} summary {key} {field}")


def check_hashes(manifest: dict) -> None:
    table_hashes = manifest["table_sha256"]
    require(set(table_hashes) == {path.name for path in TABLES.glob("*.csv")},
            "Manifest table hashes must cover exactly the CSVs in reports/tables")
    source_hashes = manifest["source_sha256"]
    required_sources = {
        "run_experiment.py", "rrmbg/algorithms.py", "rrmbg/config.py",
        "rrmbg/distributed.py", "rrmbg/experiment.py", "rrmbg/graph.py",
        "rrmbg/incremental_graph.py", "rrmbg/metrics.py", "rrmbg/synthetic.py",
    }
    require(required_sources <= source_hashes.keys(), "Manifest omits a required computation source hash")
    for base, hashes in ((TABLES, table_hashes), (ROOT, source_hashes)):
        for relative, expected in hashes.items():
            path = (base / relative).resolve()
            require(path.is_relative_to(base), f"Manifest path leaves its evidence directory: {relative}")
            # Git can normalize text line endings during checkout. Hash the
            # same LF-normalized bytes on Windows, Linux, and macOS.
            actual = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            require(actual == expected, f"SHA-256 mismatch: {relative}")


def verify() -> None:
    manifest = json.loads((ROOT / "experiments" / "run_manifest.json").read_text(encoding="utf-8"))
    runs = manifest["runs"]
    require(len(runs) == 7, "Manifest must record seven experiment runs")
    require(all(run["exit_code"] == 0 for run in runs), "Manifest contains an unsuccessful run")
    configurations = {run["configuration"]["name"]: run["configuration"] for run in runs}
    require(set(configurations) == set(SINGLE_RUNS) | {"distributed-c"}, "Manifest run coverage is incorrect")

    indexed_by_run = {}
    for name, (condition, graph_update, seeds, slots) in SINGLE_RUNS.items():
        config = configurations[name]
        require((config["condition"], config["seeds"], config["num_slots"]) == (condition, seeds, slots),
                f"{name}: manifest configuration differs from evaluation design")
        algorithms = ALGORITHMS | ({"exact_mwis"} if name == "toy" else set())
        rows = read_csv(f"{name}_raw.csv")
        require(len(rows) == seeds * slots * len(algorithms), f"{name}: incorrect raw row count")
        indexed = index_rows(rows, ("seed", "slot", "algorithm"), name)
        expected_keys = {(str(seed), str(slot), algorithm)
                         for seed in range(seeds) for slot in range(slots) for algorithm in algorithms}
        require(indexed.keys() == expected_keys, f"{name}: seed/slot/algorithm coverage differs from design")
        for key, row in indexed.items():
            require((row["preset"], row["condition"], row["graph_update"]) == (name, condition, graph_update),
                    f"{name} {key}: incorrect run labels")
            require(float(row["conflict_count"]) == 0.0, f"{name} {key}: selected hard conflict")
            for field in QUALITY:
                require(math.isfinite(float(row[field])), f"{name} {key}: nonfinite {field}")
            close(float(row["objective"]), float(row["base_objective"]) - float(row["soft_penalty"])
                  - float(row["higher_order_penalty"]), f"{name} {key}: objective decomposition")
        if condition == "hard_binary":
            mask = {(s, t): row for (s, t, a), row in indexed.items() if a == "mask_matrix"}
            weight = {(s, t): row for (s, t, a), row in indexed.items() if a == "greedy_weight"}
            same_metrics(mask, weight, QUALITY, f"{name}: Mask/Weight")
        check_summary(name, rows, ("algorithm",))
        indexed_by_run[name] = indexed

    same_metrics(indexed_by_run["default-c-higher_order-reuse0.8"],
                 indexed_by_run["default-c-higher_order-reuse0.8-incremental"], QUALITY,
                 "Full/incremental reuse quality")
    selection_metrics = tuple(field for field in QUALITY if field not in {"objective", "higher_order_penalty"})
    same_metrics(indexed_by_run["default-c-soft_interference"], indexed_by_run["default-c-higher_order"],
                 selection_metrics, "Soft/higher-order recorded selection metrics")

    toy = indexed_by_run["toy"]
    for (seed, slot, algorithm), row in toy.items():
        optimum = float(toy[(seed, slot, "exact_mwis")]["objective"])
        objective = float(row["objective"])
        require(optimum > 0.0 and objective <= optimum + 1e-9,
                f"Toy {(seed, slot, algorithm)}: invalid exact-reference ordering")
        close(float(row["exact_gap"]), max(0.0, optimum - objective) / optimum,
              f"Toy {(seed, slot, algorithm)}: exact gap")

    paired = index_rows(read_csv("paired_seed_objectives.csv"), ("condition", "seed"), "Paired seed means")
    require(paired.keys() == {(condition, str(seed)) for condition in CONDITIONS for seed in range(3)},
            "Paired seed table must cover three conditions and three seeds")
    for (condition, seed), row in paired.items():
        source = indexed_by_run[f"default-c-{condition}"]
        wdr = mean(float(source[(seed, str(slot), "greedy_wdr")]["objective"]) for slot in range(50))
        weight = mean(float(source[(seed, str(slot), "greedy_weight")]["objective"]) for slot in range(50))
        expected = {"slots": 50, "wdr_objective": wdr, "weight_objective": weight,
                    "difference": wdr - weight, "relative_difference_pct": 100.0 * (wdr - weight) / weight}
        for field, value in expected.items():
            close(float(row[field]), value, f"Paired {(condition, seed)}: {field}")

    distributed = read_csv("distributed-c_distributed_raw.csv")
    require(len(distributed) == 960, "Distributed raw table must contain 960 rows")
    indexed = index_rows(distributed, ("seed", "slot", "scheme", "budget_bytes"), "Distributed")
    expected_keys = {(str(seed), str(slot), scheme, str(budget))
                     for seed in range(2) for slot in range(24) for scheme in SCHEMES for budget in BUDGETS}
    require(indexed.keys() == expected_keys, "Distributed seed/slot/scheme/budget coverage is incorrect")
    config = configurations["distributed-c"]
    require((config["seeds"], config["num_slots"], config["condition"]) == (2, 24, "higher_order")
            and set(config["communication_budgets_bytes"]) == BUDGETS,
            "Distributed manifest configuration differs from evaluation design")
    for key, row in indexed.items():
        require((row["preset"], row["condition"]) == ("distributed-c", "higher_order"),
                f"Distributed {key}: incorrect run labels")
        require(float(row["hard_conflict_count"]) == 0.0, f"Distributed {key}: inter-cell hard conflict")
        close(float(row["objective"]), float(row["base_objective"]) - float(row["inter_soft_penalty"])
              - float(row["higher_order_penalty"]), f"Distributed {key}: objective decomposition")
    check_summary("distributed-c_distributed", distributed, ("scheme", "budget_bytes"))
    check_hashes(manifest)
    print("PASS: 7 successful runs; 3,050 single-cell and 960 distributed rows; complete row coverage.")
    print("PASS: recorded hard-conflict counts, objective identities, toy exact gaps, and summary means.")
    print("PASS: matched hard Mask/Weight, full/incremental quality, and soft/higher-order selection metrics.")
    print("PASS: paired seed objectives and all manifest table/source SHA-256 hashes.")
    print("Selection-metric agreement does not verify selected candidate IDs; CSVs do not record those IDs.")


if __name__ == "__main__":
    try:
        verify()
    except (VerificationError, OSError, KeyError, TypeError, ValueError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        raise SystemExit(1) from None
