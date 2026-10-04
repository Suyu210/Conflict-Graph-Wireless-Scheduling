"""Regenerate the selected research figures from committed summary tables.

Run from the repository root: python experiments/build_figures.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "tables"
FIGURES = ROOT / "reports" / "figures"
ORDER = ["first_fit", "greedy_weight", "mask_matrix", "greedy_wdr"]
LABELS = ["First Fit", "Weight Greedy", "Mask Matrix", "WDR"]
BLUE = "#4472A1"
INK = "#27313B"


def rows(name: str) -> dict[str, dict[str, str]]:
    with (TABLES / name).open(encoding="utf-8", newline="") as stream:
        return {row["algorithm"]: row for row in csv.DictReader(stream)}


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7AFB7")
    ax.grid(axis="x", color="#E5E8EB", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK)


def bars(ax: plt.Axes, values: list[float], labels: list[str], title: str,
         unit: str, decimals: int = 2, maximum: float | None = None) -> None:
    marks = ax.barh(labels, values, color=BLUE, edgecolor=INK, linewidth=0.5, height=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, maximum if maximum is not None else max(values) * 1.24)
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(unit, fontsize=10)
    ax.bar_label(marks, fmt=f"%.{decimals}f", padding=5, fontsize=10)
    style(ax)


def save(fig: plt.Figure, filename: str, title: str, subtitle: str, note: str) -> None:
    height = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.04, y=0.98, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.04, 1 - 0.60 / height, subtitle, fontsize=10, color=INK)
    fig.text(0.04, 0.025, note, fontsize=9, color=INK)
    fig.tight_layout(rect=(0.025, 0.075, 0.99, 1 - 0.95 / height), h_pad=2.5, w_pad=3)
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / filename, dpi=170, facecolor="white")
    plt.close(fig)


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK})
    hard = rows("default-c-hard_binary_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8))
    for ax, key, title, unit, decimals in zip(
        axes.flat,
        ["objective", "throughput", "jain_fairness", "runtime_ms"],
        ["Weighted objective", "Throughput proxy", "Jain fairness", "Solver time"],
        ["weight units", "synthetic rate units", "index (0 to 1)", "milliseconds per slot"],
        [2, 2, 3, 3],
    ):
        bars(ax, [float(hard[a][key]) for a in ORDER], LABELS, title, unit, decimals,
             maximum=1 if key == "jain_fairness" else None)
    save(fig, "hard_quality_cost.png", "Scheduling quality and solver cost",
         "Hard exclusions | default-c: 20 users, 52 PRBs | 3 seeds x 50 slots | means over 150 slots",
         "Synthetic model. Solver time excludes candidate generation and graph construction. Source: reports/tables.")

    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3))
    conditions = ["hard_binary", "soft_interference", "higher_order"]
    all_rows = [rows(f"default-c-{c}_summary.csv") for c in conditions]
    maximum = max(float(r[a]["objective"]) for r in all_rows for a in ORDER) * 1.24
    for ax, data, title in zip(axes, all_rows, ["Hard exclusions", "Pairwise penalties", "Pairwise + aggregate penalties"]):
        bars(ax, [float(data[a]["objective"]) for a in ORDER], LABELS, title,
             "objective units", maximum=maximum)
    save(fig, "condition_objectives.png", "Objective values under three model conditions",
         "default-c | same candidate streams | 3 seeds x 50 slots | means over 150 slots per condition",
         "Mask Matrix keeps strict PRB exclusion in all panels. Conditions change the feasible set and/or scoring objective.")

    full = rows("default-c-higher_order-reuse0.8_summary.csv")["greedy_wdr"]
    inc = rows("default-c-higher_order-reuse0.8-incremental_summary.csv")["greedy_wdr"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9))
    bars(axes[0], [float(r["graph_pair_evals"]) for r in [full, inc]],
         ["Full", "Cached"], "Pair relations recomputed", "pairs per slot", 1)
    bars(axes[1], [float(r["graph_build_ms"]) for r in [full, inc]],
         ["Full", "Cached"], "Graph construction time", "milliseconds per slot", 3)
    save(fig, "incremental_update.png", "Candidate-pair caching",
         "higher_order | default-c | shape reuse probability 0.8 | 3 seeds x 50 slots",
         "Same quality metrics for matched seed-slot-algorithm rows. Dense pair traversal and matrix allocation remain.")


if __name__ == "__main__":
    main()
