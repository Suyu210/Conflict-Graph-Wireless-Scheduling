from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

ALGORITHM_ORDER = ["first_fit", "mask_matrix", "greedy_weight", "greedy_wdr"]
ALGORITHM_LABELS = {
    "first_fit": "First Fit",
    "mask_matrix": "Mask Matrix",
    "greedy_weight": "Weight Greedy",
    "greedy_wdr": "WDR Greedy",
}
ALGORITHM_COLORS = {
    "first_fit": "#8a8f98",
    "mask_matrix": "#2f80b7",
    "greedy_weight": "#4f9d69",
    "greedy_wdr": "#d9822b",
}
CONDITION_ORDER = ["hard_binary", "soft_interference", "higher_order"]
CONDITION_LABELS = {
    "hard_binary": "Hard binary",
    "soft_interference": "Soft interference",
    "higher_order": "Higher-order",
}
DISTRIBUTED_SCHEME_ORDER = [
    "local_only",
    "distributed_mask_matrix",
    "distributed_conflict_graph",
    "centralized_conflict_graph",
]
DISTRIBUTED_SCHEME_LABELS = {
    "local_only": "Local Only",
    "distributed_mask_matrix": "Distributed Mask Matrix",
    "distributed_conflict_graph": "Distributed Conflict Graph",
    "centralized_conflict_graph": "Centralized Graph Ref.",
}
DISTRIBUTED_SCHEME_COLORS = {
    "local_only": "#8a8f98",
    "distributed_mask_matrix": "#2f80b7",
    "distributed_conflict_graph": "#d9822b",
    "centralized_conflict_graph": "#6f5aa7",
}


def write_csv(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(path: Path, summary_rows: list[dict[str, float | str]]) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)

    algorithms = [str(row["algorithm"]) for row in summary_rows]
    objective = [float(row["objective"]) for row in summary_rows]
    throughput = [float(row["throughput"]) for row in summary_rows]
    selected_mu2 = [float(row["selected_mu2"]) for row in summary_rows]
    runtime_ms = [float(row["runtime_ms"]) for row in summary_rows]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle("Conflict-Graph Wireless Scheduling Summary", fontsize=14)

    panels = [
        ("Objective", objective, axes[0, 0]),
        ("Throughput Surrogate", throughput, axes[0, 1]),
        ("Selected MU2 Candidates", selected_mu2, axes[1, 0]),
        ("Runtime per Slot (ms)", runtime_ms, axes[1, 1]),
    ]

    colors = ["#4c78a8", "#59a14f", "#f28e2b", "#b07aa1"]
    for title, values, ax in panels:
        ax.bar(algorithms, values, color=colors[: len(algorithms)])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_demo_slot(
    out_dir: Path,
    config,
    seed: int = 0,
    slot: int = 0,
    algorithm_name: str = "greedy_wdr",
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    from .algorithms import run_all_algorithms
    from .graph import build_conflict_model
    from .synthetic import PUCCH_SU, PUSCH_MU2, generate_slot_candidates, make_user_state

    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    user_state = make_user_state(config, rng)
    candidates = []
    for current_slot in range(slot + 1):
        candidates = generate_slot_candidates(
            config,
            user_state,
            current_slot,
            rng,
            previous_candidates=candidates,
            reuse_probability=config.candidate_reuse_probability,
        )

    model = build_conflict_model(candidates, config, user_state)
    results = run_all_algorithms(candidates, model)
    selected = next(result.selected for result in results if result.name == algorithm_name)

    matrix_path = out_dir / f"{config.name}_slot{slot}_conflict_matrix.png"
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.imshow(model.adjacency, cmap="Greys", interpolation="nearest")
    ax.set_title(f"Conflict Matrix ({config.name}, slot {slot})")
    ax.set_xlabel("Candidate index")
    ax.set_ylabel("Candidate index")
    fig.tight_layout()
    fig.savefig(matrix_path, dpi=160)
    plt.close(fig)

    schedule_path = out_dir / f"{config.name}_slot{slot}_{algorithm_name}_schedule.png"
    selected_candidates = [candidates[i] for i in selected]
    selected_candidates = sorted(
        selected_candidates,
        key=lambda c: (0 if c.channel == PUCCH_SU else 1, c.start_prb, c.users),
    )

    fig, ax = plt.subplots(figsize=(11, max(3.5, 0.35 * len(selected_candidates) + 1.5)))
    color_map = {
        PUCCH_SU: "#4c78a8",
        PUSCH_MU2: "#f28e2b",
    }
    default_color = "#59a14f"

    for y, cand in enumerate(selected_candidates):
        color = color_map.get(cand.channel, default_color)
        ax.broken_barh([(cand.start_prb, cand.length)], (y - 0.35, 0.7), facecolors=color)
        label = f"{cand.channel} users={cand.users}"
        ax.text(cand.start_prb + 0.1, y, label, va="center", ha="left", fontsize=8)

    ax.set_xlim(0, config.num_prbs)
    ax.set_ylim(-1, len(selected_candidates))
    ax.set_yticks(range(len(selected_candidates)))
    ax.set_yticklabels([str(c.id) for c in selected_candidates])
    ax.set_xlabel("PRB index")
    ax.set_ylabel("Selected candidate id")
    ax.set_title(f"Selected Independent Set ({algorithm_name}, {config.name}, slot {slot})")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(schedule_path, dpi=160)
    plt.close(fig)


def plot_comparison_figures(out_dir: Path, prefix: str = "default-c") -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.titlesize": 15,
            "legend.fontsize": 9,
        }
    )

    summaries = {
        condition: _rows_by_algorithm(
            _read_csv(out_dir / f"{prefix}-{condition}-reuse0.8-incremental_summary.csv")
        )
        for condition in CONDITION_ORDER
    }
    full_summaries = {
        condition: _read_csv(out_dir / f"{prefix}-{condition}-reuse0.8_summary.csv")
        for condition in CONDITION_ORDER
    }
    incremental_summaries = {
        condition: _read_csv(out_dir / f"{prefix}-{condition}-reuse0.8-incremental_summary.csv")
        for condition in CONDITION_ORDER
    }
    profile = _rows_by_algorithm(
        _read_csv(out_dir / f"{prefix}-higher_order-reuse0.8-incremental_compute_profile.csv")
    )

    return [
        _plot_condition_quality(out_dir, prefix, summaries, plt, np),
        _plot_reuse_tradeoff(out_dir, prefix, summaries, plt, np),
        _plot_compute_and_scalability(
            out_dir,
            prefix,
            profile,
            full_summaries,
            incremental_summaries,
            plt,
            np,
        ),
        *_plot_mathematical_principle_set(out_dir, prefix, plt),
    ]


def plot_distributed_coordination_figures(out_dir: Path, prefix: str = "distributed-c") -> list[Path]:
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_csv(out_dir / f"{prefix}_distributed_summary.csv")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "figure.titlesize": 15,
            "legend.fontsize": 9,
        }
    )
    return [
        _plot_distributed_tradeoff(out_dir, prefix, rows, plt, np),
        _plot_distributed_boundary_scalability(out_dir, prefix, rows, plt, np),
    ]


def _plot_distributed_tradeoff(out_dir: Path, prefix: str, rows: list[dict[str, str]], plt, np) -> Path:
    path = out_dir / f"{prefix}_distributed_coordination_tradeoff.png"
    budgets = _distributed_budgets(rows)
    by_scheme = _rows_by_scheme_budget(rows)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    fig.suptitle("Distributed Multi-Cell Coordination: Quality, Communication, and Latency", fontweight="bold")

    panels = [
        ("objective", "Objective", "Higher is better", axes[0, 0]),
        ("quality_gap_to_centralized", "Shortfall to Centralized WDR", "Clipped at zero; heuristic reference", axes[0, 1]),
        ("bytes_per_slot", "Modeled Communication per Slot (KB)", "Estimated from message-size assumptions", axes[1, 0]),
        ("total_latency_ms", "Compute + Modeled Communication (ms)", "Measured compute plus assumed hop latency", axes[1, 1]),
    ]
    for metric, title, subtitle, ax in panels:
        for scheme in DISTRIBUTED_SCHEME_ORDER:
            values = []
            for budget in budgets:
                row = by_scheme.get((scheme, budget))
                value = _float(row, metric) if row else 0.0
                if metric == "bytes_per_slot":
                    value /= 1024.0
                values.append(value)
            ax.plot(
                budgets,
                values,
                marker="o",
                linewidth=2.0 if scheme == "distributed_conflict_graph" else 1.5,
                color=DISTRIBUTED_SCHEME_COLORS[scheme],
                label=DISTRIBUTED_SCHEME_LABELS[scheme],
            )
        ax.set_title(title)
        ax.set_xlabel("Communication budget per slot (bytes)")
        ax.set_ylabel(subtitle)
        ax.grid(alpha=0.25)
        ax.set_xscale("symlog", linthresh=512)
    axes[0, 0].legend(loc="best")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_distributed_boundary_scalability(out_dir: Path, prefix: str, rows: list[dict[str, str]], plt, np) -> Path:
    path = out_dir / f"{prefix}_distributed_boundary_scalability.png"
    budgets = _distributed_budgets(rows)
    by_scheme = _rows_by_scheme_budget(rows)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))
    fig.suptitle("Boundary-Message Scalability of Distributed Coordination", fontweight="bold")

    graph_vertices = [_float(by_scheme.get(("distributed_conflict_graph", budget), {}), "boundary_vertices") for budget in budgets]
    graph_edges = [_float(by_scheme.get(("distributed_conflict_graph", budget), {}), "boundary_edges") for budget in budgets]
    mask_messages = [_float(by_scheme.get(("distributed_mask_matrix", budget), {}), "messages_per_slot") for budget in budgets]
    graph_messages = [_float(by_scheme.get(("distributed_conflict_graph", budget), {}), "messages_per_slot") for budget in budgets]
    graph_gain = [_float(by_scheme.get(("distributed_conflict_graph", budget), {}), "objective_gain_over_local") for budget in budgets]
    mask_gain = [_float(by_scheme.get(("distributed_mask_matrix", budget), {}), "objective_gain_over_local") for budget in budgets]
    graph_efficiency = [_float(by_scheme.get(("distributed_conflict_graph", budget), {}), "objective_per_kb") for budget in budgets]
    mask_efficiency = [_float(by_scheme.get(("distributed_mask_matrix", budget), {}), "objective_per_kb") for budget in budgets]

    axes[0, 0].plot(budgets, graph_vertices, marker="o", label="Boundary vertices", color="#d9822b")
    axes[0, 0].plot(budgets, graph_edges, marker="s", label="Boundary edges", color="#a05a05")
    axes[0, 0].set_title("Conflict-Graph Boundary State")
    axes[0, 0].set_ylabel("Objects exchanged")

    axes[0, 1].plot(budgets, graph_messages, marker="o", label="Distributed Conflict Graph", color="#d9822b")
    axes[0, 1].plot(budgets, mask_messages, marker="s", label="Distributed Mask Matrix", color="#2f80b7")
    axes[0, 1].set_title("Coordination Messages")
    axes[0, 1].set_ylabel("Messages per slot")

    axes[1, 0].plot(budgets, graph_gain, marker="o", label="Distributed Conflict Graph", color="#d9822b")
    axes[1, 0].plot(budgets, mask_gain, marker="s", label="Distributed Mask Matrix", color="#2f80b7")
    axes[1, 0].axhline(0.0, color="#52616b", linewidth=1.0)
    axes[1, 0].set_title("Objective Gain over Local-Only")
    axes[1, 0].set_ylabel("Objective gain")

    axes[1, 1].plot(budgets, graph_efficiency, marker="o", label="Distributed Conflict Graph", color="#d9822b")
    axes[1, 1].plot(budgets, mask_efficiency, marker="s", label="Distributed Mask Matrix", color="#2f80b7")
    axes[1, 1].set_title("Objective per Communication KB")
    axes[1, 1].set_ylabel("Objective / KB")

    for ax in axes.flat:
        ax.set_xlabel("Communication budget per slot (bytes)")
        ax.set_xscale("symlog", linthresh=512)
        ax.grid(alpha=0.25)
        ax.legend(loc="best")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_condition_quality(
    out_dir: Path,
    prefix: str,
    summaries: dict[str, dict[str, dict[str, str]]],
    plt,
    np,
) -> Path:
    path = out_dir / f"{prefix}_condition_quality.png"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
    fig.suptitle("Algorithm Quality Across Conflict Conditions", fontweight="bold")

    _grouped_bars(axes[0, 0], summaries, "objective", "Objective", "Higher is better", np)
    _grouped_bars(
        axes[0, 1],
        summaries,
        "throughput",
        "PUSCH Throughput Surrogate",
        "Higher is better",
        np,
    )
    _grouped_bars(
        axes[1, 0],
        summaries,
        "spatial_reuse",
        "Spatial Reuse",
        "Allocated PRB-units / total PRBs",
        np,
    )
    _objective_lift_bars(axes[1, 1], summaries, np)

    handles = [
        plt.Line2D([0], [0], color=ALGORITHM_COLORS[algorithm], lw=8)
        for algorithm in ALGORITHM_ORDER
    ]
    labels = [ALGORITHM_LABELS[algorithm] for algorithm in ALGORITHM_ORDER]
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_reuse_tradeoff(
    out_dir: Path,
    prefix: str,
    summaries: dict[str, dict[str, dict[str, str]]],
    plt,
    np,
) -> Path:
    path = out_dir / f"{prefix}_reuse_penalty_tradeoff.png"
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    fig.suptitle("Where the Soft/Higher-Order Benefit Comes From", fontweight="bold")
    algorithms = ["mask_matrix", "greedy_weight", "greedy_wdr"]

    for ax, condition in zip(axes, ["soft_interference", "higher_order"]):
        rows = summaries[condition]
        x = np.arange(len(algorithms))
        base = np.array([_float(rows[algorithm], "base_objective") for algorithm in algorithms])
        soft = np.array([_float(rows[algorithm], "soft_penalty") for algorithm in algorithms])
        higher = np.array([_float(rows[algorithm], "higher_order_penalty") for algorithm in algorithms])
        objective = np.array([_float(rows[algorithm], "objective") for algorithm in algorithms])
        colors = [ALGORITHM_COLORS[algorithm] for algorithm in algorithms]

        ax.bar(x, base, color=colors, alpha=0.74, label="Base reward")
        ax.bar(x, -soft, color="#c75146", alpha=0.78, label="Soft penalty")
        ax.bar(
            x,
            -higher,
            bottom=-soft,
            color="#7b5ea7",
            alpha=0.78,
            label="Higher-order penalty",
        )
        ax.scatter(x, objective, s=64, marker="D", color="#1f2933", zorder=3, label="Final objective")

        for idx, value in enumerate(objective):
            ax.text(idx, value + 2.2, f"{value:.1f}", ha="center", va="bottom", fontsize=9)

        ax.axhline(0, color="#2f3437", linewidth=0.8)
        ax.set_title(CONDITION_LABELS[condition])
        ax.set_xticks(x)
        ax.set_xticklabels([ALGORITHM_LABELS[algorithm] for algorithm in algorithms], rotation=15)
        ax.set_ylabel("Objective components")
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 0.92))
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_compute_and_scalability(
    out_dir: Path,
    prefix: str,
    profile: dict[str, dict[str, str]],
    full_summaries: dict[str, list[dict[str, str]]],
    incremental_summaries: dict[str, list[dict[str, str]]],
    plt,
    np,
) -> Path:
    path = out_dir / f"{prefix}_compute_scalability.png"
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
    fig.suptitle("Estimated Compute Shape and Graph Relation Reuse", fontweight="bold")

    algorithms = ALGORITHM_ORDER
    labels = [ALGORITHM_LABELS[algorithm] for algorithm in algorithms]
    y = np.arange(len(algorithms))
    scalar = np.array([_float(profile[algorithm], "scalar_share") for algorithm in algorithms])
    vector = np.array([_float(profile[algorithm], "vector_share") for algorithm in algorithms])
    tensor = np.array([_float(profile[algorithm], "tensor_share") for algorithm in algorithms])

    ax = axes[0, 0]
    ax.barh(y, scalar, color="#8a8f98", label="Scalar")
    ax.barh(y, vector, left=scalar, color="#4f9d69", label="Vector")
    ax.barh(y, tensor, left=scalar + vector, color="#2f80b7", label="Tensor")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_title("Solver Body Compute Shape")
    ax.set_xlabel("Share of abstract operations")
    ax.grid(axis="x", alpha=0.22)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[0, 1]
    affinity = [_float(profile[algorithm], "gpu_affinity") for algorithm in algorithms]
    ax.bar(labels, affinity, color=[ALGORITHM_COLORS[algorithm] for algorithm in algorithms], alpha=0.82)
    ax.set_ylim(0, 1.05)
    ax.set_title("Uncalibrated GPU-Affinity Proxy")
    ax.set_ylabel("tensor_share + 0.5 * vector_share")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    for idx, value in enumerate(affinity):
        ax.text(idx, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=9)

    conditions = CONDITION_ORDER
    x = np.arange(len(conditions))
    full_pairs = np.array([_float(full_summaries[c][0], "graph_pair_evals") for c in conditions])
    inc_pairs = np.array([_float(incremental_summaries[c][0], "graph_pair_evals") for c in conditions])
    reused_pairs = np.array([_float(incremental_summaries[c][0], "graph_pair_reused") for c in conditions])

    ax = axes[1, 0]
    width = 0.33
    ax.bar(x - width / 2, full_pairs, width, color="#9aa0a6", label="Full rebuild evals")
    ax.bar(x + width / 2, inc_pairs, width, color="#d9822b", label="Incremental evals")
    ax.bar(
        x + width / 2,
        reused_pairs,
        width,
        bottom=inc_pairs,
        color="#4f9d69",
        alpha=0.45,
        label="Reused pairs",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions], rotation=12)
    ax.set_title("Pair Relation Work per Slot")
    ax.set_ylabel("Candidate-pair relations")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1, 1]
    full_ms = np.array([_float(full_summaries[c][0], "graph_build_ms") for c in conditions])
    inc_ms = np.array([_float(incremental_summaries[c][0], "graph_build_ms") for c in conditions])
    ax.plot(x, full_ms, marker="o", linewidth=2.5, color="#8a8f98", label="Full rebuild")
    ax.plot(x, inc_ms, marker="o", linewidth=2.5, color="#d9822b", label="Incremental")
    for idx, (full_value, inc_value) in enumerate(zip(full_ms, inc_ms)):
        if full_value > 0:
            change = 100.0 * (full_value - inc_value) / full_value
            label = f"{change:.1f}% faster" if change >= 0 else f"{-change:.1f}% slower"
            ax.annotate(
                label,
                xy=(idx, max(full_value, inc_value)),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions], rotation=12)
    ax.set_title("Graph Build Time")
    ax.set_ylabel("Milliseconds per slot")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    ax.margins(x=0.12, y=0.18)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _grouped_bars(
    ax,
    summaries: dict[str, dict[str, dict[str, str]]],
    metric: str,
    title: str,
    subtitle: str,
    np,
) -> None:
    x = np.arange(len(CONDITION_ORDER))
    width = 0.18
    offsets = np.linspace(-1.5 * width, 1.5 * width, len(ALGORITHM_ORDER))

    for offset, algorithm in zip(offsets, ALGORITHM_ORDER):
        values = [_float(summaries[condition][algorithm], metric) for condition in CONDITION_ORDER]
        ax.bar(x + offset, values, width, color=ALGORITHM_COLORS[algorithm], alpha=0.86)

    ax.set_title(title)
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="#52616b")
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER], rotation=12)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)


def _objective_lift_bars(
    ax,
    summaries: dict[str, dict[str, dict[str, str]]],
    np,
) -> None:
    algorithms = ["greedy_weight", "greedy_wdr"]
    conditions = ["hard_binary", "soft_interference", "higher_order"]
    x = np.arange(len(conditions))
    width = 0.28

    for offset, algorithm in zip([-width / 2, width / 2], algorithms):
        values = [
            _float(summaries[condition][algorithm], "objective")
            - _float(summaries[condition]["mask_matrix"], "objective")
            for condition in conditions
        ]
        ax.bar(
            x + offset,
            values,
            width,
            color=ALGORITHM_COLORS[algorithm],
            alpha=0.86,
            label=ALGORITHM_LABELS[algorithm],
        )
        for idx, value in enumerate(values):
            y_offset = 0.75 if value >= 0 else -0.75
            va = "bottom" if value >= 0 else "top"
            ax.text(x[idx] + offset, value + y_offset, f"{value:.1f}", ha="center", va=va, fontsize=9)

    ax.axhline(0, color="#2f3437", linewidth=0.9)
    ax.set_title("Objective Lift vs Mask Matrix")
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions], rotation=12)
    ax.set_ylabel("Objective difference")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)


def _rounded_box(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    facecolor: str,
    edgecolor: str,
    linewidth: float,
    alpha: float = 1.0,
) -> None:
    import matplotlib.patches as patches

    box = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.018",
        linewidth=linewidth,
        facecolor=facecolor,
        edgecolor=edgecolor,
        alpha=alpha,
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9.2, color="#1f2933")


def _plot_mathematical_principle_set(out_dir: Path, prefix: str, plt) -> list[Path]:
    return [
        _plot_math_common_substrate(out_dir, prefix, plt),
        _plot_math_operator_comparison(out_dir, prefix, plt),
        _plot_math_constraint_geometry(out_dir, prefix, plt),
    ]


def _plot_math_common_substrate(out_dir: Path, prefix: str, plt) -> Path:
    path = out_dir / f"{prefix}_math_common_substrate.png"
    fig, ax = plt.subplots(figsize=(15.8, 9.2))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.5,
        0.965,
        "Candidate Actions, Feasibility Representations, and Selection Rules",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
    )

    _rounded_box(
        ax,
        0.19,
        0.79,
        0.62,
        0.13,
        "Candidate-action universe\nV = {PUCCH, PUSCH-SU, PUSCH-MU2 actions}\nweights w, decision vector x in {0,1}^|V|",
        "#f6f8fa",
        "#c7d0d9",
        1.4,
    )
    _rounded_box(
        ax,
        0.28,
        0.64,
        0.44,
        0.10,
        "Evaluated objective\nmaximize   w^T x   minus optional interference penalties",
        "#fdf8ef",
        "#d9822b",
        1.8,
    )
    ax.annotate("", xy=(0.50, 0.74), xytext=(0.50, 0.79), arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#52616b"})

    lanes = [
        (
            "first_fit",
            "First Fit",
            "score: fixed order pi(v)\naccept if no conflict with S",
            "ordered feasibility scan\nuses hard-conflict adjacency",
        ),
        (
            "greedy_weight",
            "Weight Greedy",
            "score: w_v\nremove selected vertex and neighbors",
            "principle: reward-first MWIS heuristic\nmyopic about opportunity cost",
        ),
        (
            "mask_matrix",
            "Mask Matrix",
            "object: incidence B=[M_user,M_prb]\nactive <- active AND NOT(B B_v > 0)",
            "principle: hard resource feasibility\nas dense matrix masks",
        ),
        (
            "greedy_wdr",
            "Conflict Graph (WDR)",
            "object: adjacency/pressure A,P\nscore: w_v / (1 + sum_u P_vu)",
            "reward divided by active pressure\nno general approximation guarantee",
        ),
    ]
    x_positions = [0.045, 0.285, 0.535, 0.765]
    for algorithm, title, equation, principle in lanes:
        x = x_positions.pop(0)
        color = ALGORITHM_COLORS[algorithm]
        highlight = algorithm == "greedy_wdr"
        edge = color if highlight else "#c7d0d9"
        lw = 2.5 if highlight else 1.2
        _rounded_box(ax, x, 0.39, 0.19, 0.16, f"{title}\n\n{equation}", "#fdf8ef" if highlight else "#f6f8fa", edge, lw)
        _rounded_box(ax, x, 0.18, 0.19, 0.15, principle, "#fffaf3" if highlight else "#f6f8fa", edge, lw)
        ax.annotate("", xy=(x + 0.095, 0.55), xytext=(0.50, 0.64), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": color, "alpha": 0.65})
        ax.annotate("", xy=(x + 0.095, 0.33), xytext=(x + 0.095, 0.39), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#52616b"})

    ax.text(
        0.5,
        0.055,
        "Hard mode: all methods use the same feasible set. Soft modes: Mask Matrix retains stricter PRB exclusion; WDR uses pair pressure.",
        ha="center",
        fontsize=10,
        color="#52616b",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_math_operator_comparison(out_dir: Path, prefix: str, plt) -> Path:
    path = out_dir / f"{prefix}_math_operator_comparison.png"
    fig, ax = plt.subplots(figsize=(16.2, 7.6))
    ax.set_axis_off()
    ax.text(
        0.5,
        0.95,
        "Mathematical Operators: Score Function and Elimination Rule",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
    )

    columns = ["Scheme", "Mathematical object", "Selection score", "Elimination / feasibility", "Information used"]
    rows = [
        [
            "First Fit",
            "ordered list pi(V)",
            "s(v) = -rank_pi(v)",
            "accept v if A[v,S] = 0",
            "ordering + pair feasibility",
        ],
        [
            "Weight Greedy",
            "graph adjacency A",
            "s(v) = w_v",
            "active <- active \\ {v union N_A(v)}",
            "reward, hard conflicts",
        ],
        [
            "Mask Matrix",
            "incidence B=[M_user,M_prb]",
            "s(v) = w_v",
            "active <- active AND NOT(B B_v > 0)",
            "reward, hard user/PRB masks",
        ],
        [
            "Conflict Graph (WDR)",
            "adjacency/pressure A,P",
            "s(v)=w_v/(1+sum_{u in active} P_vu)",
            "active <- active \\ {v union N_A(v)}",
            "reward + topology + pressure",
        ],
    ]
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    table.scale(1.0, 2.15)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        if row == 0:
            cell.set_facecolor("#eef3f8")
            cell.set_text_props(weight="bold", color="#1f2933")
        elif row == 4:
            cell.set_facecolor("#fff3e4")
            cell.set_edgecolor("#d9822b")
            cell.set_linewidth(1.6)
            if col == 0:
                cell.set_text_props(weight="bold", color="#a05a05")
        else:
            cell.set_facecolor("#fbfcfd")

    ax.text(
        0.5,
        0.065,
        "All methods scan or update feasible candidates. Higher-order penalties are evaluated after selection; none uses their marginal cost.",
        ha="center",
        fontsize=10,
        color="#52616b",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _plot_math_constraint_geometry(out_dir: Path, prefix: str, plt) -> Path:
    path = out_dir / f"{prefix}_math_constraint_geometry.png"
    fig, ax = plt.subplots(figsize=(16.0, 8.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.text(
        0.5,
        0.965,
        "Constraint Geometry: Incidence Masks vs Conflict-Graph Independent Set",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
    )

    _rounded_box(
        ax,
        0.33,
        0.80,
        0.34,
        0.10,
        "Common feasible-choice geometry\nx in {0,1}^n, choose a subset of candidate actions",
        "#f6f8fa",
        "#c7d0d9",
        1.4,
    )

    _rounded_box(
        ax,
        0.06,
        0.55,
        0.25,
        0.17,
        "Resource-incidence constraints\nMask Matrix\n\nM_user^T x <= 1\nM_prb^T x <= 1\n\nhard exclusion is natural",
        "#eaf4fb",
        ALGORITHM_COLORS["mask_matrix"],
        1.8,
    )
    _rounded_box(
        ax,
        0.37,
        0.52,
        0.26,
        0.23,
        "Conflict-graph constraints\nGraph Greedy / WDR\n\nx_i + x_j <= 1  for A_ij=1\nobjective may include soft pressure P\n\nhard edges + priced interference",
        "#fff3e4",
        ALGORITHM_COLORS["greedy_wdr"],
        2.4,
    )
    _rounded_box(
        ax,
        0.70,
        0.55,
        0.24,
        0.17,
        "Traversal heuristics\nFirst Fit / Weight Greedy\n\nchoose a path through feasible subsets\nbased on order or weight",
        "#eef7f0",
        ALGORITHM_COLORS["greedy_weight"],
        1.6,
    )

    ax.annotate("", xy=(0.185, 0.72), xytext=(0.50, 0.80), arrowprops={"arrowstyle": "->", "lw": 1.2, "color": ALGORITHM_COLORS["mask_matrix"]})
    ax.annotate("", xy=(0.50, 0.75), xytext=(0.50, 0.80), arrowprops={"arrowstyle": "->", "lw": 1.2, "color": ALGORITHM_COLORS["greedy_wdr"]})
    ax.annotate("", xy=(0.82, 0.72), xytext=(0.50, 0.80), arrowprops={"arrowstyle": "->", "lw": 1.2, "color": ALGORITHM_COLORS["greedy_weight"]})

    _rounded_box(
        ax,
        0.13,
        0.25,
        0.72,
        0.14,
        "Binary feasibility in hard mode\nResource-incidence constraints and pairwise conflicts encode the same feasible subsets; their continuous relaxations can differ.\nWDR changes the selection score using active conflict pressure; graph representation alone does not establish better performance.",
        "#f6f8fa",
        "#d0d7de",
        1.3,
    )
    ax.text(
        0.5,
        0.09,
        "Soft modes relax PRB exclusivity in the graph while Mask Matrix keeps it. The resulting objective comparison also reflects different feasible sets.",
        ha="center",
        fontsize=10,
        color="#52616b",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _rows_by_algorithm(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return {row["algorithm"]: row for row in rows}


def _distributed_budgets(rows: list[dict[str, str]]) -> list[float]:
    return sorted({float(row["budget_bytes"]) for row in rows})


def _rows_by_scheme_budget(rows: list[dict[str, str]]) -> dict[tuple[str, float], dict[str, str]]:
    return {(row["scheme"], float(row["budget_bytes"])): row for row in rows}


def _float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "0")
    return float(value) if value not in {"", "nan", "NaN"} else 0.0
