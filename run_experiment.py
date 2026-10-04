from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from rrmbg.config import CONDITIONS, DISTRIBUTED_PRESETS, GRAPH_UPDATES, PRESETS
from rrmbg.compute_profile import summarize_profiles
from rrmbg.distributed import run_distributed_coordination_sweep, summarize_distributed_rows
from rrmbg.experiment import (
    build_comprehensive_comparison,
    run_compute_profiles,
    run_scenario,
    summarize_rows,
)
from rrmbg.reporting import (
    plot_comparison_figures,
    plot_demo_slot,
    plot_distributed_coordination_figures,
    plot_summary,
    write_csv,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run conflict-graph wireless scheduling experiments.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="toy")
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default=None)
    parser.add_argument("--graph-update", choices=sorted(GRAPH_UPDATES), default="full")
    parser.add_argument("--candidate-reuse", type=float, default=None)
    parser.add_argument("--out-dir", default="outputs", help="Directory for optional CSV/plot outputs.")
    parser.add_argument("--save", action="store_true", help="Save raw and summary CSV files.")
    parser.add_argument("--plot", action="store_true", help="Save a summary PNG plot.")
    parser.add_argument("--demo-slot", type=int, default=0, help="Slot index for demo visualizations.")
    parser.add_argument("--exact", action="store_true", help="Run exact MWIS for small hard_binary candidate sets only.")
    parser.add_argument("--exact-max", type=int, default=26, help="Maximum candidates allowed for exact MWIS.")
    parser.add_argument("--compute-profile", action="store_true", help="Estimate operation shapes (not hardware counters or GPU measurements).")
    parser.add_argument(
        "--distributed-coordination",
        action="store_true",
        help="Run multi-cell distributed coordination evaluation.",
    )
    parser.add_argument(
        "--distributed-preset",
        choices=sorted(DISTRIBUTED_PRESETS),
        default="distributed-c",
        help="Distributed coordination preset.",
    )
    parser.add_argument(
        "--distributed-figures",
        action="store_true",
        help="Generate distributed coordination figures from saved CSV outputs.",
    )
    parser.add_argument(
        "--comparison-figures",
        action="store_true",
        help="Generate Default-C comparison figures from saved CSV outputs.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Skip experiments and only generate comparison figures from saved CSV outputs.",
    )
    args = parser.parse_args(argv)
    if args.exact and args.condition not in {None, "hard_binary"}:
        parser.error("--exact supports only --condition hard_binary; penalized optima are not implemented")
    if args.candidate_reuse is not None and not 0.0 <= args.candidate_reuse <= 1.0:
        parser.error("--candidate-reuse must be between 0 and 1")
    if args.demo_slot < 0:
        parser.error("--demo-slot must be nonnegative")
    if args.exact_max < 0:
        parser.error("--exact-max must be nonnegative")
    return args


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    if args.distributed_figures:
        paths = plot_distributed_coordination_figures(out_dir, prefix=args.distributed_preset)
        print("Saved distributed coordination figures:")
        for path in paths:
            print(path)
        return

    if args.distributed_coordination:
        config = DISTRIBUTED_PRESETS[args.distributed_preset]
        rows = run_distributed_coordination_sweep(config)
        summary = summarize_distributed_rows(rows)
        print(f"Distributed preset: {config.name}")
        print(f"Rows: {len(rows)}")
        print()
        header = [
            "scheme",
            "budget_bytes",
            "objective",
            "gap_to_central",
            "bytes_per_slot",
            "latency_ms",
            "gain_over_local",
            "boundary_vertices",
            "boundary_edges",
        ]
        print(" | ".join(header))
        print(" | ".join("-" * len(col) for col in header))
        for row in summary:
            print(
                " | ".join(
                    [
                        str(row["scheme"]),
                        f"{float(row['budget_bytes']):.0f}",
                        f"{float(row['objective']):.3f}",
                        f"{float(row.get('quality_gap_to_centralized', 0.0)):.3f}",
                        f"{float(row.get('bytes_per_slot', 0.0)):.1f}",
                        f"{float(row.get('total_latency_ms', 0.0)):.3f}",
                        f"{float(row.get('objective_gain_over_local', 0.0)):.3f}",
                        f"{float(row.get('boundary_vertices', 0.0)):.1f}",
                        f"{float(row.get('boundary_edges', 0.0)):.1f}",
                    ]
                )
            )
        if args.save:
            write_csv(out_dir / f"{config.name}_distributed_raw.csv", rows)
            write_csv(out_dir / f"{config.name}_distributed_summary.csv", summary)
            paths = plot_distributed_coordination_figures(out_dir, prefix=config.name)
            print()
            print(f"Saved distributed CSV and figures to {out_dir}")
            for path in paths:
                print(path)
        return

    if args.figures_only:
        paths = plot_comparison_figures(out_dir)
        print("Saved comparison figures:")
        for path in paths:
            print(path)
        return

    config = PRESETS[args.preset]
    if args.condition is not None:
        config = replace(config, condition=args.condition, name=f"{config.name}-{args.condition}")
    if args.candidate_reuse is not None:
        suffix = f"{config.name}-reuse{args.candidate_reuse:g}"
        config = replace(config, candidate_reuse_probability=args.candidate_reuse, name=suffix)
    if args.graph_update != "full":
        config = replace(config, name=f"{config.name}-{args.graph_update}")
    rows = run_scenario(
        config,
        include_exact=args.exact,
        exact_max_candidates=args.exact_max,
        graph_update=args.graph_update,
    )
    summary = summarize_rows(rows)
    print(f"Preset: {config.name}")
    print(f"Rows: {len(rows)}")
    print()
    header = [
        "algorithm",
        "objective",
        "throughput",
        "utilization",
        "spatial_reuse",
        "jain_fairness",
        "selected_mu2",
        "conflict_count",
        "soft_penalty",
        "higher_order_penalty",
        "runtime_ms",
        "graph_build_ms",
        "graph_pair_evals",
        "graph_pair_reused",
        "graph_vertices_reused",
    ]
    if any("exact_gap" in row for row in summary):
        header.append("exact_gap")
    print(" | ".join(header))
    print(" | ".join("-" * len(col) for col in header))
    for row in summary:
        values = [
            str(row["algorithm"]),
            f"{float(row['objective']):.3f}",
            f"{float(row['throughput']):.3f}",
            f"{float(row['utilization']):.3f}",
            f"{float(row.get('spatial_reuse', 0.0)):.3f}",
            f"{float(row['jain_fairness']):.3f}",
            f"{float(row['selected_mu2']):.3f}",
            f"{float(row['conflict_count']):.3f}",
            f"{float(row.get('soft_penalty', 0.0)):.3f}",
            f"{float(row.get('higher_order_penalty', 0.0)):.3f}",
            f"{float(row['runtime_ms']):.3f}",
            f"{float(row.get('graph_build_ms', 0.0)):.3f}",
            f"{float(row.get('graph_pair_evals', 0.0)):.1f}",
            f"{float(row.get('graph_pair_reused', 0.0)):.1f}",
            f"{float(row.get('graph_vertices_reused', 0.0)):.1f}",
        ]
        if "exact_gap" in row:
            values.append(f"{float(row['exact_gap']):.3f}")
        print(" | ".join(values))

    if args.save:
        write_csv(out_dir / f"{config.name}_raw.csv", rows)
        write_csv(out_dir / f"{config.name}_summary.csv", summary)
        print()
        print(f"Saved CSV outputs to {out_dir}")

    if args.plot:
        plot_path = out_dir / f"{config.name}_summary.png"
        plot_summary(plot_path, summary)
        print(f"Saved plot to {plot_path}")
        plot_demo_slot(out_dir, config, slot=args.demo_slot)
        print(f"Saved demo slot plots to {out_dir}")

    profile_summary = None
    if args.compute_profile:
        profiles = run_compute_profiles(
            config,
            include_exact=args.exact,
            exact_max_candidates=args.exact_max,
            graph_update=args.graph_update,
        )
        profile_summary = summarize_profiles(profiles)
        print()
        print("Estimated compute shape; counts are modeled, GPU affinity is an uncalibrated proxy")
        profile_header = [
            "algorithm",
            "scalar_ops",
            "vector_ops",
            "tensor_ops",
            "total_ops",
            "mac_ops",
            "matrix_element_ops",
            "reduction_ops",
            "mask_element_ops",
            "scalar_branch_ops",
            "sort_comparisons",
            "scalar_share",
            "vector_share",
            "tensor_share",
            "gpu_affinity",
        ]
        print(" | ".join(profile_header))
        print(" | ".join("-" * len(col) for col in profile_header))
        for row in profile_summary:
            print(
                " | ".join(
                    [
                        str(row["algorithm"]),
                        f"{float(row['scalar_ops']):.1f}",
                        f"{float(row['vector_ops']):.1f}",
                        f"{float(row['tensor_ops']):.1f}",
                        f"{float(row['total_ops']):.1f}",
                        f"{float(row.get('mac_ops', 0.0)):.1f}",
                        f"{float(row.get('matrix_element_ops', 0.0)):.1f}",
                        f"{float(row.get('reduction_ops', 0.0)):.1f}",
                        f"{float(row.get('mask_element_ops', 0.0)):.1f}",
                        f"{float(row.get('scalar_branch_ops', 0.0)):.1f}",
                        f"{float(row.get('sort_comparisons', 0.0)):.1f}",
                        f"{float(row['scalar_share']):.3f}",
                        f"{float(row['vector_share']):.3f}",
                        f"{float(row['tensor_share']):.3f}",
                        f"{float(row['gpu_affinity']):.3f}",
                    ]
                )
            )
        if args.save:
            write_csv(out_dir / f"{config.name}_compute_profile.csv", profile_summary)
            comprehensive = build_comprehensive_comparison(summary, profile_summary)
            write_csv(out_dir / f"{config.name}_comprehensive_comparison.csv", comprehensive)
            print(f"Saved compute profile to {out_dir}")

    if args.comparison_figures:
        paths = plot_comparison_figures(out_dir)
        print()
        print("Saved comparison figures:")
        for path in paths:
            print(path)


if __name__ == "__main__":
    main()
