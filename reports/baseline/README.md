# Earlier baseline results

This directory contains **59 table entries and 23 figure entries** from earlier experiments. Byte-identical outputs share a file, leaving 76 distinct files. The [index](artifact_index.md) lists the runs and figures; the [manifest](artifact_manifest.json) records filenames, hashes, table schemas, row counts, and interpretation notes.

For the current four-heuristic comparison, start with the [main report](../README.md), [computation report](../computation.md), or [coordination report](../coordination.md). The files here document earlier model versions. Their execution environment and exact code revision were not recorded, so their timing measurements should be read separately from the current runs.

## How to interpret the historical files

| Result family | What it contains | Interpretation |
|---|---|---|
| Raw and summary scheduling tables | Recorded synthetic objectives, throughput, utilization, fairness, MU2 selection, feasibility and solver times | Earlier environment and exact execution revision were not recorded. Timing must not be combined with new executions. |
| Compute profiles and comprehensive tables | Scalar/vector/matrix operation estimates, shares, assigned affinity proxy, joined quality/cost fields | No GPU implementation, GPU time, hardware instruction counter, or calibrated CPU-affinity score was measured. Older schemas omit the later direct counters. |
| Three conditions and full/incremental construction | Hard, pairwise, aggregate scoring and temporal candidate reuse | Caching saves relation recomputation but retains dense traversal. Higher-order costs are evaluated after selection. |
| Distributed tables and figures | Four schemes across five byte budgets, boundary size and latency model | Centralized WDR is a heuristic reference. Communication is modeled; selection and evaluation objectives are not fully aligned. |
| Mathematical diagrams and problem maps | Conceptual comparisons of representations and operators | Use the [representation analysis](../../docs/07_representation_and_method_comparison.md) for precise qualifications. A graph and a matrix are representations, not competing levels of mathematical sophistication. |
| `qualitative_domain_fit_scores.csv` and related figures | Manually assigned capability scores | These are design judgments with no calibration or validation. For example, an assigned high higher-order score does not show that WDR optimizes the aggregate term. The current documentation uses an explicit capability/reason matrix. |
| `multidim_scores.csv`, heatmap and advantage radar | Normalized measured/proxy fields mixed with assigned design scores | `overall_score` is an illustrative weighted composite, not an empirical superiority result. Normalization and weights determine its ranking. |
| Pareto illustration | Mean objective versus an affinity proxy; assigned topology score versus a normalized relaxed-condition score | Neither panel measures GPU speed or establishes a runtime/objective Pareto frontier. |
| Slot-zero conflict and schedule plots | One instance of the candidate-action graph and selected intervals | An illustration cannot establish general feasibility or performance; use row checks and tests. |

## A retired comparison variant

The **Default-A** tables and plots include the retired `wdr_local_search` variant. It starts from WDR and tries improving remove-one/add-two replacements within a capped shortlist of initially unselected candidates. It optimizes the earlier hard-model additive reward, rather than the later penalized objective. Its recorded mean objective is 39.225799, compared with 39.038254 for WDR.

The current suite compares First Fit, Weight Greedy, Mask Matrix, and WDR. It does not rerun the retired variant; the Default-A files record its earlier results.

Unsuffixed `toy` / `default-c` and explicit `*-hard_binary` artifacts sometimes describe the same configuration but have different timestamps/timings or schemas. These outputs are listed separately. Some older figures use broader labels than the evidence supports; the table above gives the limits of each result family.

## Figure and table versions

The filenames do not always identify the run behind a figure:

- `default-a_summary.png` does **not** match `default-a_summary.csv`: its WDR objective bar is near 60, while the table reports 39.038254. The generating run for that image is unrecorded. Use the CSV for the numerical Default-A comparison; treat the image as a separate earlier result.
- `default-c_condition_quality.png` and `default-c_reuse_penalty_tradeoff.png` match the **reuse-probability 0.8** tables. For example, their pairwise WDR objective is 95.722443, versus 94.824500 in the no-reuse table.
- `default-c_multidim_scores.csv`, the multidimensional heatmap, radar, and Pareto illustration also use the reuse-0.8 runs. Their normalized scores and averages across conditions should not be substituted for a single condition's objective. The Pareto illustration has no runtime axis.

The raw/summary table pairs agree numerically. The figure/table mismatch above concerns the older Default-A image, not its accompanying raw and summary data.

## Integrity check

```bash
python experiments/verify_baseline.py
```

The verifier checks file hashes, table row counts and schemas, and duplicate mappings against the 82-entry manifest. These checks establish file integrity; they do not independently validate the earlier scientific conclusions.
