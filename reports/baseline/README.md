# Earlier baseline results

This collection preserves **all 59 CSV tables and 23 figures** supplied with the earlier project baseline. The [artifact index](artifact_index.md) maps every original result to a preserved file; byte-identical results may share one file. The [manifest](artifact_manifest.json) records original names, hashes, table schemas, row counts, and interpretation notes. This is a curated collection of generated research outputs, not the original workspace or its private working documents.

Current, reproducible comparisons are in the [main report](../README.md), [computation report](../computation.md), and [coordination report](../coordination.md). Earlier numbers are retained here so that restructuring does not erase prior results. They are **historical evidence**, not a claim that the current code can reproduce every earlier version.

## How to interpret the historical files

| Result family | Preserved meaning | Qualification |
|---|---|---|
| Raw and summary scheduling tables | Recorded synthetic objectives, throughput, utilization, fairness, MU2 selection, feasibility and solver times | Earlier environment and exact execution revision were not recorded. Timing must not be combined with new executions. |
| Compute profiles and comprehensive tables | Scalar/vector/matrix operation estimates, shares, assigned affinity proxy, joined quality/cost fields | No GPU implementation, GPU time, hardware instruction counter, or calibrated CPU-affinity score was measured. Older schemas omit the later direct counters. |
| Three conditions and full/incremental construction | Hard, pairwise, aggregate scoring and temporal candidate reuse | Caching saves relation recomputation but retains dense traversal. Higher-order costs are evaluated after selection. |
| Distributed tables and figures | Four schemes across five byte budgets, boundary size and latency model | Centralized WDR is a heuristic reference. Communication is modeled; selection and evaluation objectives are not fully aligned. |
| Mathematical diagrams and problem maps | The original explanatory comparison of representations and operators | Use the [revised comparison](../../docs/07_representation_and_method_comparison.md) for precise qualifications. A graph and a matrix are representations, not competing levels of mathematical sophistication. |
| `qualitative_domain_fit_scores.csv` and related figures | Original manually assigned capability scores | These are design judgments with no calibration or validation. For example, an assigned high higher-order score does not show that WDR optimizes the aggregate term. The current documentation uses an explicit capability/reason matrix. |
| `multidim_scores.csv`, heatmap and advantage radar | Original normalized measured/proxy fields mixed with assigned design scores | `overall_score` is an illustrative weighted composite, not an empirical superiority result. Normalization and weights determine its ranking. |
| Pareto illustration | Earlier runtime/objective tradeoff for the selected cases | Its affinity encoding is a proxy, and its frontier is conditional on those runs. It is not a universal algorithm ranking. |
| Slot-zero conflict and schedule plots | One instance of the candidate-action graph and selected intervals | An illustration cannot establish general feasibility or performance; use row checks and tests. |

## A version difference that cannot be silently repaired

The earlier **Default-A** raw, summary, compute-profile and related plots include `wdr_local_search`. Its summary objective is 39.225799, compared with 39.038254 for WDR, on that earlier snapshot. **No implementation of `wdr_local_search` is present in the supplied source files.** Current Default-A experiments therefore run the four available heuristics, including Mask Matrix, and cannot be called a reproduction of that historical method. Its earlier results remain available in this collection. Recovering its code and exact algorithm definition would require an additional source version; inventing one would change the original project.

Unsuffixed `toy` / `default-c` and explicit `*-hard_binary` artifacts sometimes describe the same configuration but have different timestamps/timings or schemas. The index preserves those distinctions rather than averaging them away. Original claim wording in a historical figure should be read under the qualifications above; it is retained for auditability, not endorsed as a current conclusion.

## Integrity check

```bash
python experiments/verify_baseline.py
```

The verifier checks all public artifact hashes, table row counts and schemas, duplicate mappings, and completeness against the recorded 82-entry snapshot. It confirms faithful preservation of the supplied outputs, not the scientific correctness of the old claims or the provenance of an unrecorded execution.
