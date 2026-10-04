# Requirement and result coverage

This is the scope index for the complete project baseline. Reorganizing the public presentation must preserve its research questions, implementations, analyses, experiments, negative findings, and proposed extensions. **Included does not mean implemented or validated**: each item below has an explicit evidence status. Original private working notes remain outside this repository.

## Problem, model and methods

| Requirement or analytical result | Status and qualification | Public entry |
|---|---|---|
| Multi-user PUCCH/PUSCH resource scheduling | Implemented as a finite synthetic single-cell action-selection problem | [Problem](../docs/01_problem.md) |
| Joint SU, MU2 and control candidates; contiguous PRBs | Implemented candidate generation, correlations, pairing shortlist and reward/rate definitions; no full physical-layer simulator | [Formulation](../docs/02_formulation.md), [data](../data/README.md) |
| Graph independent-set interpretation and resource-incidence formulation | Hard model is weighted set packing / MWIS; binary equivalence proved, LP-relaxation difference illustrated | [Formulation](../docs/02_formulation.md#strict-exclusion-weighted-set-packing-and-mwis) |
| First Fit, Weight Greedy, Mask Matrix, WDR | All four implementations retained; ordering, tie handling, feasibility and selection information documented | [Methods](../docs/03_methods.md) |
| Exact MWIS reference | Implemented for tiny hard instances with candidate guard and numerical tolerance | [Methods](../docs/03_methods.md#exact-reference-and-computational-cost) |
| Relation to NVIDIA Aerial / cuMAC and matrixized heuristics | Official-source context checked; project's custom Mask baseline is not a vendor reproduction | [Representation comparison](../docs/07_representation_and_method_comparison.md) |
| Hard, soft-pair and higher-order reuse models | Implemented scoring conditions; aggregate penalty is evaluated but not optimized by current selection rules | [Formulation](../docs/02_formulation.md#relaxed-overlap-separate-hard-constraints-from-costs) |
| Independent, maximal and maximum-weight sets; non-matroid feasible family | Definitions, counterexample and scope retained | [Formulation](../docs/02_formulation.md), [methods](../docs/03_methods.md#a-concrete-success-and-a-counterexample) |
| WDR success and failure cases | Both explicit star examples retained and executed; no universal WDR superiority asserted | [Methods](../docs/03_methods.md#a-concrete-success-and-a-counterexample), [checks](mathematical_checks.md) |
| Strict Weight Greedy's standard $1/b$ bound | Charging argument retained with nonnegative weights and resource-set assumptions; not a new theorem or WDR guarantee | [Methods](../docs/03_methods.md#a-standard-bound-for-the-strict-reward-greedy-baseline) |
| Diminishing returns / nonmonotonicity | Direct derivation for nonnegative pair and convex occupancy penalties; separate from constrained algorithm guarantees | [Formulation](../docs/02_formulation.md#a-property-of-the-score-diminishing-marginal-returns) |
| Soft-information approximation and $2\varepsilon+\delta$ bound | Complete conditional derivation retained; current distributed algorithm has no certified $\delta$ | [Extensions](../docs/06_extensions_and_research_directions.md), [checks](mathematical_checks.md) |

## Computation and extensions

| Requirement or result | Status and qualification | Public entry |
|---|---|---|
| Resource utilization, throughput, objective, fairness, MU2 and feasibility | All raw fields retained, with units/definitions and comparative figures | [Main results](README.md), [evaluation](../docs/04_evaluation.md) |
| Algorithm complexity | Bounds follow current data structures and loops; no runtime-curve fit is substituted for asymptotic analysis | [Computational structure](../docs/05_computational_structure.md) |
| Algorithm convergence time | CPU timings plus finite termination analysis; no convergence-to-optimum claim | [Computation](computation.md) |
| GPU / CPU affinity | CPU runtime measured; six direct count views and scalar/vector/matrix profile retained; GPU proxy is assigned and uncalibrated | [Computation](computation.md), [definitions](../docs/05_computational_structure.md) |
| Full versus incremental graph construction | All three conditions reproduced; quality/profile equality checked; hard-condition timing slowdown retained | [All-condition cache results](computation.md#full-and-cached-construction-under-every-condition) |
| Candidate lifetime, active-set updates and slot-to-slot cache reuse | Distinct mechanisms documented, including cache invalidation assumptions | [Extensions](../docs/06_extensions_and_research_directions.md) |
| Multi-cell block relations, pricing and boundary export | Implemented synthetic four-scheme study, including precise message objects and objective mismatches | [Extensions](../docs/06_extensions_and_research_directions.md) |
| Full byte-budget, message, boundary-size and latency comparisons | All five budgets and four schemes retained and plotted; bytes/hop latency are modeled | [Coordination](coordination.md) |
| Seven comparison groups; original eight domain and eleven mixed dimensions | Preserved as evidence-specific capability and outcome comparisons; original assigned scores also retained historically | [Representation comparison](../docs/07_representation_and_method_comparison.md), [historical results](baseline/README.md) |
| Spectral, interval-structure, hypergraph/MU3+, temporal-causal and learned-solver directions | All original directions retained with actual implementation status and needed validation; no spectral/GNN/causal solver is claimed | [Research directions](../docs/06_extensions_and_research_directions.md) |
| Three focused mathematical questions | Local structure for WDR, objective-aligned marginal selection, and weighted information loss are retained as open questions | [Focused questions](../docs/06_extensions_and_research_directions.md#three-focused-mathematical-questions) |
| Python, local synthetic inputs, laptop-sized runnable examples | Retained, with requirements, CLI, five single-cell preset definitions and one distributed preset | [Reproduction guide](../experiments/README.md), [data](../data/README.md) |

## Every historical experiment family

| Earlier family | Current reproducible counterpart | Preserved historical evidence |
|---|---|---|
| Toy hard exact; duplicate `toy-hard_binary` alias | Core toy and computation toy hard | All original raw/summary/profile/comprehensive tables and three toy figures |
| Toy hard, reuse 0.8, incremental, exact | Computation toy reuse/incremental | Original four tables |
| Default-A hard | Computation Default-A with the four retained heuristics | Original raw/summary/profile and three figures, including `wdr_local_search` |
| Default-C hard; duplicate unsuffixed alias | Core hard and computation hard | Both earlier packaging variants retained or exact-content deduplicated |
| Default-C three conditions × no reuse/full, reuse/full, reuse/incremental | All nine computation configurations; core report retains its six main single-cell runs including toy | All original raw/summary/profile/comprehensive tables |
| Seven-cell distributed, four schemes × five budgets | Core distributed study with all 960 observations | Both original tables and both original coordination figures |
| Multidimensional / qualitative score tables | Current outcome figures and capability matrix; no new blended ranking | Both original score tables and their original figures, labeled as assigned/mixed evidence |

The core seven-run suite contains 4,010 result rows. The separate twelve-configuration computation suite contains 17,580 CPU rows and 5,860 profile rows. Some configurations repeat between suites; these counts do not represent that many independent wireless instances. `default-b` and `stretch` remain supported presets with no recorded baseline-output family; they are not described as completed experiments.

The earlier `wdr_local_search` output is the one explicit implementation-provenance gap: it exists in Default-A historical tables, but its definition and code are absent from the supplied source snapshot, which has no Git history. Its results are preserved and cannot be represented as freshly reproduced. Restoring that method requires an earlier source version.

## All original figures and tables remain traceable

The [82-entry artifact index](baseline/artifact_index.md) covers **59 original CSVs and 23 original PNGs**. Six identical-content aliases share files, leaving **76 unique preserved artifacts**. Hashes, row counts, schemas and algorithm identities are checked against the [artifact manifest](baseline/artifact_manifest.json).

| Original presentation theme | Current reading / visual counterpart |
|---|---|
| Common mathematical substrate, operators and constraint geometry | Formulation, methods and representation comparison; binary-equivalence proof and relaxation example |
| Problem-to-method map, principle ladder, capability heatmap and advantage radar | Capability/reason matrix and seven-dimension comparison; original illustrations remain in the artifact index |
| Multidimensional heatmap and Pareto chart | [Scheduling outcomes](figures/scheduling_dimensions.png), [quality/CPU tradeoff](figures/quality_cost_tradeoff.png), and separately labeled computation profile |
| Three-condition quality and reuse/penalty tradeoff | [Main report](README.md), full objective decomposition, condition and outcome figures |
| Compute shape and update scalability | [Computation report](computation.md), profile/CPU, direct-count and all-condition cache figures |
| Distributed quality, boundary, communication and latency | [Coordination report](coordination.md), full budget-response and boundary figures |
| Toy, Default-A and Default-C summary / slot examples | Full computation tables, configured-size CPU plot, [seeded toy matrix](figures/toy_slot0_conflict_matrix.png) and [schedule](figures/toy_slot0_greedy_wdr_schedule.png); all earlier size-specific images remain preserved |

## Review and verification

```bash
python -m unittest discover -s tests -v
python experiments/verify_results.py
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/verify_baseline.py
python experiments/verify_mathematical_examples.py
```

These checks distinguish executable correctness, recorded evidence consistency, faithful preservation, and finite mathematical illustrations. General proofs remain in the documents; simulations do not replace them. Original aspirations for novelty, GPU speed, throughput gains and coordination convergence are retained as questions, with claims limited to what the supplied implementation and observations establish.
