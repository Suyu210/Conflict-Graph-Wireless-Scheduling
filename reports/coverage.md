# Study index

The study starts with a finite set of wireless transmission choices and asks how resource conflicts, interference costs, and limited information affect scheduling. This index connects the model, algorithms, experiments, and open questions. Each entry states whether the result is implemented, derived, measured, or still proposed.

## Problem, model and methods

| Topic | Result and scope | Where to read |
|---|---|---|
| Multi-user PUCCH/PUSCH resource scheduling | Implemented as a finite synthetic single-cell action-selection problem | [Problem](../docs/01_problem.md) |
| Joint SU, MU2 and control candidates; contiguous PRBs | Implemented candidate generation, correlations, pairing shortlist and reward/rate definitions; no full physical-layer simulator | [Formulation](../docs/02_formulation.md), [data](../data/README.md) |
| Graph independent-set interpretation and resource-incidence formulation | Hard model is weighted set packing / MWIS; binary equivalence proved, LP-relaxation difference illustrated | [Formulation](../docs/02_formulation.md#strict-exclusion-weighted-set-packing-and-mwis) |
| First Fit, Weight Greedy, Mask Matrix, WDR | Four implemented heuristics; ordering, tie handling, feasibility and selection information documented | [Methods](../docs/03_methods.md) |
| Exact MWIS reference | Implemented for tiny hard instances with candidate guard and numerical tolerance | [Methods](../docs/03_methods.md#exact-reference-and-computational-cost) |
| Relation to NVIDIA Aerial / cuMAC and matrixized heuristics | Vendor documentation provides context; project's custom Mask baseline is not a vendor reproduction | [Representation comparison](../docs/07_representation_and_method_comparison.md) |
| Hard, soft-pair and higher-order reuse models | Implemented scoring conditions; aggregate penalty is evaluated but not optimized by current selection rules | [Formulation](../docs/02_formulation.md#relaxed-overlap-separate-hard-constraints-from-costs) |
| Independent, maximal and maximum-weight sets; non-matroid feasible family | Definitions and a concrete counterexample | [Formulation](../docs/02_formulation.md), [methods](../docs/03_methods.md#a-concrete-success-and-a-counterexample) |
| WDR success and failure cases | Two executable star examples; no universal WDR superiority asserted | [Methods](../docs/03_methods.md#a-concrete-success-and-a-counterexample), [checks](mathematical_checks.md) |
| Strict Weight Greedy's standard $`1/b`$ bound | Charging argument under nonnegative weights and resource-set assumptions; not a new theorem or WDR guarantee | [Methods](../docs/03_methods.md#a-standard-bound-for-the-strict-reward-greedy-baseline) |
| Diminishing returns / nonmonotonicity | Direct derivation for nonnegative pair and convex occupancy penalties; separate from constrained algorithm guarantees | [Formulation](../docs/02_formulation.md#a-property-of-the-score-diminishing-marginal-returns) |
| Soft-information approximation and $`2\varepsilon+\delta`$ bound | Conditional error bound; current distributed algorithm has no certified $`\delta`$ | [Extensions](../docs/06_extensions_and_research_directions.md), [checks](mathematical_checks.md) |

## Computation and extensions

| Topic | Result and scope | Where to read |
|---|---|---|
| Resource utilization, throughput, objective, fairness, MU2 and feasibility | Per-instance observations with units/definitions and comparative figures | [Main results](README.md), [evaluation](../docs/04_evaluation.md) |
| Algorithm complexity | Bounds follow current data structures and loops; no runtime-curve fit is substituted for asymptotic analysis | [Computational structure](../docs/05_computational_structure.md) |
| Algorithm convergence time | CPU timings plus finite termination analysis; no convergence-to-optimum claim | [Computation](computation.md) |
| GPU / CPU affinity | CPU runtime measured; six direct count views and a scalar/vector/matrix profile; GPU proxy is assigned and uncalibrated | [Computation](computation.md), [definitions](../docs/05_computational_structure.md) |
| Full versus incremental graph construction | Three-condition comparison; equal quality/profiles and a measured hard-condition slowdown | [All-condition cache results](computation.md#full-and-cached-construction-under-every-condition) |
| Candidate lifetime, active-set updates and slot-to-slot cache reuse | Distinct mechanisms documented, including cache invalidation assumptions | [Extensions](../docs/06_extensions_and_research_directions.md) |
| Multi-cell block relations, pricing and boundary export | Implemented synthetic four-scheme study, including precise message objects and objective mismatches | [Extensions](../docs/06_extensions_and_research_directions.md) |
| Full byte-budget, message, boundary-size and latency comparisons | Five budgets and four schemes; bytes/hop latency are modeled | [Coordination](coordination.md) |
| Seven comparison groups; eight domain and eleven mixed dimensions | Capability and outcome comparisons with explicit assumptions; earlier assigned scores appear in the historical results | [Representation comparison](../docs/07_representation_and_method_comparison.md), [historical results](baseline/README.md) |
| Spectral, interval-structure, hypergraph/MU3+, temporal-causal and learned-solver directions | Proposed extensions with implementation status and validation needs; no spectral/GNN/causal solver is claimed | [Research directions](../docs/06_extensions_and_research_directions.md) |
| Three focused mathematical questions | Local structure for WDR, objective-aligned marginal selection, and weighted information loss remain open questions | [Focused questions](../docs/06_extensions_and_research_directions.md#three-focused-mathematical-questions) |
| Python, local synthetic inputs, laptop-sized runnable examples | Requirements, CLI, five single-cell presets, and one distributed preset | [Reproduction guide](../experiments/README.md), [data](../data/README.md) |

## Experiment families

| Experiment family | Current runs | Earlier results |
|---|---|---|
| Toy hard exact; duplicate `toy-hard_binary` alias | Core toy and computation toy hard | Raw, summary, profile and combined tables; three toy figures |
| Toy hard, reuse 0.8, incremental, exact | Computation toy reuse/incremental | Four tables |
| Default-A hard | Computation Default-A with four heuristics | Raw, summary and profile tables; three figures, including `wdr_local_search` |
| Default-C hard; duplicate unsuffixed alias | Core hard and computation hard | Both filename variants, with identical-content aliases |
| Default-C three conditions × no reuse/full, reuse/full, reuse/incremental | All nine computation configurations; six main single-cell runs in the core report, including toy | Raw, summary, profile and combined tables |
| Seven-cell distributed, four schemes × five budgets | Core distributed study with all 960 observations | Two tables and two coordination figures |
| Multidimensional / qualitative score tables | Current outcome figures and capability matrix; no new blended ranking | Two score tables and related figures, labeled as assigned/mixed evidence |

The core seven-run suite contains 4,010 result rows. The separate twelve-configuration computation suite contains 17,580 CPU rows and 5,860 profile rows. Some configurations repeat between suites; these counts do not represent that many independent wireless instances. `default-b` and `stretch` remain supported presets with no recorded baseline-output family; they are not described as completed experiments.

The earlier Default-A results include `wdr_local_search`, a retired improvement heuristic for the hard additive objective. The current suite compares four heuristics. See the [earlier model version](baseline/README.md#a-retired-comparison-variant) for the distinction.

## Tables and figures

The [earlier-results index](baseline/artifact_index.md) lists **59 CSV entries and 23 PNG entries**. Six identical-content aliases share files, leaving **76 distinct files**. The [manifest](baseline/artifact_manifest.json) records hashes, row counts, schemas, and algorithm identities.

| Topic | Reading and figures |
|---|---|
| Common mathematical substrate, operators and constraint geometry | Formulation, methods and representation comparison; binary-equivalence proof and relaxation example |
| Problem-to-method map, principle ladder, capability heatmap and advantage radar | Capability/reason matrix and seven-dimension comparison; earlier illustrations appear in the results index |
| Multidimensional heatmap and Pareto chart | [Scheduling outcomes](figures/scheduling_dimensions.png), [quality/CPU tradeoff](figures/quality_cost_tradeoff.png), and separately labeled computation profile |
| Three-condition quality and reuse/penalty tradeoff | [Main report](README.md), full objective decomposition, condition and outcome figures |
| Compute shape and update scalability | [Computation report](computation.md), profile/CPU, direct-count and all-condition cache figures |
| Distributed quality, boundary, communication and latency | [Coordination report](coordination.md), full budget-response and boundary figures |
| Toy, Default-A and Default-C summary / slot examples | Full computation tables, configured-size CPU plot, [seeded toy matrix](figures/toy_slot0_conflict_matrix.png) and [schedule](figures/toy_slot0_greedy_wdr_schedule.png); the earlier-results index also includes Default-A and Default-C images |

## Reproduce the checks

```bash
python -m unittest discover -s tests -v
python experiments/verify_results.py
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/verify_baseline.py
python experiments/verify_mathematical_examples.py
```

The checks cover model behavior, numerical consistency, file integrity, and finite mathematical examples. General proofs appear in the model and method documents. GPU speed, physical throughput gains, and convergence of the coordination process remain untested research questions.
