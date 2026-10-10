# Study index

The v1.0 model, functionality and evidence remain intact. The [complete research story](../docs/20_research_story.md) explains the subsequent additions as a connected argument; this index preserves the complete mapping to models, methods, data and results.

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
| Hard, soft-pair and higher-order reuse models | Implemented scoring conditions; original four heuristics do not optimize the aggregate penalty; the later boundary-conditioned scheduler evaluates it during optimization | [Formulation](../docs/02_formulation.md#relaxed-overlap-separate-hard-constraints-from-costs) |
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
| Three focused mathematical questions | WDR locality and weighted information loss remain research questions; objective-aligned marginal selection and joint improvement are implemented in the boundary-conditioned extension | [Focused questions](../docs/06_extensions_and_research_directions.md#three-focused-mathematical-questions) |
| Python, local synthetic inputs, laptop-sized runnable examples | Requirements, CLI, five single-cell presets, and one distributed preset | [Reproduction guide](../experiments/README.md), [data](../data/README.md) |

## Experiment families

| Experiment family | v1.0 public-baseline runs | Earlier results |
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

## Later research: local opportunity costs

The [locality study](locality/README.md) adds a path-model foundation for the next research question: exact messages, interval bounds, an expected decay proof for uniform weights, and an equal-weight counterexample. It contains 6,144 random paths and four deterministic controls, measured at eight radii. It does not change the scheduling baselines above or establish a learned-solver result.

The [resource-chain study](resource_chain/README.md) extends the mechanism to private-user alternatives, shared resources and aggregate penalties. It adds count-state sufficiency, a fixed-price decision counterexample, valid local envelopes and an explicit sufficient reset condition. Its 384 independent reward arrays produce 1,920 parameterized instances and 9,600 repeated-radius observations. Broad and near-equal rewards separate value uncertainty from root-sign certainty; general CGWS graphs and learned scheduling remain open.

The completed [local/global research synthesis](locality_synthesis.md) connects a robust joint-reset construction, same-model nonlocality, GNN information requirements and conditional scheduling loss. Its [message-geometry experiments](message_geometry/README.md) contain 5,184 windows, 6,144 sampled segments and 36 constructed records. The [complete-schedule study](adaptive_scheduling/README.md) contains 1,536 paired algorithm outcomes on 192 parameterized instances from 96 independent reward arrays. These counts retain their distinct sampling units.

## Reproduce the checks

```bash
python -m unittest discover -s tests -v
python experiments/verify_results.py
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/verify_baseline.py
python experiments/verify_mathematical_examples.py
```

The checks cover model behavior, numerical consistency, file integrity, and finite mathematical examples. General proofs appear in the model and method documents. GPU speed, physical throughput gains, and convergence of the coordination process remain untested research questions.


## Candidate-model algorithm extension

The [boundary-conditioned scheduler](../docs/11_boundary_conditioned_scheduling.md) uses the original candidate types, hard feasibility and full penalty objective. Its [matched experiments](boundary_scheduling/README.md) compare quality against CPU time, executed search work, accepted-update trajectories and logical boundary data. Local conditional bounds are distinct from the preceding chain study's global loss certificates. The extension is maintained separately from the original four-heuristic suite and the retired historical local-search variant.

The [guarded marginal rule](guarded_marginal/README.md) adds a fast objective-aware combination of WDR and true-marginal greedy. Its follow-up retains all 144 matched cases and 1,296 timing observations, checks the max-of-two quality identity and records throughput, fairness and complete-call cost.


## Boundary proposal portfolios and parallel acceptance

The [batch-search study](batch_scheduling/README.md) adds multiple boundary-conditioned proposals and compatible batch acceptance while retaining WDR, guarded marginal and the earlier local B&B solver. The [mathematical note](../docs/12_boundary_batch_search.md) proves additive gain for disjoint changes without cross factors, including the zero-net-load exception for shared resources. Tests include soft and aggregate counterexamples, exact full-objective comparisons, protocol lengths and execution-backend agreement. The experiments compare quality, scored entries/search nodes, logical bytes, coordination rounds and complete CPU time. Main wireless snapshots and independent-block controls remain separate.


## Budgeted proposal generation and compatible exchanges

The [budgeted-search comparison](adaptive_batch/README.md) preserves the preceding algorithms and 48 main snapshots, retains eight-block controls and adds separate sixteen-block cases. It evaluates an equivalent faster portfolio kernel, adaptive allocation and one-for-two batch exchanges with 3,906 calls. Measurements include quality, score-table entries, stage costs, protocol bytes and messages, dependent exchange waves, and actual return time under requested budgets. The [mathematical development](../docs/13_budgeted_boundary_search.md) proves a clique-based local gain bound, demonstrates proposal complementarity and bounds successful exchanges by cardinality growth. Tests include exhaustive local bound checks and deterministic protocol/clock checks; the evidence verifier checks saved trajectories and all original-versus-optimized fixed selections.


## Local refinement and interaction responsiveness

The [worker-local adaptive study](local_adaptive/README.md) keeps the original algorithms and all 54 previous snapshots. Its new module prepares each boundary once, preassigns a finite regional quota, and performs pilot and refinement inside one worker call. Compact replies retain the exact proposal pool used by existing packing after filtering and deduplication. The [mathematical account](../docs/14_worker_local_refinement.md) separates the two equivalence arguments from the changed allocation hypothesis.

The matched comparison includes cache-only central and uncompressed-local controls, independent objective and packet-length reconstruction, and three replays of seven methods. Interaction responsiveness is assessed through dependent exchange waves, complete-call percentiles, deadline return rates, internal progress timestamps, and a separate round-trip-delay sensitivity model. Fifteen additional tests cover equivalence, bounded work, per-round cache isolation, full objective acceptance, wire records, serial/thread agreement and controlled-clock behavior.


## Completed decisions under slower feedback

The [deadline-aware local study](deadline_local/README.md) keeps every earlier scheduler and snapshot. It adds explicit reservations for request/reply delay, acceptance, commit delivery and returning. The comparison evaluates complete-call deadline success together with retained objective gain, encoded bytes, dependent waves and executed proposal work. Both new stopping controls experience the same actual emulated delays.

The [MU compatibility study](mu_lease/README.md) evaluates finite-age group-conditioning certificates on 1,032 existing snapshot/MU2-group pairs. The mathematical result converts a channel-direction drift bound and spatial coupling margin into a certified lifetime. The drift rates are sensitivity inputs. The later completion and MU reuse study below connects these certificates to scheduling with expiring joint actions.

## Complete budgets and reusable MU groups

The [completion and MU reuse study](completion_mu/README.md) adds two independently controlled mechanisms. The completion scheduler admits region construction and boundary preparation before spending their cost, preserves a completed prefix of regions, and reserves return and caller-validation work. The MU wrapper restricts the original candidate model to authorized groups, batches necessary refreshes, and checks a fresh local receive combiner at actual use time.

The [mathematical account](../docs/17_completion_budgets_and_mu_leases.md) connects the full completion budget to a spatial compatibility lifetime. The matched experiment compares 3,240 baseline/completion calls and 6,912 MU calls. It records objective quality, complete-call deadline and joint-service success, completion tails, executed work, refresh and total traffic, cold/warm reuse, and the largest tested interaction delay meeting the service target. Static and faster-drift controls test when reuse helps and when renewal remains necessary.

## Reuse margin and the value of interaction

The [reuse-margin study](mu_slack/README.md) compares the unchanged refresh and lease policies with two additions: a separate MU return reserve that retains half the estimated reuse saving, and a value gate for later worker exchanges. The [mathematical account](../docs/18_reuse_slack_and_interaction_value.md) gives a conditional completion margin and distinguishes a historical gain prediction from an upper bound for the currently prepared regional family.

The matched design contains 972 fixed-work calls and 13,824 MU calls. It preserves snapshots, channel trajectories, work caps, the 25/50/100 ms deadlines, and the 0/2/5/10 ms RTT grid. Complete-return and joint quality service, tail times, total and refresh communication, skipped work, cold/warm behavior and drift controls make the two algorithm increments separately testable.

An additional equal-service analysis holds paired objective quality and completion requirements fixed, then finds the largest qualifying tested RTT for each method. Mean, median, P95 and P99 profiles are all retained, with their conjunction as the primary criterion. Encoded bytes also give the aggregate payload load at a fixed decision rate, connecting algorithm efficiency to interconnect bandwidth requirements.

## Exact local messages and serialized interconnects

The [bandwidth study](bandwidth/README.md) keeps the original scheduling objective, local proposal mechanism, MU validity contracts and earlier studies. Its [mathematical note](../docs/19_bandwidth_and_equal_service.md) connects lossless boundary statistics and proposal masks to an equal-service interconnect frontier.

The design adds four link rates to the same deadline, RTT, trajectory and work-cap settings. It separates compact encoding from bandwidth-aware admission, includes all cold calls and uses a shared serializer for each request, response and commit phase. The main frontier requires every paired objective, on-time fraction and all four completion summaries to meet the same reference. Fixed-work equivalence, actual wire payloads, transfer waits, original-objective reconstruction and certificate validity through completed use are checked separately.

## Integrated research narrative

The [research story after v1.0](../docs/20_research_story.md) adds a continuous account of the question, mathematical mechanisms, algorithm evolution and measured value. It links the existing evidence instead of replacing any study. The original four heuristics, tiny exact solver, three objective conditions, computation and coordination experiments, historical local-search results, all later schedulers and reproduction entry points remain covered above.
