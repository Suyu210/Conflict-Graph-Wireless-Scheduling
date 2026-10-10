# Results and interpretation

The [research story after v1.0](../docs/20_research_story.md) connects the full progression from local information to lower interconnect requirements. This page preserves the original scheduling results and links every subsequent matched study. For the current service comparison, start with [finite-bandwidth results](bandwidth/README.md); for the full original scope, use the [coverage index](coverage.md).

The original baseline experiments below were run on **2026-10-04 UTC** using the implementation in this repository. All inputs are synthetic. [Commands and environment](../experiments/README.md), [source/table fingerprints](../experiments/run_manifest.json), and the [evaluation design](../docs/04_evaluation.md) make the conditions explicit. The tables below are means over matched seed–slot instances, not general performance guarantees.

<details>
<summary>Research studies added after v1.0, with their individual comparisons</summary>

The later [locality pilot](locality/README.md) and [resource-chain study](resource_chain/README.md), recorded on 2026-10-07, study exact opportunity-cost messages, boundary uncertainty and count-state representations. The completed [local/global research findings](locality_synthesis.md) add joint forgetting, same-model nonlocal examples and complete-schedule certificates. These controlled studies are separate from the wireless scheduling benchmarks. The later [boundary-conditioned study](boundary_scheduling/README.md) returns to the original candidate model and compares joint improvement against unchanged WDR, a true-marginal control and alternative region orders. The [guarded-marginal follow-up](guarded_marginal/README.md) combines the two greedy orderings, giving a 3.19% paired gain in Default-C aggregate cases at 4.53 ms median complete-call time.

The [Boundary Batch Search study](batch_scheduling/README.md), run on **2026-10-10 UTC**, adds local proposal portfolios and compatible batch acceptance. Across 144 matched candidate-model cases, it reaches **3.30%** mean objective improvement over WDR at **38.33 ms** median complete-call time, versus **3.26%** at **244.77 ms** for guided boundary search. Shared boundary requests reduce the encoded logical protocol payload by **79.27%**. Its report connects these advantages to exact boundary values, additive batch gains, and the next kernel and coordination improvements.

The [budgeted proposal study](adaptive_batch/README.md) then improves the batch implementation: an equivalent vectorized kernel plus bounded exchanges reaches **3.33%** average gain at **22.65 ms**, versus **3.30%** at **36.45 ms** for the preceding batch method in the same run. It adds a clique-based local gain bound, a proposal-complementarity counterexample and explicit computation/communication tradeoffs for adaptive allocation.

The [local adaptive study](local_adaptive/README.md) then targets repeated computation and feedback. Caching preserves the central adaptive result and reduces median completion from **27.48 to 24.68 ms**. Local refinement retains **3.280%** mean gain versus **3.284%** centrally, with **49.9% fewer dependent exchanges** and **32.7% fewer protocol bytes**. Completion percentiles, actual deadline return rates and a labeled round-trip-delay model make interaction responsiveness part of the comparison.

The [deadline-aware follow-up](deadline_local/README.md) adds actual emulated RTT and commit waits. At a 100 ms deadline and 10 ms RTT, complete timely returns rise from **23/36 to 36/36**, with unchanged quality and **14.22% fewer protocol bytes**. The [MU compatibility study](mu_lease/README.md) separately derives a finite lifetime for spatially compatible groups and evaluates 1,032 existing MU2 pairs under stated channel-drift envelopes.

The [completion and MU reuse study](completion_mu/README.md) brings region construction, boundary preparation and return work into admission decisions. It also compares renewing MU authorization every call with reusing groups whose conditioning certificate covers the full decision and use window. Both comparisons retain the earlier schedulers and frozen snapshots. The new completion rule returns on time in **432/432** timed calls, versus **412/432** for the previous reserve rule. At 100 ms / 10 ms in the slow-drift MU stream, lease reuse lowers median completion from **92.26 to 85.49 ms** and total dependent exchanges by **13.35%**, while preserving approximately the same objective gain.

The [reuse-margin follow-up](mu_slack/README.md) separates MU return work from caller validation, retains half the estimated reuse saving, and adds an optional value threshold for late exchanges. Four policies run on the same deadline, RTT and channel trajectories; the comparison includes all cold calls and separates the return-margin and interaction-gate effects. At 100 ms / 5 ms, the combined control preserves 3.598% mean gain and all 216 joint-service successes, while reducing median completion by 21.1% and total bytes by 17.0% relative to the previous lease. At 100 ms / 10 ms, the margin-only control reaches 216/216 joint successes versus 211/216 for that baseline.

This page presents the core scheduling results. The complete study also includes [CPU and computation](computation.md), [all communication budgets](coordination.md), [finite mathematical checks](mathematical_checks.md), and the [study index](coverage.md). The [earlier experiments](baseline/README.md) document previous model versions.

</details>

## Hard exclusions: a quality–cost tradeoff

Default-C uses 20 users, 52 PRBs, seeds 0–2, and 50 slots per seed. All 600 heuristic rows have zero hard conflicts. The reward uses control priority, SU rate weighting, and a MU correlation discount, so maximizing it differs from maximizing the stored throughput proxy.

| Method | Objective | Throughput proxy | PRB utilization | Jain fairness | Solver ms/slot |
| --- | ---: | ---: | ---: | ---: | ---: |
| First Fit | 39.976 | 4.724 | 0.410 | 0.064 | 0.098 |
| Weight Greedy | 68.385 | 66.228 | 0.729 | 0.553 | 0.066 |
| Mask Matrix | 68.385 | 66.228 | 0.729 | 0.553 | 0.368 |
| WDR | 70.202 | 64.490 | 0.760 | 0.551 | 0.254 |

Source: [hard summary](tables/default-c-hard_binary_summary.csv) and [raw rows](tables/default-c-hard_binary_raw.csv).

![Hard-model quality and cost](figures/hard_quality_cost.png)

WDR improves mean objective by **2.66%** over Weight Greedy, with slightly lower throughput and fairness and a longer solver time. The graph is constructed once per instance, averaging 2.738 ms, and then shared by the graph-based rules. This construction time is excluded from the solver column, as are candidate generation and metric evaluation. The harness also builds a graph before timing Mask Matrix even though its selection rule uses incidence masks. These times should not be read as complete independent scheduler pipelines.

Weight Greedy and Mask Matrix match on every recorded non-time quality metric for all 150 matched instances. Under this hard model they have the same feasible set, reward ordering, and tie rule. Their equality supports the implementation equivalence explained in [methods](../docs/03_methods.md); it is not evidence that changing representation improves solution quality.

![Observed quality and CPU tradeoff](figures/quality_cost_tradeoff.png)

## Reuse changes both the model and the comparison

The three conditions below use the same candidate streams and four heuristics. Each column averages 150 instances per method. All recorded solutions remain feasible under their condition's hard constraints.

| Method | Hard objective | Pairwise-penalty objective | Pairwise + aggregate objective |
| --- | ---: | ---: | ---: |
| First Fit | 39.976 | 40.333 | 40.333 |
| Weight Greedy | 68.385 | 92.891 | 89.741 |
| Mask Matrix | 68.385 | 68.385 | 68.385 |
| WDR | 70.202 | 94.824 | 90.291 |

Sources: [hard](tables/default-c-hard_binary_summary.csv), [pairwise](tables/default-c-soft_interference_summary.csv), and [aggregate](tables/default-c-higher_order_summary.csv) summaries; their corresponding `*_raw.csv` files contain every instance.

![Objectives under three conditions](figures/condition_objectives.png)

The increase relative to Mask Matrix under relaxed conditions includes a larger feasible set. It cannot be attributed solely to WDR's pressure rule. Within the same relaxed model, WDR's mean advantage over Weight Greedy is **2.08%** with pairwise penalties and **0.61%** with the aggregate penalty.

The aggregate condition is also a useful negative finding. All methods use the same selection rules and pair models as in the pairwise condition. WDR incurs an average aggregate penalty of 4.534, versus 3.150 for Weight Greedy. Its pressure rule does not account for that marginal cost, so its objective advantage narrows after scoring. For seed 0, its aggregate-condition mean objective is **0.309 lower** than Weight Greedy's. The other two seed means are higher by 0.752 and 1.206. The [paired seed results](tables/paired_seed_objectives.csv) show how the difference varies across the three seeds. Three seeds support a descriptive comparison, not a statistical generalization.

First Fit yields zero data throughput in both relaxed conditions. The code considers all control actions first; those actions can overlap in PRBs without a penalty and then exclude each user's data alternatives. This exposes the consequences of the implemented ordering and permissive control-overlap assumption. It is not a statement about all First Fit schedulers or a validated wireless control policy.

### Resource use, pairing, and the cost decomposition

![All scheduling outcome dimensions](figures/scheduling_dimensions.png)

The panels compare throughput, utilization, spatial reuse, fairness, MU2 selection and penalties alongside the objective. In the hard condition, WDR selects 5.260 MU2 actions per slot on average, versus 5.553 for Weight Greedy/Mask Matrix and 0.087 for First Fit. Pairing count is one property of the chosen schedule, not a standalone measure of pair quality.

For the aggregate condition, the objective decomposes as follows:

| Method | Base reward | Pair cost | Aggregate cost | Net objective |
|---|---:|---:|---:|---:|
| First Fit | 40.333 | 0 | 0 | 40.333 |
| Weight Greedy | 95.217 | 2.326 | 3.150 | 89.741 |
| Mask Matrix | 68.385 | 0 | 0 | 68.385 |
| WDR | 97.722 | 2.897 | 4.534 | 90.291 |

The pairwise condition has the same base reward and pair cost, with the aggregate term set to zero. In the hard condition, base reward equals net objective. The decomposition shows how much of the additional reward survives the interference penalties.

## Tiny instances: an exact reference

The toy run has five users, 12 PRBs, one seed, ten slots, and 21 candidates per slot. Exact MWIS solves the hard additive objective in every slot.

| Method | Mean objective | Mean per-slot relative gap |
| --- | ---: | ---: |
| Exact MWIS | 14.963 | 0.00% |
| First Fit | 12.428 | 16.69% |
| Weight Greedy | 13.849 | 7.31% |
| Mask Matrix | 13.849 | 7.31% |
| WDR | 14.587 | 2.48% |

Source: [toy summary](tables/toy_summary.csv) and [raw rows](tables/toy_raw.csv). All 50 rows have zero hard conflicts. The gap averages each slot's relative deficit; it is not computed by dividing the difference between the displayed means. The small observed WDR gap does not extend an exact guarantee to larger instances or to penalized objectives.

The following pair shows the actual seed-0, slot-0 hard toy graph and the WDR-selected intervals. Candidate IDs connect the matrix to the schedule. User labels make MU2 actions visible. Both examples can be regenerated with the [figure script](../experiments/build_full_review_figures.py).

![Toy candidate conflicts](figures/toy_slot0_conflict_matrix.png)

![Toy selected intervals](figures/toy_slot0_greedy_wdr_schedule.png)

## Candidate-pair caching

With Default-C, the aggregate condition, and candidate reuse probability 0.8, full and incremental construction agree on every recorded non-time quality metric across **600 matched seed–slot–algorithm rows**. Each graph is shared across the four algorithms, so these rows represent 150 distinct constructed graphs per mode.

| Construction | Pair relations recomputed/slot | Relations reused/slot | Graph ms/slot |
| --- | ---: | ---: | ---: |
| Full | 3571.0 | 0.0 | 3.668 |
| Cached | 1351.8 | 2219.2 | 2.874 |

Sources: [full](tables/default-c-higher_order-reuse0.8_summary.csv) and [cached](tables/default-c-higher_order-reuse0.8-incremental_summary.csv) summaries, with corresponding raw rows in the same directory.

![Pair caching and construction time](figures/incremental_update.png)

Recomputed relations fall by about **62.1%**; observed construction time falls by about **21.7%** in this execution. Dense traversal, allocation, cache lookup, and matrix filling remain. The measured reduction is therefore neither a linear-time complexity result nor a hardware-independent speedup. Cached soft relations also rely on an unchanged correlation context; the recorded generator holds that context fixed within each seed.

The separate [computation study](computation.md#full-and-cached-construction-under-every-condition) compares all three conditions with three timing repetitions. Caching was slower in the hard condition in that execution, where recomputing a relation is cheaper.

## Exploratory extension: multi-cell coordination

The seven-cell run uses eight users per cell, 52 PRBs, two seeds, 24 slots, and five message budgets. The table selects the 8,192-byte setting (48 instances per scheme). The centralized reference is uncapped and uses WDR; it is not an exact optimum.

| Scheme | Objective | Modeled bytes/slot | Change from local |
| --- | ---: | ---: | ---: |
| Local only | 231.549 | 0.0 | 0.000 |
| Distributed masks | 214.043 | 4992.0 | -17.506 |
| Distributed graph | 234.861 | 7735.3 | +3.312 |
| Centralized WDR reference | 235.472 | 15448.0 | +3.923 |

Source: [distributed summary](tables/distributed-c_distributed_summary.csv) and [960 raw rows](tables/distributed-c_distributed_raw.csv). All recorded distributed rows have zero counted cross-cell hard conflicts; this counter is inactive in the configured higher-order condition, so zero is not an independent cross-cell feasibility check. The byte numbers come from fixed serialization-size assumptions; they are not network traffic measurements.

This comparison combines message representation and different local selection rules. Its scoring also differs from the single-cell objective: local soft penalties are omitted, global aggregate load includes all cells, and the evaluator's cross-cell penalty omits a MU factor used in the global selection pressure. The [evaluation document](../docs/04_evaluation.md) details these mismatches, the clipped reference-gap field, and incomplete timing coverage. The experiment illustrates the behavior of this proxy coordination model; it does not isolate a general advantage of graph messages or demonstrate real network latency savings.

The [complete coordination report](coordination.md) presents all five budgets, including a low-budget loss relative to local WDR and a high-budget result above the centralized heuristic, together with messages, exported vertices/relations and partial latency. The [extension analysis](../docs/06_extensions_and_research_directions.md) supplies the equations and conditional information-error argument.

## What remains unresolved

The marginal and boundary follow-ups now demonstrate improvements in the quality–cost tradeoff. The next algorithmic question is how to allocate proposal effort and pack compatible batches to obtain more improvement per millisecond and per exchanged byte. A fair distributed comparison would first align selection and evaluation objectives, local solvers, and communication accounting. Broader seeds, alternative candidate generators, controlled timing trials, and physical-layer validation would be needed before moving beyond the present synthetic conclusions.

The [three mathematical questions](../docs/06_extensions_and_research_directions.md#three-focused-mathematical-questions) connect these experiments to local resource structure, objective-aligned selection, and the cost of omitting interference information.

Twenty core tests check model and implementation behavior, including rejection of invalid archive metadata under both normal and optimized Python execution. A separate [evidence verifier](../experiments/verify_results.py) checks the committed numerical tables and their source fingerprints. Nine path-locality tests, twelve resource-chain tests, thirteen message-geometry tests and eight complete-scheduling tests bring that research stage to 62 tests. Eight boundary-scheduling tests and six guarded-marginal tests brought that stage to 76 tests. With the public-contract, mathematical-documentation and 16 new batch-scheduling checks, that stage passed 102 tests. Sixteen budgeted-proposal and exchange tests brought that stage to 118. Fifteen boundary-cache, local-quota and response-compaction tests brought that stage to 133. Fifteen deadline-control tests and five MU-certificate tests bring the current suite to 153. An additional [rational verifier](../experiments/verify_locality_theory.py) checks the explicit joint-reset and nonlocal constructions independently of NumPy. These checks support reproducibility and internal consistency; they do not establish external validity.

## Equal service with finite bandwidth

The [bandwidth study](bandwidth/README.md) retains the current MU margin and local value gate as its paired baseline. It adds lossless regional encoding and bandwidth-aware admission, and waits for actual payload serialization inside each measured request, reply and commit. The comparison keeps paired objective quality, deadline return fraction and mean/median/P95/P99 completion fixed when finding feasible RTT and bandwidth settings.

## The complete research account

The [integrated account](../docs/20_research_story.md) explains why each addition was needed, which mathematical structure supports it, and what the matched experiment changed. It connects the original greedy tradeoff to exact boundary statistics, compatible proposal portfolios, local adaptation, expiring MU authorization and the equal-service interconnect region. The detailed studies above retain all intermediate results and conditions.

The latest verification includes 269 passing tests. The finite-bandwidth study contains 30,348 measured calls, including 486 exact-equivalence pairs in its fixed-work control; independent reconstruction covers all 29,376 finite-budget objectives, completion/use windows and the resulting frontiers. Earlier test totals in this page describe their respective research stages.
