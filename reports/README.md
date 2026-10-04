# Results and interpretation

These results were regenerated on **2026-10-04 UTC** from the implementation in this repository. All inputs are synthetic. [Commands and environment](../experiments/README.md), [source/table fingerprints](../experiments/run_manifest.json), and the [evaluation design](../docs/04_evaluation.md) make the conditions explicit. The tables below are means over matched seed–slot instances, not general performance guarantees.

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

The aggregate condition is also a useful negative finding. All methods use the same selection rules and pair models as in the pairwise condition. WDR incurs an average aggregate penalty of 4.534, versus 3.150 for Weight Greedy. Its pressure rule does not account for that marginal cost, so its objective advantage narrows after scoring. For seed 0, its aggregate-condition mean objective is **0.309 lower** than Weight Greedy's. The other two seed means are higher by 0.752 and 1.206. [Paired seed results](tables/paired_seed_objectives.csv) retain this variation rather than concealing it in one mean. Three seeds support a descriptive comparison, not a statistical generalization.

First Fit yields zero data throughput in both relaxed conditions. The code considers all control actions first; those actions can overlap in PRBs without a penalty and then exclude each user's data alternatives. This exposes the consequences of the implemented ordering and permissive control-overlap assumption. It is not a statement about all First Fit schedulers or a validated wireless control policy.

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

## Candidate-pair caching

With Default-C, the aggregate condition, and candidate reuse probability 0.8, full and incremental construction agree on every recorded non-time quality metric across **600 matched seed–slot–algorithm rows**. Each graph is shared across the four algorithms, so these rows represent 150 distinct constructed graphs per mode.

| Construction | Pair relations recomputed/slot | Relations reused/slot | Graph ms/slot |
| --- | ---: | ---: | ---: |
| Full | 3571.0 | 0.0 | 3.668 |
| Cached | 1351.8 | 2219.2 | 2.874 |

Sources: [full](tables/default-c-higher_order-reuse0.8_summary.csv) and [cached](tables/default-c-higher_order-reuse0.8-incremental_summary.csv) summaries, with corresponding raw rows in the same directory.

![Pair caching and construction time](figures/incremental_update.png)

Recomputed relations fall by about **62.1%**; observed construction time falls by about **21.7%** in this execution. Dense traversal, allocation, cache lookup, and matrix filling remain. The measured reduction is therefore neither a linear-time complexity result nor a hardware-independent speedup. Cached soft relations also rely on an unchanged correlation context; the recorded generator holds that context fixed within each seed.

## Exploratory extension: multi-cell coordination

The seven-cell run uses eight users per cell, 52 PRBs, two seeds, 24 slots, and five message budgets. The table selects the 8,192-byte setting (48 instances per scheme). The centralized reference is uncapped and uses WDR; it is not an exact optimum.

| Scheme | Objective | Modeled bytes/slot | Change from local |
| --- | ---: | ---: | ---: |
| Local only | 231.549 | 0.0 | 0.000 |
| Distributed masks | 214.043 | 4992.0 | -17.506 |
| Distributed graph | 234.861 | 7735.3 | +3.312 |
| Centralized WDR reference | 235.472 | 15448.0 | +3.923 |

Source: [distributed summary](tables/distributed-c_distributed_summary.csv) and [960 raw rows](tables/distributed-c_distributed_raw.csv). All recorded distributed rows have zero counted hard conflicts. The byte numbers come from fixed serialization-size assumptions; they are not network traffic measurements.

This comparison combines message representation and different local selection rules. Its scoring also differs from the single-cell objective: local soft penalties are omitted, global aggregate load includes all cells, and the evaluator's cross-cell penalty omits a MU factor used in the global selection pressure. The [evaluation document](../docs/04_evaluation.md) details these mismatches, the clipped reference-gap field, and incomplete timing coverage. The experiment illustrates the behavior of this proxy coordination model; it does not isolate a general advantage of graph messages or demonstrate real network latency savings.

## What remains unresolved

The most direct algorithmic question is whether a selection rule based on actual penalized marginal gain can improve the quality–cost tradeoff. A fair distributed comparison would first align selection and evaluation objectives, local solvers, and communication accounting. Broader seeds, alternative candidate generators, controlled timing trials, and physical-layer validation would be needed before moving beyond the present synthetic conclusions.

Nineteen tests check model and implementation behavior. A separate [evidence verifier](../experiments/verify_results.py) checks the committed numerical tables and their source fingerprints. These checks support reproducibility and internal consistency; they do not establish external validity.
