# Faster boundary portfolios and better compatible combinations

The most useful next operating point is **a faster fixed portfolio with one-for-two batch exchanges**. Across 144 matched candidate-model cases, it improves the objective over WDR by **3.33%** at **22.65 ms** median complete-call time. The preceding batch scheduler gives **3.30%** at **36.45 ms** in the same execution. In Default-C with aggregate interference costs, the new combination raises the gain from **5.50% to 5.87%** while reducing median completion from **44.82 to 28.61 ms**.

Two mechanisms produce this improvement. Reusing the proposal kernel's accumulated prices and loads removes repeated work without changing its search trajectories. A bounded exchange then combines compatible alternatives that the original greedy batch selector can miss. Adaptive proposal allocation provides a separate operating point with fewer scored candidates and fewer encoded bytes.

[Mathematical development](../../docs/13_budgeted_boundary_search.md) · [Implementation](../../rrmbg/adaptive_batch_scheduler.py) · [Previous batch study](../batch_scheduling/README.md) · [Reproduction](../../experiments/README.md#budgeted-proposals-and-compatible-exchanges)

## Advantage 1: preserve the search and make it cheaper

The main comparison retains all 48 previous candidate snapshots, with 12 each from Toy, Default-A, Default-C and Stretch. Each snapshot is evaluated under hard, pairwise and aggregate conditions, and each method is timed three times. The table reports mean per-case percentage gain over unchanged WDR and the median complete-call time.

| Method | Objective gain over WDR | Median completion |
|---|---:|---:|
| WDR | 0.00% | 0.30 ms |
| Guarded marginal | +1.62% | 2.20 ms |
| Previous batch scheduler, eight proposals | +3.30% | 36.45 ms |
| Faster fixed portfolio, greedy batch | +3.30% | 22.52 ms |
| **Faster fixed portfolio, exchange batch** | **+3.33%** | **22.65 ms** |
| Adaptive portfolio, greedy batch | +3.25% | 27.51 ms |
| Adaptive portfolio, exchange batch | +3.28% | 27.78 ms |

The faster fixed control reproduces the previous scheduler's selected actions in **all 486 fixed-case replay pairs**, including the separate structural cases. Its median completion is **1.62 times faster**, with the same search quality. Mean local-kernel time falls from **29.51 to 16.30 ms**, a **44.76% reduction**.

The kernel already maintains pair prices and resource loads during greedy completion. It now uses those arrays to evaluate the whole portfolio together, and constructs changed-action masks in arrays. The mathematical objective and proposal random streams stay unchanged. This improves the constant cost of the existing algorithm while retaining its bounded local complexity.

![Quality and completion time across objective conditions](quality_runtime.png)

## Advantage 2: combine alternatives into a better batch

The exchange selector starts from the original greedy compatible set. It can replace one selected proposal with two mutually compatible alternatives when their combined gain is higher. This provides a useful refinement at small cost: mean arbitration time rises from **0.070 to 0.116 ms** for the faster fixed method, while the full portfolio kernel remains about 16.3 ms.

Exchanges improve a batch on **seven distinct main cases out of 144** for each exchange-enabled variant. They therefore contribute in the candidate-model experiments as well as in the isolated mathematical witness. The effect is most visible in Default-C's aggregate condition:

| Method | Mean paired gain over WDR | Median completion | Mean throughput proxy | Mean Jain fairness |
|---|---:|---:|---:|---:|
| WDR | 0.00% | 0.67 ms | 103.36 | 0.760 |
| Previous batch scheduler | +5.50% | 44.82 ms | 103.56 | 0.756 |
| Faster fixed, greedy batch | +5.50% | 28.60 ms | 103.56 | 0.756 |
| **Faster fixed, exchange batch** | **+5.87%** | **28.61 ms** | **103.41** | **0.749** |
| Adaptive, exchange batch | +5.87% | 34.92 ms | 103.41 | 0.749 |

The gain rises by **0.37 percentage points** over the previous batch method, with throughput close to WDR and a small fairness tradeoff. On the recorded Default-C trial 9 aggregate case, the exchange version raises the final objective from **99.332 to 102.228**. On trial 3 it raises **95.410 to 96.496**.

The guarantee is precise and useful: for a fixed proposal pool, each accepted exchange improves the batch and preserves compatibility. Different batches can lead to different later search trajectories; all cases, including cases where final trajectories cross, remain in the aggregate comparison and raw tables.

## Advantage 3: spend fewer proposals and transmit fewer alternatives

Adaptive allocation starts with two proposals per region, uses a hard-clique upper bound to assess remaining local potential, and assigns further proposal streams to at most half the regions. Part of this shortlist exploits observed gain; the remainder explores larger bound gaps. It retains the original proposal IDs, so refinement continues the existing streams.

The default per-round limit falls from **64 proposal lanes** under uniform allocation to **40** under adaptive allocation. Actual work over the main cases is:

| Per-call quantity | Previous fixed portfolio | Adaptive with exchange | Change |
|---|---:|---:|---:|
| Evaluated proposal lanes | 241.50 | 150.00 | **−37.89%** |
| Marginal-score table entries | 18,843.50 | 11,285.89 | **−40.11%** |
| Encoded logical protocol bytes | 17,045.63 | 14,704.50 | **−13.73%** |
| Worker request/reply messages | 60.38 | 90.25 | +49.48% |
| Dependent worker exchange waves | 3.88 | 7.74 | About twice as many |

The adaptive variant retains **3.28%** mean gain versus the preceding fixed method's **3.30%**. It offers a useful reduction in arithmetic and transmitted alternatives. Its pilot, bound calculation and feedback stage currently cost about **4.00 ms** in allocation work, so the faster fixed method remains the best local CPU operating point.

Each refinement request uses **20 bytes** to identify a cached boundary and the new proposal range. It avoids resending the boundary; its reply adds a new header. The extra dependent wave is explicit in the comparison. This identifies the next distributed improvement: let a worker decide more of its refinement locally, while retaining a global cap, so that reduced proposal traffic can also reduce coordination delay.

![Proposal work, encoded protocol bytes and local kernel time](work_communication.png)

## Completion time under a requested budget

The timed comparison uses three Default-C and three Stretch snapshots under hard and aggregate conditions, with three repetitions. Each method and budget therefore has 36 calls. Complete return time includes an external independent objective check.

| Budget | Method | Mean returned gain over WDR | Median return | 95th-percentile return | Returned within budget |
|---|---|---:|---:|---:|---:|
| 25 ms | Previous batch | +3.48% | 26.86 ms | 31.06 ms | 0/36 |
| 25 ms | **Faster fixed + exchange** | **+3.69%** | **24.20 ms** | **26.37 ms** | **23/36** |
| 25 ms | Adaptive + exchange | +3.38% | 22.62 ms | 25.28 ms | 33/36 |
| 50 ms | Previous batch | +3.72% | 53.26 ms | 56.15 ms | 0/36 |
| 50 ms | **Faster fixed + exchange** | **+3.75%** | **48.84 ms** | **51.19 ms** | **23/36** |
| 50 ms | Adaptive + exchange | +3.66% | 47.89 ms | 50.14 ms | 33/36 |

The faster fixed method improves the quality/time balance at both budgets. The adaptive method completes within the requested budget in **91.7%** of these calls, supplying an alternative when completion predictability takes priority. The guard estimates stage cost and reserves validation time before dispatching more work. Both validated checkpoint values and actual return times are saved; the budget remains cooperative.

![Returned quality and completion time under the requested budgets](deadline_quality.png)

## Mathematical mechanism: local potential and complementary alternatives

A partition of a region's eligible candidates into hard-conflict cliques gives a conditional gain bound. At most one candidate from each clique can be selected, and pair and aggregate costs are nonnegative. Summing the best nonnegative effective weight in each clique, then subtracting the incumbent's conditional value, bounds the best single-region improvement.

The bound gives a concrete way to allocate effort. Its mathematical limit is equally informative: a locally best proposal may block valuable proposals elsewhere. In the checked three-proposal example, one proposal has gain 3 and conflicts with two alternatives of gain 2 each. Greedy takes 3; an exchange takes the compatible pair and obtains 4.

If $`\Phi(\mathcal P)`$ is the best compatible gain from a proposal set, it is monotone as alternatives are added, but it need not have diminishing returns. A new alternative can become more valuable once a complementary alternative is available. This explains why local score alone is insufficient and why bounded combination search is useful.

Every successful one-for-two exchange adds one selected proposal. For $`Q`$ eligible proposals and initial greedy set $`A_0`$, there are at most $`Q-|A_0|`$ successful exchanges; an explicit 4,096-pair cap further controls work. Exact boundary scores and the previous additive-gain condition connect this proposal-graph improvement to the original scheduling objective. [The derivations](../../docs/13_budgeted_boundary_search.md) include the clique bound, complementarity counterexample, complexity and protocol formulas.

## Larger independent blocks

The study retains four eight-block snapshots and adds two predetermined sixteen-block snapshots, using separate users and resources across blocks. These give 12 and six instance-condition cases, respectively. Their results are reported separately from the 144 main cases.

| Family | Method | Mean gain over WDR | Median completion |
|---|---|---:|---:|
| Eight blocks, 160–163 candidates | Previous batch | +0.815% | 37.96 ms |
| Eight blocks | Faster fixed + exchange | +0.815% | 25.55 ms |
| Eight blocks | Adaptive + exchange | +0.771% | 28.13 ms |
| Sixteen blocks, 323–325 candidates | Previous batch | +0.668% | 57.27 ms |
| Sixteen blocks | Faster fixed + exchange | +0.668% | 44.55 ms |
| Sixteen blocks | Adaptive + exchange | +0.674% | 49.10 ms |

The equivalent kernel also saves time on these larger cases. Packing exchanges do not add gain here: the original selector already handles the available independent improvements. Adaptive allocation attains slightly higher gain on the sixteen-block family with fewer proposals. The distinction supports a structural interpretation: independent blocks expose parallel opportunities, while competing compatible alternatives create the need for improved packing.

![Separate block-structured comparisons](structured_packing.png)

## The next useful improvements

**Use the faster fixed portfolio with exchange as the current quality/time choice.** It preserves the original search family and adds a small compatible-combination improvement. The cheaper guarded rule remains useful for very small budgets.

The adaptive path should next cache the incumbent conditional value and boundary-derived quantities across pilot, bound evaluation and refinement. This directly targets the measured allocation overhead. Moving the refinement decision closer to the worker can remove the extra feedback wave. Both changes preserve the candidate model and the existing mathematical acceptance rule.

For batch selection, the next target is to identify regions whose alternatives conflict with high-value neighbors, then reserve diversity specifically for those regions. This uses the observed complementarity mechanism to choose where extra search is worthwhile. Larger compiled or GPU kernels should process many regions or slots together; the current array reuse supplies a suitable starting point.

## Data, checks and reproduction

The study was run on **2026-10-10 UTC** on Windows 11 with Python 3.14.3 and NumPy 2.5.3. All measured methods use local serial CPU execution. The comparison contains **3,906 calls**: 3,402 fixed-work calls over 162 instance-condition cases and 504 timed calls. Methods run in a seeded shuffled order within each replay.

Complete-call time includes original WDR initialization, internal checks and external independent validation. Graph construction is measured separately. Candidate generation and result serialization are outside solver timing. Communication values are actual encoded lengths for the logical worker protocol; the local execution sends no network traffic.

All 3,906 solutions pass independent objective and feasibility checks and retain or improve WDR's value. Verification reconstructs 7,303 events and 11,216 recorded rounds, checks 1,134 fixed configurations across three replays, and compares 486 previous/optimized selection pairs. The full project suite passes **118 tests**, including 16 for this addition. Prior algorithms and experiment artifacts are unchanged.

- [Summary table](summary.csv) and [all per-call rows](runs.csv).
- [Detailed proposals, selections and events](runs.jsonl).
- [Frozen snapshots](snapshots.json) and [execution manifest](manifest.json).
- [Study runner and independent verifier](../../experiments/run_adaptive_batch_study.py).
- [Reproduction commands](../../experiments/README.md#budgeted-proposals-and-compatible-exchanges).
