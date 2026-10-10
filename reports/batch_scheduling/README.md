# Boundary Batch Search: more useful changes per search budget

Boundary Batch Search adds a portfolio of inexpensive local alternatives to the original WDR schedule, then accepts compatible improvements together. On the 144 matched candidate-model cases in this study, it improves the objective over WDR by **3.30%** on average at **38.33 ms** median complete-call time. The earlier guided boundary search gives **3.26%** at **244.77 ms**. The new method therefore reaches comparable overall quality with a **6.39-fold reduction in median completion time**.

The central mathematical idea is to coordinate **actual changes**, using their changed actions and net resource loads. Whole search regions can overlap while their improvements remain independent. Exact boundary summaries make local proposal scores consistent with the original objective; compatibility makes the accepted gains add up.

[Mathematical development](../../docs/12_boundary_batch_search.md) · [Algorithm](../../rrmbg/batch_scheduler.py) · [Reproduction](../../experiments/README.md#boundary-proposals-and-compatible-batches)

## Advantage 1: useful joint replacements at a much lower search cost

The main study uses the same 48 frozen snapshots as the preceding candidate-model study: 12 each from Toy, Default-A, Default-C and Stretch, under hard, pairwise and aggregate conditions. Every method is timed three times on each of the 144 cases. Gains are the mean of per-case percentage improvements over the unchanged WDR schedule; times are medians of complete calls across those cases and replays.

| Method | Mean objective gain over WDR | Median completion time |
|---|---:|---:|
| Original WDR | 0.00% | 0.32 ms |
| Guarded marginal | +1.62% | 2.24 ms |
| Guided boundary B&B | +3.26% | 244.77 ms |
| Random-order boundary B&B | +2.77% | 73.60 ms |
| New search, one proposal per region | +2.10% | 17.56 ms |
| **New search, eight proposals per region** | **+3.30%** | **38.33 ms** |
| Eight proposals, one accepted change per round | +3.27% | 38.24 ms |
| Eight proposals, four CPU threads | +3.30% | 69.91 ms |

The eight-proposal portfolio adds **1.21 percentage points** of mean improvement over the single-proposal version. It also exceeds random-order B&B's mean gain while completing **1.92 times faster**. Guarded marginal remains the inexpensive first operating point; the new search uses a larger budget to capture replacements that require several actions to change together.

![Quality and completion time across candidate presets](quality_runtime.png)

The mechanism is visible in the measured stage costs. Guided B&B spends a mean **242.88 ms** constructing and ranking regions; the new eight-proposal method spends **3.83 ms** there. It computes root priorities once per frozen snapshot and uses bounded region construction. The mean portfolio-kernel cost is **32.83 ms**, so further work can now focus on productive local search rather than expensive region selection.

### Default-C: retain quality while improving the operating point

The aggregate condition is particularly useful because improving reward alone can increase reuse penalties. Across its 12 Default-C snapshots:

| Method | Mean paired objective gain | Median completion | Mean throughput proxy | Mean Jain fairness |
|---|---:|---:|---:|---:|
| WDR | 0.00% | — | 103.36 | 0.760 |
| Guarded marginal | +3.19% | 3.89 ms | 101.72 | 0.752 |
| Guided boundary B&B | +5.70% | 404.25 ms | 101.02 | 0.729 |
| **Boundary Batch Search** | **+5.50%** | **47.50 ms** | **103.56** | **0.756** |

The new search comes within **0.20 percentage points** of guided B&B's objective improvement while reducing median completion time **8.51-fold**. Its throughput and fairness are also higher than guided B&B's. Relative to WDR, the mean aggregate penalty falls from **4.00 to 0.82**, while throughput and fairness remain close to their initial levels. This is a useful scheduling improvement: joint replacements remove costly reuse without simply sacrificing data service.

## Advantage 2: one boundary supports a whole proposal portfolio

All alternatives for a region share its frozen exterior. The blocked-action flags, external pair prices and resource loads are therefore computed and sent once. The shared and repeated-boundary variants produce exactly the same fixed-budget schedules.

| Eight-proposal protocol | Mean encoded bytes per main-case run |
|---|---:|
| Separate request and response for every proposal | 82,229.9 |
| **One shared boundary request per region** | **17,045.6** |
| **Reduction** | **79.27%** |

For Default-C with aggregate costs, the reduction is **82.18%**, from 137,725.0 to 24,539.7 bytes. These are actual byte-string lengths for the specified logical request/response/commit protocol. Execution in this study is local; static worker caches and network transport overhead are outside the payload count.

For a region with $`m`$ candidates and $`r`$ touched PRBs, one request uses

```math
B_{\mathrm{request}}=36+14m+8r.
```

Sharing among $`K`$ proposals removes $`K-1`$ duplicate requests and $`16(K-1)`$ response-header bytes. Proposal descriptions still grow with the number of alternatives. This gives a concrete distributed interface: transmit the boundary once, perform more useful work behind it, and return only the proposed changes and gains.

## Advantage 3: accept independent improvements in the same round

The separate eight-block family supplies independent opportunities within the original candidate model. Its 12 cases are reported separately from the main generator results. With eight proposals per region, the mean objective gain is **0.82%**, compared with **0.36%** for one proposal. The new method's maximum accepted batch contains **2.42 proposals on average across cases**, reaching **four** in a single round; the one-commit control can accept only one.

Under the same four-round cap, batch acceptance makes **3.17 useful regional changes** per run on average, compared with **2.75** for the one-commit control, and reaches slightly higher final quality. The mean number of successful commit rounds falls from **2.75 to 1.75**, a **36.4% reduction**, while the number of useful changes increases. This is the direct coordination benefit: several independent improvements use one snapshot and one acceptance round. Both configurations still execute the prescribed four search rounds; their median full return times are 44.09 and 43.35 ms, respectively.

![Boundary sharing and accepted batch sizes](communication_batches.png)

A smaller checked example isolates the mechanism completely. Two independent three-action conflict blocks give WDR a value of 6. Four local alternatives reveal two joint replacements, which can be accepted together to reach 8: **a 33.3% gain in one batch**. This example is a mechanism test, separate from the benchmark averages.

## Mathematical mechanism: exact local values and additive batch gains

Let $`x`$ be the current feasible schedule and let proposal $`a`$ change it by $`d^{(a)}`$. Write $`D_a`$ for the changed-action support and $`q^{(a)}=B^\top d^{(a)}`$ for its net resource-load change. All proposals are evaluated against the same snapshot.

The batch proposition gives sufficient conditions: disjoint change supports, no hard or pair-cost edges between those supports, and at most one nonzero net load change per resource. Under these conditions the merged schedule is feasible and

```math
F\left(x+\sum_a d^{(a)}\right)-F(x)
=\sum_a\left[F(x+d^{(a)})-F(x)\right].
```

The proof expands the pair and aggregate penalties; the compatibility conditions remove their cross terms. A zero-net-load exchange can share a resource with another proposal. This is why changed-action and net-load information can expose more parallelism than rejecting all overlapping regions or resources.

The proposal graph also gives a useful structural criterion: if each distinct proposal conflicts with at most $`d`$ others, descending-gain greedy arbitration without a commit cap retains at least a $`1/(d+1)`$ share of total proposed gain. The proof is a charging argument, detailed in the mathematical development. Thus low interaction among actual changes translates directly into useful parallel progress.

The implementation checks the merged schedule with the original full evaluator. All 4,716 recorded calls retain WDR's objective or improve it, and all accepted batches pass independent objective and gain-additivity reconstruction.

## Controlled complexity and time budgets

The fixed-work setting allows up to 32 regions of at most 14 candidates: four rounds of eight regions for the new method, and 32 region attempts for B&B. The new method uses one or eight proposals per region; B&B allows 4,096 search nodes per region. These are different work units, so the comparison reports measured time alongside quality.

The new proposal kernel has work $`O(Km^2+KR)`$ for hard/pair objectives and $`O(Km^2(r+1)+KR)`$ with aggregate costs. Here $`R`$ is the total number of PRBs; the $`KR`$ term comes from current full-length load-delta records. With $`L`$ rounds and $`J`$ regions per round, score-table entries are bounded by $`LJKm^2`$. The original initializer and global preprocessing remain in the measured call; [the full complexity account](../../docs/12_boundary_batch_search.md#computation-communication-and-execution) includes these costs and compatible-batch arbitration.

A separate elapsed-time experiment uses three Default-C and three Stretch snapshots under hard and aggregate conditions, three replays each. It permits more search regions while applying 25 ms and 50 ms cooperative search budgets.

| Method | Gain at 25 ms checkpoint | Median return time | Gain at 50 ms checkpoint | Median return time |
|---|---:|---:|---:|---:|
| Guarded marginal | +3.06% | 4.09 ms | +3.06% | 5.41 ms |
| Guided boundary B&B | +1.64% | 27.36 ms | +3.15% | 57.28 ms |
| Random-order boundary B&B | +2.27% | 25.91 ms | +2.46% | 50.93 ms |
| One-proposal new search | +2.55% | 25.77 ms | +2.85% | 50.75 ms |
| **Eight-proposal new search** | **+3.13%** | **29.65 ms** | **+3.71%** | **53.34 ms** |

At the 50 ms checkpoint, the new method adds **0.56 percentage points** over guided B&B and has a shorter median return time. Checkpoint quality uses validated internal events accepted by that time. The budget is cooperative: finishing an in-flight task and validation can extend the return time. Recording both quantities makes deadline-aware improvements straightforward to assess.

![Quality available at the search checkpoint and actual return time](timed_quality.png)

## Improvement directions suggested by the results

1. **Allocate alternatives where they pay.** The portfolio has demonstrated a quality benefit. Start each region with a few diverse proposals, then spend the remaining budget on regions that still reveal distinct positive-gain changes. The exact boundary and acceptance rule stay unchanged.
2. **Increase useful batch width.** Treat proposals as a small weighted compatibility graph. A bounded local improvement of the current greedy batch selector can recover two compatible gains that a single larger proposal would otherwise block. Measure gain per round and time to a common target quality.
3. **Make the kernel cheaper before adding more threads.** The four-thread version preserves fixed-budget quality but takes 69.91 ms versus 38.33 ms on the current small tasks. A compiled or more deeply vectorized kernel, persistent workers, and batches spanning multiple slots provide larger execution units. Sparse net-load records remove the avoidable global-resource dimension from proposal storage. GPU work becomes attractive once those batches are large enough to amortize launch and transfer costs.
4. **Finish within a practical deadline.** Reserve time for merge validation, estimate the next region's cost, and stop dispatching when the remaining budget is too small. The measured overshoot provides a direct target for this change.

The next experiment should retain the same frozen snapshots and add larger weakly coupled instances. Its main question is whether adaptive portfolios and better batch packing deliver more objective gain per millisecond and per exchanged byte, while preserving the current mathematical acceptance rule.

## Data and reproduction

Run date: **2026-10-10 UTC**. Environment: Windows 11, Python 3.14.3, NumPy 2.5.3, 22 logical CPU processors; thread runs use four workers with pool construction included. The study contains **4,716 calls**: 3,888 main fixed-work calls, 324 block-structured calls and 504 timed calls. Main candidate counts range from 18 to 133; the eight-block cases contain 160–163 candidates.

Complete-call time includes WDR initialization, internal validation and an external independent objective check. Shared graph construction is measured separately. Candidate generation and result-file I/O are outside the solver time. CPU execution and logical communication are measured here; GPU and network deployment are subsequent execution targets.

- [Summary table](summary.csv): every preset, condition, method and budget.
- [Per-call table](runs.csv): objective, completion time, stage costs, bounded work and protocol counters.
- [Detailed runs](runs.jsonl): selected actions, throughput/fairness, validated events and accepted batches.
- [Frozen inputs](snapshots.json) and [execution manifest](manifest.json).
- [Evidence verifier](../../experiments/run_batch_scheduler_study.py): independent objective/event reconstruction, source and artifact hashes, repeat determinism and serial/thread/shared equivalence. It checks 1,404 fixed configurations across replays and 468 serial/thread/shared equivalence groups.
- [Executed runner snapshot](execution_sources/run_batch_scheduler_study.py): the exact version used for timing. A later figure-label correction and its provenance checks are recorded in the manifest; numerical and timing records are unchanged.

The full project suite passes **102 tests**, including 16 tests for this addition. The original scheduling algorithms and earlier experiment artifacts are retained. [Reproduction commands](../../experiments/README.md#boundary-proposals-and-compatible-batches) run the study and rebuild the checks from the saved records.
