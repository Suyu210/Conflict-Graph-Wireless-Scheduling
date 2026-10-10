# Adaptive search with less feedback and less repeated work

**A worker can refine its local proposal portfolio without waiting for a second instruction.** On the same 144 main candidate-model cases, the new local adaptive version retains **3.280%** mean improvement over WDR, versus **3.284%** for the previous central adaptive version. It reduces dependent worker exchanges by **49.9%**, request/reply messages by **33.1%**, and encoded protocol bytes by **32.7%**. Median complete-call time falls from **27.48 to 26.25 ms**.

A separate cache-only control preserves the previous adaptive decisions exactly and reduces median completion to **24.68 ms**, a **10.2% reduction**. The two additions provide useful choices: retain central allocation with cheaper computation, or move refinement into workers to shorten the feedback path and return less data.

[Mathematical development](../../docs/14_worker_local_refinement.md) · [Implementation](../../rrmbg/local_adaptive_scheduler.py) · [Previous adaptive study](../adaptive_batch/README.md) · [Reproduction](../../experiments/README.md#worker-local-adaptive-refinement)

## Same instances, three isolated improvements

The study reuses all 54 frozen snapshots from the preceding experiment. The main comparison contains 48 snapshots under three objective conditions, with three timing replays. Four eight-block and two sixteen-block snapshots remain separate structural controls. All earlier algorithms and results are retained.

The table reports mean paired objective gain over WDR, median complete-call time and mean logical protocol cost. Complete time includes original initialization, checks and independent external objective validation.

| Method | Gain over WDR | Median completion | Protocol bytes | Worker exchange waves |
|---|---:|---:|---:|---:|
| WDR | 0.000% | 0.30 ms | — | — |
| Guarded marginal | 1.616% | 2.16 ms | — | — |
| Existing fast fixed + exchange | 3.333% | 22.24 ms | 17,034 | 3.875 |
| Previous central adaptive | 3.284% | 27.48 ms | 14,705 | 7.736 |
| **Cached central adaptive** | **3.284%** | **24.68 ms** | 14,705 | 7.736 |
| Local adaptive, full replies | 3.280% | 26.29 ms | 14,310 | 3.875 |
| **Local adaptive, compact replies** | **3.280%** | **26.25 ms** | **9,894** | **3.875** |

Across the 144 main cases, local allocation gives a higher objective than the old central allocation in six cases, the same objective in 132, and a lower objective in six. The aggregate quality difference is **0.0038 percentage points**. In Default-C with aggregate costs, the local version gives **5.738%** gain, while the central and fast fixed exchange versions give **5.873%**. These differences belong to the allocation policy; the cache and compaction controls preserve their respective selections.

![Measured objective gain and completion time](quality_runtime.png)

## Advantage 1: compute the incumbent boundary value once

Every local proposal is scored relative to the same incumbent and frozen exterior. Previously, a region's pilot, clique bound and refinement each evaluated that incumbent independently. The prepared boundary now stores its value, local indices and mask, resource load, integer hard adjacency and region-index array once per round.

The cache-only control matches the old adaptive scheduler in **all 486 fixed-case replay pairs**, including the structural cases. Selections, evaluated proposals, scoring entries, bytes, messages and exchange waves are unchanged. Mean incumbent conditional evaluations fall from **75.31 to 30.19 per main call**, a **59.9% reduction**. The old count is reconstructed from its recorded pilot regions, bound records and refinement regions; the new count is recorded directly.

Mean proposal-kernel time falls from **16.94 to 13.71 ms**. Complete-call median falls by **10.2%**. The clique bound now belongs to boundary preparation, so a smaller allocation-time field alone would overstate the savings; the full-call comparison includes preparation and all checks.

This is an exact optimization of the existing search. A cache is discarded after each round and rebuilt for the new schedule, so it never reuses an exterior state after a commit.

## Advantage 2: authorize refinement before dispatch

The previous policy sends two pilots to each worker, compares the replies centrally, and sends a second request to selected workers. The local policy instead assigns the same **40-proposal round budget** before any pilot returns. With eight regions, each receives a quota of five. A worker generates two pilots, checks its remaining clique-bound gap, and decides whether to use its remaining three proposals.

The model, seeded proposal family, exact conditional gains and compatible-batch acceptance remain unchanged. The allocation changes from concentrating depth in selected regions to giving each region a bounded local continuation.

| Main-case mean per call | Previous central adaptive | Local compact | Reduction |
|---|---:|---:|---:|
| Dependent request/response waves | 7.736 | 3.875 | **49.9%** |
| Worker request + response messages | 90.25 | 60.38 | **33.1%** |
| Generated proposal lanes | 150.00 | 144.35 | 3.8% |
| Marginal-score table entries | 11,285.89 | 10,281.64 | 8.9% |
| Encoded request + reply + commit bytes | 14,704.50 | 9,893.56 | **32.7%** |

A worker can continue while another is still completing its pilot. This removes a stage barrier as well as the second round trip. For fixed work and sufficient worker capacity, the [span inequality](../../docs/14_worker_local_refinement.md#interaction-responsiveness) shows that local continuation cannot lengthen the worker computation path relative to two globally synchronized stages. The main measurements here use serial CPU execution; the saved wave counts expose the separate coordination benefit.

The coordinator still constructs regions and accepts compatible changes together. The new algorithm localizes search-depth decisions while retaining coordination for changes that can interfere.

## Advantage 3: send only proposals that can enter batch selection

The existing selector already removes proposals without positive gain and deduplicates identical changes. Workers now do this before sending completed portfolios, using the same tie order. The coordinator receives the same effective packing input.

The full-reply and compact local versions match in **all 486 fixed-case replay pairs**, with the same generated work and final selections. Mean transmitted proposal records fall from **144.35 to 5.47 per main call**. Reply bytes fall from **5,082.14 to 666.19**, an **86.9% reduction**. Including the unchanged boundary requests and commit notices, compaction alone reduces total bytes from **14,309.50 to 9,893.56**, or **30.9%**.

Every local reply still has a header, including an empty reply. The local request costs 12 extra bytes to specify its policy, pilot count and compaction flag. These costs are included. All generated proposals remain in the compressed raw experiment file; discarded wire records are not discarded evidence.

![Encoded bytes, feedback waves and transmitted proposal records](communication.png)

## Interaction responsiveness

The useful evaluation includes typical completion, slow calls, deadlines and dependence on feedback. The current synchronous interface returns at complete-call time. Internal incumbent and improvement timestamps are also saved to show search progress.

### Measured CPU completion and its tail

| Main fixed-work method | Median | 95th percentile | 99th percentile |
|---|---:|---:|---:|
| Fast fixed + exchange | 22.24 ms | 31.54 ms | 33.55 ms |
| Previous central adaptive | 27.48 ms | 38.70 ms | 41.80 ms |
| **Cached central adaptive** | **24.68 ms** | **34.67 ms** | **36.73 ms** |
| Local compact | 26.25 ms | 39.50 ms | 42.39 ms |

Caching improves the measured CPU tail as well as the median. Local allocation's main advantage is the shorter feedback path; its CPU tail motivates a better completion reserve. Among calls that find an improvement, the mean first internal improvement occurs at **8.61 ms** for the old central version, **7.75 ms** for cached central and **9.02 ms** for local compact. These conditional progress times complement the complete-return measurements.

### The effect of an interactive link

The same fixed-work calls are evaluated under the sensitivity model $`T_{\mathrm{CPU}}+W\ell`$, where $`W`$ counts dependent worker exchanges and $`\ell`$ is an assumed additional round-trip delay. This calculation measures exposure to feedback delay; it does not execute a network and excludes bandwidth and commit-delivery delays.

For a **50 ms completion requirement**:

| Method | Return within 50 ms at 2 ms round trip | At 5 ms round trip |
|---|---:|---:|
| Fast fixed + exchange | 100.0% | 91.2% |
| Previous central adaptive | 85.4% | 12.5% |
| Cached central adaptive | 94.0% | 12.5% |
| **Local compact** | **98.4%** | **69.9%** |

At a 2 ms assumed round trip, the old central median becomes **43.48 ms**, while local compact becomes **34.25 ms**. At 5 ms, those medians are **67.48 and 46.25 ms**. The local policy spends less of the response budget waiting for permission to continue. The fast fixed method also has one exchange per round and remains an attractive CPU/quality choice; local adaptive adds the smaller computation and payload budgets.

![Feedback-delay sensitivity and generated versus transmitted work](latency_sensitivity.png)

### Actual timed solver calls

The cooperative-budget comparison uses 12 case-condition pairs and three replays, giving 36 calls per method and budget. These times are measured local execution, without the additional delay model above.

| Budget | Method | Returned gain over WDR | Median completion | 95th percentile | Complete returns within budget |
|---|---|---:|---:|---:|---:|
| 25 ms | Fast fixed + exchange | 3.699% | 23.69 ms | 25.86 ms | 29/36 |
| 25 ms | Previous central adaptive | 3.283% | 23.13 ms | 25.73 ms | 30/36 |
| 25 ms | **Cached central adaptive** | **3.518%** | **23.92 ms** | **25.50 ms** | **30/36** |
| 25 ms | Local compact | 3.232% | 23.87 ms | 25.57 ms | 23/36 |
| 50 ms | Fast fixed + exchange | 3.746% | 49.10 ms | 51.17 ms | 23/36 |
| 50 ms | Previous central adaptive | 3.664% | 49.08 ms | 51.42 ms | 27/36 |
| 50 ms | **Cached central adaptive** | **3.664%** | **48.57 ms** | **50.32 ms** | **33/36** |
| 50 ms | Local compact | 3.598% | 49.38 ms | 50.66 ms | 24/36 |

The cache-only control turns removed computation into either additional useful search at 25 ms or more on-time returns at 50 ms. Local refinement currently approaches the deadline more aggressively: its tail overshoot is small, but several calls cross the requested threshold. Reserving validation and communication time explicitly is therefore the next useful realtime improvement. The cheaper guarded rule returns within both budgets in all 36 calls, with **3.059%** mean gain on this timed subset.

![Measured returned quality and tail completion under requested budgets](deadline_quality.png)

## Structure determines where to spend the saved budget

The independent-block cases test a different aspect of the allocation policy and are reported separately.

| Family | Method | Gain over WDR | Median completion | Protocol bytes |
|---|---|---:|---:|---:|
| Eight blocks | Previous central adaptive | 0.771% | 27.11 ms | 13,903 |
| Eight blocks | Cached central | 0.771% | 25.00 ms | 13,903 |
| Eight blocks | Local compact | 0.739% | 28.18 ms | 8,407 |
| Sixteen blocks | Previous central adaptive | 0.674% | 47.03 ms | 14,218 |
| Sixteen blocks | Cached central | 0.674% | 43.23 ms | 14,218 |
| Sixteen blocks | Local compact | 0.532% | 46.15 ms | 8,731 |

Caching keeps the original quality on these larger inputs. Local refinement saves substantial communication, while balanced five-proposal quotas capture less improvement on the sixteen-block cases. The next allocation experiment should allow unequal quotas using boundary information already available before dispatch. This could preserve deeper search in selected regions without bringing back the intermediate feedback round.

## Mathematical mechanism and next improvements

Three arguments explain the practical gains. A frozen boundary makes repeated incumbent evaluations redundant. Preauthorized quotas enforce $`\sum_j k_j\le B`$ without a central pilot decision. Local filtering commutes with the existing positive-gain and duplicate filtering at batch acceptance. The exact conditional objective and additive-gain compatibility rule continue to connect every accepted batch to the original scheduling problem.

The strongest next steps follow the measurements:

1. **Admit work against a response budget.** Reserve estimated computation, full validation and one communication round before launching another round. A better reserve directly addresses the local version's measured deadline misses.
2. **Improve quotas before dispatch.** Use local blocking structure and remaining bound potential to assign unequal budgets. Compare these against the current balanced policy using the same snapshots and hard work cap.
3. **Reduce request cost.** Compact replies leave boundary requests as most remaining traffic: about 9.18 KB of the 9.89 KB total per main call. Versioned boundary deltas across nearby scheduling states are a more useful next communication target than further reply compression.

The current choices are concrete: cached central for cheaper execution of the existing adaptive policy; local compact when limiting feedback and traffic matters; fast fixed with exchange when local CPU quality/time is the priority. The [mathematical note](../../docs/14_worker_local_refinement.md) gives the proofs, complexity and proposed feedback-aware admission inequality.

## Data and verification

The run was recorded on **2026-10-10 UTC**, on Windows 11 with Python 3.14.3 and NumPy 2.5.3. It contains **3,906 calls**: 3,402 fixed-work calls over 162 case-condition pairs and 504 timed calls. Methods run in a seeded shuffled order. Graph construction is shared and measured separately; candidate generation, disk output and plotting are outside solver time.

All 3,906 final schedules pass independent feasibility and objective checks and retain or improve the original WDR value. Verification reconstructs **7,317 events**, **11,280 rounds** and **52,899 communication records**, including the positive/unique reply filter and actual packet lengths. Both sets of 486 fixed-work equivalence pairs pass. Input snapshots, 14 frozen source files, raw records and derived tables have checked fingerprints. The full project suite passes **133 tests**, including 15 for this addition.

Communication values are encoded logical online bytes with the static model cached. Actual network traffic is zero in these local experiments. GPU execution is not measured. The code retains vectorized proposal arithmetic and a tested thread backend; the present gains come from reducing computation and coordination in the existing algorithm family.

- [Summary](summary.csv), [per-call measurements](runs.csv) and [realtime sensitivity](realtime_summary.csv).
- [Complete proposal, event and packet records](runs.jsonl.gz), stored with lossless gzip compression.
- [Exact frozen snapshots](snapshots.json) and [execution manifest](manifest.json).
- [Runner and independent verifier](../../experiments/run_local_adaptive_study.py).
