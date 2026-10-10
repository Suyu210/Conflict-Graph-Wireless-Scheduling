# Deadline-aware local search: retain gain with slower feedback

The new controller preserves the local proposal algorithm and improves when to stop spending time. With a **100 ms deadline and 10 ms worker RTT**, it returns on time in **36/36 calls**, compared with **23/36** for the previous compute-only stopping policy under the same transport. Every returned objective matches the old local method's fixed-work reference. Median completion falls from **97.06 to 85.10 ms**, with **14.22% fewer encoded bytes** and **16.03% fewer marginal-score entries**.

[Budget mechanism](../../docs/15_deadline_and_latency_tolerance.md) · [Complete service table](service_summary.csv) · [Work and quality summaries](summary.csv) · [Delay tolerance](tolerance_summary.csv)

## Matched setup

The study ran on 2026-10-10 UTC using the same 54 frozen snapshots as the [previous local-adaptive study](../local_adaptive/README.md). The original schedulers and their recorded results are retained. This run contains **4,212 calls**:

- 2,916 fixed-work calls: 54 snapshots, three objective conditions, six methods and three timing replays.
- 864 transport-aware timed calls: 12 instance-condition cases, three deadlines, four RTTs, two stopping policies and three replays.
- 432 zero-RTT timed baseline calls: those same 12 cases, three deadlines, four original methods and three replays.

The timed cases are Default-C and Stretch, three snapshots each, under hard exclusions and aggregate costs. Each table cell therefore has 12 cases with three replays, not 36 independent wireless instances. Twelve calls per cell have zero fixed-reference gain; positive-gain cases are checked separately below.

Fixed work allows four rounds, eight regions per round, 14 actions per region and eight proposals per region. Local allocation has a total cap of 40 proposals per round. Timed work allows up to 64 rounds while respecting the same local caps. The new method uses the default 1 ms acceptance floor and 0.25 ms return margin, updated by the documented measured-cost rule.

Both transport controls actually wait once for the worker RTT after each dispatched wave and half an RTT for each sent commit notice. Complete time includes these waits, initialization, preparation, packing, internal checks and independent caller validation. Candidate generation and shared graph construction precede the scheduling call. The host is Windows 11, with 22 logical CPUs, Python 3.14.3 and NumPy 2.5.3; these runs use serial CPU execution. The [manifest](manifest.json) records settings, environment and source hashes. This is an emulated link with actual waits and zero network traffic.

## Advantage: useful schedules reach the deadline

Joint success means **complete return by the deadline and at least 95% of the same case's fixed-work local gain over WDR**. Every timed call contributes to the denominator. The 90% quality target gives the same success counts in this run.

| Deadline | RTT | Old timely | New timely | Old joint success | New joint success | Old / new mean gain over WDR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 ms | 2 ms | 23/36 | 36/36 | 22/36 | 33/36 | 3.356% / 3.298% |
| 100 ms | 5 ms | 21/36 | 36/36 | 21/36 | 36/36 | 3.598% / 3.598% |
| 100 ms | 10 ms | 23/36 | 36/36 | 23/36 | 36/36 | 3.598% / 3.598% |

At 100 ms with either 5 or 10 ms RTT, **all 36 objectives from each controller equal their same-case fixed-work local reference**. Among the 24 calls with positive reference gain, joint success improves from **15/24 to 24/24** at both RTT settings. The improvement therefore remains when zero-gain cases are removed.

At 50 ms and 2 ms RTT, the new controller trades a small amount of mean gain for much stronger timely service: all calls return by the deadline and 33 retain the target gain. This is a useful intermediate operating point between the tight and relaxed budgets.

![On-time service with retained objective gain](joint_service.png)

For a target of at least 90% joint success, the new controller supports **2 ms RTT at a 50 ms deadline** and **10 ms RTT at a 100 ms deadline** on the tested grid. The legacy stopping control reaches this threshold at none of the tested settings. These are the largest tested qualifying delays, not interpolated limits.

## Mechanism: avoid an unfinishable final round

The controller deducts feedback, acceptance, commit delivery and return reserves before allocating local work. It rechecks after boundary preparation, reduces quotas when necessary and gives each worker authority to stop refining locally. No extra feedback wave is introduced.

At 100 ms and 10 ms RTT, mean costs change as follows:

| Quantity | Legacy stopping | Completion reservation | Change |
| --- | ---: | ---: | ---: |
| Objective gain over WDR | 3.598% | 3.598% | Preserved |
| Median complete time | 97.06 ms | 85.10 ms | 12.32% lower |
| 95th-percentile complete time | 106.39 ms | 95.05 ms | Below the deadline |
| Dependent worker waves | 4.72 | 4.03 | 14.71% fewer |
| Request/reply messages | 75.56 | 64.44 | 14.71% fewer |
| Commit recipient messages | 2.00 | 2.00 | Same |
| Encoded protocol bytes | 15,581.06 | 13,364.94 | 14.22% fewer |
| Generated proposals | 167.39 | 141.28 | 15.60% fewer |
| Marginal-score entries | 14,322.69 | 12,027.47 | 16.03% fewer |
| Complete wall time minus injected waits, mean | 41.57 ms | 37.17 ms | 10.58% lower |
| First improvement, among improving calls | 27.22 ms | 27.15 ms | Essentially unchanged |

The unchanged first-improvement time and retained final objectives show where the saving occurs: less low-value work and waiting near the end. Each accepted batch still passes full-objective validation. Compact replies and one-wave refinement remain intact. Even with 44 additional bytes per deadline request, total traffic falls because fewer rounds are dispatched.

The reported non-wait time is elapsed local wall time, including validation and instrumentation; it is not processor utilization. Protocol bytes are actual encoder lengths and include all sent requests, replies and commit notices. There is no claim of GPU or live-network measurement.

![Completion tails with actual transport waits](deadline_completion.png)

## Preserved fixed-work behavior

Without a deadline and with zero RTT, all **486 snapshot-condition-replay comparisons** produce identical selected actions, generated and transmitted proposals, marginal-score counts and protocol bytes across the original local scheduler and the two new controllers. This checks that the new result comes from completion control rather than changing the objective or proposal family.

Across the 144 main fixed cases, with three replays:

| Method | Mean paired gain over WDR | Median complete time |
| --- | ---: | ---: |
| Unchanged WDR | 0.000% | 0.37 ms |
| Guarded marginal | 1.616% | 2.43 ms |
| Fast fixed portfolios and exchanges | 3.333% | 23.78 ms |
| Original local compact | 3.280% | 28.07 ms |
| Local with legacy transport control, no budget | 3.280% | 28.17 ms |
| Local with completion reservation, no budget | 3.280% | 28.59 ms |

The added controller has a small fixed-work overhead. Its advantage appears when a decision must finish through a delayed communication path. The original fast fixed method remains a useful quality/time baseline; the local family supplies lower interaction and a place to make deadline decisions.

![Fixed-work controls](fixed_quality_runtime.png)

## Full deadline grid and next improvement

| Deadline ms | RTT ms | Legacy timely | Legacy joint | Reserved timely | Reserved joint |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25 | 0 | 24/36 | 21/36 | 26/36 | 21/36 |
| 25 | 2 | 20/36 | 14/36 | 35/36 | 20/36 |
| 25 | 5 | 22/36 | 7/36 | 36/36 | 21/36 |
| 25 | 10 | 34/36 | 14/36 | 32/36 | 15/36 |
| 50 | 0 | 28/36 | 28/36 | 27/36 | 27/36 |
| 50 | 2 | 23/36 | 22/36 | 36/36 | 33/36 |
| 50 | 5 | 13/36 | 10/36 | 35/36 | 30/36 |
| 50 | 10 | 21/36 | 10/36 | 35/36 | 21/36 |
| 100 | 0 | 27/36 | 27/36 | 27/36 | 27/36 |
| 100 | 2 | 28/36 | 28/36 | 35/36 | 35/36 |
| 100 | 5 | 21/36 | 21/36 | 36/36 | 36/36 |
| 100 | 10 | 23/36 | 23/36 | 36/36 | 36/36 |

The full grid identifies two further improvements. With a tight 25 ms deadline, slower feedback leaves little time for a useful portfolio, so region admission and pilot selection matter more than additional refinement. With zero injected delay, the controller keeps searching near the deadline and its small return margin still permits late returns. Charging region construction and boundary preparation against the initial admission estimate, then reserving the observed return cost, should address this regime. A low-gain stopping rule could also remove late rounds that rarely improve the incumbent.

The finite-grid response is not monotone: at a 100 ms deadline, larger reserved RTTs lead the controller to perform fewer rounds and return earlier. The useful comparison is the resulting quality and service rate. In the 5 and 10 ms settings, this reduction preserves the full reference gain.

The accompanying [MU certificate study](../mu_lease/README.md) offers a complementary route to more permissive interaction requirements: reuse well-separated user groups for a certified duration, update their receiver locally and coordinate only when the grouping certificate needs renewal.

## Reproduce and verify

```powershell
python experiments/run_deadline_local_study.py run --out outputs/deadline_local
python experiments/run_deadline_local_study.py verify --out reports/deadline_local
python experiments/run_deadline_local_study.py plot --out reports/deadline_local
```

The saved verifier reconstructs **4,212 final solutions, 7,751 events, 12,860 rounds and 79,848 wire records**. It checks feasibility, full-objective values, accepted-batch gains, wait and commit ordering, actual packet lengths, all service tables and fixed-work equivalence. The current complete test suite passes **153 tests**, including 15 deadline-control tests and five MU-certificate tests.

[Raw calls](runs.csv) · [Lossless detailed traces](runs.jsonl.gz) · [Frozen snapshots](snapshots.json) · [Additional quality and work figure](latency_quality.png)
