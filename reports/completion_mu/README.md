# Complete decisions and reusable MU groups

The useful decision is the one that arrives with enough quality before its deadline. This study improves two parts of that process: admitting all remaining work before starting it, and reusing MU group authorization while spatial compatibility remains certified.

The completion controller returns on time in **432/432** timed calls, compared with **412/432** for the previous RTT-reserving controller and **271/432** for the legacy stopping rule in the same run. At a **25 ms deadline and 10 ms RTT**, mean gain over WDR rises from **0.43% to 2.00%** relative to the previous controller. Completed regional prefixes make useful search possible inside that short window.

In the integrated MU comparison at **100 ms / 10 ms**, reuse reduces whole-stream median completion from **92.26 to 85.49 ms**, total exchanges by **13.35%**, and total bytes by **3.02%**. The warm calls achieve **180/180** joint service while retaining the previous quality.

[Mathematical mechanism and complexity](../../docs/17_completion_budgets_and_mu_leases.md) · [Earlier deadline study](../deadline_local/README.md) · [MU certificate foundation](../mu_lease/README.md)

## 1. Budget construction, preparation and return work

The controller checks remaining time before constructing each region and before preparing its boundary. A completed prefix can proceed to workers when another region would no longer fit. Safe clock checks preserve hard-blocker closure during region growth and use singleton cliques when the local gain bound must stop tightening. Worker RTT, acceptance, commit delivery, result packaging and caller validation share the same completion budget.

Without a deadline, **486 matched case/replay combinations retain exactly the earlier local selections, computation counts and communication**. On the 144 main case conditions, all three local versions retain **3.279865%** mean improvement over WDR. Their median complete times are **27.45 ms** for the original local rule, **27.76 ms** for the previous deadline rule and **27.73 ms** for the new controller. The change targets completion under a deadline while preserving the fixed-work algorithm.

### All tested deadlines and RTTs

Joint service means returning on time while retaining at least 95% of the original local rule's fixed-work improvement over WDR. Every cell contains 36 calls: twelve instance-condition cases and three replays. Zero-reference-gain cases remain in the denominator.

| Deadline ms | RTT ms | Legacy joint service | Previous reserves | Full-stage completion | New timely returns |
|---:|---:|---:|---:|---:|---:|
| 25 | 0 | 24/36 | 24/36 | 30/36 | 36/36 |
| 25 | 2 | 7/36 | 22/36 | 21/36 | 36/36 |
| 25 | 5 | 9/36 | 20/36 | 20/36 | 36/36 |
| 25 | 10 | 11/36 | 14/36 | 18/36 | 36/36 |
| 50 | 0 | 23/36 | 33/36 | 36/36 | 36/36 |
| 50 | 2 | 24/36 | 35/36 | 36/36 | 36/36 |
| 50 | 5 | 16/36 | 30/36 | 30/36 | 36/36 |
| 50 | 10 | 9/36 | 22/36 | 24/36 | 36/36 |
| 100 | 0 | 26/36 | 32/36 | 36/36 | 36/36 |
| 100 | 2 | 24/36 | 36/36 | 36/36 | 36/36 |
| 100 | 5 | 24/36 | 36/36 | 36/36 | 36/36 |
| 100 | 10 | 23/36 | 36/36 | 36/36 | 36/36 |

![Joint deadline and quality service](joint_service.png)

The completion controller keeps every tested return within its budget. At 50 ms it achieves full joint service through the 2 ms RTT setting; at 100 ms it does so through 10 ms. The largest tested RTT meeting the 90% joint-service target remains 2 ms and 10 ms respectively, while the new rule also removes the previous controller's zero-RTT tail failures. The 25 ms budget remains a useful quality-versus-responsiveness operating point rather than meeting that service target.

### Tail time and returned quality

These values compare the previous RTT-reserving controller with full-stage completion. Quality is the mean per-call percentage improvement over unchanged WDR; timing is measured through independent caller validation.

| Deadline / RTT ms | On-time returns, previous → new | Gain over WDR, previous → new | P95 completion ms, previous → new |
|---|---:|---:|---:|
| 25 / 0 | 29/36 → 36/36 | 3.177% → 3.299% | 26.27 → 23.15 |
| 25 / 10 | 32/36 → 36/36 | 0.425% → 1.999% | 25.27 → 24.05 |
| 50 / 0 | 33/36 → 36/36 | 3.598% → 3.598% | 50.05 → 47.95 |
| 50 / 2 | 36/36 → 36/36 | 3.576% → 3.598% | 48.31 → 47.45 |
| 100 / 0 | 32/36 → 36/36 | 3.655% → 3.631% | 100.42 → 98.00 |
| 100 / 10 | 36/36 → 36/36 | 3.598% → 3.598% | 93.81 → 93.31 |

![Completion tails against each deadline](deadline_completion.png)

### Computation and communication

The new rule adds no protocol fields to the preceding deadline request. Earlier work admission changes how many regions and proposals actually run. Mean costs below include complete calls from the same paired experiment.

| Deadline / RTT ms | Controller | Protocol bytes | Worker waves | Scored candidate entries | Compute excluding injected waits, ms |
|---|---|---:|---:|---:|---:|
| 50 / 2 | Legacy | 14,189 | 4.278 | 12,885 | 36.95 |
| 50 / 2 | Previous reserves | 12,990 | 3.917 | 11,697 | 34.78 |
| 50 / 2 | Full-stage completion | 12,814 | 4.139 | 11,347 | 34.54 |
| 100 / 10 | Legacy | 15,903 | 4.778 | 14,526 | 41.07 |
| 100 / 10 | Previous reserves | 13,186 | 4.000 | 11,988 | 36.63 |
| 100 / 10 | Full-stage completion | 13,610 | 4.250 | 12,211 | 37.14 |

At 50 ms / 2 ms, the new controller improves joint service while reducing score work and bytes relative to the previous rule. At 100 ms / 10 ms, both reserve-based controllers already retain the same 3.598% quality gain; the new prefix policy dispatches some additional small waves. Suppressing these low-value late waves is a concrete next improvement for communication efficiency.

Sources: [all calls](runs.csv), [condition summaries](summary.csv), [service summary](service_summary.csv), [tested delay tolerance](tolerance_summary.csv), [lossless traces](runs.jsonl.gz), [manifest](manifest.json).

## 2. Reuse MU compatibility across scheduling calls

A group certificate authorizes the original MU2 action while a bound on channel-direction drift keeps its Gram matrix sufficiently conditioned. The lease must cover the deadline and a 1 ms use interval. Missing or expiring groups are refreshed in one batch; groups with enough remaining lifetime need no remote renewal. The solver retains the original reward and conflict model, and a fresh local zero-forcing receiver is checked at use time.

The comparison uses two policies around the same completion scheduler: **refresh every call** and **reuse valid leases**. Both compute the single-user WDR fallback, perform the same final receiver checks and have the same four-round search cap. The main slow-drift trajectories have six calls 150 ms apart. Each policy owns its own cache, and all whole-stream numbers include the first certification.

### Quality retained with fewer exchanges and faster completion

At a **100 ms deadline and 10 ms RTT**, the mean original-objective gain over full-candidate WDR stays near 3.6%, while lease reuse cuts median completion by **7.34%**, total dependent exchanges by **13.35%** and total logical bytes by **3.02%**. The specific refresh component falls by **75% in exchanges** and **82.69% in bytes**.

| Metric, all 216 calls per policy | Refresh every call | Reuse valid leases |
|---|---:|---:|
| Gain over original WDR | 3.595% | 3.581% |
| Gain over SU-only WDR | 38.818% | 38.803% |
| Median complete time, ms | 92.26 | 85.49 |
| P95 complete time, ms | 99.72 | 97.32 |
| P99 complete time, ms | 100.52 | 99.84 |
| Total dependent exchanges / call | 4.509 | 3.907 |
| Refresh exchanges / call | 1.000 | 0.250 |
| Total logical bytes / call | 12,720 | 12,336 |
| Refresh bytes / call | 1,121.0 | 194.1 |
| On-time returns | 208/216 | 214/216 |
| Joint service | 208/216 | 213/216 |

Dependent exchanges count refresh and worker request/reply waves. One-way commit notices are recorded separately; their time, messages and bytes are included in complete time and total protocol cost.

The approximately 38.8% advantage over SU-only WDR comes from retaining useful MU actions as well as local scheduling. It is not the incremental gain of lease reuse. The direct algorithmic increment is the paired reduction in interaction and completion cost at essentially the same returned objective.

### Cold initialization and subsequent reuse

The same 100 ms / 10 ms setting, split without dropping the first call:

| Phase | Policy | Calls | Joint service | Median ms | Refresh waves / call | Total bytes / call |
|---|---|---:|---:|---:|---:|---:|
| First call | Refresh | 36 | 34/36 | 92.91 | 1.000 | 12,758 |
| First call | Lease | 36 | 33/36 | 90.42 | 1.000 | 12,622 |
| Following five calls | Refresh | 180 | 174/180 | 92.13 | 1.000 | 12,712 |
| Following five calls | Lease | 180 | 180/180 | 83.61 | 0.100 | 12,279 |
| All calls | Refresh | 216 | 208/216 | 92.26 | 1.000 | 12,720 |
| All calls | Lease | 216 | 213/216 | 85.49 | 0.250 | 12,336 |

The warm lease calls retain **3.597866%** mean gain over full-candidate WDR and achieve **180/180** joint service, compared with **174/180** for repeated refresh. Their median completion is **83.61 ms** versus **92.13 ms**. Cold calls still pay for authorization; this is why the whole-stream comparison remains the primary result.

![Refresh and complete-protocol costs](mu/mu_communication.png)

### Full slow-drift grid and delay tolerance

MU joint service requires timely return, a valid selected MU schedule, and at least 95% of the common fresh-eligibility reference improvement over SU-only WDR. This reference is computed at each nominal frame start with the original four-round local policy. It differs from the full-candidate WDR-relative reference used in the budget-only comparison above.

Each cell contains **216 calls per policy**, including cold starts. In every arrow below, the left value is repeated refresh and the right value is lease reuse.

| Deadline ms | RTT ms | Timely calls, refresh → lease | Joint service, refresh → lease | Gain over original WDR, refresh → lease |
|---:|---:|---:|---:|---:|
| 25 | 0 | 207 → 209 | 181 → 188 | 3.040% → 3.097% |
| 25 | 2 | 174 → 198 | 134 → 164 | 2.649% → 2.771% |
| 25 | 5 | 210 → 182 | 101 → 123 | 1.603% → 2.183% |
| 25 | 10 | 216 → 205 | 72 → 98 | 0.000% → 1.104% |
| 50 | 0 | 208 → 211 | 207 → 211 | 3.575% → 3.598% |
| 50 | 2 | 198 → 205 | 197 → 204 | 3.563% → 3.576% |
| 50 | 5 | 206 → 210 | 184 → 191 | 3.104% → 3.208% |
| 50 | 10 | 208 → 216 | 174 → 179 | 2.784% → 2.782% |
| 100 | 0 | 216 → 216 | 216 → 216 | 3.598% → 3.598% |
| 100 | 2 | 215 → 216 | 215 → 216 | 3.598% → 3.598% |
| 100 | 5 | 216 → 216 | 216 → 216 | 3.598% → 3.598% |
| 100 | 10 | 208 → 214 | 208 → 213 | 3.595% → 3.581% |

![MU joint service over the tested RTT grid](mu/mu_joint_service.png)

At **50 ms / 10 ms**, lease reuse returns on time in **216/216** calls versus **208/216**, and lowers P95 completion from **49.49 to 45.90 ms**, with practically unchanged mean objective gain. At **25 ms / 5 ms**, saved refresh time supports more search: joint service rises from **101 to 123 calls**, while on-time returns fall from **210 to 182** and total bytes rise. This identifies a useful next control: spend only part of a saved refresh budget on refinement and retain the rest as return-time margin.

Using a 90% joint-service target, both policies' largest qualifying tested RTT is **2 ms at a 50 ms deadline** and **10 ms at a 100 ms deadline**; neither qualifies at 25 ms. Lease reuse improves reliability and completion within that range. At 50 ms / 5 ms, it reaches **88.43%** joint service versus **85.19%**, close to the next tested service level. The [delay table](mu/tolerance_summary.csv) records qualifying points without interpolating between them.

### Compatibility lifetime determines the reuse opportunity

The following controls use a 50 ms deadline and 10 ms RTT. The per-user drift bounds are zero, 0.0002 and 0.002 per millisecond for static, slow and faster trajectories respectively.

| Channel trajectory | Policy | Refresh waves / call | Total exchanges / call | Joint service / 216 | Gain over SU WDR |
|---|---|---:|---:|---:|---:|
| Static | Refresh | 1.000 | 2.093 | 173 | 37.731% |
| Static | Lease | 0.167 | 1.727 | 180 | 37.899% |
| Slow | Refresh | 1.000 | 2.069 | 174 | 37.835% |
| Slow | Lease | 0.222 | 1.769 | 179 | 37.833% |
| Faster | Refresh | 1.000 | 2.009 | 145 | 24.823% |
| Faster | Lease | 1.000 | 2.019 | 141 | 24.900% |

With static groups, lease initialization is amortized over all six calls. With faster drift, the next frame falls outside the reusable horizon and both policies refresh every call. The certificate therefore connects the communication policy to actual compatibility persistence. All candidates retain their original rewards; changing channel directions changes authorization and receiver checks in this experiment, not a reestimated physical-layer rate.

Sources: [MU calls](mu/runs.csv), [all phase and drift summaries](mu/summary.csv), [lossless traces](mu/runs.jsonl.gz), [fresh references](mu/references.jsonl.gz), [manifest](mu/manifest.json), [complete-return certificate check](mu/completion_windows.json).

## 3. Mathematical mechanism and next improvements

The combined mechanism has two time scales. Regional search works within a decision deadline. A MU group can remain certified across several such deadlines. Group membership is reused while local receiver updates keep using current channel directions; the original conflict graph continues to rule out incompatible joint actions.

Three improvements follow directly from the measurements:

1. **Retain some saved refresh time as completion margin.** Tight MU budgets still expose the cost of fresh receiver checks and outer return work. The 50 ms / 5 ms case is a useful next target for clearing the 90% joint-service threshold.
2. **Avoid low-value extra worker waves.** The current completed-prefix policy can dispatch an additional small batch. A gain-per-exchange admission rule could keep its quality advantage while reducing total interaction, especially after the previous controller already finds the same schedule.
3. **Cache structure and batch group arithmetic.** Original dense model checks, SU fallback construction and principal-submatrix extraction are measured costs. Reuse stable model structure and validate channel normalization once per refresh batch to remove repeated work. Group expiry checks and small irregular searches favor the CPU; independent regional work and batched channel arithmetic retain the useful parallel structure.

The new controller preserves the existing worst-case search orders and finite round, region, proposal and packing caps. Its scalar admission checks reduce work that cannot finish. The [complexity derivation](../../docs/17_completion_budgets_and_mu_leases.md#delay-tolerance-and-computational-structure) includes full candidate scans, dense aggregate-cost preprocessing, subproblem extraction, certification and final receive-combiner solves.

## Experiment and verification

Recorded on **2026-10-10 UTC**, using Python **3.14.3**, NumPy **2.5.3**, Windows 11 and serial CPU execution. The manifests include processor details, seeds, all settings and source/artifact hashes. Worker and refresh RTTs are actual waits; encoded logical messages are measured, with no live network or GPU run.

- **3,240 budget calls:** all 54 previous snapshots; 1,944 fixed-work calls and 1,296 timed calls. Main snapshots and separate eight-/sixteen-block controls remain distinguishable.
- **6,912 MU calls:** the same twelve timed instance-condition cases, three replays and six frames per stream. The slow trajectory supplies 5,184 calls; static and faster trajectories supply 1,728 controls. All 360 fresh-eligibility references are saved separately.
- Fixed-work and MU local schedulers use at most four rounds, with at most eight regions of fourteen actions and a total regional quota of forty per round (at most 160 proposals over four rounds). Budget-only timed calls retain the preceding 64-round cap. Both renewal policies receive identical limits and independent caches.
- Complete timing includes the algorithm and independent caller validation. Shared graph construction and disk serialization are outside that interval. Physical channel age is each prescribed frame start plus that call's own elapsed time.

Independent reconstruction checks all **10,152** returned objectives, **486** fixed-work equivalences, **20,611** incumbent-state events, **29,598** round records and **228,355** wire records. The MU check also reconstructs **4,536** refresh exchanges and **47,695** fresh receivers. A separate check evaluates every selected group's certificate through **actual complete return plus the 1 ms use interval**: all **47,695** group records pass, including **233** late MU calls, with no change to recorded validity or joint-service classifications. This supplements the runtime check at its final validation checkpoint.

The complete unit suite passes **188 tests**, including sixteen new completion-budget tests and nineteen MU lease tests.

Reproduce in a fresh output directory:

```powershell
python experiments/run_completion_mu_study.py run-budget --out outputs/completion_mu
python experiments/run_completion_mu_study.py run-mu --out outputs/completion_mu
python experiments/run_completion_mu_study.py verify --out outputs/completion_mu
python experiments/verify_mu_completion_windows.py --out outputs/completion_mu/mu
```

The original schedulers and recorded studies remain available. This follow-up adds `completion_budget_scheduler.py` and `mu_lease_scheduler.py` as separate modules.
