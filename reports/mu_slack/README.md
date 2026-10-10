# Keep reuse savings as return margin

MU reuse gives the scheduler a choice: spend the saved refresh time on more search, or keep some of it so a useful schedule arrives earlier. This study adds a return reserve and a value gate to the existing local scheduler. The strongest outcome is **less interaction at essentially the same scheduling quality**, with a separate control for tight-deadline reliability.

At **100 ms / 5 ms RTT**, the combined rule retains **3.598%** mean gain over original WDR and **216/216** joint-service successes. Compared with the previous lease rule in this run, median completion falls from **67.69 to 53.43 ms** (21.1%), total bytes fall by **17.0%**, and dependent exchanges fall by **21.5%**. At **25 ms / 5 ms**, late calls fall from **37 to 1 out of 216**; this tighter operating point gives up some search gain to protect return.

[Mathematical mechanism](../../docs/18_reuse_slack_and_interaction_value.md) · [Previous completion and MU study](../completion_mu/README.md) · [Reproduction commands](../../experiments/README.md#reuse-margin-and-interaction-value)

## What changes

| Policy | MU coordination | Search and return control |
|---|---|---|
| Refresh each call | Renew all groups every call | Unchanged previous completion scheduler |
| Previous lease | Reuse certificates that cover the complete decision and use window | Unchanged previous completion scheduler |
| Return margin | Same lease rule | Separate MU tail from caller validation; retain half the estimated reuse saving |
| Margin + value gate | Same lease rule | Same return margin; stop later exchanges when their predicted or bounded gain is too small |

The new controls preserve candidate rewards, conflict matrices, objective functions, local proposal generation and compatible batch acceptance. All four policies are rerun together with independent caches. Their timing comparisons below come from this run.

**Quality** is the mean paired objective gain over original WDR on the same candidate model. **Joint service** requires complete return by the deadline, MU validity through return and use, and at least 95% of the fresh-reference improvement over SU-only WDR. The reference and SU initializer differ from original WDR; the large improvement over SU alone is not credited to this new controller. Each cell contains 216 calls: twelve instance-condition cases, three replays and six frames, including every cold first frame.

## Useful operating points

| Deadline / RTT (ms) | Policy | Gain over WDR | On time / 216 | Joint / 216 | Median ms | P95 ms | P99 ms | Bytes / call |
|---|---|---|---|---|---|---|---|---|
| 25 / 5 | Refresh each call | 1.636% | 202 | 102 | 22.82 | 25.04 | 25.76 | 2213 |
| 25 / 5 | Previous lease | 2.255% | 179 | 126 | 22.40 | 25.54 | 26.19 | 3198 |
| 25 / 5 | Return margin | 1.752% | 215 | 106 | 18.35 | 22.42 | 24.07 | 1767 |
| 25 / 5 | Margin + value gate | 1.680% | 215 | 102 | 18.16 | 21.48 | 23.72 | 1738 |
| 50 / 2 | Refresh each call | 3.485% | 199 | 194 | 46.84 | 50.22 | 50.59 | 12002 |
| 50 / 2 | Previous lease | 3.564% | 203 | 202 | 46.47 | 50.15 | 50.86 | 11518 |
| 50 / 2 | Return margin | 3.530% | 216 | 214 | 43.93 | 47.70 | 49.06 | 10799 |
| 50 / 2 | Margin + value gate | 3.516% | 215 | 212 | 41.38 | 47.98 | 48.89 | 9252 |
| 100 / 10 | Refresh each call | 3.576% | 204 | 203 | 93.15 | 100.19 | 101.44 | 12540 |
| 100 / 10 | Previous lease | 3.595% | 211 | 211 | 85.39 | 98.23 | 100.83 | 12242 |
| 100 / 10 | Return margin | 3.592% | 216 | 216 | 84.07 | 96.32 | 99.46 | 11841 |
| 100 / 10 | Margin + value gate | 3.576% | 215 | 214 | 74.23 | 96.71 | 99.59 | 9817 |

Three outcomes explain where each control is useful.

- **Tight return reliability:** at 25 ms / 5 ms, the combined rule raises on-time returns from 179 to 215, lowers P95 completion from 25.54 to 21.48 ms, and cuts total bytes by 45.7%. Mean gain over WDR falls from 2.255% to 1.680%, so this is a reliability-oriented operating point. Joint service falls from 126 to 102; improving return time alone does not satisfy the quality target.
- **Moderate budgets:** at 50 ms / 2 ms, the combined rule raises joint successes from 202 to 212, lowers median completion by 10.9%, and reduces bytes by 19.7% and exchanges by 24.3%. The return-margin control alone reaches 214 joint successes, making it the stronger reliability choice in this cell.
- **Slower interaction with useful search:** at 100 ms / 10 ms, the return-margin control reaches 216/216 joint successes versus 211/216 for the previous lease. Adding the value gate brings median completion down further, to 74.23 ms, with 19.8% fewer bytes and 24.8% fewer exchanges than the previous lease, while retaining 3.576% versus 3.595% mean gain. Joint service is 214/216.

At 100 ms / 10 ms, cold and warm calls are both visible. The return-margin control reaches 36/36 cold and 180/180 warm joint successes. The combined rule reaches 35/36 and 179/180, respectively; its warm median completion is 71.50 ms versus 84.79 ms for the previous lease.

![Complete-return tails across the RTT grid](mu/completion_tails.png)

## What the interaction gate adds

The return margin and value gate have different jobs. The margin protects compulsory work after search. The value gate removes later rounds whose small expected gain does not justify another exchange. The following cells isolate the gate by keeping the same new margin in both versions.

| Deadline / RTT (ms) | Policy | Gain over WDR | Joint / 216 | Median ms | Exchanges / call | Bytes / call | Score entries / call |
|---|---|---|---|---|---|---|---|
| 50 / 2 | Return margin | 3.530% | 214 | 43.93 | 3.574 | 10799 | 9304 |
| 50 / 2 | Margin + value gate | 3.516% | 212 | 41.38 | 2.819 | 9252 | 7525 |
| 50 / 5 | Return margin | 3.125% | 190 | 41.67 | 2.546 | 7554 | 6239 |
| 50 / 5 | Margin + value gate | 3.103% | 189 | 40.15 | 2.264 | 7020 | 5631 |
| 100 / 2 | Return margin | 3.598% | 216 | 53.57 | 4.250 | 14134 | 12443 |
| 100 / 2 | Margin + value gate | 3.598% | 216 | 42.42 | 3.333 | 11714 | 9751 |
| 100 / 5 | Return margin | 3.598% | 216 | 67.50 | 4.245 | 14092 | 12385 |
| 100 / 5 | Margin + value gate | 3.598% | 216 | 53.43 | 3.333 | 11714 | 9726 |
| 100 / 10 | Return margin | 3.592% | 216 | 84.07 | 3.764 | 11841 | 10452 |
| 100 / 10 | Margin + value gate | 3.576% | 214 | 74.23 | 2.912 | 9817 | 8135 |

Across all 538 calls in which a value gate actually stops search, the final ordered selection and objective exactly match the margin-only control. Of these stops, 535 use the historical estimate and three use the prepared-region bound; the stopping evidence in this run is zero or numerical-zero remaining gain. At 100 ms / 2 ms and 100 ms / 5 ms, all 216 paired selections in each cell also match the previous lease.

At 100 ms / 5 ms, the gate cuts median time by **20.9%**, total bytes by **16.9%**, exchanges by **21.5%** and score entries by **21.5%** relative to the margin-only control, with unchanged mean quality and joint service. At 100 ms / 10 ms, its incremental savings are **17.1% of bytes**, **22.6% of exchanges** and **22.2% of score entries**; the configuration records two fewer joint successes. Both misses occur in calls where the gate did not fire: one returns a lower search gain and one returns late.

At positive RTTs under the 25 ms budget, deadline admission leaves no later round for a value-gate stop. The gates also never fire at 50 ms / 10 ms, and are explicitly disabled at zero RTT. Differences between the two new controls in those cells arise from the measured timing and resulting admissions, not from a value-gate decision. The two mechanisms therefore contribute in different parts of the budget range.

![Total communication and dependent exchanges](mu/communication.png)

## Full slow-drift grid and the original service threshold

This table retains every tested budget/RTT cell. The first four result columns show joint-service counts for all four policies. The last two columns compare the previous lease with the combined rule.

| Deadline / RTT (ms) | Refresh joint / 216 | Lease joint / 216 | Margin joint / 216 | Margin + gate joint / 216 | On time: lease → combined | Gain: lease → combined |
|---|---|---|---|---|---|---|
| 25 / 0 | 175 | 179 | 179 | 181 | 201 → 215 | 3.038% → 2.869% |
| 25 / 2 | 131 | 157 | 138 | 138 | 191 → 216 | 2.636% → 2.101% |
| 25 / 5 | 102 | 126 | 106 | 102 | 179 → 215 | 2.255% → 1.680% |
| 25 / 10 | 72 | 95 | 72 | 72 | 207 → 216 | 0.997% → 0.000% |
| 50 / 0 | 211 | 203 | 214 | 216 | 203 → 216 | 3.595% → 3.598% |
| 50 / 2 | 194 | 202 | 214 | 212 | 203 → 215 | 3.564% → 3.516% |
| 50 / 5 | 175 | 188 | 190 | 189 | 212 → 215 | 3.188% → 3.103% |
| 50 / 10 | 167 | 176 | 177 | 177 | 213 → 214 | 2.765% → 2.675% |
| 100 / 0 | 216 | 216 | 216 | 216 | 216 → 216 | 3.598% → 3.598% |
| 100 / 2 | 216 | 216 | 216 | 216 | 216 → 216 | 3.598% → 3.598% |
| 100 / 5 | 216 | 216 | 216 | 216 | 216 → 216 | 3.598% → 3.598% |
| 100 / 10 | 203 | 211 | 216 | 214 | 211 → 215 | 3.595% → 3.576% |

![Joint deadline and quality service](mu/joint_service.png)

The largest tested RTT meeting **90% joint service** is:

| Deadline | Refresh each call | Previous lease | Return margin | Margin + value gate |
|---|---:|---:|---:|---:|
| 25 ms | None | None | None | None |
| 50 ms | 0 ms | 2 ms | 2 ms | 2 ms |
| 100 ms | 10 ms | 10 ms | 10 ms | 10 ms |

**This fixed-threshold diagnostic retains the previous lease's qualifying RTT range.** Equal-service delay tolerance additionally requires matching the baseline's quality and completion performance, as defined in the [interconnect formulation](../../docs/18_reuse_slack_and_interaction_value.md#equivalent-service-latency-and-bandwidth). At 50 ms / 5 ms, return margin reaches 190/216 joint successes (87.96%), versus 188/216 for the previous lease. Five additional successes would cross the declared threshold. At 25 ms / 10 ms, the fixed half-saving reserve admits no regional proposals and returns the MU-eligible WDR initializer. This preserves timely return but leaves clear room for a quality-aware reserve policy.

Sources: [all calls](mu/runs.csv), [all phases and conditions](mu/summary.csv), [qualifying RTTs](mu/tolerance_summary.csv).

## Equivalent service and interconnect requirements

The interconnect-design question fixes **the same scheduling quality and completion performance**, then asks how much RTT and bandwidth the algorithm needs. The analysis pairs every call with a previous-lease anchor, requires no objective decrease and no lower on-time fraction, and checks completion statistics against that anchor. The primary profile requires the mean, median, P95 and P99 together; single-statistic profiles explain different service contracts.

For the previous lease at **100 ms / 2 ms**, all 216 returned objectives are preserved by the new combined rule at both 2 ms and 5 ms RTT. All calls still meet the 100 ms deadline. The completion comparison is:

| Completion requirement | Anchor: previous lease, RTT 2 ms | Combined rule, RTT 5 ms | Largest qualifying tested RTT: previous → combined |
|---|---:|---:|---:|
| Mean | 53.00 ms | 56.40 ms | 2 → 2 ms |
| Median | 53.73 ms | 53.43 ms | 2 → 5 ms |
| P95 | 72.75 ms | 86.67 ms | 2 → 2 ms |
| P99 | 85.16 ms | 91.49 ms | 2 → 2 ms |
| All four together | All anchor limits | Only median passes | 2 → 2 ms |

Thus **the median-based service contract tolerates a slower interconnect**, while the contract preserving both average and tail performance does not yet allow a larger tested RTT. These are discrete tested points, with no interpolation. The full analysis retains every anchor and pass/fail condition instead of selecting the most favorable statistic. Across all sixteen anchors, neither new control expands the largest tested RTT under the profile requiring all four completion statistics.

At **100 ms / 5 ms**, previous lease and the combined rule return exactly the same ordered selection in all 216 paired calls. Mean encoded traffic falls from **14,114 to 11,714 bytes per decision**, a **17.0%** reduction. At a fixed offered rate of 100 decisions per second, this corresponds to **11.29 → 9.37 Mbit/s** of aggregate payload load. The decision rate is a design example, not measured scheduling throughput. The proportional load saving applies at any fixed rate.

Sources: [all 320 service frontiers](interconnect/service_frontier.csv), [all profile pass/fail conditions](interconnect/comparisons.csv), [paired objectives](interconnect/paired_objectives.csv), [payload loads](interconnect/payload_load.csv), and [definitions and fingerprints](interconnect/metadata.json).

This is a direct reduction in average payload bandwidth demand. A sufficient link rate also depends on bursts, routing, protocol overhead and serialization along the dependent message path. The [joint latency–bandwidth model](../../docs/18_reuse_slack_and_interaction_value.md#equivalent-service-latency-and-bandwidth) makes those costs part of the next experiment: hold service fixed and find feasible combinations of RTT and bandwidth.

## When MU reuse helps

The following controls retain a 50 ms deadline and 10 ms RTT. Channel directions are static, slowly drifting, or faster drifting; the prescribed per-user drift rates are 0, 0.0002 and 0.002 per millisecond.

| Trajectory | Policy | Refresh waves / call | Total exchanges / call | On time / 216 | Joint / 216 | Median ms |
|---|---|---|---|---|---|---|
| Static | Refresh each call | 1.000 | 2.069 | 206 | 170 | 42.77 |
| Static | Previous lease | 0.167 | 1.713 | 216 | 179 | 39.92 |
| Static | Return margin | 0.167 | 1.375 | 215 | 177 | 34.29 |
| Static | Margin + value gate | 0.167 | 1.366 | 216 | 178 | 33.97 |
| Slow | Refresh each call | 1.000 | 2.093 | 205 | 167 | 43.19 |
| Slow | Previous lease | 0.222 | 1.727 | 213 | 176 | 40.81 |
| Slow | Return margin | 0.222 | 1.407 | 214 | 177 | 34.56 |
| Slow | Margin + value gate | 0.222 | 1.407 | 214 | 177 | 33.98 |
| Faster | Refresh each call | 1.000 | 2.014 | 214 | 146 | 41.75 |
| Faster | Previous lease | 1.000 | 2.023 | 209 | 144 | 41.84 |
| Faster | Return margin | 1.000 | 2.005 | 215 | 145 | 41.90 |
| Faster | Margin + value gate | 1.000 | 2.009 | 215 | 142 | 41.70 |

Static groups amortize certification over the stream. With faster drift, every policy refreshes every frame, so the reuse-specific time saving disappears. The return reserve still separates compulsory tail work from optional search. Original candidate rewards and graph costs remain fixed; channel evolution changes MU authorization and receiver validation in this comparison.

![Drift controls](mu/drift_controls.png)

## Mathematical mechanism, cost and next improvement

The new inner reserve separates caller validation, the MU wrapper tail and retained savings:

```math
R_k=C+\widehat H_k+\frac{1}{2}\widehat S_k.
```

The MU tail estimate uses a declared cold cost and the same cache stream's past tail peak. The saving estimate includes certification work actually avoided and a refresh RTT only when the whole refresh exchange is avoided. Partial reuse does not claim a full saved RTT. Under the stated inner-duration and tail-coverage conditions, half the estimated saving becomes a complete-return margin. The [derivation](../../docs/18_reuse_slack_and_interaction_value.md#separate-the-two-return-costs) makes these conditions explicit.

After two completed worker waves, the gate compares predicted improvement with a cost proportional to RTT plus commit delay. It first uses recent accepted gains to avoid constructing an unpromising round. If construction proceeds, the sum of prepared regional bounds can stop a low-value dispatch. That second bound covers the current regional family; the history rule is an online opportunity prediction. Accepted updates still pass the original objective and feasibility check.

The remaining tail errors are concentrated enough to guide that next step. Across all 2,592 slow-drift calls per new policy, return margin has 11 late calls and the combined rule has 7. Every one has an actual MU tail above its prediction; caller validation also exceeds its reserve in 12 of these 18 calls, while inner-budget overrun occurs in only two. Fourteen are cold calls and seventeen use aggregate costs. A cold call has no reusable certificate and therefore no retained saving, making its initial tail estimate especially important.

The extra control history takes $`O(1)`$ time and storage per update; summing existing regional bounds takes $`O(J)`$. MU accounting adds $`O(n+G\log G)`$ work for $`n`$ candidates and $`G`$ distinct groups. Region-identity traces use up to $`O(r_{\max}Jm)`$ indices. The previous dense checks and bounded search retain their orders. Each call still allows at most four rounds, eight regions per round, fourteen candidates per region and forty proposals per round. A stopped wave removes actual work and wire payload without adding a feedback step.

These scalar controls and small irregular checks suit the CPU. Independent regional proposals and batched channel algebra retain their parallel structure. The measured gains come from fewer operations and exchanges; this study uses serial CPU execution.

The results point to three concrete improvements:

1. **Reserve around a minimum useful search quantum.** At very tight budgets, a fixed half-saving reserve can crowd out the first valuable batch. Keep an explicit tail floor, then choose the retained fraction jointly with the cost and likely gain of that first batch.
2. **Predict the tail by phase and size.** Distinguish receiver checks, dense objective validation and caller checks, using their own observed upper quantiles or cost envelopes. This can retain reliable coverage while releasing unnecessarily large reserves.
3. **Spend later exchanges on unresolved boundary opportunity.** The gate already removes low-return rounds at the same quality in the 100 ms / 2–5 ms cells. Combining regional bounds with predicted preparation and transport costs gives a direct route to allocating the remaining budget where it can move the quality target, particularly at 50 ms / 5 ms.

## Experiment and verification

Recorded on **2026-10-10 UTC**, with Python **3.14.3**, NumPy **2.5.3**, Windows 11 and serial NumPy execution. Worker and refresh RTTs are actual waits, with a half-RTT commit notice. Communication counts are encoded logical protocol bytes and exchanges; no live network or GPU measurement is used.

- **972 fixed-work calls:** all 54 preceding snapshots, three objective conditions and three replays, comparing the old completion kernel with the gate-disabled new kernel. All **486 pairs** match in selection, objective, bounded work and protocol accounting.
- **13,824 MU calls:** the same twelve timed case conditions and six-frame streams, with three replays and four independent policy caches. Slow drift contributes 10,368 calls; static and faster drift contribute 3,456. The 360 previous fresh-at-frame references are independently checked and never supplied to the algorithms.
- The deadline covers the algorithm and independent caller validation. Shared graph construction and trace serialization are outside this interval. Physical channel age equals prescribed frame start plus the current call's own elapsed time.

Independent reconstruction checks **14,796** returned objectives, **30,854** inner incumbent events, **38,600** round records and **296,019** wire records. The MU audit reconstructs **6,696** refresh exchanges, **95,217** fresh receivers and **2,304** separate cache streams. Every one of the **13,824** complete-return windows passes certificate coverage through actual complete return plus the 1 ms use interval. Frozen source and input hashes match. The full unit suite passes **221 tests**, including 17 new interaction-control tests and 16 MU-margin tests.

Evidence: [fixed summary](fixed/summary.csv), [fixed traces](fixed/runs.jsonl.gz), [fixed manifest](fixed/manifest.json), [MU manifest](mu/manifest.json), [fresh references](mu/references.jsonl.gz), and lossless MU trace shards [1](mu/runs_001.jsonl.gz), [2](mu/runs_002.jsonl.gz), [3](mu/runs_003.jsonl.gz).

```powershell
python experiments/run_mu_slack_study.py run-fixed --out outputs/mu_slack
python experiments/run_mu_slack_study.py run-mu --out outputs/mu_slack
python experiments/run_mu_slack_study.py verify --out outputs/mu_slack
python experiments/run_mu_slack_study.py plot --out outputs/mu_slack
```

The equal-service analysis reuses the same measured calls and independently checks 48,384 objective pairs, 1,120 profile comparisons and 320 service frontiers. It adds no new timed calls.

```powershell
python experiments/analyze_mu_interconnect.py analyze --source outputs/mu_slack/mu --out outputs/mu_slack/interconnect
python experiments/analyze_mu_interconnect.py verify --source outputs/mu_slack/mu --out outputs/mu_slack/interconnect
```

The earlier algorithms and studies remain available. This extension adds `slack_aware_scheduler.py` and `mu_slack_scheduler.py` as separate modules.
