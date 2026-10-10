# Fewer bits for the same scheduling service

**At a fixed 2 ms RTT, the new version needs 2 rather than 5 Mbit/s to match the current controller's service: 60% less bandwidth. At a fixed 2 Mbit/s, it tolerates a 10 rather than 5 ms RTT.** Both comparisons retain every paired scheduling objective and improve mean, median, P95 and P99 completion time under the same 100 ms budget.

The algorithm sends exact boundary statistics and regional change masks, then reserves the time needed to deliver and accept them. The original conflict-graph objective, local proposal generator, MU validity mechanism and earlier baselines are retained.

[Mathematical mechanism](../../docs/19_bandwidth_and_equal_service.md) · [Previous reuse-margin results](../mu_slack/README.md) · [Reproduction](../../experiments/README.md#finite-bandwidth-and-equal-service-interconnects)

## Same benefit, cheaper interconnect

Each row compares 216 paired calls on the same twelve instance-condition cases, three replays and six frames of the slow-drift trajectory. It includes all 36 cold first calls. The reference is the current controller using full messages; the new method combines compact messages and bandwidth-aware admission.

| Equal-service comparison | Mean ms | Median ms | P95 ms | P99 ms | On time / 216 |
|---|---|---|---|---|---|
| At 2 ms RTT: **5 → 2 Mbit/s** | 67.67 → **63.35** | 67.63 → **63.18** | 98.95 → **95.26** | 100.89 → **96.52** | 209 → **216** |
| At 2 Mbit/s: **5 → 10 ms RTT** | 78.84 → **70.95** | 86.90 → **76.23** | 97.21 → **94.61** | 98.67 → **96.99** | 216 → **216** |
| Together: **0 ms / 5 Mbit/s → 5 ms / 2 Mbit/s** | 74.38 → **67.57** | 83.24 → **75.60** | 96.77 → **96.25** | 98.85 → **98.09** | 216 → **216** |

In the bandwidth comparison, **all 216 objectives are exactly equal**, retaining **3.598% mean gain over original WDR**. Average total payload shrinks from **12,319 to 3,503 bytes per call**. Even on the slower link, serialization falls from **19.71 to 14.01 ms**. The average number of dependent exchanges is unchanged at **3.329**, so this result improves what each exchange carries rather than relying on fewer exchanges.

The larger-RTT comparison returns **203 equal and 13 better objectives**, with mean gain over WDR rising from **3.174% to 3.230%**. It doubles the largest qualifying tested RTT at the same link rate and service anchor. Ten milliseconds is the upper end of this experiment's RTT grid.

The combined comparison retains all 216 objectives and the same 3.598% gain while relaxing both link requirements. The existing value gate is disabled at zero RTT and active at positive RTT; its saved late rounds contribute to this operating point alongside the new encoding and budget control. The fixed-work experiment below isolates encoding itself.

![Equal-service operating points](equal_service_gains.png)

The main bandwidth result also passes all four completion measures separately for cold and warm calls. Cold on-time returns rise from **29/36 to 36/36**, with P99 falling from **101.93 to 96.98 ms**; warm P99 falls from **99.17 to 93.49 ms**. The combined zero-to-five-ms comparison passes the whole-stream criterion, while its cold median rises from 77.51 to 81.35 ms. These phase summaries remain in the data.

Across the full grid, **13 reference settings with positive mean WDR gain have a qualifying interconnect relaxation**. They yield 22 passing setting-to-setting comparisons: thirteen relaxing RTT only, six reducing bandwidth only and three relaxing both. All 64 reference anchors and their failed constraints are retained in the frontier files.

## The compression pays for itself on the link

The fixed-work experiment contains 486 pairs. Both formats preserve every selected schedule, original objective and proposal workload. Average proposals and marginal-score entries remain **145.685** and **9,813.642** per call.

| Fixed-work measure | Reference messages | Compact messages |
|---|---:|---:|
| Encoded bytes per call | 10,623.58 | **3,843.46** |
| Complete-call mean, ms | 32.4915 | 32.5010 |
| Complete-call median, ms | 31.3017 | 31.0843 |
| Complete-call P95, ms | 48.8025 | 48.4488 |
| Complete-call P99, ms | 69.8491 | 69.2028 |
| Encode + decode, ms | 4.0254 | 4.2301 |

The codec cuts traffic by **63.82%** with essentially unchanged mean complete-call cost in the no-delay control. Its own encode/decode stages add about **0.205 ms**, while other measured phases offset most of that change. The finite-bandwidth experiment measures the resulting end-to-end benefit directly.

![Fixed-work communication and computation](fixed_wire_cost.png)

## Separate encoding from admission

At a 100 ms deadline, 5 ms RTT and 5 Mbit/s, the two extra controls separate the mechanisms:

| Method | Gain over WDR | On time / 216 | Mean ms | P95 ms | P99 ms | Bytes / call |
|---|---|---|---|---|---|---|
| Current controller | 3.5100% | 215 | 71.71 | 97.13 | 98.86 | 10,507 |
| Bandwidth admission only | 3.5975% | 216 | 69.83 | 93.34 | 96.53 | 9,740 |
| Compact encoding only | 3.5979% | 216 | 65.31 | 94.50 | 96.04 | 3,445 |
| Compact + bandwidth admission | 3.5979% | 216 | 65.42 | 93.28 | 95.23 | 3,367 |

Compact encoding supplies most of the byte and mean-time reduction. Adding bandwidth admission to it improves P95 and P99 here while the mean changes from 65.31 to 65.42 ms. The admission rule's role is to protect delivery and return costs, not to make every CPU call faster.

## Where to improve next

The current representation gives the clearest gains on the slow-drift trajectory, where the local search can keep using MU certificates. Faster drift still improves on-time returns from **1,553/1,728 to 1,725/1,728** at matched settings, but each setting has some paired objective loss, so none passes the strict frontier. Static controls also remain in the report; they do not add a strict RTT/bandwidth relaxation on this grid.

Three changes are worth testing next: reconstruct resource deltas sparsely to reduce decoding work; price late interactions by their remaining serialized payload as well as RTT; and predict renewal and cold-return cost more closely when MU validity changes rapidly. These build on the same local proposal kernel and the same equal-service criterion. Unlimited-bandwidth controls keep the remaining CPU overhead visible.

## What changes

A region is sent once with its exact conditional values. A returned proposal identifies the regional bits that change, retains its original floating-point gain and is reconstructed before compatible packing. Static hard-model weights and repeated per-region fields can be omitted without changing the worker's problem. The new deadline control budgets the bytes that still have to pass through the link.

| Method | Boundary encoding | Admission includes serialization |
|---|---|---|
| Current controller | Reference format | No |
| Compact + bandwidth control | Compact format | Yes |
| Bandwidth-only ablation | Reference format | Yes |
| Codec-only ablation | Compact format | No |

All four use the same local search, quota policy, search caps, retained MU reserve and value gate. They all pay the same transport model: request delivery, worker execution, reply delivery, decoding and acceptance, followed by any commit notice. MU refresh samples channels after the request arrives and admits the decoded certificate after its reply arrives.

The reference format retains the preceding wire fields and adds the prepared objective value and gain bound required for an independent worker reconstruction. Both formats include explicit framing and actually decode messages before use. Earlier results remain in their own reports; all timing comparisons here come from this run.

## Experimental design

There are **30,348 measured calls**: 972 fixed-work calls and 29,376 calls under finite completion budgets. Frozen snapshots, channel trajectories and workload caps are reused from the preceding study. Fixed work uses 54 snapshots, three objective conditions, three replays and two codecs. The table below describes the finite-budget MU experiment.

| Setting | Values |
|---|---|
| Instance-condition cases | Default-C and Stretch; three trials each; hard and aggregate-cost objectives |
| Replays and frames | Three replays; six serial frames per stream, including every cold first frame |
| Slow drift | Same channel-direction envelope as the preceding MU study |
| Main deadlines | 25, 50 and 100 ms |
| Interaction RTT | 0, 2, 5 and 10 ms |
| Shared payload link | 2, 5 and 20 Mbit/s; unlimited-bandwidth control |
| Static and faster-drift controls | 50 ms deadline; 0 and 10 ms RTT; all four link rates |
| Two additional ablations | Slow drift; 50/100 ms deadlines; 5 ms RTT; 5/20 Mbit/s |
| Search cap | Four rounds, eight regions, fourteen actions per region, forty proposals per round, two pilot proposals, at most eight proposals per region |
| Packing cap | 4,096 compatible-pair checks per round |
| Execution | Serial CPU workers; actual waited link delays inside each complete call |

The link is one shared serialized ingress or broadcast path for an aggregated worker-pool phase. Every payload byte occupies it, including repeated commit copies. Each request and response phase pays half an RTT; propagation is not multiplied by the number of packets. A real unicast deployment would assign repeated bytes to the links carrying those copies. Link rates in this study describe the payload model, without network-stack headers.

**Completion** includes the full scheduler return and caller validation. **Quality** is evaluated in the original candidate model. Mean gain over WDR is useful context; the primary equal-service test is stricter: no paired returned objective may decrease beyond the numerical tolerance. Every cold call and failed cell remains in the saved data.

## The equal-service criterion

For each reference RTT and bandwidth setting, compare the same instances, replay indices and frame indices at the same deadline. A candidate point passes only when all of the following hold:

- Every paired objective is at least the reference objective, within a tolerance of $`10^{-8}`$.
- The on-time fraction is at least the reference fraction.
- Mean, median, P95 and P99 complete-call times are all no greater than the reference values.

The primary profile is `all_four`. Individual completion profiles explain which constraint is binding. A larger RTT at no higher bandwidth, or a smaller bandwidth at no smaller RTT, is an interconnect improvement. Increasing one requirement to relax the other remains a tradeoff. The frontier is the tested grid, without interpolation.

## Evidence files

- `fixed/runs.csv`, `fixed/summary.csv` and the fixed traces contain the no-deadline encoding comparison.
- `mu/runs.csv` and `mu/summary.csv` retain the finite-budget calls and all cold/warm summaries.
- `mu/frontier_comparisons.csv` retains each paired-quality, deadline and completion check, including failed conditions.
- `mu/service_frontier.csv` records all qualifying grid points and their nondominated subset for each anchor.
- Per-case compressed traces preserve actual packets, phase timings, decoded proposals, accepted updates and MU validity evidence.
- Manifests identify frozen execution sources and data artifacts. Verification reconstructs objectives, feasibility, packet contents, transfer waits, receiver checks, complete use windows and the equal-service frontier.

Independent reconstruction reproduced every saved objective and frontier table. All **29,376 complete return-and-use windows** passed the independent validity check. The fixed-work verifier also confirmed all **486 exact-equivalence pairs**.
