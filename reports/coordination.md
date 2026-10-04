# Multi-cell coordination: the complete budget response

The extension asks what a cell gains by seeing only part of its neighbors' decisions. It compares local WDR, a centralized WDR reference, boundary-graph price feedback, and occupancy-mask coordination. [Mathematics and message definitions](../docs/06_extensions_and_research_directions.md) explain their different information and update rules. The [evaluation caveats](../docs/04_evaluation.md#exploratory-multi-cell-extension) are part of this result.

The recorded run covers **all five budgets**, four schemes, two seeds and 24 slots: 960 raw rows. The recorded cross-cell hard-conflict counter is zero, but that counter only increments in the `hard_binary` branch: its zero value in this higher-order run does not independently verify cross-cell hard feasibility. Sources: [full summary](tables/distributed-c_distributed_summary.csv), [per-instance rows](tables/distributed-c_distributed_raw.csv), and [execution manifest](../experiments/run_manifest.json).

| Distributed budget | Graph objective | Mask objective | Graph bytes | Mask bytes | Graph rounds | Mask rounds |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 231.549 | 214.043 | 0 | 0 | 0 | 0 |
| 512 | 231.549 | 214.043 | 0 | 0 | 0 | 0 |
| 2,048 | 231.173 | 214.043 | 1,682.0 | 0 | 1 | 0 |
| 8,192 | 234.861 | 214.043 | 7,735.3 | 4,992 | 1 | 2 |
| 32,768 | 237.391 | 214.043 | 21,175.3 | 4,992 | 2 | 2 |

The local objective is 231.549 and the uncapped central reference is 235.472 at every budget. They are repeated reference outcomes, not five independent experiments. Communication counts are modeled bytes, not measured network traffic. The budget changes both available information and effective rounds; this is not a controlled comparison of representation alone.

![Full budget response](figures/coordination_budget_response.png)

At 2,048 bytes the graph method's mean objective is **0.376 below local WDR**. At 8,192 it is 3.312 above local, and at 32,768 its 237.391 objective is **1.919 above the central heuristic**. This is possible because central WDR is not an optimum or an upper bound. The original clipped `quality_gap_to_centralized` field hides negative gaps; use signed objective differences when assessing these cases.

The mask objective is unchanged even when messages become available. With two synchronous rounds, occupancy-based reselection may revisit a previous selection; the recorded equality alone does not prove a general period-two cycle. At zero budget, its difference from local WDR already includes a different local solver. Therefore the graph–mask objective gap cannot be attributed entirely to richer communication.

## Boundary size and communication thresholds

![Boundary size and effective rounds](figures/coordination_boundary.png)

Graph messages use high-weight PUSCH candidate shortlists and relations between exported candidates. The word boundary refers to exported information, not simulated geographic cell-edge users. Vertex counts include repeated directed-neighbor exports. Masks instead communicate fixed-length occupancy arrays, so their graph-specific vertex/edge columns are zero even when bytes and messages are nonzero.

At 2,048 bytes, graph exports average 48 vertices and 9.125 relations with 24 messages. At 8,192 they average 184.5 vertices and 114.458 relations, still with 24 messages and one effective round. At 32,768 there are 48 messages and two rounds. The mask scheme first fits a complete round in the shown grid at 8,192 bytes and sends 48 messages over two rounds. Budget feasibility uses the implemented fixed size model.

## What the latency comparison measures

`compute_ms` times serial Python selection work. `coordination_latency_ms` adds 0.35 ms per effective round; `total_latency_ms` is their sum. Graph construction, candidate generation, message construction and physical transmission are excluded. At 8,192 bytes, the recorded totals are 2.086 ms for graph coordination and 3.163 ms for masks. These are partial CPU-plus-model values and do not establish deadline satisfaction or live network latency.

The scoring omits within-cell soft penalties, differs from selection pressure in its MU factor, and applies the aggregate sharing cost across all cells, including non-neighbors. These are present prototype limitations. A matched-objective experiment, aligned local solvers, real serialization, and measured communication would be required to isolate a general coordination advantage.

## Retained efficiency and reference-gap fields

For each instance, let $F$ be the scheme's score, $F_L$ its local-WDR reference, $F_C$ its central-WDR reference, $B$ modeled bytes, and $T$ the partial latency in milliseconds. The remaining derived CSV fields are:

| Field | Per-instance definition | Reading limitation |
|---|---|---|
| `objective_gain_over_local` | $F-F_L$ | Signed score change; can be negative |
| `quality_gap_to_centralized` | $\max(0,F_C-F)/\lvert F_C\rvert$ if $\lvert F_C\rvert>10^{-9}$; otherwise zero | Clipping hides scores above the heuristic reference |
| `objective_per_kb` | $F/\max(1,B/1024)$ | Uses KiB despite the field name; the one-KiB floor makes zero-byte scores finite |
| `objective_gain_per_ms` | $(F-F_L)/\max(10^{-9},T)$ | Uses partial modeled latency, not complete network execution time |

Summary values average these per-instance ratios; they need not equal ratios of the displayed summary means. The artificial denominators and surrogate objective make these exploratory descriptors, not calibrated radio or communication-efficiency measures. In particular, the local row's finite `objective_per_kb` does not represent a measured return per communicated byte.

The original budget, boundary and latency figures remain in the [complete earlier-results collection](baseline/README.md); their conclusions are subject to the same qualifications.
