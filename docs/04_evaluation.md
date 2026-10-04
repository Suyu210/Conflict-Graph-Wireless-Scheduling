# Evaluation design

The experiments ask how candidate-action constraints and selection rules affect feasible scheduling, objective value, and computation on small synthetic instances. Commands, fixed configurations, and output locations are in the [experiment guide](../experiments/README.md); verified observations and figures belong in the [results report](../reports/README.md).

## Questions and controls

| Question | Comparison | Evidence required |
|---|---|---|
| Do the implementations respect the modeled hard constraints? | All four heuristics in each condition | Check every raw row's hard-conflict count, rather than only the rounded mean; unit tests exercise PRB and shared-user constraints. |
| What quality does a heuristic lose on small hard instances? | Toy hard-binary instances against exact MWIS | Exact-reference coverage, per-instance objective gaps, and the aggregate gap. |
| Does the selection rule matter under a common feasible set? | Weight Greedy, Mask Matrix, and WDR in hard-binary instances | Objective, throughput surrogate, fairness, and solver time on the same candidates. Weight Greedy and Mask Matrix use equivalent hard exclusion and ordering here, so their agreement is a consistency check. |
| What changes when PRB overlap becomes a cost? | Hard-binary, soft-interference, and higher-order conditions | Report base utility, pair penalty, higher-order penalty, and their net objective separately. Mask Matrix continues to prohibit all PRB overlap. |
| Does temporal reuse reduce graph construction work? | Full and incremental construction with the same reuse stream | Equality of graph matrices and scheduling metrics; relation evaluations, cache hits, and graph-build time. |
| What does limited neighbor information change? | Local, centralized, boundary-graph, and PRB-mask schemes | Separate exploratory multi-cell results, measured computation, modeled communication cost, and explicit comparison limitations. |
| How do workload structure and CPU cost differ? | All available algorithms across twelve retained configurations | Separate abstract operation categories, overlapping direct count views, three CPU replays, and uncalibrated affinity proxies; no GPU timings are inferred. |

The four single-cell heuristics receive the same candidate list in each seed and slot. No model is trained, so there is no train/test split. Presets provide controlled synthetic examples rather than held-out evidence of performance on real radio networks.

## Inputs, seeds, and aggregation

The single-cell pipeline in [`experiment.py`](../rrmbg/experiment.py) uses NumPy generators seeded by the integers `0, ..., seeds - 1`. A user state is sampled once per seed and kept fixed across its slots. Candidate intervals are sampled for each slot; candidate weights and rate surrogates depend on that user state and the sampled interval length. The generator is described in the [data guide](../data/README.md).

The core evaluation uses these existing presets:

| Preset | Users | PRBs | Slots per seed | Seeds | Purpose |
|---|---:|---:|---:|---:|---|
| `toy` | 5 | 12 | 10 | 1 | Small hard-instance exact reference |
| `default-c` | 20 | 52 | 50 | 3 | Condition comparison and construction reuse |
| `distributed-c` | 7 cells, 8 users each | 52 per cell | 24 | 2 | Exploratory coordination extension |

The complementary computation suite also includes `default-a` (10 users, 24 PRBs, 30 slots, three seeds), all three Default-C full/incremental reuse comparisons, and the toy incremental exact case. It replays fixed inputs three times for CPU observations and records a separate deterministic profile. [The computation protocol](05_computational_structure.md) defines this suite, its separate provenance, and its timing limitations.

For the single-cell condition comparison, keeping all other settings fixed gives the same candidate streams. For the reuse comparison, both constructors use `candidate_reuse_probability = 0.8`. This is the probability of replacing each newly generated candidate with the previous slot's candidate at the same list position, including its interval, users, channel, weight, and rates. It is not a guaranteed observed cache-hit fraction; even a freshly sampled shape can match a previous one. The initial slot has no cache history.

Raw CSVs retain `seed`, `slot`, and `algorithm`. Each single-cell summary is the arithmetic mean of finite metric values over all seed-slot rows for an algorithm: 10 rows for toy, or 150 for Default-C. The summary function groups only by algorithm, so files from different conditions or construction modes must not be pooled into one call. Distributed summaries group by scheme and budget, averaging 48 seed-slot observations per group.

Slots within a seed share user state, and reuse introduces further temporal dependence. These means are descriptive; 150 slots are not 150 independent channel realizations. The three-seed experiment is too small to support broad statistical significance claims. A mean of per-slot ratios, including exact gaps or fairness, is generally different from a ratio computed from pooled totals.

## Single-cell metrics

For selected candidates $S$, candidate utility $w_i$, symmetric pair cost $p_{ij}$, and $m_r(S)$, the number of selected PUSCH candidates covering PRB $r$, the evaluator records

$$
B(S)=\sum_{i\in S}w_i,\qquad
P(S)=\sum_{i<j,\ i,j\in S}p_{ij},\qquad
H(S)=\lambda_H\sum_r\max(0,m_r(S)-\tau)^2.
$$

`base_objective` is $B$; `soft_penalty` is $P$; `higher_order_penalty` is $H$ only in the higher-order condition and zero otherwise. The reported `objective` is $B-P-H$. In hard-binary instances both penalties vanish. Each MU2 candidate contributes one to $m_r$, although it serves two users.

| CSV field | Meaning |
|---|---|
| `throughput` | Sum of selected PUSCH rate surrogates across their served users. PUCCH contributes no throughput. These values have no calibrated bit/s units. |
| `utilization` | Fraction of PRBs covered by at least one selected candidate, including PUCCH. |
| `spatial_reuse` | Sum of selected candidate interval lengths divided by the number of PRBs. It counts candidate occupancy, including PUCCH, and does not multiply MU2 occupancy by two. It may exceed one. |
| `jain_fairness` | $(\sum_u r_u)^2/(U\sum_u r_u^2)$ over all configured users, including unserved users with zero throughput; defined as zero if total throughput is zero. It is per-slot fairness, not long-run service fairness. |
| `conflict_count` | Number of selected unordered pairs joined by a hard edge under the active condition. Zero certifies modeled pairwise feasibility only. |
| `selected_count`, `selected_mu2` | Counts of selected actions and selected two-user PUSCH actions. |
| `exact_gap` | Per-instance $\max(0,F^*-F)/F^*$ when a positive exact reference exists; otherwise absent from finite-value summaries. |

Exact MWIS maximizes additive utility under hard edges. It supplies an optimality reference only for the hard-binary objective and only on instances within the candidate-count limit. Report the number of exact rows; silently omitted large instances cannot be treated as exact comparisons.

Soft-interference and higher-order conditions use the same pair model. The solvers do not use $H(S)$ in their decisions, so identical streams produce identical selections in these two conditions. Their objective difference measures a post-selection congestion cost; it does not demonstrate optimization of that cost. WDR's pair pressure is also a selection heuristic, not the exact marginal gain of the penalized objective.

## Timing and incremental construction

`runtime_ms` measures one solver call with `perf_counter`, including that solver's setup. `graph_build_ms` separately measures construction of the common pair model; the same value is repeated on each algorithm row for a slot. Candidate generation, user-state generation, metric evaluation, file writing, and plotting are excluded from both. Solver times are single CPU observations in a fixed execution order, with no warm-up or repeated timing protocol. They support a local implementation comparison, not a real-time scheduling deadline or general hardware speed claim.

Incremental construction caches pair relations for matching candidate shapes. It still scans all unordered pairs and allocates dense matrices. `graph_pair_evals` counts fresh relation calculations; `graph_pair_reused` counts cached pair lookups. A decrease in evaluations need not yield a proportional decrease in time or memory. Compare full and incremental runs by matched seed-slot-algorithm rows, excluding timing and construction counters from the metric equality check.

Cache validity assumes fixed correlation values during a seed. The current context key tracks correlation-array identity and shape, not in-place value changes. A channel-dynamics experiment would require explicit invalidation or a changed cache design before reusing this result.

The optional compute profile counts modeled operation categories. Its `gpu_affinity = tensor_share + 0.5 * vector_share` is an assigned proxy, not GPU utilization, a measured speedup, or evidence from a GPU implementation.

## Exploratory multi-cell extension

The distributed preset uses a center cell and a six-cell ring, up to two coordination rounds, candidate reuse of 0.8, and budgets of 0, 512, 2048, 8192, and 32768 bytes per slot. Per-cell user states use seed `seed * 1009 + cell`; slot generators use `seed * 100000 + slot * 997 + cell`. Boundary messages export high-weight PUSCH candidates to directed neighbors; message sizes are assumed constants, not serialized network measurements.

The following distinctions constrain interpretation of this extension:

- The centralized reference uses WDR and is not an exact optimum. Its CSV quality gap is clipped at zero and therefore hides instances where another scheme scores higher; inspect objective differences as well.
- The cross-cell `hard_conflict_count` increments only in the hard-binary evaluator. Zero values in the recorded higher-order sweep are not an independent test of cross-cell hard feasibility.
- `local_only` uses WDR, while the mask scheme uses Mask Matrix even at zero budget. A difference between these two rows includes the local solver difference as well as any effect of coordination.
- The multi-cell evaluator subtracts neighboring-cell PUSCH overlap penalties and a network-wide PRB sharing penalty. It omits within-cell soft penalties, and its pair term omits the MU multiplicity factor used in the global selection model. Consequently, the selection model and reported score are only partly aligned. Its objective cannot be pooled with the single-cell objective.
- Multi-cell `spatial_reuse` counts PUSCH interval length times the number of served users, divided by cells times PRBs. This differs from the single-cell field's definition. Its higher-order term counts selected PUSCH candidates across all cells on each PRB, including non-neighboring cells.
- `compute_ms` measures the selection procedure in one local Python process, excluding candidate generation, local/global graph construction, boundary-message construction, and evaluation. `coordination_latency_ms` assumes 0.35 ms per effective round; their sum is a partial modeled latency. It is not a measured distributed-system or end-to-end latency.
- Graph and mask messages are budgeted; the centralized row is an unconstrained reference repeated at every budget. Higher budgets need not improve heuristic solutions monotonically, and a fixed two-round procedure has no demonstrated convergence guarantee.

These runs examine behavior within a fixed synthetic communication-cost model. They do not establish that one communication mechanism is generally superior. The core evidence remains the candidate-action formulation, feasibility checks, condition-specific heuristic comparison, and small hard-instance exact reference.
