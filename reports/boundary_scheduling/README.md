# Boundary-conditioned scheduling on the original CGWS model

Small, jointly optimized regions improve the original WDR schedule while retaining its candidate actions, hard constraints and scoring function. On **Default-C**, guided repair raises the mean objective by **2.17% with pair penalties** and **4.52% with pair-plus-aggregate penalties** at the 50 ms trajectory checkpoint. All 12 snapshots improve in both conditions after averaging the three timing replays.

The fixed-work comparison reveals further quality potential: with **32 attempted regions**, guided repair gains **5.70%** on the aggregate objective, versus **5.20%** for random regions and **4.85%** for cyclic regions. The immediate optimization target is the cost of choosing those regions.

![Quality, search effort and progress on Default-C](boundary_scheduling.png)

## What produces the improvement

A region can replace several selected actions together. This lets it release shared users or PRBs and choose a better combination, instead of committing to one greedy addition at a time. The outside schedule stays fixed during each repair.

Three boundary fields retain everything that the region needs from that outside schedule:

- A hard-block flag identifies candidates that conflict with an outside action.
- An external soft price collects each candidate's pair penalties against outside actions.
- Outside PUSCH counts preserve the initial load on each touched PRB, so aggregate congestion increments are evaluated exactly.

The difference between two local objective values therefore equals the change in the original full objective. Branch-and-bound searches the region, and the complete original evaluator checks each proposed replacement before accepting a positive gain. This gives an improving feasible schedule and makes the boundary representation useful on the original SU/MU2, PUCCH/PUSCH candidates.

The [mathematical account](../../docs/11_boundary_conditioned_scheduling.md) develops the conditional objective and search bounds. The [implementation](../../rrmbg/boundary_scheduler.py) uses the same inner solver for guided, random and cyclic region proposals.

## Quality and time

The table reports the arithmetic mean of paired, per-snapshot percentage gains over unchanged WDR. Each snapshot has three CPU replays. The last column is the median **actual return time** of the full run; the quality columns use schedules produced by the 50 ms checkpoint.

| Method | Hard conflicts | Pair penalties | Pair + aggregate | Actual return, aggregate |
|---|---:|---:|---:|---:|
| Original WDR | 0.00% | 0.00% | 0.00% | 0.48 ms |
| True-marginal greedy | -6.39% | -1.33% | +2.58% | 3.22 ms |
| Marginal restarts | +1.93% | +1.41% | +4.36% | 51.29 ms |
| Guided regions | +0.17% | +2.17% | **+4.52%** | 52.53 ms |
| Random regions | +0.17% | +1.74% | +4.40% | 50.34 ms |
| Cyclic regions | +0.06% | +1.58% | +3.72% | 50.52 ms |

Sources: [all configurations and checkpoints](timing_summary.csv), [individual paired observations](checkpoints.csv).

The shorter-budget results identify useful operating points. At 10 ms on Default-C's aggregate objective, true-marginal greedy gains 2.58%, marginal restarts gain 3.73%, and random regions gain 1.43%. Guided regions deliver most of their improvement between 10 and 50 ms. Thus a quick initial choice and a more selective repair stage have complementary roles. The [guarded-marginal follow-up](../guarded_marginal/README.md) investigates that inexpensive initial choice.

The broader grid helps locate the next improvements. At 50 ms, guided repair gains 4.19% on Stretch's aggregate objective; marginal restarts gain 7.63%. On Default-A's hard objective, their gains are 1.54% and 7.29%. Larger exchanges or stronger initial schedules are promising additions to the bounded-region method. The complete grid retains every preset, condition and comparison.

The objective also explains which tradeoffs are made. On Default-C's aggregate cases, guided repair changes mean throughput from 103.36 to 102.32 and mean Jain fairness from 0.760 to 0.742 while increasing the penalized objective. Reducing congestion can justify giving up some raw rate. If throughput or fairness must be preserved, an explicit constraint or multiobjective extension is the natural next step.

Across the 12 Default-C aggregate snapshots, guided gains range from 1.34% to 14.35%, with a median of 3.16%. Timing changes how many regions finish: the largest within-snapshot range across the three replays is 4.09 percentage points for guided repair and 6.50 for random repair. The raw trajectories retain these differences; the small separation between their mean gains is best read alongside the cost breakdown.

## Where the next gains can come from

For Default-C's aggregate objective, the fixed-work comparison is:

| Region proposal | Mean gain | Search nodes visited | Accepted repairs | Boundary dispatch bytes |
|---|---:|---:|---:|---:|
| Guided | **5.70%** | 710.2 | 3.08 | 13,608 |
| Random | 5.20% | 640.4 | 3.50 | 13,720.7 |
| Cyclic | 4.85% | 648.7 | 2.25 | 13,493.3 |

Each row uses 32 attempted regions per snapshot. Nodes are actual visited branch-and-bound states. Source: [fixed-work results](fixed_work_summary.csv).

Guided proposals find valuable regions early: their fixed-work progress curve rises sharply in the first few attempts. Their current selection cost is the main engineering opportunity. In the 50 ms runs, guided root scoring and region construction take **46.93 ms on average**, about **85% of the 55.11 ms mean total**; local solving takes 4.39 ms. Random proposals spend 21.20 ms constructing regions and 21.12 ms solving them, and visit about five times as many search nodes. These figures identify a specific target: preserve the guided ordering's quality while reducing the work needed to obtain it.

Three changes follow directly from the mechanism: update external prices and loads incrementally after a repair; use cheap upper bounds to shortlist promising roots; and reuse region structure between nearby proposals. A learned proposer could later use the same boundary fields to rank regions, while the existing conditional solver and acceptance check continue to control feasibility and objective improvement.

Progress is also recorded in time. The median time to reach 95% of each run's own observed 50 ms gain is 35.31 ms for guided regions and 37.48 ms for random regions, over their 36 positive-gain Default-C aggregate runs. Marginal restarts reach that retrospective target in 8.11 ms over 33 positive-gain runs. These are useful plateau descriptors for the recorded run, not global-optimality stopping rules. [Run diagnostics](run_diagnostics.csv) contain the stage timings, accepted steps, return-time overruns and search counts.

The shared graph uses dense, quadratic storage. A region has at most 14 candidates, with at most 4,096 visited search nodes per attempt; branch pruning usually finishes far earlier. This concentrates combinatorial work in a small subproblem. The boundary fields also provide a compact potential dispatch format: 13 bytes per regional candidate plus 8 bytes per touched PRB, and 4 bytes per returned candidate ID. For guided Default-C aggregate repairs in the fixed-work study, this averages about **425 bytes per dispatch and 24 bytes per reply**.

The measured implementation suits CPU execution through small-array operations and branch pruning. Boundary arithmetic and independent regions or snapshots offer possible batching opportunities for GPU work. The present experiment measures CPU execution on the Intel Core Ultra 9 185H; the available RTX 4060 Laptop GPU has no implementation in this study. Existing [computation](../computation.md) and [coordination](../coordination.md) reports retain the earlier operation-shape and communication studies.

## Exact references and reproducibility

The study uses 48 independent candidate snapshots: 12 each from toy, Default-A, Default-C and Stretch. Each is evaluated under the original hard, pairwise and aggregate conditions with identical candidates and weights, giving 144 paired cases. There is one freshly generated user state and slot per snapshot, with no temporal reuse.

The frozen main protocol is seed 20261011, three randomized-order CPU replays, 10/25/50 ms trajectory checkpoints, and a separate deterministic run with up to 32 attempted regions. The baseline **greedy_wdr**, generator, graph model and evaluator are unchanged. True-marginal greedy and its restart control expose every valid partial schedule; restarts perturb only the ordering of positive true gains. All six methods have an available feasible schedule at every recorded checkpoint.

The exact checks give two complementary results:

- Exhaustive enumeration covers 36 additional tiny instances, with 9–11 candidates and all three objectives. All three region policies attain the reference optimum in the fixed-work runs.
- On the 12 main toy hard instances, with 18–22 candidates, the original exact MWIS reference gives a mean WDR gap of 3.56%. All three fixed-work region policies reduce it to **1.08%**.

[Exact-reference rows](oracle_references.csv) preserve each schedule and gap. Local search bounds apply to the region with its outside schedule fixed; larger-instance quality is assessed by the paired comparisons.

A few measurement conventions apply throughout. Solver timers include initialization, validation, proposal work, search and in-method trajectory bookkeeping. Graph construction and candidate generation are recorded separately; file output and verification are excluded. Checkpoints describe the recorded trajectory, while actual return time includes cooperative stopping overhead—for example, guided Default-C aggregate returns have a median of 52.53 ms and a 90th percentile of 62.20 ms. Logical boundary bytes describe dispatch/reply fields with a pre-shared static region model. They exclude centralized proposal scoring and networking overhead; this in-memory study transmits no network messages.

The [manifest](manifest.json) records the protocol, environment and source/artifact fingerprints. The [original pilot](pilot_before_optimization.json) informed the budget choice; the [confirmation pilot](pilot.json) records equivalent validation/interval vectorization before the held-out run. A later two-line figure tick-formatting change is recorded separately, with the original measurement source hashes preserved and every numeric artifact unchanged.

From the repository root:

~~~bash
python experiments/run_boundary_scheduler_study.py
python experiments/run_boundary_scheduler_study.py --verify --out-dir reports/boundary_scheduling
~~~

A normal run writes to outputs/boundary_scheduling. Verification reconstructs every frozen input from its seed, re-evaluates every selected set and timed trajectory with the original evaluator, checks conditional objective identities and work counters, replays all 432 fixed-work runs, and recomputes the exact references and derived tables. Both the initial verification and the verification after the figure-formatting change passed.
