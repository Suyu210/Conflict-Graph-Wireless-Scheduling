# Reproducing the complete study

For the question and reasoning behind the experiments added after v1.0, read the [complete research story](../docs/20_research_story.md). The original reproduction commands and every subsequent study remain below. Each result belongs to its own frozen inputs, timing run and matched comparison.

Run all commands from the repository root after installing [requirements.txt](../requirements.txt). All inputs are generated locally. The source of the presets is [config.py](../rrmbg/config.py); the [data guide](../data/README.md) explains the generator. The [evaluation design](../docs/04_evaluation.md) defines what each comparison can establish.

## Recorded environment and provenance

The committed results were regenerated on **2026-10-04 UTC** using Python 3.14.3, NumPy 2.5.3, and Matplotlib 3.11.2 on Windows 11, AMD64. Python 3.10+ syntax is used; the exact recorded environment is the one tested here. The single dependency specification retains minimum versions, so installations can resolve different compatible versions.

[run_manifest.json](run_manifest.json) records each command, resolved configuration, exit status, elapsed wall time, environment, source SHA-256 fingerprints, and table fingerprints. Fingerprints normalize CRLF to LF before hashing so Git checkout line endings do not affect verification. The source fingerprints identify the numerical implementation used for the results independently of a Git commit identifier. Times are one local execution per command, without a controlled timing benchmark or repeated timing trials.

Single-cell seeds are `0, 1, 2` for `default-c` and `0` for `toy`. Each seed generates one fixed user state and a sequence of slots. The slot count is 50 for `default-c` and 10 for `toy`. The distributed preset uses seeds `0, 1` and 24 slots per seed. Algorithm comparisons share the same candidates within each seed and slot.

Sections 1–4 reproduce the core seven-run suite. Section 5 reproduces the twelve-configuration computation suite, including auxiliary and all-condition reuse experiments. Verification commands below also check the earlier experiment files and finite mathematical examples. The [study index](../reports/coverage.md) lists all experiment families.

## 1. Small-instance exact reference

```bash
python run_experiment.py --preset toy --exact --save --out-dir outputs/review
```

Five users, 12 PRBs, 10 slots, one seed. This run produces 50 rows: four heuristics plus exact MWIS for each slot. The default exact cap is 26 candidates; all recorded toy slots have 21. Exact solving is available only for the hard additive objective. Above the cap the exact row is absent; a missing exact gap is not a zero gap.

## 2. Three scheduling conditions

```bash
python run_experiment.py --preset default-c --condition hard_binary --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition soft_interference --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition higher_order --save --out-dir outputs/review
```

Twenty users, 52 PRBs, three seeds, 50 slots per seed. Each command produces 600 raw rows and four summary rows. Candidate counts average 85. The correlation threshold is 0.5, per-user partner shortlist size is 2, pair-penalty coefficient is 0.18, and the higher-order coefficient/threshold are 0.35 and 2. All remaining parameters are recorded in the manifest.

These experiments are comparisons across model conditions. In particular, Mask Matrix retains strict PRB exclusion in every condition. Soft and higher-order conditions use the same pair model and selection rules; the aggregate penalty changes only scoring.

## 3. Reusing candidate-pair relations

```bash
python run_experiment.py --preset default-c --condition higher_order --candidate-reuse 0.8 --graph-update full --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition higher_order --candidate-reuse 0.8 --graph-update incremental --save --out-dir outputs/review
```

Match rows by seed, slot, and algorithm. Compare non-time quality metrics before comparing pair recomputation counts or construction time. Both modes include the same generated candidate stream. Slot zero has no previous candidates. Reuse probability controls the generator and does not guarantee an exact 80% realized reuse rate.

## 4. Exploratory multi-cell coordination

```bash
python run_experiment.py --distributed-coordination --distributed-preset distributed-c --save --out-dir outputs/review
```

Seven cells, eight users per cell, 52 PRBs, two seeds, 24 slots, and five byte budgets (`0, 512, 2048, 8192, 32768`). Four schemes produce 960 raw rows. Centralized and local reference outcomes repeat across budgets; they are not independent new samples. Centralized communication is not capped by the distributed budget.

The command also emits coordination figures under `outputs/review`. The [coordination report](../reports/coordination.md) uses these tables and explains the distributed objective and communication accounting. See [evaluation](../docs/04_evaluation.md) for the meanings of the latency and reference-gap columns.

## 5. Complete computation and reuse suite

```bash
python experiments/run_compute_review.py --repeats 3 --out-dir outputs/computation
python experiments/run_compute_review.py --verify --out-dir outputs/computation
```

This single entry runs twelve distinct configurations: Default-A hard, Default-C's three conditions each with full/no reuse, full/reuse 0.8 and incremental/reuse 0.8, and toy hard exact with full/no reuse or incremental/reuse 0.8. It generates three timing replays per candidate stream plus a separate per-instance operation-profile replay. The recorded public evidence contains 17,580 CPU rows, 5,860 profile rows and 50 combined summaries.

The [computation manifest](../reports/tables/computation/computation_manifest.json) records the processor, protocol, and source/data fingerprints. The [raw/profile/summary tables](../reports/tables/computation) are separate from the core run's timing observations. No GPU backend is executed. Default-A compares the four current heuristics. Earlier results include the retired `wdr_local_search` variant, described in the [historical notes](../reports/baseline/README.md#a-retired-comparison-variant).

## Outputs and independent checks

Each experiment emits `*_raw.csv` and `*_summary.csv`. Raw rows retain the seed, slot, condition, algorithm or scheme, and evaluation metrics. Summary rows are arithmetic means; means of per-slot ratios need not equal ratios of aggregate means. The [committed tables](../reports/tables) contain seven raw/summary pairs and a table of paired per-seed WDR–Weight Greedy objectives. Additional runs write to the ignored `outputs/` directory.

```bash
python -m unittest discover -s tests -v
python experiments/verify_results.py
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/verify_baseline.py
python experiments/verify_mathematical_examples.py
python experiments/build_figures.py
python experiments/build_full_review_figures.py
```

Unit tests check model and implementation invariants. The four independent evidence/example checks cover core table consistency, computation records, all 82 earlier artifacts, and the documented mathematical examples. The two figure scripts regenerate thirteen current figures from committed data or the explicitly seeded toy example. They do not rerun the full scheduling experiments. Experiment commands write to ignored `outputs/` directories and therefore do not silently replace committed evidence.

The mathematical check independently computes resource optima for twelve tiny instances, evaluates all 64 subsets of a six-action rational example, verifies 1,458 diminishing-returns comparisons and 27 conditional error-transfer checks, and calls the current solvers on both WDR star examples. [Its report](../reports/mathematical_checks.md) records inputs, results and the distinction between finite examples and general proofs.

To inspect a schedule, use `python run_experiment.py --preset toy --save --plot --out-dir outputs/demo`. For other supported options use `python run_experiment.py --help`. Compute-profile options estimate operations; their GPU-affinity field is an uncalibrated proxy, not a hardware measurement.

## Local opportunity-cost pilot

The [research note](../docs/08_locality_and_message_passing.md) and [pilot report](../reports/locality/README.md) study the hard additive model on paths. This separate experiment was recorded on 2026-10-07. It creates inputs from a fixed seed, compares a local interval midpoint to an exact dynamic-programming reference, and records finite boundary counterexamples.

Run a new study without replacing the recorded evidence:

~~~bash
python experiments/run_locality_study.py --out-dir outputs/locality
~~~

Verify the recorded study by recomputing its tables and comparing every CSV row exactly:

~~~bash
python experiments/run_locality_study.py --out-dir reports/locality --verify
~~~

The manifest records weights, lengths, radii, sample count, seed, environment and source/data hashes. Random paths are independent within each family/length configuration; radii reuse the same path. The 49,184 rows represent 6,144 random paths and four deterministic controls, not that many independent instances. No GNN is trained in this pilot.


## Resource-count messages

The [resource-chain note](../docs/09_resource_counts_and_locality.md) and [results](../reports/resource_chain/README.md) extend the path foundation to private users with competing contiguous actions, shared resources, and pair/aggregate load penalties. Recorded on 2026-10-07, this separate study uses exact count-state dynamic programming, certified local envelopes, and a full-context first-marginal price ablation.

Run a fresh experiment:

```bash
python experiments/run_resource_chain_study.py --out-dir outputs/resource_chain
```

Recompute the recorded tables and check every CSV row and source/CSV fingerprint:

```bash
python experiments/run_resource_chain_study.py --out-dir reports/resource_chain --verify
```

Defaults: two users per block; lengths 17, 33 and 65; 64 trials for each length/reward family; five penalty settings; radii 0, 1, 2, 4 and 6. The 384 independent weight arrays are reused across penalty settings and radii, yielding 9,600 local measurements and 1,920 representation comparisons. The root is the central block's first user's LR action. A negative advantage excludes that option while leaving the user's L, R and off options available.

The manifest records the paired design, fixed seed, reward distributions, parameters and versions. Summary tables retain standard errors and Wilson intervals. No GNN training or GPU measurement is performed; the affine-price comparison isolates representation loss using exact full-context messages.


## Boundary influence and complete schedules

The [research synthesis](../reports/locality_synthesis.md) brings together joint message forgetting, same-window nonlocal examples, and adaptive scheduling with final loss certificates. The [mathematical note](../docs/10_local_reasoning_and_global_coordination.md) gives the assumptions, positive and negative results, and GNN interpretation.

```bash
python experiments/run_message_geometry_study.py --out-dir outputs/message_geometry
python experiments/run_adaptive_schedule_study.py --out-dir outputs/adaptive_scheduling
python experiments/verify_locality_theory.py
```

The geometry study balances all six user/active-option roots across 33-, 129- and 513-block chains. It also samples independent short segments and checks deterministic nonlocal pairs. The scheduling study evaluates eight rules on the same full objective, including exact DP, marginal greedy, four radius caps and adaptive inference. The rational verifier uses only the standard library and checks the explicit construction constants exactly; it is separate from the numerical tests.

Verify the recorded data:

```bash
python experiments/run_message_geometry_study.py --out-dir reports/message_geometry --verify
python experiments/run_adaptive_schedule_study.py --out-dir reports/adaptive_scheduling --verify
```

Both studies were recorded on 2026-10-07 using Python 3.14.3 and NumPy 2.5.3. Their manifests specify paired sampling, root selection, environments and fingerprint rules. Geometry verification recomputes all CSV/JSON numerical evidence. Scheduling verification recomputes all deterministic fields and traces, excluding elapsed-time fields while checking the original artifact hashes. Its one timing observation per method/instance is descriptive, not a controlled hardware benchmark.

The figure and report distinguish complete profile forgetting, root-specific cancellation, sign certification and final schedule quality. No learned-neural performance or GPU result is claimed. Earlier study scripts and results remain independently reproducible.


## Boundary-conditioned improvement on the original candidates

The [method](../docs/11_boundary_conditioned_scheduling.md) fixes the exterior of a candidate region and optimizes the original hard, pairwise or aggregate objective inside it. The [paired study](../reports/boundary_scheduling/README.md) records exact candidate identities, anytime quality, search work and logical boundary payloads. It keeps original WDR unchanged and includes objective-aware and region-order controls.

```bash
python experiments/run_boundary_scheduler_study.py --out-dir outputs/boundary_scheduling
python experiments/run_boundary_scheduler_study.py --out-dir reports/boundary_scheduling --verify
```

The report specifies the frozen inputs, timing protocol and verification scope. These are CPU runs. Boundary payloads describe a possible distributed message format, not measured network traffic or latency.

## Fast combined marginal rule

The [guarded-marginal study](../reports/guarded_marginal/README.md) reuses the frozen main snapshots above and compares complete-call time and objective quality for WDR, true-marginal greedy and their best-of-two combination.

```bash
python experiments/run_guarded_marginal_study.py --out-dir outputs/guarded_marginal
python experiments/run_guarded_marginal_study.py --out-dir reports/guarded_marginal --verify
```

The second command checks selected candidates, feasibility, original metrics, deterministic replays, summaries and fingerprints. The source implements an optional cooperative deadline; the recorded follow-up measures complete calls.


## Boundary proposals and compatible batches

The [batch-search method](../docs/12_boundary_batch_search.md) retains original WDR and compares a bounded portfolio of local replacements with the earlier marginal and B&B additions. The [results](../reports/batch_scheduling/README.md) separate fixed-region opportunities, cooperative time budgets, and block-structured mechanism controls.

```bash
python experiments/run_batch_scheduler_study.py run --out outputs/batch_scheduling --trials 12 --replays 3 --structured-trials 4 --timed-trials 3 --budgets 25 50
python experiments/run_batch_scheduler_study.py verify --out reports/batch_scheduling
```

The main comparison reuses all 48 frozen original snapshots under three conditions. Four independent block-structured inputs are reported separately. The manifest records shuffled method order, three timing replays, work caps, source hashes and data hashes. The default NumPy backend batches candidate arithmetic within each region; the four-thread control measures a cold thread pool inside the complete call.

The verification command reconstructs objective values, feasibility, event and batch trajectories, byte-count identities and summary tables from saved records. It checks agreement of repeated fixed-budget runs and the serial/thread/shared-boundary controls. It does not reproduce old elapsed times. To execute the algorithms again, use the first command with a fresh output directory. Packed logical request/reply/commit bytes are distinct from the earlier summary-only payload convention and from actual network traffic, which is zero in these local runs.


## Budgeted proposals and compatible exchanges

The [next batch-search study](../reports/adaptive_batch/README.md) separates an equivalent faster proposal kernel, adaptive proposal allocation, and one-for-two compatible exchanges. It retains the original batch module and earlier data unchanged.

```bash
python experiments/run_adaptive_batch_study.py run --out outputs/adaptive_batch --trials 12 --replays 3 --structured-trials 4 --larger-trials 2 --timed-trials 3 --budgets 25 50
python experiments/run_adaptive_batch_study.py verify --out outputs/adaptive_batch
python experiments/run_adaptive_batch_study.py plot --out outputs/adaptive_batch
```

To verify the recorded study directly:

```bash
python experiments/run_adaptive_batch_study.py verify --out reports/adaptive_batch
```

The full run has 3,906 calls: 144 main instance-condition cases, 12 eight-block cases, six sixteen-block cases and a separate 25/50 ms comparison. Each fixed case uses seven methods with three replays. The verifier reconstructs objectives and accepted events from saved selections, checks bounded work and protocol accounting, compares repeat selections, and verifies that the optimized fixed kernel matches the original fixed kernel. Actual repeated calls are performed by `run`; `verify` checks their saved evidence.

Fixed-work settings use four rounds, up to eight regions per round and at most 14 candidates per region. Uniform allocation uses eight proposals per region; adaptive allocation uses two pilots and refines at most half the regions up to eight proposals. Exchange packing tests at most 4,096 pairs per round. The logical protocol records both byte volume and dependent worker exchange waves. Timing includes warm start, internal checks and independent external validation; graph construction is recorded separately.

For the fixed-portfolio quality/time operating point, call the module with explicit uniform allocation and exchange packing:

```python
from rrmbg.adaptive_batch_scheduler import adaptive_boundary_batch_schedule

result = adaptive_boundary_batch_schedule(
    candidates, model, config,
    allocation="fixed", packing="exchange",
    max_rounds=4, max_regions_per_round=8, max_region_size=14,
    num_proposals=8, seed=0,
)
```

Set `allocation="adaptive"` to use the pilot and bound-based allocation. The [mathematical account](../docs/13_budgeted_boundary_search.md) explains the local gain bound, proposal complementarity and exchange complexity.


## Worker-local adaptive refinement

The [local refinement study](../reports/local_adaptive/README.md) reduces repeated boundary work and feedback. It retains the fast fixed and central adaptive versions, adds an equivalent cached central control, and compares the same local worker policy with full and compact replies. All 54 snapshots come directly from the preceding study.

```bash
python experiments/run_local_adaptive_study.py run --out outputs/local_adaptive --trials 12 --replays 3 --structured-trials 4 --larger-trials 2 --timed-trials 3 --budgets 25 50
python experiments/run_local_adaptive_study.py verify --out outputs/local_adaptive
python experiments/run_local_adaptive_study.py plot --out outputs/local_adaptive
```

To check the recorded run:

```bash
python experiments/run_local_adaptive_study.py verify --out reports/local_adaptive
```

The local version assigns a total quota of at most 40 proposals per round before worker dispatch. Each worker generates two pilots and decides locally whether to fill the remaining quota. For eight regions, the quota is five each. The full-objective check and compatible batch exchanges remain unchanged.

```python
from rrmbg.local_adaptive_scheduler import local_adaptive_boundary_batch_schedule

result = local_adaptive_boundary_batch_schedule(
    candidates, model, config,
    coordination="local", response_compaction=True,
    max_rounds=4, max_regions_per_round=8, max_region_size=14,
    num_proposals=8, pilot_proposals=2,
    proposal_budget_per_round=40, packing="exchange", seed=0,
)
```

Use `coordination="central", response_compaction=False` with the default proposal cap for the cache-only control of the previous central adaptive policy. Use `response_compaction=False` with local coordination to reproduce the same local search with uncompressed replies. Fixed-work comparisons test both equivalences explicitly.

The 3,906-call study records generated and transmitted proposals separately, checks actual encoded packet lengths, and reconstructs every accepted batch. It includes independent full-objective validation in completion time. Initial-incumbent and improvement timestamps describe internal progress; the synchronous call returns at completion. The realtime summary adds median and tail completion, deadline availability, and a labeled sensitivity model for additional worker round-trip delays of 0, 0.5, 2 and 5 ms. This calculation adds feedback latency to measured CPU time and does not execute a network.

[Mathematical mechanism and complexity](../docs/14_worker_local_refinement.md)


## Deadline-aware local refinement

The [deadline study](../reports/deadline_local/README.md) reuses all 54 frozen snapshots and measures actual completion with an emulated worker RTT and a half-RTT commit notice. Fixed-work controls include unchanged WDR, guarded marginal, fast fixed search and the original local policy. Two new controls differ in whether they reserve time for communication and acceptance.

```powershell
python experiments/run_deadline_local_study.py run --out outputs/deadline_local
python experiments/run_deadline_local_study.py verify --out outputs/deadline_local
python experiments/run_deadline_local_study.py plot --out outputs/deadline_local
```

The default 4,212-call comparison has three replays, deadlines of 25/50/100 ms, and RTT values of 0/2/5/10 ms. Complete-call time includes independent validation; graph construction is recorded separately. Joint service requires both timely return and a specified fraction of the unchanged local policy's fixed-work gain. The deadline protocol uses one feedback wave per round and adds 44 encoded bytes per regional request.

To reconstruct the saved evidence without repeating timed calls:

```powershell
python experiments/run_deadline_local_study.py verify --out reports/deadline_local
```

[Budget mechanism and complexity](../docs/15_deadline_and_latency_tolerance.md)

## MU compatibility lifetimes

The [channel certificate study](../reports/mu_lease/README.md) uses the same 48 main snapshots, deduplicating MU2 pairs within each snapshot. It evaluates deterministic channel-direction drift envelopes; it does not change the scheduling model.

```powershell
python experiments/run_mu_lease_study.py --output outputs/mu_lease
```

[Orthogonality margin, Gram conditioning and group lifetime](../docs/16_mu_orthogonality_and_latency.md)

## Complete budgets and MU group reuse

The [completion study](../reports/completion_mu/README.md) reuses all 54 preceding snapshots. Fixed-work calls check unchanged WDR, the earlier local rule, the previous deadline rule and the new completion rule. Timed calls compare all three stopping controls on twelve matched instance-condition cases, with three replays, 25/50/100 ms deadlines and 0/2/5/10 ms actual emulated RTTs.

```powershell
python experiments/run_completion_mu_study.py run-budget --out outputs/completion_mu
python experiments/run_completion_mu_study.py run-mu --out outputs/completion_mu
python experiments/run_completion_mu_study.py verify --out outputs/completion_mu
python experiments/run_completion_mu_study.py plot --out outputs/completion_mu
```

The first run contains 3,240 calls. The MU run adds 6,912 calls across six-frame streams, including cold initialization. Both MU policies use the same four-round work cap and independent caches, with prescribed starts 150 ms apart. Slow channel-direction drift is the main comparison; static and faster drift are controls. Certificate refresh and worker/commit delays are actually waited inside the total budget. Candidate rewards and conflict matrices remain fixed, isolating the value of reusable authorization.

Recorded evidence can be checked without repeating timing measurements:

```powershell
python experiments/run_completion_mu_study.py verify --out reports/completion_mu
python experiments/verify_mu_completion_windows.py --out reports/completion_mu/mu
```

The verifier rebuilds original objective values, accepted changes, encoded packet lengths, cache histories, expiry checks and fresh receive combiners from saved traces. It checks source and artifact fingerprints and regenerates the summaries. The separate completion-window check reconstructs certificate coverage through actual complete return plus the use interval. Each complete-call measurement includes outer validation; graph construction is recorded separately. The report separates refresh traffic from total traffic and includes all calls in deadline and quality comparisons.

[Full completion budget, MU expiry and complexity](../docs/17_completion_budgets_and_mu_leases.md)

## Reuse margin and interaction value

The [reuse-margin study](../reports/mu_slack/README.md) retains the previous completion and MU schedulers. It compares refresh on every call, the previous lease rule, lease reuse with a separate MU tail and retained saving, and that margin plus a late-exchange value gate.

```powershell
python experiments/run_mu_slack_study.py run-fixed --out outputs/mu_slack
python experiments/run_mu_slack_study.py run-mu --out outputs/mu_slack
python experiments/run_mu_slack_study.py verify --out outputs/mu_slack
python experiments/run_mu_slack_study.py plot --out outputs/mu_slack
```

The fixed control contains 972 calls over all 54 snapshots, three objective conditions and three replays. The gate is disabled to test selection, work and protocol equivalence with the previous completion kernel. The MU comparison contains 13,824 calls over the same twelve instance-condition cases, three replays and six-frame streams. Slow drift uses the complete 25/50/100 ms by 0/2/5/10 ms grid; static and faster drift retain the 50 ms, 0/10 ms controls. Four policies run in randomized order within each frame, with separate caches.

The experiment fixes the retained fraction at one half and protects the first two completed worker exchanges. Later exchanges must meet a declared gain-per-communication-time threshold. No reference schedule enters either control. Complete-call timing includes caller validation. The joint quality target and the 90% service threshold are unchanged; all cold calls remain in the main comparisons.

```powershell
python experiments/run_mu_slack_study.py verify --out reports/mu_slack
```

The verifier reconstructs original-objective changes, encoded traffic, certificate coverage through complete return and use, and the evidence behind each value-gate decision. MU traces are split into compressed shards listed and hashed in the manifest. Summary tables distinguish measured completion from predicted savings and reserve costs.

[Retained time, interaction bounds and complexity](../docs/18_reuse_slack_and_interaction_value.md)

The same recorded calls support an equal-service interconnect comparison. Each previous-lease cell supplies a paired objective, on-time fraction and completion-statistic anchor. The main profile requires mean, median, P95 and P99 together; all four individual profiles are also retained. The analysis reports every pass/fail condition and largest qualifying tested RTT, and derives aggregate payload load at a declared decision rate.

```powershell
python experiments/analyze_mu_interconnect.py analyze --source outputs/mu_slack/mu --out outputs/mu_slack/interconnect
python experiments/analyze_mu_interconnect.py verify --source outputs/mu_slack/mu --out outputs/mu_slack/interconnect
```

To check the saved interconnect tables directly, use `python experiments/analyze_mu_interconnect.py verify`. This reconstructs 48,384 objective pairs, 1,120 profile comparisons and 320 service frontiers without adding timed calls. [Results and interpretation](../reports/mu_slack/README.md#equivalent-service-and-interconnect-requirements).

## Finite bandwidth and equal-service interconnects

This study keeps the current MU return margin and local value gate, then separates lossless boundary encoding from bandwidth-aware admission. Requests, replies and commit copies pay actual waits for serialized payload bytes and propagation inside the complete-call clock. The decoder output enters the worker and the compatible-proposal packing.

```bash
python experiments/run_bandwidth_study.py plan
python experiments/run_bandwidth_study.py run-fixed
python experiments/run_bandwidth_study.py run-mu
python experiments/run_bandwidth_study.py verify
python experiments/run_bandwidth_study.py plot
python experiments/plot_bandwidth_findings.py
```

The default [results](../reports/bandwidth/README.md) contain 972 fixed-work calls and 29,376 MU calls. The main comparison uses the same twelve instance-condition cases, three replays, six frames, 25/50/100 ms deadlines and 0/2/5/10 ms RTTs, with shared-link rates of 2/5/20 Mbit/s and unlimited bandwidth. Static and faster-drift controls retain the 50 ms deadline and 0/10 ms RTTs. Two codec/admission ablations run on the slow trajectory at 50/100 ms deadlines, 5 ms RTT and 5/20 Mbit/s.

The [mathematical note](../docs/19_bandwidth_and_equal_service.md) defines the primary equal-service criterion: every paired objective, the on-time fraction and all four completion summaries—mean, median, P95 and P99—must be no worse than the reference setting. The saved two-dimensional frontier includes every anchor and failed condition. Increasing RTT by increasing bandwidth is retained as a tradeoff, distinct from jointly relaxing interconnect requirements.

`verify` rebuilds the fixed snapshots, reconstructs original objectives and feasibility, decodes recorded packets, checks link lengths/hashes and byte-rate waits, recomputes group certificates and fresh receivers, and checks validity through actual complete return and use. It independently recomputes the quality pairing and all completion order statistics. Source and artifact hashes identify the exact experiment; earlier studies and algorithms remain available unchanged.
