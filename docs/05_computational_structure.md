# 5. Computational structure, CPU timings, and hardware affinity

[Methods](03_methods.md) · [Evaluation](04_evaluation.md) · [Recorded computation results](../reports/tables/computation/computation_summary.csv)

This study keeps three questions separate: how much work an implementation can require as inputs grow, how long the present NumPy code takes on a CPU, and which operations might be suitable for a future parallel implementation. Complexity is an analysis of the code, CPU timings are observations, and the scalar/vector/matrix profile is a handcrafted workload model. No experiment here executes a GPU implementation.

## Scope and retained experiment coverage

The computation suite covers all twelve distinct configurations represented by the original compute-profile experiment families. Duplicate default-condition aliases are consolidated rather than treated as independent evidence.

| Family | Configurations | Instances per configuration | Algorithms |
| --- | --- | ---: | --- |
| Default-A | Hard binary, full construction, no candidate reuse | 3 seeds × 30 slots = 90 | Four current heuristics |
| Default-C | Each of hard, pairwise, aggregate × full/no reuse, full/reuse 0.8, incremental/reuse 0.8 | 3 seeds × 50 slots = 150 | Four current heuristics |
| Toy exact | Hard binary, full/no reuse; hard binary, incremental/reuse 0.8 | 1 seed × 10 slots = 10 | Four heuristics and exact MWIS |

The suite performs three CPU repetitions of each fixed candidate stream and one deterministic operation-profile replay. It records **17,580 CPU rows, 5,860 profile rows, and 50 configuration–algorithm summaries**. Repetitions are repeated timing observations of the same inputs, not additional random seeds. The current Default-A comparison includes Mask Matrix. A historical Default-A table instead included `wdr_local_search`, which is absent from the retained solver implementation; that historical entry is not presented as a reproduced current algorithm.

The new suite is separate from the core seven-run results and their manifest. Its raw observations, summaries, and provenance are complete in [the computation table directory](../reports/tables/computation):

- [CPU and quality observations](../reports/tables/computation/computation_raw.csv), including repetition, seed, slot, and algorithm;
- [per-instance modeled operations](../reports/tables/computation/computation_profiles.csv), including seed and slot;
- [combined summary](../reports/tables/computation/computation_summary.csv), with CPU means/medians/10th–90th percentiles and operation estimates;
- [configuration, machine, and fingerprints](../reports/tables/computation/computation_manifest.json).

## What the CPU clock measures

Each solver's `runtime_ms` is measured by `perf_counter` around its selection function. It includes First Fit's ordering and Mask Matrix's incidence construction, because those are inside their solver bodies. Candidate generation, shared graph construction, metric evaluation, profile replay, CSV writing, and plotting are outside this timer. Graph construction has its own `graph_build_ms` measurement; the same graph observation is repeated on each algorithm's row.

The computation suite uses the existing pipeline without changing selection logic. It runs cases serially and preserves the pipeline's solver order: First Fit, Mask Matrix, Weight Greedy, WDR, then exact MWIS where enabled. There is no warm-up protocol, CPU pinning, fixed power mode, process isolation, or randomized solver order. The percentiles describe pooled observed runtimes across slots and repetitions; they are not confidence intervals. Background load, cache state, NumPy version, and machine settings can affect the times.

The manifest records CPU description, logical CPU count, operating system, Python and NumPy versions. It does not infer hardware performance from the operation profile. A high matrix share can coexist with a longer CPU runtime.

For the recorded Default-C hard run, the three repetitions give these solver-body observations:

| Method | Mean ms/slot | Median ms/slot | Abstract scalar | Abstract vector | Abstract matrix |
| --- | ---: | ---: | ---: | ---: | ---: |
| First Fit | 0.094 | 0.080 | 1,154.9 | 0.0 | 0.0 |
| Weight Greedy | 0.056 | 0.050 | 20.1 | 1,124.7 | 0.0 |
| Mask Matrix | 0.342 | 0.294 | 20.1 | 1,979.2 | 67,463.9 |
| WDR | 0.221 | 0.195 | 23.4 | 1,357.4 | 19,039.0 |

Source: the `default-c-hard_binary` rows of the [combined summary](../reports/tables/computation/computation_summary.csv). Each CPU summary pools 450 observations per algorithm; each operation estimate averages 150 instances. The shared graph averages 2.488 ms per slot in this run, larger than any listed solver-body mean. Adding it to every solver is a comparison of the present harness, not a measurement of separately engineered end-to-end schedulers: Mask Matrix could be run without that graph. Small differences from the earlier core report's CPU times are expected because these are distinct executions.

## Implementation complexity

Let $n$ be candidate count, $k\le n$ the number selected, $m$ user count, $L$ PRB count, and $a_j$ active candidate count before selection $j$. User groups contain at most two users, and current presets bound candidate interval length by six. The following costs describe the retained dense implementation, with fixed-size candidate keys and ordinary constant-time array/index operations.

| Component | Time bound / work scale | Storage beyond the candidate list | Mechanism |
| --- | --- | --- | --- |
| Full graph construction | $O(n^2)$ pair evaluations and writes | $O(n^2)$ | Build hard adjacency, soft cost, and pressure arrays |
| Incremental graph construction | Expected $O(n^2)$ traversal, lookup, and writes; only cache misses recompute relations | $O(n^2)$ arrays and pair cache | Reuse pair values while rebuilding dense arrays |
| First Fit | $O(n\log n+nk)$ | $O(n)$ plus the shared graph | Sort once, check selected neighbors |
| Weight Greedy | $O(kn)$ | $O(n)$ plus the shared graph | Scan active rewards and update masks |
| Mask Matrix | $O(n(m+L)+kn(m+L))$ | $O(n(m+L))$ | Build incidence matrices and apply dense Boolean products |
| WDR | $O(\sum_j a_j^2+kn)$, at worst $O(n^3)$ | $O(n^2)$ including the active submatrix and shared graph | Copy and reduce the active pressure submatrix repeatedly |
| Exact MWIS | $O(n^2+n2^n)$ conservative worst-case scale under unit-cost bitmask operations | Dense input plus $n$ neighbor bitmasks and $O(n)$ search frames | Include/exclude search with an additive upper bound |

Python integer masks contain up to $n$ bits, so the exact-search bound suppresses integer bit-operation costs; it is a small-instance description rather than a large-$n$ implementation promise. Pruning can make actual search far smaller than enumerating $2^n$ subsets. Its default guard is 26 candidates and applies before search. The recorded toy cases have 21 candidates each.

WDR's matrix expression is not evidence of a quadratic solver. The current code extracts and sums a new active submatrix at each iteration. Maintaining pressure sums after deletions could change its cost, but that optimization is not implemented. Likewise, incremental construction reduces expensive relation evaluations without removing pair traversal, cache management, dense allocation, or matrix filling. With $p$ newly added candidates, the number of potentially new pairs may be related to $pn$, but the current constructor still performs quadratic assembly work.

The twelve-case suite does not fit an empirical asymptotic scaling law. Default-A and Default-C are two configured sizes, and their graph density and schedules also change. The bounds above come from loop and data-structure analysis, not from treating two runtimes as a complexity estimate.

## Termination is different from optimal convergence

First Fit scans a finite ordered list. Each iteration of Weight Greedy or WDR removes at least the chosen candidate; each valid Mask Matrix candidate conflicts with its own nonempty incidence support and is therefore deactivated. These procedures terminate after at most $n$ accepted selections and preserve their respective hard feasibility rules. Empty candidate lists return empty schedules.

For nonnegative hard-objective rewards, the returned greedy schedules are maximal under the constraints they enforce: there is no remaining compatible candidate that can be appended. Maximal does not mean maximum weight. Under relaxed objectives, the algorithms may continue adding an action whose final penalized marginal gain is negative; termination does not imply local optimality or monotone objective improvement.

Exact MWIS terminates because every search branch removes a candidate from a finite remaining set. With nonnegative rewards, the remaining reward sum is a valid upper bound. The implementation uses floating-point comparisons and a $10^{-9}$ pruning tolerance, so its numerical exactness is interpreted at that tolerance. Soft and aggregate objectives are rejected by the exact reference.

Full and incremental constructors visit finitely many pairs per slot. Incremental reuse is valid only when the relation-defining context is unchanged; an in-place mutation of the correlation array is not detected by its identity-based cache context. Standard experiments keep that context fixed. The distributed extension has a fixed maximum of two coordination rounds, so execution is bounded; it is not an iterative convergence result.

## How operation estimates are obtained

[compute_profile.py](../rrmbg/compute_profile.py) replays the selection pattern and increments analytic workload estimates. It does not read CPU performance counters, instrument NumPy internals, count executed instructions, or dispatch work to a GPU. The historical field `tensor_ops` means matrix-shaped work in this model; it does not mean GPU tensor-core operations or a tensor-library implementation.

For one instance, set $A=\sum_j a_j$, $B=\sum_j a_j^2$, and $D=n(m'+L')$, where $m'$ is one plus the largest user identifier and $L'$ is the largest candidate endpoint used to size the incidence matrices. These may be smaller than the configured resource extents. Let $q$ be First Fit's actual selected-pair checks plus its accepted-candidate bookkeeping count, and $s=n\max(1,\log_2(\max(2,n)))$ its sorting comparison estimate.

| Method | `scalar_ops` | `vector_ops` | `tensor_ops` | Qualification |
| --- | ---: | ---: | ---: | --- |
| First Fit | $s+q$ | $0$ | $0$ | $s$ estimates sorting; it is not measured comparisons |
| Weight Greedy | $2k$ | $A+kn$ | $0$ | Active maxima and adjacency-mask work |
| Mask Matrix | $2k$ | $A+2kn$ | $(k+1)D$ | Includes incidence setup and per-selection Boolean products |
| WDR | $2k$ | $A+kn$ | $B$ | Active-submatrix reduction workload |
| Exact MWIS | $2^n\max(1,n)$ | $0$ | $0$ | Fixed worst-case search-shape estimate, not visited nodes |

These categories deliberately simplify many costs. For example, the profile records active-count reduction work even where NumPy scans a full masked vector, and a submatrix copy plus reduction is represented by one matrix-sized count. Python allocation, cache traffic, branching penalties, SIMD implementation, and memory bandwidth are not modeled. The estimators are useful for comparing the stated abstract work, not for converting counts into runtime.

`total_ops` is the sum of the three abstract categories. Per-instance shares divide by that total; a zero total yields zero shares. Published summary shares are ratios of mean category counts to their mean total, rather than means of the per-instance shares. This choice matches the existing profile aggregation.

The additional fields provide overlapping views of the same work:

| Field | Retained interpretation |
| --- | --- |
| `mac_ops` | Dense matrix-vector positions for Mask Matrix; active-matrix elements reduced for WDR. “MAC-equivalent” is an accounting analogy, not executed fused multiply-adds or wireless MAC-layer processing. |
| `matrix_element_ops` | Incidence setup/products for Mask Matrix, active matrix elements for WDR |
| `reduction_ops` | Estimated argmax and pressure reduction entries |
| `mask_element_ops` | Estimated active-mask entries updated |
| `scalar_branch_ops` | Counted or estimated bookkeeping/branch work; exact search uses the same worst-case shape estimate |
| `sort_comparisons` | First Fit's $s$ estimate |

These columns must not be added to `total_ops`, and they need not be disjoint from one another. The current WDR computes row sums rather than literal matrix-vector multiply-adds.

For example, in Default-C aggregate/reuse/incremental, Mask Matrix averages 59,948.4 `mac_ops`, 66,043.5 `matrix_element_ops`, 270.5 `reduction_ops`, and 835.9 `mask_element_ops`. WDR averages 31,458.6, 31,458.6, 32,020.6, and 1,202.8 respectively. These reproduce the modeled workload pattern of the retained baseline while the CPU times are newly measured.

For toy exact MWIS, $n=21$ produces a static estimate of **44,040,192 scalar units** per instance. The recorded mean CPU time is about **0.195 ms**, because the branch-and-bound solver prunes rather than enumerating all subsets. The estimate is not an instruction counter and should never be presented as the actual number of operations executed.

## What hardware affinity can and cannot say

The legacy `gpu_affinity` field computes

$$
g=\texttt{tensor\_share}+0.5\,\texttt{vector\_share}.
$$

The coefficient $0.5$ and category weights are assigned assumptions. No GPU benchmark calibrates them. The resulting ordering describes this particular classification of operations, not which solver would be fastest on a GPU.

| Method | Potential parallel work | Remaining obstacle |
| --- | --- | --- |
| First Fit | Candidate checks could be reorganized | Ordered acceptance and branch-dependent comparisons |
| Weight Greedy | Reward reduction and adjacency-mask updates | Each next selection depends on previous elimination |
| Mask Matrix | Regular Boolean incidence products | Matrix traffic, Boolean-kernel support, and sequential iterations |
| WDR | Dense active-pressure reductions | Repeated slicing, shrinking work sizes, memory traffic, and sequential decisions |
| Exact MWIS | Possible parallel search branches in a different implementation | Irregular branching, pruning, synchronization, and exponential worst case |

For Default-C hard instances the shape proxies are 0.985 for Mask Matrix, 0.966 for WDR, 0.491 for Weight Greedy, and zero for First Fit. The two matrix-shaped methods still have longer CPU solver times than Weight Greedy in the recorded run. Tensor share alone therefore establishes neither CPU efficiency nor GPU advantage. Default-A and toy profiles show the same general distinction at smaller configured sizes; they do not establish a universal hardware ranking.

A hardware study would require actual equivalent GPU kernels, identical input instances and objectives, synchronized timing, warm-up, transfer and graph-construction accounting, batching policy, precision settings, and hardware/environment records. Such an implementation and benchmark remain future work. GPU shape and distributed communication are also different questions: a convenient local matrix operation does not by itself imply compact or useful inter-cell messages.

This separation follows the assessment approach in NVIDIA's [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#assess): locate actual execution-time bottlenecks before deciding what to parallelize. Its discussion of [device work](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#what-runs-on-a-cuda-enabled-device) also includes data-transfer overhead and sufficient parallel workload when judging acceleration. These are methodological references; they do not validate the project's assigned affinity formula or supply a GPU result for this code.

## Full versus incremental evidence

For each of the three Default-C conditions at reuse probability 0.8, the suite verifies matched quality metrics and solver-profile counts between full and incremental construction. Matching operation profiles is expected: graph construction changes, while the selected solver body receives the same matrices. The full constructor evaluates every unordered pair; the incremental constructor divides those pairs into cached relations and recomputations. Their sum remains $n(n-1)/2$ per slot.

This preserves the original distinction between construction work and solver work. Timing differences belong to the measured CPU columns; changes in cached-pair counts cannot be interpreted as GPU acceleration. The complete raw tables retain every configuration and timing repetition, including any conditions where reuse overhead narrows or reverses a speed benefit.

In this three-repetition suite, the hard-condition graph mean increases from 2.548 ms with full construction to 2.814 ms with caching, despite fewer relation recomputations. The pairwise and aggregate conditions show lower cached means. Cache overhead can outweigh savings when relations are cheap; the observed benefit is conditional on the relation model and execution environment.

## Reproduce and verify

From the repository root, using the dependencies in [requirements.txt](../requirements.txt):

```bash
python experiments/run_compute_review.py --repeats 3 --out-dir outputs/computation
python experiments/run_compute_review.py --verify --out-dir outputs/computation
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
```

The first command generates all twelve configurations. The second validates the newly generated files. The third checks the recorded public evidence without rerunning the experiment. Relative output paths resolve from the repository root, so the script can also be invoked by its absolute path from another directory.

Verification checks configuration and algorithm coverage, repetition/seed/slot keys, raw quality invariance across repetitions, the three full/incremental comparisons, graph-pair accounting, finite nonnegative times and operation estimates, profile identities, all summary arithmetic, and source/table fingerprints. Fingerprints use CRLF-to-LF normalization for cross-platform Git checkouts. The computation manifest is independent of the core result manifest. It records evidence identity, not proof of physical-network validity or of measured GPU execution.
