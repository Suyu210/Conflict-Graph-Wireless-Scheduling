# Computation, CPU observations, and GPU-oriented structure

This report restores the complete computation dimension of the baseline: algorithmic complexity, solver termination, CPU runtime, abstract work categories, direct workload views, candidate-pair reuse, and hardware-affinity reasoning. The [computational analysis](../docs/05_computational_structure.md) defines every count and bound. **GPU affinity here is a workload-shape hypothesis; no GPU execution was performed.**

## Complete recorded coverage

The [combined summary](tables/computation/computation_summary.csv) covers twelve configurations: Default-A hard; Default-C's three conditions with no reuse/full, reuse/full, and reuse/incremental; and toy exact with no reuse/full or reuse/incremental. Each candidate stream was timed three times. The evidence includes **17,580 CPU observations**, **5,860 per-instance profile rows**, and **50 method/configuration summary rows**. Repetitions replay the same inputs and do not add independent seeds.

The [manifest](tables/computation/computation_manifest.json) records an Intel Core Ultra 9 185H, 22 logical CPUs, Windows 11, Python 3.14.3, and NumPy 2.5.3. Execution was serial with the existing fixed solver order, without warm-up, CPU pinning or isolated background load. The [raw table](tables/computation/computation_raw.csv) retains all timings and quality fields; the [profile table](tables/computation/computation_profiles.csv) retains every operation estimate. These are separate executions from the core seven-run report.

## CPU time and operation shape

![Shape, affinity proxy and observed CPU time](figures/computation_shape_cpu.png)

For hard Default-C, Weight Greedy has the smallest mean solver time in this execution (0.056 ms), followed by First Fit (0.094), WDR (0.221), and Mask Matrix (0.342). Their corresponding affinity proxies are 0.491, 0, 0.966, and 0.985. Thus a larger matrix-work share does not imply faster CPU execution. Nor does it demonstrate GPU speedup: launch overhead, memory access, synchronization, batching and transfers have not been measured.

The CPU interval marks in the figure are the pooled 10th and 90th percentiles around the median, across different slots and three replays. They are not confidence intervals. Graph construction averages 2.488 ms in this configuration and is outside every solver timer; generation and evaluation are also excluded. This is a cost breakdown of the current experiment harness, not a complete separately optimized scheduler comparison.

![CPU at configured sizes](figures/cpu_configured_sizes.png)

The smaller cases preserve the original auxiliary experiment scope. Default-A's current WDR objective is 39.038 and Weight Greedy/Mask Matrix obtain 38.307. Toy WDR obtains 14.587 against the exact reference 14.963; the toy exact solver averages 0.195 ms. Graph structure and candidate count vary across these presets, so three points do not estimate an asymptotic runtime exponent. The [complexity table](../docs/05_computational_structure.md#implementation-complexity) instead derives bounds from the actual loops and arrays.

## Direct views of workload

![Direct workload views](figures/direct_workload_counts.png)

The figure uses aggregate-condition Default-C with candidate reuse 0.8 and incremental construction. Mask Matrix averages 59,948.4 MAC-equivalent positions and 270.5 reduction entries; WDR averages 31,458.6 and 32,020.6. WDR repeatedly reduces an active matrix, whereas Mask Matrix applies incidence products. The complete summary also includes matrix-element, mask-element, branch and sorting estimates.

These views overlap and must not be summed into an instruction count. Boolean products and WDR row sums are not executed floating-point fused multiply-add counts. Likewise, the toy exact profile assigns a static worst-case shape of 44,040,192 scalar units for 21 candidates; it does not count the branch-and-bound nodes actually visited. The solver's small observed time is consistent with pruning, not evidence of executing that many operations in the reported time.

## Full and cached construction under every condition

At candidate reuse probability 0.8, full construction recomputes 3,571 relations per slot. Cached construction averages 1,351.807 recomputations plus 2,219.193 reused relations. All three conditions have the same pair accounting because they share candidate shapes.

| Condition | Full graph ms | Cached graph ms | Change in mean time | Matched quality/profile |
|---|---:|---:|---:|---|
| Hard binary | 2.548 | 2.814 | 10.5% slower | Equal |
| Pairwise penalties | 4.453 | 3.163 | 29.0% lower | Equal |
| Pairwise + aggregate | 4.088 | 3.232 | 21.0% lower | Equal |

![Cache under all conditions](figures/cache_all_conditions.png)

The operation reduction is 62.1%, but hard-condition construction becomes slower in this execution. Cache lookup, dense allocation and pair traversal remain, while the uncached hard relation is relatively cheap. This observation is retained alongside the positive soft/aggregate results. The timings do not establish a deterministic slowdown or speedup on other machines.

If two candidate shapes were each retained independently with probability $p$, their joint retention probability would be $p^2$; $0.8^2=0.64$ helps explain the observed pair reuse. The initial slot has no prior cache, and fresh shapes may coincide, so it is not an exact prediction of the measured 62.1% reuse fraction. Cache validity also requires unchanged relation-defining context.

## Interpretation and verification

The current implementations terminate after finitely many selections; their termination is not convergence to an optimum. Exact MWIS is guarded for tiny hard instances. No distributed fixed-point guarantee, hardware GPU acceleration, or live radio deadline has been demonstrated. These were research goals, and their present evidence status remains visible in the [coverage map](coverage.md).

```bash
python experiments/run_compute_review.py --repeats 3 --out-dir outputs/computation
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/build_full_review_figures.py
```

The verifier checks all twelve configurations, row identities, arithmetic, quality invariance across timing replays, all three full/incremental comparisons, pair accounting, and source/table fingerprints. The [historical collection](baseline/README.md) preserves every earlier profile and comprehensive table, including the earlier Default-A `wdr_local_search` results whose source implementation is missing.
