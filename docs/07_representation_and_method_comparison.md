# 7. Comparing representations and methods

[Problem](01_problem.md) · [Formulation](02_formulation.md) · [Methods](03_methods.md) · [Extensions](06_extensions_and_research_directions.md) · [Results and coverage](../reports/coverage.md)

A complete comparison must explain the wireless decision represented, the mathematical rule used, the resulting schedule, and the computation needed to obtain it. This document preserves those comparison dimensions while separating experimental measurements, operation-count proxies, mathematical properties, and qualitative judgments.

## Why a matrix baseline and a graph heuristic both belong here

The same candidate action consumes user identities and a contiguous PRB interval. There are two direct ways to find incompatible alternatives:

```mermaid
flowchart TD
    A["Shared candidate actions and rewards"] --> B["Candidate-user and candidate-PRB incidence"]
    A --> C["Hard adjacency and optional pair costs"]
    B --> D["Pick highest reward"]
    D --> E["Mask candidates sharing a user or PRB"]
    E --> D
    C --> F["Weight Greedy: highest reward"]
    C --> G["WDR: reward divided by active pressure plus one"]
    F --> H["Remove chosen action and hard neighbors"]
    G --> I["Remove chosen action and hard neighbors"]
    H --> F
    I --> G
```

This diagram contrasts implemented routes, not mutually exclusive mathematical languages. The graph is stored in matrices. Incidence matrices can also support weighted, sparse, or richer models if their operations are changed.

For one slot in the hard condition, candidate-user incidence $U$ and candidate-PRB incidence $R$ give

$$
H_{ij}=\mathbf1[(UU^\top+RR^\top)_{ij}>0],\qquad i\ne j.
$$

The binary resource-capacity and pairwise-conflict constraints have the same feasible set. The [formulation](02_formulation.md#why-resource-matrices-describe-the-same-binary-problem) proves this and explains why their continuous relaxations can differ. With the same reward order and tie handling, Weight Greedy and Mask Matrix consequently select the same hard-condition schedule.

WDR changes the decision rule to $w_i/(1+\sum_{j\in A}(H_{ij}+C_{ij}))$, where $A$ is the active set. The extra signal is active conflict pressure. It can be computed using matrix operations too; its potential benefit comes from using different information to rank actions.

Under relaxed conditions, the implementation changes another layer: graph solvers retain only shared-user hard edges, while Mask Matrix continues to exclude every shared PRB. Different outcomes then mix a feasible-set change with any selection-rule difference. This does not establish that matrices are incapable of representing soft interference.

## The Aerial connection and its scope

NVIDIA Aerial motivated the project's interest in how scheduling operations can be expressed for accelerated computation. Official cuMAC documentation describes GPU-offloaded MAC scheduling, proportional-fair UE selection, PRB allocation, multi-cell CUDA scheduling, and MU-MIMO grouping based on channel information. Those are broader capabilities than a binary resource-exclusion mask. See the [NVIDIA cuMAC Developer Guide](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cumac/developer_guide.html).

CGWS's `mask_matrix` is a custom score-and-incidence-mask baseline. It uses neither NVIDIA source code nor cuMAC APIs, and does not reproduce cuMAC's proportional-fair policy, channel processing, MU-MIMO grouping, or CUDA execution. Its fixed SU priority factor is not a history-based proportional-fair update. The Aerial association identifies engineering motivation; it does not identify a validated implementation equivalence or a vendor performance comparison.

The comparison can therefore answer whether two implementations of strict exclusion incur different local CPU costs, and whether active-pressure ranking changes synthetic scheduling quality. It cannot answer whether this WDR implementation outperforms NVIDIA Aerial.

## Seven groups of comparison dimensions

| Group | Questions retained in the comparison | Evidence and interpretation |
|---|---|---|
| A. Problem-domain fit | Are control/data alternatives, MU2 actions, and contiguous intervals represented? Are feasibility and value separate? | Inspect candidate fields, filtering, relation rules, and concrete selected schedules |
| B. Mathematical structure | What feasible family and objective are used? Does the rule use topology or exact search? Which extensions are only proposed? | Equations, source correspondence, proofs, counterexamples, and the [extension status table](06_extensions_and_research_directions.md#five-research-directions-and-their-present-status) |
| C. Experimental performance | What are objective, rate proxy, utilization, fairness, MU2 count, conflicts, runtime, and toy exact gaps? | Matched seed-slot inputs and condition-specific result tables; no universal ranking from one metric |
| D. Compute shape and hardware fit | Which scalar, vector, matrix, reduction, and mask operations occur? What is actually timed? | Explicit operation-count model and CPU timing; hardware affinity is a proxy, not measured GPU performance |
| E. Slot-update scalability | How many relations are evaluated or reused? Is the result unchanged? What happens to construction time? | Full/incremental matrix and schedule equality plus separate pair counts and timing |
| F. Multidimensional summary | Which tradeoffs are visible after normalization? Which axes are judgment calls? | Preserve normalization formulas and manual-score provenance; use reasoned comparisons rather than interpret composite scores as experimental proof |
| G. Distributed coordination | What quality remains under byte and round budgets? How much information is visible? What latency is modeled? | Separate multi-cell score, payload and message estimates, round counts, local-solver controls, and centralized-heuristic qualification |

The [evaluation design](04_evaluation.md) defines the metrics and controls. Detailed computation and coordination evidence are in [Computation](../reports/computation.md) and [Coordination](../reports/coordination.md). The [baseline archive](../reports/baseline/README.md) preserves the earlier comparison products with their original values and figure identities.

## A reasoned capability matrix

The cells below describe current operations rather than assigned quality scores. All methods receive the same candidate construction in a matched experiment.

| Property | First Fit | Weight Greedy | Mask Matrix | WDR | Exact MWIS |
|---|---|---|---|---|---|
| MU2 and contiguous intervals | Accepted as complete candidates | Same | Same | Same | Same, within size guard |
| Choice signal | PUCCH-first, start-PRB, reward order | Reward | Reward | Reward / active pressure | Additive reward explored by search |
| Hard feasibility | Check against selected actions | Remove hard neighbors | Remove shared-user/PRB candidates | Remove hard neighbors | Search hard-feasible subsets |
| Soft matrix in selection | No | No | No | Active-pressure sum | No; hard-objective reference only |
| Aggregate cost in selection | No | No | No | No | No |
| Main selection computation | Sorting and conditional checks | Active maximum and Boolean masking | Incidence products and Boolean masking | Active submatrix extraction and row sums | Branches, bounds, and bit masks |
| Benefit to investigate | Low-overhead construction of a feasible set | Reward quality with low selection cost | Explicit resource masking and alternative implementation | Avoiding choices that block useful alternatives | Quantifying small hard-instance losses |
| Main limitation | Ordering can consume a user's data opportunity with a control choice | Ignores the value of excluded combinations | Remains strict in relaxed experiments | Pressure can misprice alternatives; no general guarantee supplied | Exponential worst-case search; omits relaxed penalties |

Every selected action has a contiguous interval because of the generator, not because WDR repairs contiguity. Every algorithm can choose MU2 because MU2 is a candidate type; a larger selected-MU2 count alone does not prove better pair quality. Zero modeled conflicts certifies the active model's pairwise constraints, not real radio feasibility.

For positive generated rewards, the graph greedy procedures terminate after at most $n$ additions because each addition removes at least itself. They normally produce maximal hard-independent sets: no remaining candidate can simply be added. A maximal set need not have maximum cardinality or maximum reward. Under relaxed costs, a maximal hard-feasible set can even contain additions whose net marginal objective is negative.

## Following an entire run without mixing costs

The experiment first generates user state and candidate actions, constructs the shared relation model, calls each selection procedure, evaluates its schedule, and finally writes tables or figures. Within that flow:

- Graph construction is shared by the experiment even when Mask Matrix's selector does not use the graph.
- Solver timing includes each method's own setup and selection loop, but excludes candidate generation, shared graph construction, evaluation, and plotting.
- Incremental caching concerns pair construction across slots. It is not a feature exclusive to WDR; the resulting model can be used by other graph solvers.
- Scalar/vector/matrix classifications describe the modeled operations. They do not partition measured execution time, and some direct workload counters overlap.

For example, WDR's matrix reductions can have a high matrix-operation share while also performing more work than Weight Greedy. Both statements may be true. A larger matrix share is useful implementation information, without implying a shorter execution time on a GPU or CPU. The exact cost model is documented in the [computation report](../reports/computation.md).

## Reading the retained multidimensional figures

The baseline includes condition-quality plots, reward/penalty decompositions, computation/scalability figures, a normalized heatmap, a Pareto-style view, a radar profile, domain-fit graphics, mathematical diagrams, and distributed budget figures. Their purposes differ. The [baseline archive](../reports/baseline/README.md) retains the original products and annotations; the [coverage index](../reports/coverage.md) maps them to the current reading route.

### Normalized numerical columns

The earlier multidimensional summary averaged objective, throughput proxy, spatial reuse, fairness, MU2 count, and solver time across the three conditions. Its `Soft/higher robustness` column was the mean objective over the two relaxed conditions. That label should be read as a relaxed-condition score, not as a sensitivity experiment or a robustness guarantee.

For a higher-is-better quantity $z_a$ of algorithm $a$, the earlier display used $z_a/\max_b z_b$ when the maximum was positive, clipped to $[0,1]$. Runtime efficiency used $\min_{b:z_b>0}z_b/z_a$ for positive runtimes. The `GPU affinity` value was the profiler's assigned formula rather than a measured GPU result; it was inserted directly instead of normalized with these rules.

Thus normalized rows depend on the chosen methods, scenarios, scaling rules, and timing observations. Averaging objectives from different conditions is a descriptive composite, not an estimate of one common optimization target. A Pareto position involving a proxy axis has the meaning of that proxy, and is not automatically a hardware frontier.

### Manually assigned design scores

The earlier heatmap/radar also used three fixed judgment columns: topology awareness, interference expressiveness, and incremental lifecycle. The original values are retained in the baseline; they were assigned as follows:

| Method | Topology awareness | Interference expressiveness | Incremental lifecycle |
|---|---:|---:|---:|
| First Fit | 0.10 | 0.15 | 0.20 |
| Mask Matrix | 0.30 | 0.40 | 0.35 |
| Weight Greedy | 0.65 | 0.70 | 0.80 |
| WDR | 1.00 | 0.95 | 1.00 |

These are **historical manual ratings**, not measurements or probabilities. The legacy `overall_score` combined 75% of the mean of the eight numerical/proxy columns with 25% of the mean of these three ratings. The weights were design choices. A resulting high aggregate rank therefore partly reflects the assigned judgments.

A second retained domain-fit rubric assigned eight scores per method: hard feasibility, reward objective, MU2 pairing, soft interference, higher-order pressure, opportunity cost, slot lifecycle, and GPU/matrix shape. Its mean, heatmap intensities, and problem-to-scheme line thicknesses were also hand-scored illustration. They are not test pass rates, accuracy values, or observed performance.

Several labels need the implementation qualifications shown above: current WDR does not include higher-order cost in its decision, caching is a model-construction facility, and incidence matrices can encode richer models than this strict baseline. The reasoned capability matrix supplies the current comparison of what the code actually does. The old ratings remain available as earlier interpretive artifacts, with their evidence status visible.

## Which conclusions each comparison permits

| Observed or derived comparison | Supported conclusion | Additional inference requiring separate evidence |
|---|---|---|
| Weight Greedy equals Mask Matrix in strict schedules | Same binary constraints and reward rule are implemented consistently | A representation is generally superior |
| WDR changes reward, throughput, fairness, or time on matched inputs | The active-pressure rule reaches a different tradeoff on those instances | WDR dominates across graphs or penalties |
| Relaxed graph schemes exceed a strict-mask objective | The allowed combinations and charged penalties support that outcome in the stated model | All gains come from topology-aware ordering |
| Full and incremental construction agree while pair evaluations fall | Valid cached relations save recomputation for that sequence | Sparse or linear-time dynamic optimization has been implemented |
| A boundary scheme scores near centralized WDR | A limited-information heuristic approaches that particular reference | Proximity to global optimum, convergence, or real networking performance |
| A matrix-heavy operation profile has a high affinity score | The chosen counting rubric labels the work as matrix-heavy | Tensor Core use, GPU utilization, or measured acceleration |

The resulting research comparison preserves all seven dimensions while keeping their evidentiary roles distinct. Exact definitions and equations are in [Formulation](02_formulation.md), selection details and counterexamples in [Methods](03_methods.md), and incomplete-information analysis and future directions in [Extensions](06_extensions_and_research_directions.md).
