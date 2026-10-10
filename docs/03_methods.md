# 3. Selection rules and their tradeoffs

[Problem](01_problem.md) · [Formulation](02_formulation.md) · [Evaluation](04_evaluation.md) · [Results](../reports/README.md)

The main algorithms share a finite candidate set, candidate rewards, and a condition-specific hard-conflict matrix. They differ in what information guides the next choice. The baseline methods below are implemented in [algorithms.py](../rrmbg/algorithms.py). The later [boundary-conditioned scheduler](11_boundary_conditioned_scheduling.md) adds joint improvement under the same objective in a separate module, with a true-objective marginal control and matched time-budget comparisons.

## What guides the next choice?

| Method | Next-choice rule | How feasibility is maintained | Purpose |
|---|---|---|---|
| First Fit | Predetermined control/resource/reward order | Check hard conflicts against selected actions | Order-dependent feasibility baseline |
| Weight Greedy | Largest active reward | Remove selected action and hard neighbors | Isolate reward-based selection |
| Mask Matrix | Largest active reward | Mask every shared user or PRB | Compare a strict incidence representation |
| WDR Greedy | Reward divided by active conflict pressure plus one | Remove selected action and hard neighbors | Test a low-cost proxy for blocked opportunities |
| Exact MWIS | Branch-and-bound search | Explore hard-feasible subsets | Small-instance reference for the hard additive objective |

The strict Mask Matrix baseline uses its own user/PRB constraints even when the experiment's graph condition is relaxed. Consequently, its comparison with a graph heuristic in a relaxed condition changes both the effective feasible set and, potentially, the selection rule.

## First Fit: an explicit ordering choice

First Fit sorts candidates lexicographically by:

1. PUCCH actions before PUSCH actions;
2. starting PRB in ascending order;
3. reward in descending order.

Exact ties retain input order. It accepts a candidate if that candidate has no hard edge to any selected action. The output is hard-feasible by construction: every addition preserves the invariant that the selected set contains no hard edge.

This particular control-first rule can select a user's control action before considering its data actions. Since all same-user alternatives are exclusive, that choice can suppress data throughput. Such behavior is a property of this implementation's order, rather than a conclusion about every algorithm called First Fit.

## Weight Greedy: reward with hard-neighbor removal

Let $`A`$ be the active candidates and $`S`$ the selected set, initially $`V`$ and the empty set. With $`N_H(i)`$ denoting hard neighbors, each iteration is

```math
i^*\in\arg\max_{i\in A}w_i,\qquad
S\leftarrow S\cup\{i^*\},\qquad
A\leftarrow A\setminus(\{i^*\}\cup N_H(i^*)).
```

Ties choose the first active candidate in input-index order. Removing hard neighbors maintains feasibility. The algorithm does not subtract soft penalties when ranking candidates, and it does not check whether an addition reduces the final penalized objective. In relaxed conditions, a higher result can arise from allowing more combinations even though the ranking rule still uses reward alone.

## Mask Matrix: the same strict greedy rule in another representation

Using the candidate-user matrix $`U`$ and candidate-PRB matrix $`R`$ defined in the [formulation](02_formulation.md), selecting $`i`$ blocks candidate $`j`$ when

```math
\left(\exists u: U_{ju}U_{iu}=1\right)
\quad\text{or}\quad
\left(\exists r:R_{jr}R_{ir}=1\right).
```

The implementation computes those existence tests with Boolean matrix-vector operations. It then chooses the next highest-weight active candidate.

For one slot under `hard_binary`, these masks block exactly the candidates removed by Weight Greedy. Both methods start from the same active set and resolve reward ties by input index. Inductively, their next choice and remaining active set coincide at every iteration, so their selected sequences coincide. Equal outcomes here verify equivalent constraints and selection logic.

In relaxed conditions, Mask Matrix continues to forbid all shared PRBs. It does not read the soft matrix to decide which overlaps to tolerate. The baseline is a custom implementation of incidence-mask scheduling; it is not a reproduction or performance evaluation of a vendor scheduler. Matrix-shaped operations alone do not demonstrate GPU speedup.

## WDR: discount reward by active conflict pressure

WDR denotes weight-to-degree ratio in the hard model. In the relaxed models, degree is extended to weighted pressure. Define

```math
P=H+C,\qquad p_i(A)=\sum_{j\in A}P_{ij},\qquad
s_i(A)=\frac{w_i}{1+p_i(A)}.
```

The algorithm selects an active maximizer of $`s_i(A)`$, using input-index order for ties, and applies the same hard-neighbor removal as Weight Greedy. It recalculates pressure on the remaining candidates after each selection. Under `hard_binary`, $`C=0`$ and $`p_i(A)`$ is active degree.

The denominator estimates how disruptive an action is to remaining alternatives. It counts hard conflicts without valuing the blocked alternatives individually. Adding unit hard-edge costs and soft penalties also fixes a heuristic scale: the soft penalty coefficient affects both the evaluation objective and WDR's ordering.

This pressure is not the marginal loss caused by adding a candidate to the selected set. The actual marginal objective includes penalties against already selected actions and the change in aggregate load cost, as derived in the [formulation](02_formulation.md). Current WDR uses neither that complete marginal value nor a negative-marginal stopping rule. The higher-order coefficient and threshold affect final scoring, but do not enter single-cell WDR selection.

## A concrete success and a counterexample

Consider four data actions from different users in one slot. Their hard conflicts arise only from these half-open PRB intervals:

| Action | Interval | Reward | Hard neighbors |
|---|---|---:|---|
| A | $`[0,6)`$ | 9 | B, C, D |
| B | $`[0,2)`$ | 5 | A |
| C | $`[2,4)`$ | 5 | A |
| D | $`[4,6)`$ | 5 | A |

```mermaid
graph LR
    B["B: weight 5"] --- A["A: weight 9"]
    C["C: weight 5"] --- A
    D["D: weight 5"] --- A
```

Weight Greedy and Mask Matrix choose A and obtain 9. WDR initially assigns A score $`9/4=2.25`$ and each leaf score $`5/2=2.5`$. Choosing a leaf removes A, after which all three leaves are selected, yielding 15.

Now change the leaf rewards to 5, 1, and 1. WDR still begins with B, but the three leaves total only 7. Weight Greedy still obtains 9. The example shows both the value and the limitation of degree discounting: it sees how many alternatives are blocked, without computing their best joint value. No general dominance or approximation ratio for WDR follows from these examples.

The same graph explains why the feasible family is generally not a matroid. Both $`\{A\}`$ and $`\{B,C,D\}`$ are independent, but no element of the larger set can be added to the smaller one while preserving independence. The usual matroid augmentation property fails. This concerns independent **vertex** sets, rather than the acyclic edge sets of a graphic matroid.

For the standard connection between greedy optimization and matroids, see [UMass Advanced Algorithms, Lecture 5](https://people.cs.umass.edu/~mcgregor/611S24/lec05.pdf). The two numerical examples and the strict resource-packing bound below have [reproducible finite checks](../reports/mathematical_checks.md).

## A standard bound for the strict reward-greedy baseline

Some structure is nevertheless available from the resource sets. Suppose all rewards are nonnegative, each $`Q_i`$ is nonempty, and

```math
b=\max_i|Q_i|.
```

For the strict additive objective, let $`S_g`$ be the Weight Greedy result and $`S^*`$ an optimum. The standard set-packing charging argument gives

```math
\sum_{i\in S_g}w_i\ge\frac1b\sum_{i\in S^*}w_i.
```

To see this, assign each optimal action to the first greedy action that removes it, assigning an action to itself if selected by both. At that iteration the optimal action was still active, so its weight is at most the greedy action's weight. The resource sets of the optimal actions are mutually disjoint. Since every assigned optimal action intersects the greedy action's resource set, there can be at most $`b`$ assigned actions. Summing the charges proves the inequality.

Current presets use at most six PRBs and two user identities per candidate, so $`b\le8`$. The resulting $`1/8`$ bound is conservative; an instance may have a smaller $`b`$. This is an application of a standard argument to the model, not an empirical approximation ratio or a new theorem. It applies to Weight Greedy and its equivalent strict Mask Matrix schedule. It does not transfer automatically to WDR, relaxed objectives, or distributed coordination.

## Exact reference and computational cost

`exact_mwis` branches on including or excluding a candidate. Including it removes its hard neighbors. With nonnegative rewards, the current reward plus the sum of all remaining rewards is an upper bound, so branches whose bound cannot improve the incumbent are pruned. The implementation uses floating-point rewards and a small comparison tolerance.

This reference optimizes the additive reward under hard conflicts. It supplies a matching optimum for `hard_binary`; it is not an exact solver for the pairwise or higher-order objective. The default candidate limit is 26, and larger instances are skipped.

For $`n`$ candidates, $`k\le n`$ selected actions, $`m`$ users, and $`L`$ PRBs, the current dense implementations have the following costs. These describe the code's operations, rather than the best possible implementation of each idea.

| Operation | Time scale | Main qualification |
|---|---|---|
| Full pair construction | $`O(n^2)`$ pair evaluations | User groups contain at most two users |
| First Fit | $`O(n\log n+nk)`$ | Sort, then compare to accepted actions |
| Weight Greedy | $`O(kn)`$ | Repeated active scans and neighbor masks |
| Mask Matrix | $`O(kn(m+L))`$ | Dense user/PRB mask products |
| WDR | $`O(\sum_{j=1}^k a_j^2)`$ | $`a_j`$ is active-set size; at worst $`O(n^3)`$ |
| Exact search | Exponential worst case | Candidate guard limits its intended use |

The graph stores dense $`n\times n`$ arrays. WDR extracts and reduces the active pressure submatrix repeatedly; current code does not maintain row sums incrementally. The experiment builds a shared graph before running the solvers, even though Mask Matrix's own selection does not require it. Therefore graph-build time and solver time must be reported separately.

The [full computational analysis](05_computational_structure.md) includes setup/storage costs, finite termination, all operation-count fields, CPU repetitions and hardware-affinity qualifications. [Representation comparison](07_representation_and_method_comparison.md) keeps these computational questions separate from domain capability.

## Reusing relations across slots

[incremental_graph.py](../rrmbg/incremental_graph.py) caches pair relations using each candidate's users, action type, interval, and duplicate-occurrence index. The slot number and reward are excluded, allowing structurally unchanged candidates to reuse their relations across slots. The selected schedule is recomputed.

This is valid only while the relation-defining context is unchanged. The standard experiment keeps the correlation array fixed within a seed and resets context between seeds. A change to correlations or penalty definitions requires invalidation; a cache key must not be interpreted as permission to mutate the underlying channel context silently.

The incremental builder still traverses candidate pairs and assembles dense matrices. It can reduce relation recomputation, but does not remove the quadratic assembly work. Cache reuse, construction time, and end-to-end time measure different effects and must be checked separately.

## Optional multi-cell extension

[distributed.py](../rrmbg/distributed.py) simulates neighboring local scheduling problems in one process. Its four schemes are local WDR without messages, exchange of conservative PRB masks followed by local Mask Matrix selection, exchange of selected boundary candidates/relations followed by price-adjusted local WDR, and centralized WDR on the combined candidate graph.

The centralized row is another heuristic. It is not a global optimum or an upper bound. Payload counts use fixed bytes per vertex, edge, or mask entry; coordination latency is a fixed one-hop delay multiplied by effective rounds. They are simulation assumptions rather than measured networking performance.

The extension also uses a separate scoring model: its final objective subtracts inter-cell penalties and a global PRB-sharing term, while its local solvers use their local models. Local soft penalties are not subtracted by the distributed evaluator. In addition, the global graph's inter-cell pressure includes an MU-dependent factor absent from the final inter-cell pair penalty. The aggregate term counts PUSCH actions across all cells, including non-neighboring cells. These choices mean the selection pressure and reported objective are not identical functions.

The extension is useful for inspecting a particular information/cost tradeoff. It does not currently establish distributed convergence, global hard feasibility under all budgets, or an approximation guarantee for the single-cell objective. Its results should be interpreted within its own [evaluation protocol](04_evaluation.md), separately from the main single-cell comparisons.

The [extension analysis](06_extensions_and_research_directions.md) develops the message-cost equations, relation updates, and a conditional error bound for omitted soft information. It also sets out the open questions raised by these experiments.
