# 11. Better schedules through objective-aware choices and local coordination

[Joint-search results](../reports/boundary_scheduling/README.md) · [Fast combined rule](../reports/guarded_marginal/README.md) · [Implementation](../rrmbg/boundary_scheduler.py)

Two additions improve the original CGWS schedules. A **guarded marginal rule** combines WDR's conflict-pressure ordering with the full objective's marginal gains. A **boundary-conditioned search** changes several interacting actions together. Both retain the original candidate types, feasibility rules and evaluator.

On Default-C with the aggregate reuse penalty, guarded marginal improves the mean paired objective by **3.19%** over WDR at a **4.53 ms** median complete-call cost. Guided local search reaches **4.52%** improvement in its 50 ms incumbent trajectory. The practical choice is a fast improvement pass for a small computation budget, or joint optimization when additional quality is worth more work.

## Advantage 1: combine two useful decision rules

WDR discounts an action's reward by its active conflict pressure. This can favor several compatible actions over one attractive but disruptive action. True-marginal greedy instead chooses the largest positive increase in the full objective:

```math
F(S)=\sum_{i\in S}w_i-\sum_{\{i,j\}\subseteq S}C_{ij}
-\lambda_h\sum_r g(k_r(S)),\qquad g(k)=\max(0,k-\tau)^2.
```

Here H specifies hard exclusions, C contains nonnegative pair costs, and the aggregate coefficient is zero outside the higher-order condition. A PUSCH MU2 action contributes one aggregate-load unit per covered PRB; a PUCCH action contributes zero. These conventions match the original evaluator.

The two orderings complement each other. The new [guarded rule](../rrmbg/guarded_marginal.py) computes both feasible schedules and keeps the better one:

```math
F(S_{\mathrm{guard}})=\max\{F(S_{\mathrm{WDR}}),F(S_{\mathrm{marginal}})\}.
```

This quality guarantee follows directly from selection, without assumptions about the graph. The code retains WDR on ties and uses a numerical improvement tolerance of $`10^{-10}`$. Across all 144 tested snapshot–condition cases, the combined rule improves **49** and ties **95**, with no losses. It is a small algorithmic addition with an immediately usable benefit.

## Advantage 2: coordinate an interacting region exactly

A greedy ordering commits to one action at a time. A local region U allows several choices to change together while keeping the exterior T fixed. User alternatives, pair penalties and shared PUSCH PRBs determine the interactions; geographical or interval proximity alone is insufficient.

The exterior's effect can be compressed into three sufficient statistics:

```math
b_i=\mathbf 1[\exists j\in T:H_{ij}=1],\qquad
h_i=\sum_{j\in T}C_{ij},\qquad a_r=k_r(T).
```

They describe **which interior actions are blocked, what pair cost each action pays to the exterior, and how much resource load is already present**. The conditional objective is

```math
f_T(X)=\sum_{i\in X}(w_i-h_i)
-\sum_{\{i,j\}\subseteq X}C_{ij}
-\lambda_h\sum_r\left[g(a_r+k_r(X))-g(a_r)\right],\qquad X\subseteq U.
```

For an internally feasible X whose selected actions have $`b_i=0`$,

```math
F(T\cup X)=F(T)+f_T(X).
```

**Proof.** Split rewards and pair costs into interior, exterior and crossing terms. Exterior terms are constant, and crossing terms give h. Split each resource load into its exterior and interior parts, then subtract the exterior aggregate cost. The mask b accounts for crossing hard conflicts.

This identity works on the original candidate graph, including cycles and distant alternatives belonging to the same user. It gives a concrete answer to part of the local/global question: **a local decision can account for the whole current schedule through a small, objective-specific boundary description**. The earlier [locality study](10_local_reasoning_and_global_coordination.md) investigates when even an unknown exterior can cease to matter. Here the current exterior is known and summarized exactly.

A region contains a candidate, its selected hard blockers and additional interacting candidates together with their blockers. Joint search can therefore replace several incumbent actions at once. In the [four-action example](03_methods.md#a-concrete-success-and-a-counterexample), it replaces rewards $`5+1+1`$ by one action worth 9. Marginal greedy also finds 9 in that example; the randomized comparisons measure the additional value of joint search beyond that simpler correction.

## Advantage 3: use diminishing returns to control search

Pair penalties are nonnegative and the load cost is convex. Adding more actions therefore reduces the marginal gain of any remaining action. At a search node with chosen interior Y, remaining candidates R and current marginal gains $`d_i`$, this gives

```math
\max_{Z\subseteq R}f_T(Y\cup Z)
\le f_T(Y)+\sum_{i\in R}\max(0,d_i).
```

**Proof.** Telescope the gains of any extension Z. Each successive gain is at most the corresponding gain at Y. Keeping only positive contributions and ignoring further conflicts yields the bound.

The solver uses this bound to prune unpromising branches. It starts from the incumbent interior, retains its best feasible result on interruption, and records the remaining-search upper bound. Every proposed update is checked against the complete original objective before acceptance. Consequently, accepted schedules remain feasible and improve monotonically from WDR. A completed region solve is optimal for its fixed exterior.

Strict improvement over finitely many schedules permits only finitely many accepted improving updates. For budgeted runs, the useful observable is the gain trajectory: how much improvement arrives, and how early. Local search gaps concern their particular fixed exteriors; a full-graph region makes the same bound global.

## Quality per unit of computation

The study compares guided, random and cyclic region orders using the same local solver. It also includes true-marginal greedy and perturbed marginal restarts. This reveals both the value of the search kernel and the value of choosing its regions well.

At 32 attempted regions, guided search gives **5.70%** mean paired improvement on Default-C aggregate, versus **5.20%** for random and **4.85%** for cyclic ordering. At 50 ms, guided reaches 4.52%, random 4.40% and cyclic 3.72%. Guided search uses fewer, more productive regions, while its current selection procedure is expensive: region selection/building occupies about **85%** of mean runtime in this setting. This is the clearest opportunity for the next improvement.

Let n be all candidates, u users, k incumbent selections, R configured PRBs, m region candidates, r PRBs touched by that region, J attempted regions and v visited search states in a region.

| Method or stage | Current computational work | Optimization opportunity |
|---|---|---|
| Original WDR | Sum of squared active-set sizes; $`O(n^3)`$ worst case | Maintain conflict pressure incrementally |
| True-marginal pass | At most n selections; each uses vector gains, an $`O(nR)`$ aggregate incidence product when enabled, and a full evaluation | Reuse marginal/load updates and avoid repeated full evaluation in a production kernel |
| Guarded marginal | WDR + one marginal pass + validation | Share validation and cached objective data between passes |
| Input checks and representation | $`O(n^2u)`$ user-incidence validation, $`O(n^2)`$ interval-overlap construction and $`O(nR)`$ PRB-incidence construction | Vectorized batch preprocessing and reusable static checks |
| One fixed boundary | $`O(mk+m^2+(m+k)R)`$ | Update only boundary terms changed by accepted actions |
| One region solve | $`O(v(m^2+mr))`$; node budget caps v | Incremental marginals, tighter bounds and adaptive region size |
| Guided region order | Scan eligible roots and build their exchange boundaries before each attempt | Cached priorities and batched gain/cost estimates |

The true-marginal pass also incurs full-evaluation work after each addition; the saved timings include it. Dense storage is $`O(n^2+nR+nu)`$, local region data are $`O(m^2+mr)`$, and optional histories grow with recorded events. Uncapped local search is exponential in m, so region size is a quality–cost decision. The implementation uses a 14-candidate cap and a 4,096-node budget per region.

## Communication and architecture

The boundary identity defines a compact dispatch interface. With uint32 candidate/PRB IDs, uint8 blocking flags, float64 external pair costs and uint32 external loads, a selected region needs

```math
B_{\mathrm{request}}=4m+m+8m+4r+4r=13m+8r
```

bytes of dynamic fields, followed by a reply of 4 bytes per selected interior index. Aggregate fields are omitted in hard/pair-only conditions. Thus the dynamic description scales as $`O(m+r)`$, and the total over J regions is the sum of those region payloads. On Default-C aggregate, the 50 ms guided run averages about **932 request bytes and 48 reply bytes**, versus **4,755 and 253** for random ordering: better region selection also reduces the number of dispatched search tasks.

| Computation | CPU affinity | Useful GPU direction |
|---|---|---|
| Conflict pressure and marginal vectors | Efficient NumPy work for the current small instances | Batch many independent slots and gain vectors |
| Boundary construction and root scoring | Benefits from cached updates and compact arrays | Batch candidate-region scores with shared shapes |
| Branch-and-bound | Irregular stacks and pruning suit CPU control flow | Batch independent regions where enough parallel work exists |
| Accepted schedule updates | Sequential objective/feasibility decisions | Keep final acceptance centralized or coordinate interacting regions |

The promising split is **batch scoring, selective exact search**. A GPU implementation would need enough simultaneous work to amortize transfers and launches; the irregular search itself benefits first from better bounds and less repeated calculation.

## Allocate computation where it changes the schedule

The next priority is to retain the observed quality gains while making region selection cheaper:

1. **Incremental boundary updates.** Maintain external costs, loads and hard-blocker counts after an accepted exchange. Counts matter because removing one blocker may leave others.
2. **Rank regions by expected gain per unit cost.** Reuse promising regions, batch their features and adapt the region cap. Compare the resulting quality–time curve with random ordering and marginal restarts.
3. **Share a boundary across alternative proposals.** The [batch-search extension](12_boundary_batch_search.md) builds several inexpensive replacements from one snapshot, then accepts compatible changes together. Its explicit region, proposal and round budgets make the extra work measurable. Learning a region-value predictor remains a possible later extension; the current algorithm uses objective-aware scores and structural compatibility.

A candidate priority is

```math
p(U)=\frac{\widehat{\Delta F}(U)}{\varepsilon+\widehat t(U)+\alpha\widehat B(U)}.
```

Here estimated time and $`\varepsilon`$ are measured in milliseconds, and $`\alpha`$ has units of milliseconds per byte; set $`\alpha`$ to zero for the current in-memory computation. This ratio is a possible future controller. The guarded, boundary-conditioned and [batch-search](12_boundary_batch_search.md) schedulers are implemented as separate additions. It extends the mathematical research question from “how far must information travel?” to “which interactions justify extra coordination under a fixed resource budget?”

Neighborhood optimization has an established foundation in Fischetti and Lodi's [Local branching](https://link.springer.com/article/10.1007/s10107-003-0395-5). Liu, Fischetti and Lodi's [Revisiting local branching with a machine learning lens](https://arxiv.org/abs/2112.02195) studies learned neighborhood sizes and time limits. The project builds on that idea with CGWS-specific exact boundary statistics, the original aggregate objective and a measured cost-based region-selection problem.

## Experimental conditions and interpretation

The experiments use the existing synthetic candidate generator, four presets, 48 independent main snapshots and three conditions, with three shuffled CPU timing replays. The machine has an Intel Core Ultra 9 185H and an RTX 4060 Laptop GPU; these measurements execute NumPy on CPU. Default-C has 20 users and 52 PRBs. Percentage gains average matched per-instance improvements over WDR. The guarded supplement reuses the frozen main inputs after the first comparison motivated that combined rule.

The 50 ms figures score completed feasible incumbent events by 50 ms; the guided call itself returns at a median 52.53 ms in the highlighted aggregate setting. Graph construction is recorded separately. The boundary bytes are logical dispatch fields, assuming shared static model data, and exclude global region selection and protocol overhead; the current runs send no network messages. GPU execution and network latency remain future measurements. Throughput and fairness accompany the objective in the tables because they reflect different aspects of the chosen schedule.
