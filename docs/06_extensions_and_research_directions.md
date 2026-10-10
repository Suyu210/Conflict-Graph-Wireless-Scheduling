# 6. Dynamic relations, distributed information, and research directions

[Formulation](02_formulation.md) · [Methods](03_methods.md) · [Evaluation](04_evaluation.md) · [Method comparison](07_representation_and_method_comparison.md) · [Experiment index](../reports/coverage.md)

The main study selects actions within a single slot. Across similar slots, many pair relations repeat. Across neighboring cells, some useful relations are hidden unless they are communicated. The two implemented extensions examine these costs: exact caching reduces recomputation, while limited messages change the information available for selection. Their limitations lead to the research questions at the end of this chapter.

## Three different meanings of a changing graph

| Level | What changes? | Current status |
|---|---|---|
| Inside a solver call | Active candidates after a choice and hard-neighbor removal | Implemented; the slot's underlying relation matrices stay fixed |
| Between slots | Candidate shapes and the pair relations needed for the new slot | Implemented full construction and pair-relation caching; the schedule is solved again |
| Across a planning horizon | Decisions at one time impose constraints or costs at a later time | Proposed temporal model; no inter-slot decision edges or joint horizon solver |

These levels have different mathematical meanings. An active mask is a search state. A cache is a way to avoid repeating a computation. A temporal constraint is part of the optimization problem itself. Reusing a relation from slot $`t`$ does not introduce a causal dependence of the decision at $`t+1`$ on the selected action at $`t`$.

### Full and incremental relation lifecycles

For one slot, full construction evaluates every unordered candidate pair and fills hard adjacency $`H_t`$ and pair cost $`C_t`$. It performs $`n_t(n_t-1)/2`$ pair evaluations for $`n_t`$ candidates.

The [incremental builder](../rrmbg/incremental_graph.py) instead gives every candidate a structural signature

```math
\sigma_i=(\mathcal U_i,c_i,s_i,\ell_i,o_i),
```

where $`o_i`$ distinguishes repeated occurrences of the same shape. It looks up the unordered pair of signatures in the preceding slot's cache, computes missing relations, fills the current matrices, and retains only the current cache for the next slot. Slot, weight, and rate fields are excluded because they do not affect the relation within the fixed per-seed context.

```mermaid
flowchart TD
    A["New slot: generate current candidates"] --> B["Check relation-defining context"]
    B --> C["Build structural signatures"]
    C --> D{"Pair signature cached?"}
    D -- Yes --> E["Reuse exact pair relation"]
    D -- No --> F["Evaluate hard conflict and soft cost"]
    E --> G["Assemble current dense matrices"]
    F --> G
    G --> H["Solve current slot from its full active set"]
    G --> I["Retain current pair cache"]
    I --> A
```

The context key includes condition, penalty parameters, and correlation-array identity and shape. The experiments hold the correlation values fixed inside each seed. In-place mutation of that array would not invalidate the cache automatically; a channel-dynamics experiment would require explicit context versioning or invalidation.

With a valid context, exact reuse should produce the same matrices and schedules as full construction. It changes the amount of repeated work, not the mathematical problem. The implementation still visits every pair, performs cache lookups, and allocates dense arrays, so its scan and storage remain quadratic. A heuristic expectation of roughly $`p^2`$ pair persistence under independent candidate persistence $`p`$ does not describe every generator or include the initial empty-cache slot.

Measured relation counts and construction timings are in the [computation report](../reports/computation.md), with earlier runs in the [baseline archive](../reports/baseline/README.md). Fewer relation evaluations can save construction time, but cache management has its own cost and the schedule must still be solved.

## Multi-cell coupling as a block-structured problem

The optional [distributed module](../rrmbg/distributed.py) associates each candidate with a cell. Write $`V_c`$ for cell $`c`$'s candidates and $`\mathcal N(c)`$ for its neighboring cells. The global relation matrices contain local blocks plus cross-cell blocks. A user index is local to its cell; identical user numbers in different cells do not imply the same user.

The default topology has a center connected to six outer cells and a ring connecting those six outer cells. It contains 12 undirected links, or $`D=24`$ directed neighbor links. Cross-cell relations are present only between neighboring cells and only for overlapping PUSCH actions. Different-cell PUCCH actions receive no cross-cell interaction cost in this model.

For candidate $`i`$ in cell $`c`$ and $`j`$ in neighboring cell $`d`$, let $`o_{ij}=\vert I_i\cap I_j\vert `$ be their overlapping PRB count. In the hard condition, a positive overlap between PUSCH actions is a hard edge. In relaxed conditions, the global **selection-pressure** matrix uses

```math
C^{\mathrm{global}}_{ij}=\lambda_I\eta\,o_{ij}
\left[1+0.15\max(0,|\mathcal U_i|+|\mathcal U_j|-2)\right],
```

with default $`\lambda_I=0.22`$ and neighbor coupling $`\eta=0.65`$. The bracket increases pressure for pairs involving MU2 actions. Local blocks retain the single-cell relation model.

### What the four schemes actually do

| Scheme | Available information and selection |
|---|---|
| `local_only` | Each cell runs local WDR, with no cross-cell messages |
| `distributed_mask_matrix` | Begin with local Mask Matrix; exchange selected neighbors' PUSCH occupancy masks, filter PUSCH candidates hitting those masks, and run local Mask Matrix again |
| `distributed_conflict_graph` | Begin with local WDR; export high-weight PUSCH candidates, compute prices from visible interactions with selected neighbors, and rerun local WDR with adjusted weights |
| `centralized_conflict_graph` | Build the global matrices and run one WDR selection on all candidates |

The centralized scheme is an all-information heuristic, not an optimum. The two distributed schemes also start with different local solvers. At zero effective rounds, the graph scheme returns local WDR and the mask scheme returns local Mask Matrix; their difference therefore exists before communication.

The boundary graph exports the top $`q`$ PUSCH candidates by reward from each cell to each neighbor. These are high-ranked candidate records, not geographically identified cell-edge users. An interaction is visible only when both endpoints are exported along the corresponding neighboring-cell exchange and their PRB intervals overlap.

For round $`k`$, use the previous selections $`S^{(k)}`$ to assign a visible-neighbor price

```math
\pi_i^{(k)}=\sum_{j\in S^{(k)}:\{i,j\}\text{ visible}}p_{ij},
\qquad w_i^{(k+1)}=\max(0,w_i-\pi_i^{(k)}).
```

Here $`p_{ij}=\lambda_I\eta o_{ij}`$ in relaxed conditions, or the fixed hard-conflict charge $`\kappa=100`$ in the hard condition. Every cell then reruns WDR with the adjusted rewards and its unchanged local relation matrices. Prices are computed from a common preceding selection snapshot. This is a finite-round feedback heuristic; no dual optimality, convergence, or global feasibility proof is supplied.

In particular, clipping an adjusted reward to zero does not exclude the action. WDR can still accept a zero-score action if it remains active, so a hard-conflict price is not a hard cross-cell constraint. Mask updates can also alternate between different schedules. Increasing the available rounds or bytes therefore does not establish monotone improvement.

### The reported distributed objective

The final distributed score differs from both local evaluation and the global pressure matrix. Let $`E_I(S)`$ be the selected overlapping PUSCH pairs in neighboring cells; let $`k_r(S)`$ count selected PUSCH actions on PRB $`r`$ across **all** cells. The score is

```math
F_D(S)=\sum_{i\in S}w_i-P_I(S)-\Phi_D(S)-\kappa h_I(S),
```

where, in relaxed conditions,

```math
P_I(S)=\lambda_I\eta\sum_{\{i,j\}\in E_I(S)}o_{ij},
```

and $`h_I=0`$. In the hard condition $`P_I=0`$ and $`h_I`$ counts hard cross-cell conflicts. In `higher_order`,

```math
\Phi_D(S)=\lambda_h\lambda_I\sum_r[\max(0,k_r(S)-\tau)]^2,
```

with default $`\lambda_h=0.35`$ and $`\tau=3`$; otherwise $`\Phi_D=0`$.

Within-cell soft costs are not subtracted by this evaluator. The pair term omits the MU factor used in global pressure, and the aggregate term counts non-neighboring as well as neighboring cells. These distinctions are necessary to reproduce the reported values; they also prevent treating the extension as a consistent distributed optimizer of the single-cell objective.

### Communication and latency accounting

The experiment estimates record sizes as 32 bytes per exported vertex, 16 per visible relation, and 2 per PRB mask entry. For $`K`$ effective rounds,

```math
B_G=K(32V_{\mathrm{export}}+16E_{\mathrm{visible}}),
\qquad B_M=K\,D\,L\cdot2.
```

$`V_{\mathrm{export}}`$ counts a candidate repeatedly when sent to multiple neighbors. $`E_{\mathrm{visible}}`$ counts the visible unordered cross-cell pairs. Both schemes count $`KD`$ directed messages. The formula is an assumed payload model, not serialized traffic with measured protocol overhead.

The graph exchange searches downward over $`q\le10`$ to find a candidate export that fits at least one round, then uses as many complete rounds as fit, capped by the configured maximum of two. It does not solve an optimization over all combinations of candidate count and rounds. Mask messages have fixed size per round. With $`D=24`$ and $`L=52`$, the mask model charges 2,496 bytes per round, or 4,992 for two rounds. Boolean bit-packing would define a different baseline cost and is not evaluated by this encoding.

The centralized byte estimate is $`32\vert V\vert +16\vert E_{\mathrm{positive}}\vert `$, where the latter counts positive off-diagonal pressure pairs, including local relations. It is an unconstrained reference repeated at each displayed distributed budget.

Distributed latency is reported as $`T_{\mathrm{selection}}+K\times0.35`$ ms. Centralized coordination adds two assumed hops; local-only adds none. Selection is timed in one Python process. Candidate generation, graph and boundary-exchange construction, queueing, serialization, transport, synchronization, and losses are outside that timing. A fixed-round budget is not a validated real-time deadline or a measured parallel deployment. The [coordination report](../reports/coordination.md) contains the full budget comparison.

## A conditional bound for omitted soft information

Exact valid caching and incomplete information have different error implications. Exact caching preserves the relation, so it introduces no model approximation error. A truncated message can omit a relation and change the score used for selection.

For the following analysis, fix the candidate set, rewards, aggregate penalty, and a completely correct hard-feasible family $`\mathcal I`$. Replace only the symmetric pair-cost matrix $`C`$ with an approximation $`\widetilde C`$. Define

```math
\varepsilon=\sum_{i\lt j}|C_{ij}-\widetilde C_{ij}|.
```

For every feasible selected set $`S`$,

```math
|F(S)-\widetilde F(S)|
\le\sum_{\{i,j\}\subseteq S}|C_{ij}-\widetilde C_{ij}|
\le\varepsilon.
```

Suppose a solver returns $`\widehat S\in\mathcal I`$ with a certified additive error $`\delta`$ for the approximate objective:

```math
\max_{S\in\mathcal I}\widetilde F(S)-\widetilde F(\widehat S)\le\delta.
```

For an original optimum $`S^*`$, insert the approximate objective into the difference:

```math
\begin{aligned}
F(S^*)-F(\widehat S)
&=[F(S^*)-\widetilde F(S^*)]
 +[\widetilde F(S^*)-\widetilde F(\widehat S)]\\
&\quad+[\widetilde F(\widehat S)-F(\widehat S)]\\
&\le2\varepsilon+\delta.
\end{aligned}
```

This elementary error-transfer argument does not require submodularity or a graph-specific solver. It identifies two distinct tasks: communication or approximation design controls $`\varepsilon`$; solver analysis controls $`\delta`$. Counting omitted edges alone is insufficient because their costs can differ greatly.

The bound is conditional analysis, not a numerical guarantee for the current distributed implementation. That implementation provides neither a uniform omitted-cost certificate nor a WDR additive-error certificate, and its prices and evaluator differ. If a hard edge is omitted, $`\widehat S`$ may be infeasible for $`\mathcal I`$, invalidating the premise. If only nonnegative penalties are omitted, a one-sided bound may be tighter, but that special case must first be established for the actual approximation used.

## Five research directions and their present status

| Direction | Implemented or established here | Additional work still proposed |
|---|---|---|
| Weighted and higher-order interactions | Pairwise soft costs; aggregate per-PRB scoring; conditional diminishing-returns derivation | A solver using complete marginal costs; general hyperedge constraints; MU groups larger than two |
| Spectral diagnostics | No spectral scheduling or eigenvalue experiment | Define and test a graph statistic that predicts a useful, clearly bounded outcome |
| Contiguous resource intervals | Every candidate already carries a contiguous interval | Exploit a proved special graph class or use exhaustive/structured interval generation |
| Temporal or multilayer scheduling | Exact pair cache across slots, under fixed relation context | Explicit cross-slot dependencies and a joint horizon objective/solver |
| Learned graph solvers and alternative hardware | CPU NumPy heuristics and modeled operation counts | Trained model, feasibility handling, generalization protocol, and actual hardware measurements |

### Weighted and higher-order interactions

A triple that is forbidden only when all three actions are selected cannot be represented by adding ordinary hard edges while preserving every feasible pair: any such edge would forbid one of those pairs. A genuine hyperedge constraint would be $`\sum_{i\in e}x_i\le \vert e\vert -1`$ for a forbidden combination $`e`$. That is a proposed extension. The current aggregate squared-excess cost is a different object, already evaluated but omitted from the selection rule. A useful next step would align the solver with the existing objective before expanding candidate group size.

### Spectral diagnostics

The spectral idea has a legitimate graph-theoretic starting point. For a finite simple undirected graph, Wilf's bound gives $`\chi(G)\le1+\lambda_{\max}(A)`$; the original result is in [Wilf, *The Eigenvalues of a Graph and Its Chromatic Number* (1967)](https://www2.math.upenn.edu/~wilf/website/Eigenvalues%20of%20a%20graph.pdf). Applying the result componentwise covers disconnected graphs. A proper coloring partitions vertices into independent sets, yielding the elementary unweighted lower bound $`\alpha(G)\ge \vert V\vert /(1+\lambda_{\max}(A))`$.

These statements do not predict the project's weighted throughput or map chromatic number directly to available PRBs: vertices already encode complete intervals. Multiplying every reward by a constant preserves the adjacency spectrum while scaling the optimal reward. Thus graph spectrum alone cannot provide a finite, scale-aware weighted reward bound without additional information. There is no implemented spectral congestion indicator, eigensolver benchmark, or GPU spectral acceleration in this project.

### Contiguous intervals

Contiguity is built into candidate generation, so every selected action is contiguous under every solver, including Mask Matrix. If conflicts came only from interval overlaps, the representation would be an interval graph. Shared-user conflicts can connect disjoint intervals, however, and MU2 actions couple alternative pairs. The full current conflict graph is therefore not established to be an interval graph or a line graph. No special-class polynomial solver or global anti-fragmentation guarantee follows merely from using interval candidates.

### Temporal and multilayer dependencies

A proposed temporal model could attach time to vertices and add cross-layer constraints or transition costs for control-before-data, retransmission, or reconfiguration. It would require an explicit state, horizon, transition rule, and causal information assumption. Current slots have none of those decision dependencies: stable shapes are cached and schedules are recomputed. Local within-solver active-set updates and exact cross-slot caching do not constitute temporal causal optimization.

### Learned solvers and hardware

A graph neural network or other learned policy could propose priorities or candidate selections, followed by hard-feasibility verification or repair. That proposal requires training data or a learning objective, matched nonlearned baselines, out-of-distribution graph tests, total inference/repair time, and objective-aligned evaluation. No trained GNN, pointer network, accelerator kernel, or neuromorphic implementation is included. Existing matrix operations and workload proxies establish an implementation shape, not inference quality or hardware speed.

The most immediate algorithmic gap is the aggregate penalty: it changes the reported score without changing the selected schedule. A solver using that penalty would provide a direct test before adding larger MU groups, temporal constraints, or learned policies. The [formulation](02_formulation.md) gives its marginal cost, the [methods](03_methods.md) give useful baseline guarantees and counterexamples, and the [experiment index](../reports/coverage.md) lists the available comparisons.

## Three focused mathematical questions

Three questions follow from the current experiments and analysis.

1. **Which local structure makes a selection rule effective?** Candidate resource-set size $`b`$ supports the strict Weight Greedy charging bound, but WDR also depends on neighborhood structure and reward distribution. The maximum number of mutually compatible actions inside a candidate's neighborhood measures something degree alone misses. One can vary that structure and the blocked rewards on small resource-realizable instances, compare with exact optima, and seek sufficient conditions explaining the two star examples. The objective is a conditional mechanism or bound, not a presumed guarantee on arbitrary graphs.
2. **How can soft and aggregate costs enter selection itself?** Use the complete marginal objective while preserving hard feasibility, and determine which nonnegativity, monotonicity or structural assumptions are necessary. Compare such a rule with current active-pressure WDR on matched candidates and include its additional computation cost. The existing diminishing-returns derivation is a starting point, not an already implemented algorithm.
3. **How should limited relation information be allocated?** With reliable hard constraints and a common score, choose which weighted soft relations to maintain or communicate so as to control $`\varepsilon`$. Analyze that approximation separately from solver error $`\delta`$, relation-maintenance cost, payload size and rounds. Exact caching studies reusable information over time; truncated communication studies visible information across cells. The current conditional bound explains their connection without claiming a bound for the mismatched distributed prototype.

These questions remain open. Each would require its own solver or information-allocation rule, matched experiments, and analysis of the assumptions under which it works.
