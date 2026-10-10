# 12. Boundary-conditioned proposals and compatible batch updates

[Results](../reports/batch_scheduling/README.md) · [Implementation](../rrmbg/batch_scheduler.py) · [Previous local solver](11_boundary_conditioned_scheduling.md)

A useful local change often replaces several scheduling actions together. The next question is whether several such changes can be evaluated from one snapshot and committed together. Boundary Batch Search keeps the original WDR initial schedule and the original objective. It adds a small portfolio of local alternatives and a compatibility rule that lets independent improvements share one coordination round.

The practical target is more objective improvement per millisecond and per coordination round. The algorithm uses explicit scores and constraints; no model training is required.

## Hypotheses to test

1. **Proposal diversity:** several inexpensive constructions inside one fixed region find useful joint replacements that a single deterministic construction misses. The important comparison is quality at the same elapsed-time budget; equal numbers of regions do not imply equal computational work.
2. **Change locality:** the interactions between actual changes are often sparser than the interactions between whole search regions. Compatibility based on changed actions and net resource loads can therefore admit useful parallel batches, especially when competition is spread across weakly coupled groups.
3. **Shared boundary information:** several proposals for the same region can reuse one exact boundary summary. This reduces request payload compared with sending the same summary separately for every proposal. The measured protocol counts should be separated from network transport time.

For a snapshot distribution and proposal seeds, let $`x_K(T)`$ be the validated incumbent at a fixed whole-call computation checkpoint $`T`$, chosen so that the initial schedule is available. The quantitative quality hypothesis is that a small portfolio size $`K\gt1`$ can satisfy

```math
G_K(T)=\mathbb E\left[F(x_K(T))-F(x_{\mathrm{WDR}})\right]
\gt G_1(T).
```

The expectation compares the same input distribution and checkpoint. The 25 ms and 50 ms comparisons test this question directly. The structural hypothesis is that useful proposals have a sparse incompatibility graph even when their search regions overlap; the degree bound below explains why that would enable larger productive batches.

These performance hypotheses motivate the experiment. Feasibility and additive gain follow from the explicit conditions below.

## Same objective, exact boundary

Let $`x\in\{0,1\}^n`$ encode the selected candidate actions. The hard-conflict matrix is $`H`$; $`C`$ is the symmetric nonnegative pair-cost matrix with zero diagonal. Let $`B_{ir}=1`$ when PUSCH action $`i`$ occupies PRB $`r`$, and zero otherwise. MU2 remains one aggregate action, and PUCCH contributes no aggregate load. The objective is

```math
F(x)=w^\top x-\frac12 x^\top Cx-\lambda\sum_r g((B^\top x)_r),
\qquad g(k)=\max(0,k-\tau)^2.
```

Feasibility requires $`x_i+x_j\le 1`$ on every hard edge. The aggregate coefficient is zero outside the higher-order condition.

For a region $`U`$ and the frozen selected exterior $`T`$, the existing boundary constructor supplies the exact blocked flags, external pair prices, and external resource loads:

```math
b_i=\mathbf1[\exists j\in T:H_{ij}=1],\qquad
h_i=\sum_{j\in T}C_{ij},\qquad a_r=k_r(T).
```

The conditional objective $`f_T`$ in [the previous derivation](11_boundary_conditioned_scheduling.md#advantage-2-coordinate-an-interacting-region-exactly) satisfies

```math
F(T\cup X)=F(T)+f_T(X).
```

One summary supports every proposed interior set $`X\subseteq U`$ while that snapshot remains fixed. Reusing the summary introduces no approximation.

## Proposals change actions, not entire regions

Every proposal $`a`$ is evaluated against the same feasible snapshot $`x`$. Write its full proposed schedule as $`x^{(a)}`$ and define

```math
d^{(a)}=x^{(a)}-x,\qquad
D_a=\{i:d_i^{(a)}\ne0\},\qquad
q^{(a)}=B^\top d^{(a)},\qquad
\Delta_a=F(x^{(a)})-F(x).
```

The set $`D_a`$ contains additions and removals. The vector $`q^{(a)}`$ contains signed *net* resource-load changes. An exchange can touch a PRB and still leave its load unchanged.

**Compatible-batch proposition.** Suppose each proposal is individually hard-feasible and, for each pair of proposals in a batch:

- Their change supports are disjoint.
- No hard edge and no nonzero pair-cost edge joins their change supports.
- For each PRB, at most one proposal has a nonzero net load change.

Then the combined schedule is hard-feasible and its gain is exactly additive:

```math
x'=x+\sum_a d^{(a)},\qquad
F(x')-F(x)=\sum_a\Delta_a.
```

**Proof.** Disjoint supports make $`x'`$ binary. A new hard violation would have to join additions from distinct proposals, which the cross-support condition excludes. Expand the quadratic pair term. If $`k=B^\top x`$, the difference between joint and separately evaluated gains is

```math
\begin{aligned}
F\left(x+\sum_a d^{(a)}\right)-F(x)-\sum_a\Delta_a
&=-\sum_{a\lt b}(d^{(a)})^\top C d^{(b)}-\lambda\sum_r R_r,\\
R_r&=g\left(k_r+\sum_a q_r^{(a)}\right)-g(k_r)
-\sum_a\left[g(k_r+q_r^{(a)})-g(k_r)\right].
\end{aligned}
```

The edge condition makes each pair cross term zero. For a fixed resource, all but at most one net change are zero, so the aggregate bracket also vanishes. This proves the identity.

The condition is sufficient, not necessary: some signed pair effects can cancel. The first implementation uses structural checks so that the acceptance rule is easy to verify.

**Why net load matters.** Replacing one PUSCH action by another on the same PRB has zero net load there. It can be batched with another proposal that changes this PRB's load, provided the action supports and pair interactions satisfy the other conditions. Forbidding every shared PRB would miss this opportunity.

**Why region disjointness is insufficient.** Take two individually feasible actions on the same PRB, with different users. If their rewards are both 3 and their pair cost is 8, the separate gains total 6 but their joint objective is -2. Alternatively, with rewards 1, no pair cost, threshold 1 and aggregate coefficient 4, the separate gains total 2 but their joint objective is again -2. Both examples have disjoint action sets. A parallel acceptance rule must include pair and aggregate factors.

## Boundary Batch Search

1. Compute the unchanged WDR schedule, validate the inputs, and evaluate the full objective.
2. From a frozen round snapshot, choose a bounded number of roots. Build small regions containing the root and its selected hard blockers, then add related candidates subject to the region-size cap.
3. Construct each region's boundary once. Generate a portfolio of feasible interior sets using objective-aware greedy completion, alternative anchors and perturbed priorities. Retain the incumbent as a fallback.
4. Evaluate every proposal using its exact conditional objective. Build its changed-action and net-load supports.
5. Order positive-gain proposals and select a compatible batch. Submit the batch as one update, verify it using the original full evaluator, and retain it only if it improves the incumbent.
6. Rebuild boundaries from the new snapshot for the next round. Stop at the round/work cap or cooperative deadline.

Proposal construction within a region uses batched NumPy arrays. Different regions can also execute through a thread executor. Logical batch acceptance and hardware parallel execution are separate mechanisms: the serial backend can still accept several compatible changes in one round.

Increasing the portfolio retains the earlier proposal trajectories for the same region and snapshot. It therefore cannot lower that region's best available gain. Whole-run quality can still change because greedy batch selection and later snapshots change; portfolio-size comparisons are empirical.

The compatibility selector is itself a greedy independent-set heuristic on a graph whose vertices are proposals. Proposal weights are their exact gains; edges mean the sufficient compatibility conditions fail.

**A degree-based consequence.** Take the $`Q`$ distinct positive-gain proposals remaining after duplicate removal, and let their incompatibility graph have maximum degree $`d`$. For a nonempty proposal set and with no additional commit-count cap, the descending-gain greedy arbitration produces a compatible set $`\mathcal A`$ satisfying

```math
|\mathcal A|\ge\frac{Q}{d+1},\qquad
\sum_{a\in\mathcal A}\Delta_a
\ge\frac{1}{d+1}\sum_{a=1}^{Q}\Delta_a.
```

To prove this, assign each rejected proposal to an earlier accepted neighbor that blocked it, and each accepted proposal to itself. Each accepted proposal receives at most $`d+1`$ assignments, each with gain no greater than its own. Counting assignments gives the size bound; summing their gains gives the weighted bound. An empty proposal set gives the trivial empty selection. Combined with the proposition, the weighted bound also bounds the improvement when this batch is committed before the deadline; a batch discarded after the deadline is not counted as a completed update.

This applies the standard greedy independent-set argument to the proposal graph. Its useful message is that parallel progress depends on the interactions among proposed changes, rather than on the total candidate count alone. Improving the greedy batch selector is a concrete later refinement.

## Properties and budgets

The WDR initializer and earlier algorithms remain separate functions. Every accepted batch is checked for hard feasibility, objective consistency, and strict improvement. In exact arithmetic, positive compatible gains preserve the initializer's objective and strictly increase it at each accepted batch. The implementation also uses numerical tolerances and a full-objective check.

Strict improvement permits finitely many accepted updates because the feasible schedule set is finite. The explicit round cap also bounds unsuccessful attempts. A round with no improvement is not a certificate of local or global optimality: a finite proposal portfolio need not explore every replacement.

Region size, proposals per region, regions per round, and total rounds bound the work. A cooperative time budget is checked between stages; an indivisible initialization, worker call or validation may finish after the deadline. Such a late batch is discarded, and both actual return time and overshoot are recorded.

## Computation, communication and execution

Let $`n`$ be all candidates, $`s`$ the incumbent size, $`R`$ all PRBs, $`m`$ the local candidate cap, $`r`$ a region's touched PRBs, $`J`$ regions per round, $`K`$ proposals per region, and $`L`$ rounds. Let $`Q\le JK`$ be the proposals considered in one arbitration.

| Stage | Work in this implementation | What controls it |
|---|---|---|
| Original WDR warm start | $`O(n^3)`$ worst case, unchanged | Same baseline selection and tie order |
| Validation and related-factor preprocessing | $`O(n^2u+n^2R+nR)`$ dense upper bound with $`u`$ users; aggregate relation product is omitted when inactive | Input size and representation |
| Round root priorities | $`O(n^2+nR+n\log n)`$ | One shared priority computation per snapshot |
| One attempted region shape | $`O(nm+ns+n\log n)`$ conservative bound for relation ranking and blocker closure | At most $`n`$ roots inspected per round; duplicate regions are skipped |
| One boundary extraction | $`O(ms+m^2+(m+s)R)`$ conservative dense bound | At most $`J`$ dispatched regions per round |
| One portfolio kernel | $`O(Km^2+KR)`$ for hard/pair objectives; $`O(Km^2(r+1)+KR)`$ with aggregate costs | Explicit local and portfolio caps |
| Compatible-batch arbitration | $`O(Q\log Q+Q^2(m^2+R))`$ conservative bound | $`Q\le JK`$, plus duplicate-change removal |
| Full validation of one accepted batch | $`O(u+s^2+sR)`$ | Once per accepted batch |

A worker stores $`O(Km+KR+m^2+mr)`$ local and proposal arrays. The current proposal record stores a full resource-load delta vector, which contributes the $`KR`$ term even when a region touches few PRBs. Sparse delta records are a concrete later optimization. Global dense matrices and incidence use $`O(n^2+nR+nu)`$ memory, apart from optional histories. The unchanged WDR and global preprocessing remain part of the total call. Local work caps do not make the entire problem independent of graph size.

The recorded `scored_candidates` counter counts entries in computed marginal-score tables, including inactive entries in the vectorized tables. It satisfies

```math
N_{\mathrm{score}}\le\sum_{\text{dispatched regions}}K m_U^2
\le LJKm^2.
```

It is not a FLOP count: resource products, region construction, compatibility checks and complete-objective evaluation are timed separately. The previous B&B solver reports visited search states, a different work unit. Comparisons retain those distinct counters rather than treating one state as one vector score.

**Explicit message format.** The local run actually constructs little-endian byte strings to count a hypothetical coordinator/worker protocol. Static constraints, pair costs, resource incidence and objective parameters are assumed cached at the workers. A boundary request contains a 36-byte header, candidate positions, blocked flags, effective weights and incumbent flags, followed by resource IDs and exterior loads:

```math
B_{\mathrm{request}}=36+14m+8r.
```

The header includes the snapshot round, region, dimensions, seed, proposal count, root and proposal offset. A shared request dispatches all proposals; separate requests identify their individual offsets. A response uses a 16-byte header and, for each proposal, its ID, gain, removal/addition counts and changed IDs:

```math
B_{\mathrm{response}}=16+\sum_{a=1}^{K}\left(20+4|D_a|\right).
```

Net resource changes are reconstructed from the cached incidence matrix. A commit is $`12+4\sum_{a\in\mathcal A}|D_a|`$ bytes, with one copy counted per distinct accepted region owner. Future tasks receive fresh boundaries. Transport headers, acknowledgments and initial cache distribution are excluded; the static numeric cache estimate is reported separately. The current execution sends zero network bytes.

For exactly the same computed proposals, sharing a boundary saves $`K-1`$ copies of its request and $`16(K-1)`$ response-header bytes per region. The experiment measures this algebraic saving using the actual encoded lengths. It does not compare a protocol payload against the zero network traffic of a centralized baseline.

**CPU and GPU affinity.** Batched marginal arithmetic is regular across the proposal dimension and can exploit array operations. Region construction, small-set compatibility and the coordinator remain irregular CPU work. The thread backend measures concurrent regional tasks with pool creation included. Increasing logical batch width reduces synchronization rounds only when compatible improvements exist; it does not by itself imply a CPU speedup. GPU execution is not part of this experiment. A future GPU version would need enough regions or independent slots to amortize transfers and launches.

The current implementation has a coordinator and a centralized WDR initializer. The boundary protocol provides a concrete distributed interface, while the experiment evaluates local execution and logical communication separately.

## What is being compared

The experiment retains original WDR, guarded marginal, and the earlier guided and random boundary solvers. Ablations compare one versus several proposals, one versus several accepted proposals per round, serial versus threaded execution, and shared versus duplicated boundary requests.

The fixed-region comparison holds the opportunity to visit regions approximately constant while reporting the actual proposal/scoring work. The independent time-budget comparison answers the practical quality-at-cost question. Throughput and fairness accompany the objective so that improvements can be interpreted in the original wireless model.

The main inputs are frozen candidate snapshots from the preceding study. A separately labeled block-structured family measures how the algorithm responds when independent improvements are deliberately available. Its outcomes are not pooled with the original generator results.

## Relation to recent work

[GenSCO (NeurIPS 2025)](https://proceedings.nips.cc/paper_files/paper/2025/hash/b8e9869fa827226ff68db9290659a20c-Abstract-Conference.html) treats generation as an operator within iterative combinatorial search. Here a small explicit portfolio supplies the proposals; the original CGWS objective supplies their scores and acceptance rule. The implementation does not reproduce its learned diffusion solver.

[Concurrent Iterated Local Search (SEA 2025)](https://drops.dagstuhl.de/storage/00lipics/lipics-vol338-sea2025/html/LIPIcs.SEA.2025.22/LIPIcs.SEA.2025.22.html) concentrates search on changing or disputed parts of independent-set solutions. The present study investigates the related computational question in a model with both pair and aggregate penalties: which independently constructed changes can safely be accepted together?

The project-specific contribution is the combination of exact boundary summaries, changed-support compatibility, net-load cancellation, and explicit quality/computation/communication measurements on the existing candidate model. Future dynamic prediction is a separate extension; the current experiment solves the original single-slot problem.
