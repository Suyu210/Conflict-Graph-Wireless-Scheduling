# 14. Local refinement with one feedback wave

The previous adaptive scheduler saves proposal work but asks the coordinator to inspect pilots before sending refinement requests. This follow-up moves that decision into each worker. A frozen boundary supplies everything needed to score local alternatives; a quota supplies the authority to continue searching. Global coordination then concentrates on choosing compatible changes.

[Previous adaptive method](13_budgeted_boundary_search.md) · [Matched results](../reports/local_adaptive/README.md)

## Hypothesis: local search depth can be decided from a fixed boundary

Let $`U_j`$ be region $`j`$, with the exterior of the current schedule fixed. Its boundary specifies blocked actions, effective rewards and exterior resource loads. Denote this information by $`b_j`$, and the exact conditional objective by $`f_{b_j}`$. The worker generates a prefix of the existing proposal family, beginning with a small pilot.

The research hypothesis is that **a modest quota, an exact boundary and a local gain bound preserve useful scheduling gains while removing the extra feedback needed to allocate refinement centrally**. This is a question about where to make a decision, with the original feasible set, objective and proposal construction held fixed.

We test three changes separately:

1. Cache quantities shared by the pilot, bound calculation and refinement. This should preserve the old adaptive decisions under fixed work.
2. Assign quotas before receiving pilots, and let workers decide locally whether to use the remaining quota. This should remove the second dependent exchange, with its quality effect measured on the same instances.
3. Return only positive, distinct changes to the batch selector. This should reduce reply bytes without changing the selected batch or the later fixed-work trajectory.

The first and third changes have exact equivalence arguments. The second changes the allocation policy and is the empirical research hypothesis.

## Exact boundary reuse

Write the conditional objective as

```math
f_b(X)=\sum_{i\in X}\widetilde w_i
-\frac12 x^{\mathsf T}C_Ux
-\lambda\sum_r\left[g(a_r+(B_U^{\mathsf T}x)_r)-g(a_r)\right].
```

The exterior contributes through effective rewards $`\widetilde w`$, hard blockers and loads $`a`$. The same boundary is used by every proposal in this region during the round. For incumbent interior $`X_0`$, every gain is

```math
\Delta_b(X)=f_b(X)-f_b(X_0).
```

The incumbent value, its local indices and mask, its resource loads, the integer hard-adjacency array and the region-index array can therefore be prepared once. Both proposal stages and the clique-bound calculation reuse this state. The greedy kernel still maintains pair prices and resource loads as it constructs each alternative.

**Equivalence.** Fix the schedule snapshot, region, proposal IDs and random seed. Replacing repeated evaluations of these boundary-derived quantities with their cached values leaves each proposal's choices, gain and changed-action set unchanged. If the coordinator retains the old allocation rule and tie order, fixed-work rounds and the resulting schedule also remain unchanged. The study includes this central cached control.

The cache belongs to one region in one frozen round. A committed batch changes the exterior and starts a fresh preparation. Reusing a boundary after the schedule changes would break the conditional objective identity; this implementation does not do so.

## Preauthorized budgets and local stopping

Suppose a round has $`J`$ jobs, an effective pilot size $`p=\min(p_{\mathrm{requested}},K)`$, maximum regional portfolio size $`K`$, and an available budget $`B`$. The default local budget matches the previous adaptive method's upper bound:

```math
B_{\mathrm{local}}=\min\left\{B,\ pJ+(K-p)\left\lceil\frac{J}{2}\right\rceil\right\}.
```

Distribute this budget evenly in deterministic region order, with at most $`K`$ proposals per region. Writing $`a=\lfloor B_{\mathrm{local}}/J\rfloor`$ and $`s=B_{\mathrm{local}}-aJ`$, the quota is

```math
q_j=\min\left\{K,\ a+\mathbf{1}_{\{j\lt s\}}\right\},
\qquad j=0,\ldots,J-1.
```

Each worker first generates $`\min(p,q_j)`$ proposals. A hard-clique cover gives a conditional gain upper bound $`u_j`$. If the best observed nonnegative gain is $`v_j`$, the remaining local potential is

```math
h_j=\max(0,u_j-v_j).
```

When this gap exceeds the numerical tolerance and time remains, the worker generates the remaining prefix up to its quota. No comparison with another worker's pilot is needed. A worker whose pilot does not improve the schedule can still explore if its bound leaves potential.

For actual proposal counts $`k_j`$,

```math
0\le k_j\le q_j,\qquad \sum_j k_j\le\sum_jq_j\le B_{\mathrm{local}}.
```

With eight jobs, a two-proposal pilot and an eight-proposal maximum, the default budget is 40 and every worker receives a quota of five. The old centralized method instead chooses up to four regions for eight proposals and leaves the others at two. Equal worst-case work allows a direct comparison of these two allocation ideas.

A closed local gap certifies the best single-region value already found. It does not certify that unseen alternatives lack value in a compatible batch. The existing [complementarity example](13_budgeted_boundary_search.md#why-good-alternatives-still-matter-at-a-local-optimum) explains why. The policy keeps its pilots and treats stopping as a choice about where to spend finite search effort.

## Compact replies preserve the packing problem

A proposal is described by the actions removed, the actions added, its gain and its net resource-load change. Under a shared model and frozen schedule, the changed-action sets determine the resulting schedule and load change. The coordinator can reconstruct the latter from cached incidence data.

The batch selector already discards gains at or below its positive-gain tolerance and deduplicates identical changes. The worker can perform the same filtering before encoding its response. For duplicate changes it retains the same canonical representative selected by the original gain and ID order.

**Equivalence.** Nonpositive proposals never enter the existing packing routine. Identical changes have identical compatibility relationships; retaining the canonical representative leaves the globally sorted, deduplicated packing input unchanged. Deduplicating within regions first, followed by the existing global deduplication, is therefore equivalent to global deduplication alone. Both greedy packing and bounded one-for-two exchanges receive the same effective input. Fixed-work schedules remain identical with and without reply compaction.

This argument applies after local refinement is complete. The older central allocation uses pilot diversity, including changes that might not enter packing. Its cache-only control retains the original complete pilot replies so that the allocation experiment stays unchanged.

All generated proposals remain available in local experiment records. Generated work and transmitted proposal count are separate measurements.

## Communication: one decision wave and a smaller reply

A local request contains the previous boundary packet plus three 32-bit policy fields: version, pilot count and reply-compaction flag. The original proposal-count field carries the quota. For a region of size $`m_j`$ touching $`r_j`$ resources, its encoded length is

```math
D_{\mathrm{request},j}=48+14m_j+8r_j.
```

The extra policy costs 12 bytes per region. A response has a 16-byte header. Each returned proposal adds its ID/count fields and gain, plus the changed action indices. For retained changes $`\mathcal R_j`$,

```math
D_{\mathrm{reply},j}
=16+\sum_{d\in\mathcal R_j}\left(20+4\lvert\mathrm{support}(d)\rvert\right).
```

An empty response still has its header. Removing one redundant proposal saves its entire change record. A commit notice remains necessary for accepted batches and is counted separately.

Let $`L`$ be the number of executed rounds and $`L_f`$ the number with central refinement. The previous adaptive control uses $`W_{\mathrm{central}}=L+L_f`$ dependent worker exchanges; local refinement uses $`W_{\mathrm{local}}=L`$. Counting an exchange as a request followed by its responses, the local policy needs one such wave per round. It does not require a second request to authorize refinement.

For an assumed extra round-trip delay $`\ell`$, the synchronization term is $`W\ell`$. Eliminating one dependent wave saves $`\ell`$ before considering computation or bytes. The report can add this term to observed CPU completion as a sensitivity calculation; it is a communication-delay model, not a measured network execution. Packet lengths are measured by encoding the protocol, with the shared static graph and incidence data already cached.

## Global acceptance and completion

Workers use a single frozen schedule. The coordinator applies the existing compatibility test and bounded exchange packing, then checks the full original objective before committing. For accepted changes $`d_1,\ldots,d_t`$,

```math
F\left(x+\sum_{i=1}^{t}d_i\right)-F(x)
=\sum_{i=1}^{t}\Delta_i\gt0.
```

The sufficient compatibility conditions remain disjoint changed actions, no crossing hard or pair factors, and at most one nonzero net load change on each aggregate resource. Several changes may touch a resource when all but one have zero net load change. These conditions preserve feasibility and additive gain.

With a fixed round cap, the algorithm finishes after bounded work; every committed batch strictly improves the original objective. Timed calls use a cooperative guard and discard batches whose validation finishes too late. The saved results distinguish a validated checkpoint from the actual completion time. This is bounded local improvement, with global coordination retained where different changes interact.

## Interaction responsiveness

A small mean runtime does not by itself make an interactive algorithm responsive. The current comparison treats four quantities separately:

- **Useful progress:** the initial validated incumbent and the first strict improvement have recorded timestamps. These describe the solver's progress; the current synchronous API returns its result at complete-call time.
- **Completion tails:** median, 95th- and 99th-percentile completion times distinguish typical response from slow calls.
- **Deadline service:** a requested time budget is assessed by the proportion of complete validated calls that return within it, together with their solution quality.
- **Feedback dependence:** the number of causally dependent request/response waves measures exposure to link latency. Bytes measure payload volume; they do not replace the wave count.

There is also a parallel-depth benefit. Hold the jobs and their actual pilot/refinement work fixed, with enough worker capacity. If their computation costs are $`t_{p,j}`$ and $`t_{r,j}`$, a barrier between the two stages has worker span

```math
S_{\mathrm{two\ stage}}=\max_jt_{p,j}+\max_jt_{r,j},
\qquad
S_{\mathrm{local}}=\max_j(t_{p,j}+t_{r,j})
\le S_{\mathrm{two\ stage}}.
```

Local continuation lets one worker refine while another is still completing its pilot. It removes a barrier as well as a network round trip. This inequality isolates the execution structure for fixed work; changing regional quotas also changes the actual work and is evaluated experimentally. The current serial measurements do not claim a measured parallel speedup.

For deadline $`D`$ and assumed round-trip delay $`\ell`$, the simple sensitivity condition is

```math
T_{\mathrm{CPU}}+W\ell\le D.
```

The saved study evaluates this condition for several delay and deadline settings using the same measured calls. The calculation holds local computation fixed and adds only worker-feedback delay. It exposes the benefit of removing dependent exchanges without claiming to reproduce a deployed network. Timed solver runs separately measure actual CPU completion and its variability.

A natural next controller can reserve a coordination allowance before starting another round. If $`\widehat t_{\mathrm{round}}`$ estimates computation, $`w_{\mathrm{round}}`$ is its exchange count and $`t_{\mathrm{check}}`$ reserves validation, admission would require

```math
\widehat t_{\mathrm{round}}+w_{\mathrm{round}}\ell+t_{\mathrm{check}}
\le D-t_{\mathrm{elapsed}}.
```

This feedback-aware admission rule is a proposed extension. The implemented guard uses measured computation cost; one-wave local refinement already reduces the communication allowance that a future distributed controller would need.

## Computational structure

Let $`m`$ bound the region size, $`r`$ be its touched resources and $`R`$ all resources. Preparing the boundary-derived arrays and incumbent value takes $`O(m^2+mr)`$ work once per region and round. The clique cover adds $`O(m^2)`$ and reuses that incumbent value.

For $`k_j`$ proposals, the construction cost remains $`O(k_jm^2+k_jR)`$ for hard/pair costs and $`O(k_jm^2(r+1)+k_jR)`$ with aggregate costs. Caching reduces repeated evaluations and array construction within this bound. For total budget $`B_{\mathrm{local}}`$, marginal-score table entries are bounded by $`B_{\mathrm{local}}m^2`$ per round.

Reply compaction sorts the local proposals and deduplicates their changed-action sets. Its cost is $`O(k_j\log k_j+k_jm)`$ and its extra index storage is linear in the local portfolio. The same full resource-delta records remain in worker memory. The existing capped compatibility packing, global preprocessing and original WDR initializer are retained and included in measured completion time.

Local decisions and small irregular compatibility graphs fit CPU execution. Proposal scoring retains vectorized operations, and independent regions can run concurrently. The thread backend checks execution equivalence; the main comparison uses serial CPU calls so measured speedups reflect removed work. Larger collections of regions or slots remain the useful unit for compiled or GPU kernels.

## Experimental separation

The comparison reuses all 54 frozen snapshots from the previous study: 48 main snapshots, four eight-block controls and two sixteen-block controls. The three objective conditions produce 162 fixed cases. Every method has three timing replays; the same selected cases also run with 25 ms and 50 ms budgets.

The unchanged fast fixed and centralized adaptive schedulers are measured again in the same execution. The cached central control isolates repeated computation; local raw and compact replies isolate communication filtering. Quality is the paired objective gain over unchanged WDR. Work counters, encoded bytes, request/reply counts, dependent exchanges, accepted-update trajectories and independently validated completion time accompany it.

The decisive question is whether one round of feedback can realize most of the useful improvement discovered by the previous adaptive search. The [results](../reports/local_adaptive/README.md) quantify the answer and identify the next allocation improvement.
