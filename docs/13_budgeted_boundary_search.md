# 13. Budgeted proposal generation and compatible exchanges

The next improvement keeps the candidate model, WDR initializer, exact boundary values and compatible-batch acceptance rule. It asks how to spend a finite search budget: generate more alternatives everywhere, concentrate on promising regions, or improve the way existing alternatives are combined?

[Previous batch method](12_boundary_batch_search.md) · [Results](../reports/adaptive_batch/README.md)

## Research hypotheses

For a frozen feasible schedule, let $`\mathcal P_j(k_j)`$ be the first $`k_j`$ proposals generated in region $`j`$. Each proposal has an exact conditional gain. Let $`\Phi(\mathcal P)`$ denote the maximum total gain of a compatible subset of the proposal set $`\mathcal P`$. A finite proposal budget gives the allocation problem

```math
\max_{k_1,\ldots,k_J}\ \Phi\left(\bigcup_{j=1}^{J}\mathcal P_j(k_j)\right),
\qquad \sum_{j=1}^{J}k_j\le B,\qquad 0\le k_j\le K_{\max}.
```

This formulation separates two opportunities. Generation supplies useful changes; packing decides which changes can be realized together. The implementation uses bounded heuristics for both.

The hypotheses are:

1. A cheaper equivalent proposal kernel can retain fixed-budget quality while leaving more time for additional useful search.
2. A small pilot, local gain bounds and an exploration quota can concentrate further proposal generation while retaining much of a uniform portfolio's gain.
3. A bounded exchange in the proposal graph can recover compatible combinations hidden by descending-gain greedy selection.

The [previous study's recorded proposals](../reports/batch_scheduling/runs.jsonl) give a useful design observation. Across its 144 main cases, the first replay contains 4,347 searched regions, of which 592 have a positive proposal. The first two proposals attain the eight-proposal best in 396 of these positive regions. However, 150 positive regions have no improvement among the first two proposals. A pilot therefore helps allocate effort, but an absence of early improvement should leave room for exploration.

## A local gain bound from hard-conflict cliques

Fix a region $`U`$ and its selected exterior $`T`$. The exact conditional objective has the form

```math
f_T(X)=\sum_{i\in X}\widetilde w_i
-\sum_{\{i,j\}\subseteq X}C_{ij}
-\lambda\sum_r\left[g(a_r+k_r(X))-g(a_r)\right].
```

Here $`\widetilde w_i`$ includes exterior pair prices. Remove candidates blocked by the exterior, and partition the remaining vertices into hard-conflict cliques $`\mathcal C`$. Any feasible interior set contains at most one vertex from each clique. Pair costs are nonnegative, and the aggregate penalty is nondecreasing in interior load. Consequently

```math
f_T(X)\le U_T
:=\sum_{C\in\mathcal C}\max\left(0,\max_{i\in C}\widetilde w_i\right).
```

If the incumbent interior is $`X_0`$, then

```math
\Delta(X)\le U_T-f_T(X_0).
```

A greedy clique partition takes quadratic work in the local candidate count. Subtracting the best observed gain, including the zero-gain incumbent fallback, from this upper bound measures remaining potential for improving the best single-region value. Reaching the bound certifies the best local value, up to the numerical tolerance used by the implementation.

### Why good alternatives still matter at a local optimum

The best individual proposal need not be the best participant in a batch. Suppose one region offers a proposal $`a`$ with gain 3 and an alternative $`a'`$ with gain 2. Another region offers $`b`$ with gain 2. If $`a`$ conflicts with both alternatives while $`a'`$ and $`b`$ are compatible, the locally best proposal gives 3, but the compatible pair gives 4.

Thus a tight local bound supports an allocation decision; it does not prove that all remaining alternatives are irrelevant to batch quality. Keeping diversity and reserving exploration effort are natural responses to this distinction.

There is a related mathematical obstruction to a simple diminishing-returns rule. The exact portfolio value $`\Phi`$ is monotone under adding proposals, but need not be submodular. On the three-proposal graph above, let $`A=\{a\}`$ and $`D=\{a,a'\}`$. Adding $`b`$ to $`A`$ gives no gain, whereas adding it to $`D`$ raises the best compatible value from 3 to 4. The value of a new proposal can increase when a complementary proposal is already available.

## Improve a batch through bounded exchanges

Start from the original descending-gain greedy compatible set. Consider two currently unselected proposals that are compatible with one another. If together they conflict with only one selected proposal, compare their combined gain with that proposal's gain. Replace it only when the increase is positive, then retain a compatible set throughout.

For the witness with gains 3, 2 and 2, the exchange recovers the gain-4 pair that greedy misses. Each accepted exchange strictly increases the total batch gain and adds one proposal to the selected set. For $`Q`$ eligible proposals and an initial greedy set $`A_0`$, there can be at most $`Q-|A_0|`$ successful exchanges. The implementation also caps the number of tested pairs. Because all proposals share a frozen snapshot and satisfy the same factor-compatibility rule, the batch's gain equals its improvement in the original scheduling objective.

Eligible proposals are deduplicated changes whose computed gains exceed the selection tolerance. The useful guarantee concerns a fixed proposal set: exchange refinement cannot lower the starting greedy batch's gain. Allocation changes the proposal set, so the complete adaptive algorithm is assessed through matched quality, work, communication and elapsed-time experiments.

## Implementation and explicit budgets

The implementation is [adaptive_boundary_batch_schedule](../rrmbg/adaptive_batch_scheduler.py). It retains the original initialization, region shapes and random proposal streams. Two switches separate allocation (`fixed` or `adaptive`) and packing (`greedy` or `exchange`).

- **Equivalent kernel.** The greedy construction already maintains pair prices and resource loads. These arrays also suffice to compute all final conditional values together. The new kernel reuses them and forms addition/removal masks in arrays, replacing repeated per-proposal feasibility scans and conditional evaluations. Feasibility follows from the construction and is checked again at full batch acceptance.
- **Uniform allocation.** A region receives the original eight proposal streams in one worker stage. This is the direct control for the cheaper kernel.
- **Adaptive allocation.** Each region first receives two proposal streams. A clique bound estimates remaining single-region potential. Up to half of the regions receive the remaining streams, preserving their original IDs. Half the shortlist prioritizes observed gain and distinct changes; the rest explores larger remaining bound gaps. A region with no pilot improvement can still be selected for exploration.
- **Packing.** Positive proposals are deduplicated and greedily packed. Optional one-for-two exchanges improve this starting combination, with at most 4,096 candidate-pair checks per round. The bound is on pair tests; compatibility-cache construction and traversal are also measured.
- **Time control.** A cooperative guard uses the previous round cost and measured pilot cost to reserve time for validation before dispatching another stage. Fixed-work runs do not use these clock decisions. Every final batch still passes the original full-objective check.

For $`J`$ regions, a pilot size $`p`$ and a maximum of $`K`$ proposals per region, the default adaptive shortlist gives

```math
N_{\mathrm{proposal,round}}
\le pJ+(K-p)\left\lceil\frac{J}{2}\right\rceil.
```

An explicit per-round proposal cap can reduce this further. With eight regions, two pilot proposals and an eight-proposal maximum, the bound is **40 proposals per round**, compared with **64** under uniform allocation. The experiment uses four rounds, local region size at most 14, and the same initial WDR schedule.

A local bound reached by the pilot is recorded as `bound_closed`. It certifies the best single-region value; as the counterexample above shows, using that certificate to skip refinement remains a budget decision about portfolio diversity.

## Complexity and execution affinity

Let $`m`$ bound the region size, $`r`$ denote its touched resources, and $`R`$ all resources. With $`K_j`$ evaluated proposals in a region, the greedy portfolio kernel remains $`O(K_jm^2+K_jR)`$ for hard/pair objectives and $`O(K_jm^2(r+1)+K_jR)`$ with aggregate costs. The improvement is less repeated work and array overhead within the same asymptotic bound. Final objective evaluation reuses accumulated prices and loads.

The implemented clique-bound helper adds $`O(m^2+mr)`$ work per inspected region, including evaluation of the incumbent conditional value. If the total evaluated proposal count in a round is $`B`$, its marginal-score table entries are bounded by $`Bm^2`$. The full resource-delta records still use $`O(K_jR)`$ storage; sparse deltas remain a separate improvement opportunity.

For $`Q`$ eligible distinct proposals and a pair-test cap $`P`$, a conservative packing bound is

```math
O\left(Q^2(m^2+R)+Q^3+P\right).
```

The first term covers cached pair compatibility, the second covers traversal across at most $`Q`$ cardinality-increasing exchanges, and the third counts examined replacement pairs. The compatibility cache uses $`O(Q^2)`$ entries. These are local portfolio costs; the original WDR and dense global preprocessing are still included in total execution time, with their [previously analyzed bounds](12_boundary_batch_search.md#computation-communication-and-execution).

The optimized kernel exposes regular array operations across proposals. Allocation and compatibility packing use small irregular sets and remain natural CPU work. These experiments measure the serial NumPy implementation. Larger batches across independent regions or slots would provide the next useful unit for compiled or GPU execution.

## Boundary reuse and feedback cost

The initial request uses the existing boundary format. A refinement request contains five 32-bit fields: protocol version, snapshot round, region, proposal offset and proposal count. It therefore costs **20 bytes** and refers to the cached boundary, seed and root. A refinement response has its own 16-byte header plus the new proposals' change records.

Splitting a fixed set of proposals into pilot and refinement adds **36 bytes per refined region** compared with sending that same set in one stage: a 20-byte request and another 16-byte response header. Adaptive allocation saves bytes by evaluating fewer alternatives, while paying this small feedback overhead. Each refined round also adds one dependent worker request/response wave.

The report therefore compares both encoded bytes and exchange waves. It also separates CPU completion time, validated checkpoint quality, and the actual return time under a requested budget. This makes it possible to choose a fixed one-stage portfolio for a latency-sensitive link or an adaptive portfolio when reducing computation and transmitted alternatives matters more.

## Comparison design

The equivalent-kernel control holds regions, seeds, proposal counts and greedy packing fixed. Uniform generation with exchange isolates packing. Adaptive generation with and without exchange separates allocation from combination. The original WDR, guarded marginal and previous batch scheduler remain available.

Communication accounting includes boundary requests, replies, cached-boundary refinement requests and commit notices. A pilot followed by centrally allocated refinement has a second dependent worker exchange; fewer bytes and fewer exchange waves are distinct outcomes. Actual return time and the validated incumbent at a computation checkpoint are likewise recorded separately.

The practical criterion is more scheduling improvement from a given amount of computation and communication. Results determine which combination is the useful operating point, while the mathematical conditions keep the original objective and feasible set intact.
