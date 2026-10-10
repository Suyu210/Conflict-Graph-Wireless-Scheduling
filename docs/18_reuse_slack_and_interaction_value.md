# 18. Keep some reuse savings; spend interaction where it helps

MU group reuse creates time that can either support more search or make an existing decision arrive more reliably. The previous experiment exposed both possibilities: reuse improved scheduling quality at 25 ms / 5 ms, but spending the savings on extra work increased late returns. This extension gives the saved time an explicit allocation and asks whether another worker exchange is worth its cost.

[Previous completion and MU method](17_completion_budgets_and_mu_leases.md) · [Matched results](../reports/mu_slack/README.md)

## Research hypothesis

**A local scheduler can improve deadline service by retaining part of the time saved through reusable compatibility, then admitting late exchanges according to their likely objective gain.** The two mechanisms address different costs: a return reserve protects work that must happen after search; an interaction gate avoids optional work with little expected value.

This remains the original conflict-graph scheduling problem. Candidate rewards, hard exclusions, pair and aggregate costs, regional proposals and compatible batch acceptance retain their meaning. The new controls decide how long to continue that search.

## Separate the two return costs

Let $`D`$ be the complete-call deadline. After the MU wrapper prepares eligible actions, the inner search still has two kinds of work outside its own return: the wrapper's original-objective, certificate and fresh-receiver checks, and the caller's independent validation. Denote their predicted costs by $`\widehat H`$ and $`C`$ respectively.

For each policy's own stream, use a structural cold estimate $`H_0`$ and the largest previously observed wrapper tail:

```math
\widehat H_k=\max\left(H_0,1.25\max_{i\lt k}H_i\right).
```

For $`n`$ candidate actions and $`G`$ distinct MU groups, the default cold model is

```math
H_0=\max(1,\;0.25+5\cdot10^{-6}n^2+0.02G)\quad\text{ms}.
```

The empty history contributes zero. A past tail belongs to the same cache scope and physical trajectory; no later call or offline quality reference enters this estimate. The observed wrapper tail includes the actual post-solver work and the new wrapper's result assembly.

Let $`\widehat S_k`$ estimate the refresh cost avoided on this call. It includes certification work for reused groups and a saved refresh RTT only when reuse eliminates the entire refresh exchange. Partly reusing a batch saves certification work but does not remove its remaining RTT. A refresh skipped for lack of budget is not counted as a reuse saving.

More precisely, let $`g`$ eligible groups reuse their previous certificate, and let $`\widehat c(q)`$ be the estimated CPU cost of certifying $`q`$ groups, and let $`\ell_{\mathrm{refresh}}`$ be the refresh RTT. Then

```math
\widehat S_k=
\mathbf 1_{\{g\gt0,\;\text{no refresh due}\}}\ell_{\mathrm{refresh}}
+\widehat c(G)-\widehat c(G-g).
```

The certification estimate uses declared channel-dimension costs and past measured certification cost per group. It is fixed before this call's refresh work. The experiment records the predicted saving separately from actual measured completion and traffic.

The reserve outside the inner scheduler becomes

```math
R_k=C+\widehat H_k+\alpha\widehat S_k,
\qquad 0\le\alpha\le1.
```

The experiment fixes $`\alpha=1/2`$. The retained portion supports completion margin; the rest can support useful refinement. The reserve is deducted once from the remaining inner budget. The caller's cost and the MU wrapper's cost are separate terms.

For an unchanged planned sequence of work, the extra retained time is

```math
M_k=\alpha\widehat S_k.
```

There is a simple completion implication. Let $`t_k`$ be elapsed time at inner dispatch and $`T_k`$ the subsequent inner-call duration. If

```math
\begin{gathered}
t_k+T_k\le D-R_k,\\
H_k+C_{\mathrm{actual},k}\le\widehat H_k+C,
\end{gathered}
```

then

```math
T_{\mathrm{complete},k}\le D-\alpha\widehat S_k.
```

Thus, when the inner budget is respected and the tail prediction covers actual work, the retained saving becomes an explicit margin at complete return. The experiments test how often those conditions hold using observed phase costs.

Actual search can change when an admission boundary is crossed. The paired experiment therefore measures both returned quality and complete-call time, including all cold calls, rather than treating the retained estimate as a measured speedup.

## Give a late exchange a value threshold

Let $`F_0`$ be the original objective of the inner WDR initializer, $`\ell`$ the worker RTT and $`c`$ the planned commit-notice delay. The value threshold is

```math
\theta=\lambda\max(|F_0|,1)(\ell+c).
```

The declared rate is $`\lambda=10^{-4}`$ per millisecond. For a 10 ms RTT and 5 ms commit delay, the threshold is 0.15% of the initializer's objective scale. This is a policy preference about objective value per unit of communication time.

The first two completed worker exchanges are protected from these value gates; deadline admission can still stop earlier. Later exchanges face two checks, with separate interpretations. The experiment uses the same RTT for refresh and worker exchanges, although the two API parameters remain separate.

### Stop before constructing another low-value round

Let $`g_{r-1}`$ and $`g_{r-2}`$ be the actual accepted objective gains from the preceding two completed rounds. The historical opportunity estimate is

```math
\widehat g_r=\max(g_{r-1},g_{r-2}/2).
```

Keeping half the preceding gain retains evidence of that round after one weak result. Once this estimate falls below the threshold, the controller can stop before paying for further region construction. This is an online prediction, not a mathematical upper bound on unexplored regions. The original full-objective acceptance check remains responsible for every accepted change.

### Check the prepared regions before dispatch

For prepared region $`j`$, let $`U_j`$ be the existing clique-based upper bound on improvement under its frozen boundary. For the current set of prepared regions $`\mathcal J`$,

```math
U_{\mathrm{prepared}}=\sum_{j\in\mathcal J}U_j.
```

Compatible changes are additive under the existing batch rule. If several compatible proposals come from one region, their union is still a feasible replacement in that regional problem; their combined gain cannot exceed that region's bound. Summing once per prepared region therefore bounds the gain of the currently available compatible batch. A value below the communication threshold is a reason to skip dispatching that batch.

The scope of this bound is the prepared regional family. It does not bound opportunities at regions that have not been constructed. The saved trace distinguishes this regional-bound decision from the historical prediction above.

Both checks are disabled at zero RTT, and the interaction gate can be disabled independently of the return reserve. This provides a direct equivalence control and a separate test of each mechanism.

## What the controls preserve

The scheduler only commits an accepted update after evaluating the unchanged original objective and feasibility conditions. Its returned inner objective remains at least its initializer's value:

```math
F_{\mathrm{inner,return}}\ge F_0.
```

MU authorization continues to restrict the same original joint candidates. The outer layer maps local positions back to original positions, checks certificates and current receivers, and retains the single-user WDR fallback:

```math
F_{\mathrm{return}}\ge F_{\mathrm{SU}}.
```

A certificate must cover the original deadline and use window, even when the search chooses an earlier return. Saving computation does not shorten the authorization requirement. Cache scope, channel-drift assumptions and physical-time ordering retain the previous checks.

## Communication and computational structure

A refused dispatch avoids its regional request/reply payload and one dependent worker wave. A historical stop additionally avoids constructing that round. The controls add local scalar state and traces; they add no wire fields or feedback messages.

Updating the tail peak and two-gain history takes $`O(1)`$ time and memory. Testing the prepared bound takes $`O(J)`$ work for $`J`$ prepared regions, using bounds already computed by preparation. Reuse accounting scans the original and allowed candidates, sorts the distinct groups and checks existing entries, adding $`O(n+G\log G)`$ work for MU2 groups. The inherited dense model checks, regional construction, proposal arithmetic and capped packing keep their previous worst-case complexity. The practical change is the amount of optional work admitted.

Recording region identities for audit takes up to $`O(r_{\max}Jm)`$ indices over $`r_{\max}`$ rounds, at most $`J`$ regions per round and at most $`m`$ candidates per region. Serialization has the same additional order. This trace cost is separate from the constant-size control history.

The return reserve also accounts for the MU wrapper's small receiver solves and original-objective checks. Those operations remain local. The new scalar comparisons, branches and small-set operations suit the CPU; independent regional proposal work retains its parallel structure. This extension introduces no GPU kernel. Reducing dependent exchanges leaves more time for slower control delivery without adding a new global synchronization step.

## Matched experiment

The new study retains all previous snapshots, channel trajectories, nominal frame times, objectives and search caps. Four separately cached policies isolate the mechanisms: refresh every call, the previous lease rule, lease reuse with the new return margin, and that margin plus the interaction-value gate.

The fixed-work control compares the original completion kernel with the new kernel with its gate disabled across all 54 snapshots, three objective conditions and three replays. The timed MU study retains the same twelve instance-condition cases, 25/50/100 ms deadlines, 0/2/5/10 ms RTT grid, six calls per stream and three replays. Static and faster-drift trajectories remain mechanism controls. Every policy has at most four rounds, eight regions per round and forty proposals per round.

Quality is compared with the same saved fresh-eligibility reference at each nominal frame start. Joint service still requires complete timely return, MU validity through the use window and at least 95% of the reference improvement over SU-only WDR. The original service-threshold diagnostic remains 90% joint service, with cold initialization included. Its largest qualifying tested RTT is reported directly; no monotonicity or interpolation is imposed. The equivalent-service comparison below answers the stricter interconnect-design question.

The report separates quality, on-time and joint service, complete-time percentiles, refresh and total communication, executed scoring, retained reserve and interaction-gate decisions. This makes it possible to identify whether a gain comes from saving work, preserving return margin, or finding a better schedule within the same budget.

## Equivalent service, latency and bandwidth

**Interaction-delay tolerance means the largest interaction delay that preserves the same scheduling quality and completion performance.** It is a property of an algorithm under a fixed service requirement. It should therefore be evaluated together with the bandwidth needed to carry its messages.

For a fixed case, deadline and channel trajectory, take a previous-lease setting as a service anchor. Let $`F_{\mathrm{ref},i}`$ be its returned objective on paired call $`i`$, $`p_{\mathrm{ref}}`$ its on-time fraction, and $`\mathbf t_{\mathrm{ref}}`$ its chosen completion statistics. The stricter profile uses the mean, median, P95 and P99 together. The feasible tested RTT set for algorithm $`A`$ is

```math
\begin{aligned}
\mathcal E_A=\{\ell\in\mathcal L:\;&F_{A,i}(\ell)\ge F_{\mathrm{ref},i}\quad\text{for every paired }i,\\
&\widehat p_A(\ell;D)\ge p_{\mathrm{ref}},\quad
\mathbf t_A(\ell)\le\mathbf t_{\mathrm{ref}}\}.
\end{aligned}
```

The corresponding interaction allowance is

```math
\ell_{\max,A}=\max\mathcal E_A.
```

An empty set means no tested point meets that service contract. The recorded analysis allows a numerical objective tolerance of $`10^{-8}`$. It reports single-statistic profiles as well as the profile requiring all four statistics, and retains every candidate's pass or fail conditions. A gain under a median-only contract does not imply a gain under the full completion distribution. The 90% joint-service diagnostic above remains useful, but it is not a substitute for this equal-service comparison.

Let $`\overline V_A`$ be mean encoded bytes per decision and $`f`$ the required decision rate. The aggregate payload load is

```math
B_{\mathrm{load},A}=8f\overline V_A\quad\text{bits per second}.
```

At the same decision rate and quality, reducing bytes reduces this load directly. Link provisioning must also cover message bursts, route-specific traffic, protocol overhead and the serialization time on dependent paths. Aggregate payload load is a bandwidth requirement, not a measured sufficient link capacity.

A useful next model couples latency and serialization explicitly:

```math
T_A(\ell,B)=C_{\mathrm{critical},A}
+K_{\mathrm{RTT},A}\ell+\frac{8V_{\mathrm{critical},A}}{B}.
```

Here $`B`$ is bits per second, all times use seconds, and the critical path contains the communication and computation that must finish sequentially. Under the current transport convention, a request/reply counts as one RTT and a commit notice as half an RTT. Parallel messages must be placed on their actual resource paths rather than charging every message as another dependent RTT.

This gives an interconnect feasibility region: combinations of latency and bandwidth that preserve the same service. Fewer dependent exchanges relax the latency requirement; fewer payload bytes relax the bandwidth requirement. The existing experiment measures actual waited RTT and encoded payload volume. A bandwidth-shaped replay is the next step for measuring the joint region.
