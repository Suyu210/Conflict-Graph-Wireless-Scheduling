# 17. Complete the decision; reuse spatial compatibility

The previous controller reserves feedback and acceptance time, but can still spend its last milliseconds constructing regions and preparing their boundaries. The MU study reveals a second opportunity: a spatially compatible group can remain useful across several decisions. This extension puts both observations into the local scheduler.

[Previous deadline method](15_deadline_and_latency_tolerance.md) · [MU certificate derivation](16_mu_orthogonality_and_latency.md) · [Matched results](../reports/completion_mu/README.md)

## Research hypothesis

**Local scheduling can tolerate slower coordination when it budgets every remaining phase and reuses compatibility information for as long as a mathematical certificate permits.** Computation admission determines whether another improvement can finish. A group lease determines whether another remote authorization is necessary.

The two changes have separate controls. First, compare the new completion budget with both earlier stopping policies on the unchanged scheduling problem. Then compare renewing MU authorization every call with reusing valid certificates, using the same completion scheduler, candidate rewards, conflict matrices and channel-direction trajectories.

## Include the work before and after local search

Let $`D`$ be the call deadline and $`t`$ elapsed time. Before starting another regional job, estimate its construction cost $`\widehat c_{\mathrm{region}}`$, preparation cost $`\widehat c_{\mathrm{prepare}}`$ and minimum useful worker cost $`\widehat c_{\mathrm{worker}}`$. The complete admission condition is

```math
t+\widehat c_{\mathrm{region}}+\widehat c_{\mathrm{prepare}}
+\widehat c_{\mathrm{worker}}+\ell+c
+\widehat c_{\mathrm{accept}}+\widehat c_{\mathrm{return}}
\le D.
```

Here $`\ell`$ reserves the worker request/reply RTT, $`c`$ commit delivery, and the final two terms cover acceptance, result construction and caller checks. Later phase checks subtract work already completed. The essential change is the placement of admission: construction and boundary preparation must qualify before they consume the remaining budget.

Construction and preparation are interleaved one region at a time. A completed prefix can be dispatched even when there is insufficient budget to prepare another region. The controller uses structural cold estimates and observed phase costs; it checks the clock within bounded preparation work. A truncated clique-cover calculation can keep a valid upper bound by placing every uncovered action in its own clique.

The proposal kernel, boundary objective, compatibility rule and message layout are retained. With no time limit, the original region order and fixed-work trajectory are preserved. Under a deadline, fewer prepared regions or smaller proposal quotas may be selected. Every accepted change still receives the full original objective and feasibility check.

The result's measured runtime extends through result construction. The outer experiment also times its own independent validation. Reserved time and executed time are recorded separately. The estimates guide admission; complete-return success is measured after all checks have actually finished.

## Give a MU group an explicit expiry

For unit channel directions, the earlier certificate gives a group $`g`$ an initial maximum off-diagonal Gram row sum $`\eta_g`$ and a drift rate $`\kappa_g`$. If sampled at physical time $`s_g`$, its expiry is

```math
E_g=s_g+\frac{\eta_*-\eta_g}{\kappa_g},
\qquad \eta_g\le\eta_*\lt1.
```

An admitted group with zero drift has infinite expiry under that assumption. Let $`\tau`$ be this call's external start time and $`h`$ the intended use interval after its deadline. A reusable group must cover

```math
E_g\ge\tau+D+h.
```

This is deliberately stronger than merely being valid when the call begins. It leaves local search free to use its allotted budget while the group remains authorized. Certificates are keyed by their trajectory identity, user group, drift assumptions and coupling threshold; duplicate resource-interval candidates share the same group certificate.

The cache checks expiry locally. Missing or insufficient certificates are collected in one refresh request. The controller samples the requested channels before waiting for the emulated refresh RTT. The returned certificate retains that original sampling time: travel time consumes its lifetime. The request/reply delay, encoding and certification work all count against the same scheduling deadline.

If a refresh cannot fit, the scheduler uses groups that are still authorized and falls back to single-user actions where necessary. The original single-user WDR solution is computed as a feasible safety reference and included in the call's cost.

## Connect authorization to the actual feasible set

Let $`V_{\mathrm{SU}}`$ contain all non-MU candidates and $`V_g`$ the original candidates that use group $`g`$. For the reuse policy, let $`\mathcal A`$ contain cached groups whose initial certificate passed the coupling threshold. The nominal active candidate set is

```math
V_{\mathrm{allowed}}=V_{\mathrm{SU}}
\cup\bigcup_{g\in\mathcal A:\ E_g\ge\tau+D+h}V_g.
```

The renewal-every-call control additionally requires a certificate refreshed in the current call. After any refresh wait, admission uses the later of the nominal use-window end and current physical time plus $`h`$. Return-time checks handle any subsequent expiry.

The solver receives the corresponding principal submatrices of the original hard-conflict, soft-penalty and pressure matrices. Candidate weights, resource intervals and user identities are unchanged. Local indices are mapped back to original candidate positions on return.

This is an authorization constraint on the existing joint actions. It does not create independent vertices for the two members of a MU2 pair or remove conflicts between unrelated groups. All original hard exclusions and higher-order resource costs remain active.

The outer acceptance layer rechecks selected MU groups at the actual use time. If an overrun has outlasted a certificate, the result is repaired through the available single-user fallback. Comparing feasible candidates by the original objective ensures the returned value is at least the verified single-user WDR reference:

```math
F_{\mathrm{return}}\ge F_{\mathrm{SU}}.
```

The full-candidate WDR objective is also reported as a familiar comparison, but an expired MU authorization can remove actions that it used. The single-user reference is the common feasible lower bound for both renewal policies.

## Reuse the grouping, update the receiver locally

At actual use time $`u`$, selected MU groups use current local channel directions to construct the zero-forcing receive combiner. For their channel matrix $`A_g(u)`$,

```math
L_g(u)=\left(A_g(u)^*A_g(u)\right)^{-1}A_g(u)^*,
\qquad L_g(u)A_g(u)=I.
```

The implementation checks the cancellation residual and spectral conditioning, and records total noise amplification. The certificate bounds conditioning over its validity interval:

```math
\lambda_{\min}(A_g(u)^*A_g(u))\ge1-\eta_*.
```

The cancellation identity refers to the channel sampled for that local receiver update. Continued operation uses fresh local updates; the lease authorizes group membership and conditioning, not a stale receive matrix. The present scheduling reward remains the original synthetic proxy, so the experiment isolates coordination and authorization rather than introducing a new physical-layer rate model.

## Why a stable group reduces interaction

Suppose, for an illustrative constant-lifetime group, a fresh certificate lasts $`L`$ and calls arrive every $`\Delta`$ milliseconds. If $`L\ge D+h`$, one certificate can authorize

```math
M=1+\left\lfloor\frac{L-D-h}{\Delta}\right\rfloor
```

successive calls starting at the sample time. For $`N`$ calls, renewing every call requires $`N`$ group authorizations; reuse needs at most $`\lceil N/M\rceil`$ under these fixed-lifetime conditions. Real groups have different margins and are batched into refresh messages, so the experiment records both the number of refreshed groups and dependent refresh waves.

The key quantity is the remaining compatibility lifetime after the decision and use window are reserved. A large margin can pay for slower control delivery and several later decisions. A small margin naturally triggers more frequent renewal or single-user fallback.

## Delay tolerance and computational structure

For fixed local work with duration $`C_{\mathrm{local}}`$, $`W`$ worker waves, $`B`$ commit notices and $`R`$ group-refresh waves, the emulated transport model gives

```math
T=C_{\mathrm{local}}+\left(W+R+\frac{B}{2}\right)\ell.
```

With a positive remaining computation margin and positive transport coefficient, the corresponding delay allowance is

```math
\ell\le\frac{D-C_{\mathrm{local}}}{W+R+B/2}.
```

Removing a refresh wave enlarges this allowance while leaving the worker proposal budget unchanged. This calculation isolates the mechanism for fixed work; the actual experiment also measures budget-dependent truncation and host timing variation.

For a batched refresh of $`G`$ MU2 groups, the implemented request and reply together encode

```math
B_{\mathrm{refresh}}=32+33G\quad\text{bytes}.
```

The request identifies pairs and the observation time. The reply supplies the group coupling, drift rate and initial admission flag. The common channel model and coupling threshold are configured at both ends; channel acquisition and deployment of the static scheduling model are outside this logical protocol. Reused certificates require no refresh message.

The new scalar budget decisions take constant work. Bounded region construction and clique-cover preparation retain their original worst-case search order; clock checks permit an earlier safe exit. With $`n`$ candidate actions, constructing an eligible principal subproblem and checking the cache's model fingerprint use $`O(n^2)`$ work in this dense prototype. Testing existing group expiry is $`O(G)`$. The outer call also computes single-user WDR and validates the original objective. Both the single-user and MU-eligible subproblem construction are included in the measured completion time.

A bounded region size limits the output of construction, not the number of candidates it scans. Let $`m`$ be that bound, $`S`$ the current schedule, $`r`$ the region's touched resources and $`P`$ all resources. Region growth costs up to $`O(nm+n\log n+n|S|)`$; extracting its boundary costs $`O(nm+nr+mP+m^2)`$, followed by $`O(m^2+mr)`$ preparation. The aggregate-cost preprocessing retains the dense incidence product, costing $`O(n^2P)`$. These inherited terms are included in complete-call timing. Earlier admission reduces wasted work and tail exposure; it does not change those worst-case orders.

For channel dimension $`d`$ and group size $`k`$, the local Gram calculation takes $`O(dk^2)`$ and a fresh receive-combiner solve takes $`O(k^3+dk^2)`$. Here $`k=2`$. The current certificate helper also validates all $`U`$ channel rows for each refreshed group, giving $`O(GUd+Gdk^2)`$ certification work. Reuse removes repeated certification while preserving final local receiver checks.

Small groups, branching, expiry checks and irregular conflict neighborhoods suit CPU execution. Independent regional proposals retain their parallel structure. Larger batches of channel or proposal arithmetic could use compiled vector kernels, but this experiment measures CPU execution and emulated communication rather than GPU performance.

## Matched trajectories and quality references

The completion-budget comparison reuses the preceding 54 snapshots and the same deadline/RTT grid. The MU comparison uses the same twelve timed instance-condition cases. Each policy receives an independent cache, the same prescribed call start times and the same channel-direction trajectory. Cold initialization is part of the reported stream. The MU policies both use the original four-round work cap, up to eight regions of 14 actions and a total regional proposal budget of 40 per round. The separate completion-budget experiment retains the earlier 64-round cap for timed calls. This keeps the MU comparison focused on group authorization at a controlled amount of search.

For each user, choose a seeded unit direction $`q_u`$ orthogonal to its initial unit channel $`h_u(0)`$ and set

```math
h_u(t)=\cos(\nu_ut)h_u(0)+\sin(\nu_ut)q_u.
```

Its derivative has norm $`\nu_u`$, giving the required drift bound between any two sample times. Different users have different tangent directions, so pair correlations can change. Each policy's physical use time is its prescribed frame start plus its own measured execution time; the order in which the experiment runs the policies does not age one policy's input unfairly.

The six calls in each stream start 150 ms apart. The main trajectory uses a per-user drift bound of 0.0002 per millisecond, representing compatibility that evolves more slowly than an individual scheduling decision. Static channels and drift 0.002 provide mechanism controls. These rates are specified experimental inputs.

At each nominal frame start, a fresh-eligibility fixed-work local run supplies $`F_{\mathrm{fresh}}`$. Define the common quality reference and joint service event as

```math
\begin{gathered}
F_{\mathrm{ref}}=\max(F_{\mathrm{SU}},F_{\mathrm{fresh}}),\\
T\le D,\qquad
F_{\mathrm{return}}-F_{\mathrm{SU}}
\ge\alpha(F_{\mathrm{ref}}-F_{\mathrm{SU}}),\\
\text{selected MU groups pass the external validity check}.
\end{gathered}
```

The experiment uses $`\alpha=0.95`$ and includes zero-reference-gain calls. This quality reference is a reproducible heuristic, not an optimum. Both policies use the same original objective and certificate assumptions. For timely calls, admission already covers the full deadline plus use interval; the independent completion-window check also tests every saved return against its actual complete time plus $`h`$. Reports separate complete-call timing, quality, MU use, refresh traffic, solver traffic and the largest tested RTT meeting the joint service target.
