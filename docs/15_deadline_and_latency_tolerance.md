# 15. Budget the completed decision

A local improvement is useful only if it can be computed, accepted and delivered before its deadline. The previous local-adaptive algorithm already removes a refinement feedback wave and compacts replies. This controller uses that structure to tolerate slower feedback: reserve completion costs first, then spend the remaining time on local alternatives.

[Previous local method](14_worker_local_refinement.md) · [Matched experiment](../reports/deadline_local/README.md) · [MU compatibility lifetimes](16_mu_orthogonality_and_latency.md)

## Hypothesis and objective

**Hypothesis.** One-wave local portfolios, combined with explicit reservations for feedback and acceptance, can retain most of the available improvement while returning on time under larger communication delays. Avoiding an unfinishable last round should reduce wasted proposals and protocol traffic as well as late returns.

Let $`D`$ be the requested completion deadline, $`\ell`$ the worker request/reply delay and $`T`$ the complete validated return time. For each frozen case, let $`F_0`$ be unchanged WDR's objective and $`F_{\mathrm{local}}`$ the old local-adaptive algorithm's objective under the fixed work limit. Define its available gain as

```math
\Delta_{\mathrm{ref}}=F_{\mathrm{local}}-F_0.
```

For a retention target $`\alpha`$, the joint service criterion is

```math
T\le D
\quad\text{and}\quad
F-F_0\ge\alpha\Delta_{\mathrm{ref}}.
```

The experiment reports targets of 90% and 95%. Every call is included. A case with zero reference gain passes the quality part when the returned objective is at least WDR's. This makes early stopping accountable: a quick return with too little improvement does not pass the joint criterion.

The desired operating point is a larger admissible communication delay at a given deadline and quality target. We report the largest *tested* delay attaining at least 90% joint success, alongside the complete delay grid. A finite experiment need not produce a perfectly monotone curve.

## Reserve first, refine second

For remaining time $`b=D-t`$, reserve one reply delay $`\ell`$, a commit delivery allowance $`c`$, packing and full-objective acceptance time $`a`$, and return margin $`r`$. The worker allowance is

```math
w=b-\ell-c-a-r.
```

A round is admitted only when $`w`$ covers a minimum useful computation allowance. The controller checks once before region construction and again after the exact boundaries and quotas are ready. This second check recalculates the communication reserve from the time actually left after preparation.

The matched experiment uses $`c=\ell/2`$. This is a one-way commit notice after successful acceptance; all workers in a wave share one request/reply dependency. Both controller variants use the same transport timing and serialization.

The acceptance reserve starts from the larger of the configured floor and 1.25 times the initial full-objective evaluation. Later rounds update it from observed acceptance completion cost with the same multiplier. The return margin protects result construction and the caller's independent validation. Defaults are 1 ms and 0.25 ms respectively; the experiment records its actual settings.

The cold minimum is 0.5 ms before construction and 0.5 ms per prepared region before dispatch. Once a round has completed, the controller also estimates work from its observed worker-stage time and generated proposal count, using a factor of 1.15. If the planned quota exceeds the remaining allowance, it reduces the deterministic balanced quota while retaining the pilot allowance where the original proposal cap permits it.

Each worker receives a relative allowance and may refine its pilot without asking the coordinator. A worker that starts after the shared compute cutoff returns an empty response. Existing local refinement guards also use the shortened cutoff. The worker's exact conditional objective, proposal stream, cache and positive-change compaction remain the same.

## Acceptance is part of the deadline

The coordinator packs compatible positive changes with the existing bounded exchange selector. Its packing deadline leaves time for full validation, commit delivery and returning. It then verifies hard feasibility and the original objective before sending a commit notice. The reserve is checked again at that point.

The incumbent changes only after the notice's emulated delivery completes on time. A validated but late batch is discarded. Complete-return success is assessed after result construction and caller validation, separately from the commit checkpoint. Every accepted batch retains the existing additive-gain identity

```math
F\left(x+\sum_i d_i\right)-F(x)=\sum_i\Delta_i\gt0.
```

Thus the returned incumbent is feasible and never worse than its WDR initialization. Exact boundary values and compatibility checks supply this quality guarantee; time prediction affects how much improvement is attempted.

If computation and delivery really stay within their reserved bounds, the budget inequality ensures completion by the requested time. Here the controller estimates computation from measured costs, and the host can delay a sleep or a Python operation. The experiment therefore measures complete-call deadline success and overshoot directly. The initial WDR construction and final validation are included even when the requested budget is very small.

## Time, interaction and work

The local transport emulator actually waits once per worker wave and once per sent commit notice. Its planned transport cost is

```math
T_{\mathrm{transport}}=W\ell+Cc,
```

where $`W`$ is the number of dispatched waves and $`C`$ the number of commit notices. Measured wait may be larger because of host scheduling. The remaining wall time includes preparation, local search, packing, serialization, instrumentation and validation. This is execution with an emulated link, rather than a delay added to a finished timing trace. Actual network traffic remains zero.

Scalar budget decisions take $`O(1)`$ work. Quota reduction reuses the existing balanced allocator, with at most $`O(JK)`$ work for $`J`$ regions and maximum regional quota $`K`$. It does not change the local search's asymptotic work: for region size $`m`$, touched resources $`q`$, all resources $`R`$ and regional proposal quota $`k_j`$, the inherited aggregate-cost construction is

```math
O\left(k_jm^2(q+1)+k_jR\right).
```

Preparation is reused once per region and round; quota reduction directly lowers the number of repeated scoring operations. Global dense preprocessing and bounded compatibility packing remain visible in the complete-call time. The round cap, region cap, proposal cap and pair-check cap continue to bound work independently of the timing prediction.

The timing extension adds 44 encoded bytes to each deadline request: a version and five floating-point values for worker allowance, reply delay, acceptance reserve, commit delay and return reserve. It adds no new message wave. Requests without a time budget retain the original packet layout. The report counts bytes actually produced by these encoders, including commit messages and empty replies.

Small irregular regions, conditional branching and host time checks favor CPU execution. Independent workers retain the thread backend; sufficiently large collections of regions could use compiled parallel kernels. This controller adds no GPU synchronization requirement. The experiment uses serial CPU execution so its measured benefit comes from better work admission and completion control.

## Matched controls and retained baseline

The new module is separate from the old scheduler. Its `legacy` control retains the previous compute-only round guard while using exactly the same injected worker and commit delays as the reserved controller. Both share proposal construction, compact replies, objective validation and the additional protocol fields for timed requests. The original unmodified local scheduler is also rerun at zero injected delay.

Without a deadline and with zero transport delay, both new controls must reproduce the old local scheduler's selected actions, generated proposals and encoded traffic. Fixed-work comparisons test this before interpreting timed results. Timed comparisons then use the same snapshots, seeds, region sizes, quotas and objective conditions, with three timing replays and a predetermined grid of deadlines and link delays.

The [result report](../reports/deadline_local/README.md) compares quality, complete return time, deadline service, joint service, dependent waves, encoded bytes and proposal work. Candidates and the conflict model are prepared before this scheduling deadline starts; graph construction is recorded separately. The accompanying MU study asks a complementary question: whether stable spatial compatibility can reduce how often the coordinator must intervene at all.
