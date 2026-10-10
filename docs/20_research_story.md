# From local scheduling decisions to lower interconnect requirements

The research after v1.0 follows one question: **how much coordination does a useful scheduling decision actually need?** A good schedule has to resolve competing transmissions, finish before its deadline and reach the workers that execute it. Improving only its objective can leave the system waiting for information or paying for a faster interconnect than the decision requires.

The starting point remains the v1.0 candidate model: single-user transmissions, MU2 joint actions and control actions compete under user exclusions, resource constraints and optional reuse penalties. WDR is the reference heuristic. The new work develops local alternatives around that schedule, combines compatible changes, and makes their communication and completion costs part of the algorithm.

The latest matched experiment gives a concrete outcome. At a fixed 2 ms round-trip time, the new method preserves every paired objective while reducing the tested payload bandwidth requirement from 5 to 2 Mbit/s. At a fixed 2 Mbit/s, another comparison raises the qualifying round-trip time from 5 to 10 ms. Both improve mean, median, P95 and P99 complete-call time under the same 100 ms budget. The mathematical path to those results is the subject of this account.

[Original model](02_formulation.md) · [All studies and preserved results](../reports/coverage.md) · [Latest measurements](../reports/bandwidth/README.md) · [Reproduction](../experiments/README.md)

## A cell-and-user view: what is the coordination buying?

Consider three neighboring cells, A–B–C, with two users in each cell. A and C do not interfere with each other in this example. Two frequency bands, P and Q, are available. Each cell can serve its users separately, or choose a spatially compatible two-user MU action. The choice determines both who is served locally and which opportunities remain for the neighboring cell.

![Three cells and six users, with single-user and MU alternatives represented as complete scheduling actions](figures/cells_users_actions.svg)

**Figure 1. Physical users give rise to alternative action vertices.** In Cell A, “UE 1 on P,” “UE 2 on Q” and “UE 1 + UE 2 on P” are three different vertices. The first two can coexist; the third excludes both because they share users. An MU action occupies its band once. Under the hard multi-cell rule used here, adjacent cells cannot select overlapping data bands, while A and C may reuse P. These rules make the user's alternative transmissions, rather than the user alone, the right graph objects.

Give each single-user action an illustrative reward of 4 and each MU action a reward of 7.6. The two separate actions look locally preferable: together they give 8. If A and C keep both single-user actions, however, they occupy both bands and block B. The resulting feasible schedule serves four users with reward 16.

Now let A and C each place their two users jointly on P, and B place its two users jointly on Q. All six users can be served, with total reward 22.8. Each outer cell gives up only 0.4 of local reward, opening a joint action worth 7.6 for B. The gain comes from **changing how users occupy resources**, while retaining the same conflict rules.

![Before and after resource allocation: a four-user schedule of value 16 versus compatible MU actions serving all six users with value 22.8](figures/cells_mu_reallocation.svg)

**Figure 2. MU grouping can turn a blocked neighborhood into a compatible arrangement.** This nine-action example is exhaustively checked under the retained multi-cell hard-conflict model. In this example each user pair has one MU candidate: A and C use P, and B uses Q. The original WDR rule already finds the three MU actions here. The example explains a capability preserved from v1.0; the new algorithms build on it by reducing the work and communication needed to refine and deliver schedules. Their measured gains appear in the later paired experiment tables.

The example exposes the research problem in concrete terms. A cell needs alternatives that leave useful choices for its neighbors. A coordinator needs enough information to compare those alternatives, but repeated full-state exchanges can consume the time available for scheduling. A group that remains spatially compatible should continue to be useful across several decisions. The final benefit is a good user/resource assignment delivered with less demanding communication.

The retained multi-cell study supplies this deployment context. The new local-search and link-budget experiments evaluate one candidate-action scheduling domain. Their regions are small sets of interacting actions, can overlap, and need not match cell boundaries. The following sections develop that interface before considering its use in a cell or a coordinated cluster.

| View from the cells and users | Object carried by the algorithm | Role in this research |
|---|---|---|
| One user's SU and MU alternatives | Candidate action vertices and shared-user exclusions | Preserve the original feasible choices |
| A neighbor's occupied resources and competing choices | Frozen exterior, blocked flags, pair costs and resource loads | Give a local task the exact boundary it needs |
| Several ways to serve a small interacting group | A bounded portfolio of replacements | Explore useful choices before asking for more feedback |
| Changes proposed by several local tasks | Additions, removals and net resource-load changes | Combine improvements whose interactions are compatible |
| A pair whose spatial separation remains sufficient | An MU group certificate with an expiry time | Reuse grouping decisions between refreshes |
| The schedule arriving before it must be used | Complete-call budget and equal-service comparison | Convert algorithmic savings into looser link requirements |

## 1. Problem size is not the right measure of coordination

From a cell's perspective, the issue is how far information about competing users must travel before its choice settles. A large conflict graph can contain many decisions that settle after a short exchange. A small graph can contain a chain of nearly tied alternatives in which a distant change reverses the best local choice. The first research step was to make this difference measurable before designing another scheduler.

In a controlled resource chain, the quantity of interest is the root action's advantage: the best total objective with that action selected minus the best objective without it. A local window supplies an interval of possible advantages as the unseen boundary varies. An interval wholly above or below zero settles the decision; an interval crossing zero identifies a reason to ask for more information. The stopping condition is tied to the decision, rather than to an arbitrary fixed radius.

The important mathematical object is a **conditional value profile over boundary resource counts**. Counts identify the states through which the exterior affects the window; their values retain the opportunity costs of those states. Replacing this profile by a single resource price can reverse a decision, even with the exterior available. Message content and message range are separate design choices.

The [local/global argument](10_local_reasoning_and_global_coordination.md) constructs two adjacent blocks that jointly erase boundary influence although neither block does so alone. Under independent blocks, a positive-probability reset yields an exponentially decaying influence tail. It also constructs pairs of chains with identical local windows and opposite root decisions, showing why extra reach is necessary in other cases. These are complementary results: one identifies structure that permits local reasoning; the other identifies information that cannot be discarded.

The [experiments](../reports/message_geometry/README.md) make the distinction visible. Under mixed aggregate penalties on 513-block chains, all 48 broad-reward root trials have numerically zero boundary uncertainty at radius eight; with near-equal rewards, none does. [Adaptive conditioned decisions](../reports/adaptive_scheduling/README.md) match the exact dynamic program on all 192 complete-schedule instances. The chain study supplies information and loss certificates; its dedicated dynamic program remains the faster solver for that model.

This leads to the practical design rule used below: **retain the information that can change a decision, and reuse the parts that remain valid.** Graph-message and generative-model ideas motivate sufficient state, multiple alternatives and selective refinement. The implemented scheduler expresses those ideas through the original objective, explicit bounds and combinatorial updates.

## 2. A known exterior can be summarized exactly

The wireless candidate graph has cycles, shared users and aggregate resource costs. Here the exterior of a proposed local update is the current schedule, so it is known. The question changes from discovering an unknown boundary to representing a known boundary economically. The resource-chain theory motivates this question; the following identity establishes the actual candidate-model interface.

Let a region contain candidate actions that may change, let $`T`$ be the fixed selected exterior, and let $`X`$ be a feasible interior replacement. Three boundary quantities are sufficient: flags for actions blocked by $`T`$, each interior action's pair cost against $`T`$, and the exterior load on each relevant resource. They define a conditional objective $`f_T`$ satisfying

```math
F(T\cup X)=F(T)+f_T(X).
```

The identity follows by splitting rewards, pair costs and resource loads into interior and exterior contributions. Since $`F(T)`$ is constant during local search, maximizing $`f_T`$ improves the original objective with no boundary approximation. The [full derivation](11_boundary_conditioned_scheduling.md#advantage-2-coordinate-an-interacting-region-exactly) retains the original hard exclusions and action-level MU resource accounting.

This creates two useful algorithmic choices. Guarded marginal scheduling evaluates both WDR and a full-objective marginal construction and keeps the better feasible schedule. Boundary search changes several interacting actions together, using diminishing returns to bound unfinished search. Every accepted change is checked against the original objective.

On the twelve Default-C aggregate snapshots, the guarded rule gives a 3.19% mean paired gain over WDR at 4.53 ms median complete-call time. Guided local search reaches a 4.52% gain at its 50 ms trajectory checkpoint; its median return is 52.53 ms. The difference between a useful incumbent and a completed call becomes central later.

A profile of this search reveals the next problem: region selection and construction consume about 85% of mean runtime in that setting. Repeating an expensive preparation for every alternative would waste the benefit of having an exact local interface.

## 3. Generate alternatives once, coordinate only their changes

For a user group, the alternatives may change who transmits alone, who transmits jointly and which band is used. Boundary Batch Search prepares one boundary and generates a small portfolio of replacements inside it. A worker can explore several alternatives before communicating again. The coordinator then chooses a compatible collection of proposed changes.

Compatibility is defined on the actions that actually change, rather than on the full search regions. Let $`x`$ be the current binary schedule, $`d_a`$ the signed change proposed by worker alternative $`a`$, and $`\Delta_a=F(x+d_a)-F(x)`$ its gain. For disjoint change supports, no crossing hard or pair-cost interactions, and at most one nonzero net load change per resource, the joint update satisfies

```math
F\left(x+\sum_{a\in\mathcal A}d_a\right)-F(x)
=\sum_{a\in\mathcal A}\Delta_a.
```

Each condition removes a possible cross term. In particular, exchanging one transmission for another on the same resource can have zero net load, so sharing that resource need not prevent batching. The [compatible-batch proposition](12_boundary_batch_search.md#proposals-change-actions-not-entire-regions) gives the proof and counterexamples to weaker rules.

The coordinator therefore solves a smaller compatibility problem over proposed improvements. Independent proposal generation can run in parallel, while joint acceptance remains explicit. The original candidate conflict graph supplies the local problems; a conflict graph over changes supplies the coordination problem.

On 144 candidate-model cases with three replays, boundary portfolios retain comparable gain to guided search—3.30% versus 3.26% over WDR—while median complete-call time falls from 244.77 to 38.33 ms. Sharing each boundary across eight proposals reduces logical protocol payload by 79.27% relative to repeated-boundary dispatch in that study.

The following [budgeted implementation](../reports/adaptive_batch/README.md) preserves all 486 fixed-case replay selections with a faster proposal kernel. Bounded exchanges improve how alternatives are packed. In its matched run, gain moves from 3.30% to 3.33% while median completion falls from 36.45 to 22.65 ms. The numerical times belong to their respective matched experiments, rather than a pooled ranking across runs.

![Exact boundaries feed several bounded local tasks, compatible changes are accepted together, and MU reuse and communication are budgeted through complete return](figures/local_coordination_flow.svg)

**Figure 3. The algorithm follows the decision from user alternatives to a returned schedule.** Workers generate alternatives from one common feasible snapshot. Acceptance checks the full changes, including removed actions. The parallel opportunity lies in local proposal generation; current timing comparisons use serial CPU workers and the stated communication model.

## 4. Move adaptation closer to the work, then budget complete return

Adaptive search initially asks the coordinator how much additional effort each region should receive. That feedback can cost more than the extra proposal. The [worker-local version](14_worker_local_refinement.md) assigns a finite regional quota before dispatch, performs pilot and refinement locally, and returns only alternatives that can enter the existing packing rule. A fixed boundary value is computed once and reused.

These changes separate exact savings from allocation decisions. Caching and response compaction preserve their corresponding fixed-work results; preassigning quotas changes how effort is distributed and is measured as a quality–cost choice. In the matched local study, mean gain is 3.280% versus 3.284% centrally, with 49.9% fewer dependent exchanges and 32.7% fewer encoded bytes. This establishes the value of local autonomy without calling nearly equal quality exact equality.

Fewer exchanges make slow links easier to tolerate, but search still has to leave enough time to return. The next controllers reserve request and reply delivery, acceptance, commit delivery, region preparation, MU checks and caller validation before admitting optional work. The incumbent becomes the deliverable when another round cannot finish. A historical gain estimate and a bound on the already prepared regions help reject low-value late exchanges.

The [deadline study](../reports/deadline_local/README.md) preserves quality at a 100 ms deadline and 10 ms emulated RTT while improving timely returns from 23/36 to 36/36. The subsequent [complete-budget study](../reports/completion_mu/README.md) includes region construction and the outer return path, reaching 432/432 timely calls versus 412/432 across its twelve deadline/RTT settings. This progression explains why convergence trajectories, inner-loop time and complete-call time remain separate measurements.

## 5. Spatial compatibility can remain useful across decisions

For the paired users in Figure 2, the next question is how long the grouping decision can be reused before another exchange is needed. Conflict avoidance determines which candidate actions cannot coexist. The v1.0 model already includes MU2 candidates that place two users on one resource. Their spatial compatibility offers a second source of low interaction: a group that remains well conditioned need not be authorized anew for every scheduling call.

For normalized user channels, assume a declared bound on direction change per millisecond. Let $`\eta_0`$ be the largest off-diagonal row sum of the group's initial Gram matrix, $`\kappa`$ the corresponding row-sum drift bound and $`\eta_*\lt1`$ the accepted coupling limit. For an initially admitted group and positive drift bound, the certificate gives

```math
A_{\max}=\frac{\eta_*-\eta_0}{\kappa},
\qquad
\lambda_{\min}(G(a))\ge1-\eta_*
\quad\text{for }0\le a\le A_{\max}.
```

Cauchy–Schwarz bounds the growth of channel correlations; Gershgorin's theorem converts that bound into a lower eigenvalue margin. The [derivation](16_mu_orthogonality_and_latency.md#from-orthogonality-margin-to-an-admissible-information-age) also bounds noise amplification for a fresh local receive combiner. Group membership can be reused while the receiver updates to its current local channels. Existing conflicts between different joint actions continue to be checked.

The integrated scheduler renews only the groups that need renewal and requires authorization to cover the complete decision and use window. It retains a feasible single-user fallback. Stronger spatial margins thus become a time resource: they allow more local decisions between coordination exchanges.

Some saved time is best kept as return margin. The [reuse-margin study](../reports/mu_slack/README.md) retains half the estimated avoided refresh cost and tests the value of late exchanges. At 100 ms / 5 ms RTT, it keeps the same 3.598% mean WDR gain and 216/216 joint-service successes, while median completion falls from 67.69 to 53.43 ms and bytes fall by 17.0% against the preceding lease rule. Tighter deadlines expose a quality–return tradeoff, which remains recorded alongside this equal-benefit operating point.

## 6. The final target is the interconnect required for the same service

For a cell or cluster, the desired link is the least demanding one that still delivers the same user-scheduling benefit and completion performance. The remaining opportunity is in the representation itself. A replacement inside a fourteen-action region can be described by a two-byte change mask. The receiver reconstructs additions, removals and resource changes from the shared static model and the exact boundary. The gain retains its original floating-point representation. Hard-model weights and repeated boundary fields need not travel with each alternative.

Fixed-work reconstruction proves the resulting trajectory is unchanged: identical decoded inputs give the worker the same alternatives, and unchanged packing sees the same gains and changes. All 486 paired controls confirm identical selected schedules, objectives and proposal workloads. Average encoded traffic falls by 63.82%; no-delay mean complete-call time remains essentially unchanged.

To see why this matters, let $`C`$ denote non-link work, $`S`$ serialized payload bytes, $`h`$ the number of one-way propagation phases, $`\ell`$ the RTT, and $`b`$ the payload rate in bytes per millisecond. For a fixed trace, the planned completion time is

```math
T=C+\frac{h\ell}{2}+\frac{S}{b}.
```

Reducing dependent phases releases propagation time; reducing bytes releases serialization time; reducing repeated computation releases local time. MU reuse and boundary compression act on different terms. The controller budgets the remaining terms before dispatch, including the reply and commit that have yet to be delivered.

The evaluation asks how far those savings relax the link requirement. A reference setting fixes each paired objective $`q_{o,i}`$, the on-time fraction $`p_o`$ and the completion vector $`\tau_o`$ containing mean, median, P95 and P99. A candidate link belongs to the equal-service region only if

```math
\mathcal F_o=\left\{(\ell,b):
q_{n,i}(\ell,b)\ge q_{o,i}\ \text{for every }i,
\quad p_n(\ell,b)\ge p_o,
\quad\tau_n(\ell,b)\le\tau_o
\right\}.
```

The last inequality holds in all four components. Objectives use a numerical tolerance of $`10^{-8}`$. Within this region, increasing RTT without increasing bandwidth, or reducing bandwidth without reducing RTT, lowers an interconnect requirement. This criterion keeps the scheduling benefit and the entire completion target fixed.

The [serialized-link experiment](../reports/bandwidth/README.md) measures actual encode/decode work and waits for payload delivery inside each call. The table shows two slow-drift comparisons at a 100 ms deadline, each including 216 paired calls and all 36 cold starts.

| Interconnect requirement relaxed | Paired quality | Mean completion, ms | P99 completion, ms | On time |
|---|---|---|---|---|
| At 2 ms RTT, **5 → 2 Mbit/s** | All 216 equal | 67.67 → **63.35** | 100.89 → **96.52** | 209/216 → **216/216** |
| At 2 Mbit/s, **5 → 10 ms RTT** | 203 equal, 13 better | 78.84 → **70.95** | 98.67 → **96.99** | 216/216 → **216/216** |

Median and P95 also improve in both rows. In the bandwidth row, the mean number of dependent exchanges stays at 3.329: the gain comes from making each exchange cheaper. The second row doubles the largest qualifying tested RTT; 10 ms is the upper end of this grid. These are measurements of the shared serialized payload model with serial CPU workers.

![Same service with lower interconnect requirements](../reports/bandwidth/equal_service_gains.png)

## What this round contributes, and what follows

The research now has a continuous mathematical argument and an executable algorithm family. Conditional value profiles explain the information a local decision may need. Exact boundary statistics turn the original graph objective into reusable regional problems. Compatibility of signed changes enables joint acceptance. Spatial drift bounds attach lifetimes to MU authorization. Lossless encoding and complete-time budgets turn those structural savings into measured RTT and bandwidth tolerance.

Established dynamic programming, max-plus analysis and matrix-conditioning bounds support this construction. The project-specific contributions are the scheduling boundary interface, compatible-change rules, reusable group authorization and their combined service comparisons.

The implementations use bounded regions, proposal quotas, rounds and packing checks. Positive full-objective acceptance controls schedule evolution; finite work caps control completion effort. Proposal arithmetic across independent regions is the main parallel opportunity. Branching, small masks, lease decisions and final validation suit CPU control. The current measurements establish CPU and serialized-link behavior; the [complexity and architecture analyses](05_computational_structure.md) and [latest codec analysis](19_bandwidth_and_equal_service.md#complexity-and-next-directions) identify where batching or sparse reconstruction can add value.

The next useful target is to enlarge the equal-service region under faster drift and tighter budgets. Stable regional dictionaries can reduce repeated identifiers and preparation. Sparse resource deltas can lower reconstruction cost. Renewal decisions can use remaining spatial margin together with the full cost of another exchange. The faster-drift controls already improve on-time returns, but retain some paired quality losses; preserving those lost gains is the specific next test.

All v1.0 models, four heuristics, exact toy reference, reuse and multi-cell studies, historical results and reproduction commands remain available. The subsequent stages are also retained, including intermediate tradeoffs. The [coverage index](../reports/coverage.md) maps them to their evidence, and the [experiment guide](../experiments/README.md) provides each independent reproduction entry point. This account selects the reasoning that connects them; the detailed reports retain the full results.
