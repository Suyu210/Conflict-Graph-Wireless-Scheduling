# 16. Spatial compatibility as a reusable resource

Conflict avoidance asks which transmissions must be separated. MU scheduling adds a constructive question: **which transmissions can share a resource, and how long can that decision remain useful without another coordination exchange?** This connects spatial orthogonality to the project's main objective: useful local decisions with fewer dependencies on fast feedback.

[Deadline-aware scheduling](15_deadline_and_latency_tolerance.md) · [Certificate experiment](../reports/mu_lease/README.md) · [Original model](02_formulation.md)

## Research hypothesis

A group with a large spatial compatibility margin can receive a longer coordination lease. While the lease remains valid, a local receiver can update its combiner and schedule from preauthorized groups without waiting for a new global grouping decision. Allocating renewal effort to groups with small remaining margins should reduce control exchanges and permit slower coordination links while preserving useful simultaneous transmissions.

The mathematical increment is a **finite-age certificate for group conditioning**. The scheduling increment to investigate next is to give robust joint actions an explicit lifetime and let local workers choose among them. The certificate and its channel-snapshot experiment are implemented here; the scheduling objective and all previous baselines remain unchanged.

## What the baseline already supplies

The existing generator includes MU2 actions: two users share one PRB interval inside a joint candidate. Candidate pairs have absolute channel correlation at most 0.5; the generator keeps a bounded number of partners per user. A joint action receives a correlation-discounted reward. It consumes both user identities and one action-level resource occupancy in the current model.

This is a natural starting point. A new group certificate belongs to the joint candidate, rather than being a reason to erase every conflict edge between separate actions. The original same-user exclusions, resource rules and higher-order penalties continue to apply. In particular, spatial separation inside one group does not establish independence between different groups.

## From orthogonality margin to an admissible information age

Let the normalized channel of user $`u`$ be $`h_u(a)`$ at information age $`a`$. Assume a deterministic drift envelope

```math
\lVert h_u(a)-h_u(0)\rVert_2\le\nu_u a,
\qquad \lVert h_u(a)\rVert_2=1.
```

The parameter $`\nu_u`$ measures normalized channel change per millisecond. It is an input to the certificate. For any two users,

```math
\left|\left|h_u(a)^*h_v(a)\right|-\left|h_u(0)^*h_v(0)\right|\right|
\le(\nu_u+\nu_v)a.
```

To see this, expand the inner-product difference as the sum of the change in the first channel against the current second channel and the original first channel against the change in the second. Cauchy-Schwarz and unit norms bound the two terms. This bound applies to real or complex channels.

For a group $`S`$ of $`k`$ users, collect channel columns in $`A(a)`$ and form the Gram matrix $`G(a)=A(a)^*A(a)`$. Define

```math
\eta_0=\max_{u\in S}\sum_{v\in S\setminus\{u\}}\left|G_{uv}(0)\right|,
\qquad
\kappa=\max_{u\in S}\sum_{v\in S\setminus\{u\}}(\nu_u+\nu_v).
```

The maximum off-diagonal row sum is at most $`\eta_0+\kappa a`$. Choose a coupling limit $`0\lt\eta_*\lt1`$. For an initially admitted group with $`\eta_0\le\eta_*`$ and $`\kappa\gt0`$, its certified lifetime is

```math
A_{\max}=\frac{\eta_*-\eta_0}{\kappa}.
```

If drift is zero, an admitted group has no expiration under that assumption. A group that starts above the coupling limit is not admitted. The implementation also requires no more streams than spatial dimensions.

**Conditioning guarantee.** For every $`0\le a\le A_{\max}`$, Gershgorin's theorem gives

```math
\lambda_{\min}(G(a))\ge1-\eta_*\gt0.
```

A fresh uplink zero-forcing receive combiner therefore exists:

```math
L(a)=G(a)^{-1}A(a)^*,
\qquad L(a)A(a)=I,
\qquad
\lVert L(a)\rVert_F^2=\mathrm{tr}(G(a)^{-1})
\le\frac{k}{1-\eta_*}.
```

With unit white receive noise, the trace is total noise amplification. The margin controls both the lifetime of the grouping decision and an upper bound on this amplification. It gives a mathematical reason to prefer a slightly less aggressive group if that group can be reused substantially longer.

The lease certifies **group membership and conditioning**. The receiver still estimates its current local channels and updates its combiner. Reusing an old combiner is a different operation: channel drift generally destroys its exact cancellation identity. The tests include this distinction explicitly.

## Two clocks, two decisions

The fast clock is the local scheduling deadline. The slow clock is the remaining lifetime of a grouping certificate. A coordinator can distribute several certified groups in advance; local workers generate feasible alternatives and the existing compatibility selector accepts their combined changes.

For a plan that is age $`a_0`$ when sent, has control delivery delay $`d`$, and will remain in use for $`H`$, require

```math
a_0+d+H\le A_{\max}.
```

Increasing the certified lifetime can therefore relax the acceptable control delay directly. Local receiver updates need not introduce an additional global feedback round. This architecture gives low interaction two complementary mechanisms: fewer scheduling request/reply dependencies and less frequent regeneration of stable MU groups.

A resource contract must still specify user ownership, spatial stream capacity, power/noise budgets and interactions with other simultaneously active groups. The current exact boundary and compatible-batch mechanism can carry such contracts once these constraints are represented explicitly.

## What the frozen channels show

The companion experiment reuses the 48 main snapshots from the local-adaptive study. It contains 1,032 distinct snapshot/group pairs already generated as MU2 candidates. The drift rates below are sensitivity assumptions; the original snapshots contain fixed channels.

| Per-user drift bound per ms | Median certified age | Groups certified at age 10 ms | Groups certified at age 50 ms |
| ---: | ---: | ---: | ---: |
| 0.002 | 111.17 ms | 99.61% | 95.93% |
| 0.010 | 22.23 ms | 95.93% | 0.00% |

The coupling limit is 0.5 in both rows, matching the existing pair admission threshold. The useful result is the substantial margin among the groups that this generator already selects. Under the slower drift assumption, most of these groups support a 50 ms information age. Under faster drift, the same geometry yields shorter, explicit leases rather than requiring every group to refresh at a single global rate.

This is a channel-conditioning result. It does not change or measure scheduling throughput, receiver error rate or live radio latency. Those become the next matched experiment after joint-action lifetimes are integrated into the scheduling model.

## Connection to current research

[Wan et al., *A Channel Knowledge Map-Driven Two-Stage Coordinated User Scheduling in Multi-Cell Massive MIMO Systems* (2026)](https://arxiv.org/abs/2603.20621) separates reusable statistical channel information from selective real-time updates and uses staged user filtering and coordination. The transferable idea is to spend fresh information where its reliability matters. Our proposed certificate makes a different, deterministic question explicit: how old may a particular compatibility decision become? Their high-capacity backhaul setting does not itself establish this project's latency tolerance.

[Wu et al., *Two-timescale Beamforming Optimization for Downlink Multi-user Holographic MIMO Surfaces* (2025)](https://arxiv.org/abs/2511.04908) separates slow statistical-channel decisions from a fast precoder using reduced-dimensional instantaneous information. We borrow the separation of decision timescales for group authorization and local reception, without adopting the holographic-surface model.

The earlier [Adhikary et al., *Joint Spatial Division and Multiplexing*](https://arxiv.org/abs/1209.1402) similarly uses channel covariance structure to reduce the dimensionality of instantaneous channel feedback. Together these works support a focused research direction: identify the persistent spatial structure first, then reserve fast communication for the part that actually changes.

## Next algorithmic increment

Extend each existing MU2 candidate with its certificate, expiry and a receiver-conditioning penalty. Let a local worker reuse valid groups, request renewal only near expiry, and fall back to the original feasible actions when a certificate expires. Compare this lease policy with renewal every scheduling round using the same channel trajectories, objective, power assumptions and control budget.

The decisive outputs are on-time objective gain, accepted simultaneous transmissions, renewal bytes, control exchanges, tolerable control delay and receiver noise amplification. This keeps the research anchored in the existing conflict graph while adding a constructive way to resolve selected resource conflicts.
