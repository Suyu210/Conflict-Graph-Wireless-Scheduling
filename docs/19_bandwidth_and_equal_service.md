# 19. Spend fewer bits on the same local decision

The central question is now an interconnect question: **how slowly can workers communicate, and how little bandwidth can they use, while delivering the same scheduling benefit with the same completion performance?** Local alternatives are useful because they reuse one boundary. Their representation should reuse that structure too.

[Previous return-margin method](18_reuse_slack_and_interaction_value.md) · [Matched bandwidth experiment](../reports/bandwidth/README.md)

## Hypothesis and algorithm

A regional worker does not need a new graph for every exchange. Its static conflict model and resource incidence are already known. Given a frozen boundary, a proposed change is a small binary decision over that region. Encoding those exact sufficient values should release communication time without changing the optimization problem.

**Hypothesis.** With fixed regional work, an exact boundary codec preserves proposals and accepted schedules while reducing serialized traffic. When the saved transfer time exceeds the codec cost, the same decision can tolerate a larger RTT or a smaller link rate. A deadline controller can use the remaining transfer cost to avoid spending its return margin on unfinished exchanges.

The new algorithm combines three existing structures:

1. Construct the same regions and conditional objectives as the local adaptive scheduler.
2. Send a compact, lossless representation of the boundary; generate the same local alternatives.
3. Return the alternatives as regional change masks, perform the same compatible packing and full-objective acceptance, and send the accepted commit.

The retained MU saving, exploration protection, value gate, random streams and search caps stay fixed. The retained saving still uses the preceding CPU-plus-RTT estimate; avoided serialization is measured separately rather than added to that reserve. Two independent switches select the codec and whether admission reserves payload transfer time. This gives a direct two-by-two ablation.

## Exact local information

Let $`R=(i_1,\ldots,i_m)`$ be an ordered region, $`z\in\{0,1\}^m`$ its warm selected mask, and $`y\in\{0,1\}^m`$ a proposed replacement. The change mask is

```math
d=z\mathbin{\mathrm{xor}}y.
```

Its removed and added actions are reconstructed exactly:

```math
D^- = \{i_j:d_j=1,\ z_j=1\},\qquad
D^+ = \{i_j:d_j=1,\ z_j=0\}.
```

Thus each proposal needs a mask of $`\lceil m/8\rceil`$ bytes, its proposal identifier and its original gain. Candidate identifiers do not need to be repeated for every alternative. With fourteen regional actions and a one-byte proposal identifier, this decision payload is eleven bytes: identifier, eight-byte gain and two-byte mask. For a region that permits all $`2^m`$ subsets, distinguishing an arbitrary replacement needs at least $`m`$ bits in the worst case; the mask attains this bound for the decision component. Protocol metadata remains additional. Resource-load changes follow from the shared incidence matrix and these reconstructed sets.

The [conditional objective](11_boundary_conditioned_scheduling.md) depends on the exterior through blocked actions, effective weights and outside resource loads. The codec retains these same sufficient boundary values. The request carries the ordered regional identifiers, warm and blocked masks, conditional weights and outside resource loads. In the hard-conflict model, conditional weights equal the known static weights and need no repeated floating-point payload. Other conditions retain the original float64 values. Prepared objective values and upper bounds are also transmitted exactly; a preparation cutoff must not be replaced by a tighter bound calculated later.

**Exactness claim.** Suppose both formats reconstruct the same ordered region, conditional arrays, warm state, preparation bound, proposal seed and work quotas. Under a fixed work budget, the worker receives identical mathematical inputs. It therefore generates the same ordered alternatives. Exact gains and reconstructed changes give the unchanged packing and validation rules the same inputs, so the accepted schedule is identical. Applying this argument to successive rounds proves equality of the complete fixed-work trajectory.

This claim concerns encoding, not finite-deadline admission. When transfer becomes cheaper, a time-budgeted scheduler may admit more useful work; those extra gains are evaluated separately on paired instances.

## A link with serialization

Let $`b`$ denote the payload link rate in bytes per millisecond and $`\ell`$ the interaction RTT in milliseconds. A phase containing packets with lengths $`s_1,\ldots,s_k`$ uses one shared serializer. Its planned transport time is

```math
T_{\mathrm{phase}}=\frac{\ell}{2}+\frac{\sum_{j=1}^k s_j}{b}.
```

The propagation term is paid once for the phase, not once per packet. All packet bytes occupy the shared bottleneck. Both formats use an aggregated request/reply envelope for a worker-pool phase; this models a shared ingress or broadcast path. Independent unicast paths would require charging any repeated envelopes to their corresponding links. Request delivery precedes worker execution; reply delivery precedes decoding and packing. A commit is another one-way phase, and its copies to all accepting owners are charged. The implementation actually waits for these times inside the measured call.

The byte rate corresponding to $`B`$ Mbit/s is $`b=125B`$. Encoding, decoding, construction, objective checks and result assembly remain CPU work inside the same completion clock. The experiment records intended serialization, propagation, actual waits and complete return separately.

MU refresh uses the same link. The query first reaches the channel owner; the owner then samples channels and creates the group certificate; the response returns before the certificate enters the reusable cache. Expiry is still checked through complete return and the subsequent use interval. Reusing valid groups reduces the refresh payload. When every required group remains valid, it removes the entire request/reply exchange and its RTT; partial reuse still pays the exchange for the groups that need renewal.

The shared static model is the common deployment assumption for both formats. Building the codec context on each measured call costs CPU time; distributing that model is outside this online decision protocol. The reported bandwidth is payload bandwidth for this serialized protocol, without a claim about a particular network stack.

## Why fewer bits create latency room

For a fixed work and communication trace, write $`C`$ for all non-link work, $`S`$ for serialized bytes and $`h`$ for the number of half-RTT phases. The planned complete time is

```math
T=C+\frac{h\ell}{2}+\frac{S}{b}.
```

Let subscripts $`o`$ and $`n`$ denote the reference and compact representations. If the same trace is retained, $`h`$ is unchanged. At a common bandwidth the compact representation is no slower when

```math
C_n-C_o\le\frac{S_o-S_n}{b}.
```

For a trace with at least one transport phase, the available RTT increase at fixed completion target and bandwidth is

```math
\ell_n-\ell_o
\le\frac{2}{h}\left(\frac{S_o-S_n}{b}-(C_n-C_o)\right).
```

At a fixed RTT and target $`T_*`$, the corresponding minimum rate is

```math
b_{\min}=\frac{S}{T_*-C-h\ell/2},
\qquad T_*-C-h\ell/2\gt0.
```

These relations explain the engineering value of exact boundary compression: it can exchange redundant representation for looser interconnect requirements. The measured experiment uses complete call traces and empirical completion tails, including variable CPU and wait costs, rather than substituting this fixed-trace expression for observed performance.

## Reserve the unpaid part of the exchange

Before dispatch, the bandwidth-aware controller estimates the request bytes, a reply bound under the declared proposal quota, and the commit bytes. It adds their serialization time to the existing RTT, acceptance and return reserves. It then pays the actual encoded sizes at transmission.

After request delivery, the worker allowance is recomputed from the original deadline and the remaining reply, acceptance, commit and return costs. Already-paid request time is not deducted again. The controller reserves unpaid delivery and acceptance costs before dispatch, then rejects a commit when too little return budget remains.

The admission bound controls work, not the original scheduling objective. The initializer remains feasible, every accepted change still passes the original objective and hard-conflict checks, and the MU fallback remains available.

## Equal-service interconnect frontier

Choose a reference setting on the same instances, trajectories, deadline and repetitions. Its returned objectives are $`q_{o,i}`$, on-time fraction is $`p_o`$, and completion summary is $`\tau_o`$, containing mean, median, P95 and P99.

The new feasible interconnect region is

```math
\mathcal F_o=\left\{(\ell,b):
q_{n,i}(\ell,b)\ge q_{o,i}\ \text{for every }i,\quad
p_n(\ell,b)\ge p_o,\quad
\tau_n(\ell,b)\le\tau_o
\right\}.
```

The last inequality is componentwise: all four completion measures must pass together. The numerical objective tolerance is $`10^{-8}`$. From the tested grid, report

```math
\ell_{\max}(b)=\max\{\ell:(\ell,b)\in\mathcal F_o\},
\qquad
b_{\min}(\ell)=\min\{b:(\ell,b)\in\mathcal F_o\}.
```

A setting with at least as large an RTT and no greater bandwidth is an interconnect improvement. A setting that increases RTT by increasing bandwidth is a tradeoff. Empty feasible sets remain visible. Separate completion profiles help explain a failure, but the principal result uses all four at once.

## Complexity and next directions

The bit encoding itself is linear in the represented data and does not add combinatorial search. The present implementation reconstructs dense regional arrays and full resource-change vectors. With $`m`$ regional actions, $`R`$ total PRBs and $`Q`$ proposals, regional validation and reconstruction use $`O(m^2+mR)`$ work; response checking and reconstruction are bounded by $`O(Q(m+mR+R))`$. Even a hard-only response allocates full-length resource vectors in this implementation. Building the cold incidence dictionary costs $`O(nR)`$ for $`n`$ candidates. Both formats pay these costs inside the measured call. Fixed proposal quotas and the original packing cap retain the existing controlled search complexity.

The arithmetic-heavy local objective evaluation remains the parallel part of the method. Compact integer coding and small masks suit CPU execution; a GPU would need many independent regions to amortize dispatch. The current experiment uses serial CPU workers and a shared serialized link so the communication mechanism can be measured directly.

Three directions follow naturally: reuse stable regional dictionaries across calls to remove repeated identifiers; reconstruct resource changes sparsely to reduce codec CPU work; and spend transfer savings selectively where another local alternative has high expected value. All three should retain the same equal-service frontier as the decision criterion.
