# Why can a large schedule be local while a small one needs global coordination?

[Count-state model](09_resource_counts_and_locality.md) · [Boundary-influence experiments](../reports/message_geometry/README.md) · [Complete-schedule experiments](../reports/adaptive_scheduling/README.md)

Research note, 2026-10-07.

The relevant scale is the distance over which a boundary condition can change a decision. Total problem size does not determine that distance. This note makes the distinction explicit in one resource-chain model: it gives a robust mechanism that removes boundary influence, a family that preserves it over arbitrary distances, and an algorithm that spends additional computation only when its present information does not settle the choice.

The results concern information requirements. Every chain here has an efficient centralized dynamic program. A need for global coordination does not imply NP-hardness, and a local decision certificate does not imply a faster implementation than that dynamic program.

## 1. Model, information and the quantity to estimate

Use the model in the [preceding note](09_resource_counts_and_locality.md): B blocks, q private users per block, and options off, L, R and LR. Each user chooses one option. An action uses its block's left resource, right resource or both. Neighboring blocks share one resource. The reward minus load penalties is:

```math
F(x)=\sum_{b,u}w_{b,u,x_{b,u}}-\sum_{b=0}^{B}\phi(k_b),
\qquad
\phi(k)=\eta\binom{k}{2}+\lambda[\max(0,k-\tau)]^2.
```

For an active root action i, its conditional advantage allows every other action to be reoptimized:

```math
D_i=\max_{x:x_i=1}F(x)-\max_{x:x_i=0}F(x).
```

A radius-K observation contains the root block and K blocks on either side, with their local rewards and constraints. Exterior contributions to each cut resource are counts in $`\{0,\ldots,q\}`$. At a visible physical endpoint that count is zero. For each boundary pair z, let $`D_W(z)`$ be the exact window advantage. The envelope and its width are:

```math
L_K=\min_z D_W(z),\qquad
U_K=\max_z D_W(z),\qquad
W_K=U_K-L_K.
```

The earlier common-exterior argument proves that $`D_i`$ lies in this interval for every admissible exterior. The intervals nest when the window expands.

Two information scales should be separated. Define a certified value radius as the smallest K with $`W_K`$ at most $`2\varepsilon`$. Its midpoint then estimates $`D_i`$ within $`\varepsilon`$. Define a strict decision radius as the smallest K for which the interval excludes zero. A wide negative interval can already settle a decision, whereas a narrow interval around zero may still be inconclusive. Ties require separate handling.

## 2. A measurable amount of boundary influence

Let $`A_b(l,r)`$ be the maximum block reward at fixed loads. Define the finite matrices:

```math
E(a,l)=-\phi(a+l),
\qquad
T_b(a,r)=\max_l\{E(a,l)+A_b(l,r)\}.
```

Composition is max-plus multiplication:

```math
(P\otimes Q)_{ij}=\max_k\{P_{ik}+Q_{kj}\}.
```

A left observed arm has profile $`P=T_1\cdots T_K E`$. Rows index the unknown exterior count; columns index the load contributed by the root. An empty arm has profile E, rather than zero. The right arm has the analogous profile with its orientation reversed. All entries are finite under the present unconstrained block model.

Messages differing by an additive constant encode the same relative continuation values. Their projective distance is the oscillation of their difference:

```math
d_{\mathrm H}(u,v)
=\max_j(u_j-v_j)-\min_j(u_j-v_j).
```

For a finite matrix define its projective diameter:

```math
\Delta(P)
=\max_{a,a'}
\left[
\max_l(P_{al}-P_{a'l})
-\min_l(P_{al}-P_{a'l})
\right].
```

This is also the largest cross-difference $`P_{al}+P_{a'l'}-P_{al'}-P_{a'l}`$. It is unchanged by transposition. Zero diameter means additive rank one in max-plus algebra, which differs from ordinary matrix rank.

**Proposition 1: exact influence and composition.** The largest projective distance between any two outputs $`mP`$ and $`nP`$, over finite incoming messages m,n, is exactly $`\Delta(P)`$. Moreover:

```math
d_{\mathrm H}(mP,nP)\le d_{\mathrm H}(m,n),
\qquad
\Delta(PQ)\le\min\{\Delta(P),\Delta(Q)\}.
```

Products here and below are max-plus.

*Proof.* If all coordinates of $`u-v`$ lie between $`\alpha`$ and $`\beta`$, monotonicity and additive homogeneity put every coordinate of $`uP-vP`$ between the same bounds, proving nonexpansion. For the diameter bound, fix output columns j,k. The difference $`(mP)_j-(mP)_k`$ lies between the smallest and largest row differences $`P_{aj}-P_{ak}`$. Comparing m and n, then maximizing over j,k, bounds output distance by $`\Delta(P)`$. This supremum ranges over finite algebraic input messages, which can be a larger set than exteriors realizable by a specified graph family. Conversely, choose an incoming message with one row's weight zero and all other weights sufficiently negative to select that row in every column. Any pair of rows is attainable, proving equality. Applying nonexpansion to the rows of P proves the $`\Delta(P)`$ bound on PQ; applying the output-diameter statement to Q proves the $`\Delta(Q)`$ bound. Square matrices are unnecessary.

Zero diameter is equivalent to $`P_{al}=c_a+v_l`$: all rows have the same normalized profile. Thus it removes dependence on every incoming message, not just on the boundary realized in a single run. Matrix dimension still matters: counts are sufficient only because users are private and interblock costs are anonymous functions of loads.

Nonexpansion alone is not contraction. For a positive number a, the matrix with diagonal zero and off-diagonal $`-a`$ is max-plus idempotent and has diameter $`2a`$. Repeating it preserves a nonzero influence forever.

**Proposition 2: from messages to root uncertainty.** If $`P_{\mathrm L}`$ and $`P_{\mathrm R}`$ are the two observed-arm profiles, then:

```math
W_K\le\Delta(P_{\mathrm L})+\Delta(P_{\mathrm R}).
```

*Proof.* For two exterior conditions, the change in the root block's objective is a sum of one left-profile difference and one right-profile difference. Its range across root states is at most the two oscillations added together. Each branch optimum changes between that perturbation's minimum and maximum, so their difference changes by no more than its range. Maximizing over the exterior pair proves the bound.

Both profiles having zero diameter is sufficient for $`W_K=0`$. The converse is false: information can still affect other root states while canceling in this particular forced-versus-forbidden difference. The experiments record profile forgetting and root-specific cancellation separately.

### The role of penalty curvature

For a convex load penalty, monotonicity of discrete increments gives:

```math
\Delta(E)=\phi(2q)-2\phi(q)+\phi(0).
```

To see this, take two row indices a at most a'. The difference $`\phi(a'+l)-\phi(a+l)`$ increases with l. Its oscillation is maximized by choosing $`a=0`$, $`a'=q`$ and the two extreme columns $`0,q`$. For $`q=2`$ and $`\tau=2`$:

```math
D_0=\Delta(E)=4\eta+4\lambda.
```

A linear load cost has zero diameter and separates into per-action costs. Convex curvature creates a channel for boundary influence, but its magnitude alone does not determine how long that influence survives.

## 3. Two blocks can forget what each block retains

An interior cut in an h-block segment separates its profile into $`P=LR`$. For each exterior pair a,b, compare the values of the possible cut counts k. If one count $`k^*`$ satisfies:

```math
\gamma=
\min_{a,b}
\left[
L(a,k^\star)+R(k^\star,b)
-\max_{k\ne k^\star}\{L(a,k)+R(k,b)\}
\right]\gt0,
```

then $`P(a,b)=L(a,k^*)+R(k^*,b)`$, so P has zero diameter. This gives a finite, directly checkable certificate.

Take $`q=2`$, $`\tau=2`$, $`\eta=0.18`$ and $`\lambda=0.8`$. In **each of two blocks**, use these rewards:

| User | L | R | LR |
|---|---:|---:|---:|
| 0 | 0.40 | 0.90 | 0.10 |
| 1 | 0.90 | 0.40 | 0.10 |

For each individual block the boundary-profile diameter is 0.44. For the two-block segment it is zero. The interior count $`k^*=1`$ wins for every exterior pair with minimum margin 0.28. The [recorded witness](../reports/message_geometry/two_block_witness.json) includes the matrices and numerical checks; the values follow directly by maximizing the finite count tables.

The arithmetic can be checked using exact terminating rational matrices. A separate [standard-library verifier](../experiments/verify_locality_theory.py) enumerates block assignments and computes these values using fractions:

```math
A=\begin{pmatrix}0&0.9&1.3\\0.9&1.8&1.0\\1.3&1.0&0.2\end{pmatrix},
\qquad
E=\begin{pmatrix}0&0&-0.18\\0&-0.18&-1.34\\-0.18&-1.34&-4.28\end{pmatrix}.
```
```math
T=EA=\begin{pmatrix}1.12&1.80&1.30\\0.72&1.62&1.30\\-0.18&0.72&1.12\end{pmatrix},
\qquad
H=TE=\begin{pmatrix}1.80&1.62&0.94\\1.62&1.44&0.54\\0.94&0.54&-0.36\end{pmatrix}.
```
```math
TTE=\begin{pmatrix}3.42&3.24&2.34\\3.24&3.06&2.16\\2.34&2.16&1.26\end{pmatrix},
\qquad
(TTE)_{ab}=(1.80,1.62,0.72)_a+(1.62,1.44,0.54)_b.
```

The last equality exposes additive rank one. Comparing the cut-count-1 terms with cut counts 0 and 2 gives the minimum margin 0.28.

This is a robust mechanism. Perturb all $`3hq`$ rewards independently by at most $`\varepsilon`$. Each assignment changes value by at most $`hq\varepsilon`$, and each conditional maximum has the same bound. Therefore the cut margin decreases by at most $`2hq\varepsilon`$.

With $`h=q=2`$ and $`\varepsilon=0.03`$, the joint margin stays at least 0.04. Each one-block profile entry changes by at most $`2\varepsilon`$, so its diameter changes by at most $`8\varepsilon`$ and remains at least 0.20. An open box of instances therefore has positive one-block diameters and a zero two-block diameter. The phenomenon does not rely on a single equality of weights.

For independent $`\mathrm{Uniform}[0,1]`$ rewards, this box has probability:

```math
p=(0.06)^{12}=2.176782336\times10^{-15}.
```

This small number is an explicit existence bound, not an estimate of typical reset frequency.

### Why the earlier single-block condition misses it

The previous sufficient condition required one entire block load state to be best for every neighboring count. When $`q=2`$, $`\tau=2`$, all active rewards are positive and at most one, and $`2\eta+\lambda`$ is greater than one, that condition is impossible.

At exterior counts $`(2,2)`$, every added active action costs at least $`\phi(3)-\phi(2)=2\eta+\lambda`$, exceeding its reward; the unique best state is $`(0,0)`$. At exterior counts $`(0,0)`$, some positive single-user action has zero load penalty, so $`(0,0)`$ cannot be best. No state works for all exterior counts.

Nevertheless the two-block witness forgets exactly at these parameters. Boundary forgetting is strictly more general than forcing one block into a fixed load state. In particular, the earlier condition $`2\eta+\lambda`$ less than one is not a phase transition separating all local and nonlocal instances.

## 4. Probability converts local resets into a length-independent tail

Suppose independent blocks have an h-block event of probability at least $`p_h`$ such that its boundary profile diameter is at most $`\varepsilon`$, where 0 at most $`\varepsilon`$ at most $`D_0`$. Partition each observed arm into $`m=\lfloor K/h\rfloor`$ disjoint batches.

Because $`T_b=E A_b`$, the batch profile ending in E can be inserted as a factor in the entire arm profile. Proposition 1 then shows that any such batch makes the whole observed profile diameter at most $`\varepsilon`$. Otherwise its diameter is still at most $`D_0`$. Thus:

```math
\Pr\{\Delta(P_{\mathrm{arm}})\gt\varepsilon\}
\le(1-p_h)^m,
```
```math
\mathbb E[\Delta(P_{\mathrm{arm}})]
\le\varepsilon+(D_0-\varepsilon)(1-p_h)^m,
```
```math
\Pr\{W_K\gt2\varepsilon\}\le2(1-p_h)^m,
\qquad
\mathbb E[W_K]
\le2\varepsilon+2(D_0-\varepsilon)(1-p_h)^m.
```

The exterior need not be random. These are bounds on the influence of every exterior, averaged over the observed random blocks. Missing physical endpoints cannot invalidate them; known endpoints reduce uncertainty further.

Setting $`\varepsilon=0`$ and using the explicit two-block box proves expected localization at $`\eta=0.18`$, $`\lambda=0.8`$ for independent uniform rewards, beyond the previous single-block condition. Its constants are far too conservative to explain practical radii. The separate batch experiment estimates how frequent numerical resets are, with sampling uncertainty; those estimates are not substituted for a proved $`p_h`$.

Repeated small-diameter batches do not automatically multiply approximation factors. The theorem uses occurrence of at least one sufficiently small-diameter batch, not an unproved strict contraction at every step.


### Which part of the radius depends on graph size?

For an exact reset event with 0 less than $`p_h`$ less than one, write:

```math
\xi=\frac{h}{-\log(1-p_h)}.
```

This is the exponential length scale, up to the batching remainder of fewer than h blocks. For a fixed root and failure probability $`\alpha`$, it suffices to take:

```math
K=h\left\lceil
\frac{\log(2/\alpha)}{-\log(1-p_h)}
\right\rceil.
```

The radius does not involve B. To make the same profile-forgetting statement hold simultaneously for all B root blocks, a union bound instead gives the sufficient radius:

```math
K=h\left\lceil
\frac{\log(2B/\alpha)}{-\log(1-p_h)}
\right\rceil.
```

The factor is B, rather than the number of active actions, because forgetting both profiles covers every root action in that block. No independence between root events is needed for the union bound. Seeing a physical endpoint eliminates that side's uncertainty and does not weaken the bound.

This distinguishes a size-independent single-root guarantee from a logarithmic-in-size simultaneous sufficient radius. The latter concerns the original static iid instance. It neither preserves the iid law after adaptive conditioning nor guarantees that independently chosen, possibly tied root marginals assemble into a consistent schedule.

## 5. A small soft-penalty problem that transmits distant information

A counterexample inside the same action model rules out a universal finite-radius guarantee.

Set $`q=2`$, $`\eta=0`$, $`\lambda=J=0.2`$, $`\tau=2`$. Each block's user 0 has reward $`M=0.9`$ only for L. User 1 has a reward $`w_b`$ only for LR. Other rewards are zero.

**Reduction.** User 0 always chooses L in every relevant optimum. Replacing any other choice by L gains M and increases at most one resource penalty, by at most $`\phi(4)-\phi(3)=3J`$. Since M is greater than $`3J`$, the change is strictly beneficial, including under either root condition. Any zero-reward main-user action can be replaced by off without lowering the objective. Removing the constant $`BM`$ leaves:

```math
F_{\mathrm{red}}(x)
=\sum_{b=0}^{B-1}w_bx_b
-J\sum_{b=0}^{B-2}x_bx_{b+1}.
```

These are finite soft costs, not hard exclusions.

For every K, choose $`B=2K+3`$ and root block $`K+1`$, user 1's LR action. Give all internal main users reward J and the right endpoint reward $`J/2`$. Two instances differ only at the left endpoint:

```math
w_0^{(s)}=J/2+s\delta,\qquad
s\in\{-1,+1\},\qquad \delta=0.05.
```

They have the same size, topology, penalty parameters and root radius-K features.

The exact prefix conditional difference satisfies:

```math
d_b=w_b-\min\{J,\max(0,d_{b-1})\}.
```

All incoming arm messages used to evaluate the root lie strictly between zero and J. Each internal update is therefore the reflection d to $`J-d`$: it reverses the difference but does not shrink it. After the K left-arm updates, the root advantages are:

```math
D^{(s)}=(-1)^{K+1}s\delta.
```

The right-arm message remains $`J/2`$. The two identical local views consequently require opposite root choices.

Any deterministic predictor of D using only that view has worst-case absolute error at least $`\delta`$. Any deterministic root decision fails on one instance, losing $`\delta`$ even if all remaining choices are completed optimally. On a balanced random choice of the pair, any randomized local root decision has expected best-completion loss $`\delta/2`$.

The obstruction persists under a specific class of reward perturbations. Change only the internal main-user LR rewards by shared perturbations of magnitude at most $`\varepsilon`$, keeping the dummy-user rewards, other action rewards and both endpoint rewards fixed. Then, with $`(2K+1)\varepsilon`$ less than $`\delta`$ and $`\delta`$ at most $`J/4`$, the messages stay in the reflection region and the two root advantages remain of opposite signs. The allowed perturbation shrinks with K. This is not a claim that fixed noise can preserve an infinite correlation length.

The worst-case construction does not contradict expected localization under independent uniform rewards. It gives a structured family in which the necessary information persists. A chain with just 15 blocks already supplies a pair indistinguishable within radius six, while much larger random chains can lose boundary influence within that radius.

## 6. What the results say about GNNs

A message-passing network whose root receptive field is contained in the identical K-block window produces identical root outputs on the two constructed instances, regardless of width or training data. The lower bound therefore applies to it. Corresponding node identifiers or topology-only encodings do not help if they are the same in both instances.

The statement excludes global pooling followed by broadcast, long-range attention, and preprocessing that encodes exterior rewards. It also does not bind a global decoder that revises the root afterward. A candidate-factor graph's layer count must be translated into its actual block receptive field; a block radius is not automatically one GNN layer.

This is an information-reach limitation. It should not be mislabeled as oversquashing: even unlimited message width cannot transmit an unobserved boundary change in too few local rounds. In contrast, compressing the count-value profile to one fixed price is a representation restriction, as the earlier sign-reversal example shows.

### Approximation errors and depth

The exact count update is a shared max-plus map, nonexpansive in projective distance. Suppose a learned update has projective error at most $`\varepsilon_t`$ relative to the exact update **at the approximate input actually visited at step t**, with the same block features. With exact finite initialization:

```math
d_{\mathrm H}(\widehat m_K,m_K)
\le\sum_{t=1}^{K}\varepsilon_t.
```

This follows by adding and subtracting the exact update at the approximate input, using the triangle inequality and nonexpansion. Accuracy only on the exact-message training trajectory would not justify this bound. A fixed boundary represented by a one-hot message with negative infinities must first pass through an exact finite factor; the finite-vector distance is not applied to undefined infinity differences.

If root block tables are exact and the local boundary condition z is fixed, the root advantage is separately 1-Lipschitz in each arm's projective message distance. Thus:

```math
|\widehat D_z-D_{\mathrm{full}}|
\le W_K+
\sum_{t\in\mathrm{left}}\varepsilon_t+
\sum_{t\in\mathrm{right}}\varepsilon_t.
```

Here the boundary term is $`W_K`$, not $`W_K/2`$: an arbitrary boundary-conditioned value is an endpoint or interior point of the envelope, rather than its midpoint. A model approximating the midpoint directly needs a separate midpoint-error argument. Nonzero initialization error and approximate root tables require additional terms.

Finite maxima can be represented using the identity $`\max(a,b)=\mathrm{ReLU}(a-b)+b`$. With fixed penalty parameters, or with the finite cost table supplied as input, the exact fixed-q update is therefore expressible by a finite shared piecewise-linear network. This is an expressibility result; it does not prove training will recover the update or generalize to other resource structures.

Together these statements separate three issues: sufficient message content, reach of the computation, and accuracy of the update. More layers may reduce boundary uncertainty while exposing additional approximation errors. The present study proves this mechanism and tests the exact algorithms; it does not report a trained GNN performance gain.

## 7. Turn local evidence into a complete schedule

Root estimates alone do not establish scheduling quality. Maintain a nonempty allowed-option set for every user. Process blocks and users in a fixed order, testing LR, L, then R against exclusion. Every accepted or rejected choice is carried into every later block table.

At each step t, compute a local interval $`[L_t,U_t]`$ for the advantage conditioned on all previous decisions. Unknown exterior restrictions can make some boundary counts unattainable; enumerating all counts is still a valid relaxation. Every internal branch remains feasible for every external count because penalties are finite and its allowed options are nonempty.

If the interval has a strict sign, choose the corresponding better branch. Otherwise expand the observed radius through $`0,1,2,4,\ldots`$ until it is decisive or the full chain is visible. At the full chain the conditional value is exact; either tied branch preserves an optimal completion. Repeating yields a global optimum in real arithmetic.

For a capped-radius version, choose by the interval midpoint. The branch's loss is bounded more tightly than by half-width alone:

```math
e_t=
\begin{cases}
\max(0,-L_t),&\text{if the action is selected},\\
\max(0,U_t),&\text{if it is excluded}.
\end{cases}
```

Midpoint selection chooses the smaller of these two bounds. As the conditioned optimal values telescope:

```math
F^\star-F(x^{\mathrm{final}})
\le\sum_t e_t.
```

This is a deterministic, instance-specific complete-schedule certificate. It does not reuse an unconditioned iid expectation after adaptive decisions have changed the residual problem.

The [implementation](../rrmbg/local_scheduler.py) includes a separate full-chain DP with traceback, reward greedy, and full-objective marginal greedy on the same model. The adaptive certificate algorithm has worst-case time $`O(B^2 q^4)`$, whereas the full-information DP takes $`O(Bq^3)`$, including block tables. Repeated local inference provides interpretable information certificates; it is not proposed as a faster centralized chain solver.

Numerical code uses ordinary floating point with tolerance $`10^{-10}`$, without outward rounding. Mathematical certificates refer to real arithmetic. The experiment independently checks objectives, exact references and every final loss bound within the stated tolerance.

## 8. Research position and scope

| Foundation | Relation to this study |
|---|---|
| [Gamarnik, Goldberg and Weber, Correlation Decay in Random Decision Networks, MOR 2014](https://pubsonline.informs.org/doi/10.1287/moor.2013.0609) | Conditional optimal-value bonuses, local cavity reasoning and correlation-decay algorithms predate this work |
| [Merlet, Memory Loss Property for Products of Random Matrices in the Max-Plus Algebra, MOR 2010](https://pubsonline.informs.org/doi/10.1287/moor.1090.0434) | Rank-one products and memory loss supply a direct mathematical foundation |
| [Mathys et al., LRIM, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/47a2d4257a8cdd04d17ecbafdbb187b9-Abstract-Conference.html) | Uses locally indistinguishable inputs to establish limitations of local graph prediction; its target is long-range Ising energy, whereas ours is a reoptimized conditional value in a nearest-neighbor resource model |
| [Errica et al., Adaptive Message Passing, ICML 2025](https://proceedings.mlr.press/v267/errica25a.html) | Learned adaptive depth and message filtering are established directions; our stopping mechanism uses exact count-state envelopes |

Max-plus geometry, local indistinguishability, dynamic programming and the telescoping loss argument are mathematical foundations, not new general methods. The concrete result here is a coherent specialization: curvature quantifies the available coupling, an explicit robust two-block example defeats the earlier single-block criterion, a same-model family preserves boundary information, and the local uncertainty becomes a complete-schedule loss certificate.

The problem is deliberately restricted to private users on a chain, finite anonymous load costs and fixed-size count states. Cross-block user identities, heterogeneous interference and general loopy resource graphs require a different separator analysis. No network deployment, GPU speedup, trained-neural advantage or general-CGWS locality theorem is claimed. The completed study answers the opening question within this controlled family and identifies exactly which assumptions support that answer.
