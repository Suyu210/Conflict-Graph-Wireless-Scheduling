# What must a resource message retain?

[Path foundation](08_locality_and_message_passing.md) · [Recorded results](../reports/resource_chain/README.md) · [Reproduction](../experiments/README.md#resource-count-messages)

Study date: 2026-10-07. This stage adds shared resources, multi-resource actions and aggregate load costs to a chain with an exact reference. It establishes a sufficient count state, a counterexample to a fixed marginal price, and an explicit sufficient condition for local decisions to become independent of distant blocks.

The central hypothesis is that **a useful learned resource message should approximate a conditional value function over occupancy, while its required range depends on whether intervening resource blocks erase boundary dependence**. The mathematics below establishes parts of this statement in a restricted model. Learning the message and extending it to general CGWS graphs remain open.

## 1. A chain of resource blocks

There are B blocks and B+1 resources, indexed from zero. Each block has q private users. A user chooses off, L, R or LR, occupying neither resource, the left resource, the right resource, or both adjacent resources. Exactly one option is assigned per user, so at most one active transmission is selected. Every active action occupies a contiguous resource interval.

Let $`l_b`$ and $`r_b`$ count the actions in block b using its two resources. The shared resource load is:

```math
k_b=r_{b-1}+l_b,
\qquad r_{-1}=l_B=0.
```

For finite nonnegative parameters, the objective is:

```math
F(x)=\sum_{b,u}w_{b,u,x_{b,u}}-\sum_{b=0}^{B}\phi(k_b),
\qquad w_{b,u,\mathrm{off}}=0,
```
```math
\phi(k)=\eta\binom{k}{2}
+\lambda[\max(0,k-\tau)]^2.
```

The first penalty is a homogeneous pair cost per resource; the second is a convex aggregate cost above a threshold. Both boundary resources are charged, even at a physical chain endpoint.

This is a tractable specialization motivated by CGWS. Users are private to one block: actions of a user compete inside that block, but user identities do not connect distant blocks. There are no MU2 candidates, heterogeneous correlation costs, or hard resource capacities. In particular, the homogeneous pair term is not identical to the full project's pair model.

For an active root action i, define its conditional advantage:

```math
D_i=V_i^+-V_i^-,
\qquad
V_i^+=\max_{x:x_i=1}F(x),
\qquad
V_i^-=\max_{x:x_i=0}F(x).
```

Forbidding an action leaves the same user's other options available. All branches remain feasible because off is available and penalties are finite.

## 2. Counts are sufficient under these assumptions

Define $`A_b(l,r)`$ as the maximum reward inside block b with the indicated loads. A user-by-user dynamic program computes this table without enumerating all assignments.

The prefix message contains $`q+1`$ conditional values:

```math
m_b(r)=\max_{a,l}
\{m_{b-1}(a)+A_b(l,r)-\phi(a+l)\}.
```

Initialize $`m_{-1}(0)=0`$ and all other initial entries to negative infinity. The full optimum is:

```math
V=\max_r\{m_{B-1}(r)-\phi(r)\}.
```

Every interblock interaction depends only on the shared count. Thus two prefix assignments with the same outgoing count differ only in their accumulated objective, and retaining the best one loses no possible continuation. This proves sufficiency by induction. Applying the same recurrence with the root forced and forbidden gives $`D_i`$.

Counts are sufficient here, not universally. Heterogeneous pair costs may distinguish users with equal loads; a user appearing in several blocks introduces identity-dependent feasibility. Either change can require a larger separator state. The $`q+1`$ representation is not claimed to be a minimal-dimensional encoding.

The [implementation](../rrmbg/resource_chain.py) builds block tables in $`O(Bq^3)`$ time and $`O(Bq^2)`$ storage. A single prefix pass can eliminate a and then l in $`O(Bq^2)`$ time after those tables are available. The implemented boundary routine propagates every left boundary count together, taking $`O(Bq^3)`$ time and $`O(q^3)`$ temporary storage; total stored tables still cost $`O(Bq^2)`$. A radius-K envelope therefore costs $`O((2K+1)q^3)`$. Testing all blocks for the sufficient separator condition below costs $`O(Bq^4)`$.

For fixed $`q=2`$ these costs are linear in chain length. The code runs NumPy on a CPU. Max reductions and independent instances can be batched, but propagation along one chain is sequential and the arrays here are small. No GPU performance or hardware speedup is measured.

These are standard separator dynamic programs. Adding or subtracting a constant from a message preserves decisions, but offsets must be retained when comparing independently computed forced and forbidden optima.

## 3. A fixed marginal price can reverse a decision

Take two blocks, two users per block, $`\eta=0`$, $`\lambda=0.2`$ and $`\tau=2`$. In the left block, the only positive rewards are 0.30 and 0.25 for the users' R actions. In the right block, they are 0.90 and 0.40 for L. All other active rewards are zero.

The right continuation value, including the shared-resource penalty, depends on the left block's incoming load:

| Incoming count k | Exact $`M(k)`$ | First-marginal affine approximation |
|---:|---:|---:|
| 0 | 1.30 | 1.30 |
| 1 | 1.10 | 1.10 |
| 2 | 0.70 | 0.90 |

The affine approximation extends $`M(1)-M(0)=-0.20`$ as a fixed price. For the left block's second R action:

```math
V^+=1.35,\quad V^-=1.40,\quad D=-0.05,
```
```math
V_{\mathrm{aff}}^+=1.45,\quad
V_{\mathrm{aff}}^-=1.40,\quad
D_{\mathrm{aff}}=0.05.
```

The lost curvature changes the preferred decision. This refutes this particular fixed first-order price replacement. It does not prove that every scalar representation or every price-based algorithm must fail.

## 4. A local envelope without assuming decay

Observe a contiguous window W containing the root. At each cut, the neighboring block contributes a count in $`\{0,\ldots,q\}`$. At a known physical endpoint its count is zero. Let $`z=(a,b)`$ collect the two boundary counts, and let $`V_W^+(z)`$ and $`V_W^-(z)`$ be the exact window optima, including boundary resource penalties.

Define:

```math
D_W(z)=V_W^+(z)-V_W^-(z),
\qquad
L_W=\min_z D_W(z),
\qquad
U_W=\max_z D_W(z).
```

**Envelope.** For every admissible exterior, the full-chain advantage lies in $`[L_W,U_W]`$.

To prove this, let $`C(z)`$ be the optimal exterior contribution conditional on z, excluding penalties already charged inside W. It is the same function in both root branches. Pointwise:

```math
V_W^-(z)+L_W
\le V_W^+(z)
\le V_W^-(z)+U_W.
```

Add $`C(z)`$ and maximize. Since the full branch optima equal the maxima of $`C(z)+V_W^+(z)`$ and $`C(z)+V_W^-(z)`$, subtraction gives the result. Their maximizing boundary states need not agree.

The same argument shows that envelopes are nested as the observed window grows. With width $`W_K`$ and midpoint $`\mu_K`$:

```math
W_K=U_K-L_K,\qquad
\mu_K=\frac{L_K+U_K}{2},\qquad
|D_i-\mu_K|\le\frac{W_K}{2}.
```

A strictly positive or negative envelope certifies the preferred root branch. Containing zero is inconclusive. This is a valid envelope based on exact conditional values, not necessarily the tight attainable range over all admissible exteriors.

The implementation uses floating-point arithmetic with tolerance $`10^{-10}`$ and no outward rounding. The proof is in real arithmetic; the recorded checks are numerical checks of that statement.

## 5. A resource block that removes exterior dependence

Fix block j. For its state $`s=(l,r)`$, define the value with neighboring contributions a,b:

```math
H_s(a,b)=A_j(l,r)-\phi(a+l)-\phi(r+b).
```

Suppose the same state $`s^*`$ strictly maximizes H for every a,b in $`\{0,\ldots,q\}`$. Then every global optimum uses that state: fix all outside assignments and replace any inferior block assignment while leaving the private-user constraints intact.

Fixing both loads separates the problems on the two sides. For a root strictly outside this block, the opposite-side optimum contributes the same additive term to both root branches and cancels. One such block on each side of the root therefore makes its local envelope have zero width.

A finite test is:

```math
\gamma_s=
\min_{a,b}
\left[H_s(a,b)-\max_{t\ne s}H_t(a,b)\right].
```

Any $`\gamma_s`$ strictly greater than zero certifies a separator. The optimal internal assignment need not be unique if its load state is fixed. This sufficient test can miss other mechanisms of cancellation, including patterns spanning several blocks.

It also does not say that the entire outgoing message immediately after that block is constant across exteriors. Entries conditioned on loads that are globally suboptimal may still depend on the boundary. The statement needed here is cancellation in the root's conditional advantage.

## 6. An explicit probability and expected-width bound

Now restrict to $`q=2`$, $`\tau=2`$, and independent $`\mathrm{Uniform}[0,1]`$ active rewards. Set:

```math
c=\phi(3)-\phi(2)=2\eta+\lambda.
```

Assume c is less than one. Choose thresholds:

```math
0\lt \ell\lt h\lt1,
\qquad h-\ell\gt c.
```

Consider a block where user 0's L reward and user 1's R reward are at least h, while all four other active rewards are at most $`\ell`$. The preferred assignment has load state $`(1,1)`$.

Any alternative changes d users and loses at least $`d(h-\ell)`$ reward. Remove those users' preferred actions first. Each removal saves at most c in penalty, because the affected resource initially has load at most three. Adding replacement actions cannot reduce the nondecreasing penalty. Hence the preferred assignment wins by at least:

```math
d(h-\ell-c)\gt0.
```

It is therefore a strict separator for every neighboring load. Reversing the users' L/R roles gives a disjoint event. Their combined probability is:

```math
p=2(1-h)^2\ell^4\gt0.
```

This is a lower bound on separator probability, not its exact value. The recorded study uses $`\ell=0.6(1-c)`$ and $`h=c+0.7(1-c)`$; these choices supply positive slack rather than optimize the bound.

For any active root with reward $`w_i`$ in $`[0,1]`$, removing it from a forced optimum cannot increase penalties, so $`D_i`$ is at most $`w_i`$. Conversely, start from a forbidden optimum, remove that user's current action at a reward loss at most one, and insert the root. It occupies at most two resources; each added load costs at most:

```math
d_{\max}=\phi(4)-\phi(3)=3\eta+3\lambda.
```

Thus every conditional advantage satisfies:

```math
w_i-1-2d_{\max}\le D_i\le w_i,
\qquad W_K\le B_0=1+6\eta+6\lambda.
```

If K observed nonroot blocks on each side contain at least one separator event per side, the width is zero. Independence of block rewards and a union bound give:

```math
\mathbb E[W_K]
\le B_0\min\{1,2(1-p)^K\},
\qquad
\mathbb E[|D_i-\mu_K|]
\le \frac{B_0}{2}\min\{1,2(1-p)^K\}.
```

This is a length-independent conditional localization theorem for the specified chain family. It does not assume random exterior messages. The root must be active, and the envelope argument requires feasible forced and forbidden branches. An off-option root or infinite hard-capacity penalties need separate treatment.

The sufficient event is conservative. At $`\eta=0.18`$ and $`\lambda=0.35`$ it gives p about 0.00001388, so the bound provides no useful decay over the measured radii 0 through 6. Empirical cancellation is much faster. When c is at least one, this construction no longer applies; that does not imply locality fails. The near-equal reward family in the experiment is also outside this theorem.

## 7. Relation to earlier work

| Source | Established mechanism | Use and boundary here |
|---|---|---|
| [Aji and McEliece, The Generalized Distributive Law, 2000](https://authors.library.caltech.edu/records/sw1pm-bwj40) | Exact local computation over separator states | The count-state DP is an instance of standard exact inference |
| [Tarlow, Givoni and Zemel, HOP-MAP, AISTATS 2010](https://proceedings.mlr.press/v9/tarlow10a.html) | Efficient messages for cardinality potentials | Count-based aggregate penalties and their messages are established ideas; its factor-level complexity is not our whole-chain complexity |
| [Tarlow et al., Fast Exact Inference for Recursive Cardinality Models, UAI 2012](https://arxiv.org/abs/1210.4899) | Auxiliary counts and recursive structured inference | Supports retaining count states; sum-product FFT bounds do not automatically transfer to max-plus |
| [Merlet, Memory Loss Property for Products of Random Matrices in the Max-Plus Algebra, 2010](https://pubsonline.informs.org/doi/10.1287/moor.1090.0434); [preprint](https://arxiv.org/abs/math/0405452) | Finite products that remove normalized boundary dependence | A mathematical predecessor of the reset mechanism; continuous weights alone do not verify genericity for our structured transfer matrices |
| [Gamarnik, Goldberg and Weber, Correlation Decay in Random Decision Networks, 2014](https://pubsonline.informs.org/doi/10.1287/moor.2013.0609) | Conditional optimal-value bonuses, cavity expansion and correlation decay | The closest conceptual foundation for the locality question |

This stage derives a model-specific separator event, explicit constants and a reproducible representation test using these established tools. No claim is made that the general mechanisms are new or that the particular sufficient condition has no prior analogue.

## 8. The next question for structured learning

The controlled experiment identifies two distinct tasks: preserve the nonlinear count-value profile, and decide how far information must travel. A learned update could output a normalized vector over counts, compare it with exact messages, and allocate more rounds where a valid envelope remains wide.

The [subsequent study](10_local_reasoning_and_global_coordination.md) now establishes multi-block reset events, a same-model nonlocal family, and complete-schedule certificates. Enlarging the separator state when user identities or heterogeneous costs cross a boundary remains open. A GNN comparison should use the same observed information and distinguish approximation error, finite-radius uncertainty and complete-schedule regret. No learned solver or general-CGWS decay guarantee has yet been established.
