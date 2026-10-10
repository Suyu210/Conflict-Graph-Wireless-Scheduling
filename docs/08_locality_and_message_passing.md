# Local opportunity costs and message depth

[Formulation](02_formulation.md) · [Pilot results](../reports/locality/README.md) · [Reproduction](../experiments/README.md#local-opportunity-cost-pilot)

Research started: 2026-10-07. The completed work on this page is a path-model foundation: exact recurrences, a conditional localization proof, a counterexample, and a reproducible experiment. A [second study](09_resource_counts_and_locality.md) now covers a restricted resource chain with aggregate load costs. Learning and the full CGWS resource-factor extension remain research questions.

## The research question

How much of a scheduling problem must a decision rule observe to estimate the value of accepting one action?

For a finite feasible set of binary schedules and the full objective F, define the conditional optimal-value difference:

```math
D_i^\star
=
\max_{\substack{x\in\mathcal X\\x_i=1}}F(x)
-
\max_{\substack{x\in\mathcal X\\x_i=0}}F(x).
```

Both branches are assumed feasible; a forced branch is handled directly. This difference allows every other action to be rearranged optimally. It therefore includes opportunity costs that an immediate marginal gain against a fixed selected set does not capture.

The working hypothesis is that, on identifiable families of resource-factor graphs, a shared rule observing a radius-K neighborhood can estimate this difference with an error that decays with K. The constants may depend on resource load, factor size, reward distribution and penalty strengths, while remaining independent of total candidate count:

```math
\mathbb E\!\left[
\left|g_K(\mathcal N_K(i))-D_i^\star\right|
\right]\le A e^{-K/\xi}.
```

Here the expectation is over the specified graph and weight distribution and a specified root-sampling rule. The neighborhood contains all observed features and factor identities. The conjecture concerns existence of a useful local rule; approximating that rule with a neural model introduces a separate learning error.

The general statement is not established for CGWS. A resource-factor graph would contain candidate variables, hard user/resource constraints, pairwise costs, and aggregate PRB-load factors. Path distance in the pilot counts candidate-to-candidate conflict edges; it is not automatically equal to the number of layers in a candidate-factor GNN.

## Prior work and the intended extension

The conditional difference above is closely related to the bonus used in Gamarnik, Goldberg and Weber's *Correlation Decay in Random Decision Networks*. That paper already develops Cavity Expansion and relates local approximation to correlation decay. The bonus definition, the general locality idea, and path dynamic programming are prior mathematical foundations.

| Source | Established idea | Role here |
|---|---|---|
| [Gamarnik, Goldberg and Weber, Mathematics of Operations Research, 2014](https://pubsonline.informs.org/doi/10.1287/moor.2013.0609); [author manuscript](https://www2.isye.gatech.edu/~dgoldberg9/ftp/Goldberg_Gamarnik_Weber_Correlation_Decay_Networks.pdf) | Conditional optimal-value bonuses, cavity recursions, and correlation decay under specified random-reward assumptions | Closest conceptual predecessor; the present hypothesis must be specialized beyond this framework |
| [Sanghavi, Shah and Willsky, Message Passing for Maximum Weight Independent Set, 2009](https://dspace.mit.edu/entities/publication/c2885038-0294-449b-9b13-1eff8d31be6b) | Max-product messages and their relation to LP relaxations | Exact tree messages and loopy inference must be distinguished |
| [He and Vitercik, ICML 2025](https://proceedings.mlr.press/v267/he25r.html) | Primal-dual algorithmic reasoning on bipartite graphs, enhanced by small-instance optimal supervision | A model for learning structured updates rather than assigning uninterpreted scores |
| [Garcia Camargo, Wang and Ribeiro, June 2026 preprint](https://arxiv.org/abs/2606.03794) | Cross-scale transfer under particular geometric-graph and filter assumptions | Motivation to test graph size separately from structural distribution; its line-graph model does not cover general CGWS candidate graphs |
| [Garcia Camargo et al., July 2026 preprint](https://arxiv.org/abs/2607.18480) | Dynamic dual states in long-horizon wireless scheduling | An example of meaningful state variables supplied to a GNN; not a proof of the present locality claim |
| [Canturk et al., ICML 2026](https://proceedings.mlr.press/v306/canturk26a.html) | Learning transfer informed by reductions between graph optimization problems | Motivation for shared computations across related formulations |

The proposed extension is to determine which features of CGWS's multi-resource and aggregate-cost structure permit useful local bounds, then use those bounds to allocate message depth. A new factor-graph representation alone would not establish novelty. The path arguments below are elementary derivations for this project, not a claim of new correlation-decay theory.

## 1. A model with an exact reference

Take a finite path with nonnegative vertex weights bounded by one. Adjacent vertices cannot both be selected. This is a special case of the hard additive model; the pilot has no soft or aggregate penalty.

Orient either arm toward a distinguished root. Let $`A_j`$ be the maximum independent-set weight on its first j vertices, starting from its outer endpoint. The usual two-state dynamic program gives:

```math
A_j=\max\{A_{j-1},w_j+A_{j-2}\},
\qquad A_{-1}=A_0=0.
```

Its incremental value is a one-dimensional message:

```math
m_j=A_j-A_{j-1}=\max\{0,w_j-m_{j-1}\},
\qquad m_0=0.
```

The message lies between zero and $`w_j`$. If the root is excluded, each arm contributes its unrestricted optimum. Including the root excludes each adjacent endpoint, costing exactly that arm's terminal incremental value. Thus:

```math
D_0^\star=w_0-m_{\mathrm L}-m_{\mathrm R}.
```

Two passes compute all messages and advantages in linear time. This exact special case supplies supervision and an oracle for later learned approximations.

## 2. A local interval and a stopping rule

Suppose the root and K vertices on each arm are observed, while the rest of the path is unknown. An exterior incoming message lies in $`[0,1]`$. Propagate that entire interval inward.

Since the update is continuous and nonincreasing, its exact interval image is:

```math
[\ell,u]\longmapsto
[\max\{0,w-u\},\max\{0,w-\ell\}].
```

Let the terminal intervals on the two arms be as below. Independence here means the two external path completions can be chosen separately; it is not a stochastic assumption.

```math
m_{\mathrm L}\in[\ell_{\mathrm L},u_{\mathrm L}],
\qquad
m_{\mathrm R}\in[\ell_{\mathrm R},u_{\mathrm R}],
```
```math
D_0^\star\in[L_K,U_K]
=
[w_0-u_{\mathrm L}-u_{\mathrm R},
 w_0-\ell_{\mathrm L}-\ell_{\mathrm R}].
```

Every incoming value in $`[0,1]`$ is attainable by a one-vertex exterior tail with that weight. Continuity of each update preserves the exact attainable interval. The result is therefore exact over all finite admissible extensions of the observed window.

Write $`W_K`$ for the interval width and $`\mu_K`$ for its midpoint. Pointwise, for every such extension:

```math
W_K=U_K-L_K,
\qquad
\mu_K=\frac{L_K+U_K}{2},
\qquad
|D_0^\star-\mu_K|\le\frac{W_K}{2}.
```

If $`L_K`$ is strictly positive, every optimum selects the root. If $`U_K`$ is strictly negative, every optimum excludes it. An interval containing zero is inconclusive; it need not indicate a poor midpoint estimate.

A practical rule is to increase K until the interval has a certified sign or a desired width. When an actual path endpoint becomes visible, its exterior message is exactly zero. The implementation uses floating-point arithmetic without outward rounding: the real-arithmetic interval is a mathematical certificate, while numerical checks use tolerance $`10^{-12}`$.

## 3. A reset mechanism and an expected bound

Consider three consecutive weights a, b, c in the direction of propagation. If b exceeds $`a+c`$, every incoming message is erased after the triple:

```math
m_a\le a,\qquad
m_b=b-m_a\gt c,\qquad
m_c=\max\{0,c-m_b\}=0.
```

The middle vertex also has a direct interpretation: replacing any selected subset of its two neighbors by this vertex strictly improves the objective. It must occur in every optimum. Once the outgoing message is zero, further known updates cannot reintroduce uncertainty about the distant boundary.

For three independent $`\mathrm{Uniform}[0,1]`$ variables, the reset probability is:

```math
\Pr(B\gt A+C)
=
\int_0^1\int_0^{1-a}(1-a-c)\,dc\,da
=
\frac16.
```

Partition each observed arm into $`q=\lfloor K/3\rfloor`$ disjoint triples. Their reset events are independent. If any triple resets, that arm's final interval has zero width; otherwise its width is at most one. Therefore:

```math
\mathbb E[W_K]\le
2\left(\frac56\right)^{\lfloor K/3\rfloor},
\qquad
\mathbb E[|D_0^\star-\mu_K|]\le
\left(\frac56\right)^{\lfloor K/3\rfloor}.
```

The assumptions are independent uniform nonroot weights inside the window, a finite path, bounded exterior weights and exact arithmetic. The exterior messages need not be random or independent of the window, because the underlying interval bound holds for every completion.

The bound is independent of total path length. It is conservative: three-vertex resets are sufficient for uncertainty to disappear, but they are not the only way. This expected bound must not be used as an individual-instance error certificate.

## 4. A finite counterexample

For unit weights, the update on $`[0,1]`$ is $`t\mapsto1-t`$. Any number of updates preserves the entire uncertainty interval.

For every radius K, attach unit-weight outer tails to the same observed window. Even and odd tail lengths generate incoming messages zero and one. By choosing the tail parities on both sides, the root advantage is respectively $`+1`$ or $`-1`$. Both finite paths have the same observed neighborhood, yet:

```math
[L_K,U_K]=[-1,1],\qquad W_K=2.
```

Any deterministic predictor using only that neighborhood has error at least one on one of these two completions. This rules out a universal finite-depth guarantee based only on bounded degree or sparsity. It also motivates studying reward heterogeneity and near-ties as parameters.

The experiment uses tails of lengths two and three beyond the observed window. Thus even the full degrees of visible boundary vertices agree. It never subtracts undefined infinite-path optimum values.

## 5. Connecting prediction error to a complete schedule

Suppose a sequential algorithm fixes one variable at a time, retaining a feasible completion. At step t, define $`V_t^+`$ and $`V_t^-`$ as the optimal values of the two branches conditioned on all previous decisions, and $`D_t`$ as their difference. Infeasible branches are eliminated directly.

Choose the positive branch when the predicted difference is nonnegative. If the chosen branch is inferior, its lost value is $`\lvert D_t\rvert`$, which is at most the prediction error because the signs disagree. Telescoping the branch losses gives:

```math
|\widehat D_t-D_t|\le\varepsilon_t
\text{ for every step}
\quad\Longrightarrow\quad
F^\star-F(x^{\mathrm{alg}})
\le\sum_t\varepsilon_t.
```

This is an elementary conditional statement, valid even for nonmonotone objectives. It concerns conditional optimal values, not greedy objective marginals.

Adaptive choices alter residual distributions. The static uniform-window expectation above cannot be inserted into this sequential bound without a further argument. A learned confidence score is also not a verified error bound. These are explicit tasks for the later algorithm study.

## Research route from this foundation

| Stage | Question and experiment | Evidence to produce |
|---|---|---|
| Path foundation, completed | Exact messages; uniform, near-equal and equal weights; independent variation of radius and length | Proof, finite counterexample, brute-force checks and recorded root-estimation results |
| Resource chain, initial study completed | Private users with competing actions, contiguous resource intervals, shared resources and aggregate load costs | [Count-state sufficiency, price counterexample, local envelopes, conditional reset proof and recorded comparisons](09_resource_counts_and_locality.md) |
| General resource factors, open | Let user identities cross blocks and add heterogeneous interference; vary overlap and penalty strengths separately | Determine the enlarged separator state and test which locality mechanisms survive |
| Structured learning | Learn a shared message update from small exact instances; compare with analytic messages and a GNN with the same input information | Error versus depth and size, ablations of resource identity and aggregate factors, and calibration against genuine bounds |
| Sequential scheduling, controlled chain study completed | Recompute on each conditioned residual problem and allocate extra depth to ambiguous choices | [Adaptive optimality, budgeted loss certificates and full-objective comparisons](../reports/adaptive_scheduling/README.md); general resource graphs remain open |

The path results establish a controlled mechanism and a boundary case. They do not yet establish a decay law for CGWS candidate graphs, a learned-solver advantage, or a new approximation guarantee.
