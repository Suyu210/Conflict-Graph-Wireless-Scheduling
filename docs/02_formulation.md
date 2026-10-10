# 2. From candidate actions to combinatorial selection

[Problem](01_problem.md) · [Methods](03_methods.md) · [Evaluation](04_evaluation.md)

This document defines the single-cell objective implemented by [graph.py](../rrmbg/graph.py) and [metrics.py](../rrmbg/metrics.py). The optional multi-cell extension has a separate evaluation function and is discussed in [Methods](03_methods.md#optional-multi-cell-extension).

## From resources to a selection problem

```mermaid
flowchart TD
    A["Limited users and frequency resources"] --> B["Enumerate complete SU and MU2 actions"]
    C["Synthetic rates, priorities and correlations"] --> B
    B --> D["Which actions may coexist?"]
    B --> E["What is each action worth?"]
    D --> F["Strict exclusion: resource sets or conflict graph"]
    D --> G["Relaxed overlap: user conflicts and penalties"]
    E --> H["Candidate rewards"]
    F --> I["Weighted set packing / hard MWIS"]
    G --> J["Penalized selection under hard user constraints"]
    H --> I
    H --> J
    I --> K["Choose an interpretable heuristic"]
    J --> K
    K --> L["Check feasibility, objective and computation cost"]
```

The graph represents interactions between alternative actions, rather than physical network links. Changing the overlap rule changes both the feasible set and the objective, so each experiment specifies its condition.

## Candidates and decision variables

Fix one slot $`t`$. Let $`V=\{1,\ldots,n\}`$ index its candidate actions, $`\mathcal U`$ its users, and $`\mathcal R=\{0,\ldots,L-1\}`$ its PRBs. Write candidate $`i`$ as

```math
a_i=(t,\mathcal U_i,c_i,s_i,\ell_i,w_i,\mathbf r_i),
\qquad I_i=\{s_i,\ldots,s_i+\ell_i-1\}.
```

Here $`\mathcal U_i\subseteq\mathcal U`$ is a group of one or two users; $`c_i`$ is the action type; $`s_i`$ and $`\ell_i`$ define the half-open interval $`[s_i,s_i+\ell_i)`$; $`w_i`$ is the scheduling reward; and $`\mathbf r_i`$ stores one rate proxy per participating user. Adjacent intervals such as $`[0,2)`$ and $`[2,4)`$ do not overlap.

The binary variable $`x_i`$ is one when action $`i`$ is selected. Equivalently, the selected set is $`S=\{i:x_i=1\}`$. The source object is [`Candidate`](../rrmbg/synthetic.py).

## Synthetic information and rewards

For each user $`u`$, a Gaussian vector is normalized to obtain $`h_u\in\mathbb R^d`$ with unit norm. The default is $`d=4`$. The correlation surrogate is

```math
\rho_{uv}=|h_u^\top h_v|.
```

Independently, $`z_u`$ is lognormal with log-mean $`0`$ and log-standard-deviation $`0.55`$, and $`b_u=\log_2(1+z_u)`$ is a base rate proxy. Priority $`q_u`$ is sampled uniformly from $`\{1,2,3\}`$. These variables are fixed within a seed. Their distributions and candidate-generation details are in [Data](../data/README.md).

The implementation uses the following rewards:

```math
\begin{aligned}
w_i^{\mathrm{PUCCH}}&=\alpha q_u,\\
w_i^{\mathrm{SU}}&=b_u\ell_i f_u,
&f_u&=\frac{1}{0.8+0.2q_u},\\
w_i^{\mathrm{MU2}}&=(b_u+b_v)\ell_i(1-\lambda_{\rho}\rho_{uv}).
\end{aligned}
```

Defaults are $`\alpha=1`$ and $`\lambda_{\rho}=0.5`$. MU2 pairs pass a correlation filter $`\rho_{uv}\le0.5`$ and a partner shortlist. The SU priority factor is not applied to MU2 rewards. The variable named `fairness_factor` in the generator is a fixed priority-based factor, without a moving throughput history or proportional-fair update.

The stored data rates remain $`b_u\ell_i`$ for each participating user. They are not reduced by the MU2 correlation discount or the later overlap penalties; PUCCH stores zero rate. Consequently, summed rate, reward, and penalized objective are different quantities. None is measured delivered throughput.

## Strict exclusion: weighted set packing and MWIS

Give each candidate a set of typed resources:

```math
Q_i=\{(\mathrm{user},u):u\in\mathcal U_i\}
\cup\{(\mathrm{PRB},r):r\in I_i\}.
```

The tags distinguish user $`1`$ from PRB $`1`$. In `hard_binary`, two actions in the same slot conflict exactly when $`Q_i\cap Q_j\ne\varnothing`$. Define the symmetric, zero-diagonal adjacency matrix $`H`$ by this relation. The optimization problem is

```math
\max_{x\in\{0,1\}^n} w^\top x
\quad\text{subject to}\quad
x_i+x_j\le1\quad\text{whenever }H_{ij}=1.
```

This is maximum-weight independent set (MWIS) on the candidate conflict graph. Equivalently, it is weighted set packing on the sets $`Q_i`$. An MU2 candidate uses each of its two user identities once and occupies its PRB interval as one joint action; its internal sharing does not create a self-conflict.

An **independent** set contains no conflict edge; a **maximal** independent set admits no additional compatible vertex; a **maximum-weight** independent set achieves the largest total reward. The first two properties do not imply the third. [NetworkX's definition](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.mis.maximal_independent_set.html) gives the standard maximality distinction; this project implements its own solvers.

### Why resource matrices describe the same binary problem

Define candidate-user incidence $`U_{iu}=\mathbf1[u\in\mathcal U_i]`$ and candidate-PRB incidence $`R_{ir}=\mathbf1[r\in I_i]`$. Strict feasibility can also be written

```math
U^\top x\le\mathbf1,\qquad R^\top x\le\mathbf1.
```

For $`i\ne j`$, viewing incidence entries as integers gives

```math
H_{ij}=\mathbf1[(UU^\top+RR^\top)_{ij}\gt 0].
```

**Binary equivalence.** If the resource inequalities hold, no two selected actions share a resource, so no hard edge has both endpoints selected. Conversely, if a resource inequality fails for binary $`x`$, at least two selected actions use that resource; those actions form a hard edge. Thus both descriptions have exactly the same binary feasible sets.

This does not imply equal continuous relaxations. Three candidates sharing one PRB require $`x_1+x_2+x_3\le1`$ in the resource formulation. Pairwise edge inequalities alone admit $`(1/2,1/2,1/2)`$. This example explains a representational distinction; the implementation does not solve LP relaxations.

## Relaxed overlap: separate hard constraints from costs

The implemented condition rules are:

| Condition | Hard incompatibility | Cost for PRB overlap |
|---|---|---|
| `hard_binary` | Shared user or shared PRB | None; overlap is forbidden |
| `soft_interference` | Shared user only | Pairwise penalty for two PUSCH actions with disjoint users |
| `higher_order` | Shared user only | Same pairwise penalty, plus aggregate PUSCH load penalty |

In the relaxed conditions, different-user PRB overlaps involving PUCCH are permitted and receive **zero pairwise penalty**. PUCCH also contributes nothing to the aggregate load penalty. This is the current synthetic simplification, not a claim about feasible control-channel reuse.

For two overlapping PUSCH actions with disjoint user groups, define

```math
C_{ij}=\lambda_s |I_i\cap I_j|\bar\rho_{ij},
\qquad
\bar\rho_{ij}=\frac{1}{|\mathcal U_i||\mathcal U_j|}
\sum_{u\in\mathcal U_i}\sum_{v\in\mathcal U_j}\rho_{uv}.
```

$`C`$ is symmetric with zero diagonal. Entries are zero for non-overlapping pairs, PUCCH-involving pairs, and shared-user pairs already treated as hard conflicts. The default pair coefficient is $`\lambda_s=0.18`$.

Let $`J_r`$ contain the PUSCH candidates covering PRB $`r`$, and let $`k_r(x)=\sum_{i\in J_r}x_i`$ count selected PUSCH **actions**, not users. The evaluator computes

```math
F(x)=w^\top x-\frac12x^\top Cx
-\lambda_h\sum_{r\in\mathcal R}[\max(0,k_r(x)-\tau)]^2,
```

subject to the condition's hard-edge inequalities. The factor $`1/2`$ prevents double-counting symmetric pair entries. The final term is active only in `higher_order`, with default $`\lambda_h=0.35`$ and $`\tau=2`$. Otherwise it is zero. An MU2 action contributes one to $`k_r`$, despite containing two users.

For example, three PUSCH actions sharing a PRB incur aggregate cost $`0.35`$ at threshold two; four incur $`1.40`$. A cost triggered by joint occupancy is different from forbidding every pair. The implementation evaluates that aggregate function directly; it does not construct a hypergraph solver.

More generally, a rule allowing every pair among three actions but forbidding their joint selection cannot be represented by ordinary conflict edges on those same three vertices: all three pair edges would have to be absent. A higher-order constraint or another representation is needed. The current aggregate cost is a soft scoring term, not such a hard hyperedge constraint.

These relaxed objectives are penalized set-selection problems. Calling them simply MWIS would omit the non-additive terms.

## A property of the score: diminishing marginal returns

The implemented score has diminishing marginal returns: the marginal value of an additional action can only stay the same or fall as the selected set grows. This follows directly from the nonnegative pair costs and the convex occupancy penalty.

Fix the candidate set and nonnegative penalty parameters. Write $`g(k)=[\max(0,k-\tau)]^2`$. For $`i\notin S`$, the change in score on adding $`i`$ is

```math
\Delta_i(S)=w_i-\sum_{j\in S}C_{ij}
-\lambda_h\sum_{r:i\in J_r}
\big[g(|S\cap J_r|+1)-g(|S\cap J_r|)\big].
```

If $`S\subseteq T`$ and $`i\notin T`$, the pairwise sum cannot decrease because $`C_{ij}\ge0`$. Each occupancy count also cannot decrease, and the convex function $`g`$ has nondecreasing unit increments. Hence

```math
\Delta_i(S)\ge\Delta_i(T).
```

This is the diminishing-returns definition of submodularity on the full candidate power set. Restricting the choices to hard-feasible sets is a separate constraint.

The function need not be monotone. For example, the formula assigns an additional aggregate cost of $`0.35`$ when a third PUSCH action uses a PRB at threshold two. If that action has reward $`0.1`$, the score decreases even before pairwise costs are counted.

The implemented WDR rule uses pressure among remaining candidates, rather than this marginal gain against the selected set. It also omits the aggregate term during selection. The separate [boundary-conditioned scheduler](11_boundary_conditioned_scheduling.md) uses these exact marginals in its control and local-search bounds. Submodularity alone does not establish a guarantee for current WDR. The [methods](03_methods.md) explain this distinction operationally.

The standard submodularity background is developed in Francis Bach's [Learning with Submodular Functions: A Convex Optimization Perspective](https://arxiv.org/abs/1111.6453). The argument above is written explicitly for this project's score. [Finite mathematical checks](../reports/mathematical_checks.md) illustrate it on every subset of a six-action example; the general conclusion comes from the derivation.
