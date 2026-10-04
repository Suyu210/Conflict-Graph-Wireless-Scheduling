# Finite mathematical checks

[Formulation](../docs/02_formulation.md) · [Methods](../docs/03_methods.md) · [Information-error analysis](../docs/06_extensions_and_research_directions.md#a-conditional-bound-for-omitted-soft-information) · [Results](README.md)

The public verification script was run successfully on 2026-10-04 UTC with Python 3.14.3 and NumPy 2.5.3; a separate run with NumPy 2.4.4 also passed. These are new, reproducible finite checks of the documented examples and proof premises. They do not claim to reproduce an unavailable earlier temporary verification script. General guarantees rest on the accompanying arguments, not on the number of examples checked.

Run from the repository root:

```console
python experiments/verify_mathematical_examples.py
```

The [script](../experiments/verify_mathematical_examples.py) also accepts an absolute path from another working directory. It reads only the public package, writes no files, and prints full results as JSON. Failed checks raise a descriptive error and exit unsuccessfully. The invocation recorded here used a working directory outside the repository to check path independence.

| Check | Cases examined | Result |
|---|---:|---|
| Actual public solvers on the two star examples | 2 instances | WDR improves one instance and loses the other |
| Hard Weight Greedy bound against a separate resource optimum | 12 toy instances | All satisfy the instance-specific $1/b$ bound |
| Diminishing marginal returns on a six-action score | 1,458 comparisons | All pass; 1,082 are strict |
| Uniform objective error under pair-cost approximation | 64 subsets | All satisfy the stated $\varepsilon$ bound |
| Transfer from approximate to true objective | 27 feasible outputs with known $\delta$ | All satisfy $2\varepsilon+\delta$ |
| A forbidden triple with every pair feasible | All 8 simple graphs on 3 vertices | No such graph has the required independent-set family |

## Two star examples call the current implementation

The actions are the four intervals in [Methods](../docs/03_methods.md#a-concrete-success-and-a-counterexample): A uses $[0,6)$ and B, C, D use $[0,2)$, $[2,4)$, $[4,6)$. All four use different users in the same slot. The public graph builder produces exactly the three edges A–B, A–C, A–D. The script invokes the public Weight Greedy, Mask Matrix, WDR, and Exact MWIS solvers; it checks feasibility independently through typed user/PRB resource sets.

| Rewards (A, B, C, D) | Weight Greedy | Mask Matrix | WDR | Exact / separate resource optimum |
|---|---:|---:|---:|---:|
| (9, 5, 5, 5) | 9 | 9 | 15 | 15 |
| (9, 5, 1, 1) | 9 | 9 | 7 | 9 |

WDR selects B, C, D in that order in both examples. The second example rules out a claim that WDR always improves on reward ordering. Neither example establishes a general WDR approximation guarantee.

The graph also distinguishes three terms. The singleton $\{B\}$ is **independent** but not maximal, since C can be added. The singleton $\{A\}$ is **maximal**: no action can be added, although the maximum cardinality is three. The set $\{B,C,D\}$ is a **maximum-cardinality independent set**. In the second reward assignment, $\{A\}$ is instead the maximum-weight independent set. Exhaustive enumeration finds nine independent subsets, exactly two maximal subsets, and no augmentation of $\{A\}$ by an element of $\{B,C,D\}$; this is also the stated failure of matroid augmentation.

## Twelve hard instances check the resource-set bound

The generator uses the `toy` preset's five users and twelve PRBs, with seeds 0, 1, 2 and slots 0–3 from each seed. Each seed initializes one user state and then generates its four slots sequentially, with no candidate reuse. All other toy parameters remain at their public defaults. These explicit settings define this check independently of the main benchmark's toy run.

For each instance, the script runs public Weight Greedy and verifies its selection against disjoint typed resource sets. A separate dynamic program enumerates include/skip decisions while tracking occupied user/PRB resources. It uses neither graph adjacency nor the exact solver's weight-bound pruning. Public Exact MWIS is additionally checked against this reference. Floating-point comparisons use absolute tolerance $10^{-9}$ and relative tolerance $10^{-10}$ where equality is expected.

| Seed | Slot | Candidates | $b=\max_i\lvert Q_i\rvert$ | Greedy reward | Optimum | Greedy / optimum | $1/b$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 21 | 5 | 15.353513 | 15.353513 | 1.000000 | 0.20 |
| 0 | 1 | 21 | 5 | 12.582922 | 13.059690 | 0.963493 | 0.20 |
| 0 | 2 | 21 | 5 | 14.070881 | 15.353513 | 0.916460 | 0.20 |
| 0 | 3 | 21 | 5 | 12.259153 | 15.253750 | 0.803681 | 0.20 |
| 1 | 0 | 21 | 5 | 14.353612 | 16.398421 | 0.875304 | 0.20 |
| 1 | 1 | 21 | 5 | 18.164367 | 18.164367 | 1.000000 | 0.20 |
| 1 | 2 | 21 | 5 | 13.344374 | 13.808687 | 0.966375 | 0.20 |
| 1 | 3 | 21 | 5 | 15.836679 | 17.161133 | 0.922822 | 0.20 |
| 2 | 0 | 20 | 4 | 9.635826 | 12.441624 | 0.774483 | 0.25 |
| 2 | 1 | 20 | 5 | 11.850198 | 13.082395 | 0.905813 | 0.20 |
| 2 | 2 | 20 | 5 | 14.453739 | 14.453739 | 1.000000 | 0.20 |
| 2 | 3 | 20 | 5 | 10.545793 | 11.909257 | 0.885512 | 0.20 |

All twelve pass; the smallest observed ratio is approximately 0.774483. This is a finite observation, not a stronger worst-case bound. The proof requires nonnegative rewards, nonempty resource sets, strict resource exclusion, and the additive objective. It does not transfer to WDR or a penalized relaxed objective.

## A six-action rational fixture checks diminishing returns

The following constructed fixture instantiates the score's mathematical form. Its costs are deliberately transparent rational numbers; they are not fitted interference measurements or samples from the channel generator. No public evaluator or marginal-gain implementation is used. Scores of all 64 subsets are calculated directly from their reward, unordered selected pairs, and per-PRB occupancy counts using exact `Fraction` arithmetic.

| Action index | Half-open interval | Reward |
|---:|---|---:|
| 0 | $[0,3)$ | $9/10$ |
| 1 | $[0,2)$ | $13/10$ |
| 2 | $[1,3)$ | $1/10$ |
| 3 | $[0,1)$ | $17/10$ |
| 4 | $[2,4)$ | $4/10$ |
| 5 | $[1,4)$ | $21/10$ |

The aggregate penalty has coefficient $7/20$ and threshold two. The three hard edges are $(0,1)$, $(2,3)$, and $(4,5)$. Their pair costs are zero. For all other $i<j$, use

$$
C_{ij}=\frac{|I_i\cap I_j|\,[1+((i+j)\bmod 5)]}{20}.
$$

The full-power-set submodularity check includes every $S\subseteq T$ and every $i\notin T$. For each chosen $i$, each other action can belong to S, to $T\setminus S$, or to neither. Hence there are exactly $6\times3^5=1,458$ comparisons, including $S=T$. All pass; 1,082 have strictly decreasing marginal value.

Monotonicity fails even along feasible sets: adding action 2 to $\{0,5\}$ has marginal value $-6/5$. Both $\{0,5\}$ and $\{0,2,5\}$ satisfy the fixture's hard constraints. The observed diminishing returns therefore do not mean that accepting every hard-feasible action improves the score.

## Information error and a known approximate-solver error

Keep the fixture's rewards, aggregate penalty, and hard edges fixed. For each positive pair cost whose indices have even sum, set $\widetilde C_{ij}=C_{ij}+1/20$; set all other approximate costs to zero. This approximation includes both omitted and overestimated costs, allowing the general absolute-error argument to be checked without assuming one-sided omission.

The sum of absolute pair-cost differences is $\varepsilon=21/20$. The largest observed $|F(S)-\widetilde F(S)|$ over **all 64 subsets** is $13/20$, so the uniform bound holds. The bound is checked directly for every subset, rather than inferred from a single selected schedule.

The three disjoint hard edges give exactly $3^3=27$ feasible subsets. Exhaustive enumeration gives:

| Quantity | Exact value |
|---|---:|
| True optimum, attained at $\{1,3,5\}$ | $19/4$ |
| Approximate optimum, attained at $\{0,3,5\}$ | $47/10$ |
| True-objective regret of that approximate optimizer | $7/20$ |
| $2\varepsilon$ when $\delta=0$ | $21/10$ |

The approximate optimizer satisfies $7/20\le21/10$. In addition, for each of the 27 feasible outputs the script obtains the exact certificate $\delta=\max_{S\in\mathcal I}\widetilde F(S)-\widetilde F(\widehat S)$ and checks the true regret against $2\varepsilon+\delta$. For example, the empty output has $\delta=47/10$ and true regret $19/4\le34/5$. All 27 checks pass.

These certificates come from exhaustive evaluation of this small constructed problem. They do not supply an error certificate for the implemented distributed WDR heuristic. In particular, omitting hard conflicts can invalidate the common-feasible-family premise altogether.

## A genuinely three-way exclusion needs more than pair edges

On the same three action vertices, suppose all singletons and pairs are feasible but the full triple is forbidden. Every possible hard edge would forbid a required feasible pair. The only graph that permits all three pairs is therefore the empty graph, which also permits the triple. The script independently enumerates all eight simple graphs on three vertices and checks that none has exactly the seven proper subsets as its independent-set family.

The constraint $x_0+x_1+x_2\le2$ expresses this forbidden triple directly. It is a proposed higher-order hard constraint, distinct from the current aggregate **penalty**, which changes a triple's score while leaving it feasible under the hard rules. The impossibility statement concerns ordinary pairwise hard edges on the original three vertices; it does not rule out richer formulations with auxiliary variables.
