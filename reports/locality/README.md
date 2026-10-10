# How far does a scheduling decision need to see?

Recorded on 2026-10-07. [Mathematical question and proofs](../../docs/08_locality_and_message_passing.md) · [Summary](summary.csv) · [All measurements](trials.csv) · [Run metadata](manifest.json)

The first locality experiment isolates one mechanism: on a weighted path, the optimal choice at a vertex depends on messages from both directions. Heterogeneous rewards can reset those messages and erase distant boundary information. Nearly equal rewards make this reset less effective.

The experiment evaluates exact dynamic-programming recurrences in floating point. It trains no GNN and measures no wireless throughput. Its purpose is to establish a reference problem before moving to CGWS's resource and interference factors.

![Boundary uncertainty, local decisions and path length](locality_decay.png)

## Design

- Graphs: finite paths of 65, 129, 257 and 513 vertices; one central root per path.
- Random weights: independent Uniform[0,1], Uniform[0.75,1], or Uniform[0.95,1].
- Sampling: 512 independent paths per random-weight family and length, generated from seed 20261007. Each family/length/trial receives its own deterministic SeedSequence.
- Control: one all-unit-weight path per length; repetitions would be identical.
- Observation radius: 0, 1, 2, 4, 8, 12, 16 and 24. Radii reuse the same path and are paired measurements.
- Unknown external messages are bounded by [0,1] for every family. In particular, the near-equal cases deliberately use the same conservative exterior-weight knowledge.
- The full path endpoints are outside every observed window in the main experiment. The interval does not shrink by revealing an endpoint.

There are **6,144 random paths and four deterministic controls**. Their eight repeated radii produce 49,184 measurement rows, summarized in 128 rows. These are not 49,184 independent graphs.

The exact root advantage is the best objective with the root selected minus the best objective with it excluded. The local predictor is the midpoint of the exact interval over all bounded-weight exterior completions. A strict interval sign certifies which root decision every optimum takes. This is a root-level certificate, not an optimality rate for a complete scheduling algorithm.

## Radius matters differently across reward distributions

For n=257:

| Weights | Radius K | Mean absolute prediction error | Mean interval width | Root sign certified |
|---|---:|---:|---:|---:|
| Uniform[0,1] | 4 | 0.096687 | 0.266493 | 78.91% |
| Uniform[0,1] | 8 | 0.017969 | 0.040624 | 97.66% |
| Uniform[0,1] | 16 | 0.000343 | 0.000843 | 99.80% |
| Uniform[0,1] | 24 | 0.000041 | 0.000081 | 100.00% |
| Uniform[0.75,1] | 24 | 0.202876 | 0.850134 | 20.51% |
| Uniform[0.95,1] | 24 | 0.737252 | 1.771588 | 0.00% |
| Equal weights | 24 | 1.000000 | 2.000000 | 0.00% |

The radius-8 result means **500 of 512** root decisions had an interval entirely on one side of zero. Its Wilson 95% Monte Carlo interval is approximately 95.95%–98.65%. The mean prediction error has standard error 0.001585. Intervals and standard errors describe sampling variation in these synthetic path families; no multiple-comparison significance claim is made.

Near-equal weights retain substantially more uncertainty at the same depth. The all-equal control retains the full interval [-1,1]. In these selected odd path lengths, the true central advantage is +1 and the local midpoint is zero. The separate completion experiment also realizes -1 with an indistinguishable local window.

For Uniform[0,1], the theory supplies an expected width bound of 2(5/6)^floor(K/3). At K=8 this is 1.388889, much larger than the observed mean width 0.040624. The proof captures a sufficient resetting event and is intentionally conservative. A curve below the bound is a consistency observation, not a statistical proof of the theorem or an estimated correlation length.

## Increasing length while holding the local model fixed

Uniform[0,1], K=8:

| Path length | Mean absolute error | Monte Carlo standard error | Root sign certified |
|---:|---:|---:|---:|
| 65 | 0.018477 | 0.001641 | 96.29% |
| 129 | 0.019543 | 0.001686 | 95.51% |
| 257 | 0.017969 | 0.001585 | 97.66% |
| 513 | 0.018761 | 0.001663 | 97.46% |

There is no obvious increase in error with path length in this sweep. The path theorem supplies the size-independent upper bound; four lengths alone would not establish it. Near-equal families have a different finite-length response and are retained in the full table. They do not inherit the uniform-weight result.

## A concrete obstruction to universal locality

[counterexamples.csv](counterexamples.csv) records eight pairs of finite unit-weight paths. For each K the paths share the same observed radius-K window, including the degrees of its visible endpoints. Changing only the length of the exterior tails changes the exact root advantage from +1 to -1.

Thus bounded degree and identical local observations do not suffice for a universally accurate local prediction. Reward heterogeneity and competition structure are substantive variables in the next study.

## Checks and reproduction

Run from the repository root:

```bash
python experiments/run_locality_study.py --out-dir outputs/locality
python experiments/run_locality_study.py --out-dir reports/locality --verify
python -m unittest discover -s tests -v
```

The first command produces a fresh run in ignored outputs. The second is read-only: it checks source fingerprints, regenerates every trial, and requires exact equality of all three CSV files. It verifies recorded evidence without replacing it. Reproduction was checked with Python 3.14.3 and NumPy 2.5.3; the manifest records the environment and configuration.

Validation on the recorded run:

- All 49,184 exact root advantages lie within their local intervals, using tolerance 1e-12.
- All strict sign certificates agree with the exact root advantage.
- Every interval nests inside the interval at the preceding observed radius.
- All 16 finite-completion rows give the stated counterexample.
- Nine new tests pass, including independent subset enumeration for every length 0–6 and weight assignment from {0,0.4,1}; all 29 repository tests pass.
- Existing core evidence, historical artifact and finite mathematical checks still pass.

The proofs are real-arithmetic results. The implementation does not use outward-rounded interval arithmetic. The numerical checks support implementation consistency at the stated tolerance.

## What this changes about the research plan

The pilot identifies both a workable localization mechanism and a controlled case with persistent distant dependence. The next model should preserve shared-resource identities and aggregate occupancy states so that their effect on boundary sensitivity can be isolated.

The next comparison is: tiny resource-factor instances with exact conditional-value labels, followed by a structured learned message rule. Priority goes to error versus message depth, the role of nearly balanced alternatives, and which boundary state is sufficient to preserve the objective. A full learned-scheduler benchmark comes after these quantities are defined and checked.
