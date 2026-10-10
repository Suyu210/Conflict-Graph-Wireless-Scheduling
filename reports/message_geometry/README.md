# Boundary influence, joint forgetting and nonlocal decisions

[Theory and proofs](../../docs/10_local_reasoning_and_global_coordination.md) · [Reproduction program](../../experiments/run_message_geometry_study.py) · [Protocol and fingerprints](manifest.json)

Recorded on 2026-10-07. The study asks which structures remove distant influence, which preserve it, and whether total chain size explains the difference.

The main observation is that **multi-block value profiles explain much more local cancellation than the earlier fixed-block-state condition**. In the same model family, structured endpoint changes can also reverse a root's optimal choice without changing anything in its observed neighborhood. These average-case and worst-case results have different reward assumptions.

## Design and sample counts

The model has two private users per block, off/L/R/LR options, aggregate threshold two, and three penalty settings:

| Setting | eta | lambda |
|---|---:|---:|
| Pair | 0.18 | 0 |
| Mixed | 0.18 | 0.35 |
| Strong | 0.18 | 0.80 |

For each reward family, Uniform[0,1] or Uniform[0.95,1], generate 48 independent chains at each length 33, 129 and 513. The central root cycles through all six user/active-action identities, with eight trials per identity. All three penalties and radii 0, 1, 2, 4, 8, 12 reuse each chain's rewards. All windows stay away from physical endpoints.

This gives **288 independent weight arrays**, 864 parameterized instances and 5,184 window measurements. The six fixed root strata mean pooled Wilson intervals in the main summary are descriptive approximations, not calibrated simultaneous confidence bounds. The summaries and figure also retain pooled standard-deviation/sqrt(48) error bars. These are descriptive pooled standard errors, not a fixed-stratum inferential variance calculation; conclusions below are descriptive and paired across parameters.

A separate segment experiment uses 256 independent reward arrays for each family and segment length 1, 2, 4, 8. Sharing those arrays across the three penalties yields 6,144 segment records from 2,048 independent arrays. Within a fixed family/length/penalty cell, the reset proportion has an ordinary pointwise Wilson interval.

The deterministic nonlocal experiment contains nine radii, two endpoint choices and an unperturbed/shared-perturbation version, giving 36 records. It is not sampled from the iid families. Seed 20261009 and independent random streams are recorded in the manifest.

## Large instances can have short influence range

![Boundary influence across distributions, sizes and mechanisms](message_geometry.png)

For mixed penalties and 513 blocks, radius four gives a mean root-envelope width of 0.005893 under Uniform[0,1] rewards; 46/48 root envelopes are already zero within numerical tolerance and all 48 signs are certified. At radius eight, all 48 have zero root width and both arm profiles have zero diameter. Only 17 blocks of each 513-block chain are observed at that radius.

Under near-equal rewards at the same size and radius eight, mean width is 0.575281; no root envelope or pair of profiles has collapsed, and only 16/48 signs are certified. Even at radius twelve, mean width remains 0.445935.

Thus size alone does not distinguish these cases. The current count profiles depend on penalty curvature, reward competition and the sequence of resource blocks. These sample results do not establish a universal cutoff at eight blocks or claim that near-equal rewards can never localize at larger radii.

The earlier resource-chain pilot evaluated only user 0's LR option. This experiment balances both users and all three active options. Its lower near-equal sign-certification fraction concerns a different root population; it does not overturn the earlier finding that LR is often easy to exclude.

## Three levels of cancellation

For 129 blocks, broad rewards and mixed penalties:

| Radius | Certified sign | Zero root width | Both full profiles forget | Fixed single-block separator on both sides |
|---:|---:|---:|---:|---:|
| 2 | 48/48 | 25/48 | 9/48 | 0/48 |
| 8 | 48/48 | 48/48 | 48/48 | 2/48 |
| 12 | 48/48 | 48/48 | 48/48 | 3/48 |

A root can be decided before its value is exact. Its particular forced-versus-forbidden difference can also stop depending on the boundary before all root-state values do. Full profile forgetting is stronger and can occur without any block having a fixed optimal load state.

The [two-block witness](two_block_witness.json) isolates the last distinction. With eta=0.18 and lambda=0.8, each block has users with rewards (0.4,0.9,0.1) and (0.9,0.4,0.1). Each single-block profile diameter is exactly 0.44; their joint profile diameter is exactly zero. A fixed internal count wins with margin 0.28. Perturbing each reward by at most 0.03 preserves a positive joint margin and a positive diameter for each single block.

The exact matrices and their margins were independently checked using rational arithmetic; 128 sampled perturbations additionally passed the numerical implementation checks. The sampled perturbations are a check of the code, not the proof for every point in the box.

## How often do segments forget?

At strong penalties, no positive-reward block can satisfy the old fixed-state condition: its best state changes between light and heavy exterior loads. Nevertheless, random segments frequently have zero profile diameter:

| Segment length | Uniform[0,1] reset count | Fraction | Pointwise Wilson 95% interval | Uniform[0.95,1] count |
|---:|---:|---:|---:|---:|
| 1 | 9/256 | 3.52% | [1.86%, 6.55%] | 0/256 |
| 2 | 74/256 | 28.91% | [23.70%, 34.74%] | 0/256 |
| 4 | 216/256 | 84.38% | [79.42%, 88.31%] | 0/256 |
| 8 | 256/256 | 100% observed | [98.52%, 100%] | 0/256 |

The zero counts for near-equal rewards have pointwise upper bounds approximately 1.48% within each sampled length. They do not prove impossibility, nor are these intervals simultaneous across all cells.

The rigorous positive-probability box in the theory has probability only 2.176782336e-15. It establishes a sufficient event and an eventual exponential tail, but is much too conservative to estimate typical depth. The observed frequencies above are not inserted into the theorem as proved event probabilities.

## A small instance can require information from beyond the window

For every radius K, the construction uses 2K+3 blocks. The two instances differ only in the left endpoint reward, outside the window; their central root advantages are opposite values of magnitude 0.05. At K=6 the construction would require only 15 blocks. The recorded radii extend through K=127 and B=257.

This is a finite soft aggregate-penalty model, with eta=0, lambda=0.2 and threshold two. A fixed L user in each block reduces the main-user choices to a binary nearest-neighbor problem whose interior message is a reflection. The boundary difference persists instead of shrinking.

The 36 records check identical observed windows, the advantage gap 0.10, and a shared perturbation of internal main-user LR rewards. The permitted perturbation decreases with radius. Other action rewards, the fixed user's rewards and endpoint values are held fixed.

Any predictor seeing only the common local window must give the same answer for both members. Its worst-case advantage error is at least 0.05; a committed local root decision incurs loss 0.05 on one member even with optimal completion afterward. This is a statement about information reach, not centralized computational hardness: exact dynamic programming still solves the chain efficiently.

The lower-right figure panel deliberately labels the constructed worst-case bound and the iid sample mean as different quantities, with different penalty parameters. Their juxtaposition illustrates their scope, not a matched algorithm comparison.

## Error bounds and observed errors are different

All windows pass exact-advantage containment, nested-envelope checks, the diameter upper bound, and nonincreasing profile diameters. Every detected pair of fixed-block separators and every pair of zero profiles also implies a zero root envelope within tolerance.

The midpoint's actual error need not be monotone even as the envelope narrows. For 129 blocks, near-equal rewards and mixed penalties, its mean absolute error is 0.096660 at radius two and 0.111611 at radius twelve, while mean width drops from 0.801043 to 0.454440. A midpoint can move away from the actual exterior-conditioned value inside a shrinking interval. The theorem guarantees the shrinking error bound, not monotone realized error.

## Files and reproduction

```bash
python experiments/run_message_geometry_study.py --out-dir outputs/message_geometry
python experiments/run_message_geometry_study.py --out-dir reports/message_geometry --verify
```

The first command creates a fresh study; the second recomputes the recorded CSV/JSON evidence and checks normalized source/text hashes. The environment is Python 3.14.3 and NumPy 2.5.3. The figure is derived from those tables and has been visually checked; its pixels are not recomputed by verify.

| Artifact | Contents |
|---|---|
| [geometry_windows.csv](geometry_windows.csv) | 5,184 root windows, exact values, envelopes, diameters and three cancellation indicators |
| [geometry_summary.csv](geometry_summary.csv) | 108 summaries, errors, standard errors and descriptive proportions |
| [reset_segments.csv](reset_segments.csv) | 6,144 sampled segments and reset indicators |
| [reset_summary.csv](reset_summary.csv) | 24 segment summaries and pointwise intervals |
| [nonlocal_pairs.csv](nonlocal_pairs.csv) | 36 deterministic same-window records and error/decision lower bounds |
| [two_block_witness.json](two_block_witness.json) | Explicit matrices, margin, perturbation box and numerical checks |
| [manifest.json](manifest.json) | Protocol, versions, seed, source/CSV/JSON fingerprints and numerical scope |

The [13 geometry tests](../../tests/test_message_geometry.py) independently cover assignment enumeration, matrix composition, diameter identities, profile reconstruction, root cancellation, joint resets and same-window counterexamples. Numerical zero/rank-one labels use tolerance 1e-10 with no outward rounding. The exact witness and theoretical statements are proved separately in the research note.
