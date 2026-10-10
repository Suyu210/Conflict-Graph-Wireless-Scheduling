# Count-state messages in a resource chain

[Model and proofs](../../docs/09_resource_counts_and_locality.md) · [Experiment](../../experiments/run_resource_chain_study.py) · [Reproduction](../../experiments/README.md#resource-count-messages)

Recorded on 2026-10-07. The experiment asks what a resource message must retain and how much surrounding information a root decision needs. It uses the restricted chain model described in the theory note, with exact dynamic programming as the reference.

**Main finding:** count-value profiles preserve the information required by this model, while replacing each profile by its first marginal price sometimes reverses the root decision. Local uncertainty shrinks quickly for broad random rewards in the recorded sample. Near-equal rewards expose a different behavior: a root action can be certified for exclusion while its opportunity value remains uncertain.

## Design

Every block has two private users and each user chooses off, L, R or LR. The aggregate threshold is two. Active rewards are sampled independently from Uniform[0,1] or Uniform[0.95,1]; LR receives no resource-length multiplier. The root is always user 0's LR action in the central block.

| Scenario | Pair coefficient eta | Aggregate coefficient lambda |
|---|---:|---:|
| No penalty | 0 | 0 |
| Weak mixed | 0.05 | 0.05 |
| Pair only | 0.18 | 0 |
| Mixed | 0.18 | 0.35 |
| Strong mixed | 0.18 | 0.80 |

Chain lengths are 17, 33 and 65 blocks, with 64 trials per length and reward family. Observed radii are 0, 1, 2, 4 and 6 blocks. Every observed window stays strictly away from the physical endpoints.

There are **384 independent weight arrays**, reused across the five penalty scenarios and five radii. This gives 1,920 parameterized instances and 9,600 local measurements, not 9,600 independent samples. Chains at different lengths are sampled independently rather than formed by extending a common chain. The seed is 20261007.

For each local window, all pairs of exterior counts are considered. The envelope contains the exact full-chain conditional advantage. Its midpoint is one estimate; its width bounds midpoint error, and a strict sign certifies accepting or excluding the root. A narrower interval does not necessarily move its midpoint closer to the true value on every instance.

## What the local window reveals

![Local uncertainty and representation loss at 33 blocks](resource_chain.png)

All panels use 33 blocks and 64 trials per configuration. The top row compares envelope width under the two reward distributions. Bottom panels show the full-context price-compression error and the fraction of nonroot blocks passing the sufficient separator test. Curves and bars show sample means; uncertainty columns are retained in [summary.csv](summary.csv).

For the mixed penalty, eta=0.18 and lambda=0.35:

| Rewards | Radius K | Mean envelope width | Mean absolute midpoint error | Certified root signs |
|---|---:|---:|---:|---:|
| Uniform[0,1] | 0 | 0.813142 | 0.177203 | 54/64 |
| Uniform[0,1] | 1 | 0.231544 | 0.063490 | 59/64 |
| Uniform[0,1] | 2 | 0.082226 | 0.030004 | 63/64 |
| Uniform[0,1] | 4 | 0.009565 | 0.003237 | 64/64 |
| Uniform[0,1] | 6 | below 1e-12 | below 1e-12 | 64/64 |
| Uniform[0.95,1] | 0 | 0.806731 | 0.246076 | 64/64 |
| Uniform[0.95,1] | 1 | 0.519713 | 0.117094 | 64/64 |
| Uniform[0.95,1] | 2 | 0.506494 | 0.120475 | 64/64 |
| Uniform[0.95,1] | 4 | 0.485794 | 0.126913 | 64/64 |
| Uniform[0.95,1] | 6 | 0.467187 | 0.135097 | 64/64 |

At K=2, the standard errors of mean width are 0.012541 for broad rewards and 0.001477 for near-equal rewards. The corresponding standard errors of mean absolute error are 0.005405 and 0.006443. Wilson 95% intervals for the sign-certification proportions are approximately [0.9167,0.9972] for 63/64 and [0.9434,1] for 64/64. These describe the specified generator, root rule and configuration.

The near-equal result separates **decision certainty** from **value certainty**. At B=33 and K=6, the mixed scenario certifies 3 inclusions and 61 exclusions under broad rewards, and 0 inclusions and 64 exclusions under near-equal rewards. In fact, each of the four penalized near-equal configurations certifies 64 exclusions. Excluding LR leaves L, R and off available: it does not mean the user is necessarily unscheduled. A single-resource action can retain almost the same reward while using fewer resources.

Thus a high sign-certification rate alone would give a misleading impression of opportunity-value accuracy. This study measures one action's conditional preference, not the quality of a complete scheduling algorithm.

Length variation offers a further check. With broad rewards, mixed penalties and K=6, mean width is below 1e-12 for lengths 17 and 33, but 0.000189 for length 65. All three have 64/64 certified signs. This supports useful local decisions on the tested instances; it neither establishes an exact universal cutoff at six blocks nor constitutes a learned model's size-generalization result.

## Representation loss with all exterior information available

For each root, the experiment first computes exact left and right exterior value profiles M(k). It then replaces each by:

```math
M_{\mathrm{aff}}(k)=M(0)+k[M(1)-M(0)].
```

Reoptimizing the root block with these affine profiles isolates the loss from compressing a nonlinear count-value function to one marginal price. Both profiles use the entire exterior. This is an oracle-information ablation, not a limited-radius algorithm, trained baseline, or runtime comparison.

The table pools the three lengths within the broad-reward family, giving 192 instances per scenario:

| Scenario | Mean absolute advantage error | Opposite strict sign |
|---|---:|---:|
| No penalty | below 1e-12 | 0/192 |
| Weak mixed | 0.058781 | 9/192 |
| Pair only | 0.070721 | 7/192 |
| Mixed | 0.144262 | 10/192 |
| Strong mixed | 0.154962 | 10/192 |

In the mixed case this is 10/192, or 5.21%, despite having complete exterior information. The deterministic [two-block example](fixed_price_counterexample.csv) supplies an exact mechanism: the true advantage is -0.05 and the affine estimate is +0.05.

Near-equal mixed rewards give mean representation error 0.185582 across the three lengths but zero opposite signs: all exact root advantages are negative. Again, preserving the sign is weaker than accurately retaining the conditional value.

## What the separator theorem explains

A block passes the test if one load state is strictly best for every pair of neighboring loads. Such a block cancels influence from the opposite side of the root. A separator on each side makes the root envelope collapse.

In the B=33, broad-reward mixed experiment at K=6, only 2/64 windows have detected separators on both sides, although all 64 envelopes collapse numerically. Under strong mixed penalties no nonroot block in the recorded broad-reward data passes this single-block criterion, yet local uncertainty still often disappears. The criterion is sufficient and misses important multi-block or root-specific cancellation.

The explicit probability bound in the theory note applies to Uniform[0,1] when 2*eta+lambda is less than one. For the mixed parameters, its sufficient event has probability at least 0.00001388 and its width bound remains at 4.18 across K=0,...,6. It proves eventual expected localization under its assumptions but is too conservative to explain the observed rate. The strong mixed case and near-equal reward family are outside that theorem. Their observations do not validate an unproved extension.

## Verification and artifacts

All recorded numerical checks passed, using tolerance 1e-10:

- 9,600 exact advantages lie inside their local envelopes.
- Enlarging windows never widens an envelope beyond tolerance.
- No strict-sign certificate disagrees with the exact root preference.
- Every detected two-sided separator has a zero-width envelope within tolerance.
- All 1,920 exact outside-profile reconstructions recover the root advantage.

This stage was checked with a **41-test suite**, including 12 resource-chain tests covering independent exhaustive enumeration, all active root options on tiny instances, nonzero boundary loads, arbitrary exterior extensions, the fixed-price counterexample and random separator constructions. The other 29 tests retain the original implementation and path study checks. Core, computation, historical-artifact and mathematical-example verifiers also pass.

| Artifact | Contents |
|---|---|
| [trials.csv](trials.csv) | 9,600 local measurements with exact advantage, bounds, midpoint error, sign and separator indicators |
| [summary.csv](summary.csv) | 150 configuration/radius summaries, standard errors, Wilson intervals and available theoretical bounds |
| [representation.csv](representation.csv) | 1,920 full-context count/affine comparisons and per-instance separator fractions |
| [fixed_price_counterexample.csv](fixed_price_counterexample.csv) | Three count values and the reversed root preference |
| [manifest.json](manifest.json) | Generator, paired design, parameters, versions, normalized source/CSV hashes and row counts |
| [resource_chain.png](resource_chain.png) | Figure generated from the recorded tables |

The study's verify command recomputes and compares every CSV row and source/CSV fingerprint. The PNG has been visually inspected; it is not part of that exact hash verification. These are floating-point checks without outward rounding, not interval-arithmetic certification.

## Research consequence

The next mathematical target is a more informative reset condition spanning several blocks, or a bound on the message directions that affect the root even when the entire message remains uncertain. For learning, the initial target should retain a normalized count-value vector and evaluate both advantage error and root decisions. Extending the state to cross-block users and heterogeneous interference is a separate modeling step. A learned scheduler, whole-schedule regret guarantee and GPU experiment remain future work.
