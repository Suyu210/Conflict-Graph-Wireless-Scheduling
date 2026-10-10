# From local certificates to complete schedules

[Mathematical argument](../../docs/10_local_reasoning_and_global_coordination.md#7-turn-local-evidence-into-a-complete-schedule) · [Reproduction program](../../experiments/run_adaptive_schedule_study.py) · [Recorded configuration](manifest.json)

Recorded on 2026-10-07. This study tests whether local conditional-value intervals remain useful after decisions change the remaining scheduling problem.

The adaptive algorithm reached the exact reference value on every tested instance. Fixed-radius versions produced feasible schedules with verified loss bounds, but were not uniformly improved by increasing the radius cap. Repeated local inference was slower than the dedicated full-chain dynamic program.

## Same problem, different ways to decide

All methods use the private-user resource-chain objective: two users per block, off/L/R/LR alternatives, finite pair and aggregate load penalties, and aggregate threshold two. The model and its restrictions are specified in the [resource-chain note](../../docs/09_resource_counts_and_locality.md).

There are 96 independent reward arrays: two reward families, three lengths (17, 33, 65 blocks), and 16 trials per family/length. Rewards are independent Uniform[0,1] or Uniform[0.95,1]. Each array is reused at mixed penalties (eta=0.18, lambda=0.35) and strong mixed penalties (eta=0.18, lambda=0.8), giving **192 parameterized instances**. Eight methods on each instance give **1,536 algorithm records**. These are paired comparisons, not 1,536 independent samples.

| Method | Rule |
|---|---|
| Exact DP | One full-chain dynamic program with traceback |
| Reward greedy | Each user's largest raw reward, without penalty correction |
| Marginal greedy | Repeatedly select the available action with largest positive gain in the full penalized objective |
| Caps 0, 1, 2, 4 | Expand a local window until its sign is certified or its radius cap is reached; then use the interval midpoint |
| Adaptive | Expand until the sign is certified or the full chain is visible |

The local methods process blocks and users in order, testing LR, L and R against exclusion. Every earlier decision restricts all later tables. A selected branch has loss bound max(0,-lower); an excluded branch has bound max(0,upper). Summing these conditional bounds certifies the final objective loss. The certificate is an instance-specific consequence of the [telescoping proof](../../docs/10_local_reasoning_and_global_coordination.md#7-turn-local-evidence-into-a-complete-schedule), not an assumed iid bound on the residual problem.

## Quality, uncertainty and cost

![Complete scheduling results and cost](adaptive_scheduling.png)

The top panels show 33-block results separately by distribution and penalty. The bottom panels pool both distributions and penalties at each size. A conditional-message block visit is an information-work proxy, not a runtime unit; its definition is in the manifest.

For 33 blocks and mixed penalties, mean relative regret is the mean of (exact objective - returned objective)/exact objective across 16 trials:

| Method | Uniform[0,1] | Uniform[0.95,1] |
|---|---:|---:|
| Reward greedy | 45.5274% | 38.2152% |
| Marginal greedy | 3.9616% | 8.1753% |
| Radius cap 0 | 12.0127% | 0.2290% |
| Radius cap 1 | 0.4219% | 0.5670% |
| Radius cap 2 | 0.0987% | 0.5462% |
| Radius cap 4 | 0.0060% | 0.5057% |
| Adaptive | 0 within tolerance | 0 within tolerance |

Across all 192 parameterized instances, caps 2 and 4 each improve on marginal greedy in 190 comparisons and tie in two, using tolerance 1e-9. This is a descriptive result for the recorded generator and parameter grid. It is not an approximation guarantee or an independent-sample significance test. The two penalties share their underlying arrays.

Near-equal mixed rewards illustrate the limits of using observed quality alone. Radius cap zero happens to do better on average than caps one through four, but its mean certified loss is 32.7700 against mean actual loss 0.1350. At cap four these become 0.3170 and 0.2983. A fortunate choice can have a loose certificate; a less fortunate run can have a much more informative one.

Increasing a cap does not fix an identical sequence of conditional problems: an earlier changed choice changes all later ones. From cap zero to one, 46 of the 192 runs have larger final regret; from cap one to two, two do. This does not contradict the nested-envelope theorem, which holds for the same root under the same previously fixed decisions.

### Where does the adaptive method spend its range?

In the 33-block mixed case, broad rewards have mean within-run branch radius 0.551, with mean maximum radius 4.375 per run and no full-chain fallbacks. Near-equal rewards have average radius 0.711 but mean maximum radius 31.6875 and one full-chain fallback per run.

Thus the average radius alone hides a small number of decisions requiring global information. The full-range decision can establish a choice that makes later ones easier. These results depend on the fixed ordering; they do not prove ordering is irrelevant or optimal.

### Current CPU cost

For the same broad-reward, 33-block mixed configuration, median elapsed time across 16 instances is approximately:

| Method | Milliseconds |
|---|---:|
| Exact DP | 3.46 |
| Marginal greedy | 3.67 |
| Radius cap 1 | 30.65 |
| Adaptive | 32.59 |

These are one wall-clock observation per method and instance in a fixed order, including table construction and schedule recovery. They have no separate warmup, isolation or repeated timing protocol. They describe this NumPy CPU implementation and must not be read as controlled hardware benchmarks. No GPU is used.

The cost difference agrees with the implementations: exact DP traverses the chain once; the local method repeatedly solves conditioned windows. Its contribution is a transparent information requirement and final loss certificate. The chain already has a better specialized centralized solver.

## Reproduction and checks

Run a new study without changing these recorded tables:

```bash
python experiments/run_adaptive_schedule_study.py --out-dir outputs/adaptive_scheduling
```

Verify the recorded study:

```bash
python experiments/run_adaptive_schedule_study.py --out-dir reports/adaptive_scheduling --verify
```

The verifier recomputes every deterministic CSV field and saved decision trace exactly, and checks source and artifact fingerprints. Elapsed times and their summary medians are excluded from reproduction comparisons; the original complete CSV hashes protect those recorded observations. Source hashes normalize line endings. The PNG's bytes are hash-checked and its presentation has been visually inspected.

All 192 instances pass choice validity and independent objective evaluation. All local losses are within their cumulative bounds, and adaptive/DP objectives agree within tolerance 1e-9. The [eight scheduling tests](../../tests/test_local_scheduler.py) additionally check independent exhaustive assignments on tiny models, constrained masks, every step's conditional envelope, genuine positive regret under caps, deterministic ties and the marginal baseline against direct whole-objective recomputation.

| Artifact | Contents |
|---|---|
| [raw.csv](raw.csv) | 1,536 method outcomes, regret, certificate, information work and elapsed time |
| [summary.csv](summary.csv) | 96 summaries with means, regret standard errors and timing medians |
| [decision_traces.json](decision_traces.json) | Every local decision for trial zero, 33 blocks, mixed penalties, both reward families |
| [manifest.json](manifest.json) | Seed 20261008, exact protocol, paired sampling, environment and fingerprints |

The tests use floating-point arithmetic without outward rounding. The underlying real-arithmetic loss theorem is separate from these numerical checks. No learned policy is used.
