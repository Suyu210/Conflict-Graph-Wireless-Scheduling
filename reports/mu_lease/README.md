# MU compatibility lifetime on the existing channels

The current MU2 generator already selects many pairs with a large spatial separation margin. A finite-age certificate turns that margin into a potential reduction in grouping refreshes.

[Mathematical mechanism](../../docs/16_mu_orthogonality_and_latency.md) · [Group rows](groups.csv) · [Summary](summary.csv) · [Manifest](manifest.json)

The experiment uses exactly the 48 main snapshots in [the local-adaptive study](../local_adaptive/snapshots.json), with 1,032 distinct snapshot/MU2-group pairs. Resource-interval duplicates of the same pair are counted once in each snapshot. Each pair is evaluated under two assumed per-user normalized channel drift bounds and a coupling limit of 0.5.

| Assumed drift per user per ms | Median certified age | 10th–90th percentile | Valid at 10 ms | Valid at 50 ms |
| ---: | ---: | ---: | ---: | ---: |
| 0.002 | 111.17 ms | 79.10–122.60 ms | 99.61% | 95.93% |
| 0.010 | 22.23 ms | 15.82–24.52 ms | 95.93% | 0.00% |

For two normalized channels with initial absolute correlation $`\rho`$ and a common drift bound $`\nu`$, the certificate is

```math
A_{\max}=\frac{0.5-\rho}{2\nu}.
```

The existing pair threshold makes every recorded group initially admissible. At a certified age, the Gram matrix has smallest eigenvalue at least 0.5. A zero-forcing receive combiner recomputed from current local channels therefore exists with total unit-noise amplification at most 4. The study also checks the exact cancellation identity and the tighter initial coupling-dependent amplification bound for every recorded group.

The advantage to pursue is **slower group coordination with fast local adaptation**. Under the slower assumed drift, 95.93% of these existing pairs can retain their grouping certificate through a 50 ms information age. The same construction automatically shortens leases under faster drift. A scheduler could renew only expiring groups rather than requiring all groups to participate in frequent global refreshes.

The snapshots have fixed channels. The two drift envelopes are sensitivity inputs, not measured channel-aging rates. The certificate does not authorize reusing a stale receive combiner or removing unrelated conflict edges. The scheduling benchmark is unchanged; no throughput or deadline gain is attributed to MU leases at this stage.

Reproduce from the repository root:

```powershell
python experiments/run_mu_lease_study.py
```

The manifest records the exact snapshot, algorithm and experiment fingerprints. The tests cover complex channels, drift bounds, spectral conditioning, fresh versus stale receive combiners, and invalid group inputs.
