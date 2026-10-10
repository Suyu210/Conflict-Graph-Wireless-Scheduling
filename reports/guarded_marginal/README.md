# A fast improvement: guarded marginal scheduling

The new rule keeps the better schedule from unchanged WDR and a full-objective marginal pass. This combines conflict-pressure ordering with explicit pair and aggregate costs, using the same candidates and evaluator as the original project.

**Across 144 matched cases, it improves 49 and ties 95, with no losses.** On Default-C with aggregate reuse costs, mean paired objective gain is **3.19%** and median complete-call time is **4.53 ms**. It offers a useful first improvement before spending a larger budget on [joint regional search](../boundary_scheduling/README.md).

## Results on Default-C

Default-C has 20 users and 52 PRBs. Each row uses 12 independent candidate snapshots and three CPU timing replays. Gains are the mean of matched per-snapshot percentage improvements over WDR.

| Condition | WDR objective | Guarded objective | Paired gain | Improved / tied snapshots | WDR complete ms | Guarded complete ms |
|---|---:|---:|---:|---:|---:|---:|
| Hard exclusions | 79.335 | 79.899 | +0.67% | 3 / 9 | 0.315 | 2.750 |
| Pairwise penalties | 100.927 | 101.314 | +0.41% | 3 / 9 | 0.403 | 3.139 |
| Pair + aggregate penalties | 96.931 | 99.768 | **+3.19%** | **7 / 5** | 0.517 | **4.531** |

Times are medians of the complete method plus common output evaluation and feasibility checks. Aggregate p90 time is 5.13 ms. Shared snapshot reconstruction and graph construction add a median 4.62 ms in that setting and are recorded separately.

The aggregate condition illustrates why the combination helps. Standalone marginal greedy gains 2.58% on average, but loses to WDR in 5 of 12 snapshots. Keeping WDR in those five cases raises the combined mean gain to 3.19%. The original heuristic continues to contribute its strengths.

## Mathematical mechanism

For a feasible schedule S, the marginal rule uses the exact increment

```math
\Delta_i(S)=w_i-\sum_{j\in S}C_{ij}
-\lambda_h\sum_{r\in R_i}\left[g(k_r(S)+1)-g(k_r(S))\right].
```

The resource sum applies to PUSCH actions; PUCCH contributes no aggregate load. The algorithm adds the feasible candidate with the largest positive increment. The combined rule then selects

```math
F(S_{\mathrm{guard}})=\max\{F(S_{\mathrm{WDR}}),F(S_{\mathrm{marginal}})\}.
```

With complete execution, this immediately guarantees objective quality at least as high as either constituent, up to the code's 1e-10 acceptance tolerance. Ties retain WDR. Its cost is the two passes plus validation, and it sends no network messages. An optional cooperative deadline is available in the implementation; this experiment measures complete execution.

The gain targets the configured objective. On Default-C aggregate, the throughput proxy changes from 103.363 to 101.716 and Jain fairness from 0.760 to 0.752. On the pairwise condition, both increase: throughput 103.363 to 104.502 and fairness 0.760 to 0.771. These differences motivate a future objective that explicitly includes the service tradeoffs of interest.

## Where to improve next

The fast rule establishes a practical starting point for algorithm evolution. Sharing validation and cached data between the two passes can lower overhead. Incremental marginal updates can replace repeated full evaluation in the inner loop. More expensive joint search can then be reserved for schedules with a promising local improvement estimate.

This suggests a cost-based hierarchy: **fast combined rule → selected joint exchanges → larger regions when the expected gain justifies them**. Integrating these stages into one controller is the next experiment; the present implementations measure the fast rule and WDR-initialized joint search separately.

## Reproduce and inspect

```bash
python experiments/run_guarded_marginal_study.py --out-dir outputs/guarded_marginal
python experiments/run_guarded_marginal_study.py --out-dir reports/guarded_marginal --verify
```

[Summary](summary.csv) · [All 1,296 observations](raw.csv) · [Manifest](manifest.json) · [Implementation](../../rrmbg/guarded_marginal.py) · [Mathematical analysis](../../docs/11_boundary_conditioned_scheduling.md)

Recorded on 2026-10-07 with Python 3.14.3 and NumPy 2.5.3 on the same CPU machine as the boundary study. This follow-up uses its frozen 48 main snapshots, four presets and three conditions. Each case has three shuffled timing replays of WDR, marginal greedy and the combined rule. Verification reconstructs every schedule, checks original metrics and feasibility, compares deterministic replays and validates artifact/source hashes. The 1,296 timing rows represent 144 snapshot–condition cases, rather than 1,296 independent inputs.
