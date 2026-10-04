# Reproducing the complete study

Run all commands from the repository root after installing [requirements.txt](../requirements.txt). All inputs are generated locally. The source of the presets is [config.py](../rrmbg/config.py); the [data guide](../data/README.md) explains the generator. The [evaluation design](../docs/04_evaluation.md) defines what each comparison can establish.

## Recorded environment and provenance

The committed results were regenerated on **2026-10-04 UTC** using Python 3.14.3, NumPy 2.5.3, and Matplotlib 3.11.2 on Windows 11, AMD64. Python 3.10+ syntax is used; the exact recorded environment is the one tested here. The single dependency specification retains minimum versions, so installations can resolve different compatible versions.

[run_manifest.json](run_manifest.json) records each command, resolved configuration, exit status, elapsed wall time, environment, source SHA-256 fingerprints, and table fingerprints. Fingerprints normalize CRLF to LF before hashing so Git checkout line endings do not affect verification. The source fingerprints identify the numerical implementation used for the results independently of a Git commit identifier. Times are one local execution per command, without a controlled timing benchmark or repeated timing trials.

Single-cell seeds are `0, 1, 2` for `default-c` and `0` for `toy`. Each seed generates one fixed user state and a sequence of slots. The slot count is 50 for `default-c` and 10 for `toy`. The distributed preset uses seeds `0, 1` and 24 slots per seed. Algorithm comparisons share the same candidates within each seed and slot.

Sections 1–4 reproduce the core seven-run suite. Section 5 reproduces the complete twelve-configuration computation suite, including auxiliary and all-condition reuse experiments. Historical output preservation and finite mathematical checks have their own verification commands below; see the [coverage map](../reports/coverage.md) for how every original result family is retained.

## 1. Small-instance exact reference

```bash
python run_experiment.py --preset toy --exact --save --out-dir outputs/review
```

Five users, 12 PRBs, 10 slots, one seed. This run produces 50 rows: four heuristics plus exact MWIS for each slot. The default exact cap is 26 candidates; all recorded toy slots have 21. Exact solving is available only for the hard additive objective. Above the cap the exact row is absent; a missing exact gap is not a zero gap.

## 2. Three scheduling conditions

```bash
python run_experiment.py --preset default-c --condition hard_binary --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition soft_interference --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition higher_order --save --out-dir outputs/review
```

Twenty users, 52 PRBs, three seeds, 50 slots per seed. Each command produces 600 raw rows and four summary rows. Candidate counts average 85. The correlation threshold is 0.5, per-user partner shortlist size is 2, pair-penalty coefficient is 0.18, and the higher-order coefficient/threshold are 0.35 and 2. All remaining parameters are recorded in the manifest.

These experiments are comparisons across model conditions. In particular, Mask Matrix retains strict PRB exclusion in every condition. Soft and higher-order conditions use the same pair model and selection rules; the aggregate penalty changes only scoring.

## 3. Reusing candidate-pair relations

```bash
python run_experiment.py --preset default-c --condition higher_order --candidate-reuse 0.8 --graph-update full --save --out-dir outputs/review
python run_experiment.py --preset default-c --condition higher_order --candidate-reuse 0.8 --graph-update incremental --save --out-dir outputs/review
```

Match rows by seed, slot, and algorithm. Compare non-time quality metrics before comparing pair recomputation counts or construction time. Both modes include the same generated candidate stream. Slot zero has no previous candidates. Reuse probability controls the generator and does not guarantee an exact 80% realized reuse rate.

## 4. Exploratory multi-cell coordination

```bash
python run_experiment.py --distributed-coordination --distributed-preset distributed-c --save --out-dir outputs/review
```

Seven cells, eight users per cell, 52 PRBs, two seeds, 24 slots, and five byte budgets (`0, 512, 2048, 8192, 32768`). Four schemes produce 960 raw rows. Centralized and local reference outcomes repeat across budgets; they are not independent new samples. Centralized communication is not capped by the distributed budget.

The command also emits exploratory coordination figures under `outputs/review`. The curated report uses its tables and documents the distinct distributed objective and accounting limitations. See [evaluation](../docs/04_evaluation.md) before interpreting its latency or reference-gap columns.

## 5. Complete computation and reuse suite

```bash
python experiments/run_compute_review.py --repeats 3 --out-dir outputs/computation
python experiments/run_compute_review.py --verify --out-dir outputs/computation
```

This single entry runs twelve distinct configurations: Default-A hard, Default-C's three conditions each with full/no reuse, full/reuse 0.8 and incremental/reuse 0.8, and toy hard exact with full/no reuse or incremental/reuse 0.8. It generates three timing replays per candidate stream plus a separate per-instance operation-profile replay. The recorded public evidence contains 17,580 CPU rows, 5,860 profile rows and 50 combined summaries.

The [computation manifest](../reports/tables/computation/computation_manifest.json) records the processor and protocol along with all source/data fingerprints. Complete [raw/profile/summary tables](../reports/tables/computation) remain separate from the core run's timing observations. No GPU backend is executed. The new Default-A covers the four available heuristics; the earlier `wdr_local_search` record is retained as historical evidence because its implementation is missing from the supplied source.

## Outputs and independent checks

Each experiment emits `*_raw.csv` and `*_summary.csv`. Raw rows retain the seed, slot, condition, algorithm or scheme, and evaluation metrics. Summary rows are arithmetic means; means of per-slot ratios need not equal ratios of aggregate means. The [committed tables](../reports/tables) contain the seven fresh raw/summary pairs and a table of paired per-seed WDR–Weight Greedy objectives. Temporary logs and additional local figures stay in ignored `outputs/`.

```bash
python -m unittest discover -s tests -v
python experiments/verify_results.py
python experiments/run_compute_review.py --verify --out-dir reports/tables/computation
python experiments/verify_baseline.py
python experiments/verify_mathematical_examples.py
python experiments/build_figures.py
python experiments/build_full_review_figures.py
```

Unit tests check model and implementation invariants. The four independent evidence/example checks cover core table consistency, computation records, all 82 earlier artifacts, and the documented mathematical examples. The two figure scripts regenerate thirteen current figures from committed data or the explicitly seeded toy example. They do not rerun the full scheduling experiments. Experiment commands write to ignored `outputs/` directories and therefore do not silently replace committed evidence.

The mathematical check independently computes resource optima for twelve tiny instances, evaluates all 64 subsets of a six-action rational example, verifies 1,458 diminishing-returns comparisons and 27 conditional error-transfer checks, and calls the current solvers on both WDR star examples. [Its report](../reports/mathematical_checks.md) records inputs, results and the distinction between finite examples and general proofs.

To inspect a schedule, use `python run_experiment.py --preset toy --save --plot --out-dir outputs/demo`. For other supported options use `python run_experiment.py --help`. Compute-profile options estimate operations; their GPU-affinity field is an uncalibrated proxy, not a hardware measurement.
