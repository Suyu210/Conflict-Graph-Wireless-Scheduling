# Conflict-Graph Modeling and Heuristic Optimization for Wireless Resource Scheduling

**CGWS · Conflict-Graph Wireless Scheduling**

Choosing a high-value transmission can exclude several other useful transmissions. CGWS studies this coupling by representing complete scheduling actions as vertices, resource exclusions as edges, and a schedule as a compatible subset of actions. It is a NumPy research prototype with synthetic wireless inputs and experiments small enough to run on a CPU.

## Research since v1.0: useful local decisions with cheaper coordination

**The new research asks how to preserve scheduling benefit while reducing the computation, feedback and link capacity needed to deliver it.** The v1.0 model and all original algorithms, experiments and runnable examples remain part of the project.

The [complete research story](docs/20_research_story.md) follows one line of reasoning: identify which boundary information can change a decision; summarize a known exterior exactly; generate several alternatives locally; accept compatible changes together; reuse MU authorization while it remains valid; and spend the resulting savings on lower interconnect requirements.

![Three neighboring cells and six users; each user has alternative single-user or joint MU scheduling actions](docs/figures/cells_users_actions.svg)

Start with the [cell-and-user example](docs/20_research_story.md#a-cell-and-user-view-what-is-the-coordination-buying): two outer cells can each accept a small local reward reduction through MU grouping, freeing a band for the middle cell. The full story connects this resource arrangement to local alternatives, compatible changes, reusable groups and a schedule returned on time. Cells provide the physical context; algorithmic regions are sets of interacting candidate actions.

Five mathematical steps carry the argument: boundary-influence certificates, an exact conditional-objective identity, additive gain for compatible changes, a spatial-conditioning lifetime, and an equal-service RTT/bandwidth region. Each addresses a concrete cost exposed by the preceding experiments.

The latest slow-drift comparison uses the same 100 ms budget and 216 paired calls per row. Every paired objective is preserved or improved, and mean, median, P95 and P99 completion all improve:

| Fixed condition | Requirement relaxed | Mean completion | P99 completion |
|---|---|---|---|
| 2 ms RTT | Payload bandwidth **5 → 2 Mbit/s** | 67.67 → **63.35 ms** | 100.89 → **96.52 ms** |
| 2 Mbit/s | Largest qualifying tested RTT **5 → 10 ms** | 78.84 → **70.95 ms** | 98.67 → **96.99 ms** |

[Full argument and results](docs/20_research_story.md) · [Bandwidth experiment](reports/bandwidth/README.md) · [Preserved v1.0 results](reports/README.md#hard-exclusions-a-qualitycost-tradeoff) · [Run the experiments](experiments/README.md)

<details>
<summary>Connections to each preceding research study</summary>

The current research asks **why some large scheduling problems admit local reasoning while smaller ones still need global coordination**. The [locality study](reports/locality_synthesis.md) connects boundary influence, resource-value messages and complete-schedule loss certificates. The [candidate-model extension](reports/boundary_scheduling/README.md) improves the original wireless schedules through exact local reoptimization; a [fast combined rule](reports/guarded_marginal/README.md) captures useful gains with a smaller computation budget. The [batch-search follow-up](reports/batch_scheduling/README.md) reuses each boundary across several local alternatives and accepts compatible changes together. The [budgeted-search follow-up](reports/adaptive_batch/README.md) makes the same proposal kernel cheaper and improves how compatible alternatives are combined. The [local adaptive follow-up](reports/local_adaptive/README.md) caches each frozen boundary, moves refinement decisions into workers, and reduces feedback and reply traffic. The [deadline-aware follow-up](reports/deadline_local/README.md) reserves feedback and acceptance time to improve on-time service under slower communication. A [spatial compatibility study](reports/mu_lease/README.md) asks how MU group conditioning can permit less frequent coordination. The [completion and MU reuse study](reports/completion_mu/README.md) budgets region preparation and return work, then connects expiring MU group certificates to the same local search. The [reuse-margin study](reports/mu_slack/README.md) retains part of the saved MU refresh time and tests whether late worker exchanges justify their delay. The [bandwidth study](reports/bandwidth/README.md) sends exact boundary statistics and regional change masks through a finite-rate serialized link, testing equal-quality completion against RTT and bandwidth together.

</details>

The baseline experiments ask when information about competing actions improves a greedy decision enough to justify its computational cost. A simple example captures the difficulty: one action worth 9 can block three mutually compatible actions worth 5 each. Choosing by reward gives 9; discounting reward by conflict degree gives 15. Change the three rewards to 5, 1, and 1, and the same degree rule loses, scoring 7 against 9. Both cases are [worked through and checked](docs/03_methods.md#a-concrete-success-and-a-counterexample).

That tradeoff motivates the comparison of the feasible set, its graph or incidence-matrix representation, and the rule used to select a schedule.

## What the project contains

- A common candidate model for single-user data, two-user pairing, and control actions, with explicit user and resource constraints.
- Four baseline heuristics, plus exact maximum-weight independent set (MWIS) on tiny hard-conflict instances.
- The first three algorithm additions after the baseline: a guarded full-objective marginal rule, boundary-conditioned joint search, and boundary batch search, with paired quality/time comparisons and explicit communication accounting.
- Further local-adaptive, deadline, MU-reuse and lossless-message controls, evaluated against their retained predecessors at matched quality and completion targets.
- Controlled comparisons of hard exclusions, pairwise penalties, and aggregate reuse costs; candidate-pair caching and multi-cell coordination extend the same model.
- Mathematical explanations of binary graph–incidence equivalence, greedy tradeoffs, and the limits of conflict-pressure scoring.
- Complexity and termination analysis, repeated CPU measurements, and operation profiles for assessing which steps could benefit from GPU parallelism.
- Condition/reuse and communication-budget studies, a conditional information-error bound, and open questions about richer conflicts and scheduling across slots.

The code connects these formulations to executable selection rules and matched experiments. Exact solutions on tiny instances provide a reference; the larger comparisons examine where the heuristics help and where they fail.

## Representative results

<details>
<summary>Full sequence of research comparisons after v1.0</summary>

The [bandwidth study](reports/bandwidth/README.md) preserves all 216 paired objectives while reducing the required tested link rate from **5 to 2 Mbit/s** at a fixed 2 ms RTT. Under the same 100 ms deadline, mean completion improves from **67.67 to 63.35 ms**, P99 from **100.89 to 96.52 ms**, and on-time returns from **209/216 to 216/216**. A separate equal-service comparison at 2 Mbit/s raises the qualifying RTT from **5 to 10 ms**, with every paired objective preserved or improved and all four completion summaries lower.

The [reuse-margin study](reports/mu_slack/README.md) keeps the same **3.598%** mean gain over WDR and **216/216** joint-service successes at 100 ms / 5 ms RTT, while lowering median completion from **67.69 to 53.43 ms**, total bytes by **17.0%**, and dependent exchanges by **21.5%** relative to the previous lease rule. At 25 ms / 5 ms, late calls fall from **37 to 1**, with a lower search gain. The report separates the reliability and low-interaction operating points.

The [completion and MU reuse study](reports/completion_mu/README.md) reaches **432/432 on-time returns** across the same twelve deadline/RTT settings, versus **412/432** for the preceding reserve rule. At 25 ms / 10 ms, mean gain over WDR rises from **0.43% to 2.00%**. In the integrated slow-drift MU comparison at 100 ms / 10 ms, reusing valid groups lowers median completion from **92.26 to 85.49 ms**, with **13.35% fewer total exchanges** and **3.02% fewer total bytes**, including cold starts.

The [deadline-aware study](reports/deadline_local/README.md) achieves **36/36 on-time returns** at a **100 ms deadline and 10 ms emulated RTT**, versus **23/36** for the previous stopping rule under the same transport. Quality is unchanged, median completion falls from **97.06 to 85.10 ms**, and protocol bytes fall by **14.22%**. This adds tolerance of slower feedback to the quality, work and communication comparison.

The preceding [local adaptive study](reports/local_adaptive/README.md) retains **3.280%** mean improvement over WDR versus **3.284%** for the previous central adaptive version, while reducing dependent feedback waves by **49.9%** and encoded protocol bytes by **32.7%**. An equivalent cached central control reduces median completion from **27.48 to 24.68 ms**. The comparison also includes completion tails, deadline return rates and a separate model of interactive round-trip delays.

The preceding [portfolio and exchange study](reports/adaptive_batch/README.md) reaches **3.33%** mean paired improvement over WDR at **22.65 ms**, compared with **3.30%** at **36.45 ms** for the preceding batch scheduler in the same run. In Default-C with aggregate costs, the gain rises from **5.50% to 5.87%**, while median completion falls from **44.82 to 28.61 ms**. The equivalent faster kernel preserves all 486 fixed-case replay selections; adaptive allocation provides a separate operating point with **40.1% fewer marginal-score entries**.

The [boundary batch study](reports/batch_scheduling/README.md) obtains **3.30%** mean paired objective improvement over unchanged WDR at **38.33 ms** median complete-call time, across 144 candidate-model cases with three replays. Guided boundary search obtains **3.26%** at **244.77 ms**: comparable overall quality with a **6.39-fold reduction in median time**. Reusing each boundary across eight proposals reduces encoded logical protocol traffic by **79.27%**. The [mathematical rule](docs/12_boundary_batch_search.md) explains when several local changes can be accepted together with exactly additive gains.

The preceding candidate-model study adds two useful operating points. On Default-C with pair and aggregate costs, the [guarded rule](reports/guarded_marginal/README.md) improves the mean paired objective over WDR by **3.19%** at a **4.53 ms** median complete-call time. [Guided local search](reports/boundary_scheduling/README.md) reaches **4.52%** gain by its 50 ms trajectory checkpoint, with a 52.53 ms median return time. The [mathematical account](docs/11_boundary_conditioned_scheduling.md) explains the exact boundary model and why cheaper region selection is the next priority. These results use 12 Default-C snapshots and three CPU timing replays.

</details>

On the recorded hard-constraint experiment (20 users, 52 PRBs, three seeds, 50 slots per seed), WDR's mean objective is **70.202**, versus **68.385** for Weight Greedy: a 2.66% improvement with lower throughput proxy and higher solver cost. Weight Greedy and Mask Matrix agree on all recorded quality metrics. Under the aggregate reuse penalty, WDR's mean advantage falls to 0.61% and reverses for one seed.

![Hard-model quality and solver cost](reports/figures/hard_quality_cost.png)

The [report](reports/README.md) includes the exact toy reference, paired seed results, cache comparison, and exploratory multi-cell extension. The cache experiments expose another tradeoff: reusing pair relations saves recomputation, yet bookkeeping can make construction slower under hard exclusions. The [computation study](reports/computation.md) examines twelve configurations with three CPU repetitions.

The [study index](reports/coverage.md) links the models, experiments, mathematical checks, and open directions. The [earlier experiments](reports/baseline/README.md) contain 59 tables and 23 figures from previous model versions, with notes on their assumptions and manually assigned scores.

## Research route

```mermaid
flowchart LR
    A[Alternative transmissions] --> B[Candidate actions and resource sets]
    B --> C[Hard conflicts or penalized reuse]
    C --> D[Feasible subset selection]
    D --> E[Quality, feasibility, and computation]
```

Read the [complete research story](docs/20_research_story.md) for the argument from local information to interconnect cost. The original model and all detailed studies remain in the map below.

<details>
<summary>Complete model, method and evidence map</summary>

| Read | Question |
| --- | --- |
| [Problem](docs/01_problem.md) | What decision is being made, and why do independent scores fall short? |
| [Formulation](docs/02_formulation.md) | Which objects, assumptions, and objectives encode the decision? |
| [Methods](docs/03_methods.md) | How do the rules use conflict information, and what can be proved? |
| [Evaluation](docs/04_evaluation.md) | Which comparisons isolate a mechanism? |
| [Computation](docs/05_computational_structure.md) | What are the complexity, CPU costs, and potential GPU-friendly operations? |
| [Extensions](docs/06_extensions_and_research_directions.md) | How do caching, finite communication, and information error relate? |
| [Method comparison](docs/07_representation_and_method_comparison.md) | Which capabilities and tradeoffs belong to each method? |
| [Locality study](docs/08_locality_and_message_passing.md) | When can local messages recover a global choice, and what does the path pilot establish? |
| [Resource-count messages](docs/09_resource_counts_and_locality.md) | Which occupancy values must a message retain, and when do shared-resource blocks remove distant influence? |
| [Local reasoning and global coordination](docs/10_local_reasoning_and_global_coordination.md) | What makes boundary influence disappear or persist, and how does that control message depth and scheduling loss? |
| [Candidate-model improvements](docs/11_boundary_conditioned_scheduling.md) | How do objective-aware selection and compact boundary statistics turn local reasoning into better schedules? |
| [Boundary proposals and batch acceptance](docs/12_boundary_batch_search.md) | How can multiple local alternatives improve quality while sharing communication and coordinating compatible changes? |
| [Budgeted generation and exchanges](docs/13_budgeted_boundary_search.md) | How should finite computation be divided between finding alternatives and combining them? |
| [Local refinement and feedback](docs/14_worker_local_refinement.md) | How can workers refine within fixed quotas, reuse exact boundary values and reduce interaction delay? |
| [Deadline and delay tolerance](docs/15_deadline_and_latency_tolerance.md) | Can local search retain its gain while returning on time with slower feedback? |
| [MU orthogonality and information age](docs/16_mu_orthogonality_and_latency.md) | How can spatial compatibility margins give grouping decisions a reusable lifetime? |
| [Complete budgets and reusable groups](docs/17_completion_budgets_and_mu_leases.md) | Can every phase finish on time, and when can MU coordination safely be skipped? |
| [Reuse margin and interaction value](docs/18_reuse_slack_and_interaction_value.md) | When should local exchanges stop, and how does equal service constrain latency and bandwidth? |
| [Bandwidth and equal service](docs/19_bandwidth_and_equal_service.md) | Can exact boundary encoding preserve scheduling benefit while relaxing both RTT and bandwidth requirements? |
| [Research findings](reports/locality_synthesis.md) | What do the constructive proofs, counterexamples and complete-schedule experiments establish? |
| [Results](reports/README.md) | What was observed in the reproducible synthetic experiments? |
| [Study index](reports/coverage.md) | Where are the experiment families, mathematical checks, and open questions? |
| [Experiments](experiments/README.md) | How are those results reproduced? |

</details>

## Run a small example

Use Python 3.10 or newer from the repository root. Create a virtual environment, activate it, and install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell: `.venv\Scripts\Activate.ps1`

macOS / Linux: `source .venv/bin/activate`

```bash
python -m pip install -r requirements.txt
python run_experiment.py --preset toy --exact --save --out-dir outputs/toy
python -m unittest discover -s tests -v
```

The synthetic generator supplies all inputs. The exact reference is limited to small hard-conflict instances. Larger experiments, result verification, and figure regeneration are documented in [experiments](experiments/README.md).

## Scope and interpretation

The model uses synthetic rate and correlation proxies. Results describe the chosen candidate generator, objective, and seeds. The strict Mask Matrix baseline retains hard resource exclusions in every condition; comparisons against it under soft reuse change the feasible set as well as the representation. WDR uses active conflict pressure and does not optimize the complete penalized marginal gain.

Incremental construction caches pair relations while retaining dense matrices. Multi-cell communication and latency use fixed proxy models. Operation counts describe computational structure; this implementation does not measure GPU performance or live network throughput.

Spectral methods, general hypergraph models, cross-slot scheduling, and learned solvers are [open research directions](docs/06_extensions_and_research_directions.md). Earlier Default-A results include a retired local-search variant; the original comparison uses four heuristics; the new marginal, boundary and batch modules are separate additions.

The Python package is `rrmbg`. Its main modules are candidate generation (`synthetic.py`), conflict construction (`graph.py`), selection (`algorithms.py`), and evaluation (`metrics.py`). The [data guide](data/README.md) describes the generated quantities and their meaning.

## License

This project is licensed under the [MIT License](LICENSE).
