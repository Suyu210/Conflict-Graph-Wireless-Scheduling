# Conflict-Graph Modeling and Heuristic Optimization for Wireless Resource Scheduling

**CGWS · Conflict-Graph Wireless Scheduling**

Choosing a high-value transmission can exclude several other useful transmissions. CGWS studies this coupling by representing complete scheduling actions as vertices, resource exclusions as edges, and a schedule as a compatible subset of actions. It is a NumPy research prototype with synthetic wireless inputs and experiments small enough to run on a CPU.

The central question is **when information about competing actions improves a greedy decision enough to justify its computational cost**. A simple example captures the difficulty: one action worth 9 can block three mutually compatible actions worth 5 each. Choosing by reward gives 9; discounting reward by conflict degree gives 15. Change the three rewards to 5, 1, and 1, and the same degree rule loses, scoring 7 against 9. Both cases are [worked through and checked](docs/03_methods.md#a-concrete-success-and-a-counterexample).

That tradeoff motivates the comparison of the feasible set, its graph or incidence-matrix representation, and the rule used to select a schedule.

## What the project contains

- A common candidate model for single-user data, two-user pairing, and control actions, with explicit user and resource constraints.
- Four interpretable heuristics, plus exact maximum-weight independent set (MWIS) on tiny hard-conflict instances.
- Controlled comparisons of hard exclusions, pairwise penalties, and aggregate reuse costs; candidate-pair caching and multi-cell coordination extend the same model.
- Mathematical explanations of binary graph–incidence equivalence, greedy tradeoffs, and the limits of conflict-pressure scoring.
- Complexity and termination analysis, repeated CPU measurements, and operation profiles for assessing which steps could benefit from GPU parallelism.
- Condition/reuse and communication-budget studies, a conditional information-error bound, and open questions about richer conflicts and scheduling across slots.

The code connects these formulations to executable selection rules and matched experiments. Exact solutions on tiny instances provide a reference; the larger comparisons examine where the heuristics help and where they fail.

## Representative results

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

| Read | Question |
| --- | --- |
| [Problem](docs/01_problem.md) | What decision is being made, and why do independent scores fall short? |
| [Formulation](docs/02_formulation.md) | Which objects, assumptions, and objectives encode the decision? |
| [Methods](docs/03_methods.md) | How do the rules use conflict information, and what can be proved? |
| [Evaluation](docs/04_evaluation.md) | Which comparisons isolate a mechanism? |
| [Computation](docs/05_computational_structure.md) | What are the complexity, CPU costs, and potential GPU-friendly operations? |
| [Extensions](docs/06_extensions_and_research_directions.md) | How do caching, finite communication, and information error relate? |
| [Method comparison](docs/07_representation_and_method_comparison.md) | Which capabilities and tradeoffs belong to each method? |
| [Results](reports/README.md) | What was observed in the reproducible synthetic experiments? |
| [Study index](reports/coverage.md) | Where are the experiment families, mathematical checks, and open questions? |
| [Experiments](experiments/README.md) | How are those results reproduced? |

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

Spectral methods, general hypergraph models, cross-slot scheduling, and learned solvers are [open research directions](docs/06_extensions_and_research_directions.md). Earlier Default-A results include a retired local-search variant; the current comparison uses four heuristics.

The Python package is `rrmbg`. Its main modules are candidate generation (`synthetic.py`), conflict construction (`graph.py`), selection (`algorithms.py`), and evaluation (`metrics.py`). The [data guide](data/README.md) describes the generated quantities and their meaning.

## License

The repository includes the [GNU General Public License, version 2](LICENSE).
