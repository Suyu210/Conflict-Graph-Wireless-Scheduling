# 1. The scheduling problem

[Project overview](../README.md) · [Mathematical formulation](02_formulation.md) · [Methods](03_methods.md) · [Evaluation](04_evaluation.md)

## One decision changes the value of the remaining choices

Consider a user that could transmit alone on a short frequency interval or share a longer interval with another user. These are different actions: they have different rewards, consume different resources, and exclude different alternatives. Choosing the most valuable action in isolation can prevent several actions whose combined value is greater.

CGWS studies this coupling in a synthetic wireless uplink scheduling model. For each scheduling round, it generates a finite set of complete candidate actions and selects a compatible subset. The central question is:

> How much scheduling value can an inexpensive selection rule recover by accounting for the opportunities that each action blocks?

The project also examines two related costs: maintaining candidate relations across similar rounds, and exchanging partial information between interacting cells. These extensions retain the same action-based perspective, but introduce additional modeling assumptions.

## What is being allocated?

| Term | Meaning in this model |
|---|---|
| User equipment (UE) | A user index requiring a scheduling decision |
| Cell | A local scheduling unit |
| Slot | One discrete decision round, without an assumed real-time deadline |
| Physical resource block (PRB) | One discrete frequency-resource unit within a slot |
| PUCCH | A control-action label; its reward represents priority |
| PUSCH | A data-action label; its reward uses a synthetic rate proxy |
| SU / MU2 | An action involving one user / a pair of users |

A graph vertex represents **one complete action**, including its user group, channel type, slot, PRB interval, and reward. It does not represent a user alone. A user can appear in several alternative vertices, and one MU2 vertex contains two users. Selecting that MU2 vertex means accepting the joint action as a whole.

The candidate generator determines what can be considered. The solver cannot choose a pair or interval that was never generated. Even an optimal solution over the generated candidates is therefore conditional on that candidate set.

## From the application to an optimization question

The model separates three decisions that are easy to conflate:

1. **What combinations are allowed?** Shared users are always exclusive. In the strict condition, shared PRBs are also exclusive. Relaxed conditions permit PRB overlap and assess specified penalties.
2. **What is a combination worth?** Candidate rewards combine a rate proxy, control priority, and a correlation discount. Relaxed objectives subtract pairwise or aggregate sharing costs.
3. **How is a combination selected?** The implemented heuristics use fixed order, reward alone, or reward divided by active conflict pressure. A matrix representation supplies a separate way to enforce strict resource exclusion.

Under strict exclusion, resource-incidence constraints and a conflict graph describe the same binary feasible set. Changing that representation does not by itself improve the schedule. Changing the selection rule or relaxing a constraint can change it. The [formulation](02_formulation.md) makes these distinctions explicit before the [methods](03_methods.md) compare algorithms.

## Questions the experiments can answer

| Question | Controlled comparison | Relevant evidence |
|---|---|---|
| Does conflict pressure improve selection over reward alone? | WDR versus Weight Greedy on identical candidates and the same condition | Objective, throughput proxy, fairness, solver time |
| Does changing representation change a strict greedy schedule? | Weight Greedy versus Mask Matrix with identical weights and tie handling | Selected indices and strict feasibility |
| What changes when PRB overlap is allowed? | Strict and relaxed conditions, with rewards and penalties reported separately | Base reward, net objective, sharing, hard conflicts |
| Can repeated relations reduce construction work? | Full and incremental construction on identical candidate sequences | Matrix equality, relation evaluations, construction time |
| What does partial inter-cell information buy? | Exploratory coordination budgets and schemes | The extension's separate objective, estimated payload, modeled latency |

The first three questions are the main single-cell study. The last two examine computational and information costs. The multi-cell schemes use different local selection rules and information summaries, so their comparison does not isolate a universal advantage of one representation.

## Assumptions that shape the interpretation

The inputs are [generated synthetically](../data/README.md). User feature vectors and rate proxies are sampled once per seed and held fixed across slots; candidate resource intervals vary. There are no measured channel traces, packet queues, decoding outcomes, or traffic arrivals.

The model treats every pair of actions sharing a user as incompatible, including that user's control and data actions. This is an explicit simplifying assumption. In relaxed conditions, PRB overlap involving different-user control actions is allowed with zero pairwise penalty. That permissive rule must be considered when interpreting apparent improvements over strict exclusion.

The project implements candidate generation, condition-specific relation construction, interpretable heuristics, a small-instance hard-objective reference, and reproducible evaluation. The mathematical explanations in these documents identify standard combinatorial structures and derive properties of the implemented score. They are explanatory analysis, rather than claims of a new approximation theorem.

Results establish behavior within this model and the tested configurations. The throughput field is a synthetic rate sum, fairness is an outcome statistic, and CPU timing measures this implementation. The model does not establish physical-layer feasibility, end-to-end wireless throughput, long-term service fairness, or GPU acceleration.

Continue with the [mathematical formulation](02_formulation.md), then the [algorithm comparisons](03_methods.md). Observed results belong in the [report](../reports/README.md), with the protocol in [evaluation](04_evaluation.md).
