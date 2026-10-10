# Local reasoning and global coordination: research findings

[Main mathematical argument](../docs/10_local_reasoning_and_global_coordination.md) · [Boundary experiments](message_geometry/README.md) · [Complete schedules](adaptive_scheduling/README.md)

The research question is: **Why do some large scheduling problems need only local reasoning, while some smaller problems require global coordination?**

In the studied resource chain, the answer is the range of boundary influence. Convex resource penalties allow neighboring choices to interact. Some sequences of reward tables erase that influence; other sequences preserve it. This distinction is visible in exact conditional values and can be converted into decision certificates.

## Completed results

| Result | What was established |
|---|---|
| Sufficient message content | Counts and their conditional value profiles solve the private-user, anonymous-cost chain exactly. A fixed first-marginal price can reverse a root decision. |
| A measure of information range | Projective diameter quantifies normalized message dependence. The two arm diameters bound the root-advantage envelope width. |
| Joint forgetting | An explicit robust two-block construction has individual diameters 0.44 but joint diameter zero, even where the older fixed-block-state criterion is impossible. |
| Probabilistic localization | A positive-probability batch reset gives an exponential influence tail. The single-root sufficient radius is independent of total size; a simultaneous all-block guarantee adds a logarithmic size factor. |
| Same-model nonlocality | For every K, two chains of 2K+3 blocks share the root's K-window yet have opposite advantages of magnitude 0.05. This gives a local-information lower bound. |
| Complete schedules | Adaptive conditioned intervals preserve an optimal completion. Capped-radius choices have a cumulative, instance-specific objective-loss certificate. |
| GNN mechanism | Message content, information reach and update approximation are distinct requirements. A finite-depth local network inherits the indistinguishability lower bound; approximate shared updates have a conditional error-accumulation bound. |

The matrix and dynamic-programming tools have established predecessors. The work here is their explicit specialization to resource scheduling, with constructive positive and negative examples and checked algorithmic consequences. Novelty beyond this model has not been established.

## What the experiments add

For mixed penalties on 513-block chains with broad uniform rewards, all 48 balanced root trials have numerically zero boundary uncertainty at radius eight. With near-equal rewards at the same size and radius, none does. The observation is distribution-specific and does not define a universal eight-block cutoff.

Under stronger penalties, numerically rank-one segments occur in 9, 74, 216 and 256 of 256 broad-reward trials at lengths 1, 2, 4 and 8. The fixed-single-state criterion finds none. This supports the richer message-profile mechanism, while the explicit theorem supplies a separate conservative probability bound.

On 192 parameterized complete-schedule instances, adaptive inference matches the exact dynamic program. Caps two and four improve on full-objective marginal greedy in 190 cases and tie in two. They have no general approximation-ratio claim, and increasing the cap does not make every run's regret decrease. The dedicated exact DP is faster on this chain; the local algorithm supplies interpretable information and loss certificates.

## Reading the conclusion correctly

Locality is not the same as centralized computational tractability. These chains remain easy for full dynamic programming even when the root needs distant information. A low mean observation radius can also hide one necessary full-chain decision.

Likewise, exact local-message expressibility does not establish learned-GNN training or generalization. No neural model is trained in these experiments. The completed result is a mathematical and algorithmic study of when messages have enough information, what they must retain, and how uncertainty affects scheduling loss.

The controlled model has private users, anonymous finite load penalties and chain separators. Cross-block user identities, heterogeneous interference and loopy graphs require further analysis. Those are limits of the result, not assumptions silently covered by it.

This research stage was checked with 62 tests, including independent exhaustive and complete-schedule checks. A separate [rational verifier](../experiments/verify_locality_theory.py) checks the displayed two-block matrices and nonlocal conditional values exactly. The numerical studies retain seeds and source fingerprints, and use ordinary floating point without outward rounding. Earlier path and wireless baseline evidence remains available through the [study index](coverage.md).
