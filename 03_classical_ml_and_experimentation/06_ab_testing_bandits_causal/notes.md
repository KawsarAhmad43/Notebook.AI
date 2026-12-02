# 03.06 — Online A/B Testing, Bandits & Causal Inference

## First-Principles Intuition
Correlation does not predict what happens when you intervene; online ML systems are validated by A/B tests, bandits, and causal uplift.

## Core Internals
- Hypothesis testing, p-values, statistical power, MDE, peeking traps (alpha inflation), CUPED variance reduction.
- Multi-Armed & Contextual Bandits: Epsilon-Greedy, UCB1, Thompson Sampling (regret minimization).
- Causal ML: Potential Outcomes, Confounding, Propensity Score Matching, Uplift Modeling (T/X-Learner), Diff-in-Diff.

## Key Equations & Mental Checks
- `UCB_a(t) = mu_hat_a + c * sqrt(ln(t) / N_a)`

## Industry Context
Mandatory interview pillar at Google, Meta, Amazon, Netflix, Uber, and Booking.com.

## Common Interview Traps
- Stopping an A/B test early the moment p < 0.05 appears without sequential correction.

## Implementation Targets
- Thompson Sampling vs UCB1 bandit simulator + A/B power & CUPED calculator.

## Exercises
- Ex 03.6.1: Simulate 10k rounds comparing Epsilon-Greedy, UCB1, and Thompson Sampling on cumulative regret.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
