# 14.01 — Tabular XAI: Permutation Traps, PDP/ICE, LIME & TreeSHAP

## First-Principles Intuition
Banking, insurance, and healthcare require faithful local and global explanations—and naive feature importance lies under collinearity.

## Core Internals
- Impurity & Permutation Importance failure under correlated features.
- PDP vs ICE plots (exposing opposite subgroup trends).
- LIME local surrogate perturbations vs SHAP cooperative game theory (TreeSHAP polynomial-time exact algorithm).

## Key Equations & Mental Checks
- `phi_i = sum_{S subset F\{i}} |S|!(|F|-|S|-1)!/|F|! [f(S U {i}) - f(S)]`

## Industry Context
Required by model risk committees (SR 11-7) in financial and clinical ML.

## Common Interview Traps
- Reporting default Gini split importance on correlated features as causal explanation.

## Implementation Targets
- Exact 4-feature Shapley calculator + LightGBM TreeSHAP vs LIME comparison.

## Exercises
- Ex 14.1.1: Implement exact Shapley values from scratch and expose a correlated-feature importance trap.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
