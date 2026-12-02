# 13.03 — Graph Neural Networks (GCN, GraphSAGE, GAT)

## First-Principles Intuition
Fraud rings, social graphs, supply chains, and molecules encode signal in edge topology that flat tabular features miss.

## Core Internals
- Message Passing: Aggregate(neighbors) -> Update(node).
- GCN (normalized adjacency) vs GraphSAGE (inductive neighbor sampling) vs GAT (attention-weighted neighbors).
- Over-smoothing in deep GNNs and Heterogeneous graphs.

## Key Equations & Mental Checks
- `h_v^{(l+1)} = sigma(W * AGG({h_u^{(l)} : u in N(v) U {v}}))`

## Industry Context
Used in Stripe/PayPal fraud rings, Uber Eats ETA, and DeepMind AlphaFold/GNoME.

## Common Interview Traps
- Training full-batch GCN on billion-edge graphs instead of GraphSAGE mini-batch neighbor sampling.

## Implementation Targets
- From-scratch PyTorch GCN/GraphSAGE message passing layer on a synthetic fraud ring graph.

## Exercises
- Ex 13.3.1: Build a 2-layer GraphSAGE/GAT fraud classifier in PyTorch and outperform tabular-only baselines.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
