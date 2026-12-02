# 03.05 — K-Means++, DBSCAN/HDBSCAN, PCA, GMMs (EM) & UMAP

## First-Principles Intuition
When labels are absent, clustering, Gaussian Mixture density models, and manifold projection uncover structure and outliers.

## Core Internals
- K-Means++ initialization & spherical geometry.
- DBSCAN/HDBSCAN density-connected clusters + noise rejection.
- Gaussian Mixture Models & Expectation-Maximization (E-step responsibilities, M-step updates).
- PCA (SVD) vs t-SNE vs UMAP (local vs global structure distortion).

## Key Equations & Mental Checks
- `EM updates: gamma_nk = pi_k N(x_n|mu_k,Sigma_k) / sum_j ...`

## Industry Context
Used in user segmentation, embedding topic clustering, and anomaly scoring.

## Common Interview Traps
- Interpreting distances between distant clusters on a t-SNE or UMAP 2D plot literally.

## Implementation Targets
- From-scratch NumPy K-Means++, SVD-PCA, and 2D GMM-EM.

## Exercises
- Ex 03.5.1: Implement K-Means++, PCA (via SVD), and GMM-EM from scratch in NumPy.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
