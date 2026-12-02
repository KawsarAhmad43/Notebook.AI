# Phase 03: Classical ML, Tabular Mastery & Causal Experimentation

> Build Linear/Logistic and CART from scratch, master XGBoost/LightGBM/CatBoost, CV & Calibration, Clustering/GMM/UMAP, A/B Testing, Bandits & Causal ML.

## Topics / Chapters

### [03.01 — Linear/Logistic Regression (From Scratch), L1/L2 & SVMs](./01_linear_models_and_svm/index.html)
- **Intuition:** Linear models are convex, fast, calibrated baselines; SVMs introduce maximum-margin geometry and the Kernel Trick.
- **Industry:** Baseline workhorse in ad CTR, credit scoring, and high-dimensional sparse text.
- **Exercises:** 1 tasks in `./01_linear_models_and_svm/exercises/`

### [03.02 — CART Decision Trees (From Scratch) & Random Forests](./02_trees_and_random_forests/index.html)
- **Intuition:** Recursive axis-aligned splits learn non-linear interactions without feature scaling; bagging slashes variance.
- **Industry:** Strong low-tuning baseline and feature-interaction probe.
- **Exercises:** 1 tasks in `./02_trees_and_random_forests/exercises/`

### [03.03 — XGBoost (2nd-Order), LightGBM (GOSS/EFB) & CatBoost](./03_gradient_boosting_gbdt/index.html)
- **Intuition:** GBDTs fit trees sequentially to functional gradients; 2nd-order Taylor approximations and histogram binning dominate tabular ML.
- **Industry:** 80%+ of structured tabular industry models run on LightGBM, XGBoost, or CatBoost.
- **Exercises:** 1 tasks in `./03_gradient_boosting_gbdt/exercises/`

### [03.04 — CV Strategies, Metrics (ROC vs PR-AUC) & Calibration](./04_validation_metrics_calibration/index.html)
- **Intuition:** Wrong CV splits or uncalibrated probabilities destroy real-world ROI even when offline AUC looks good.
- **Industry:** Ad bidding and credit pricing require true calibrated probabilities, not just rank ordering.
- **Exercises:** 1 tasks in `./04_validation_metrics_calibration/exercises/`

### [03.05 — K-Means++, DBSCAN/HDBSCAN, PCA, GMMs (EM) & UMAP](./05_unsupervised_and_manifolds/index.html)
- **Intuition:** When labels are absent, clustering, Gaussian Mixture density models, and manifold projection uncover structure and outliers.
- **Industry:** Used in user segmentation, embedding topic clustering, and anomaly scoring.
- **Exercises:** 1 tasks in `./05_unsupervised_and_manifolds/exercises/`

### [03.06 — Online A/B Testing, Bandits & Causal Inference](./06_ab_testing_bandits_causal/index.html)
- **Intuition:** Correlation does not predict what happens when you intervene; online ML systems are validated by A/B tests, bandits, and causal uplift.
- **Industry:** Mandatory interview pillar at Google, Meta, Amazon, Netflix, Uber, and Booking.com.
- **Exercises:** 1 tasks in `./06_ab_testing_bandits_causal/exercises/`
