# Phase 03: Classical ML (Supervised, Unsupervised, Hybrid) & Experimentation

> Build every major classical model from scratch (Regression, Logistic/Softmax, k-NN, Naive Bayes, Kernel SVM, CART/RF/AdaBoost, GBDTs, Clustering, PCA/t-SNE/UMAP, Semi-Supervised Hybrid ML) plus A/B Testing & Bandits.

## Topics / Chapters

### [03.01 — Linear, Polynomial, Ridge, Lasso & ElasticNet Regression (From Scratch)](./01_linear_and_polynomial_regression/index.html)
- **Intuition:** Regression predicts continuous numbers. Building Normal Equation, Gradient Descent, Polynomial features, and L1/L2/ElasticNet from scratch teaches how weight shrinkage works.
- **Industry:** Used in pricing, demand estimation, risk scoring, and linear probes on deep embeddings.
- **Exercises:** 1 tasks in `./01_linear_and_polynomial_regression/exercises/`

### [03.02 — Logistic & Multiclass Softmax Regression (From Scratch)](./02_logistic_and_softmax_regression/index.html)
- **Intuition:** Classification outputs calibrated probabilities instead of unbounded numbers, using Sigmoid/Softmax and Cross-Entropy.
- **Industry:** Baseline classifier for ad CTR, spam filtering, credit default, and LLM output heads.
- **Exercises:** 1 tasks in `./02_logistic_and_softmax_regression/exercises/`

### [03.03 — k-Nearest Neighbors (k-NN) & Naive Bayes (Gaussian/Multinomial) From Scratch](./03_knn_and_naive_bayes/index.html)
- **Intuition:** k-NN predicts by similarity to nearby examples (zero training, lazy lookup); Naive Bayes uses Bayes' theorem with conditional independence for ultra-fast probabilistic classification.
- **Industry:** Multinomial Naive Bayes is an ultra-fast baseline for spam/text routing; k-NN powers similarity search and anomaly scoring.
- **Exercises:** 1 tasks in `./03_knn_and_naive_bayes/exercises/`

### [03.04 — Support Vector Machines: Primal Hinge & Dual Kernel SVM (From Scratch)](./04_svm_and_kernel_trick/index.html)
- **Intuition:** SVMs maximize the geometric street margin between classes; the Dual + Kernel Trick solves curved boundaries without creating infinite feature columns.
- **Industry:** Strong on small-to-medium high-dimensional datasets (bioinformatics, text, outlier boundaries).
- **Exercises:** 1 tasks in `./04_svm_and_kernel_trick/exercises/`

### [03.05 — CART Decision Trees, Random Forests & AdaBoost (From Scratch)](./05_trees_rf_and_adaboost/index.html)
- **Intuition:** Decision trees split space with readable if-else rules; Random Forests average independent trees (bagging) while AdaBoost reweights hard mistakes sequentially.
- **Industry:** Random Forests are reliable low-tuning baselines; AdaBoost bridges simple stumps and Gradient Boosting.
- **Exercises:** 1 tasks in `./05_trees_rf_and_adaboost/exercises/`

### [03.06 — Gradient Boosting, XGBoost, LightGBM & CatBoost (From Scratch)](./06_gradient_boosting_gbdt/index.html)
- **Intuition:** GBDTs fit trees sequentially to functional gradients; 2nd-order Taylor approximations and histogram binning make them the undisputed king of tabular ML.
- **Industry:** 80%+ of structured tabular industry models run on LightGBM, XGBoost, or CatBoost.
- **Exercises:** 1 tasks in `./06_gradient_boosting_gbdt/exercises/`

### [03.07 — Clustering: K-Means++, Hierarchical, DBSCAN & GMM-EM (From Scratch)](./07_clustering_kmeans_dbscan_hierarchical_gmm/index.html)
- **Intuition:** Unlabeled data groups differently depending on shape: spherical (K-Means), nested trees (Hierarchical), arbitrary density (DBSCAN), or soft elliptical probabilities (GMM-EM).
- **Industry:** Used for customer segmentation, embedding topic clustering, fraud outlier isolation, and vector quantization.
- **Exercises:** 1 tasks in `./07_clustering_kmeans_dbscan_hierarchical_gmm/exercises/`

### [03.08 — Dimensionality Reduction: PCA (SVD), LDA, t-SNE & UMAP (From Scratch)](./08_dimensionality_reduction_pca_tsne_umap/index.html)
- **Intuition:** High-dimensional vectors are slow and noisy. Linear projections (PCA/LDA) compress cleanly; non-linear manifolds (t-SNE/UMAP) visualize local neighborhoods.
- **Industry:** PCA compresses embeddings and speeds up search; t-SNE/UMAP debug clusters and LLM representation spaces.
- **Exercises:** 1 tasks in `./08_dimensionality_reduction_pca_tsne_umap/exercises/`

### [03.09 — Hybrid & Semi-Supervised ML: Pseudo-Labeling, Label Propagation & Co-Training](./09_semi_supervised_and_hybrid_ml/index.html)
- **Intuition:** Real companies have 500 labeled examples and 500,000 unlabeled ones. Hybrid/semi-supervised models combine labeled supervision with unlabeled structure.
- **Industry:** Used heavily in medical triage, fraud review queues, and domain adaptation when labeling is expensive.
- **Exercises:** 1 tasks in `./09_semi_supervised_and_hybrid_ml/exercises/`

### [03.10 — CV Strategies, Metrics, Calibration, A/B Testing & Bandits](./10_validation_calibration_and_experimentation/index.html)
- **Intuition:** Offline accuracy means nothing with wrong CV splits, uncalibrated probabilities, or bad online A/B tests.
- **Industry:** Mandatory interview pillar at Google, Meta, Amazon, Netflix, Uber, and Stripe.
- **Exercises:** 1 tasks in `./10_validation_calibration_and_experimentation/exercises/`
