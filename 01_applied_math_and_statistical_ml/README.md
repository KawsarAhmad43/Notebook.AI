# Phase 01: Applied ML Math, Information Theory & Optimization

> Strictly ML-applied math: MLE vs MAP, Entropy/KL/MI, Jacobians/SVD, Conditioning, Convex Duals, and Bayesian Hyperparameter Optimization.

## Topics / Chapters

### [01.01 — Distributions, MLE vs MAP & Bayesian Updating](./01_probability_mle_map_bayes/index.html)
- **Intuition:** Loss functions are not arbitrary formulas: MSE is Gaussian MLE, Cross-Entropy is Categorical MLE, and L2 weight decay is a Gaussian MAP prior.
- **Industry:** DeepMind and quant interviews frequently ask you to derive MSE or BCE directly from MLE.
- **Exercises:** 1 tasks in `./01_probability_mle_map_bayes/exercises/`

### [01.02 — Entropy, Cross-Entropy, KL/JSD & Mutual Information](./02_information_theory_losses/index.html)
- **Intuition:** Every generative model, classifier, VAE, distillation pipeline, and RLHF KL-penalty optimizes information-theoretic divergences.
- **Industry:** Forward vs Reverse KL explains why VAEs blur, GANs drop modes, and RLHF prevents policy collapse.
- **Exercises:** 1 tasks in `./02_information_theory_losses/exercises/`

### [01.03 — Jacobians, Hessians, Conditioning & SVD](./03_matrix_calculus_and_svd/index.html)
- **Intuition:** Deep networks transform vectors through sequences of Jacobians; singular values govern gradient explosion, LoRA low-rank structure, and PCA.
- **Industry:** LoRA, PCA, LSA, and ill-conditioned regression debugging all trace directly back to singular value spectra.
- **Exercises:** 1 tasks in `./03_matrix_calculus_and_svd/exercises/`

### [01.04 — Optimization Dynamics, Lagrange Duals & Bayesian HPO (TPE)](./04_convex_and_stochastic_optimization/index.html)
- **Intuition:** Understanding convex duality (SVMs/constraints), saddle points, and smart hyperparameter search beats blind grid search by 20x compute.
- **Industry:** Teams use ASHA/Optuna for tabular & RL tuning and scaling laws + muP for large models.
- **Exercises:** 1 tasks in `./04_convex_and_stochastic_optimization/exercises/`
