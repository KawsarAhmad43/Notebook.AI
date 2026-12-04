# Phase 17: Frontier AI, AutoML, Quantum ML & Staff Architect Mastery

> Master AutoML & Neural Architecture Search (NAS), Quantum Machine Learning from scratch, Conformal Prediction, Continual/Federated/Private ML, AI FinOps, and Paper-to-Code.

## Topics / Chapters

### [17.01 — AutoML & Neural Architecture Search (Stacking, FLAML & DARTS)](./01_automl_and_neural_architecture_search/index.html)
- **Intuition:** Manual tuning and hand-crafted layers waste weeks. AutoML automates multi-layer model stacking; DARTS searches neural architectures via continuous relaxation.
- **Industry:** AutoGluon/FLAML set strong tabular baselines in hours; hardware-aware NAS designed MobileNetV3 and EfficientNet.
- **Exercises:** 1 tasks in `./01_automl_and_neural_architecture_search/exercises/`

### [17.02 — Quantum Machine Learning: Statevectors, VQCs & Quantum Kernels (From Scratch)](./02_quantum_machine_learning/index.html)
- **Intuition:** Quantum ML maps data into exponentially large Hilbert spaces via qubits and entanglement, optimizing Parameterized Quantum Circuits with exact Parameter-Shift gradients.
- **Industry:** Niche frontier research at Google Quantum AI, IBM Quantum, and Xanadu (PennyLane); rarely asked in standard ML interviews.
- **Exercises:** 1 tasks in `./02_quantum_machine_learning/exercises/`

### [17.03 — Uncertainty Quantification & Conformal Prediction Guarantees](./03_uncertainty_and_conformal_prediction/index.html)
- **Intuition:** Point predictions lie in high-stakes domains. Conformal Prediction wraps ANY model to produce finite-sample, distribution-free prediction sets with guaranteed coverage.
- **Industry:** Used in clinical diagnosis, autonomous safety envelopes, and financial risk bounds where false confidence is unacceptable.
- **Exercises:** 1 tasks in `./03_uncertainty_and_conformal_prediction/exercises/`

### [17.04 — Continual Learning (EWC), Federated Learning (FedAvg) & Differential Privacy](./04_continual_federated_and_private_ml/index.html)
- **Intuition:** Production models must learn new tasks without forgetting old ones, train across private hospitals/phones without centralizing data, and protect user privacy mathematically.
- **Industry:** Powers Google Gboard next-word prediction, Apple on-device personalization, and multi-hospital medical AI.
- **Exercises:** 1 tasks in `./04_continual_federated_and_private_ml/exercises/`

### [17.05 — AI FinOps, Production Incident Forensics & Paper-to-Code Protocol](./05_ai_finops_incidents_and_paper_to_code/index.html)
- **Intuition:** Principal Engineers own unit economics, debug silent 3 AM production incidents systematically, and turn brand-new research papers into verified code in hours.
- **Industry:** Separates Staff/Principal AI Architects from pure algorithm builders.
- **Exercises:** 1 tasks in `./05_ai_finops_incidents_and_paper_to_code/exercises/`
