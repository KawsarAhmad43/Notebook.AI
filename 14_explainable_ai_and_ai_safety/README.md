# Phase 14: Explainable AI (XAI), Mechanistic Interpretability & AI Safety

> Master SHAP/LIME, Grad-CAM/Integrated Gradients, Mechanistic Interpretability (Superposition, SAEs, Logit Lens), Fairness, and Agent Red-Teaming.

## Topics / Chapters

### [14.01 — Tabular XAI: Permutation Traps, PDP/ICE, LIME & TreeSHAP](./01_tabular_xai_shap_lime/index.html)
- **Intuition:** Banking, insurance, and healthcare require faithful local and global explanations—and naive feature importance lies under collinearity.
- **Industry:** Required by model risk committees (SR 11-7) in financial and clinical ML.
- **Exercises:** 1 tasks in `./01_tabular_xai_shap_lime/exercises/`

### [14.02 — Deep Learning XAI: Grad-CAM, Integrated Gradients & Attention Rollout](./02_vision_xai_gradcam_ig/index.html)
- **Intuition:** High test accuracy can mask 'Clever Hans' shortcuts where a classifier reads hospital watermarks instead of pathology.
- **Industry:** Mandatory audit step in medical imaging and safety-critical perception.
- **Exercises:** 1 tasks in `./02_vision_xai_gradcam_ig/exercises/`

### [14.03 — Mechanistic Interpretability (Superposition, SAEs & Logit Lens)](./03_mechanistic_interpretability/index.html)
- **Intuition:** Instead of treating LLMs as black boxes, mechanistic interpretability reverse-engineers human-readable features and causal circuits inside weights.
- **Industry:** Core frontier safety research track at Google DeepMind and Anthropic.
- **Exercises:** 1 tasks in `./03_mechanistic_interpretability/exercises/`

### [14.04 — Algorithmic Fairness, AI Security & Agent Red-Teaming](./04_fairness_security_redteaming/index.html)
- **Intuition:** Models deployed without fairness audits and adversarial red-teaming leak PII, obey hidden prompt injections, and amplify bias.
- **Industry:** Mandatory enterprise security sign-off before releasing customer-facing agents.
- **Exercises:** 1 tasks in `./04_fairness_security_redteaming/exercises/`
