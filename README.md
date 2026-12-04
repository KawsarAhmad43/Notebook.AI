# Complete AI/ML Architect & Engineer Master Curriculum (17 Phases, 73 Topics)
# Complete AI/ML Architect & Engineer Master Curriculum (18 Phases, 82 Topics)

> **Goal:** Zero-blind-spot engineering and research mastery across the full modern AI/ML landscape — prepared for interviews and production systems at **Google DeepMind, OpenAI, Anthropic, Meta FAIR, NVIDIA, FAANG, Quant/Fintech, and frontier AI startups**.

---

## Visual Portal & Live Tracker
- Open **[index.html](./index.html)** in any browser for the interactive roadmap, career-path filter, and clickable topic study pages.
- See **[CAREER_PATHS.md](./CAREER_PATHS.md)** for role-by-role readiness mapping across 8 industry tracks.
- See **[PROGRESS.md](./PROGRESS.md)** for the live synced checklist.

---

## Complete 17-Phase Sequential Architecture
## Complete 18-Phase Sequential Architecture

| Phase | Folder | Focus Area | Topics |
| :--- | :--- | :--- | :--- |
| **00** | `00_engineering_gpu_foundation/` | **Engineering, Tensor Memory & GPU/Triton** | Reproducible Setup, NumPy Strides/`einsum`, PyTorch Profiling, GPU Roofline & Triton Kernels |
| **01** | `01_applied_math_and_statistical_ml/` | **Applied ML Math, Info Theory & Optimization** | Probability/MLE/MAP/Bayes, Entropy/KL/MI, Matrix Calc & SVD, Convex Opt & Bayesian HPO |
| **02** | `02_data_engineering_and_datacentric_ai/` | **Data Engineering, Leakage & Data-Centric AI** | Polars/DuckDB, 4 Leakage Types, Missingness/Imbalance, OOF/ASOF Features, Web Dedup & Active Learning |
| **03** | `03_classical_ml_and_experimentation/` | **Classical ML, Tabular & Causal Experimentation** | Linear/Logistic/SVM, CART & RF, XGBoost/LightGBM/CatBoost, CV & Calibration, Clustering/PCA/GMM/UMAP, A/B Testing/Bandits/Causal |
| **04** | `04_deep_learning_and_model_making/` | **Deep Learning Core & Custom Model Making** | Autograd from Scratch, Custom `nn.Module` & $\mu$P, AdamW & Schedules, Batch/Layer/RMSNorm, BF16 AMP & `torch.compile` |
| **05** | `05_computer_vision_and_transfer_learning/` | **Computer Vision, Deep Transfer Learning & 3D** | `im2col` Conv2d, ResNet/ConvNeXt/ViT, YOLO/DETR/Tracking/SAM, Deep Transfer/SimCLR/DINO/MAE/Distillation, 3D/NeRF/3DGS |
| **06** | `06_nlp_and_sequence_models/` | **NLP Foundations, IR & Sequence Modeling** | Byte-Level BPE/WordPiece/Unigram, BM25/Word2Vec/NER/Bi-Cross-Encoders, RNN/LSTM/BPTT, Scaled Dot-Product Attention |
| **07** | `07_transformers_and_llm_architecture/` | **Transformers & LLM Model Making (From Scratch)** | Pre-Norm/SwiGLU/RoPE, KV-Cache/GQA/MLA/FlashAttention, MoE/Mamba/Chinchilla, Mini-GPT & Test-Time Compute (PRM/MCTS) |
| **08** | `08_generative_ai_diffusion_speech_video/` | **Generative AI Beyond Text** | VAEs (ELBO) & WGAN, Diffusion (DDPM/DDIM/LDM/CFG/Flow Matching), CLIP & VLMs, Speech (ASR/TTS/Codecs) & Video DiT |
| **09** | `09_reinforcement_learning_and_robotics/` | **Reinforcement Learning & Embodied AI** | MDPs/Bellman/SARSA/Q-Learning, DQN/Double/Dueling, REINFORCE/GAE/PPO, SAC & MARL, World Models & Embodied VLA |
| **10** | `10_llm_finetuning_and_alignment/` | **LLM Fine-Tuning, Post-Training & Alignment** | SFT `-100` Masking & Packing, LoRA/QLoRA/DoRA & Model Merging, RLHF/DPO/GRPO, Synthetic Data & LLM-as-a-Judge |
| **11** | `11_rag_and_search_systems/` | **RAG, Enterprise Search & Knowledge Systems** | HNSW/IVF-PQ/Binary Quant, Hybrid BM25+Dense+RRF/ColBERT/HyDE, GraphRAG & ColPali, RAG Evals & Enterprise ACLs |
| **12** | `12_agentic_ai_and_autonomous_systems/` | **Agentic AI & Autonomous Multi-Agent Systems** | Constrained Decoding FSMs & ACI, ReAct/Plan-Execute/Reflexion, Agent Memory & Prefix Caching, Multi-Agent Graphs/MCP/A2A, Coding/Browser Agents & Pass^k |
| **13** | `13_specialized_industry_ml/` | **RecSys, Search Ranking, Time Series & GNNs** | Two-Tower Retrieval/DLRM/NDCG, Temporal CV/TFT/Chronos/Anomaly Detection, Graph Neural Networks (GCN/GraphSAGE/GAT) |
| **14** | `14_explainable_ai_and_ai_safety/` | **Explainable AI (XAI), Mech Interp & Safety** | TreeSHAP/LIME/PDP, Grad-CAM/Integrated Gradients, Superposition/SAEs/Logit Lens, Fairness, Prompt Injection & Red-Teaming |
| **15** | `15_mlops_inference_and_edge_ai/` | **MLOps, Distributed Training, Inference & Edge AI** | DDP/FSDP/ZeRO/3D Parallelism, vLLM/PagedAttention/Speculative/Quantization, Edge Pruning/QAT/TensorRT/ExecuTorch, Feature Stores/Caching/Drift |
| **16** | `16_system_design_and_interview_mastery/` | **ML System Design & Interview Mastery** | 7-Step Principal Framework & Scale Math, 10 End-to-End Blueprints, Timed 45-Min From-Scratch Drills & Flagship Capstone |
| **17** | `17_frontier_ai_and_staff_architect/` | **Frontier AI, AutoML, Quantum ML & Staff Mastery** | AutoML & NAS (Stacking/FLAML/DARTS), Quantum ML (Statevectors/VQC/Parameter-Shift), Conformal Prediction, Continual/Federated/DP-SGD, AI FinOps & Incident Forensics |


## Run The centralize UI renderer

```bash
python .agents/skills/curriculum-mentor/scripts/studio.py
```

```bash
http://127.0.0.1:8765/index.html
```
