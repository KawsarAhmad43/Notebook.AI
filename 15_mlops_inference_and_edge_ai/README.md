# Phase 15: MLOps, Distributed Training, Inference Scaling & Edge AI

> Scale training with DDP/FSDP/3D Parallelism, optimize LLM serving (PagedAttention/Speculative/Quantization), deploy Edge AI (TensorRT/Pruning), and monitor drift.

## Topics / Chapters

### [15.01 — Distributed Training: DDP, FSDP/ZeRO & 3D Parallelism](./01_distributed_training_ddp_fsdp/index.html)
- **Intuition:** 70B AdamW training needs ~1.1TB of state; scaling demands sharding across GPUs while overlapping communication with compute.
- **Industry:** Foundational infrastructure interview topic for large-model engineering.
- **Exercises:** 1 tasks in `./01_distributed_training_ddp_fsdp/exercises/`

### [15.02 — LLM Inference: PagedAttention, Speculative Decoding & Quantization](./02_inference_vllm_speculative_quant/index.html)
- **Intuition:** Naive serving wastes 70% KV-cache VRAM on fragmentation and runs at <5% GPU compute utilization during decode.
- **Industry:** Directly determines serving GPU bill and P99 latency in production AI products.
- **Exercises:** 1 tasks in `./02_inference_vllm_speculative_quant/exercises/`

### [15.03 — Edge AI: Pruning, QAT, ONNX Fusion, TensorRT & On-Device Serving](./03_edge_ai_pruning_tensorrt/index.html)
- **Intuition:** Phones, cars, drones, and browsers lack H100s; edge models require structural compression and compiled execution engines.
- **Industry:** Critical at Apple, Qualcomm, Tesla, Meta Quest, and IoT/robotics companies.
- **Exercises:** 1 tasks in `./03_edge_ai_pruning_tensorrt/exercises/`

### [15.04 — Production Serving, Feature Stores, Caching, Routing & Drift Ops](./04_production_serving_routing_drift/index.html)
- **Intuition:** Shipping a model is day 1; keeping latency low, GPU spend optimized, and detecting silent decay is day 2 through year 5.
- **Industry:** Standard Staff/Senior MLOps and Applied ML production expectation.
- **Exercises:** 1 tasks in `./04_production_serving_routing_drift/exercises/`
