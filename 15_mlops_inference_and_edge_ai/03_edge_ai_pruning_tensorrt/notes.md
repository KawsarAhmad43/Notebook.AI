# 15.03 — Edge AI: Pruning, QAT, ONNX Fusion, TensorRT & On-Device Serving

## First-Principles Intuition
Phones, cars, drones, and browsers lack H100s; edge models require structural compression and compiled execution engines.

## Core Internals
- Unstructured vs 2:4 Structured / Channel Pruning.
- Quantization-Aware Training (QAT) via Straight-Through Estimator (STE) when PTQ degrades accuracy.
- ONNX graph constant-folding & operator fusion, TensorRT engine calibration, CoreML/ExecuTorch/llama.cpp.

## Key Equations & Mental Checks
- `2:4 Sparse Tensor Cores -> 2x theoretical MAC throughput`

## Industry Context
Critical at Apple, Qualcomm, Tesla, Meta Quest, and IoT/robotics companies.

## Common Interview Traps
- Applying unstructured 80% magnitude pruning on hardware without sparse kernel support (zero speedup!).

## Implementation Targets
- PyTorch -> ONNX export + dynamic/static INT8 quantization latency benchmark.

## Exercises
- Ex 15.3.1: Export a trained vision/NLP model to ONNX, quantize to INT8, and measure CPU speedup vs accuracy drop.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
