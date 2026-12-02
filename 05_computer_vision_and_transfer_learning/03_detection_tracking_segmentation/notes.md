# 05.03 — Detection, Multi-Object Tracking & Segmentation (YOLO/DETR/SAM)

## First-Principles Intuition
Localization and pixel masks require multi-scale feature pyramids, IoU/NMS post-processing or Hungarian set matching, and temporal association.

## Core Internals
- IoU/GIoU, vectorized NMS, and Feature Pyramid Networks (FPN).
- Anchor-free YOLO vs DETR (Transformer queries + Hungarian bipartite matching).
- Multi-Object Tracking (SORT/ByteTrack Kalman + Hungarian association).
- U-Net and SAM (promptable mask decoder).

## Key Equations & Mental Checks
- `IoU = Area(A intersect B) / Area(A union B)`

## Industry Context
Powers autonomous driving, robotics, retail checkout, medical segmentation, and document layout parsing.

## Common Interview Traps
- Slow O(N^2) Python loop NMS bottlenecking real-time 60 FPS video inference.

## Implementation Targets
- Vectorized IoU + NMS from scratch in PyTorch verified against torchvision.ops.nms.

## Exercises
- Ex 05.3.1: Implement vectorized IoU + NMS from scratch and verify exact match with torchvision.

## Study Notes
- Record derivations, tensor shapes, benchmarks, and edge cases here while working through this topic.
