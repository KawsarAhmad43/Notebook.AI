# 05.03 — Detection, Multi-Object Tracking & Segmentation (YOLO / DETR / SAM)

## 1. What You Will Learn & Real ML Problem

You deploy an object detector on an autonomous delivery robot running at 60 FPS (`16.6 ms` per frame budget). The neural network forward pass takes only `8 ms` on your GPU—yet your end-to-end pipeline runs at 18 FPS (`55 ms` per frame). Where did `47 ms` go?

You check the profiler: your post-processing **Non-Maximum Suppression (NMS)** is a Python `while` loop comparing `3,000` raw candidate boxes one-by-one on CPU (`O(N^2)` scalar operations), plus you forgot to filter by confidence threshold before NMS!

In this lesson, you will master:
- **Vectorized IoU / GIoU** and **NMS** in PyTorch (and why `O(N^2)` Python loops kill real-time FPS).
- **Feature Pyramid Networks (FPN)** for detecting tiny and huge objects simultaneously.
- **Anchor-free YOLO vs DETR** (why DETR eliminates NMS completely via Hungarian bipartite matching).
- **Multi-Object Tracking (SORT / ByteTrack)** using Kalman filters + two-stage association.
- **U-Net & SAM** (Segment Anything Model's promptable mask decoder).

---

## 2. Watch It Break (Minimal Example)

Watch two classic detection bugs: (1) passing `(cx, cy, w, h)` instead of `(x1, y1, x2, y2)` to NMS, and (2) running NMS on 5,000 raw boxes without a confidence pre-filter:

```python
import torch
from torchvision.ops import nms

# Model outputs boxes in center-format (cx, cy, w, h)
boxes_cxcywh = torch.tensor([
    [100.0, 100.0, 40.0, 40.0],
    [102.0, 101.0, 42.0, 39.0],
])
scores = torch.tensor([0.95, 0.90])

# BUG: torchvision.ops.nms expects (x1, y1, x2, y2)!
# Here x2=40 < x1=100, so box areas become negative/zero -> IoU=0 -> NEITHER box is suppressed!
keep = nms(boxes_cxcywh, scores, iou_threshold=0.5)
print("Kept indices (broken):", keep)  # tensor([0, 1]) instead of tensor([0])!
```

**Why it broke:**
`nms` computes intersection using `max(x1_a, x1_b)` and `min(x2_a, x2_b)`. When `x2 < x1`, the clamped intersection width is `0`, so IoU is `0` for every pair, and duplicate detections flood your downstream tracker!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. IoU, GIoU & Vectorized NMS

Given two boxes `A = (x1, y1, x2, y2)` and `B = (x1', y1', x2', y2')`:

```
Intersection:
  ix1 = max(x1, x1'),   iy1 = max(y1, y1')
  ix2 = min(x2, x2'),   iy2 = min(y2, y2')
  inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)

Union:
  area_A = (x2 - x1) * (y2 - y1)
  area_B = (x2' - x1') * (y2' - y1')
  union  = area_A + area_B - inter

IoU = inter / (union + 1e-7)
```

**Concrete example:**
Box `A = (0, 0, 10, 10)` (area `100`), Box `B = (5, 0, 15, 10)` (area `100`).
- Intersection = `(5, 0)` to `(10, 10)` -> `5 * 10 = 50`.
- Union = `100 + 100 - 50 = 150`.
- `IoU = 50 / 150 = 0.333`.

**Why GIoU (Generalized IoU) for training?**
If two boxes do not overlap, `IoU = 0` everywhere, so its gradient is **zero**—the network gets no signal on which direction to move the box! GIoU subtracts `(Area(C) - Union) / Area(C)` where `C` is the smallest enclosing box around `A` and `B`, giving smooth gradients even at zero overlap.

**Vectorized NMS:**
1. Pre-filter boxes with `score > conf_thresh` (cuts `8,400` YOLO boxes down to `~50`).
2. Sort remaining boxes by `score` descending.
3. Pop the top-scoring box `b_top`, compute IoU against *all* remaining boxes in **one vectorized tensor op**, and discard any box with `IoU > iou_thresh`. Repeat until empty.

---

### B. Feature Pyramid Networks (FPN)

Deep CNN/ViT stages shrink spatial resolution (`1/4 -> 1/8 -> 1/16 -> 1/32`).
- **Early maps (`1/4`):** High resolution (good for tiny pedestrians), weak semantics.
- **Late maps (`1/32`):** Strong semantics ("this is a car"), low resolution (tiny objects vanish).

FPN merges both with a **top-down pathway + lateral `1x1` connections**:
```
C5 (1/32) ──> 1x1 conv ──> P5 (detect large objects)
                             |
                             v  Upsample 2x
C4 (1/16) ──> 1x1 conv ──> (+) ──> 3x3 conv ──> P4 (detect medium objects)
                             |
                             v  Upsample 2x
C3 (1/8)  ──> 1x1 conv ──> (+) ──> 3x3 conv ──> P3 (detect small objects)
```

---

### C. Anchor-Free YOLO vs DETR

| Feature | Anchor-Free YOLO (v8/v10) | DETR (DEtection TRansformer) |
|---|---|---|
| **Prediction style** | Dense grid points predict `(l, t, r, b)` distances + class | Fixed `N=100` learned **object queries** cross-attend to image features |
| **Label assignment** | Spatial heuristics (Task-Aligned Assigner) | **Hungarian bipartite matching** (1-to-1 matching between 100 queries and GT) |
| **Needs NMS?** | Yes (except YOLOv10 dual-head) | **No!** 1-to-1 matching trains queries to output unique objects |
| **Latency profile** | Blazing fast on edge/TensorRT | Higher memory, slower convergence without Deformable attention |

---

### D. Multi-Object Tracking (SORT & ByteTrack)

Detection gives boxes per frame; **tracking** assigns consistent IDs across time:
1. **Kalman Filter Predict:** Predict each active track's next `(cx, cy, aspect_ratio, height)` using constant-velocity motion.
2. **Hungarian Association:** Build an IoU (or Re-ID cosine) cost matrix between predicted tracks and detected boxes, and solve optimal 1-to-1 assignment.
3. **ByteTrack's key trick:** Occluded pedestrians have *low* confidence scores (`0.2` instead of `0.8`). Standard SORT throws away low-score boxes before tracking, causing ID switches. **ByteTrack matches high-score boxes first, then matches remaining unmatched tracks against low-score boxes!**

---

### E. U-Net & SAM (Segment Anything Model)

- **U-Net:** Encoder-decoder with **concatenation skip connections** (`torch.cat([enc_feat, dec_feat], dim=1)`) so fine pixel boundaries from the encoder survive to the final mask.
- **SAM:** Heavy ViT image encoder runs **once** per image -> lightweight **prompt encoder** (points, boxes, text) + **2-layer mask decoder** runs in `< 10 ms` per prompt, outputting 3 masks + IoU confidence scores to handle ambiguity (e.g., clicking a shirt could mean "shirt" or "whole person").

---

## 4. Code Walkthrough

1. [`implementations/iou_and_nms.py`](implementations/iou_and_nms.py):
   - `box_iou(boxes1, boxes2)`: Computes `(N, M)` pairwise IoU using broadcasting `boxes1[:, None, :2]` and `boxes2[None, :, :2]`—zero Python loops over boxes.
   - `nms_pytorch(boxes, scores, iou_threshold)`: Sorts scores descending, iteratively pops the highest-scoring box, and masks out all remaining boxes with `IoU > iou_threshold` in one vectorized call.
   - `verify_against_torchvision()`: Tests against `torchvision.ops.nms` on random overlapping boxes.

2. [`implementations/fpn_and_bytetrack_kalman.py`](implementations/fpn_and_bytetrack_kalman.py):
   - `FPN`: Builds `1x1` lateral convs + `F.interpolate(..., mode="nearest")` top-down fusion + `3x3` anti-aliasing convs.
   - `bytetrack_associate(...)`: Demonstrates ByteTrack's two-stage high/low confidence matching using IoU cost matrices.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Interview Traps
1. **Trap: "Why is Python-loop NMS killing our 60 FPS detector?"**
   - *Reality:* Comparing `N=5,000` boxes in nested Python loops does `25,000,000` scalar comparisons on CPU. Always (a) filter by `score > conf_thresh` first, (b) cap pre-NMS candidates (e.g., `top_k=1000`), and (c) use `torchvision.ops.nms` (CUDA kernel) or TensorRT `EfficientNMS_TRT`.
2. **Trap: "Why does class-agnostic NMS vs class-aware NMS matter?"**
   - *Reality:* If a person is riding a bicycle, their bounding boxes have high IoU (`> 0.6`). Class-agnostic NMS would suppress one of them! Standard detectors run **batched/class-aware NMS** by adding `class_id * max_coord` offset to box coordinates so boxes of different classes never overlap.

### Practice Plan
1. Run the implementation scripts:
   ```bash
   python 05_computer_vision_and_transfer_learning/03_detection_tracking_segmentation/implementations/iou_and_nms.py
   python 05_computer_vision_and_transfer_learning/03_detection_tracking_segmentation/implementations/fpn_and_bytetrack_kalman.py
   ```
2. Complete `exercises/ex_01_iou_nms.py` and verify with:
   ```bash
   python 05_computer_vision_and_transfer_learning/03_detection_tracking_segmentation/exercises/verify_ex_01.py
   ```
