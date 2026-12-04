"""
Exercise 05.3.1: Vectorized Pairwise IoU & NMS in PyTorch.

Complete the TODOs below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    TODO 1: Compute pairwise IoU between boxes1 (N, 4) and boxes2 (M, 4)
    in (x1, y1, x2, y2) format without Python loops.

    Hints:
      1. Compute area1 (N,) and area2 (M,) using (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0).
      2. Use broadcasting [:, None, :2] and [None, :, :2] with torch.maximum for top-left (lt),
         and torch.minimum on 2: for bottom-right (rb).
      3. wh = (rb - lt).clamp(min=0), inter = wh[:, :, 0] * wh[:, :, 1].
      4. union = area1[:, None] + area2[None, :] - inter.
      5. Return inter / (union + 1e-7).
    """
    raise NotImplementedError("Implement vectorized box_iou")


def nms_pytorch(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5
) -> torch.Tensor:
    """
    TODO 2: Implement Non-Maximum Suppression using your vectorized box_iou.

    Hints:
      1. Handle empty boxes: return torch.empty((0,), dtype=torch.long, device=boxes.device).
      2. Sort scores descending: order = torch.argsort(scores, descending=True).
      3. Loop while order.numel() > 0:
         - Append order[0] to keep list.
         - If order.numel() == 1, break.
         - Compute IoU of boxes[order[0]].unsqueeze(0) against boxes[order[1:]].
         - Keep only indices in order[1:] where IoU <= iou_threshold.
      4. Return torch.stack(keep).
    """
    raise NotImplementedError("Implement nms_pytorch")
