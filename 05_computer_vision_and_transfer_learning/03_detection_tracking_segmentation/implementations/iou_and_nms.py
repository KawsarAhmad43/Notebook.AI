"""Vectorized pairwise IoU and NMS from scratch in PyTorch, verified against torchvision."""

from __future__ import annotations

import torch


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """Compute area of boxes in (x1, y1, x2, y2) format. Shape: (N, 4) -> (N,)."""
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Vectorized pairwise IoU between two sets of (x1, y1, x2, y2) boxes.
    Args:
        boxes1: (N, 4)
        boxes2: (M, 4)
    Returns:
        iou: (N, M)
    """
    area1 = box_area(boxes1)  # (N,)
    area2 = box_area(boxes2)  # (M,)

    # Broadcast to (N, M, 2)
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])

    wh = (rb - lt).clamp(min=0)  # (N, M, 2)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N, M)
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-7)


def nms_pytorch(
    boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.5
) -> torch.Tensor:
    """
    Non-Maximum Suppression using vectorized IoU.
    Args:
        boxes: (N, 4) in (x1, y1, x2, y2) format
        scores: (N,)
        iou_threshold: float
    Returns:
        keep: 1D LongTensor of kept box indices, sorted by descending score.
    """
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)

    order = torch.argsort(scores, descending=True)
    keep: list[torch.Tensor] = []

    while order.numel() > 0:
        idx = order[0]
        keep.append(idx)
        if order.numel() == 1:
            break

        rest = order[1:]
        ious = box_iou(boxes[idx].unsqueeze(0), boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]

    return torch.stack(keep)


def verify_against_torchvision() -> None:
    """Compare custom nms_pytorch against torchvision.ops.nms."""
    try:
        from torchvision.ops import nms as tv_nms
    except ImportError:
        print("torchvision not installed; running standalone sanity check.")
        boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [50.0, 50.0, 60.0, 60.0]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        keep = nms_pytorch(boxes, scores, iou_threshold=0.5)
        assert torch.equal(keep, torch.tensor([0, 2]))
        print("Standalone NMS sanity check passed:", keep)
        return

    torch.manual_seed(42)
    n = 200
    x1y1 = torch.rand(n, 2) * 100.0
    wh = torch.rand(n, 2) * 30.0 + 5.0
    boxes = torch.cat([x1y1, x1y1 + wh], dim=1)
    scores = torch.rand(n)

    for thresh in (0.3, 0.5, 0.7):
        keep_custom = nms_pytorch(boxes, scores, iou_threshold=thresh)
        keep_tv = tv_nms(boxes, scores, iou_threshold=thresh)
        assert torch.equal(keep_custom, keep_tv), f"Mismatch at thresh={thresh}"
        print(f"thresh={thresh} | kept={len(keep_custom)} boxes | exact match with torchvision.ops.nms")


if __name__ == "__main__":
    verify_against_torchvision()
