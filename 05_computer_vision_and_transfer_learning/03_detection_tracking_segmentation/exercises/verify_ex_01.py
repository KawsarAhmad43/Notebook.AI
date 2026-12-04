"""Verification script for Exercise 05.3.1 (Vectorized IoU + NMS)."""

from __future__ import annotations

import torch

from ex_01_iou_nms import box_iou, nms_pytorch


def _ref_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = torch.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = torch.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = torch.minimum(boxes[i, 3], boxes[rest, 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-7)
        order = rest[iou <= iou_threshold]
    return torch.stack(keep)


def run_tests() -> None:
    # 1. IoU unit checks
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])
    iou = box_iou(a, b)
    assert iou.shape == (2, 2), f"Expected (2, 2), got {iou.shape}"
    assert torch.isclose(iou[0, 0], torch.tensor(1.0), atol=1e-5)
    assert torch.isclose(iou[0, 1], torch.tensor(1.0 / 3.0), atol=1e-5)
    assert torch.isclose(iou[1, 0], torch.tensor(0.0), atol=1e-5)

    # 2. Empty input check
    empty_keep = nms_pytorch(torch.empty((0, 4)), torch.empty((0,)), 0.5)
    assert empty_keep.numel() == 0

    # 3. Random boxes vs reference & torchvision.ops.nms
    torch.manual_seed(99)
    xy = torch.rand(150, 2) * 100.0
    wh = torch.rand(150, 2) * 25.0 + 5.0
    boxes = torch.cat([xy, xy + wh], dim=1)
    scores = torch.rand(150)

    has_tv = False
    try:
        from torchvision.ops import nms as tv_nms

        has_tv = True
    except ImportError:
        pass

    for thresh in (0.3, 0.5, 0.7):
        keep_user = nms_pytorch(boxes, scores, iou_threshold=thresh)
        keep_ref = _ref_nms(boxes, scores, iou_threshold=thresh)
        assert torch.equal(keep_user, keep_ref), f"Mismatch with ref at thresh={thresh}"
        if has_tv:
            keep_tv = tv_nms(boxes, scores, iou_threshold=thresh)
            assert torch.equal(keep_user, keep_tv), f"Mismatch with torchvision at thresh={thresh}"

    print("ALL TESTS PASSED for Ex 05.3.1 (Vectorized IoU + NMS)!")


if __name__ == "__main__":
    run_tests()
