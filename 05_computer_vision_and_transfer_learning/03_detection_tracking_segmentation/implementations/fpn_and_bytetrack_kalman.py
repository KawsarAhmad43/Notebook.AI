"""Feature Pyramid Network (FPN) and ByteTrack two-stage IoU association demo."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from iou_and_nms import box_iou


class FPN(nn.Module):
    """Minimal Feature Pyramid Network fusing C3, C4, C5 into P3, P4, P5."""

    def __init__(self, in_channels_list: list[int], out_channels: int = 256) -> None:
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_list]
        )
        self.output_convs = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1) for _ in in_channels_list]
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        # features: [C3 (1/8), C4 (1/16), C5 (1/32)]
        laterals = [lat(f) for lat, f in zip(self.lateral_convs, features)]

        # Top-down pathway: fuse P5 -> P4 -> P3
        for i in range(len(laterals) - 1, 0, -1):
            upsampled = F.interpolate(laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest")
            laterals[i - 1] = laterals[i - 1] + upsampled

        return [conv(lat) for conv, lat in zip(self.output_convs, laterals)]


def greedy_iou_match(
    tracks: torch.Tensor, detections: torch.Tensor, iou_thresh: float = 0.3
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy bipartite matching on IoU matrix (stands in for Hungarian linear_sum_assignment)."""
    if len(tracks) == 0 or len(detections) == 0:
        return [], list(range(len(tracks))), list(range(len(detections)))

    iou_mat = box_iou(tracks, detections)
    matches: list[tuple[int, int]] = []
    used_t: set[int] = set()
    used_d: set[int] = set()

    flat_indices = torch.argsort(iou_mat.flatten(), descending=True)
    num_d = detections.shape[0]
    for flat_idx in flat_indices.tolist():
        t_idx, d_idx = divmod(flat_idx, num_d)
        if iou_mat[t_idx, d_idx].item() < iou_thresh:
            break
        if t_idx not in used_t and d_idx not in used_d:
            matches.append((t_idx, d_idx))
            used_t.add(t_idx)
            used_d.add(d_idx)

    unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
    unmatched_d = [j for j in range(len(detections)) if j not in used_d]
    return matches, unmatched_t, unmatched_d


def bytetrack_associate(
    tracks: torch.Tensor,
    det_boxes: torch.Tensor,
    det_scores: torch.Tensor,
    high_thresh: float = 0.6,
    low_thresh: float = 0.1,
) -> None:
    """Demonstrate ByteTrack's 2-stage association (high-score then low-score detections)."""
    high_mask = det_scores >= high_thresh
    low_mask = (det_scores >= low_thresh) & (~high_mask)

    high_boxes = det_boxes[high_mask]
    low_boxes = det_boxes[low_mask]

    # Stage 1: match active tracks with high-confidence detections
    m1, unmatched_tracks, _ = greedy_iou_match(tracks, high_boxes, iou_thresh=0.3)

    # Stage 2: rescue occluded tracks using remaining low-confidence detections
    rem_tracks = tracks[unmatched_tracks] if unmatched_tracks else torch.empty((0, 4))
    m2, still_unmatched, _ = greedy_iou_match(rem_tracks, low_boxes, iou_thresh=0.3)

    print(
        f"Stage 1 (high-conf) matches: {len(m1)} | "
        f"Stage 2 (low-conf rescued) matches: {len(m2)} | "
        f"Lost tracks: {len(still_unmatched)}"
    )


if __name__ == "__main__":
    fpn = FPN([512, 1024, 2048], out_channels=256)
    c3, c4, c5 = torch.randn(2, 512, 64, 64), torch.randn(2, 1024, 32, 32), torch.randn(2, 2048, 16, 16)
    p3, p4, p5 = fpn([c3, c4, c5])
    print("FPN outputs:", [p.shape for p in (p3, p4, p5)])

    tracks = torch.tensor([[0.0, 0.0, 20.0, 20.0], [50.0, 50.0, 70.0, 70.0]])
    dets = torch.tensor([[1.0, 1.0, 21.0, 21.0], [51.0, 51.0, 71.0, 71.0]])
    scores = torch.tensor([0.92, 0.25])  # Track 1 is occluded -> low confidence
    bytetrack_associate(tracks, dets, scores)
