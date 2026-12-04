"""Ex 14.2.1: Implement Grad-CAM and Integrated Gradients to catch a shortcut.

Complete the 4 TODO functions below, then run:
    python verify_ex_01.py
"""

from __future__ import annotations

from typing import Callable, List, Tuple

Grid2D = List[List[float]]


def compute_gradcam(
    fmaps: List[Grid2D],
    channel_grads: List[Grid2D],
) -> Grid2D:
    """Compute ReLU-masked Grad-CAM from feature maps A and gradients dY/dA.

    Args:
        fmaps: List of C feature maps, each HxW.
        channel_grads: List of C gradient maps, each HxW.

    Returns:
        HxW Grad-CAM heatmap with ReLU applied.
    """
    # TODO:
    # 1. For each channel c, compute alpha_c = mean(channel_grads[c]) over all H*W cells.
    # 2. Initialize HxW cam = 0.0, accumulate cam[i][j] += alpha_c * fmaps[c][i][j].
    # 3. Apply max(0.0, cam[i][j]) elementwise and return.
    raise NotImplementedError


def integrated_gradients(
    model_fn: Callable[[Grid2D], float],
    image: Grid2D,
    baseline: Grid2D,
    steps: int = 50,
    eps: float = 1e-4,
) -> Grid2D:
    """Compute Integrated Gradients over `steps` Riemann points using central diffs."""
    # TODO:
    # 1. Initialize HxW grad_accum to 0.0.
    # 2. For k in range(1, steps + 1):
    #    - alpha = k / steps
    #    - interp[i][j] = baseline[i][j] + alpha * (image[i][j] - baseline[i][j])
    #    - For each pixel (i, j), estimate dF/d(interp[i][j]) via central difference:
    #      (model_fn(interp with +eps) - model_fn(interp with -eps)) / (2 * eps)
    #    - Accumulate into grad_accum[i][j]
    # 3. Return (image[i][j] - baseline[i][j]) * (grad_accum[i][j] / steps).
    raise NotImplementedError


def check_completeness(
    model_fn: Callable[[Grid2D], float],
    image: Grid2D,
    baseline: Grid2D,
    ig_map: Grid2D,
) -> float:
    """Return absolute Completeness error: |sum(ig_map) - (F(image) - F(baseline))|."""
    # TODO: Compute sum of all cells in ig_map and compare to model_fn(image) - model_fn(baseline).
    raise NotImplementedError


def diagnose_shortcut(
    heatmap: Grid2D,
    watermark_box: Tuple[int, int, int, int],
    pathology_box: Tuple[int, int, int, int],
) -> str:
    """Compare mean attribution in watermark_box vs pathology_box.

    Each box is (r_start, r_end, c_start, c_end) with exclusive end indices.
    Return "SHORTCUT" if watermark mean > pathology mean, else "PATHOLOGY".
    """
    # TODO: Compute mean absolute attribution inside each box and compare.
    raise NotImplementedError
