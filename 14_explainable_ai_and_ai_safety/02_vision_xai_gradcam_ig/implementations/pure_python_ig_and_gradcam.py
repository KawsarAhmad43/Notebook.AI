"""From-scratch Vision XAI in pure Python (zero external dependencies).

Implements:
1. Tiny 2D Conv + ReLU + GAP + Linear network with analytical Grad-CAM.
2. Integrated Gradients (Riemann sum) with Completeness verification.
3. Attention Rollout across multi-layer attention matrices.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

Grid2D = List[List[float]]


def conv2d_valid_relu(
    image: Grid2D,
    kernels: List[Grid2D],
    bias: List[float],
) -> List[Grid2D]:
    """Apply 3x3 valid convolution + ReLU over an HxW image for C channels."""
    h, w = len(image), len(image[0])
    out_channels: List[Grid2D] = []
    for c, kernel in enumerate(kernels):
        kh, kw = len(kernel), len(kernel[0])
        oh, ow = h - kh + 1, w - kw + 1
        fmap: Grid2D = []
        for i in range(oh):
            row: List[float] = []
            for j in range(ow):
                val = bias[c]
                for ki in range(kh):
                    for kj in range(kw):
                        val += image[i + ki][j + kj] * kernel[ki][kj]
                row.append(max(0.0, val))
            fmap.append(row)
        out_channels.append(fmap)
    return out_channels


def forward_cnn(
    image: Grid2D,
    kernels: List[Grid2D],
    conv_bias: List[float],
    head_weights: List[float],
    head_bias: float,
) -> Tuple[float, List[Grid2D]]:
    """Forward pass: Conv2d+ReLU -> Global Avg Pool -> Linear logit."""
    fmaps = conv2d_valid_relu(image, kernels, conv_bias)
    c_count = len(fmaps)
    oh, ow = len(fmaps[0]), len(fmaps[0][0])
    hw = oh * ow
    logit = head_bias
    for c in range(c_count):
        gap_c = sum(fmaps[c][i][j] for i in range(oh) for j in range(ow)) / hw
        logit += head_weights[c] * gap_c
    return logit, fmaps


def compute_gradcam_2d(
    fmaps: List[Grid2D],
    head_weights: List[float],
) -> Grid2D:
    """Compute exact Grad-CAM for a GAP + Linear head over Conv feature maps.

    Because logit = sum_c w_c * (1/HW) * sum_{i,j} A^c_{ij},
    d(logit)/d(A^c_{ij}) = w_c / (HW), so alpha_c = w_c / (HW).
    """
    c_count = len(fmaps)
    oh, ow = len(fmaps[0]), len(fmaps[0][0])
    hw = oh * ow

    cam: Grid2D = [[0.0] * ow for _ in range(oh)]
    for c in range(c_count):
        alpha_c = head_weights[c] / hw
        for i in range(oh):
            for j in range(ow):
                cam[i][j] += alpha_c * fmaps[c][i][j]

    # Apply ReLU to keep only positive class-supporting evidence
    return [[max(0.0, cam[i][j]) for j in range(ow)] for i in range(oh)]


def integrated_gradients_2d(
    model_fn: Callable[[Grid2D], float],
    image: Grid2D,
    baseline: Grid2D,
    steps: int = 50,
    eps: float = 1e-4,
) -> Grid2D:
    """Compute Integrated Gradients via m-step Riemann sum + central differences."""
    h, w = len(image), len(image[0])
    grad_accum: Grid2D = [[0.0] * w for _ in range(h)]

    for k in range(1, steps + 1):
        alpha = k / steps
        interp = [
            [baseline[i][j] + alpha * (image[i][j] - baseline[i][j]) for j in range(w)]
            for i in range(h)
        ]
        for i in range(h):
            for j in range(w):
                orig = interp[i][j]
                interp[i][j] = orig + eps
                f_plus = model_fn(interp)
                interp[i][j] = orig - eps
                f_minus = model_fn(interp)
                interp[i][j] = orig
                grad_accum[i][j] += (f_plus - f_minus) / (2.0 * eps)

    return [
        [(image[i][j] - baseline[i][j]) * (grad_accum[i][j] / steps) for j in range(w)]
        for i in range(h)
    ]


def attention_rollout(
    layer_attentions: Sequence[List[List[float]]],
    residual_weight: float = 0.5,
) -> List[List[float]]:
    """Compute Attention Rollout R_L = prod_l (w * A_l + (1 - w) * I), row-normalized."""
    n = len(layer_attentions[0])
    rollout = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for attn in layer_attentions:
        # Mix with identity for residual connection and row-normalize
        aug: List[List[float]] = []
        for i in range(n):
            row = [
                residual_weight * attn[i][j] + (1.0 - residual_weight) * (1.0 if i == j else 0.0)
                for j in range(n)
            ]
            row_sum = sum(row)
            aug.append([v / row_sum for v in row])

        # Matrix multiply: next_rollout = aug @ rollout
        next_rollout = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                next_rollout[i][j] = sum(aug[i][k] * rollout[k][j] for k in range(n))
        rollout = next_rollout

    return rollout


def main() -> None:
    # Synthetic 8x8 "X-ray": lung lesion at bottom-right (rows 5-6, cols 5-6),
    # hospital "PORTABLE" watermark shortcut at top-left (rows 0-1, cols 0-1).
    image: Grid2D = [[0.1] * 8 for _ in range(8)]
    # Watermark shortcut (bright 1.0)
    image[0][0] = image[0][1] = image[1][0] = image[1][1] = 1.0
    # Mild lung opacity (0.5)
    image[5][5] = image[5][6] = image[6][5] = image[6][6] = 0.5

    # Channel 0 detects bright 2x2+ corners; Channel 1 is neutral
    k0 = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
    k1 = [[0.0, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.0]]
    kernels = [k0, k1]
    conv_bias = [-1.5, 0.0]
    head_weights = [4.0, 0.5]
    head_bias = -0.2

    def model_fn(img: Grid2D) -> float:
        logit, _ = forward_cnn(img, kernels, conv_bias, head_weights, head_bias)
        return logit

    logit, fmaps = forward_cnn(image, kernels, conv_bias, head_weights, head_bias)
    cam = compute_gradcam_2d(fmaps, head_weights)
    print(f"Predicted logit: {logit:.4f}")
    print("Grad-CAM (6x6) top-left corner vs bottom-right:")
    print(f"  top-left[0][0] = {cam[0][0]:.4f}  |  bottom-right[4][4] = {cam[4][4]:.4f}")

    baseline: Grid2D = [[0.0] * 8 for _ in range(8)]
    ig = integrated_gradients_2d(model_fn, image, baseline, steps=60)
    ig_sum = sum(ig[i][j] for i in range(8) for j in range(8))
    fx_diff = model_fn(image) - model_fn(baseline)
    print("\nIntegrated Gradients Completeness check:")
    print(f"  sum(IG) = {ig_sum:.4f} | F(x) - F(x') = {fx_diff:.4f}")
    print(f"  IG at watermark (0,0) = {ig[0][0]:.4f} | IG at lung (5,5) = {ig[5][5]:.4f}")

    # Attention Rollout over 2 layers, 3 tokens ([CLS], patch1, patch2)
    a1 = [[0.5, 0.4, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]]
    a2 = [[0.4, 0.5, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8]]
    rollout = attention_rollout([a1, a2])
    print("\nAttention Rollout [CLS] row:", [round(v, 4) for v in rollout[0]])


if __name__ == "__main__":
    main()
