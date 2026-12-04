"""Verification tests for Ex 14.2.1 (pure Python)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_gradcam_ig_shortcut as ex  # noqa: E402


def test_gradcam_and_ig_shortcut() -> None:
    # 6x6 image: top-left 2x2 is watermark (value 1.0), bottom-right 2x2 is pathology (value 0.6)
    image = [[0.1] * 6 for _ in range(6)]
    for r in range(2):
        for c in range(2):
            image[r][c] = 1.0
    for r in range(4, 6):
        for c in range(4, 6):
            image[r][c] = 0.6

    # Shortcut-infected model: saturates on top-left 2x2 sum > 1.0, ignores bottom-right
    def shortcut_model(img):
        wm_sum = sum(img[r][c] for r in range(2) for c in range(2))
        return 1.0 - max(0.0, 2.0 - wm_sum)

    # Grad-CAM test with 2 channels: ch0 activates top-left, ch1 activates bottom-right
    fmap0 = [[0.0] * 4 for _ in range(4)]
    fmap0[0][0] = 2.5
    fmap1 = [[0.0] * 4 for _ in range(4)]
    fmap1[3][3] = 2.5
    grad0 = [[1.0] * 4 for _ in range(4)]
    grad1 = [[-0.5] * 4 for _ in range(4)]  # negative gradient -> clipped by ReLU

    cam = ex.compute_gradcam([fmap0, fmap1], [grad0, grad1])
    assert cam[0][0] > 2.0, f"Expected strong activation at (0,0), got {cam[0][0]}"
    assert cam[3][3] == 0.0, f"Expected ReLU to clip negative channel at (3,3), got {cam[3][3]}"

    # Integrated Gradients with zero baseline
    baseline = [[0.0] * 6 for _ in range(6)]
    ig = ex.integrated_gradients(shortcut_model, image, baseline, steps=50)
    err = ex.check_completeness(shortcut_model, image, baseline, ig)
    assert err < 0.05, f"Completeness error too high: {err}"

    verdict = ex.diagnose_shortcut(ig, (0, 2, 0, 2), (4, 6, 4, 6))
    assert verdict == "SHORTCUT", f"Expected SHORTCUT, got {verdict}"

    # Verify black-baseline trap: if target feature is 0.0 and baseline is 0.0, IG gives 0.0
    dark_img = [[0.5] * 6 for _ in range(6)]
    dark_img[4][4] = 0.0  # dark lesion pixel
    ig_dark = ex.integrated_gradients(
        lambda im: 1.0 - im[4][4], dark_img, baseline, steps=20
    )
    assert abs(ig_dark[4][4]) < 1e-9, "Expected 0 attribution when x_i == baseline_i == 0"


if __name__ == "__main__":
    test_gradcam_and_ig_shortcut()
    print("ALL 14.02 VERIFICATION TESTS PASSED!")
