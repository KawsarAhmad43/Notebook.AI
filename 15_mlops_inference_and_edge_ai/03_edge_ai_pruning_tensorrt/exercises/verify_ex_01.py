"""Verification suite for Exercise 15.3.1."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_pruning_qat_folding as ex


class TestEdgeAIExercises(unittest.TestCase):
    def test_2_4_mask(self) -> None:
        w = [0.1, -0.9, 0.5, -0.2, 0.8, 0.05, -0.7, 0.01]
        p = ex.apply_2_4_mask(w)
        self.assertEqual(p, [0.0, -0.9, 0.5, 0.0, 0.8, 0.0, -0.7, 0.0])
        # Verify exactly 2 zeros per 4-element block
        for i in range(0, len(p), 4):
            self.assertEqual(sum(1 for v in p[i : i + 4] if v == 0.0), 2)

    def test_fold_conv_bn_channel(self) -> None:
        w_c = [1.2, -0.4, 0.7]
        b_c = 0.25
        gamma, beta, mean, var, eps = 1.5, -0.3, 0.2, 0.8, 1e-5
        wf, bf = ex.fold_conv_bn_channel(w_c, b_c, gamma, beta, mean, var, eps)

        x = [0.5, -1.1, 2.0]
        conv_out = sum(wi * xi for wi, xi in zip(w_c, x)) + b_c
        bn_out = gamma * (conv_out - mean) / math.sqrt(var + eps) + beta
        folded_out = sum(wi * xi for wi, xi in zip(wf, x)) + bf
        self.assertAlmostEqual(bn_out, folded_out, places=10)

    def test_ste_quantize_step(self) -> None:
        # Inside range
        x_hat, g_in = ex.ste_quantize_step(0.505, grad_out=2.5, scale=0.1, q_min=-127, q_max=127)
        self.assertAlmostEqual(x_hat, 0.5, places=6)
        self.assertEqual(g_in, 2.5)

        # Clipped outside range -> STE gradient must be 0.0
        x_hat_clip, g_in_clip = ex.ste_quantize_step(20.0, grad_out=2.5, scale=0.1, q_min=-127, q_max=127)
        self.assertAlmostEqual(x_hat_clip, 12.7, places=6)
        self.assertEqual(g_in_clip, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
