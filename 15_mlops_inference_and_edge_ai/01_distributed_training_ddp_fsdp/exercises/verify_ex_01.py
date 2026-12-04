"""Verification suite for Exercise 15.1.1 (ex_01_vram_calculator.py)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_vram_calculator as ex


class TestVRAMCalculator(unittest.TestCase):
    def test_7b_ddp_8_gpus(self) -> None:
        res = ex.estimate_static_vram_gb(7.0, "ddp", dp_size=8)
        # 7e9 * 16 / 1024^3 = 104.308 GB
        self.assertAlmostEqual(res["weights_gb"], 13.0385, places=2)
        self.assertAlmostEqual(res["grads_gb"], 13.0385, places=2)
        self.assertAlmostEqual(res["optimizer_gb"], 78.231, places=2)
        self.assertAlmostEqual(res["total_static_gb"], 104.308, places=2)

    def test_70b_zero3_64_gpus(self) -> None:
        res = ex.estimate_static_vram_gb(70.0, "zero3", dp_size=64)
        # 70e9 * 16 / 64 / 1024^3 = 16.298 GB
        self.assertAlmostEqual(res["total_static_gb"], 16.298, places=2)

    def test_3d_parallelism_70b(self) -> None:
        # 70B with TP=8, PP=4, DP=2 (ZeRO-1)
        res = ex.estimate_static_vram_gb(70.0, "zero1", dp_size=2, tp_size=8, pp_size=4)
        # local_params = 70e9 / 32 = 2.1875e9
        # bytes/param = 2 + 2 + 12/2 = 10 -> 21.875e9 / 1024^3 = 20.373 GB
        self.assertAlmostEqual(res["total_static_gb"], 20.373, places=2)

    def test_comm_volume_zero2_vs_zero3(self) -> None:
        c2 = ex.estimate_dp_comm_gb(7.0, "zero2", dp_size=8)
        c3 = ex.estimate_dp_comm_gb(7.0, "zero3", dp_size=8)
        # ZeRO-3 communicates 1.5x ZeRO-2
        self.assertAlmostEqual(c3 / c2, 1.5, places=4)
        self.assertAlmostEqual(c2, 2.0 * (7 / 8) * (7e9 * 2 / (1024 ** 3)), places=2)

    def test_pipeline_bubble(self) -> None:
        self.assertEqual(ex.pipeline_bubble_fraction(1, 16), 0.0)
        self.assertAlmostEqual(ex.pipeline_bubble_fraction(4, 32), 3 / 35, places=5)

    def test_recommend_strategy(self) -> None:
        # 7B on 8x 80GB H100: DDP is 104.3 + 12 = 116.3 (OOM), ZeRO-1 is 13+13+9.78+12 = 47.8 (Fits!)
        self.assertEqual(ex.recommend_strategy(7.0, num_gpus=8, gpu_vram_gb=80.0, activation_gb=12.0), "zero1")
        # 1B on 8x 80GB: DDP is 14.9 + 12 = 26.9 (Fits!)
        self.assertEqual(ex.recommend_strategy(1.0, num_gpus=8, gpu_vram_gb=80.0, activation_gb=12.0), "ddp")
        # 70B on 64x 80GB: ZeRO-3 is 16.3 + 12 = 28.3 (Fits!)
        self.assertEqual(ex.recommend_strategy(70.0, num_gpus=64, gpu_vram_gb=80.0, activation_gb=12.0), "zero3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
