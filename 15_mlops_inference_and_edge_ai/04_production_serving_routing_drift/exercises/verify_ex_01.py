"""Verification suite for Exercise 15.4.1."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_drift_and_routing as ex


class TestProductionServingExercises(unittest.TestCase):
    def test_percentile(self) -> None:
        samples = [float(i) for i in range(1, 101)]
        self.assertEqual(ex.compute_percentile(samples, 50), 50.0)
        self.assertEqual(ex.compute_percentile(samples, 95), 95.0)
        self.assertEqual(ex.compute_percentile(samples, 99), 99.0)

    def test_cosine_sim(self) -> None:
        self.assertAlmostEqual(ex.cosine_sim([1.0, 0.0], [1.0, 0.0]), 1.0, places=6)
        self.assertAlmostEqual(ex.cosine_sim([1.0, 0.0], [0.0, 1.0]), 0.0, places=6)
        self.assertEqual(ex.cosine_sim([0.0, 0.0], [1.0, 2.0]), 0.0)

    def test_psi_from_probs(self) -> None:
        # Identical distributions -> PSI = 0.0
        p = [0.25, 0.25, 0.25, 0.25]
        self.assertAlmostEqual(ex.compute_psi_from_probs(p, p), 0.0, places=6)

        # Shifted distribution -> significant PSI > 0.25
        q = [0.05, 0.15, 0.30, 0.50]
        psi = ex.compute_psi_from_probs(p, q)
        self.assertGreater(psi, 0.25)

    def test_route_cascade_cost(self) -> None:
        # 4 requests: 3 handled by small (>=0.85), 1 escalated (<0.85)
        confs = [0.90, 0.95, 0.60, 0.88]
        total, savings = ex.route_cascade_cost(confs, threshold=0.85, small_cost=1.0, large_cost=10.0)
        # total = 4 * 1.0 + 1 * 10.0 = 14.0 vs 40.0 baseline -> 65% savings
        self.assertAlmostEqual(total, 14.0, places=5)
        self.assertAlmostEqual(savings, 0.65, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
