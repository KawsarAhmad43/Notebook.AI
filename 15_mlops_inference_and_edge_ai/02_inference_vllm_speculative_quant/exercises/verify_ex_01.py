"""Verification suite for Exercise 15.2.1."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex_01_paged_and_speculative as ex


class TestInferenceExercises(unittest.TestCase):
    def test_kv_cache_bytes_llama3_70b(self) -> None:
        # 80 layers, 8 GQA KV heads, head_dim=128, FP16 (2 bytes) -> 327,680 bytes/token
        b = ex.kv_cache_bytes_per_token(80, 8, 128, bytes_per_elem=2)
        self.assertEqual(b, 327680)

    def test_speculative_speedup(self) -> None:
        s = ex.speculative_speedup(expected_accepted_tokens=3.5, gamma=5, draft_to_target_cost_ratio=0.05)
        self.assertAlmostEqual(s, 4.5 / 1.25, places=5)

    def test_decode_arithmetic_intensity(self) -> None:
        # FP16 (2B), batch=1 -> 1.0 FLOP/byte
        self.assertAlmostEqual(ex.decode_arithmetic_intensity(70.0, 2.0, 1), 1.0, places=5)
        # W4A16 (0.5B), batch=64 -> 256.0 FLOPs/byte
        self.assertAlmostEqual(ex.decode_arithmetic_intensity(70.0, 0.5, 64), 256.0, places=5)

    def test_paged_allocator(self) -> None:
        alloc = ex.SimplePagedAllocator(num_blocks=10, block_size=16)
        b1 = alloc.allocate("s1", 35)  # ceil(35/16) = 3 blocks
        self.assertEqual(len(b1), 3)
        self.assertEqual(len(alloc.free_blocks), 7)

        b2 = alloc.allocate("s2", 16)  # 1 block
        self.assertEqual(len(b2), 1)
        self.assertEqual(len(alloc.free_blocks), 6)

        with self.assertRaises(MemoryError):
            alloc.allocate("s3", 128)  # needs 8 blocks, only 6 free

        alloc.free("s1")
        self.assertEqual(len(alloc.free_blocks), 9)
        b3 = alloc.allocate("s3", 128)  # now 9 free, fits!
        self.assertEqual(len(b3), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
