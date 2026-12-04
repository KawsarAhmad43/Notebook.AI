"""Verification suite for Exercises 00.3.1 & 00.3.2."""

import time

from ex_01_strides_and_async_stalls import (
    fast_async_epoch,
    fix_broken_view,
    predict_slice_transpose,
)


def main() -> None:
    # 1. Exact stride & contiguity prediction for (2, 3, 4)[:, :, 1:3].transpose(0, 1)
    # Initial strides: (12, 4, 1)
    # After slice [:, :, 1:3]: shape=(2, 3, 2), stride=(12, 4, 1), offset=1
    # After transpose(0, 1): shape=(3, 2, 2), stride=(4, 12, 1), offset=1, contiguous=False
    sh, st, off, contig = predict_slice_transpose((2, 3, 4), (1, 3), (0, 1))
    assert sh == (3, 2, 2), f"Expected shape (3, 2, 2), got {sh}"
    assert st == (4, 12, 1), f"Expected stride (4, 12, 1), got {st}"
    assert off == 1, f"Expected offset 1, got {off}"
    assert contig is False, "Expected is_contiguous=False"

    # Case where tensor stays contiguous: (2, 3, 4)[:, :, 0:4].transpose(0, 0)
    sh2, st2, off2, contig2 = predict_slice_transpose((2, 3, 4), (0, 4), (0, 0))
    assert sh2 == (2, 3, 4) and st2 == (12, 4, 1) and off2 == 0 and contig2 is True

    # 2. Fixing broken view via contiguous materialization
    raw = [float(i) for i in range(24)]
    buf, new_st = fix_broken_view(raw, (3, 2, 2), (4, 12, 1), offset=1, target_shape=(3, 4))
    assert len(buf) == 12
    assert new_st == (4, 1)
    # Row 0 of (3, 2, 2) with offset=1, stride=(4,12,1): indices [1, 2, 13, 14]
    assert buf[:4] == [1.0, 2.0, 13.0, 14.0], f"Unexpected materialized order: {buf[:4]}"

    # 3. Eliminating sync stalls for >= 5x speedup
    batches = [[1.0, 2.0, 3.0] for _ in range(40)]

    def slow_sync_step(b: list[float]) -> float:
        time.sleep(0.006)  # Simulates 6ms CPU-GPU sync + unpinned stall
        return sum(b) / len(b)

    def async_step(b: list[float]) -> float:
        time.sleep(0.0005)  # Simulates 0.5ms non-blocking kernel enqueue
        return sum(b) / len(b)

    def acc_fn(acc: float, val: float) -> float:
        return acc + val

    t0 = time.perf_counter()
    slow_total = 0.0
    for b in batches:
        slow_total += slow_sync_step(b)
    slow_mean = slow_total / len(batches)
    t_slow = time.perf_counter() - t0

    t0 = time.perf_counter()
    fast_mean = fast_async_epoch(batches, slow_sync_step, async_step, acc_fn)
    t_fast = time.perf_counter() - t0

    assert abs(fast_mean - slow_mean) < 1e-9, f"Mean loss mismatch: {fast_mean} vs {slow_mean}"
    speedup = t_slow / max(t_fast, 1e-9)
    print(f"Sync-stalled: {t_slow*1000:.1f} ms | Async: {t_fast*1000:.1f} ms | Speedup: {speedup:.1f}x")
    assert speedup >= 5.0, f"Expected >= 5x speedup after removing sync stalls, got {speedup:.2f}x"

    print("ALL CHECKS PASSED for Exercises 00.3.1 & 00.3.2!")


if __name__ == "__main__":
    main()
