"""Automated verification for Exercise 08.4.1 (Log-Mel, CTC & RVQ)."""

import torch
from ex_01_mel_ctc_and_rvq import (
    compute_log_mel,
    ctc_greedy_decode,
    rvq_ste_quantize,
)


def test_log_mel_shape_and_finiteness() -> None:
    wave = torch.randn(2, 16000)
    fb = torch.rand(80, 201)
    mel = compute_log_mel(wave, fb, n_fft=400, hop_length=160)
    expected_frames = (16000 - 400) // 160 + 1  # 98
    assert mel.shape == (2, 80, expected_frames), f"Expected (2,80,{expected_frames}), got {mel.shape}"
    assert torch.isfinite(mel).all(), "Log-mel contains NaN or Inf!"
    print("[PASS] test_log_mel_shape_and_finiteness")


def test_ctc_greedy_decode() -> None:
    assert ctc_greedy_decode([1, 1, 0, 1, 2, 2], blank_id=0) == [1, 1, 2]
    assert ctc_greedy_decode([0, 0, 0], blank_id=0) == []
    assert ctc_greedy_decode([3, 3, 3, 2, 0, 0, 2, 1], blank_id=0) == [3, 2, 2, 1]
    print("[PASS] test_ctc_greedy_decode")


def test_rvq_ste_and_error_reduction() -> None:
    torch.manual_seed(0)
    z_e = torch.randn(2, 16, 8, requires_grad=True)
    codebooks = [torch.randn(32, 8) * (0.5 ** i) for i in range(4)]

    z_q1, idx1 = rvq_ste_quantize(z_e, codebooks[:1])
    z_q4, idx4 = rvq_ste_quantize(z_e, codebooks)
    assert z_q4.shape == z_e.shape
    assert len(idx4) == 4

    mse1 = (z_e - z_q1).pow(2).mean().item()
    mse4 = (z_e - z_q4).pow(2).mean().item()
    assert mse4 <= mse1 + 1e-6, f"Expected 4-stage RVQ MSE ({mse4:.4f}) <= 1-stage ({mse1:.4f})"

    z_q4.sum().backward()
    assert z_e.grad is not None, "STE must pass gradients to z_e!"
    print("[PASS] test_rvq_ste_and_error_reduction")


if __name__ == "__main__":
    test_log_mel_shape_and_finiteness()
    test_ctc_greedy_decode()
    test_rvq_ste_and_error_reduction()
    print("All Ex 08.4.1 checks passed!")
