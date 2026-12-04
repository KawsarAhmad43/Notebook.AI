"""Production OpenAI Triton Fused Softmax Kernel + PyTorch Parity Check.

Fuses row-wise Softmax into a single GPU kernel:
  - One Triton program instance (`tl.program_id(0)`) handles one row.
  - Loads the entire row into fast on-chip SRAM/registers once (`tl.load`).
  - Computes max, subtract, exp, sum, and divide in SRAM.
  - Writes the normalized row back to HBM once (`tl.store`).

This cuts HBM memory traffic from ~10 passes (unfused PyTorch ops) down to
2 passes (1 read + 1 write). Gracefully reports if torch/triton/CUDA are absent.
"""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    torch = None  # type: ignore[assignment]
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _fused_softmax_kernel(
        output_ptr,
        input_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Single HBM read into SRAM/registers; mask out-of-bounds to -inf
        row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))

        # Numerically stable softmax purely in SRAM/registers
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator

        # Single HBM write
        out_row_start_ptr = output_ptr + row_idx * output_row_stride
        tl.store(out_row_start_ptr + col_offsets, softmax_output, mask=mask)


    def triton_softmax(x: "torch.Tensor") -> "torch.Tensor":
        assert x.ndim == 2 and x.is_cuda, "Input must be a 2D CUDA tensor"
        n_rows, n_cols = x.shape
        block_size = triton.next_power_of_2(n_cols)
        out = torch.empty_like(x)
        _fused_softmax_kernel[(n_rows,)](
            out,
            x,
            x.stride(0),
            out.stride(0),
            n_cols,
            BLOCK_SIZE=block_size,
        )
        return out


def main() -> None:
    if not HAS_TRITON:
        print("OpenAI Triton (and/or PyTorch) is not installed in this environment.")
        print("On Linux + NVIDIA GPU, install with `pip install torch triton` to run the live GPU kernel.")
        print("Use `roofline_and_tiled_softmax.py` in this folder for the CPU-executable tiled simulator.")
        return

    if not torch.cuda.is_available():
        print("CUDA GPU not detected; Triton kernels require an NVIDIA/AMD GPU.")
        return

    torch.manual_seed(0)
    x = torch.randn(1024, 768, device="cuda", dtype=torch.float32)
    y_triton = triton_softmax(x)
    y_torch = torch.softmax(x, dim=-1)
    max_diff = (y_triton - y_torch).abs().max().item()
    print(f"Triton vs torch.softmax max abs diff: {max_diff:.2e}")
    assert torch.allclose(y_triton, y_torch, atol=1e-6)


if __name__ == "__main__":
    main()
