"""
PyTorch Quantization Benchmark Pattern (FP32/FP16 vs Dynamic INT8 vs Simulated W4A16).

Run:
    python quant_benchmark_pytorch.py
"""

import time

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def simulate_w4a16_weight(w: "torch.Tensor", group_size: int = 128) -> "torch.Tensor":
    """Fake-quantize a 2D weight tensor to 4-bit affine per-group (AWQ/GPTQ style)."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    groups = w.view(out_f, -1, group_size)
    w_min = groups.min(dim=-1, keepdim=True).values
    w_max = groups.max(dim=-1, keepdim=True).values
    scale = (w_max - w_min).clamp(min=1e-8) / 15.0
    zp = torch.round(-w_min / scale)
    q = torch.clamp(torch.round(groups / scale) + zp, 0, 15)
    deq = (scale * (q - zp)).view(out_f, -1)[:, :in_f]
    return deq


def benchmark_model() -> None:
    torch.manual_seed(0)
    model_fp32 = nn.Sequential(
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    ).eval()

    x = torch.randn(16, 1024)
    with torch.no_grad():
        ref_out = model_fp32(x)

    # 1. FP32 latency
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            _ = model_fp32(x)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    # 2. Dynamic INT8 (CPU-friendly W8A8)
    model_int8 = torch.ao.quantization.quantize_dynamic(
        model_fp32, {nn.Linear}, dtype=torch.qint8
    )
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            int8_out = model_int8(x)
    int8_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    int8_mse = torch.mean((ref_out - int8_out) ** 2).item()

    # 3. Simulated W4A16 error check
    model_w4 = nn.Sequential(
        nn.Linear(1024, 4096),
        nn.GELU(),
        nn.Linear(4096, 1024),
    ).eval()
    model_w4.load_state_dict(model_fp32.state_dict())
    with torch.no_grad():
        for m in model_w4:
            if isinstance(m, nn.Linear):
                m.weight.copy_(simulate_w4a16_weight(m.weight, group_size=128))
        w4_out = model_w4(x)
    w4_mse = torch.mean((ref_out - w4_out) ** 2).item()

    print(f"FP32 : {fp32_ms:.2f} ms/iter | MSE=0.00e+00")
    print(f"INT8 : {int8_ms:.2f} ms/iter | MSE={int8_mse:.2e}")
    print(f"W4A16: (simulated error) | MSE={w4_mse:.2e}")


if __name__ == "__main__":
    if not TORCH_AVAILABLE:
        print("PyTorch not installed. Run inference_simulator.py for pure-Python benchmarks.")
    else:
        benchmark_model()
