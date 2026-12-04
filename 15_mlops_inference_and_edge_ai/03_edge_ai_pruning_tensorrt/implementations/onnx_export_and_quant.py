"""
Production PyTorch -> ONNX Export & ONNX Runtime INT8 Quantization Benchmark.

Requires: torch, onnx, onnxruntime
Run:
    python onnx_export_and_quant.py
"""

import tempfile
import time
from pathlib import Path

try:
    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from onnxruntime.quantization import QuantType, quantize_dynamic
    DEPS_AVAILABLE = True
except ImportError:
    DEPS_AVAILABLE = False


class TinyEdgeNet(nn.Module if DEPS_AVAILABLE else object):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, 10),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.net(x)


def run_benchmark() -> None:
    torch.manual_seed(0)
    model = TinyEdgeNet().eval()
    dummy_input = torch.randn(1, 3, 64, 64)

    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "edge_fp32.onnx"
        int8_path = Path(tmpdir) / "edge_int8.onnx"

        # 1. Export to ONNX with dynamic batch size
        torch.onnx.export(
            model,
            dummy_input,
            str(fp32_path),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
        )

        # 2. Dynamic INT8 quantization
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )

        # 3. Benchmark ONNX Runtime CPU sessions
        x_np = dummy_input.numpy().astype(np.float32)
        for label, path in [("ONNX FP32", fp32_path), ("ONNX INT8", int8_path)]:
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            t0 = time.perf_counter()
            for _ in range(100):
                out = sess.run(None, {"image": x_np})[0]
            ms = (time.perf_counter() - t0) * 1000.0 / 100.0
            size_kb = path.stat().st_size / 1024.0
            print(f"{label:<12}: {ms:.3f} ms/iter | size={size_kb:.1f} KB | out_shape={out.shape}")


if __name__ == "__main__":
    if not DEPS_AVAILABLE:
        print("Install torch, onnx, and onnxruntime to run this benchmark.")
        print("You can run edge_compression_sim.py without external dependencies.")
    else:
        run_benchmark()
