"""Production PyTorch stride inspection, async CUDA pipeline & torch.profiler.

Demonstrates:
  1. Checking tensor.storage().data_ptr(), stride(), is_contiguous().
  2. Comparing a stalled loop (unpinned memory + .item() sync every step)
     against an optimized loop (pin_memory=True, non_blocking=True, deferred logging).
  3. Capturing a torch.profiler trace separating CPU, memory, and CUDA time.

Gracefully reports if PyTorch is not installed in the current environment.
"""

from __future__ import annotations

import time

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def inspect_tensor_storage() -> None:
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    y = x[:, :, 1:3].transpose(0, 1)
    print("x:", x.shape, "stride:", x.stride(), "contiguous:", x.is_contiguous(), "ptr:", x.untyped_storage().data_ptr())
    print("y:", y.shape, "stride:", y.stride(), "contiguous:", y.is_contiguous(), "ptr:", y.untyped_storage().data_ptr())
    z = y.contiguous()
    print("z (contiguous):", z.shape, "stride:", z.stride(), "ptr:", z.untyped_storage().data_ptr())


def benchmark_training_loops() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"Running PyTorch benchmark on device={device}")

    data = torch.randn(2048, 256)
    targets = torch.randint(0, 10, (2048,))
    ds = TensorDataset(data, targets)

    model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 10)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    # 1. Stalled loop: unpinned + blocking transfer + .item() sync every step
    slow_loader = DataLoader(ds, batch_size=64, pin_memory=False)
    t0 = time.perf_counter()
    for xb, yb in slow_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        _ = loss.item()  # Forces CPU-GPU sync every single batch!
    if use_cuda:
        torch.cuda.synchronize()
    t_slow = time.perf_counter() - t0

    # 2. Async loop: pin_memory + non_blocking + accumulate loss on device
    fast_loader = DataLoader(ds, batch_size=64, pin_memory=use_cuda)
    running_loss = torch.zeros((), device=device)
    t0 = time.perf_counter()
    for xb, yb in fast_loader:
        xb = xb.to(device, non_blocking=use_cuda)
        yb = yb.to(device, non_blocking=use_cuda)
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        running_loss += loss.detach()  # Stays on GPU, zero CPU sync!
    _ = running_loss.item()  # Single sync at end of epoch
    t_fast = time.perf_counter() - t0

    print(f"Stalled loop: {t_slow*1000:.2f} ms | Async loop: {t_fast*1000:.2f} ms")


def run_profiler_demo() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    model = nn.Linear(256, 256).to(device)
    x = torch.randn(128, 256, device=device)

    with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
        for _ in range(5):
            y = model(x).sum()
            y.backward()

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=6))


def main() -> None:
    if not HAS_TORCH:
        print("PyTorch is not installed in this Python environment.")
        print("Install it with `pip install torch` to run live PyTorch & profiler demos.")
        return
    inspect_tensor_storage()
    benchmark_training_loops()
    run_profiler_demo()


if __name__ == "__main__":
    main()
