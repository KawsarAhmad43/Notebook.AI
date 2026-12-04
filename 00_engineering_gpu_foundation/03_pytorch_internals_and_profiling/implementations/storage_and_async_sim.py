"""From-scratch PyTorch Storage/View simulator + Async CUDA Pipeline simulator.

Part 1: Models PyTorch's separation between:
  - RawStorage: flat 1D memory buffer
  - TensorView: (shape, stride, storage_offset) metadata
  Demonstrates why:
  - view() fails on non-contiguous tensors (raises RuntimeError)
  - contiguous() allocates a new compact RawStorage
  - reshape() returns a view when possible, or copies silently when needed

Part 2: Models the 3-stage training step pipeline:
  - CPU data prep -> PCIe Host-to-Device transfer -> GPU kernel compute
  Shows why calling .item() every step serializes all three stages, whereas
  pin_memory=True + non_blocking=True + deferred logging overlaps them:
    T_step = max(T_cpu_prep, T_pcie_xfer, T_gpu_compute)
"""

from __future__ import annotations

import math


def c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


class RawStorage:
    """Simulates torch.UntypedStorage: a flat 1D buffer with a unique ID."""

    _next_id = 1

    def __init__(self, data: list[float]) -> None:
        self.id = RawStorage._next_id
        RawStorage._next_id += 1
        self.data = data

    def __len__(self) -> int:
        return len(self.data)


class TensorView:
    """Minimal tensor view pointing to a RawStorage."""

    def __init__(
        self,
        storage: RawStorage,
        shape: tuple[int, ...],
        stride: tuple[int, ...] | None = None,
        storage_offset: int = 0,
    ) -> None:
        self.storage = storage
        self.shape = shape
        self.stride = stride if stride is not None else c_strides(shape)
        self.storage_offset = storage_offset

    @classmethod
    def arange(cls, shape: tuple[int, ...]) -> "TensorView":
        total = math.prod(shape)
        return cls(RawStorage([float(i) for i in range(total)]), shape)

    def is_contiguous(self) -> bool:
        expected = 1
        for dim, st in zip(reversed(self.shape), reversed(self.stride)):
            if dim == 1:
                continue
            if st != expected:
                return False
            expected *= dim
        return True

    def transpose(self, dim0: int, dim1: int) -> "TensorView":
        sh = list(self.shape)
        st = list(self.stride)
        sh[dim0], sh[dim1] = sh[dim1], sh[dim0]
        st[dim0], st[dim1] = st[dim1], st[dim0]
        return TensorView(self.storage, tuple(sh), tuple(st), self.storage_offset)

    def slice_axis(self, axis: int, start: int, stop: int, step: int = 1) -> "TensorView":
        new_len = max(0, (stop - start + step - 1) // step)
        new_offset = self.storage_offset + start * self.stride[axis]
        sh = list(self.shape)
        st = list(self.stride)
        sh[axis] = new_len
        st[axis] = st[axis] * step
        return TensorView(self.storage, tuple(sh), tuple(st), new_offset)

    def _iter_flat_values(self) -> list[float]:
        out: list[float] = []

        def _walk(depth: int, offset: int) -> None:
            if depth == len(self.shape):
                out.append(self.storage.data[offset])
                return
            for i in range(self.shape[depth]):
                _walk(depth + 1, offset + i * self.stride[depth])

        _walk(0, self.storage_offset)
        return out

    def contiguous(self) -> "TensorView":
        if self.is_contiguous() and self.storage_offset == 0 and len(self.storage) == math.prod(self.shape):
            return self
        return TensorView(RawStorage(self._iter_flat_values()), self.shape)

    def view(self, new_shape: tuple[int, ...]) -> "TensorView":
        if math.prod(new_shape) != math.prod(self.shape):
            raise RuntimeError(f"Shape {new_shape} invalid for input of size {math.prod(self.shape)}")
        if not self.is_contiguous():
            raise RuntimeError(
                f"view size is not compatible with input tensor's size and stride "
                f"(shape={self.shape}, stride={self.stride}). Use .reshape() or .contiguous().view()."
            )
        return TensorView(self.storage, new_shape, c_strides(new_shape), self.storage_offset)

    def reshape(self, new_shape: tuple[int, ...]) -> "TensorView":
        if self.is_contiguous():
            return self.view(new_shape)
        return self.contiguous().view(new_shape)


def simulate_training_epoch(
    num_steps: int,
    t_cpu_ms: float,
    t_pcie_ms: float,
    t_gpu_ms: float,
    sync_every_step: bool,
    pinned_memory: bool,
) -> float:
    """Return total simulated epoch time in milliseconds.

    - Unpinned pageable memory adds ~2.0x PCIe staging overhead (CPU -> pinned staging -> DMA).
    - Calling .item() every step (`sync_every_step=True`) drains the CUDA stream each step,
      preventing CPU/PCIe/GPU overlap: step_time = t_cpu + t_pcie_eff + t_gpu.
    - Async non-blocking pipeline (`sync_every_step=False`) overlaps stages across steps:
      steady-state step_time = max(t_cpu, t_pcie_eff, t_gpu).
    """
    t_pcie_eff = t_pcie_ms if pinned_memory else t_pcie_ms * 2.0
    if sync_every_step:
        return num_steps * (t_cpu_ms + t_pcie_eff + t_gpu_ms)
    # 1st step pays startup fill; steady state runs at max(stages)
    steady = max(t_cpu_ms, t_pcie_eff, t_gpu_ms)
    return (t_cpu_ms + t_pcie_eff + t_gpu_ms) + max(0, num_steps - 1) * steady


def demo() -> None:
    x = TensorView.arange((2, 3, 4))
    print("Original x:", x.shape, "stride:", x.stride, "contiguous:", x.is_contiguous(), "storage_id:", x.storage.id)

    # Slice + transpose
    s = x.slice_axis(2, 1, 3).transpose(0, 1)  # shape (3, 2, 2)
    print("Sliced+Transposed s:", s.shape, "stride:", s.stride, "offset:", s.storage_offset, "contiguous:", s.is_contiguous())
    print("  shares storage with x?", s.storage.id == x.storage.id)

    try:
        s.view((-1,))
    except RuntimeError as exc:
        print("  s.view(...) failed as expected:", exc)

    s_contig = s.contiguous()
    print("  s.contiguous() new storage_id:", s_contig.storage.id, "stride:", s_contig.stride)

    slow_ms = simulate_training_epoch(100, t_cpu_ms=4.0, t_pcie_ms=3.0, t_gpu_ms=5.0, sync_every_step=True, pinned_memory=False)
    fast_ms = simulate_training_epoch(100, t_cpu_ms=4.0, t_pcie_ms=3.0, t_gpu_ms=5.0, sync_every_step=False, pinned_memory=True)
    print(f"\n100-step epoch: stalled={slow_ms:.1f} ms | async+pinned={fast_ms:.1f} ms | speedup={slow_ms/fast_ms:.2f}x")


if __name__ == "__main__":
    demo()
