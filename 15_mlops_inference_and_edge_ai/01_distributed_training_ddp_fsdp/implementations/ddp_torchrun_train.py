"""
Production-Pattern PyTorch DDP Training Script (launched via torchrun).

Usage (2 GPUs with NCCL):
    torchrun --nproc_per_node=2 ddp_torchrun_train.py --backend nccl

Usage (2 CPU processes with Gloo for local testing):
    torchrun --nproc_per_node=2 ddp_torchrun_train.py --backend gloo

Key production patterns demonstrated:
1. Rank/Local-Rank initialization via environment variables set by torchrun.
2. DistributedSampler with set_epoch() so every epoch shuffles differently.
3. Gradient accumulation with model.no_sync() to avoid redundant AllReduces.
4. Rank-0-only logging and checkpoint saving (plus dist.barrier() sync).
"""

import argparse
import os
from contextlib import nullcontext

try:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, TensorDataset
    from torch.utils.data.distributed import DistributedSampler
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def setup_distributed(backend: str) -> tuple[int, int, int]:
    """Initialize process group and return (rank, local_rank, world_size)."""
    dist.init_process_group(backend=backend)
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def build_tiny_model(d_model: int = 256) -> "nn.Module":
    return nn.Sequential(
        nn.Linear(d_model, d_model * 4),
        nn.GELU(),
        nn.Linear(d_model * 4, d_model),
    )


def train(args: argparse.Namespace) -> None:
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required to run ddp_torchrun_train.py.")

    rank, local_rank, world_size = setup_distributed(args.backend)
    device = torch.device(f"cuda:{local_rank}" if args.backend == "nccl" else "cpu")

    # Deterministic init across ranks so all replicas start with identical weights
    torch.manual_seed(42)
    model = build_tiny_model().to(device)
    ddp_model = DDP(model, device_ids=[local_rank] if args.backend == "nccl" else None)

    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=3e-4)
    loss_fn = nn.MSELoss()

    # Synthetic dataset
    x = torch.randn(512, 256)
    y = torch.randn(512, 256)
    dataset = TensorDataset(x, y)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)  # Crucial: changes shard shuffle order each epoch
        ddp_model.train()
        optimizer.zero_grad(set_to_none=True)

        for step, (bx, by) in enumerate(loader):
            bx, by = bx.to(device), by.to(device)
            is_sync_step = ((step + 1) % args.grad_accum == 0) or ((step + 1) == len(loader))

            # Skip Ring-AllReduce on intermediate micro-steps to save network bandwidth
            sync_ctx = nullcontext() if is_sync_step else ddp_model.no_sync()
            with sync_ctx:
                preds = ddp_model(bx)
                loss = loss_fn(preds, by) / args.grad_accum
                loss.backward()

            if is_sync_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        if rank == 0:
            print(f"[Epoch {epoch + 1}/{args.epochs}] last_loss={loss.item() * args.grad_accum:.4f}")

    # Rank-0-only checkpointing
    if rank == 0 and args.save_path:
        torch.save(ddp_model.module.state_dict(), args.save_path)
        print(f"Saved checkpoint to {args.save_path}")

    dist.barrier()
    dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyTorch DDP torchrun reference script")
    parser.add_argument("--backend", type=str, default="gloo", choices=["nccl", "gloo"])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--save-path", type=str, default="")
    return parser.parse_args()


if __name__ == "__main__":
    if not TORCH_AVAILABLE:
        print("PyTorch not installed in this environment. Install torch and run via torchrun.")
    else:
        train(parse_args())
