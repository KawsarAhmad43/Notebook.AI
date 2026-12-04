"""
Exercise 15.2.1 — KV-Cache Math, PagedAttention, Speculative Speedup & Roofline.

Complete the 4 functions/methods marked with TODO, then run:
    python verify_ex_01.py
"""

import math


def kv_cache_bytes_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
    """
    Compute exact KV-cache bytes required per token for one sequence.

    Hint:
    Each token stores BOTH Key and Value tensors across all layers and KV heads:
    2 * num_layers * num_kv_heads * head_dim * bytes_per_elem
    """
    # TODO: Return exact bytes per token
    raise NotImplementedError("Complete kv_cache_bytes_per_token")


def speculative_speedup(
    expected_accepted_tokens: float,
    gamma: int,
    draft_to_target_cost_ratio: float,
) -> float:
    """
    Compute theoretical Speculative Decoding speedup:
    Speedup = (1 + E[accepted]) / (1 + c * gamma)
    """
    # TODO: Return theoretical speedup
    raise NotImplementedError("Complete speculative_speedup")


def decode_arithmetic_intensity(
    params_billions: float,
    weight_bytes_per_param: float,
    batch_size: int,
) -> float:
    """
    Compute Decode Arithmetic Intensity (FLOPs / Byte) for a given batch size.

    Hints:
    - Decode FLOPs for `batch_size` tokens ~ 2 * total_params * batch_size
    - Weight bytes loaded from HBM = total_params * weight_bytes_per_param
    - Notice `total_params` cancels out: (2 * batch_size) / weight_bytes_per_param!
    """
    # TODO: Return FLOPs per byte
    raise NotImplementedError("Complete decode_arithmetic_intensity")


class SimplePagedAllocator:
    """Minimal PagedAttention physical block allocator."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks - 1, -1, -1))
        self.tables: dict[str, list[int]] = {}
        self.lengths: dict[str, int] = {}

    def allocate(self, seq_id: str, num_tokens: int) -> list[int]:
        """
        Allocate ceil(num_tokens / block_size) physical blocks for `seq_id`.
        Raise MemoryError if there are not enough free blocks.
        Store the block list in self.tables[seq_id] and length in self.lengths[seq_id].
        Return the allocated block IDs.
        """
        # TODO: Implement block allocation
        raise NotImplementedError("Complete SimplePagedAllocator.allocate")

    def free(self, seq_id: str) -> None:
        """
        Release all physical blocks held by `seq_id` back to self.free_blocks.
        """
        # TODO: Implement block deallocation
        raise NotImplementedError("Complete SimplePagedAllocator.free")
