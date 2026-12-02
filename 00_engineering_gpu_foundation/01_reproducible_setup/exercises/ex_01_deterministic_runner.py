"""Exercise 00.1.1 — Reproducible Runner & RNG Isolation.

Complete the three functions below, then run:
  python 00_engineering_gpu_foundation/01_reproducible_setup/exercises/verify_ex_01.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a 16-char SHA-256 hex digest independent of dict key insertion order.

    Hint:
      1. Convert `config` to a canonical JSON string using:
         json.dumps(config, sort_keys=True, separators=(",", ":"))
      2. Encode to UTF-8 bytes and hash with hashlib.sha256(...).hexdigest()
      3. Return the first 16 characters: [:16]
    """
    raise NotImplementedError("Implement compute_config_hash")


def worker_seed_for(base_seed: int, worker_id: int) -> int:
    """Return a deterministic, distinct 32-bit unsigned integer seed per worker_id.

    Hint:
      1. Combine `base_seed` and `worker_id` into bytes, e.g. f"{base_seed}:{worker_id}".encode("utf-8")
      2. Hash with hashlib.blake2b(..., digest_size=4).digest()
      3. Convert the 4 bytes to an int: int.from_bytes(..., "little")
    """
    raise NotImplementedError("Implement worker_seed_for")


def deterministic_forward_pass(seed: int, batch_size: int, dim: int) -> tuple[dict[str, int], list[list[float]]]:
    """Seed RNG, build a deterministic sorted label map, and return (label_map, logits).

    Hint:
      1. Create a local RNG: rng = random.Random(seed)
      2. Build `label_to_id` from {"cat", "dog", "bird"} sorted alphabetically:
         {name: idx for idx, name in enumerate(sorted({"cat", "dog", "bird"}))}
      3. Sample `x` of shape (batch_size, dim) using rng.gauss(0.0, 1.0)
      4. Sample `w` of shape (dim, 3) using rng.gauss(0.0, 1.0 / math.sqrt(dim))
      5. Multiply matrices x @ w -> output shape (batch_size, 3) and return (label_to_id, logits)
    """
    raise NotImplementedError("Implement deterministic_forward_pass")
