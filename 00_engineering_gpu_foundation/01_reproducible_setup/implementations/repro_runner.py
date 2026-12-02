"""Production-grade reproducible experiment runner template.

Demonstrates:
1. Immutable config-as-dataclass with canonical SHA-256 fingerprinting.
2. Git commit + dirty-tree tracking.
3. Multi-stream deterministic seeding (Python, plus optional NumPy & PyTorch/CUDA).
4. DataLoader-style worker seed isolation.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    hidden_dim: int
    learning_rate: float
    batch_size: int
    seed: int = 42
    deterministic: bool = True

    def canonical_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self, length: int = 12) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]


def get_git_state(cwd: Path | None = None) -> dict[str, Any]:
    """Capture exact git commit and whether uncommitted changes exist."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        return {"git_sha": sha, "dirty": bool(dirty_out)}
    except Exception:
        return {"git_sha": "no-git-repo", "dirty": None}


def seed_everything(seed: int, deterministic: bool = True) -> dict[str, str]:
    """Seed all standard ML RNG streams and enforce deterministic backends when installed."""
    random.seed(seed)
    backends = ["python.random"]

    try:
        import numpy as np

        np.random.seed(seed)
        backends.append("numpy")
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True, warn_only=True)
        backends.append("torch")
    except ImportError:
        pass

    return {"seed": str(seed), "deterministic": str(deterministic), "backends": ",".join(backends)}


def derive_worker_seed(base_seed: int, worker_id: int) -> int:
    """Derive isolated 32-bit worker seeds so DataLoader workers never duplicate random streams."""
    raw = f"{base_seed}:{worker_id}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "little")


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows_a, cols_a = len(a), len(a[0])
    cols_b = len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(cols_a)) for j in range(cols_b)]
        for i in range(rows_a)
    ]


def run_stub(cfg: ExperimentConfig) -> tuple[dict[str, Any], list[list[float]]]:
    seed_info = seed_everything(cfg.seed, cfg.deterministic)
    rng = random.Random(cfg.seed)

    # Sorted class vocabulary prevents PYTHONHASHSEED ordering drift across runs
    raw_labels = ["fraud", "legit", "review", "fraud"]
    vocab = {label: idx for idx, label in enumerate(sorted(set(raw_labels)))}

    scale = 1.0 / math.sqrt(cfg.hidden_dim)
    weights = [[rng.gauss(0.0, scale) for _ in range(len(vocab))] for _ in range(cfg.hidden_dim)]
    x = [[rng.gauss(0.0, 1.0) for _ in range(cfg.hidden_dim)] for _ in range(cfg.batch_size)]
    logits = matmul(x, weights)

    manifest = {
        "config_hash": cfg.config_hash(),
        "config": cfg.canonical_dict(),
        "git": get_git_state(),
        "rng": seed_info,
        "vocab": vocab,
        "output_shape": [len(logits), len(logits[0])],
        "checksum": sum(val for row in logits for val in row),
    }
    return manifest, logits


if __name__ == "__main__":
    cfg = ExperimentConfig(model_name="mlp_baseline", hidden_dim=64, learning_rate=3e-4, batch_size=16)
    m1, out1 = run_stub(cfg)
    m2, out2 = run_stub(cfg)

    assert m1["config_hash"] == m2["config_hash"]
    assert out1 == out2, "Outputs are not bit-identical!"
    print("Manifest:", json.dumps(m1, indent=2))
    print("Worker seeds [0..2]:", [derive_worker_seed(cfg.seed, i) for i in range(3)])
    print("PASS: Bit-identical reproducible execution verified.")
