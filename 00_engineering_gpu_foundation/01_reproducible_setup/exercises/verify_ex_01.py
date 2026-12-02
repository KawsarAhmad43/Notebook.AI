"""Verification suite for Exercise 00.1.1."""

from ex_01_deterministic_runner import (
    compute_config_hash,
    deterministic_forward_pass,
    worker_seed_for,
)


def main():
    # 1. Order-independent config hashing
    c1 = {"lr": 3e-4, "batch_size": 32, "model": {"layers": 4, "dim": 128}}
    c2 = {"model": {"dim": 128, "layers": 4}, "batch_size": 32, "lr": 3e-4}
    c3 = {"lr": 1e-3, "batch_size": 32, "model": {"layers": 4, "dim": 128}}

    h1 = compute_config_hash(c1)
    h2 = compute_config_hash(c2)
    h3 = compute_config_hash(c3)
    assert isinstance(h1, str) and len(h1) == 16, "Hash must be a 16-char hex string"
    assert h1 == h2, "Config hash must be invariant to key order (including nested dicts)"
    assert h1 != h3, "Config hash must change when values change"

    # 2. Worker seed isolation
    seeds = [worker_seed_for(42, wid) for wid in range(8)]
    assert len(set(seeds)) == 8, "Each worker_id must get a distinct seed"
    assert all(isinstance(s, int) and 0 <= s < 2**32 for s in seeds), "Seeds must be 32-bit uint"
    assert worker_seed_for(42, 3) == seeds[3], "Worker seed derivation must be deterministic"

    # 3. Bit-identical forward pass
    vocab1, out1 = deterministic_forward_pass(seed=7, batch_size=12, dim=32)
    vocab2, out2 = deterministic_forward_pass(seed=7, batch_size=12, dim=32)
    _, out3 = deterministic_forward_pass(seed=8, batch_size=12, dim=32)

    assert vocab1 == {"bird": 0, "cat": 1, "dog": 2}, f"Vocab must be sorted deterministically, got {vocab1}"
    assert vocab1 == vocab2
    assert len(out1) == 12 and len(out1[0]) == 3
    assert out1 == out2, "Repeated runs with same seed must be bit-identical"
    assert out1 != out3, "Different seeds must produce different outputs"

    print("ALL CHECKS PASSED for Exercise 00.1.1!")


if __name__ == "__main__":
    main()
