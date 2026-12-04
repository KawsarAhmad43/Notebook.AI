"""Verification suite for Exercise 12.3.1."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_context_compactor import (
    EpisodicStore,
    SlidingContextCompactor,
    count_tokens,
    kv_prefix_hit_ratio,
)


def test_compaction_savings() -> None:
    prefix = "SYSTEM: " + " ".join([f"rule_{i}" for i in range(25)])
    comp = SlidingContextCompactor(system_prefix=prefix, max_tokens=110, keep_recent=4)

    naive_history: list = []
    naive_cumulative = 0
    compacted_cumulative = 0

    for t in range(1, 21):
        msg = f"turn_{t} " + " ".join([f"item_{t}_{k}" for k in range(20)])
        naive_history.append(msg)
        naive_cumulative += count_tokens(prefix + " " + " ".join(naive_history))

        comp.add_turn(msg)
        rendered = comp.render()
        assert rendered.startswith(prefix), "System prefix must remain immutable at start!"
        compacted_cumulative += count_tokens(rendered)

    reduction = 1.0 - (compacted_cumulative / naive_cumulative)
    assert reduction > 0.40, f"Expected >40% token reduction, got {reduction:.1%}"
    print(f"[PASS] SlidingContextCompactor (token reduction = {reduction:.1%})")


def test_kv_prefix_hit_ratio() -> None:
    p1 = "SYS A B C D USER hello"
    p2 = "SYS A B C D USER world foo bar"
    ratio = kv_prefix_hit_ratio(p1, p2)
    # 6 matching leading tokens ("SYS A B C D USER") out of 9 in p2
    assert abs(ratio - (6 / 9)) < 1e-6, f"Expected 0.6667, got {ratio}"
    assert kv_prefix_hit_ratio(p1, "") == 0.0
    print("[PASS] kv_prefix_hit_ratio")


def test_episodic_store() -> None:
    store = EpisodicStore()
    store.add("Deploy Kubernetes pod with GPU", "Set nvidia.com/gpu limit in resources.")
    store.add("Fix SQLite lock timeout", "Enable WAL mode for concurrent reads.")
    hits = store.retrieve("Kubernetes GPU pod scheduling", top_k=1)
    assert len(hits) == 1 and "nvidia.com/gpu" in hits[0].lesson
    assert store.retrieve("completely unrelated xyz123", top_k=2) == []
    print("[PASS] EpisodicStore")


if __name__ == "__main__":
    test_compaction_savings()
    test_kv_prefix_hit_ratio()
    test_episodic_store()
    print("\nAll Exercise 12.3.1 checks passed!")
