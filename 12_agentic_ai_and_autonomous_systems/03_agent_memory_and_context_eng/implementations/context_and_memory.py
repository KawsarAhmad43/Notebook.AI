"""
12.03 Implementation: Agent Memory, Context Compaction & KV-Prefix Caching
Pure Python (zero external dependencies).

Demonstrates:
1. KV-Prefix Cache hit ratio measurement (aligned vs cache-busting prompts).
2. Token-budgeted Working Memory Compactor (immutable prefix + summary + recent window).
3. Persistent Episodic Memory Store (keyword similarity retrieval of past trajectories).
4. Subagent context isolation (noisy logs stay out of coordinator window).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


def approx_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token or word-based)."""
    return max(1, len(text.split()))


# ---------------------------------------------------------------------------
# Part 1: KV-Prefix Cache Simulator
# ---------------------------------------------------------------------------

class KVCachePrefixTracker:
    """
    Simulates prefix caching in vLLM / SGLang / Anthropic / OpenAI APIs.
    Any contiguous token prefix identical to the previous turn's prompt
    is served from KV-cache (0 prefill compute, ~75-90% cheaper).
    """

    def __init__(self) -> None:
        self.prev_tokens: List[str] = []
        self.total_input_tokens = 0
        self.total_cached_tokens = 0

    def record_turn(self, full_prompt: str) -> Tuple[int, int, float]:
        tokens = full_prompt.split()
        lcp = 0
        for a, b in zip(self.prev_tokens, tokens):
            if a == b:
                lcp += 1
            else:
                break
        self.total_input_tokens += len(tokens)
        self.total_cached_tokens += lcp
        self.prev_tokens = tokens
        ratio = lcp / len(tokens) if tokens else 0.0
        return lcp, len(tokens), ratio

    def overall_hit_ratio(self) -> float:
        if self.total_input_tokens == 0:
            return 0.0
        return self.total_cached_tokens / self.total_input_tokens


# ---------------------------------------------------------------------------
# Part 2: Working Memory Compactor
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    role: str
    content: str
    is_tool_output: bool = False


class ContextCompactor:
    """
    Maintains:
      [Immutable System + Tool Prefix] + [Compacted Summary] + [Last K Raw Turns]
    so working memory stays under `max_working_tokens` without busting the KV prefix.
    """

    def __init__(self, system_prefix: str, max_working_tokens: int = 180, keep_recent: int = 4) -> None:
        self.system_prefix = system_prefix
        self.max_working_tokens = max_working_tokens
        self.keep_recent = keep_recent
        self.summary_lines: List[str] = []
        self.recent_turns: List[Turn] = []

    def add_turn(self, turn: Turn) -> None:
        self.recent_turns.append(turn)
        self._compact_if_needed()

    def _total_tokens(self) -> int:
        parts = [self.system_prefix, "\n".join(self.summary_lines)] + [t.content for t in self.recent_turns]
        return sum(approx_tokens(p) for p in parts if p)

    def _compact_if_needed(self) -> None:
        while self._total_tokens() > self.max_working_tokens and len(self.recent_turns) > self.keep_recent:
            evicted = self.recent_turns.pop(0)
            # Compress verbose tool outputs to 1 high-signal line
            snippet = " ".join(evicted.content.split()[:12])
            self.summary_lines.append(f"[{evicted.role}] {snippet}...")

        # Cap summary length if it also grows too large
        while len(self.summary_lines) > 6:
            self.summary_lines.pop(0)

    def render_prompt(self) -> str:
        sections = [self.system_prefix]
        if self.summary_lines:
            sections.append("COMPACTED_HISTORY:\n" + "\n".join(self.summary_lines))
        for t in self.recent_turns:
            sections.append(f"{t.role.upper()}: {t.content}")
        return "\n".join(sections)


# ---------------------------------------------------------------------------
# Part 3: Episodic Memory Store (Past Trajectories)
# ---------------------------------------------------------------------------

@dataclass
class Episode:
    task: str
    outcome: str  # "success" | "failure"
    lesson: str


class EpisodicMemoryStore:
    def __init__(self) -> None:
        self.episodes: List[Episode] = []

    def add(self, task: str, outcome: str, lesson: str) -> None:
        self.episodes.append(Episode(task=task, outcome=outcome, lesson=lesson))

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return set(re.findall(r"[a-z0-9_]+", text.lower()))

    def retrieve(self, query: str, top_k: int = 2) -> List[Episode]:
        q_tokens = self._tokenize(query)
        scored: List[Tuple[float, Episode]] = []
        for ep in self.episodes:
            e_tokens = self._tokenize(ep.task + " " + ep.lesson)
            union = q_tokens | e_tokens
            score = len(q_tokens & e_tokens) / len(union) if union else 0.0
            if score > 0:
                scored.append((score, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:top_k]]


# ---------------------------------------------------------------------------
# Part 4: Subagent Context Isolation
# ---------------------------------------------------------------------------

def subagent_analyze_logs(raw_logs: List[str]) -> str:
    """
    Isolated subagent reads 500 lines of noisy logs and returns ONLY
    the high-signal summary to the main coordinator.
    """
    errors = [line for line in raw_logs if "ERROR" in line or "TIMEOUT" in line]
    return json.dumps({
        "lines_scanned": len(raw_logs),
        "error_count": len(errors),
        "sample_error": errors[0] if errors else None,
    })


def main() -> None:
    print("=== 1. KV-Prefix Caching: Aligned vs Cache-Busting ===")
    static_prefix = ("SYSTEM: You are a precise SQL agent. " * 20).strip()

    aligned = KVCachePrefixTracker()
    busted = KVCachePrefixTracker()

    for turn in range(1, 6):
        # Aligned: immutable prefix, dynamic turn appended at the end
        aligned.record_turn(f"{static_prefix} TURN_{turn}: select count(*) from orders_{turn}")
        # Busted: timestamp mutated at the very start of system prompt!
        busted.record_turn(f"[ts=2026-12-03T00:0{turn}] {static_prefix} TURN_{turn}: select count(*) from orders_{turn}")

    print(f"Aligned Cache_Hit_Ratio: {aligned.overall_hit_ratio():.2%}")
    print(f"Busted  Cache_Hit_Ratio: {busted.overall_hit_ratio():.2%}")

    print("\n=== 2. Working Memory Compaction Across 20 Turns ===")
    compactor = ContextCompactor(system_prefix="SYSTEM: Fixed instructions and tool schemas.", max_working_tokens=140, keep_recent=4)
    raw_total_tokens = 0
    compacted_total_tokens = 0

    for i in range(1, 21):
        verbose_log = f"Turn {i} tool output: " + " ".join([f"row_{i}_{j}=ok" for j in range(25)])
        raw_total_tokens += approx_tokens(verbose_log) * (21 - i)  # cumulative naive window
        compactor.add_turn(Turn(role="tool", content=verbose_log, is_tool_output=True))
        compacted_total_tokens += approx_tokens(compactor.render_prompt())

    savings = 1.0 - (compacted_total_tokens / raw_total_tokens)
    print(f"Naive cumulative tokens: {raw_total_tokens}, Compacted cumulative tokens: {compacted_total_tokens}")
    print(f"Token reduction: {savings:.1%}")

    print("\n=== 3. Episodic Memory Retrieval & Subagent Isolation ===")
    mem = EpisodicMemoryStore()
    mem.add("Migrate Postgres table orders", "failure", "Always check foreign keys before ALTER TABLE.")
    mem.add("Parse JSON invoice", "success", "Use strict enum for currency.")
    hits = mem.retrieve("ALTER TABLE on Postgres users table", top_k=1)
    print("Retrieved lesson:", hits[0].lesson if hits else "None")

    noisy_logs = [f"INFO heartbeat {i}" for i in range(98)] + ["ERROR db connection pool exhausted", "TIMEOUT upstream"]
    print("Subagent isolated summary:", subagent_analyze_logs(noisy_logs))


if __name__ == "__main__":
    main()
