"""
Exercise 12.3.1: Sliding Context Compaction + Episodic Memory Retrieval

Complete the 3 TODOs below and run `python exercises/verify_ex_01.py`.
Target: reduce cumulative token cost by >40% across a 20-turn task while
preserving the immutable system prefix for KV-prefix caching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Set, Tuple


def count_tokens(text: str) -> int:
    return len(text.split())


class SlidingContextCompactor:
    """
    TODO 1:
    Keep `system_prefix` untouched at index 0 of the rendered prompt.
    Store incoming turns in `self.recent_turns`. Whenever total tokens exceed
    `self.max_tokens` AND `len(self.recent_turns) > self.keep_recent`:
      - Pop the oldest turn from `self.recent_turns`.
      - Summarize it to at most 8 words and append to `self.summary_lines`.
      - Keep at most `max_summary_lines=5` entries in `self.summary_lines` (pop oldest if needed).
    `render()` returns:
      system_prefix + "\n" + summary_block (if any) + "\n" + recent_turns.
    """

    def __init__(self, system_prefix: str, max_tokens: int = 120, keep_recent: int = 4) -> None:
        self.system_prefix = system_prefix
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent
        self.summary_lines: List[str] = []
        self.recent_turns: List[str] = []

    def add_turn(self, text: str) -> None:
        # TODO: replace with your implementation
        raise NotImplementedError("Implement SlidingContextCompactor.add_turn")

    def render(self) -> str:
        # TODO: replace with your implementation
        raise NotImplementedError("Implement SlidingContextCompactor.render")


def kv_prefix_hit_ratio(prev_prompt: str, curr_prompt: str) -> float:
    """
    TODO 2:
    Compute Cache_Hit_Ratio = prefix_tokens / total_input_tokens
    where `prefix_tokens` is the number of matching leading whitespace-separated
    tokens between `prev_prompt` and `curr_prompt`, and `total_input_tokens`
    is the token count of `curr_prompt`. Return 0.0 if curr_prompt is empty.
    """
    # TODO: replace with your implementation
    raise NotImplementedError("Implement kv_prefix_hit_ratio")


@dataclass
class EpisodicRecord:
    task: str
    lesson: str


class EpisodicStore:
    """
    TODO 3:
    Implement `add(task, lesson)` and `retrieve(query, top_k=2)` using
    Jaccard similarity over lowercase alphanumeric word sets:
        score = |Q & D| / |Q | D|
    Return the top_k EpisodicRecord objects with score > 0, sorted descending.
    """

    def __init__(self) -> None:
        self.records: List[EpisodicRecord] = []

    def add(self, task: str, lesson: str) -> None:
        # TODO: replace with your implementation
        raise NotImplementedError("Implement EpisodicStore.add")

    def retrieve(self, query: str, top_k: int = 2) -> List[EpisodicRecord]:
        # TODO: replace with your implementation
        raise NotImplementedError("Implement EpisodicStore.retrieve")
