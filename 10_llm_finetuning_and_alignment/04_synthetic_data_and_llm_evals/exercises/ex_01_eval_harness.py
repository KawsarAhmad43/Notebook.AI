"""
Exercise 10.4.1: Automated Eval Harness with Position-Swap Bias Correction
--------------------------------------------------------------------------
Your task:
Build `evaluate_model_pair(samples, judge_fn, required_json_schema=None)` which
compares a fine-tuned model (`finetuned`) against a base model (`base`) using:
1. Optional deterministic JSON schema validation (`evaluate_json_schema`) to
   compute `finetuned_schema_pass_rate` and `base_schema_pass_rate`.
2. Position-swapped pairwise LLM-as-a-Judge (`judge_fn(prompt, slot_a, slot_b)`)
   returning `"A"`, `"B"`, or `"TIE"`:
     Pairwise_WinRate(finetuned) = 0.5 * (Win(FT, Base) + (1 - Win(Base, FT)))
   where `"A"` -> 1.0, `"B"` -> 0.0, `"TIE"` -> 0.5 for slot 1.
3. Track `consistency_rate`: fraction of prompts where forward and swapped
   verdicts agree (e.g., ("A", "B"), ("B", "A"), or ("TIE", "TIE")).

Run `python exercises/verify_ex_01.py` to test all assertions.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from implementations.synthetic_and_eval_pipeline import evaluate_json_schema  # noqa: E402


def verdict_to_score(verdict: str) -> float:
    """Map 'A' -> 1.0, 'B' -> 0.0, 'TIE' -> 0.5."""
    # TODO 1: Implement verdict mapping (case-insensitive, raise ValueError otherwise)
    raise NotImplementedError("TODO 1: Implement verdict_to_score")


def evaluate_model_pair(
    samples: List[Dict[str, str]],
    judge_fn: Callable[[str, str, str], str],
    required_json_schema: Optional[Dict[str, type]] = None,
) -> Dict[str, float]:
    """
    Each item in `samples` has keys: {"prompt", "finetuned", "base"}.

    Returns dict with:
      - "finetuned_win_rate": float in [0.0, 1.0]
      - "consistency_rate": float in [0.0, 1.0]
      - "finetuned_schema_pass_rate": float (1.0 if required_json_schema is None)
      - "base_schema_pass_rate": float (1.0 if required_json_schema is None)
    """
    if not samples:
        raise ValueError("samples cannot be empty")

    # TODO 2: For each sample:
    #   a) Run judge_fn(prompt, ft, base) and judge_fn(prompt, base, ft)
    #   b) Compute debiased win rate: 0.5 * (win_ft_base + (1.0 - win_base_ft))
    #   c) Check consistency between forward and swapped verdicts
    #   d) If required_json_schema is provided, check both ft and base outputs
    #      using `evaluate_json_schema(...)`
    raise NotImplementedError("TODO 2: Implement evaluate_model_pair")
