"""
Production LLM-as-a-Judge Pattern: Rubric Anchoring & Structured JSON Output
----------------------------------------------------------------------------
Demonstrates how frontier eval harnesses (MT-Bench, AlpacaEval 2.0, WildBench)
construct rubric-anchored judge prompts, enforce structured JSON verdicts, and
detect length bias across pairwise comparisons.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Dict, List


RUBRIC_SYSTEM_PROMPT = """You are an impartial technical evaluator.
Compare Assistant A and Assistant B on the user's prompt using these strict criteria:
1. Correctness & factual accuracy (highest weight).
2. Adherence to constraints (JSON/code/format).
3. Conciseness — do NOT reward longer answers unless they add genuine accuracy.

Return ONLY valid JSON matching:
{"reasoning": "<2 sentences>", "winner": "A" | "B" | "TIE"}
"""


def build_judge_user_prompt(prompt: str, resp_a: str, resp_b: str) -> str:
    return (
        f"[User Prompt]\n{prompt}\n\n"
        f"[Assistant A]\n{resp_a}\n\n"
        f"[Assistant B]\n{resp_b}\n"
    )


def parse_judge_json(raw_response: str) -> str:
    """Safely extracts 'A', 'B', or 'TIE' from structured judge JSON."""
    data = json.loads(raw_response)
    winner = str(data.get("winner", "")).strip().upper()
    if winner not in {"A", "B", "TIE"}:
        raise ValueError(f"Invalid winner field: {winner!r}")
    return winner


@dataclass
class EvalReport:
    num_prompts: int
    mean_win_rate_a: float
    consistency_rate: float
    avg_len_a: float
    avg_len_b: float
    longer_win_rate: float


def run_pairwise_eval(
    dataset: List[Dict[str, str]],
    judge_llm_call: Callable[[str, str], str],
) -> EvalReport:
    """
    Runs position-swapped evaluation over `dataset` where each item has:
      {"prompt": ..., "resp_a": ..., "resp_b": ...}
    and `judge_llm_call(system_prompt, user_prompt)` returns JSON text.
    """
    total_win_a = 0.0
    consistent_count = 0
    longer_wins = 0
    non_tie_len_cases = 0
    len_a_sum = 0
    len_b_sum = 0

    for item in dataset:
        p = item["prompt"]
        a = item["resp_a"]
        b = item["resp_b"]
        len_a_sum += len(a)
        len_b_sum += len(b)

        v_ab = parse_judge_json(judge_llm_call(RUBRIC_SYSTEM_PROMPT, build_judge_user_prompt(p, a, b)))
        v_ba = parse_judge_json(judge_llm_call(RUBRIC_SYSTEM_PROMPT, build_judge_user_prompt(p, b, a)))

        score_ab = {"A": 1.0, "B": 0.0, "TIE": 0.5}[v_ab]
        score_ba = {"A": 1.0, "B": 0.0, "TIE": 0.5}[v_ba]
        win_a = 0.5 * (score_ab + (1.0 - score_ba))
        total_win_a += win_a

        if (v_ab == "A" and v_ba == "B") or (v_ab == "B" and v_ba == "A") or (v_ab == "TIE" and v_ba == "TIE"):
            consistent_count += 1

        if len(a) != len(b) and win_a != 0.5:
            non_tie_len_cases += 1
            a_is_longer = len(a) > len(b)
            if (win_a > 0.5 and a_is_longer) or (win_a < 0.5 and not a_is_longer):
                longer_wins += 1

    n = len(dataset)
    return EvalReport(
        num_prompts=n,
        mean_win_rate_a=total_win_a / n,
        consistency_rate=consistent_count / n,
        avg_len_a=len_a_sum / n,
        avg_len_b=len_b_sum / n,
        longer_win_rate=(longer_wins / non_tie_len_cases) if non_tie_len_cases else 0.5,
    )


if __name__ == "__main__":
    # Mock judge demonstrating end-to-end structured harness
    def mock_judge(_sys: str, user: str) -> str:
        # Picks whichever assistant mentions "O(1)"
        part_a = user.split("[Assistant A]")[1].split("[Assistant B]")[0]
        part_b = user.split("[Assistant B]")[1]
        if "O(1)" in part_a and "O(1)" not in part_b:
            return json.dumps({"reasoning": "A gives exact complexity.", "winner": "A"})
        if "O(1)" in part_b and "O(1)" not in part_a:
            return json.dumps({"reasoning": "B gives exact complexity.", "winner": "B"})
        return json.dumps({"reasoning": "Equivalent quality.", "winner": "TIE"})

    samples = [
        {"prompt": "Hash table lookup time?", "resp_a": "Average O(1).", "resp_b": "Fast."},
        {"prompt": "Stack push time?", "resp_a": "Constant.", "resp_b": "O(1) time."},
    ]
    report = run_pairwise_eval(samples, mock_judge)
    print("EvalReport:", report)
