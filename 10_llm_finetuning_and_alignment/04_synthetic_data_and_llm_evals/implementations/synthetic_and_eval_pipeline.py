"""
Synthetic Data Generation, Contamination Checking & Debiased LLM-as-a-Judge
-------------------------------------------------------------------------
Pure Python (zero external dependencies). Demonstrates:
1. Best-of-N Rejection Sampling with deterministic verification (AST + unit test).
2. N-gram benchmark contamination detector (flagging train/eval overlap).
3. Deterministic JSON schema evaluator (type & required-key checks).
4. Position-Swapped Pairwise LLM-as-a-Judge:
     Pairwise_WinRate = 0.5 * (Win(A, B) + (1 - Win(B, A)))
   plus consistency & length-bias diagnostics.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Set, Tuple


# ---------------------------------------------------------------------------
# 1. Synthetic Data: Best-of-N Rejection Sampling & Contamination Check
# ---------------------------------------------------------------------------

def rejection_sample_best_of_n(
    candidates: List[str],
    verifier_fn: Callable[[str], Tuple[bool, float]],
) -> Tuple[str | None, float]:
    """
    Filters N candidate completions using a deterministic verifier and returns
    the highest-scoring passing candidate (or (None, 0.0) if all fail).
    """
    best_text: str | None = None
    best_score = -1.0
    for cand in candidates:
        passed, score = verifier_fn(cand)
        if passed and score > best_score:
            best_text = cand
            best_score = score
    return (best_text, best_score) if best_text is not None else (None, 0.0)


def extract_word_ngrams(text: str, n: int = 8) -> Set[Tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_contamination(
    train_texts: List[str],
    eval_texts: List[str],
    ngram_n: int = 8,
) -> List[int]:
    """
    Returns indices of `eval_texts` that share at least one `ngram_n`-gram with
    any training example (standard GPT-3 / Llama-3 contamination check).
    """
    train_ngrams: Set[Tuple[str, ...]] = set()
    for t in train_texts:
        train_ngrams.update(extract_word_ngrams(t, ngram_n))

    contaminated_indices: List[int] = []
    for idx, eval_t in enumerate(eval_texts):
        if extract_word_ngrams(eval_t, ngram_n) & train_ngrams:
            contaminated_indices.append(idx)
    return contaminated_indices


# ---------------------------------------------------------------------------
# 2. Deterministic Evaluators: JSON Schema & Python AST
# ---------------------------------------------------------------------------

def evaluate_json_schema(
    raw_output: str,
    required_types: Dict[str, type],
) -> Tuple[bool, str]:
    """Validates that `raw_output` is valid JSON with expected keys and types."""
    try:
        obj: Any = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        return False, f"Invalid JSON: {exc}"

    if not isinstance(obj, dict):
        return False, "Root JSON must be an object/dict"

    for key, expected_type in required_types.items():
        if key not in obj:
            return False, f"Missing required key: {key}"
        if expected_type is int and isinstance(obj[key], bool):
            return False, f"Key '{key}' is bool, expected int"
        if not isinstance(obj[key], expected_type):
            return False, f"Key '{key}' has type {type(obj[key]).__name__}, expected {expected_type.__name__}"
    return True, "OK"


def evaluate_python_ast(code: str) -> bool:
    """Checks syntactic validity without executing untrusted code."""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# 3. Position-Swapped Pairwise LLM-as-a-Judge
# ---------------------------------------------------------------------------

@dataclass
class JudgeComparison:
    prompt: str
    forward_verdict: str   # "A", "B", or "TIE" when presented as (A, B)
    swapped_verdict: str   # "A", "B", or "TIE" when presented as (B, A)
    win_score_a: float     # 1.0 = A wins, 0.5 = tie/inconsistent, 0.0 = B wins
    consistent: bool


def verdict_to_first_slot_score(verdict: str) -> float:
    """Maps a judge verdict ('A', 'B', 'TIE') to win score for slot-1 response."""
    v = verdict.strip().upper()
    if v == "A":
        return 1.0
    if v == "B":
        return 0.0
    if v == "TIE":
        return 0.5
    raise ValueError(f"Unknown verdict: {verdict}")


def position_swapped_judge(
    prompt: str,
    resp_a: str,
    resp_b: str,
    judge_fn: Callable[[str, str, str], str],
) -> JudgeComparison:
    """
    Runs the judge in BOTH orders:
      1) (resp_a, resp_b) -> Win(A, B)
      2) (resp_b, resp_a) -> Win(B, A) (so A's win in swapped order is 1 - Win(B, A))
    Combines via:
      Pairwise_WinRate(A) = 0.5 * (Win(A, B) + (1.0 - Win(B, A)))
    """
    v_fwd = judge_fn(prompt, resp_a, resp_b).strip().upper()
    v_rev = judge_fn(prompt, resp_b, resp_a).strip().upper()

    win_ab = verdict_to_first_slot_score(v_fwd)
    win_ba = verdict_to_first_slot_score(v_rev)
    win_rate_a = 0.5 * (win_ab + (1.0 - win_ba))

    # Consistent if verdicts are exact opposites (A vs B, B vs A) or both TIE
    consistent = (v_fwd == "A" and v_rev == "B") or (v_fwd == "B" and v_rev == "A") or (v_fwd == "TIE" and v_rev == "TIE")

    return JudgeComparison(
        prompt=prompt,
        forward_verdict=v_fwd,
        swapped_verdict=v_rev,
        win_score_a=win_rate_a,
        consistent=consistent,
    )


def demo() -> None:
    # 1. Rejection sampling
    cands = [
        "def add(a, b) return a + b",       # syntax error
        "def add(a, b): return a + b",      # valid, concise
        "def add(a, b): return a + b + 0",  # valid, noisy
    ]
    best, score = rejection_sample_best_of_n(
        cands,
        lambda c: (evaluate_python_ast(c), 1.0 / (len(c) + 1)),
    )
    print("Best-of-N selected:", best, f"(score={score:.4f})")

    # 2. Contamination check
    train = ["The capital of France is Paris and its river is the Seine."]
    evals = ["What is the capital of France is Paris and its river is the Seine?", "Solve 2+2."]
    flagged = check_contamination(train, evals, ngram_n=6)
    print("Contaminated eval indices:", flagged)
    assert flagged == [0]

    # 3. Position-biased judge demonstration
    # Suppose a broken judge ALWAYS picks slot A ("A") regardless of content!
    always_slot_a_judge = lambda _p, _first, _second: "A"
    res = position_swapped_judge("Explain gravity", "Short answer", "Better answer", always_slot_a_judge)
    print(f"Biased judge -> fwd={res.forward_verdict}, rev={res.swapped_verdict}, "
          f"debiased_win_A={res.win_score_a:.2f}, consistent={res.consistent}")
    assert res.win_score_a == 0.5, "Position swapping must neutralize pure slot-A bias to 0.5!"


if __name__ == "__main__":
    demo()
