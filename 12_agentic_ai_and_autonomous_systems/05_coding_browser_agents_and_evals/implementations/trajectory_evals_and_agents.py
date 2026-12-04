"""
12.05 Implementation: Coding/Browser Agent Patterns & Pass^k Trajectory Evals
Pure Python (zero external dependencies).

Demonstrates:
1. AST Repo Mapper & surgical patch verification (Coding Agent pattern).
2. Accessibility Tree grounding (Browser Agent pattern).
3. 15-scenario Trajectory Evaluator with fault injection measuring Pass@3,
   Pass^3 (consistency SLA), completion rate, and token cost/task.
"""

from __future__ import annotations

import ast
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Part 1: Coding Agent Pattern (AST Repo Map + Surgical Patch)
# ---------------------------------------------------------------------------

def build_ast_repo_map(files: Dict[str, str]) -> Dict[str, List[str]]:
    """Extract top-level classes and functions via Python AST (no full file dump)."""
    repo_map: Dict[str, List[str]] = {}
    for fname, src in files.items():
        tree = ast.parse(src)
        symbols: List[str] = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                symbols.append(f"def {node.name}({', '.join(args)}) [L{node.lineno}]")
            elif isinstance(node, ast.ClassDef):
                symbols.append(f"class {node.name} [L{node.lineno}]")
        repo_map[fname] = symbols
    return repo_map


def apply_surgical_patch(source: str, target_line: str, replacement_line: str) -> str:
    """Replace an exact target snippet instead of rewriting the whole file."""
    if target_line not in source:
        raise ValueError(f"Patch target not found: {target_line!r}")
    if source.count(target_line) > 1:
        raise ValueError(f"Ambiguous patch target (matches >1 location): {target_line!r}")
    return source.replace(target_line, replacement_line, 1)


# ---------------------------------------------------------------------------
# Part 2: Browser Agent Pattern (Compact Accessibility Tree)
# ---------------------------------------------------------------------------

def extract_accessibility_tree(dom_nodes: List[Dict[str, str]]) -> str:
    """
    Convert verbose DOM into compact interactive elements with numeric ref IDs:
      [1] button "Submit Order"
      [2] textbox "Promo Code"
    """
    lines = []
    for idx, node in enumerate(dom_nodes, start=1):
        if node.get("interactive"):
            lines.append(f"[{idx}] {node['role']} {node['label']!r}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Part 3: 15-Scenario Trajectory Evaluator with Fault Injection
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    scenario_id: str
    category: str  # "coding" | "browser" | "sql"
    difficulty: str  # "easy" | "hard"
    base_success_prob: float
    expected_tokens: int


@dataclass
class RunTrace:
    scenario_id: str
    trial: int
    succeeded: bool
    tokens_used: int
    fault_injected: Optional[str]


def make_15_scenarios() -> List[Scenario]:
    specs = [
        ("S01", "coding", "easy", 0.96, 1200),
        ("S02", "coding", "easy", 0.95, 1300),
        ("S03", "coding", "hard", 0.85, 2400),
        ("S04", "coding", "hard", 0.82, 2600),
        ("S05", "coding", "easy", 0.94, 1100),
        ("S06", "browser", "easy", 0.92, 1500),
        ("S07", "browser", "hard", 0.78, 2800),
        ("S08", "browser", "easy", 0.95, 1400),
        ("S09", "browser", "hard", 0.80, 2900),
        ("S10", "browser", "easy", 0.91, 1600),
        ("S11", "sql", "easy", 0.97, 900),
        ("S12", "sql", "easy", 0.96, 950),
        ("S13", "sql", "hard", 0.84, 2100),
        ("S14", "sql", "hard", 0.86, 2200),
        ("S15", "sql", "easy", 0.95, 1000),
    ]
    return [Scenario(*s) for s in specs]


def simulate_agent_trial(
    scenario: Scenario,
    trial: int,
    rng: random.Random,
    fault_rate: float = 0.20,
    has_self_repair: bool = True,
) -> RunTrace:
    """
    Simulates running an agent on `scenario` with injected tool faults
    (TimeoutError or MalformedToolResponse).
    """
    fault: Optional[str] = None
    tokens = scenario.expected_tokens
    p_ok = scenario.base_success_prob

    if rng.random() < fault_rate:
        fault = rng.choice(["API_TIMEOUT", "MALFORMED_JSON"])
        tokens += 450  # retry / repair overhead
        if not has_self_repair:
            return RunTrace(scenario.scenario_id, trial, False, tokens, fault)
        p_ok *= 0.88  # slight degradation even with self-repair

    succeeded = rng.random() < p_ok
    return RunTrace(scenario.scenario_id, trial, succeeded, tokens, fault)


def evaluate_pass_metrics(
    scenarios: List[Scenario],
    k: int = 3,
    seed: int = 42,
    has_self_repair: bool = True,
) -> Dict[str, float]:
    """
    Compute:
      - pass_at_k: fraction of scenarios where AT LEAST 1 of k runs succeeded.
      - pass_pow_k (Pass^k): fraction of scenarios where ALL k runs succeeded.
      - completion_rate: overall trial success rate.
      - avg_tokens_per_task: mean tokens across all trials.
    """
    rng = random.Random(seed)
    pass_at_k_hits = 0
    pass_pow_k_hits = 0
    total_trials = 0
    total_successes = 0
    total_tokens = 0

    for sc in scenarios:
        outcomes: List[bool] = []
        for trial in range(1, k + 1):
            trace = simulate_agent_trial(sc, trial, rng, has_self_repair=has_self_repair)
            outcomes.append(trace.succeeded)
            total_trials += 1
            total_successes += int(trace.succeeded)
            total_tokens += trace.tokens_used

        if any(outcomes):
            pass_at_k_hits += 1
        if all(outcomes):
            pass_pow_k_hits += 1

    n = len(scenarios)
    return {
        f"Pass@{k}": round(pass_at_k_hits / n, 4),
        f"Pass^{k}": round(pass_pow_k_hits / n, 4),
        "completion_rate": round(total_successes / total_trials, 4),
        "avg_tokens_per_task": round(total_tokens / total_trials, 1),
    }


def main() -> None:
    print("=== 1. Coding Agent AST Repo Map & Surgical Patch ===")
    sample_repo = {
        "math_utils.py": "def add(a, b):\n    return a - b  # bug!\n",
    }
    print("AST Map:", build_ast_repo_map(sample_repo))
    patched = apply_surgical_patch(sample_repo["math_utils.py"], "return a - b  # bug!", "return a + b")
    print("Patched code:\n" + patched.strip())

    print("\n=== 2. Browser Agent Accessibility Tree ===")
    dom = [
        {"role": "div", "label": "wrapper", "interactive": False},
        {"role": "textbox", "label": "Search repo", "interactive": True},
        {"role": "button", "label": "Run Tests", "interactive": True},
    ]
    print(extract_accessibility_tree(dom))

    print("\n=== 3. 15-Scenario Benchmark (k=3, Fault Injection=20%) ===")
    scenarios = make_15_scenarios()
    no_repair = evaluate_pass_metrics(scenarios, k=3, seed=7, has_self_repair=False)
    with_repair = evaluate_pass_metrics(scenarios, k=3, seed=7, has_self_repair=True)
    print("Without self-repair:", no_repair)
    print("With self-repair   :", with_repair)


if __name__ == "__main__":
    main()
