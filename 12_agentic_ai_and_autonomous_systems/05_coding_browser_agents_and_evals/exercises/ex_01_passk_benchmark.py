"""
Exercise 12.5.1: 15-Scenario Agent Benchmark with Fault Injection & Pass^3

Complete the TODOs below and run `python exercises/verify_ex_01.py`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class EvalScenario:
    scenario_id: str
    base_prob: float
    base_tokens: int


@dataclass
class TrialOutcome:
    scenario_id: str
    succeeded: bool
    tokens_used: int
    fault_injected: bool


def compute_pass_metrics(trials_by_scenario: Dict[str, List[TrialOutcome]], k: int = 3) -> Dict[str, float]:
    """
    TODO 1:
    Given a dict mapping `scenario_id -> list of k TrialOutcome objects`, compute:
      - "pass_at_k": fraction of scenarios where at least 1 of the k trials succeeded
      - "pass_pow_k": fraction of scenarios where ALL k trials succeeded (Pass^k)
      - "completion_rate": total successful trials / total trials
      - "avg_tokens": total tokens / total trials
    Validate that each scenario has `k` trials; raise ValueError otherwise.
    """
    # TODO: replace with your implementation
    raise NotImplementedError("Implement compute_pass_metrics")


def run_benchmark(
    scenarios: List[EvalScenario],
    agent_step_fn: Callable[[EvalScenario, bool, random.Random], TrialOutcome],
    k: int = 3,
    fault_prob: float = 0.2,
    seed: int = 42,
) -> Dict[str, float]:
    """
    TODO 2:
    Run `k` independent trials for each scenario in `scenarios`:
      - Using `rng = random.Random(seed)`, decide `inject_fault = rng.random() < fault_prob`
      - Call `agent_step_fn(scenario, inject_fault, rng)` to get a `TrialOutcome`
      - Collect all outcomes per scenario and return `compute_pass_metrics(..., k=k)`.
    """
    # TODO: replace with your implementation
    raise NotImplementedError("Implement run_benchmark")
