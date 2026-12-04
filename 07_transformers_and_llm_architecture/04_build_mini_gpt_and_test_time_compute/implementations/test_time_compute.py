"""
07.04 — Test-Time Compute Scaling: Pass@N, Majority Voting, PRM & Step Beam Search.

Run directly:
    python test_time_compute.py
"""

from collections import Counter
import random
from typing import List, Tuple


def p_success_at_n(p_pass1: float, n: int) -> float:
    """P_success(N) = 1 - (1 - p_pass1)^N."""
    return 1.0 - (1.0 - p_pass1) ** n


def majority_vote(answers: List[int]) -> int:
    """Self-Consistency: return the most common answer among N sampled traces."""
    return Counter(answers).most_common(1)[0][0]


def simulate_reasoning_benchmark(n_problems: int = 200, n_samples: int = 16, seed: int = 42) -> None:
    """Compare Greedy (N=1), Majority Vote (N=16), and PRM-Guided Step Search (N=16).

    In a 3-step math problem:
    - Each step has a single-pass accuracy of ~0.60, so full 3-step greedy accuracy is 0.6^3 = 0.216.
    - Wrong answers scatter across random wrong numbers; right answers agree on the true target.
    - A Process Reward Model (PRM) scores each step noisily (~85% precision) to prune bad branches.
    """
    rng = random.Random(seed)
    greedy_correct = 0
    maj_correct = 0
    prm_correct = 0

    for _ in range(n_problems):
        true_ans = 42
        # Greedy single pass
        if rng.random() < 0.216:
            greedy_correct += 1

        # Sample N=16 independent traces
        candidates: List[Tuple[int, float]] = []
        for _ in range(n_samples):
            step_scores = []
            all_steps_ok = True
            for _step in range(3):
                step_ok = rng.random() < 0.60
                if not step_ok:
                    all_steps_ok = False
                # Noisy PRM score for this step
                prm_score = rng.uniform(0.7, 1.0) if step_ok else rng.uniform(0.1, 0.65)
                step_scores.append(prm_score)

            ans = true_ans if all_steps_ok else rng.randint(10, 35)
            # PRM trajectory score = min(step_scores) (weakest-link step!)
            candidates.append((ans, min(step_scores)))

        if majority_vote([a for a, _ in candidates]) == true_ans:
            maj_correct += 1
        if max(candidates, key=lambda item: item[1])[0] == true_ans:
            prm_correct += 1

    print(f"Test-Time Compute Benchmark ({n_problems} 3-step problems, N={n_samples})")
    print("-" * 64)
    print(f"Greedy (pass@1):           {greedy_correct / n_problems:.1%}")
    print(f"Majority Vote (N={n_samples}):      {maj_correct / n_problems:.1%}")
    print(f"PRM Best-of-N (N={n_samples}):      {prm_correct / n_problems:.1%}")
    print(f"Theoretical upper bound:   {p_success_at_n(0.216, n_samples):.1%}")


if __name__ == "__main__":
    simulate_reasoning_benchmark()
