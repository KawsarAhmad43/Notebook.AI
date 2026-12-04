"""
Ex 09.5.1: Implement an MCTS solver with PUCT selection and zero-sum backpropagation.

Complete the TODOs below, then run:
    python exercises/verify_ex_01.py
"""

import math
import os
import random
import sys
from typing import Dict, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations")))
from mcts_planner import TicTacToe, random_rollout_value  # noqa: E402


class MCTSNode:
    def __init__(
        self,
        state: TicTacToe,
        parent: Optional["MCTSNode"] = None,
        prior: float = 1.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children: Dict[int, MCTSNode] = {}

    @property
    def q_value(self) -> float:
        return 0.0 if self.visits == 0 else self.value_sum / self.visits

    def select_child(self, c_puct: float = 1.4) -> Tuple[int, "MCTSNode"]:
        """
        Return `(action, child_node)` maximizing `puct_score(self.visits, child, c_puct)`.
        """
        raise NotImplementedError("Implement MCTSNode.select_child")


def puct_score(parent_visits: int, child: MCTSNode, c_puct: float = 1.4) -> float:
    """
    Compute the AlphaZero PUCT score:
      Q(s, a) + c_puct * P(s, a) * sqrt(max(1, parent_visits)) / (1 + N(s, a))

    Hint:
      `Q(s, a)` is `child.q_value`, `P(s, a)` is `child.prior`, and `N(s, a)` is `child.visits`.
    """
    raise NotImplementedError("Implement puct_score")


def backpropagate(leaf: MCTSNode, leaf_value_for_leaf_player: float) -> None:
    """
    Walk from `leaf` up to the root (`curr.parent`), incrementing `curr.visits += 1`
    and adding the alternating-sign value to `curr.value_sum`.

    Hint:
      Remember that `child.q_value` is evaluated by `child.parent` (who just moved
      to reach `child`). So at `leaf`, the value for `leaf.parent` is
      `-leaf_value_for_leaf_player`. Flip the sign at every step up the tree!
    """
    raise NotImplementedError("Implement backpropagate")


def mcts_search(
    root_state: TicTacToe,
    num_simulations: int = 300,
    c_puct: float = 1.4,
    seed: int = 42,
) -> int:
    """
    Run `num_simulations` MCTS iterations from `root_state` and return the
    most-visited legal action.

    TODO:
      1. Create `root = MCTSNode(root_state)` and expand its legal actions with uniform priors.
      2. For each simulation:
         - Select down while `node.children` is non-empty and `node.state.winner() is None`.
         - If terminal (`w is not None`), compute `value` (+1 if w == node.state.player, -1 if opponent, 0 if draw).
         - Else expand `node.children` with uniform priors and evaluate with `random_rollout_value(node.state, rng)`.
         - Call `backpropagate(node, value)`.
      3. Return the action in `root.children` with the highest `visits`.
    """
    raise NotImplementedError("Implement mcts_search")
