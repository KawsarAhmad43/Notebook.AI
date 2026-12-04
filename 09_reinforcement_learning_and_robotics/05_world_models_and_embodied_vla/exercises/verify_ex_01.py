"""Verification suite for Ex 09.5.1: MCTS with PUCT on Tic-Tac-Toe."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "implementations")))

from mcts_planner import TicTacToe  # noqa: E402
from ex_01_mcts_puct import MCTSNode, backpropagate, mcts_search, puct_score  # noqa: E402


def test_puct_score() -> None:
    child = MCTSNode(TicTacToe(), prior=0.5)
    child.visits = 3
    child.value_sum = 1.5  # Q = 0.5
    score = puct_score(parent_visits=16, child=child, c_puct=2.0)
    # 0.5 + 2.0 * 0.5 * sqrt(16) / (1 + 3) = 0.5 + 1.0 * 4 / 4 = 1.5
    assert abs(score - 1.5) < 1e-6, f"Expected 1.5, got {score}"


def test_backpropagate_sign_flip() -> None:
    root = MCTSNode(TicTacToe())
    child = MCTSNode(TicTacToe().step(0), parent=root)
    grandchild = MCTSNode(child.state.step(1), parent=child)

    # Leaf player won (+1.0) -> parent (`child`'s player) lost (-1.0) -> root's parent (+1.0)
    backpropagate(grandchild, leaf_value_for_leaf_player=1.0)
    assert grandchild.visits == 1 and abs(grandchild.value_sum - (-1.0)) < 1e-6
    assert child.visits == 1 and abs(child.value_sum - 1.0) < 1e-6
    assert root.visits == 1 and abs(root.value_sum - (-1.0)) < 1e-6


def test_mcts_tactical_moves() -> None:
    # 1. Immediate win for X (+1) at index 2
    win_board = (
        1,  1,  0,
       -1, -1,  0,
        0,  0,  0,
    )
    assert mcts_search(TicTacToe(win_board, player=1), num_simulations=200) == 2

    # 2. Immediate block for O (-1) at index 2
    block_board = (
        1,  1,  0,
        0, -1,  0,
        0,  0,  0,
    )
    assert mcts_search(TicTacToe(block_board, player=-1), num_simulations=300) == 2


if __name__ == "__main__":
    test_puct_score()
    test_backpropagate_sign_flip()
    test_mcts_tactical_moves()
    print("All 09.05 verification tests passed!")
