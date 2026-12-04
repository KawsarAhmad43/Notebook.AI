"""
09.05 — Model-Based RL: AlphaZero-style MCTS with PUCT on Tic-Tac-Toe

Pure Python implementation of the 4-phase MCTS loop:
  1. Select: descend tree maximizing PUCT(s, a) = Q(s, a) + c * P(s, a) * sqrt(N_parent) / (1 + N(s, a))
  2. Expand: create child nodes for all legal moves at a leaf
  3. Evaluate: score leaf (terminal outcome or heuristic/rollout value in [-1, 1])
  4. Backpropagate: walk up to root, flipping value sign at each 2-player turn
"""

import math
import random
from typing import Dict, List, Optional, Tuple


class TicTacToe:
    """Zero-sum 3x3 board game. Player +1 (X) vs Player -1 (O)."""

    WIN_LINES = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6),
    ]

    def __init__(self, board: Optional[Tuple[int, ...]] = None, player: int = 1) -> None:
        self.board = board if board is not None else (0,) * 9
        self.player = player  # +1 or -1 (player to move)

    def legal_actions(self) -> List[int]:
        return [i for i, v in enumerate(self.board) if v == 0]

    def step(self, action: int) -> "TicTacToe":
        assert self.board[action] == 0, f"Illegal move {action}"
        b = list(self.board)
        b[action] = self.player
        return TicTacToe(tuple(b), -self.player)

    def winner(self) -> Optional[int]:
        for a, b, c in self.WIN_LINES:
            s = self.board[a] + self.board[b] + self.board[c]
            if s == 3:
                return 1
            if s == -3:
                return -1
        if 0 not in self.board:
            return 0  # draw
        return None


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
        # Value from the perspective of the PARENT who chose this node's action.
        return 0.0 if self.visits == 0 else self.value_sum / self.visits

    def is_expanded(self) -> bool:
        return len(self.children) > 0


def puct_score(parent_visits: int, child: MCTSNode, c_puct: float = 1.4) -> float:
    """AlphaZero PUCT: Q(s, a) + c * P(s, a) * sqrt(sum_b N(s, b)) / (1 + N(s, a))."""
    exploration = c_puct * child.prior * math.sqrt(max(1, parent_visits)) / (1 + child.visits)
    return child.q_value + exploration


def random_rollout_value(state: TicTacToe, rng: random.Random) -> float:
    """Estimate value from `state.player`'s perspective via random playout."""
    curr = state
    while True:
        w = curr.winner()
        if w is not None:
            if w == 0:
                return 0.0
            return 1.0 if w == state.player else -1.0
        curr = curr.step(rng.choice(curr.legal_actions()))


def mcts_search(
    root_state: TicTacToe,
    num_simulations: int = 200,
    c_puct: float = 1.4,
    seed: int = 42,
) -> int:
    """Run MCTS from `root_state` and return the most-visited legal action."""
    rng = random.Random(seed)
    root = MCTSNode(root_state)

    # Expand root with uniform priors
    legal = root_state.legal_actions()
    for a in legal:
        root.children[a] = MCTSNode(root_state.step(a), parent=root, prior=1.0 / len(legal))

    for _ in range(num_simulations):
        node = root
        # 1. Select
        while node.is_expanded() and node.state.winner() is None:
            _, node = max(
                node.children.items(),
                key=lambda kv: puct_score(node.visits, kv[1], c_puct=c_puct),
            )

        # 2. Expand & Evaluate
        w = node.state.winner()
        if w is not None:
            # Terminal value from `node.state.player` perspective
            value = 0.0 if w == 0 else (1.0 if w == node.state.player else -1.0)
        else:
            actions = node.state.legal_actions()
            for a in actions:
                node.children[a] = MCTSNode(node.state.step(a), parent=node, prior=1.0 / len(actions))
            value = random_rollout_value(node.state, rng)

        # 3. Backpropagate: flip sign each step because child's value is opponent's loss
        curr: Optional[MCTSNode] = node
        val_for_parent = -value
        while curr is not None:
            curr.visits += 1
            curr.value_sum += val_for_parent
            val_for_parent = -val_for_parent
            curr = curr.parent

    best_action = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
    return best_action


def main() -> None:
    # Threat scenario: X has (0, 1), O must block at 2!
    board = (
        1,  1,  0,
        0, -1,  0,
        0,  0,  0,
    )
    state = TicTacToe(board=board, player=-1)
    action = mcts_search(state, num_simulations=300)
    print(f"O chooses action {action} (expected 2 to block X's immediate win)")


if __name__ == "__main__":
    main()
