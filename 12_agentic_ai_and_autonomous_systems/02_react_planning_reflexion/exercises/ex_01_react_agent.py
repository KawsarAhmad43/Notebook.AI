"""
Exercise 12.2.1: Build a Pure-Python ReAct Agent with SQLite, Safe Math,
File Search, and Loop Guardrails.

Complete the 3 TODOs below and run `python exercises/verify_ex_01.py`.
"""

from __future__ import annotations

import ast
import operator
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def safe_math(expr: str) -> str:
    """
    TODO 1:
    Parse `expr` using `ast.parse(expr.strip(), mode="eval")` and evaluate ONLY
    numbers (`ast.Constant`) and binary ops in `_SAFE_OPS` (+, -, *, /).
    Raise ValueError for anything else (function calls, imports, attribute access).

    Hint:
    - Write a small recursive helper `_eval(node)` inside or above `safe_math`.
    - Return `str(result)`.
    """
    # TODO: replace with your implementation
    raise NotImplementedError("Implement safe_math")


def detect_loop(history: List[Tuple[str, str]]) -> bool:
    """
    TODO 2:
    Return True if `history` (list of (tool_name, tool_input) tuples) shows:
      1. Two identical consecutive calls: history[-1] == history[-2], OR
      2. A 2-step oscillation (A, B, A, B): len >= 4 and history[-1] == history[-3] and history[-2] == history[-4].
    Otherwise return False.
    """
    # TODO: replace with your implementation
    raise NotImplementedError("Implement detect_loop")


@dataclass
class LoopGuardReAct:
    llm_fn: Callable[[List[Dict[str, str]]], Dict[str, str]]
    tools: Dict[str, Callable[[str], str]]
    max_steps: int = 6

    def run(self, task: str) -> Dict[str, Any]:
        """
        TODO 3:
        Implement the ReAct loop:
        - Start messages = [{"role": "user", "content": task}]
        - For step in range(1, self.max_steps + 1):
            1. Call self.llm_fn(messages) -> {"thought": ..., "action": ..., "action_input": ...}
            2. If action == "finish", return {"status": "completed", "answer": action_input, "steps": step}
            3. Append (action, action_input) to history and check detect_loop(history).
               If True, return {"status": "loop_detected", "answer": None, "steps": step}
            4. Execute tool (or return helpful "Unknown tool ..." message if missing).
            5. Append assistant action and user observation to messages.
        - If loop finishes max_steps without "finish", return
          {"status": "budget_exceeded", "answer": None, "steps": self.max_steps}.
        """
        # TODO: replace with your implementation
        raise NotImplementedError("Implement LoopGuardReAct.run")
