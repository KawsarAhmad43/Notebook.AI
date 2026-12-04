"""
Exercise 12.4.1: Build a Mini Stateful Graph Runtime (Researcher -> Coder -> Critic + HITL)

Complete the TODOs in `MiniStateGraph` and run `python exercises/verify_ex_01.py`.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

END = "__END__"


class MiniStateGraph:
    """
    TODO:
    Implement a stateful graph runtime supporting:
    1. `add_node(name, fn)`
    2. `add_edge(src, dst)` and `add_conditional_edges(src, router_fn)`
    3. `set_entry_point(name, interrupt_before=None)`
    4. `invoke(thread_id, initial_state=None, resume_update=None)`:
       - Apply state updates using `self.reducers` if a reducer exists for a key,
         otherwise overwrite: State_{t+1} = Reduce(State_t, Node_i(State_t)).
       - If `curr in self.interrupt_before` (and we are not resuming onto `curr`),
         save a checkpoint in `self.checkpoints[thread_id]` and return:
         {"status": "paused_hitl", "paused_at": curr, "state": state}.
       - When resumed with `thread_id`, merge `resume_update` into the saved state
         and continue execution from `cp["next_node"]`.
       - When `curr == END`, return {"status": "completed", "state": state}.
    """

    def __init__(self, reducers: Optional[Dict[str, Callable[[Any, Any], Any]]] = None) -> None:
        self.nodes: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_edges: Dict[str, Callable[[Dict[str, Any]], str]] = {}
        self.reducers = reducers or {}
        self.entry_point: Optional[str] = None
        self.interrupt_before: set[str] = set()
        self.checkpoints: Dict[str, Dict[str, Any]] = {}

    def add_node(self, name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        self.nodes[name] = fn

    def set_entry_point(self, name: str, interrupt_before: Optional[List[str]] = None) -> None:
        self.entry_point = name
        self.interrupt_before = set(interrupt_before or [])

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(self, src: str, router_fn: Callable[[Dict[str, Any]], str]) -> None:
        self.conditional_edges[src] = router_fn

    def _apply_delta(self, state: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
        # TODO 1: Merge delta into a deep copy of state using self.reducers
        raise NotImplementedError("Implement _apply_delta")

    def invoke(
        self,
        thread_id: str,
        initial_state: Optional[Dict[str, Any]] = None,
        resume_update: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        # TODO 2: Implement execution loop with checkpointing and HITL pause/resume
        raise NotImplementedError("Implement invoke")
