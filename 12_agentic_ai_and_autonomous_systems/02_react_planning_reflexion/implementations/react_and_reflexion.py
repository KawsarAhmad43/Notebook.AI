"""
12.02 Implementation: Framework-Free ReAct + Reflexion Agent
Pure Python (zero external dependencies; uses stdlib sqlite3 & ast).

Demonstrates:
1. 4 real tools: SQLite query, AST-safe math evaluator, file search, finish.
2. ReAct control loop (Reason -> Act -> Observe) with step & cost budgets.
3. Loop detection (identical repeat & A-B-A-B cycle detection).
4. Reflexion outer loop (episodic self-critique on failed attempts).
"""

from __future__ import annotations

import ast
import json
import operator
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Safe Tools (SQLite, AST Math, File Search)
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_node(node.left), _eval_ast_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast_node(node.operand))
    raise ValueError(f"Disallowed expression node: {type(node).__name__}")


def safe_math_eval(expression: str) -> str:
    """Evaluate basic arithmetic safely using Python's AST (no raw eval)."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval_ast_node(tree.body)
    return str(round(result, 6))


def build_sample_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE sales (region TEXT, revenue INTEGER, units INTEGER)")
    conn.executemany(
        "INSERT INTO sales VALUES (?, ?, ?)",
        [("apac", 120000, 400), ("emea", 95000, 310), ("amer", 180000, 520)],
    )
    conn.commit()
    return conn


def run_sql_readonly(conn: sqlite3.Connection, query: str) -> str:
    q = query.strip()
    if not q.upper().startswith("SELECT"):
        return "Error: Only read-only SELECT queries are permitted."
    try:
        rows = conn.execute(q).fetchall()
        return json.dumps(rows)
    except sqlite3.Error as exc:
        return f"SQLite error: {exc}"


SAMPLE_FILES = {
    "pricing.md": "Standard discount for AMER enterprise tier is 15% over 500 units.",
    "policy.md": "Refunds require VP approval if revenue > 100000.",
}


def file_search(keyword: str) -> str:
    matches = []
    for fname, content in SAMPLE_FILES.items():
        if keyword.lower() in content.lower():
            matches.append(f"{fname}: {content}")
    return "\n".join(matches) if matches else f"No files matched {keyword!r}."


# ---------------------------------------------------------------------------
# ReAct Agent with Budgets & Loop Detection
# ---------------------------------------------------------------------------

@dataclass
class StepTrace:
    step: int
    thought: str
    action: str
    action_input: str
    observation: str


@dataclass
class AgentResult:
    answer: Optional[str]
    status: str  # "completed", "loop_detected", "budget_exceeded"
    steps_used: int
    cost_usd: float
    traces: List[StepTrace] = field(default_factory=list)


class ReActAgent:
    def __init__(
        self,
        llm_fn: Callable[[List[Dict[str, str]]], Dict[str, str]],
        tools: Dict[str, Callable[[str], str]],
        max_steps: int = 8,
        max_cost_usd: float = 0.05,
        cost_per_step_usd: float = 0.005,
    ) -> None:
        self.llm_fn = llm_fn
        self.tools = tools
        self.max_steps = max_steps
        self.max_cost_usd = max_cost_usd
        self.cost_per_step_usd = cost_per_step_usd

    @staticmethod
    def detect_loop(history: List[Tuple[str, str]]) -> Optional[str]:
        """Detect identical consecutive calls or 2-step A-B-A-B oscillations."""
        if len(history) >= 2 and history[-1] == history[-2]:
            return f"Repeated identical action {history[-1][0]}({history[-1][1]!r}) twice."
        if len(history) >= 4 and history[-1] == history[-3] and history[-2] == history[-4]:
            return f"Oscillating A-B-A-B loop detected between {history[-2][0]} and {history[-1][0]}."
        return None

    def run(self, task: str, reflections: Optional[List[str]] = None) -> AgentResult:
        messages: List[Dict[str, str]] = [{"role": "user", "content": task}]
        if reflections:
            messages.append({
                "role": "system",
                "content": "Past failure lessons (do NOT repeat): " + " | ".join(reflections),
            })

        traces: List[StepTrace] = []
        action_history: List[Tuple[str, str]] = []
        total_cost = 0.0

        for step in range(1, self.max_steps + 1):
            if total_cost + self.cost_per_step_usd > self.max_cost_usd:
                return AgentResult(None, "budget_exceeded", step - 1, round(total_cost, 4), traces)

            total_cost += self.cost_per_step_usd
            decision = self.llm_fn(messages)
            thought = decision.get("thought", "")
            action = decision.get("action", "")
            action_input = decision.get("action_input", "")

            if action == "finish":
                traces.append(StepTrace(step, thought, action, action_input, "DONE"))
                return AgentResult(action_input, "completed", step, round(total_cost, 4), traces)

            action_history.append((action, action_input))
            loop_reason = self.detect_loop(action_history)
            if loop_reason:
                traces.append(StepTrace(step, thought, action, action_input, loop_reason))
                return AgentResult(None, "loop_detected", step, round(total_cost, 4), traces)

            if action not in self.tools:
                obs = f"Unknown tool {action!r}. Available: {sorted(self.tools.keys()) + ['finish']}"
            else:
                obs = self.tools[action](action_input)

            traces.append(StepTrace(step, thought, action, action_input, obs))
            messages.append({"role": "assistant", "content": f"Thought: {thought}\nAction: {action}({action_input})"})
            messages.append({"role": "user", "content": f"Observation: {obs}"})

        return AgentResult(None, "budget_exceeded", self.max_steps, round(total_cost, 4), traces)


# ---------------------------------------------------------------------------
# Reflexion Outer Loop (Episodic Self-Critique)
# ---------------------------------------------------------------------------

def run_with_reflexion(
    task: str,
    make_agent: Callable[[], ReActAgent],
    evaluator: Callable[[Optional[str]], Tuple[bool, str]],
    max_trials: int = 3,
) -> Tuple[AgentResult, List[str]]:
    """
    If the inner ReAct trajectory fails the evaluator, record an episodic
    critique and retry with that lesson injected into the next trial.
    """
    reflections: List[str] = []
    last_result: Optional[AgentResult] = None

    for trial in range(1, max_trials + 1):
        agent = make_agent()
        result = agent.run(task, reflections=reflections)
        last_result = result
        passed, feedback = evaluator(result.answer)
        print(f"[Reflexion Trial {trial}] status={result.status}, answer={result.answer!r}, passed={passed}")
        if passed:
            return result, reflections
        critique = f"Trial {trial} failed ({result.status}): {feedback}"
        reflections.append(critique)

    assert last_result is not None
    return last_result, reflections


def main() -> None:
    conn = build_sample_db()
    tools = {
        "sql_query": lambda q: run_sql_readonly(conn, q),
        "safe_math": safe_math_eval,
        "file_search": file_search,
    }

    # Simulated policy: on trial 1 (no reflections), it forgets the 15% discount;
    # on trial 2 (with reflection), it checks pricing.md and computes 180000 * 0.85.
    def scripted_llm(messages: List[Dict[str, str]]) -> Dict[str, str]:
        full_text = "\n".join(m["content"] for m in messages)
        has_reflection = "Past failure lessons" in full_text

        if not has_reflection:
            if "Observation:" not in full_text:
                return {"thought": "Query AMER revenue.", "action": "sql_query", "action_input": "SELECT revenue FROM sales WHERE region='amer'"}
            return {"thought": "Return raw revenue.", "action": "finish", "action_input": "180000"}

        # Trial 2 with reflection
        if "SELECT revenue" not in full_text:
            return {"thought": "Query AMER revenue.", "action": "sql_query", "action_input": "SELECT revenue FROM sales WHERE region='amer'"}
        if "pricing.md" not in full_text:
            return {"thought": "Check discount policy.", "action": "file_search", "action_input": "AMER"}
        if "153000" not in full_text:
            return {"thought": "Apply 15% discount.", "action": "safe_math", "action_input": "180000 * 0.85"}
        return {"thought": "Return discounted AMER revenue.", "action": "finish", "action_input": "153000.0"}

    def eval_fn(answer: Optional[str]) -> Tuple[bool, str]:
        if answer is None:
            return False, "No answer produced."
        if abs(float(answer) - 153000.0) < 1e-3:
            return True, "Exact match."
        return False, f"Expected discounted revenue 153000.0, got {answer}. Did you check pricing.md?"

    res, lessons = run_with_reflexion(
        "Compute net AMER revenue after enterprise discount.",
        lambda: ReActAgent(scripted_llm, tools, max_steps=6),
        eval_fn,
    )
    print(f"Final answer: {res.answer}, steps={res.steps_used}, lessons={lessons}")

    # Loop detection demo
    stuck_llm = lambda msgs: {"thought": "retry", "action": "file_search", "action_input": "AMER"}
    stuck_res = ReActAgent(stuck_llm, tools, max_steps=6).run("Find AMER")
    print(f"Loop guardrail test -> status={stuck_res.status}, steps={stuck_res.steps_used}")


if __name__ == "__main__":
    main()
