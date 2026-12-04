"""Verification suite for Exercise 12.2.1."""

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_react_agent import LoopGuardReAct, detect_loop, safe_math


def test_safe_math() -> None:
    assert float(safe_math("10 + 5 * 2")) == 20.0
    assert float(safe_math("(100 - 20) / 4")) == 20.0
    try:
        safe_math("__import__('os').system('echo hi')")
        raise AssertionError("Unsafe expression should have raised ValueError")
    except ValueError:
        pass
    print("[PASS] safe_math")


def test_detect_loop() -> None:
    assert detect_loop([("sql", "q1")]) is False
    assert detect_loop([("sql", "q1"), ("sql", "q1")]) is True
    assert detect_loop([("a", "1"), ("b", "2"), ("a", "1"), ("b", "2")]) is True
    assert detect_loop([("a", "1"), ("b", "2"), ("a", "2"), ("b", "2")]) is False
    print("[PASS] detect_loop")


def test_react_agent() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE items (name TEXT, price INTEGER)")
    conn.execute("INSERT INTO items VALUES ('gpu', 2000)")

    tools = {
        "sql": lambda q: str(conn.execute(q).fetchall()),
        "math": safe_math,
    }

    def smart_llm(msgs: list) -> dict:
        text = "\n".join(m["content"] for m in msgs)
        if "2000" not in text:
            return {"thought": "Get gpu price", "action": "sql", "action_input": "SELECT price FROM items WHERE name='gpu'"}
        if "2200" not in text:
            return {"thought": "Add 10% tax", "action": "math", "action_input": "2000 * 1.1"}
        return {"thought": "Done", "action": "finish", "action_input": "2200.0"}

    res = LoopGuardReAct(smart_llm, tools, max_steps=5).run("GPU price with 10% tax?")
    assert res["status"] == "completed" and float(res["answer"]) == 2200.0 and res["steps"] == 3

    # Test loop guardrail
    stuck = LoopGuardReAct(lambda m: {"thought": "t", "action": "sql", "action_input": "SELECT 1"}, tools, max_steps=5)
    res_stuck = stuck.run("loop")
    assert res_stuck["status"] == "loop_detected" and res_stuck["steps"] == 2

    # Test budget exceeded
    step_idx = 0
    def drift_llm(m: list) -> dict:
        nonlocal step_idx
        step_idx += 1
        return {"thought": "t", "action": "math", "action_input": f"{step_idx} + 1"}

    res_budget = LoopGuardReAct(drift_llm, tools, max_steps=3).run("drift")
    assert res_budget["status"] == "budget_exceeded" and res_budget["steps"] == 3
    print("[PASS] LoopGuardReAct")


if __name__ == "__main__":
    test_safe_math()
    test_detect_loop()
    test_react_agent()
    print("\nAll Exercise 12.2.1 checks passed!")
