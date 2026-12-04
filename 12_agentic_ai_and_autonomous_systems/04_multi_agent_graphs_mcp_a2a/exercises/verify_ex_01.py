"""Verification suite for Exercise 12.4.1."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_stateful_graph import END, MiniStateGraph


def test_researcher_coder_critic_hitl() -> None:
    g = MiniStateGraph(reducers={"trace": lambda a, b: a + b})

    g.add_node("researcher", lambda s: {"spec": "O(log N)", "trace": ["researcher"]})
    g.add_node(
        "coder",
        lambda s: {
            "attempt": s.get("attempt", 0) + 1,
            "code": "fast" if s.get("attempt", 0) >= 1 else "slow",
            "trace": ["coder"],
        },
    )
    g.add_node("critic", lambda s: {"ok": s["code"] == "fast", "trace": ["critic"]})

    g.set_entry_point("researcher", interrupt_before=["critic"])
    g.add_edge("researcher", "coder")
    g.add_edge("coder", "critic")
    g.add_conditional_edges("critic", lambda s: END if s["ok"] else "coder")

    # 1. Pause before critic on attempt 1
    res1 = g.invoke("t1", {"trace": []})
    assert res1["status"] == "paused_hitl" and res1["paused_at"] == "critic"
    assert res1["state"]["attempt"] == 1

    # 2. Resume -> critic rejects "slow" -> coder runs attempt 2 -> pauses before critic
    res2 = g.invoke("t1", resume_update={})
    assert res2["status"] == "paused_hitl" and res2["state"]["attempt"] == 2

    # 3. Resume -> critic approves "fast" -> END
    res3 = g.invoke("t1", resume_update={"reviewer": "alice"})
    assert res3["status"] == "completed"
    assert res3["state"]["ok"] is True
    assert res3["state"]["reviewer"] == "alice"
    assert res3["state"]["trace"] == ["researcher", "coder", "critic", "coder", "critic"]
    print("[PASS] MiniStateGraph (Researcher -> Coder -> Critic + HITL)")


if __name__ == "__main__":
    test_researcher_coder_critic_hitl()
    print("\nAll Exercise 12.4.1 checks passed!")
