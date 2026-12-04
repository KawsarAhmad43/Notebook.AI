"""Verification suite for Exercise 12.1.1."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex_01_strict_tool_dispatcher import StrictToolDispatcher, apply_fsm_mask, validate_tool_args


def test_apply_fsm_mask() -> None:
    vocab = ["{", "}", "oops", '"search"', "5"]
    logits = [1.0, 2.0, 99.0, 3.0, 4.0]
    masked = apply_fsm_mask(logits, vocab, {"{", '"search"'})
    assert masked[0] == 1.0
    assert math.isinf(masked[1]) and masked[1] < 0
    assert math.isinf(masked[2]) and masked[2] < 0
    assert masked[3] == 3.0
    assert math.isinf(masked[4]) and masked[4] < 0
    print("[PASS] apply_fsm_mask")


def test_validate_tool_args() -> None:
    schema = {
        "type": "object",
        "required": ["mode", "limit"],
        "additionalProperties": False,
        "properties": {
            "mode": {"type": "string", "enum": ["fast", "deep"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10},
        },
    }
    assert validate_tool_args({"mode": "fast", "limit": 5}, schema) == []

    # Bool must NOT pass as integer
    errs_bool = validate_tool_args({"mode": "fast", "limit": True}, schema)
    assert any("$.limit" in e for e in errs_bool), f"Expected $.limit error, got {errs_bool}"

    # Out of range + bad enum + extra property
    errs_multi = validate_tool_args({"mode": "turbo", "limit": 50, "extra": 1}, schema)
    assert len(errs_multi) >= 3, f"Expected >=3 errors, got {errs_multi}"
    print("[PASS] validate_tool_args")


def test_strict_dispatcher() -> None:
    calls = 0

    def run_query(args: dict) -> dict:
        nonlocal calls
        calls += 1
        return {"rows": args["limit"], "mode": args["mode"]}

    disp = StrictToolDispatcher()
    disp.register(
        "query_db",
        {
            "type": "object",
            "required": ["mode", "limit"],
            "additionalProperties": False,
            "properties": {
                "mode": {"type": "string", "enum": ["fast", "deep"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
        },
        run_query,
    )

    r_unknown = disp.dispatch("nope", {})
    assert r_unknown["ok"] is False and r_unknown["error_type"] == "UnknownTool"
    assert "query_db" in r_unknown["message"]

    r_bad_json = disp.dispatch("query_db", "{bad json")
    assert r_bad_json["ok"] is False and r_bad_json["error_type"] == "MalformedJSON"

    r_bad_schema = disp.dispatch("query_db", '{"mode": "wrong", "limit": 0}')
    assert r_bad_schema["ok"] is False and r_bad_schema["error_type"] == "SchemaValidationError"
    assert "$.mode" in r_bad_schema["message"] and "$.limit" in r_bad_schema["message"]

    r_ok_1 = disp.dispatch("query_db", '{"mode": "fast", "limit": 3}', idempotency_key="k1")
    r_ok_2 = disp.dispatch("query_db", '{"mode": "fast", "limit": 3}', idempotency_key="k1")
    assert r_ok_1["ok"] is True and r_ok_1["idempotent_replay"] is False
    assert r_ok_2["ok"] is True and r_ok_2["idempotent_replay"] is True
    assert calls == 1, f"Expected 1 execution, got {calls}"
    print("[PASS] StrictToolDispatcher")


if __name__ == "__main__":
    test_apply_fsm_mask()
    test_validate_tool_args()
    test_strict_dispatcher()
    print("\nAll Exercise 12.1.1 checks passed!")
