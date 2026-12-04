"""
12.01 Implementation: Constrained Decoding FSM + Strict ACI Tool Dispatcher
Pure Python (zero external dependencies).

Demonstrates:
1. Token-level Finite State Machine (FSM) logit masking for guaranteed valid JSON.
2. Strict JSON Schema validator with actionable, self-correcting error messages.
3. Idempotent Agent-Computer Interface (ACI) tool dispatcher.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Part 1: Token-Level Constrained Decoding FSM Simulator
# ---------------------------------------------------------------------------

class JsonObjectFSM:
    """
    A minimal character/token-level Finite State Machine for generating:
        {"action":"<search|calc>","limit":<1..9>}

    In production (Outlines, vLLM, llama.cpp), a full JSON Schema is compiled
    into a regex/CFG, then into a DFA where each state precomputes a bitmask
    over the entire 32k-128k token vocabulary. Here we simulate the exact
    masking math on a small token vocabulary.
    """

    # Transitions: state -> {allowed_token: next_state}
    TRANSITIONS: Dict[str, Dict[str, str]] = {
        "START": {"{": "OPEN_BRACE"},
        "OPEN_BRACE": {'"action"': "KEY_ACTION"},
        "KEY_ACTION": {":": "COLON_1"},
        "COLON_1": {'"search"': "VAL_ACTION", '"calc"': "VAL_ACTION"},
        "VAL_ACTION": {",": "COMMA"},
        "COMMA": {'"limit"': "KEY_LIMIT"},
        "KEY_LIMIT": {":": "COLON_2"},
        "COLON_2": {str(d): "VAL_LIMIT" for d in range(1, 10)},
        "VAL_LIMIT": {"}": "END"},
        "END": {"<EOS>": "DONE"},
    }

    def __init__(self, vocab: List[str]) -> None:
        self.vocab = vocab
        self.token_to_id = {tok: i for i, tok in enumerate(vocab)}
        self.state = "START"

    def allowed_tokens(self) -> Set[str]:
        return set(self.TRANSITIONS.get(self.state, {}).keys())

    def mask_logits(self, raw_logits: List[float]) -> List[float]:
        """
        Core Constrained Decoding equation:
            logits_masked[v] = logits[v] if v in FSM.allowed(state) else -inf
        """
        if len(raw_logits) != len(self.vocab):
            raise ValueError(f"Expected {len(self.vocab)} logits, got {len(raw_logits)}")
        allowed = self.allowed_tokens()
        return [
            raw_logits[i] if self.vocab[i] in allowed else float("-inf")
            for i in range(len(self.vocab))
        ]

    def step(self, token: str) -> str:
        allowed = self.TRANSITIONS.get(self.state, {})
        if token not in allowed:
            raise ValueError(f"Token {token!r} illegal in state {self.state}; allowed={set(allowed)}")
        self.state = allowed[token]
        return self.state


def simulate_constrained_decoding() -> str:
    vocab = [
        "{", "}", ":", ",", '"action"', '"limit"',
        '"search"', '"calc"', '"drop_table"',
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "0",
        "oops", "<EOS>",
    ]
    fsm = JsonObjectFSM(vocab)

    # Adversarial raw logits: model "wants" to output "oops" (logit=10.0) or '"drop_table"' (9.5)
    # at every step, while valid tokens have lower raw logits.
    generated: List[str] = []
    step_idx = 0
    while fsm.state != "DONE":
        raw_logits = [0.5] * len(vocab)
        raw_logits[vocab.index("oops")] = 10.0
        raw_logits[vocab.index('"drop_table"')] = 9.5
        raw_logits[vocab.index('"calc"')] = 3.2
        raw_logits[vocab.index("5")] = 4.1

        masked = fsm.mask_logits(raw_logits)
        # Argmax over masked logits
        best_id = max(range(len(vocab)), key=lambda i: masked[i])
        if math.isinf(masked[best_id]) and masked[best_id] < 0:
            raise RuntimeError(f"Deadlock in FSM state {fsm.state}")

        chosen_tok = vocab[best_id]
        fsm.step(chosen_tok)
        if chosen_tok != "<EOS>":
            generated.append(chosen_tok)
        step_idx += 1

    output_str = "".join(generated)
    parsed = json.loads(output_str)
    print(f"[FSM] Generated guaranteed valid JSON in {step_idx} steps: {parsed}")
    return output_str


# ---------------------------------------------------------------------------
# Part 2: Strict Schema Validator + Actionable ACI Error Feedback
# ---------------------------------------------------------------------------

def validate_schema(payload: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    """
    Validate payload against a JSON-Schema-like dict.
    Returns a list of actionable, self-correcting error strings for the LLM.
    """
    errors: List[str] = []
    expected_type = schema.get("type")

    if expected_type == "object":
        if not isinstance(payload, dict):
            return [f"{path}: expected object (dict), got {type(payload).__name__} ({payload!r})."]
        props = schema.get("properties", {})
        required = schema.get("required", [])
        for req in required:
            if req not in payload:
                hint = props.get(req, {}).get("description", "required field")
                errors.append(f"{path}.{req}: missing required field ({hint}).")
        if schema.get("additionalProperties") is False:
            extra = set(payload.keys()) - set(props.keys())
            if extra:
                errors.append(
                    f"{path}: unexpected field(s) {sorted(extra)}. Allowed fields: {sorted(props.keys())}."
                )
        for key, val in payload.items():
            if key in props:
                errors.extend(validate_schema(val, props[key], path=f"{path}.{key}"))
        return errors

    if expected_type == "string":
        if not isinstance(payload, str):
            return [f"{path}: expected string, got {type(payload).__name__} ({payload!r})."]
        if "enum" in schema and payload not in schema["enum"]:
            return [f"{path}: invalid value {payload!r}. Must be one of {schema['enum']}."]
        if "minLength" in schema and len(payload) < schema["minLength"]:
            return [f"{path}: string length {len(payload)} < minLength {schema['minLength']}."]
        return errors

    if expected_type == "integer":
        # Note: in Python, isinstance(True, int) is True, so explicitly exclude bool!
        if isinstance(payload, bool) or not isinstance(payload, int):
            return [f"{path}: expected integer, got {type(payload).__name__} ({payload!r})."]
        if "minimum" in schema and payload < schema["minimum"]:
            return [f"{path}: value {payload} < minimum {schema['minimum']}."]
        if "maximum" in schema and payload > schema["maximum"]:
            return [f"{path}: value {payload} > maximum {schema['maximum']}."]
        return errors

    return errors


# ---------------------------------------------------------------------------
# Part 3: Idempotent ACI Tool Dispatcher
# ---------------------------------------------------------------------------

@dataclass
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]
    fn: Callable[[Dict[str, Any]], Dict[str, Any]]
    example_call: Dict[str, Any]


@dataclass
class ToolDispatcher:
    tools: Dict[str, ToolSpec] = field(default_factory=dict)
    idempotency_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        self.tools[spec.name] = spec

    def dispatch(
        self,
        tool_name: str,
        raw_args: Any,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        # 1. Check tool existence with helpful suggestions
        if tool_name not in self.tools:
            return {
                "ok": False,
                "error_type": "UnknownTool",
                "message": f"Tool {tool_name!r} does not exist. Available tools: {sorted(self.tools.keys())}.",
            }

        spec = self.tools[tool_name]

        # 2. Parse JSON if raw_args is a string
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return {
                    "ok": False,
                    "error_type": "MalformedJSON",
                    "message": (
                        f"Arguments must be valid JSON ({exc}). "
                        f"Example valid call: {json.dumps(spec.example_call)}"
                    ),
                }
        else:
            args = raw_args

        # 3. Validate against strict schema
        validation_errors = validate_schema(args, spec.schema)
        if validation_errors:
            return {
                "ok": False,
                "error_type": "SchemaValidationError",
                "message": " | ".join(validation_errors) + f" Example: {json.dumps(spec.example_call)}",
            }

        # 4. Idempotency check (prevents duplicate side effects on retries)
        if idempotency_key is not None:
            cache_key = f"{tool_name}:{idempotency_key}"
            if cache_key in self.idempotency_cache:
                cached = dict(self.idempotency_cache[cache_key])
                cached["idempotent_replay"] = True
                return cached

        # 5. Execute tool
        try:
            result = spec.fn(args)
        except Exception as exc:
            return {
                "ok": False,
                "error_type": "ExecutionError",
                "message": f"Tool {tool_name!r} failed cleanly: {exc}. Adjust parameters and retry.",
            }

        response = {"ok": True, "result": result, "idempotent_replay": False}
        if idempotency_key is not None:
            self.idempotency_cache[f"{tool_name}:{idempotency_key}"] = response
        return response


def main() -> None:
    print("=== 1. Constrained Decoding FSM Simulation ===")
    simulate_constrained_decoding()

    print("\n=== 2. ACI Strict Tool Dispatcher Demo ===")
    ledger: List[Dict[str, Any]] = []

    def charge_customer(args: Dict[str, Any]) -> Dict[str, Any]:
        ledger.append(args)
        return {"charged_cents": args["amount_cents"], "currency": args["currency"], "tx_count": len(ledger)}

    dispatcher = ToolDispatcher()
    dispatcher.register(
        ToolSpec(
            name="charge_customer",
            description="Charge a customer in integer cents. Always pass an idempotency_key on retries.",
            schema={
                "type": "object",
                "required": ["customer_id", "amount_cents", "currency"],
                "additionalProperties": False,
                "properties": {
                    "customer_id": {"type": "string", "minLength": 3, "description": "Customer ID like 'cust_123'"},
                    "amount_cents": {"type": "integer", "minimum": 100, "maximum": 100000},
                    "currency": {"type": "string", "enum": ["USD", "EUR"]},
                },
            },
            fn=charge_customer,
            example_call={"customer_id": "cust_123", "amount_cents": 2500, "currency": "USD"},
        )
    )

    # Bad call: bool passed as integer, invalid currency, extra field
    bad_resp = dispatcher.dispatch(
        "charge_customer",
        {"customer_id": "cust_99", "amount_cents": True, "currency": "GBP", "note": "extra"},
    )
    print("Bad call feedback ->", bad_resp["message"])

    # Good call + retry with same idempotency_key
    r1 = dispatcher.dispatch(
        "charge_customer",
        {"customer_id": "cust_99", "amount_cents": 2500, "currency": "USD"},
        idempotency_key="req_abc_1",
    )
    r2 = dispatcher.dispatch(
        "charge_customer",
        {"customer_id": "cust_99", "amount_cents": 2500, "currency": "USD"},
        idempotency_key="req_abc_1",
    )
    print("First execution ->", r1)
    print("Idempotent retry ->", r2)
    assert len(ledger) == 1, "Customer must only be charged once!"


if __name__ == "__main__":
    main()
