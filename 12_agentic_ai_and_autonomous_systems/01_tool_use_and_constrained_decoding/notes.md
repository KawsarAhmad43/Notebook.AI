# 12.01 — Tool Use, Constrained Decoding FSMs & ACI Design

## 1. What You Will Learn & Real ML Problem

Imagine an autonomous billing agent calling a `charge_customer` tool in production. Most engineers assume that once an LLM scores high on reasoning benchmarks, it will reliably call APIs. In reality, **most agent failures happen at the tool boundary**:
- The model wraps JSON in markdown fences (` ```json ... ``` `) or adds a trailing comma, crashing `json.loads()`.
- The model passes `amount_cents: true` or `currency: "usd"` instead of `"USD"`, and your backend returns `"500 Internal Server Error"`.
- The model retries a timed-out payment call without an idempotency key, charging the customer twice.

In this topic, you will learn how to eliminate syntax failures completely using **Constrained Decoding Finite State Machines (FSMs)**, and how to design an **Agent-Computer Interface (ACI)** so the model self-corrects semantic errors in one turn.

---

## 2. Watch It Break (Minimal Example)

Here is what happens when you trust unconstrained LLM output and return opaque backend errors:

```python
import json

# Simulated LLM output with markdown wrapper + wrong type
llm_output = '```json\n{"customer_id": "c_1", "amount_cents": "25.00"}\n```'

# 1. Crashes immediately on json.loads
args = json.loads(llm_output)  # json.JSONDecodeError!

# 2. Even if parsed, passing "25.00" to an int API returns:
#    {"error": "500 Internal Server Error"}
# The agent has NO idea which field failed or what format was expected, so it loops.
```

Two things broke:
1. **Syntactic fragility:** Unconstrained sampling assigns non-zero probability to markdown ticks, prose, and invalid tokens.
2. **Opaque error feedback:** `"500 Error"` gives the model zero gradient-like signal in context to fix its next tool call.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Constrained Decoding with Token-Level FSM Masks

Instead of hoping the LLM outputs valid JSON and fixing it afterward, **Constrained Decoding** forces every sampled token to obey a grammar *during* token generation.

1. You compile a JSON Schema (or Context-Free Grammar) into a **Finite State Machine (FSM)**.
2. At each decoding step $t$, the FSM is in some state $s_t$. We know the exact subset of vocabulary tokens $\text{FSM.allowed}(s_t)$ that can legally continue the JSON from state $s_t$.
3. Before softmax, we apply a mask to the raw logit vector $\text{logits} \in \mathbb{R}^{|V|}$:

$$\text{logits}_{\text{masked}}[v] = \begin{cases} \text{logits}[v] & \text{if } v \in \text{FSM.allowed}(s_t) \\ -\infty & \text{otherwise} \end{cases}$$

When softmax runs, $e^{-\infty} = 0$. Illegal tokens have **exactly zero probability**.

```
Raw Logits (vocab size |V|)         FSM State: COLON_1
  "oops"       : 10.0  ───────┐
  "drop_table" :  9.5  ───────┼──► Mask disallowed to -inf ──►  "oops"       : -inf (p=0.0)
  "calc"       :  3.2  ───────┼──► Keep allowed tokens      ──►  "drop_table" : -inf (p=0.0)
  "search"     :  0.5  ───────┘                                  "calc"       :  3.2 (chosen!)
                                                                 "search"     :  0.5
```

**Concrete example:** Suppose the vocabulary has 21 tokens, and the FSM expects `{"action":"<search|calc>","limit":<1..9>}`. Even if `"oops"` has logit `10.0` in state `START`, the only allowed token is `"{"`, so `"{"` is selected with probability `1.0` and the FSM transitions to `OPEN_BRACE`.

> **Important nuance:** Constrained decoding guarantees **syntax** (valid JSON matching field types), *not* **semantics** (e.g., picking the right `customer_id`). Also, over-constraining a model to output JSON *immediately* without letting it think first can hurt reasoning accuracy—which is why production systems allow a `<thought>` block or `reasoning` field before the tool call.

### B. Agent-Computer Interface (ACI) Design

Coined in the SWE-agent paper and used across frontier labs, **ACI** is to agents what UI/UX is to humans:
1. **Crisp schemas & enums:** Use `enum: ["USD", "EUR"]` instead of `type: "string"` with a vague description.
2. **Actionable, self-correcting error messages:** Never return `"400 Bad Request"`. Return:
   `"$.amount_cents: expected integer, got bool (True) | $.currency: invalid value 'GBP'. Must be one of ['USD', 'EUR']. Example: {\"customer_id\": \"cust_123\", \"amount_cents\": 2500, \"currency\": \"USD\"}"`
3. **Python `bool` trap:** In Python, `isinstance(True, int)` evaluates to `True`! Always check `not isinstance(val, bool)` before `isinstance(val, int)`.
4. **Idempotency keys:** Agents retry on timeouts. Every mutating tool (`charge_customer`, `send_email`, `create_ticket`) must accept an `idempotency_key` so retries replay the cached response instead of duplicating side effects.

---

## 4. Code Walkthrough

Open `implementations/constrained_fsm_and_aci.py`:

- **`JsonObjectFSM` (lines 20–62):** Stores a `TRANSITIONS` table mapping `(state, token) -> next_state`. `mask_logits(raw_logits)` walks the vocabulary and replaces any token not in `allowed_tokens()` with `float("-inf")`.
- **`simulate_constrained_decoding()` (lines 65–95):** Sets adversarial logits (`"oops" = 10.0`, `'"drop_table"' = 9.5`) at every step, applies `fsm.mask_logits`, takes `argmax`, and advances the FSM. It produces valid JSON 100% of the time.
- **`validate_schema()` (lines 102–145):** Recursively validates `object`, `string`, and `integer` types, tracking the exact JSONPath (`$.amount_cents`) so every error pinpoints the broken field.
- **`ToolDispatcher` (lines 160–225):** Executes a 5-stage pipeline: tool lookup -> JSON parsing -> schema validation -> idempotency cache check -> tool execution.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs & Rules of Thumb
- **Precomputed DFA bitmasks:** In vLLM / Outlines / llama.cpp, the FSM mask is precomputed once per schema into a bitmask per state, adding `< 50 microseconds` overhead per token.
- **When NOT to constrain:** If you force strict JSON on complex reasoning tasks without a scratchpad field, accuracy drops. Give the model a `thought` or `plan` field first, or use two-pass generation.

### Common Interview Traps
1. **Trap:** *"We'll just upgrade from an 8B model to a 70B model to fix tool call failures."*
   **Reality:** Improving ACI (enums, actionable error messages, concrete examples in tool descriptions) routinely boosts tool-use reliability more than upgrading model size.
2. **Trap:** Returning `"500 Error"` or raw Python tracebacks to the model. Tracebacks waste context tokens and confuse the agent; structured, one-line actionable errors fix the call on the very next turn.

### Practice Plan
1. Run the reference implementation:
   ```bash
   cd 12_agentic_ai_and_autonomous_systems/01_tool_use_and_constrained_decoding
   python implementations/constrained_fsm_and_aci.py
   ```
2. Complete all 3 TODOs in `exercises/ex_01_strict_tool_dispatcher.py` and verify:
   ```bash
   python exercises/verify_ex_01.py
   ```
