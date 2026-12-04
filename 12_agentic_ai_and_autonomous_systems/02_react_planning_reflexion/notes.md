# 12.02 — ReAct, Plan-and-Execute, Reflexion & Workflows vs Agents

## 1. What You Will Learn & Real ML Problem

A team gets a ticket: *"Build an AI pipeline that reads an invoice PDF, extracts line items, converts currency, and writes a row to Postgres."* They immediately wrap an LLM in an open-ended autonomous agent framework. Suddenly:
- A deterministic 3-step task takes **14 LLM calls** and **22 seconds** because the agent second-guesses itself.
- When an API returns empty results, the agent calls the exact same tool 12 times in a row until it hits a $50/hour billing spike.

In this topic, you will learn **when to use a deterministic workflow vs an autonomous loop**, how to write a clean **ReAct loop** with loop detection and budgets, and how **Plan-and-Execute** and **Reflexion** improve reliability without framework bloat.

---

## 2. Watch It Break (Minimal Example)

Here is a naive agent loop with no step budget and no loop detection:

```python
while True:
    action = llm_decide(history)
    if action["name"] == "finish":
        break
    obs = run_tool(action["name"], action["args"])  # Suppose search("foo") returns "No results"
    history.append((action, obs))
    # Without loop detection or max_steps, the LLM often retries search("foo") forever!
```

What breaks:
1. **Compound error rate:** If each step has success probability $p = 0.95$, a 10-step trajectory only succeeds with probability:
   $$P_{\text{trajectory\_ok}} = \prod_{t=1}^{T} p_{\text{step}_t} = 0.95^{10} \approx 0.5987 \text{ (59.9\%!)}$$
2. **Unbounded cost & latency:** Without `max_steps`, `max_cost_usd`, and duplicate-call detection, one confused tool response turns into an infinite loop.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Deterministic Workflows vs Autonomous Agents

| Dimension | Deterministic Workflow (DAG) | Autonomous Agent (ReAct Loop) |
| :--- | :--- | :--- |
| **Control flow** | Hardcoded Python (`step1 -> step2 -> step3`) | LLM decides next tool at runtime |
| **Predictability** | High; fixed latency & cost | Variable; depends on observations |
| **Best for** | Invoice extraction, ETL, fixed RAG | Open-ended debugging, research, dynamic SQL |

**Rule of thumb:** Use a deterministic workflow whenever you can draw the flowchart on a whiteboard before seeing the user input. Only use an autonomous loop when the *number and order of steps* cannot be known in advance.

### B. ReAct (Reason -> Act -> Observe)

ReAct interleaves natural-language reasoning (`Thought`) with tool execution (`Action`) and environment feedback (`Observation`):

```
  [User Task]
       │
       ▼
  ┌─► Thought: "I need AMER revenue before applying the discount."
  │   Action:  sql_query("SELECT revenue FROM sales WHERE region='amer'")
  │      │
  │      ▼
  │   Guardrails: [Budget OK?] ─► [Loop Detected?] ─► [Execute Tool]
  │                                                        │
  └────────────────── Observation: "[[180000]]" ◄──────────┘
       │
       ▼ (when action == "finish")
  [Final Answer]
```

Two essential guardrails:
1. **Consecutive & Oscillating Loop Detection:** Track `(action, action_input)`. Halt or inject a warning if `history[-1] == history[-2]` (stuck on same call) or `history[-1] == history[-3]` and `history[-2] == history[-4]` (A-B-A-B ping-pong).
2. **Hard Budgets:** Enforce both `max_steps` and `max_cost_usd` before every LLM call.

### C. Plan-and-Execute, Reflexion & Tree-of-Thoughts

- **Plan-and-Execute:** A strong planner model writes a multi-step checklist upfront (`[1. Fetch schema, 2. Query sales, 3. Compute tax]`), and a cheaper/faster executor runs each step. Reduces thrashing on long tasks.
- **Reflexion (Episodic Self-Critique):** An *outer loop* around ReAct. When a trajectory fails an evaluator (e.g., unit test fails or wrong total), the agent writes a 1-sentence lesson (`"Trial 1 failed: forgot to check pricing.md for enterprise discount"`). On Trial 2, that lesson is injected into the prompt so it doesn't repeat the same mistake.
- **Tree-of-Thoughts (ToT):** Branches $b$ candidate thoughts at each step and scores them with a value function (beam search / BFS), useful for puzzles or synthesis where backtracking is cheap.

---

## 4. Code Walkthrough

Open `implementations/react_and_reflexion.py`:

- **`safe_math_eval` (lines 28–42):** Parses arithmetic with `ast.parse(..., mode="eval")` and allows *only* `ast.Constant` and whitelisted binary operators (`+`, `-`, `*`, `/`, `**`). Never use raw `eval()` in an agent tool!
- **`run_sql_readonly` (lines 55–63):** Blocks non-`SELECT` statements before touching SQLite.
- **`ReActAgent.detect_loop` (lines 103–109):** Catches both immediate repeats (`A -> A`) and 2-step oscillations (`A -> B -> A -> B`).
- **`ReActAgent.run` (lines 111–145):** Checks `max_cost_usd`, calls `llm_fn`, checks `finish`, checks `detect_loop`, executes the tool, and appends the `Observation` to `messages`.
- **`run_with_reflexion` (lines 152–173):** Runs up to `max_trials` of `ReActAgent`. When `evaluator(answer)` returns `False`, it appends the failure feedback to `reflections` and retries.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs & Rules of Thumb
- **Build the loop yourself first:** Top agent teams write their 40-line ReAct loop directly in Python before adopting heavy orchestration frameworks. You get full visibility into token counts, retries, and exact prompt formatting.
- **Compound reliability math:** If your workflow needs 99% reliability and each step is 95% accurate, an 8-step open loop (`0.95^8 = 66%`) will fail in production. Shrink the step count using deterministic pre/post-processing or coarser tools.

### Common Interview Traps
1. **Trap:** Putting an open-ended ReAct agent on a deterministic 3-step pipeline (classify -> extract -> format). It inflates p95 latency 5x and adds stochastic failure modes.
2. **Trap:** Using Python `eval()` for a calculator tool. An adversarial prompt or hallucinated string can execute arbitrary OS commands (`__import__('os').system(...)`). Always use an AST whitelist or sandboxed container.

### Practice Plan
1. Run the reference implementation:
   ```bash
   cd 12_agentic_ai_and_autonomous_systems/02_react_planning_reflexion
   python implementations/react_and_reflexion.py
   ```
2. Complete all 3 TODOs in `exercises/ex_01_react_agent.py` and verify:
   ```bash
   python exercises/verify_ex_01.py
   ```
