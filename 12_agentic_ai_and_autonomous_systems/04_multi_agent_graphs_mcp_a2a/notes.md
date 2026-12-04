# 12.04 — Multi-Agent State Machines, MCP & A2A Protocols

## 1. What You Will Learn & Real ML Problem

A single ReAct loop works for 5-step tasks, but enterprise workflows (Researcher -> Coder -> Critic -> Deployer) need **checkpoints, human approvals, and standard tool/agent interfaces**. Without them, two classic failures happen:
1. **Chatty agent soup:** Teams spawn 6 agents that pass unstructured paragraphs back and forth, burning tokens and losing track of who owns the next step.
2. **N x M integration tax:** Every agent framework writes custom wrappers for GitHub, Slack, Postgres, and Jira. When you switch frameworks, you rewrite every tool integration.

In this topic, you will learn how to build a **typed Stateful Graph Runtime** with Human-in-the-Loop (HITL) pause/resume, and how **MCP (Model Context Protocol)** and **A2A (Agent-to-Agent)** standardize tool and agent boundaries.

---

## 2. Watch It Break (Minimal Example)

Look at what happens when multi-agent handoffs use unstructured prose without checkpoints or HITL gates:

```python
# BAD: Unstructured prose handoff + no checkpoint before destructive action
research_prose = researcher_agent.run("Optimize search")
coder_prose = coder_agent.run(f"Based on this chat: {research_prose}, write & deploy code")
# If deploy crashes or needs human approval, you lose all intermediate state
# and have to re-run Researcher + Coder from scratch!
```

Two things broke:
1. **No typed shared state:** The Coder has to parse free-form prose instead of reading `state["spec"]` and `state["revisions"]`.
2. **No durability / HITL pause:** You cannot pause before a risky step (`critic` / `deploy`), serialize state, wait 2 hours for a human engineer to click "Approve", and resume cleanly.

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Stateful Graph Runtime & Reducers

A stateful graph models a multi-agent workflow as a directed graph over a **typed shared state** $S_t$. Each node $N_i$ reads $S_t$ and returns a *partial delta*, which is merged via a reducer:

$$S_{t+1} = \text{Reduce}(S_t, N_i(S_t))$$

For example, `history` uses an append reducer (`a + b`), while `code` uses an overwrite reducer (`b`).

```
  [researcher] ──► [coder] ──► (HITL PAUSE) ──► [critic] ──(approved=True)──► [END]
                      ▲                            │
                      └──────(approved=False)──────┘
```

When `interrupt_before=["critic"]` is set:
1. The runtime executes `researcher` and `coder`.
2. Before running `critic`, it saves a `Checkpoint(thread_id, next_node="critic", state, step)` and returns `"paused_hitl"`.
3. Hours later, a human resumes `thread_id` with optional `resume_update={"human_note": "..."}`, and execution continues from `"critic"`.

### B. Orchestration Patterns

- **Router:** Classifies intent once and routes to 1 specialist.
- **Supervisor:** Central coordinator delegates subtasks to workers and synthesizes results.
- **Evaluator-Optimizer:** Generator (`coder`) + Reviewer (`critic`) loop until quality threshold is met.
- **Swarm / Blackboard:** Agents read/write to a shared blackboard state without a central boss.

### C. MCP vs A2A Protocols

- **MCP (Model Context Protocol):** Standardizes **Agent <-> Tool / Data** using JSON-RPC 2.0 (`tools/list`, `tools/call`, `resources/read`). Write an MCP server once, and any MCP-compatible client (Claude, Cursor, custom Python agent) can discover and invoke its tools.
- **A2A (Agent-to-Agent):** Standardizes **Agent <-> Agent** across different vendors/frameworks via an `AgentCard` (advertising capabilities & endpoint) and structured task handoffs.

---

## 4. Code Walkthrough

Open `implementations/stateful_graph_and_mcp.py`:

- **`StateGraph._reduce_state` (lines 48–56):** Deep-copies `state`, applies custom reducers (like list concatenation for `history`), and overwrites remaining keys.
- **`StateGraph.invoke` (lines 58–94):** Restores from `self.checkpoints[thread_id]` if resuming, checks `self.interrupt_before`, runs the node, and follows either `conditional_edges` or static `edges`.
- **`MCPServer.handle_jsonrpc` (lines 118–153):** Implements JSON-RPC 2.0 routing for `tools/list` and `tools/call`, returning structured `-32601` errors for unknown tools/methods.
- **`MCPClient` (lines 156–171):** Wraps JSON-RPC request IDs and parses tool results cleanly.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs & Rules of Thumb
- **MCP for tools, A2A for opaque peer agents:** Do not turn every simple Python function into an A2A microservice. Use MCP for tools/resources and typed state graphs for tightly coupled internal workflows.
- **Checkpoint granularity:** Checkpoint *between* graph nodes (not inside LLM token streams) so state serialization stays small and deterministic.

### Common Interview Traps
1. **Trap:** Spawning 6 chatty agents passing unstructured prose back and forth. Latency scales linearly with agent count and error rates compound (`p^6`). Use typed state handoffs and minimize agent hops.
2. **Trap:** Confusing MCP and A2A. MCP connects an agent to *tools and context*; A2A connects *autonomous agents* to each other.

### Practice Plan
1. Run the reference implementation:
   ```bash
   cd 12_agentic_ai_and_autonomous_systems/04_multi_agent_graphs_mcp_a2a
   python implementations/stateful_graph_and_mcp.py
   ```
2. Complete Exercise 12.4.1 (`exercises/ex_01_stateful_graph.py`) and verify:
   ```bash
   python exercises/verify_ex_01.py
   ```
3. Complete Exercise 12.4.2 (`exercises/ex_02_mcp_server_client.py`) and verify:
   ```bash
   python exercises/verify_ex_02.py
   ```
