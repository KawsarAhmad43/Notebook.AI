# Phase 12: Agentic AI & Autonomous Multi-Agent Engineering

> Master Constrained Decoding & ACI, ReAct/Plan-Execute/Reflexion, Agent Memory & Prefix Caching, Multi-Agent Graphs, MCP & A2A, Coding/Browser Agents & Pass^k Evals.

## Topics / Chapters

### [12.01 — Tool Use, Constrained Decoding FSMs & ACI Design](./01_tool_use_and_constrained_decoding/index.html)
- **Intuition:** Most agent failures happen at the tool boundary: malformed JSON, ambiguous schemas, and opaque error strings.
- **Industry:** Good ACI engineering boosts reliability more than upgrading model size.
- **Exercises:** 1 tasks in `./01_tool_use_and_constrained_decoding/exercises/`

### [12.02 — ReAct, Plan-and-Execute, Reflexion & Workflows vs Agents](./02_react_planning_reflexion/index.html)
- **Intuition:** Frameworks obscure simple control loops. Knowing when to use a deterministic DAG workflow vs an autonomous loop prevents runaway latency.
- **Industry:** Top agent teams write their core loop directly before reaching for heavy frameworks.
- **Exercises:** 1 tasks in `./02_react_planning_reflexion/exercises/`

### [12.03 — Agent Memory & Context Engineering](./03_agent_memory_and_context_eng/index.html)
- **Intuition:** Verbose tool outputs rot the attention window and burn KV-cache budget. Context engineering keeps only high-signal state.
- **Industry:** Prefix cache alignment cuts agent API/GPU costs by 50%-85%.
- **Exercises:** 1 tasks in `./03_agent_memory_and_context_eng/exercises/`

### [12.04 — Multi-Agent State Machines, MCP & A2A Protocols](./04_multi_agent_graphs_mcp_a2a/index.html)
- **Intuition:** Scaling to multi-role autonomous workflows requires durable state machines, human approvals, and standard tool/agent protocols.
- **Industry:** Underpins LangGraph, CrewAI, Antigravity, and enterprise multi-agent platforms.
- **Exercises:** 2 tasks in `./04_multi_agent_graphs_mcp_a2a/exercises/`

### [12.05 — Coding Agents, Browser/GUI Agents & Pass^k Trajectory Evals](./05_coding_browser_agents_and_evals/index.html)
- **Intuition:** Real-world coding and computer-use agents operate inside sandboxes with test/DOM verification and require trajectory-level SLA evaluation.
- **Industry:** Distinguishes toy demos from enterprise agents trusted with real codebases and browsers.
- **Exercises:** 1 tasks in `./05_coding_browser_agents_and_evals/exercises/`
