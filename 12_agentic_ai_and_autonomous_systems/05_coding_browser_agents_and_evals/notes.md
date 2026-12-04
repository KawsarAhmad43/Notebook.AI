# 12.05 — Coding Agents, Browser/GUI Agents & Pass^k Trajectory Evals

## 1. What You Will Learn & Real ML Problem

A team demos a coding agent on stage: *"Look, it fixed a bug in 1 attempt!"* They deploy it to CI/CD. Within a week, engineers turn it off because 40% of the time it breaks unrelated files, hallucinates line numbers, or crashes whenever GitHub's API times out.

Why did the demo look great while production failed? Because demos measure **Pass@1** (or **Pass@k**, "did it work *at least once* in $k$ tries?"), whereas production workflows require **Pass^k** ("does it succeed *every single time* across $k$ independent runs?").

In this topic, you will learn the core mechanics of **Coding Agents** (AST repo maps + surgical diffs), **Browser Agents** (accessibility tree grounding), and **Pass^k Trajectory Evals** with fault injection.

---

## 2. Watch It Break (Minimal Example)

Suppose an agent has a per-run success rate of `0.80` (80% Pass@1):

```python
p_single_run = 0.80
pass_at_3 = 1 - (1 - p_single_run) ** 3   # 1 - 0.008 = 0.992 (99.2%!)
pass_pow_3 = p_single_run ** 3            # 0.80^3    = 0.512 (51.2%!)
```

Look at that gap:
- **Pass@3 = 99.2%:** Looks like a miracle in a benchmark table.
- **Pass^3 = 51.2%:** If a user runs the agent 3 times on Monday, it fails at least once nearly half the time!

---

## 3. Step-by-Step Mechanics (Plain English + Visual Flow)

### A. Coding Agents: AST Maps & Surgical Patches

1. **Repo Mapping (AST / LSP):** Never stuff 50 full source files into the prompt. Parse files with Python's `ast` (or tree-sitter/LSP) to build a compact symbol index:
   `math_utils.py: def add(a, b) [L1]`
   The agent only opens the exact 30 lines it needs.
2. **Surgical Patch Diffs:** Instead of asking the LLM to rewrite a 400-line file (which causes accidental deletions), require an exact `target_line -> replacement_line` patch and reject ambiguous matches.
3. **Test-Driven Self-Repair:** Run `pytest` inside a sandboxed container after every patch; feed the failing assertion back to the agent.

### B. Browser / Computer-Use Agents: Accessibility Trees

Raw HTML for a modern web page is 100,000+ tokens of `<div>` wrappers and CSS classes. Production browser agents extract the **DOM Accessibility Tree** (or pair it with VLM screenshot grounding):

```
Raw HTML (50,000 tokens)  ──►  Accessibility Tree (40 tokens):
                                 [1] textbox 'Search repo'
                                 [2] button  'Run Tests'
```

After every click or type action, the agent **verifies** the new DOM state before proceeding.

### C. Trajectory Evals: Pass@k vs Pass^k & Fault Injection

$$\text{Pass}^k = P(\text{all } k \text{ independent runs succeed})$$

To test production readiness, evaluate across a multi-category suite (e.g., 15 coding, browser, and SQL scenarios) while **injecting real-world faults** (`API_TIMEOUT`, `MALFORMED_JSON`) on 20% of tool calls:
- Track **Pass^3** (consistency SLA), **Pass@3** (capability ceiling), **completion rate**, and **avg tokens/task**.

---

## 4. Code Walkthrough

Open `implementations/trajectory_evals_and_agents.py`:

- **`build_ast_repo_map` (lines 21–34):** Uses `ast.parse` to extract function signatures, argument names, and line numbers without loading function bodies.
- **`apply_surgical_patch` (lines 37–43):** Enforces that the target snippet exists and is unique (`count == 1`) before patching.
- **`extract_accessibility_tree` (lines 50–59):** Filters DOM nodes down to interactive elements with numeric ref IDs.
- **`simulate_agent_trial` & `evaluate_pass_metrics` (lines 95–155):** Runs 15 scenarios $\times$ $k=3$ trials with 20% fault injection, comparing an agent *without* self-repair vs *with* self-repair across `Pass@3`, `Pass^3`, `completion_rate`, and `avg_tokens_per_task`.

---

## 5. Industry Trade-offs, Interview Traps & Practice Plan

### Trade-offs & Rules of Thumb
- **Pass@k for offline search, Pass^k for live automation:** Use Pass@k when a human or verifier picks the best of $k$ candidates (e.g., offline code synthesis). Use Pass^k when the agent executes autonomously in production.
- **Sandbox everything:** Coding agents must run in ephemeral containers (Docker/Firecracker) with no host network or secret access.

### Common Interview Traps
1. **Trap:** Reporting only Pass@1 or Pass@5 on an enterprise agent benchmark. A flaky agent with 75% Pass@1 has `0.75^5 = 23.7%` Pass^5—unusable for automated workflows.
2. **Trap:** Evaluating agents only on happy-path mock tools. Without fault injection (timeouts, 429 rate limits, malformed responses), you never test the agent's recovery loop.

### Practice Plan
1. Run the reference implementation:
   ```bash
   cd 12_agentic_ai_and_autonomous_systems/05_coding_browser_agents_and_evals
   python implementations/trajectory_evals_and_agents.py
   ```
2. Complete both TODOs in `exercises/ex_01_passk_benchmark.py` and verify:
   ```bash
   python exercises/verify_ex_01.py
   ```
