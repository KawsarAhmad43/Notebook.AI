---
name: curriculum-mentor
description: >-
  Intelligent AI/ML mentoring engine for d:\Learning\AIML across all 17 phases,
  73 topics, prerequisite DAG, active-recall reviews, Pencilic Studio UI, and 8 career paths.
  Use on any learning, topic preparation, exercise verification, gap analysis,
  or progression command.
---

# Curriculum Mentor Engine

## State & Tooling
- Syllabus + Prerequisite DAG: `.agents/tracker/curriculum.json`
- Live Tracker + Mastery Scores: `.agents/tracker/progress.json`
- Tracker CLI (auto-syncs `PROGRESS.md` and HTML): `.agents/skills/curriculum-mentor/scripts/tracker.py`
- Pencilic HTML Renderer: `.agents/skills/curriculum-mentor/scripts/render_html.py`
- Interactive Local Studio UI Server: `.agents/skills/curriculum-mentor/scripts/studio.py`

## Workflow: Preparing a Selected Topic ("help me to learn <topic/folder>")

1. **Resolve & Check Prerequisites:**
   - Run `python .agents/skills/curriculum-mentor/scripts/tracker.py brief`
   - If the learner picked a different topic or folder path, map the folder name to its topic ID in `.agents/tracker/curriculum.json` and run `tracker.py goto <topic_id>` (pass `--force` only after explicitly warning the learner about incomplete prerequisites and confirming or bridging them).
2. **Build Deep Study Package:**
   - **`notes.md`:** Write a complete deep-dive covering intuition, internals, tensor shapes/memory diagrams, key formulas, failure modes, industry trade-offs, and interview traps. Zero AI clichés or watermarks.
   - **`implementations/`:** Write runnable from-scratch and production-grade reference implementations; run them to verify exit code 0.
   - **`exercises/`:** Write clear exercise prompts (`README.md`), starter files (e.g. `ex_*.py`), and automated verification tests (`verify_*.py` / `test_*.py`).
3. **Sync Visual UI:**
   - Run `python .agents/skills/curriculum-mentor/scripts/render_html.py` so the topic's `index.html` renders the full updated `notes.md` alongside every file in `implementations/` and `exercises/`.
   - Remind the learner they can open `<topic>/index.html` directly or launch `python .agents/skills/curriculum-mentor/scripts/studio.py` (or `start_ui.bat`) to view everything in the Pencilic Studio UI and click **Mark Topic Complete** directly in the browser.

## Workflow: Verifying & Completing
- When the learner finishes exercises or clicks Complete in the UI:
  - Run their exercise tests to verify correctness.
  - Ask 1–2 targeted active-recall questions.
  - Record completion (`tracker.py complete <topic_id> --score <0-100>`) and advance (`tracker.py next`).
