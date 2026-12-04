import html
import json
import re
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import tracker

ROOT = Path(__file__).resolve().parents[4]
TRACKER_DIR = ROOT / ".agents" / "tracker"
CURRICULUM_PATH = TRACKER_DIR / "curriculum.json"
PROGRESS_PATH = TRACKER_DIR / "progress.json"


CSS = """
:root {
  --paper: #fbf9f4;
  --sheet: #fffefb;
  --ink: #23221f;
  --graphite: #57534a;
  --muted: #787268;
  --rule: #dcd5c7;
  --rule-strong: #bdb4a2;
  --shadow: #e8e2d5;
  --blue-ink: #1e4b8a;
  --blue-tint: #eef4fc;
  --highlight: #fef08a;
  --sage: #24633a;
  --sage-tint: #edf7f0;
  --ochre: #a15207;
  --ochre-tint: #fef5e7;
  --crimson: #9f1239;
  --crimson-tint: #fff1f2;
  --mono: ui-monospace, "Cascadia Code", "Fira Code", Consolas, monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  --serif: Georgia, Cambria, "Times New Roman", serif;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background-color: var(--paper);
  background-image: radial-gradient(#dfd9cc 1px, transparent 1px);
  background-size: 22px 22px;
  color: var(--ink);
  font-family: var(--sans);
  font-size: 15.5px;
  line-height: 1.7;
}
a { color: var(--blue-ink); text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: var(--mono);
  font-size: 0.87em;
  background: #f2ede2;
  border: 1px solid #e6dfd0;
  padding: 0.1em 0.36em;
  border-radius: 4px;
}
pre {
  background: #1f1e1b;
  color: #f4f1ea;
  padding: 15px 18px;
  border-radius: 6px;
  border: 1.5px solid #3a3731;
  overflow-x: auto;
  font-family: var(--mono);
  font-size: 13px;
  line-height: 1.55;
  margin: 12px 0;
}
pre code { background: none; border: none; padding: 0; color: inherit; }
.topbar {
  background: var(--sheet);
  border-bottom: 1.5px solid var(--rule-strong);
  padding: 12px 26px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.brand {
  font-family: var(--serif);
  font-weight: 700;
  font-size: 17px;
  color: var(--ink);
  letter-spacing: -0.01em;
}
.crumbs {
  font-size: 13.5px;
  color: var(--graphite);
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  align-items: center;
}
.shell {
  max-width: 1240px;
  margin: 0 auto;
  padding: 28px 24px 72px;
}
.topic-layout {
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  gap: 28px;
  align-items: start;
}
@media (max-width: 920px) {
  .topic-layout { grid-template-columns: 1fr; }
}
.sidebar {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 3px 3px 0 var(--shadow);
  border-radius: 6px;
  padding: 16px;
  position: sticky;
  top: 20px;
}
.sidebar h3 {
  margin: 0 0 10px;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  border-bottom: 1px dashed var(--rule);
  padding-bottom: 6px;
}
.side-link {
  display: flex;
  align-items: baseline;
  gap: 8px;
  padding: 7px 9px;
  border-radius: 4px;
  font-size: 13.5px;
  color: var(--ink);
  margin-bottom: 3px;
}
.side-link:hover { background: #f3efe4; text-decoration: none; }
.side-link.current {
  background: var(--highlight);
  color: var(--ink);
  font-weight: 600;
  border: 1px solid #eab308;
}
.sheet {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 3px 3px 0 var(--shadow);
  border-radius: 6px;
  padding: 24px 28px;
  margin-bottom: 20px;
}
.hero {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 4px 4px 0 var(--shadow);
  border-radius: 6px;
  padding: 24px 28px;
  margin-bottom: 20px;
}
.hero h1 {
  font-family: var(--serif);
  margin: 6px 0 10px;
  font-size: 27px;
  line-height: 1.25;
  letter-spacing: -0.015em;
}
.sheet h2 {
  font-family: var(--serif);
  margin: 0 0 12px;
  font-size: 19px;
  border-bottom: 1px dashed var(--rule);
  padding-bottom: 6px;
}
.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-top: 10px;
}
.pill {
  display: inline-block;
  font-size: 12px;
  font-weight: 500;
  padding: 2px 10px;
  border-radius: 999px;
  border: 1px solid var(--rule-strong);
  background: var(--paper);
  color: var(--graphite);
}
.pill.completed { background: var(--sage-tint); color: var(--sage); border-color: #9ad1ae; }
.pill.in_progress { background: var(--ochre-tint); color: var(--ochre); border-color: #f0c385; }
.pill.not_started { background: var(--paper); color: var(--muted); }
.pill.accent { background: var(--highlight); color: var(--ink); border-color: #d4a619; font-weight: 600; }
.pill.warn { background: var(--crimson-tint); color: var(--crimson); border-color: #fda4af; }
.action-bar {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px dashed var(--rule);
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
}
.btn {
  background: var(--sheet);
  border: 1.5px solid var(--ink);
  box-shadow: 2px 2px 0 var(--ink);
  color: var(--ink);
  padding: 7px 14px;
  border-radius: 5px;
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
}
.btn:hover { background: #f3efe4; }
.btn:active { transform: translate(1px, 1px); box-shadow: 1px 1px 0 var(--ink); }
.btn.primary { background: var(--sage); color: #ffffff; border-color: #19472a; box-shadow: 2px 2px 0 #19472a; }
.btn.primary:hover { background: #1e5431; }
.btn.subtle { border-color: var(--rule-strong); box-shadow: none; font-weight: 500; }
.tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 18px;
}
.tab-btn {
  background: var(--paper);
  border: 1.5px solid var(--rule-strong);
  color: var(--graphite);
  padding: 8px 16px;
  border-radius: 5px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn.active {
  background: var(--ink);
  color: var(--sheet);
  border-color: var(--ink);
}
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(345px, 1fr));
  gap: 18px;
}
.phase-card {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 3px 3px 0 var(--shadow);
  border-radius: 6px;
  padding: 18px 20px;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.phase-card.dim { opacity: 0.4; }
.phase-card.clickable { cursor: pointer; transition: transform 0.1s ease, border-color 0.1s ease; }
.phase-card.clickable:hover { border-color: var(--ink); transform: translate(-1px, -1px); }
.progress-track {
  width: 100%;
  height: 9px;
  background: #ebe5d8;
  border: 1px solid var(--rule-strong);
  border-radius: 999px;
  overflow: hidden;
  margin: 10px 0 8px;
}
.progress-fill {
  height: 100%;
  background: var(--sage);
  transition: width 0.25s ease;
}
.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px;
  margin-top: 14px;
}
.stat-box {
  background: var(--paper);
  border: 1px solid var(--rule-strong);
  border-radius: 5px;
  padding: 10px 13px;
}
.stat-num {
  font-family: var(--serif);
  font-size: 22px;
  font-weight: 700;
  line-height: 1.2;
}
.stat-lbl {
  font-size: 12px;
  color: var(--muted);
}
.topic-row {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 3px 3px 0 var(--shadow);
  border-radius: 6px;
  padding: 16px 20px;
  margin-bottom: 12px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
}
.topic-row:hover { border-color: var(--ink); }
.portal-crumbs {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 16px;
  font-size: 14px;
}
.crumb-btn {
  background: none;
  border: none;
  padding: 0;
  color: var(--blue-ink);
  font: inherit;
  cursor: pointer;
  font-weight: 600;
}
.crumb-btn:hover { text-decoration: underline; }
.pill.prepared { background: var(--blue-tint); color: var(--blue-ink); border-color: #b7d0f2; }
.pill.blueprint { background: #f4f1ea; color: var(--muted); border-style: dashed; }
.tts-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 10px 14px;
  background: #f4f0e6;
  border: 1.5px solid var(--rule-strong);
  border-radius: 6px;
  margin-bottom: 16px;
}
.tts-bar select {
  padding: 5px 8px;
  border: 1px solid var(--rule-strong);
  border-radius: 4px;
  background: var(--sheet);
  font-size: 13px;
  color: var(--ink);
}
.analytics-grid {
  display: grid;
  grid-template-columns: 1.25fr 1fr;
  gap: 18px;
  margin-bottom: 20px;
}
@media (max-width: 960px) {
  .analytics-grid { grid-template-columns: 1fr; }
}
.analytics-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}
.analytics-table th, .analytics-table td {
  border-bottom: 1px dashed var(--rule);
  padding: 8px 6px;
  text-align: left;
  vertical-align: middle;
}
.analytics-table th {
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.bar-row {
  display: grid;
  grid-template-columns: 165px 1fr 64px;
  align-items: center;
  gap: 10px;
  margin-bottom: 7px;
  font-size: 12.5px;
}
.bar-row .progress-track { margin: 0; height: 8px; }
.phase-card h3 {
  font-family: var(--serif);
  margin: 6px 0 8px;
  font-size: 17.5px;
  line-height: 1.3;
}
.phase-card p {
  margin: 0 0 12px;
  font-size: 13.5px;
  color: var(--graphite);
}
.topic-list {
  list-style: none;
  margin: 0;
  padding: 0;
  border-top: 1px dashed var(--rule);
}
.topic-list li {
  border-bottom: 1px dashed var(--rule);
  padding: 8px 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  font-size: 13.5px;
}
.topic-list li:last-child { border-bottom: none; }
.mono-id {
  font-family: var(--mono);
  font-size: 12px;
  color: var(--muted);
}
.formula-box {
  font-family: var(--mono);
  font-size: 13px;
  background: #f4f0e6;
  border-left: 3px solid var(--ink);
  padding: 10px 14px;
  border-radius: 3px;
  margin-bottom: 8px;
  overflow-x: auto;
}
ul.clean, ol.clean { margin: 0; padding-left: 22px; }
ul.clean li, ol.clean li { margin-bottom: 7px; }
.ex-item {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 11px 14px;
  border: 1.5px solid var(--rule);
  border-radius: 5px;
  margin-bottom: 10px;
  background: var(--paper);
}
.ex-item input { margin-top: 4px; accent-color: var(--sage); cursor: pointer; width: 16px; height: 16px; }
.ex-item label { cursor: pointer; flex: 1; }
.code-sheet {
  border: 1.5px solid var(--rule-strong);
  border-radius: 6px;
  margin-bottom: 18px;
  overflow: hidden;
  background: var(--sheet);
}
.code-head {
  background: #f2ede1;
  border-bottom: 1px solid var(--rule-strong);
  padding: 9px 14px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--mono);
  font-size: 13px;
}
.code-sheet pre { margin: 0; border-radius: 0; border: none; }
.nav-footer {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  margin-top: 24px;
}
.nav-btn {
  background: var(--sheet);
  border: 1.5px solid var(--rule-strong);
  box-shadow: 2px 2px 0 var(--shadow);
  border-radius: 6px;
  padding: 12px 16px;
  font-size: 14px;
  font-weight: 500;
  color: var(--ink);
  min-width: 180px;
}
.nav-btn:hover { border-color: var(--ink); text-decoration: none; }
.filter-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.filter-btn {
  background: var(--paper);
  border: 1px solid var(--rule-strong);
  color: var(--ink);
  padding: 6px 12px;
  border-radius: 5px;
  font-size: 13px;
  cursor: pointer;
}
.filter-btn.active {
  background: var(--ink);
  color: var(--sheet);
  border-color: var(--ink);
}
.notes-body h1, .notes-body h2, .notes-body h3 {
  font-family: var(--serif);
  margin-top: 22px;
  margin-bottom: 8px;
}
.notes-body h2 {
  font-size: 18px;
  border-bottom: 1px dashed var(--rule);
  padding-bottom: 4px;
}
.notes-body p { margin: 0 0 11px; }
.notes-body blockquote {
  margin: 12px 0;
  padding: 10px 14px;
  background: #f5f1e7;
  border-left: 3px solid var(--ochre);
  color: var(--graphite);
}
.notes-body table {
  width: 100%;
  border-collapse: collapse;
  margin: 12px 0;
  font-size: 14px;
}
.notes-body th, .notes-body td {
  border: 1px solid var(--rule-strong);
  padding: 8px 10px;
  text-align: left;
}
.notes-body th { background: #f2ede1; }
textarea.scratch {
  width: 100%;
  min-height: 220px;
  font-family: var(--mono);
  font-size: 13.5px;
  padding: 14px;
  border: 1.5px solid var(--rule-strong);
  border-radius: 5px;
  background-color: var(--sheet);
  background-image: linear-gradient(transparent 27px, #ebe5d8 28px);
  background-size: 100% 28px;
  line-height: 28px;
  color: var(--ink);
  resize: vertical;
}
.mode-note {
  font-size: 12.5px;
  color: var(--muted);
}
.muted { color: var(--graphite); }
.small { font-size: 13px; }
"""


def md_to_html(md_text: str) -> str:
    """Deterministic Markdown-to-HTML converter supporting headings, lists, tables, blockquotes, and code."""
    lines = md_text.replace("\r\n", "\n").split("\n")
    out = []
    in_code = False
    in_ul = False
    in_ol = False
    in_table = False
    code_buf = []
    table_buf = []

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    def flush_table():
        nonlocal in_table, table_buf
        if not in_table:
            return
        rows = [
            [cell.strip() for cell in r.strip().strip("|").split("|")]
            for r in table_buf
        ]
        if len(rows) >= 2 and all(set(c) <= set("-: ") for c in rows[1]):
            header = rows[0]
            body_rows = rows[2:]
        else:
            header = rows[0]
            body_rows = rows[1:]
        html_t = ["<table><thead><tr>"]
        for h in header:
            html_t.append(f"<th>{inline_fmt(h)}</th>")
        html_t.append("</tr></thead><tbody>")
        for r in body_rows:
            html_t.append("<tr>")
            for c in r:
                html_t.append(f"<td>{inline_fmt(c)}</td>")
            html_t.append("</tr>")
        html_t.append("</tbody></table>")
        out.append("".join(html_t))
        in_table = False
        table_buf = []

    def inline_fmt(text: str) -> str:
        esc = html.escape(text)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", esc)
        esc = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", esc)
        esc = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', esc)
        return esc

    for line in lines:
        if line.strip().startswith("```"):
            flush_table()
            close_lists()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
                in_code = False
            continue

        if in_code:
            code_buf.append(line)
            continue

        stripped = line.strip()
        if stripped.startswith("|") and "|" in stripped[1:]:
            close_lists()
            in_table = True
            table_buf.append(stripped)
            continue
        elif in_table:
            flush_table()

        if not stripped:
            close_lists()
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append('<ul class="clean">')
                in_ul = True
            out.append(f"<li>{inline_fmt(stripped[2:])}</li>")
            continue

        ol_match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if ol_match:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append('<ol class="clean">')
                in_ol = True
            out.append(f"<li>{inline_fmt(ol_match.group(1))}</li>")
            continue

        close_lists()

        if stripped.startswith("### "):
            out.append(f"<h3>{inline_fmt(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            out.append(f"<h2>{inline_fmt(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            out.append(f"<h1>{inline_fmt(stripped[2:])}</h1>")
        elif stripped.startswith("> "):
            out.append(f"<blockquote>{inline_fmt(stripped[2:])}</blockquote>")
        elif stripped == "---":
            out.append("<hr style='border:none; border-top:1px dashed var(--rule); margin:16px 0;' />")
        else:
            out.append(f"<p>{inline_fmt(stripped)}</p>")

    flush_table()
    close_lists()
    if in_code:
        out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
    return "\n".join(out)


def status_label(status: str) -> str:
    return {
        "completed": "Completed",
        "in_progress": "In Progress",
        "not_started": "Not Started",
    }.get(status, status)


def page_shell(title: str, crumbs_html: str, body_html: str, extra_js: str = "") -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>{CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="brand">AI/ML Engineering Notebook</div>
    <nav class="crumbs">{crumbs_html}</nav>
  </header>
  <main class="shell">
    {body_html}
  </main>
  {extra_js}
</body>
</html>
"""


def ensure_phase_readme(phase):
    pdir = ROOT / phase["folder"]
    pdir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Phase {phase['id']}: {phase['title']}",
        "",
        f"> {phase['summary']}",
        "",
        "## Topics / Chapters",
        "",
    ]
    for topic in phase["topics"]:
        lines.append(f"### [{topic['id']} — {topic['title']}](./{topic['folder']}/index.html)")
        lines.append(f"- **Intuition:** {topic['intuition']}")
        lines.append(f"- **Industry:** {topic['industry_reality']}")
        lines.append(f"- **Exercises:** {len(topic['exercises'])} tasks in `./{topic['folder']}/exercises/`")
        lines.append("")
    (pdir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def ensure_topic_files(phase, topic):
    tdir = ROOT / phase["folder"] / topic["folder"]
    impl_dir = tdir / "implementations"
    ex_dir = tdir / "exercises"
    tdir.mkdir(parents=True, exist_ok=True)
    impl_dir.mkdir(parents=True, exist_ok=True)
    ex_dir.mkdir(parents=True, exist_ok=True)

    notes_path = tdir / "notes.md"
    if not notes_path.exists():
        internals_md = "\n".join(f"- {item}" for item in topic["internals"])
        formulas_md = "\n".join(f"- `{item}`" for item in topic.get("key_formulas", []))
        traps_md = "\n".join(f"- {item}" for item in topic.get("interview_traps", []))
        impl_md = "\n".join(f"- {item}" for item in topic["implementations"])
        ex_md = "\n".join(f"- {item}" for item in topic["exercises"])
        notes_path.write_text(
            f"""# {topic['id']} — {topic['title']}

## First-Principles Intuition
{topic['intuition']}

## Core Internals
{internals_md}

## Key Equations & Mental Checks
{formulas_md}

## Industry Context
{topic['industry_reality']}

## Common Interview Traps
{traps_md}

## Implementation Targets
{impl_md}

## Exercises
{ex_md}

## Study Notes
- Say **"help me to learn {topic['id']}"** (or mention this folder) to generate full deep-dive notes, runnable code in `implementations/`, and automated tests in `exercises/`.
""",
            encoding="utf-8",
        )

    impl_readme = impl_dir / "README.md"
    if not impl_readme.exists():
        impl_lines = "\n".join(f"- {item}" for item in topic["implementations"])
        impl_readme.write_text(
            f"# Implementations — {topic['id']} {topic['title']}\n\nPlace from-scratch and production scripts here.\n\n{impl_lines}\n",
            encoding="utf-8",
        )

    ex_readme = ex_dir / "README.md"
    if not ex_readme.exists():
        ex_lines = "\n".join(f"- [ ] {item}" for item in topic["exercises"])
        ex_readme.write_text(
            f"# Exercises — {topic['id']} {topic['title']}\n\nComplete and verify all exercises before advancing.\n\n{ex_lines}\n",
            encoding="utf-8",
        )

    return tdir, notes_path


def render_directory_files(directory: Path, rel_prefix: str) -> str:
    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.name != "__init__.py"),
        key=lambda p: (0 if p.name == "README.md" else 1, p.name),
    )
    if not files:
        return '<p class="muted small">No files added yet.</p>'

    blocks = []
    for idx, fpath in enumerate(files):
        raw = fpath.read_text(encoding="utf-8", errors="replace")
        if fpath.suffix.lower() == ".md":
            blocks.append(
                f"""
                <div class="code-sheet">
                  <div class="code-head">
                    <span>{html.escape(rel_prefix)}/{html.escape(fpath.name)}</span>
                    <a href="./{html.escape(rel_prefix)}/{html.escape(fpath.name)}">Open Raw</a>
                  </div>
                  <div style="padding:16px 20px;" class="notes-body">{md_to_html(raw)}</div>
                </div>
                """
            )
        else:
            code_id = f"code_{rel_prefix}_{idx}"
            blocks.append(
                f"""
                <div class="code-sheet">
                  <div class="code-head">
                    <span>{html.escape(rel_prefix)}/{html.escape(fpath.name)}</span>
                    <div>
                      <button class="btn subtle copy-btn" data-target="{code_id}" style="padding:3px 9px; font-size:12px;">Copy</button>
                    </div>
                  </div>
                  <pre><code id="{code_id}">{html.escape(raw)}</code></pre>
                </div>
                """
            )
    return "\n".join(blocks)


def render_topic_html(curriculum, progress, prep_map, flat_topics, topic_lookup, idx):
    phase, topic = flat_topics[idx]
    tdir, notes_path = ensure_topic_files(phase, topic)
    tstate = progress["topics"][topic["id"]]
    tprep = prep_map[topic["id"]]
    st = tstate["status"]
    is_current = progress["current_topic"] == topic["id"]

    if idx > 0:
        pp, pt = flat_topics[idx - 1]
        prev_href = f"../../{pp['folder']}/{pt['folder']}/index.html"
        prev_link = f'<a class="nav-btn" href="{prev_href}">&larr; {html.escape(pt["id"])} {html.escape(pt["title"])}</a>'
    else:
        prev_link = '<span></span>'

    if idx + 1 < len(flat_topics):
        np_, nt = flat_topics[idx + 1]
        next_href = f"../../{np_['folder']}/{nt['folder']}/index.html"
        next_link = f'<a class="nav-btn" href="{next_href}">{html.escape(nt["id"])} {html.escape(nt["title"])} &rarr;</a>'
    else:
        next_link = '<span></span>'

    sidebar_items = []
    for pt in phase["topics"]:
        pst = progress["topics"][pt["id"]]["status"]
        cls = "side-link current" if pt["id"] == topic["id"] else "side-link"
        dot = "✓" if pst == "completed" else ("•" if pst == "in_progress" else "○")
        sidebar_items.append(
            f'<a class="{cls}" href="../{pt["folder"]}/index.html"><span class="mono-id">{dot} {pt["id"]}</span><span>{html.escape(pt["title"])}</span></a>'
        )

    prereq_pills = []
    for pid in topic.get("prereqs", []):
        pp, pt = topic_lookup[pid]
        pst = progress["topics"][pid]["status"]
        pcls = "completed" if pst == "completed" else "warn"
        href = f"../../{pp['folder']}/{pt['folder']}/index.html"
        prereq_pills.append(f'<a class="pill {pcls}" href="{href}">{pid} {html.escape(pt["title"])}</a>')
    prereq_html = "".join(prereq_pills) if prereq_pills else '<span class="pill">None (Entry Point)</span>'

    tags_html = "".join(f'<span class="pill">{html.escape(tag)}</span>' for tag in topic["career_tags"])
    current_badge = '<span class="pill accent">Active Topic</span>' if is_current else ""
    step_badge = f'<span class="pill">Step: {html.escape(tstate["step"])}</span>' if is_current else ""
    score_badge = (
        f'<span class="pill completed">Mastery: {tstate["mastery_score"]}%</span>'
        if tstate.get("mastery_score") is not None else ""
    )

    internals_html = "".join(f"<li>{html.escape(x)}</li>" for x in topic["internals"])
    formulas_html = "".join(f'<div class="formula-box">{html.escape(x)}</div>' for x in topic.get("key_formulas", []))
    traps_html = "".join(f"<li>{html.escape(x)}</li>" for x in topic.get("interview_traps", []))
    impls_html = "".join(f"<li>{html.escape(x)}</li>" for x in topic["implementations"])

    ex_blocks = []
    for i, ex in enumerate(topic["exercises"]):
        checked = "checked" if i in tstate.get("exercises_done", []) else ""
        ex_id = f"ex_{topic['id']}_{i}"
        ex_blocks.append(
            f'<div class="ex-item">'
            f'<input type="checkbox" id="{ex_id}" data-ex="{ex_id}" data-idx="{i}" {checked} />'
            f'<label for="{ex_id}">{html.escape(ex)}</label>'
            f'</div>'
        )

    notes_html = md_to_html(notes_path.read_text(encoding="utf-8"))
    impl_files_html = render_directory_files(tdir / "implementations", "implementations")
    ex_files_html = render_directory_files(tdir / "exercises", "exercises")

    impl_count = sum(1 for p in (tdir / "implementations").iterdir() if p.is_file() and p.name != "README.md")
    ex_file_count = sum(1 for p in (tdir / "exercises").iterdir() if p.is_file() and p.name != "README.md")

    complete_btn_label = "Reopen Topic" if st == "completed" else "Mark Topic Completed"
    complete_btn_cls = "btn subtle" if st == "completed" else "btn primary"
    prep_pill = (
        f'<span class="pill prepared">Prepared ({impl_count} impl &middot; {ex_file_count} ex files)</span>'
        if tprep["prepared"]
        else '<span class="pill blueprint">Blueprint Only &mdash; Not Prepared Yet</span>'
    )
    prepare_prompt = f"Help me to learn @[{ROOT / phase['folder'] / topic['folder']}]"
    prep_btn_html = (
        ""
        if tprep["prepared"]
        else f'<button class="btn subtle" id="copy-prep-btn" data-prompt="{html.escape(prepare_prompt)}">Copy Prepare Prompt</button>'
    )

    verified_pill = (
        '<span class="pill completed" id="verified-pill">Tests Verified</span>'
        if tstate.get("verified")
        else '<span class="pill" id="verified-pill">Tests Not Run</span>'
    )
    crumbs = (
        '<a href="../../index.html">Learning Paths</a> <span>/</span> '
        f'<a href="../../index.html#phase={phase["id"]}">Phase {phase["id"]}: {html.escape(phase["title"])}</a> <span>/</span> '
        f'<span>{html.escape(topic["id"])}</span>'
    )

    body = f"""
    <div class="topic-layout">
      <aside class="sidebar">
        <h3>Phase {phase['id']} Topics</h3>
        {''.join(sidebar_items)}
        <div style="margin-top:14px; padding-top:12px; border-top:1px dashed var(--rule); font-size:13px;">
          <div><a href="../../index.html#phase={phase['id']}">Back to Chapter in Portal</a></div>
          <div><a href="../../index.html">All Learning Paths</a></div>
          <div><a href="../index.html">Phase {phase['id']} Static Sheet</a></div>
          <div><a href="../../PROGRESS.md">PROGRESS.md</a></div>
        </div>
      </aside>

      <div>
        <section class="hero">
          <div class="mono-id">Phase {phase['id']} / Topic {topic['id']} &middot; {phase['folder']}/{topic['folder']}</div>
          <h1>{html.escape(topic['title'])}</h1>
          <div class="meta-row" id="status-badges">
            <span class="pill {st}" id="topic-status-pill">{status_label(st)}</span>
            {prep_pill}
            {verified_pill}
            {current_badge}
            {step_badge}
            {score_badge}
            {tags_html}
          </div>
          <div class="meta-row" style="margin-top:10px;">
            <span class="small muted">Prerequisites:</span> {prereq_html}
          </div>
          <div class="action-bar">
            <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
              <button class="{complete_btn_cls}" id="toggle-complete-btn" data-status="{st}">{complete_btn_label}</button>
              <button class="btn subtle" id="set-active-btn">Set As Active Topic</button>
              {prep_btn_html}
              <label class="small muted" for="score-input">Score:</label>
              <input id="score-input" type="number" min="0" max="100" value="{tstate.get('mastery_score') if tstate.get('mastery_score') is not None else 90}" style="width:66px; padding:5px 7px; border:1px solid var(--rule-strong); border-radius:4px; background:var(--paper); font-family:var(--mono);" />
            </div>
            <span class="mode-note" id="sync-status">Checking mode...</span>
          </div>
        </section>

        <div class="tts-bar" id="tts-bar">
          <strong style="font-size:13px;">Audio Lesson (TTS):</strong>
          <button class="btn subtle" id="tts-play-btn" style="padding:4px 11px;">Listen</button>
          <button class="btn subtle" id="tts-pause-btn" style="padding:4px 11px;">Pause</button>
          <button class="btn subtle" id="tts-stop-btn" style="padding:4px 11px;">Stop</button>
          <label class="small muted" for="tts-rate">Speed:</label>
          <select id="tts-rate">
            <option value="0.9">0.9x</option>
            <option value="1.0" selected>1.0x</option>
            <option value="1.2">1.2x</option>
            <option value="1.4">1.4x</option>
            <option value="1.6">1.6x</option>
          </select>
          <select id="tts-voice" style="max-width:210px;"><option value="">Default Voice</option></select>
          <span class="small muted" id="tts-status">Ready</span>
        </div>

        <div class="tabs">
          <button class="tab-btn active" data-tab="tab-notes">Deep Dive &amp; Notes</button>
          <button class="tab-btn" data-tab="tab-impl">Implementations ({impl_count})</button>
          <button class="tab-btn" data-tab="tab-ex">Exercises ({len(topic['exercises'])} tasks / {ex_file_count} files)</button>
          <button class="tab-btn" data-tab="tab-pad">Scratchpad</button>
        </div>

        <div id="tab-notes" class="tab-panel active">
          {f'''
          <section class="sheet">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
              <h2 style="margin:0; border:none; padding:0;">Guided Lesson (<a href="./notes.md">notes.md</a>)</h2>
              <span class="pill prepared">Full Lesson Ready</span>
            </div>
            <div class="notes-body">{notes_html}</div>
          </section>
          ''' if tprep['prepared'] else f'''
          <section class="sheet">
            <h2>Blueprint Preview (Not Prepared Yet)</h2>
            <p class="muted">This topic only has a curriculum outline so far. Click <strong>Copy Prepare Prompt</strong> above and send it to your mentor to generate the full step-by-step lesson, runnable code, and exercises.</p>
          </section>
          '''}

          <section class="sheet">
            <h2>Quick Revision Summary &amp; Interview Traps</h2>
            <p><strong>Core Idea:</strong> {html.escape(topic['intuition'])}</p>
            <ul class="clean">{internals_html}</ul>
            <div style="margin-top:12px;">{formulas_html}</div>
            <p style="margin-top:12px;"><strong>Industry Context:</strong> {html.escape(topic['industry_reality'])}</p>
            <ul class="clean">{traps_html}</ul>
          </section>
        </div>

        <div id="tab-impl" class="tab-panel">
          <section class="sheet">
            <h2>Implementation Targets</h2>
            <ul class="clean">{impls_html}</ul>
          </section>
          {impl_files_html}
        </div>

        <div id="tab-ex" class="tab-panel">
          <section class="sheet">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
              <h2 style="margin:0; border:none; padding:0;">Mandatory Exercises</h2>
              <button class="btn primary" id="run-verify-btn">Run Verify Tests (verify_*.py)</button>
            </div>
            <p class="small muted">Solve the exercise file(s) below, click <strong>Run Verify Tests</strong> (when running via <code>start_ui.bat</code>), then mark the topic complete.</p>
            {''.join(ex_blocks)}
            <pre id="verify-output" style="display:none; margin-top:12px;"></pre>
          </section>
          {ex_files_html}
        </div>

        <div id="tab-pad" class="tab-panel">
          <section class="sheet">
            <h2>Pencil Scratchpad</h2>
            <p class="small muted">Rough derivations, benchmarks, and interview questions saved locally in your browser.</p>
            <textarea class="scratch" id="scratchpad" placeholder="Write rough notes, shapes, or benchmarks here..."></textarea>
          </section>
        </div>

        <div class="nav-footer">
          {prev_link}
          {next_link}
        </div>
      </div>
    </div>
    """

    js = f"""
    <script>
      (function() {{
        const topicId = "{topic['id']}";
        const keyPrefix = "aiml_" + topicId + "_";
        const isHttp = window.location.protocol.startsWith("http");
        const syncEl = document.getElementById("sync-status");
        const toggleBtn = document.getElementById("toggle-complete-btn");
        const activeBtn = document.getElementById("set-active-btn");
        const scoreInput = document.getElementById("score-input");
        const statusPill = document.getElementById("topic-status-pill");

        // Tab switching
        document.querySelectorAll(".tab-btn").forEach(btn => {{
          btn.addEventListener("click", () => {{
            document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
            document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
            btn.classList.add("active");
            document.getElementById(btn.dataset.tab).classList.add("active");
          }});
        }});

        // Copy buttons
        document.querySelectorAll(".copy-btn").forEach(btn => {{
          btn.addEventListener("click", () => {{
            const code = document.getElementById(btn.dataset.target).innerText;
            navigator.clipboard.writeText(code);
            btn.innerText = "Copied";
            setTimeout(() => btn.innerText = "Copy", 1200);
          }});
        }});

        // Scratchpad
        const pad = document.getElementById("scratchpad");
        const padKey = keyPrefix + "scratch";
        pad.value = localStorage.getItem(padKey) || "";
        pad.addEventListener("input", () => localStorage.setItem(padKey, pad.value));

        async function apiPost(path, payload) {{
          const res = await fetch(path, {{
            method: "POST",
            headers: {{ "Content-Type": "application/json" }},
            body: JSON.stringify(payload)
          }});
          return await res.json();
        }}

        if (isHttp) {{
          syncEl.textContent = "Live Studio Sync (writes to progress.json)";
        }} else {{
          syncEl.textContent = "Offline File Mode (run start_ui.bat to sync to progress.json)";
        }}

        // Exercise checkboxes
        document.querySelectorAll("input[data-ex]").forEach(cb => {{
          if (!isHttp) {{
            const saved = localStorage.getItem(keyPrefix + cb.dataset.ex);
            if (saved !== null) cb.checked = saved === "1";
          }}
          cb.addEventListener("change", async () => {{
            localStorage.setItem(keyPrefix + cb.dataset.ex, cb.checked ? "1" : "0");
            if (isHttp) {{
              await apiPost("/api/exercise", {{ topic_id: topicId, index: Number(cb.dataset.idx), done: cb.checked }});
            }}
          }});
        }});

        // Complete / Reopen button
        toggleBtn.addEventListener("click", async () => {{
          const isDone = toggleBtn.dataset.status === "completed";
          if (isHttp) {{
            if (isDone) {{
              await apiPost("/api/reopen", {{ topic_id: topicId }});
            }} else {{
              await apiPost("/api/complete", {{ topic_id: topicId, score: Number(scoreInput.value || 90) }});
            }}
            window.location.reload();
          }} else {{
            const nextStatus = isDone ? "in_progress" : "completed";
            localStorage.setItem(keyPrefix + "status", nextStatus);
            toggleBtn.dataset.status = nextStatus;
            toggleBtn.textContent = nextStatus === "completed" ? "Reopen Topic" : "Mark Topic Completed";
            toggleBtn.className = nextStatus === "completed" ? "btn subtle" : "btn primary";
            statusPill.className = "pill " + nextStatus;
            statusPill.textContent = nextStatus === "completed" ? "Completed (Local)" : "In Progress (Local)";
          }}
        }});

        activeBtn.addEventListener("click", async () => {{
          if (isHttp) {{
            await apiPost("/api/goto", {{ topic_id: topicId }});
            window.location.reload();
          }} else {{
            alert("Run start_ui.bat (or studio.py) to update active topic in progress.json.");
          }}
        }});

        const prepBtn = document.getElementById("copy-prep-btn");
        if (prepBtn) {{
          prepBtn.addEventListener("click", () => {{
            navigator.clipboard.writeText(prepBtn.dataset.prompt);
            prepBtn.textContent = "Prompt Copied";
            setTimeout(() => prepBtn.textContent = "Copy Prepare Prompt", 1400);
          }});
        }}

        // Run Exercise Verifier
        const verifyBtn = document.getElementById("run-verify-btn");
        const verifyOut = document.getElementById("verify-output");
        if (verifyBtn) {{
          verifyBtn.addEventListener("click", async () => {{
            if (!isHttp) {{
              verifyOut.style.display = "block";
              verifyOut.textContent = "Run start_ui.bat (studio.py) to execute verify_*.py directly from the browser.";
              return;
            }}
            verifyBtn.textContent = "Running...";
            verifyOut.style.display = "block";
            verifyOut.textContent = "Executing verification suite...";
            const res = await apiPost("/api/verify", {{ topic_id: topicId }});
            verifyBtn.textContent = "Run Verify Tests (verify_*.py)";
            verifyOut.textContent = res.output || "Finished.";
            const vPill = document.getElementById("verified-pill");
            if (vPill) {{
              vPill.className = res.passed ? "pill completed" : "pill warn";
              vPill.textContent = res.passed ? "Tests Verified" : "Tests Failed";
            }}
          }});
        }}

        // Text-to-Speech (Web Speech API) Lesson Reader
        const synth = window.speechSynthesis;
        const ttsPlay = document.getElementById("tts-play-btn");
        const ttsPause = document.getElementById("tts-pause-btn");
        const ttsStop = document.getElementById("tts-stop-btn");
        const ttsRate = document.getElementById("tts-rate");
        const ttsVoice = document.getElementById("tts-voice");
        const ttsStatus = document.getElementById("tts-status");
        let ttsQueue = [];
        let ttsIdx = 0;
        let ttsActive = false;

        function loadVoices() {{
          if (!synth) return;
          const voices = synth.getVoices();
          const current = ttsVoice.value;
          ttsVoice.innerHTML = '<option value="">Default Voice</option>';
          voices.forEach((v, i) => {{
            if (v.lang.startsWith("en") || voices.length < 15) {{
              const opt = document.createElement("option");
              opt.value = String(i);
              opt.textContent = `${{v.name}} (${{v.lang}})`;
              ttsVoice.appendChild(opt);
            }}
          }});
          if (current) ttsVoice.value = current;
        }}
        if (synth) {{
          loadVoices();
          synth.onvoiceschanged = loadVoices;
        }} else {{
          ttsStatus.textContent = "TTS unsupported in this browser";
        }}

        function collectLessonChunks() {{
          const chunks = [];
          const root = document.querySelector("#tab-notes .notes-body") || document.getElementById("tab-notes");
          root.querySelectorAll("h1, h2, h3, p, li, blockquote").forEach(el => {{
            if (el.closest("pre")) return;
            const txt = el.innerText.replace(/\\s+/g, " ").trim();
            if (txt.length > 2) chunks.push(txt);
          }});
          return chunks;
        }}

        function speakNext() {{
          if (!ttsActive || ttsIdx >= ttsQueue.length) {{
            ttsActive = false;
            ttsStatus.textContent = ttsIdx >= ttsQueue.length && ttsQueue.length ? "Finished" : "Ready";
            return;
          }}
          ttsStatus.textContent = `Reading ${{ttsIdx + 1}} / ${{ttsQueue.length}}`;
          const u = new SpeechSynthesisUtterance(ttsQueue[ttsIdx]);
          u.rate = Number(ttsRate.value || 1.0);
          if (ttsVoice.value !== "") {{
            const v = synth.getVoices()[Number(ttsVoice.value)];
            if (v) u.voice = v;
          }}
          u.onend = () => {{
            if (ttsActive) {{
              ttsIdx++;
              speakNext();
            }}
          }};
          u.onerror = () => {{ ttsActive = false; ttsStatus.textContent = "Stopped"; }};
          synth.speak(u);
        }}

        ttsPlay.addEventListener("click", () => {{
          if (!synth) return;
          if (synth.paused && ttsActive) {{
            synth.resume();
            ttsStatus.textContent = `Reading ${{ttsIdx + 1}} / ${{ttsQueue.length}}`;
            return;
          }}
          synth.cancel();
          ttsQueue = collectLessonChunks();
          ttsIdx = 0;
          ttsActive = true;
          speakNext();
        }});

        ttsPause.addEventListener("click", () => {{
          if (!synth || !ttsActive) return;
          if (synth.paused) {{
            synth.resume();
            ttsStatus.textContent = `Reading ${{ttsIdx + 1}} / ${{ttsQueue.length}}`;
          }} else {{
            synth.pause();
            ttsStatus.textContent = "Paused";
          }}
        }});

        ttsStop.addEventListener("click", () => {{
          if (!synth) return;
          ttsActive = false;
          synth.cancel();
          ttsStatus.textContent = "Ready";
        }});

        window.addEventListener("beforeunload", () => {{ if (synth) synth.cancel(); }});
      }})();
    </script>
    """

    (tdir / "index.html").write_text(
        page_shell(f"{topic['id']} {topic['title']}", crumbs, body, js),
        encoding="utf-8",
    )


def render_phase_html(curriculum, progress, prep_map, phase):
    pdir = ROOT / phase["folder"]
    done = sum(1 for t in phase["topics"] if progress["topics"][t["id"]]["status"] == "completed")
    cards = []
    for topic in phase["topics"]:
        st = progress["topics"][topic["id"]]["status"]
        tprep = prep_map[topic["id"]]
        is_cur = progress["current_topic"] == topic["id"]
        cur_pill = '<span class="pill accent">Active</span>' if is_cur else ""
        prep_pill = (
            '<span class="pill prepared">Prepared</span>'
            if tprep["prepared"]
            else '<span class="pill blueprint">Not Prepared Yet</span>'
        )
        tags = "".join(f'<span class="pill">{html.escape(tag)}</span>' for tag in topic["career_tags"])
        cards.append(
            f"""
            <article class="phase-card">
              <div>
                <div class="meta-row" style="margin-top:0;">
                  <span class="mono-id">{topic['id']}</span>
                  <span class="pill {st}">{status_label(st)}</span>
                  {prep_pill}
                  {cur_pill}
                </div>
                <h3><a href="./{topic['folder']}/index.html">{html.escape(topic['title'])}</a></h3>
                <p>{html.escape(topic['intuition'])}</p>
              </div>
              <div>
                <div class="meta-row">{tags}</div>
                <div class="small muted" style="margin-top:10px;">
                  {len(topic['internals'])} internals &middot; {len(topic['exercises'])} exercises &middot;
                  <a href="./{topic['folder']}/index.html">Open Notebook</a>
                </div>
              </div>
            </article>
            """
        )

    crumbs = f'<a href="../index.html">Learning Paths</a> <span>/</span> <a href="../index.html#phase={phase["id"]}">Phase {phase["id"]} in Portal</a>'
    body = f"""
    <section class="hero">
      <div class="mono-id">Phase {phase['id']} &middot; {phase['folder']}</div>
      <h1>{html.escape(phase['title'])}</h1>
      <p class="muted" style="margin:6px 0 0;">{html.escape(phase['summary'])}</p>
      <div class="meta-row">
        <span class="pill">{done}/{len(phase['topics'])} Topics Completed</span>
        <a class="pill" href="./README.md">README.md</a>
      </div>
    </section>
    <section class="grid">
      {''.join(cards)}
    </section>
    """
    (pdir / "index.html").write_text(
        page_shell(f"Phase {phase['id']} — {phase['title']}", crumbs, body),
        encoding="utf-8",
    )


def render_root_html(curriculum, progress, prep_map):
    snapshot = json.dumps(
        {"curriculum": curriculum, "progress": progress, "prep": prep_map, "root_path": str(ROOT)}
    ).replace("</", "<\\/")

    body = f"""
    <section class="hero" id="resume-hero">
      <div class="mono-id" id="hero-meta">Loading curriculum state...</div>
      <h1>Centralized AI/ML Learning System</h1>
      <div id="resume-banner" style="margin-top:8px;"></div>
      <div class="stats-grid" id="global-stats"></div>
      <div class="meta-row" style="margin-top:14px;">
        <a class="pill" href="./CAREER_PATHS.md">CAREER_PATHS.md</a>
        <a class="pill" href="./PROGRESS.md">PROGRESS.md</a>
        <span class="mode-note" id="portal-sync-note"></span>
      </div>
    </section>

    <nav class="portal-crumbs" id="portal-crumbs"></nav>
    <section id="portal-view"></section>
    <script id="embedded-state" type="application/json">{snapshot}</script>
    """

    js = """
    <script>
      (function() {
        const isHttp = window.location.protocol.startsWith("http");
        const syncNote = document.getElementById("portal-sync-note");
        const heroMeta = document.getElementById("hero-meta");
        const resumeBanner = document.getElementById("resume-banner");
        const globalStats = document.getElementById("global-stats");
        const crumbsEl = document.getElementById("portal-crumbs");
        const viewEl = document.getElementById("portal-view");

        let state = JSON.parse(document.getElementById("embedded-state").textContent);

        function esc(str) {
          return String(str ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
        }

        function statusLabel(st) {
          if (st === "completed") return "Completed";
          if (st === "in_progress") return "In Progress";
          return "Not Started";
        }

        function parseHash() {
          const h = window.location.hash.replace(/^#/, "");
          const params = new URLSearchParams(h);
          return {
            path: params.get("path") || null,
            phase: params.get("phase") || null
          };
        }

        function setHash(pathId, phaseId) {
          const p = new URLSearchParams();
          if (pathId) p.set("path", pathId);
          if (phaseId) p.set("phase", phaseId);
          const s = p.toString();
          window.location.hash = s ? "#" + s : "";
        }

        function buildLookups() {
          const phaseMap = {};
          const topicMap = {};
          for (const ph of state.curriculum.phases) {
            phaseMap[ph.id] = ph;
            for (const tp of ph.topics) {
              topicMap[tp.id] = { phase: ph, topic: tp };
            }
          }
          return { phaseMap, topicMap };
        }

        function computeTrackStats(trackId, phaseMap) {
          const track = state.curriculum.career_paths[trackId];
          const startedMap = state.progress.started_paths || {};
          let total = 0, done = 0, inProg = 0, prepared = 0, verified = 0, scoreSum = 0, scoreCount = 0;
          let chaptersDone = 0, totalChapters = track.phases.length;
          let nextTopic = null, nextPhase = null;

          for (const pid of track.phases) {
            const ph = phaseMap[pid];
            if (!ph) continue;
            let phDone = 0;
            for (const tp of ph.topics) {
              total++;
              const ts = state.progress.topics[tp.id] || { status: "not_started" };
              const pr = (state.prep && state.prep[tp.id]) || { prepared: false };
              if (ts.status === "completed") {
                done++;
                phDone++;
              } else {
                if (!nextTopic) {
                  nextTopic = tp;
                  nextPhase = ph;
                }
                if (ts.status === "in_progress") inProg++;
              }
              if (pr.prepared) prepared++;
              if (ts.verified) verified++;
              if (typeof ts.mastery_score === "number") {
                scoreSum += ts.mastery_score;
                scoreCount++;
              }
            }
            if (phDone === ph.topics.length && ph.topics.length > 0) chaptersDone++;
          }
          const pct = total ? Math.round((done / total) * 100) : 0;
          const left = total - done;
          const leftPct = 100 - pct;
          const avgScore = scoreCount ? Math.round(scoreSum / scoreCount) : null;
          const startedAt = startedMap[trackId] || null;
          const isStarted = Boolean(startedAt) || done > 0 || inProg > 0 || state.progress.active_career_path === trackId;
          return {
            total, done, left, inProg, prepared, verified, pct, leftPct, avgScore,
            chaptersDone, totalChapters, nextTopic, nextPhase, startedAt, isStarted
          };
        }

        function computePhaseStats(phase) {
          let total = phase.topics.length, done = 0, inProg = 0, prepared = 0;
          for (const tp of phase.topics) {
            const ts = state.progress.topics[tp.id] || { status: "not_started" };
            const pr = (state.prep && state.prep[tp.id]) || { prepared: false };
            if (ts.status === "completed") done++;
            else if (ts.status === "in_progress") inProg++;
            if (pr.prepared) prepared++;
          }
          const pct = total ? Math.round((done / total) * 100) : 0;
          let status = "not_started";
          if (done === total && total > 0) status = "completed";
          else if (done > 0 || inProg > 0) status = "in_progress";
          return { total, done, left: total - done, inProg, prepared, pct, status };
        }

        function renderHero(phaseMap, topicMap) {
          const allStats = computeTrackStats("full_stack", phaseMap);
          const activeId = state.progress.active_career_path;
          const activeTrack = state.curriculum.career_paths[activeId];
          const activeStats = computeTrackStats(activeId, phaseMap);
          const curEntry = topicMap[state.progress.current_topic];

          heroMeta.textContent = `${state.curriculum.phases.length} Chapters (Phases) · ${allStats.total} Topics · ${Object.keys(state.curriculum.career_paths).length} Career Learning Paths`;
          syncNote.textContent = isHttp ? "Live Studio Sync Active (progress.json)" : "Offline File Mode (run start_ui.bat for live save)";

          if (curEntry) {
            const href = `./${curEntry.phase.folder}/${curEntry.topic.folder}/index.html`;
            const curPrep = (state.prep && state.prep[curEntry.topic.id]) || { prepared: false };
            const prepTag = curPrep.prepared
              ? `<span class="pill prepared">Prepared</span>`
              : `<span class="pill blueprint">Not Prepared Yet</span>`;
            resumeBanner.innerHTML = `
              <div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:12px 16px; background:var(--paper); border:1.5px solid var(--rule-strong); border-radius:6px;">
                <div>
                  <div class="small muted">Active Track: <strong>${esc(activeTrack.name)}</strong> &middot; Step: <code>${esc(state.progress.current_step)}</code></div>
                  <div style="font-size:15.5px; margin-top:2px;">
                    <strong>Continue Where You Left Off:</strong>
                    Phase ${esc(curEntry.phase.id)} &rarr; <code>${esc(curEntry.topic.id)}</code> ${esc(curEntry.topic.title)} ${prepTag}
                  </div>
                </div>
                <a class="btn primary" href="${href}" style="text-decoration:none;">Resume Topic &rarr;</a>
              </div>
            `;
          }

          const startedCount = Object.keys(state.curriculum.career_paths).filter(cid => computeTrackStats(cid, phaseMap).isStarted).length;
          globalStats.innerHTML = `
            <div class="stat-box">
              <div class="stat-num">${activeStats.pct}%</div>
              <div class="stat-lbl">Active Path Done (${activeStats.done}/${activeStats.total})</div>
            </div>
            <div class="stat-box">
              <div class="stat-num">${activeStats.left} (${activeStats.leftPct}%)</div>
              <div class="stat-lbl">Topics Left in Active Path</div>
            </div>
            <div class="stat-box">
              <div class="stat-num">${activeStats.chaptersDone}/${activeStats.totalChapters}</div>
              <div class="stat-lbl">Chapters Done in Active Path</div>
            </div>
            <div class="stat-box">
              <div class="stat-num">${startedCount}/${Object.keys(state.curriculum.career_paths).length}</div>
              <div class="stat-lbl">Career Paths Started</div>
            </div>
            <div class="stat-box">
              <div class="stat-num">${allStats.verified}/${allStats.total}</div>
              <div class="stat-lbl">Exercise Suites Verified</div>
            </div>
            <div class="stat-box">
              <div class="stat-num">${allStats.avgScore !== null ? allStats.avgScore + "%" : "—"}</div>
              <div class="stat-lbl">Avg Mastery Score</div>
            </div>
          `;
        }

        function renderPathsView(phaseMap) {
          crumbsEl.innerHTML = `<span><strong>All Learning Paths &amp; Analytical Overview</strong></span>`;

          // 1. Total Analytical Overview (Started Paths Table + Chapter-by-Chapter Bars)
          const pathRows = [];
          for (const [cid, cdata] of Object.entries(state.curriculum.career_paths)) {
            const st = computeTrackStats(cid, phaseMap);
            const isActive = state.progress.active_career_path === cid;
            const statusBadge = isActive
              ? `<span class="pill accent">Active</span>`
              : (st.isStarted ? `<span class="pill in_progress">Started</span>` : `<span class="pill not_started">Not Started</span>`);
            const nextLabel = st.nextTopic
              ? `<span class="mono-id">${esc(st.nextTopic.id)}</span> ${esc(st.nextTopic.title)}`
              : `<span class="pill completed">All Done</span>`;
            pathRows.push(`
              <tr>
                <td><strong>${esc(cid)}</strong><div class="small muted">${esc(cdata.name.split("(")[0].trim())}</div></td>
                <td>${statusBadge}</td>
                <td><strong>${st.pct}%</strong> done<div class="small muted">${st.left} left (${st.chaptersDone}/${st.totalChapters} ch)</div></td>
                <td class="small">${nextLabel}</td>
                <td><button class="btn subtle" data-open-path="${esc(cid)}" style="padding:4px 9px; font-size:12px;">Open</button></td>
              </tr>
            `);
          }

          const phaseBars = [];
          for (const ph of state.curriculum.phases) {
            const ps = computePhaseStats(ph);
            phaseBars.push(`
              <div class="bar-row">
                <a href="#phase=${esc(ph.id)}" class="small" style="white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${esc(ph.title)}">
                  <span class="mono-id">${esc(ph.id)}</span> ${esc(ph.title)}
                </a>
                <div class="progress-track"><div class="progress-fill" style="width:${ps.pct}%"></div></div>
                <span class="mono-id" style="text-align:right;">${ps.done}/${ps.total} (${ps.pct}%)</span>
              </div>
            `);
          }

          const analyticsHtml = `
            <section class="analytics-grid">
              <div class="sheet" style="margin-bottom:0;">
                <h2>Career Path Analytics</h2>
                <div style="overflow-x:auto;">
                  <table class="analytics-table">
                    <thead>
                      <tr><th>Path</th><th>Status</th><th>Progress</th><th>Current / Next Topic</th><th></th></tr>
                    </thead>
                    <tbody>${pathRows.join("")}</tbody>
                  </table>
                </div>
              </div>
              <div class="sheet" style="margin-bottom:0;">
                <h2>Chapter-by-Chapter Completion (18 Phases)</h2>
                <div>${phaseBars.join("")}</div>
              </div>
            </section>
          `;

          const cards = [];
          for (const [cid, cdata] of Object.entries(state.curriculum.career_paths)) {
            const st = computeTrackStats(cid, phaseMap);
            const isActive = state.progress.active_career_path === cid;
            const activePill = isActive
              ? `<span class="pill accent">Active Path</span>`
              : (st.isStarted ? `<span class="pill in_progress">Started ${esc(st.startedAt || "")}</span>` : `<span class="pill not_started">Not Started</span>`);
            cards.push(`
              <article class="phase-card clickable" data-open-path="${esc(cid)}">
                <div>
                  <div class="meta-row" style="margin-top:0; justify-content:space-between;">
                    <span class="mono-id">${esc(cid)}</span>
                    ${activePill}
                  </div>
                  <h3>${esc(cdata.name)}</h3>
                  <p>${esc(cdata.description)}</p>
                </div>
                <div>
                  <div class="progress-track"><div class="progress-fill" style="width:${st.pct}%"></div></div>
                  <div class="meta-row" style="justify-content:space-between;">
                    <span class="small"><strong>${st.pct}% done</strong> &middot; ${st.leftPct}% left (${st.done}/${st.total} topics)</span>
                    <span class="pill">${st.chaptersDone}/${st.totalChapters} chapters</span>
                  </div>
                  <div style="margin-top:12px; display:flex; gap:8px; flex-wrap:wrap;">
                    <button class="btn subtle" data-open-path="${esc(cid)}">Open Chapters &rarr;</button>
                    ${isActive ? "" : `<button class="btn subtle" data-activate-path="${esc(cid)}">Set Active</button>`}
                  </div>
                </div>
              </article>
            `);
          }
          viewEl.innerHTML = analyticsHtml + `<section class="grid">${cards.join("")}</section>`;

          viewEl.querySelectorAll("[data-open-path]").forEach(el => {
            el.addEventListener("click", (e) => {
              if (e.target.dataset && e.target.dataset.activatePath) return;
              setHash(el.dataset.openPath, null);
              render();
            });
          });
          viewEl.querySelectorAll("[data-activate-path]").forEach(btn => {
            btn.addEventListener("click", async (e) => {
              e.stopPropagation();
              const tid = btn.dataset.activatePath;
              if (isHttp) {
                await fetch("/api/career", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ track_id: tid })
                });
                await refreshFromApi();
              } else {
                state.progress.active_career_path = tid;
                render();
              }
            });
          });
        }

        function renderChaptersView(trackId, phaseMap) {
          const track = state.curriculum.career_paths[trackId] || state.curriculum.career_paths["full_stack"];
          const st = computeTrackStats(trackId, phaseMap);
          const isActive = state.progress.active_career_path === trackId;

          crumbsEl.innerHTML = `
            <button class="crumb-btn" id="crumb-home">All Learning Paths</button>
            <span>/</span>
            <span><strong>${esc(track.name)}</strong></span>
          `;
          document.getElementById("crumb-home").addEventListener("click", () => {
            setHash(null, null);
            render();
          });

          const banner = `
            <section class="sheet">
              <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:14px;">
                <div>
                  <div class="mono-id">LEARNING PATH &middot; ${esc(trackId)}</div>
                  <h2 style="border:none; padding:0; margin:4px 0 6px;">${esc(track.name)}</h2>
                  <p class="muted" style="margin:0;">${esc(track.description)}</p>
                </div>
                <div style="display:flex; gap:8px; flex-wrap:wrap;">
                  <button class="btn subtle" id="back-paths-btn">&larr; All Paths</button>
                  ${isActive ? `<span class="pill accent">Active Track</span>` : `<button class="btn primary" id="activate-this-path">Set As Active Path</button>`}
                </div>
              </div>
              <div class="progress-track" style="margin-top:14px;"><div class="progress-fill" style="width:${st.pct}%"></div></div>
              <div class="meta-row">
                <span class="pill completed">${st.pct}% Completed (${st.done}/${st.total} topics)</span>
                <span class="pill">${st.leftPct}% Remaining (${st.left} left)</span>
                <span class="pill prepared">${st.prepared}/${st.total} Prepared</span>
              </div>
            </section>
          `;

          const cards = [];
          for (const pid of track.phases) {
            const ph = phaseMap[pid];
            if (!ph) continue;
            const ps = computePhaseStats(ph);
            const hasActiveTopic = ph.topics.some(t => t.id === state.progress.current_topic);
            const activeBadge = hasActiveTopic ? `<span class="pill accent">Contains Current Topic</span>` : "";
            cards.push(`
              <article class="phase-card clickable" data-open-phase="${esc(ph.id)}">
                <div>
                  <div class="meta-row" style="margin-top:0; justify-content:space-between;">
                    <span class="mono-id">CHAPTER ${esc(ph.id)}</span>
                    <span class="pill ${ps.status}">${statusLabel(ps.status)}</span>
                  </div>
                  <h3>${esc(ph.title)}</h3>
                  <p>${esc(ph.summary)}</p>
                </div>
                <div>
                  <div class="progress-track"><div class="progress-fill" style="width:${ps.pct}%"></div></div>
                  <div class="meta-row" style="justify-content:space-between;">
                    <span class="small"><strong>${ps.pct}%</strong> (${ps.done}/${ps.total} done &middot; ${ps.left} left)</span>
                    <span class="pill prepared">${ps.prepared}/${ps.total} prepared</span>
                  </div>
                  <div class="meta-row">${activeBadge}</div>
                </div>
              </article>
            `);
          }

          viewEl.innerHTML = banner + `<section class="grid">${cards.join("")}</section>`;
          document.getElementById("back-paths-btn").addEventListener("click", () => {
            setHash(null, null);
            render();
          });
          const actBtn = document.getElementById("activate-this-path");
          if (actBtn) {
            actBtn.addEventListener("click", async () => {
              if (isHttp) {
                await fetch("/api/career", {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify({ track_id: trackId })
                });
                await refreshFromApi();
              } else {
                state.progress.active_career_path = trackId;
                render();
              }
            });
          }
          viewEl.querySelectorAll("[data-open-phase]").forEach(card => {
            card.addEventListener("click", () => {
              setHash(trackId, card.dataset.openPhase);
              render();
            });
          });
        }

        function renderTopicsView(trackId, phaseId, phaseMap, topicMap) {
          const track = state.curriculum.career_paths[trackId] || state.curriculum.career_paths["full_stack"];
          const ph = phaseMap[phaseId];
          if (!ph) {
            renderChaptersView(trackId, phaseMap);
            return;
          }
          const ps = computePhaseStats(ph);

          crumbsEl.innerHTML = `
            <button class="crumb-btn" id="crumb-home">All Learning Paths</button>
            <span>/</span>
            <button class="crumb-btn" id="crumb-path">${esc(track.name)}</button>
            <span>/</span>
            <span><strong>Chapter ${esc(ph.id)}: ${esc(ph.title)}</strong></span>
          `;
          document.getElementById("crumb-home").addEventListener("click", () => { setHash(null, null); render(); });
          document.getElementById("crumb-path").addEventListener("click", () => { setHash(trackId, null); render(); });

          const header = `
            <section class="sheet">
              <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:flex-start; gap:12px;">
                <div>
                  <div class="mono-id">CHAPTER ${esc(ph.id)} &middot; ${esc(ph.folder)}</div>
                  <h2 style="border:none; padding:0; margin:4px 0 6px;">${esc(ph.title)}</h2>
                  <p class="muted" style="margin:0;">${esc(ph.summary)}</p>
                </div>
                <button class="btn subtle" id="back-chapters-btn">&larr; Back to Chapters</button>
              </div>
              <div class="progress-track" style="margin-top:14px;"><div class="progress-fill" style="width:${ps.pct}%"></div></div>
              <div class="meta-row">
                <span class="pill ${ps.status}">${statusLabel(ps.status)}</span>
                <span class="pill">${ps.pct}% Complete (${ps.done}/${ps.total} done, ${ps.left} left)</span>
                <span class="pill prepared">${ps.prepared}/${ps.total} Topics Prepared</span>
              </div>
            </section>
          `;

          const rows = [];
          for (const tp of ph.topics) {
            const ts = state.progress.topics[tp.id] || { status: "not_started", step: "not_started" };
            const pr = (state.prep && state.prep[tp.id]) || { prepared: false, impl_count: 0, ex_file_count: 0 };
            const isCur = state.progress.current_topic === tp.id;
            const href = `./${ph.folder}/${tp.folder}/index.html`;

            const curPill = isCur ? `<span class="pill accent">Current (Step: ${esc(ts.step)})</span>` : "";
            const scorePill = typeof ts.mastery_score === "number" ? `<span class="pill completed">Score: ${ts.mastery_score}%</span>` : "";
            const prepPill = pr.prepared
              ? `<span class="pill prepared">Prepared (${pr.impl_count} impl &middot; ${pr.ex_file_count} ex)</span>`
              : `<span class="pill blueprint">Not Prepared Yet (Blueprint Only)</span>`;

            const missingPrereqs = (tp.prereqs || []).filter(pid => {
              const pst = state.progress.topics[pid] && state.progress.topics[pid].status;
              return pst !== "completed";
            });
            const prereqNote = missingPrereqs.length
              ? `<span class="pill warn">Missing Prereqs: ${esc(missingPrereqs.join(", "))}</span>`
              : `<span class="pill">Prereqs Met</span>`;

            const winPath = `${state.root_path}\\\\${ph.folder}\\\\${tp.folder}`;
            const promptCmd = `Help me to learn @[${winPath}]`;
            const prepBtn = pr.prepared
              ? ""
              : `<button class="btn subtle copy-prep" data-cmd="${esc(promptCmd)}">Copy Prepare Prompt</button>`;

            rows.push(`
              <article class="topic-row">
                <div style="flex:1; min-width:260px;">
                  <div class="meta-row" style="margin-top:0;">
                    <span class="mono-id">${esc(tp.id)}</span>
                    <span class="pill ${ts.status}">${statusLabel(ts.status)}</span>
                    ${prepPill}
                    ${curPill}
                    ${scorePill}
                    ${prereqNote}
                  </div>
                  <h3 style="font-family:var(--serif); margin:8px 0 4px; font-size:17.5px;">
                    <a href="${href}">${esc(tp.title)}</a>
                  </h3>
                  <p class="small muted" style="margin:0;">${esc(tp.intuition)}</p>
                </div>
                <div style="display:flex; flex-direction:column; gap:8px; align-items:flex-end;">
                  <a class="btn ${pr.prepared ? "primary" : "subtle"}" href="${href}" style="text-decoration:none;">
                    ${pr.prepared ? "Open & Learn &rarr;" : "Open Blueprint &rarr;"}
                  </a>
                  ${prepBtn}
                </div>
              </article>
            `);
          }

          viewEl.innerHTML = header + `<div>${rows.join("")}</div>`;
          document.getElementById("back-chapters-btn").addEventListener("click", () => {
            setHash(trackId, null);
            render();
          });
          viewEl.querySelectorAll(".copy-prep").forEach(btn => {
            btn.addEventListener("click", () => {
              navigator.clipboard.writeText(btn.dataset.cmd);
              btn.textContent = "Prompt Copied";
              setTimeout(() => btn.textContent = "Copy Prepare Prompt", 1400);
            });
          });
        }

        function render() {
          const { phaseMap, topicMap } = buildLookups();
          renderHero(phaseMap, topicMap);
          const { path, phase } = parseHash();
          if (phase) {
            const effectivePath = path || state.progress.active_career_path || "full_stack";
            renderTopicsView(effectivePath, phase, phaseMap, topicMap);
          } else if (path) {
            renderChaptersView(path, phaseMap);
          } else {
            renderPathsView(phaseMap);
          }
        }

        async function refreshFromApi() {
          if (!isHttp) return;
          try {
            const res = await fetch("/api/state", { cache: "no-store" });
            if (res.ok) {
              const fresh = await res.json();
              state.curriculum = fresh.curriculum;
              state.progress = fresh.progress;
              state.prep = fresh.prep;
              render();
            }
          } catch (e) {}
        }

        window.addEventListener("hashchange", render);
        render();
        refreshFromApi();
      })();
    </script>
    """

    (ROOT / "index.html").write_text(
        page_shell("AI/ML Engineering Notebook", "<span>Learning System</span>", body, js),
        encoding="utf-8",
    )


def main():
    curriculum = json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    prep_map = tracker.inspect_all_topics(curriculum)

    flat_topics = []
    topic_lookup = {}
    for phase in curriculum["phases"]:
        ensure_phase_readme(phase)
        for topic in phase["topics"]:
            flat_topics.append((phase, topic))
            topic_lookup[topic["id"]] = (phase, topic)

    for idx in range(len(flat_topics)):
        render_topic_html(curriculum, progress, prep_map, flat_topics, topic_lookup, idx)

    for phase in curriculum["phases"]:
        render_phase_html(curriculum, progress, prep_map, phase)

    render_root_html(curriculum, progress, prep_map)
    print(f"Rendered root index.html, {len(curriculum['phases'])} phase pages, and {len(flat_topics)} topic pages.")


if __name__ == "__main__":
    main()
