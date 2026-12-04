import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TRACKER_DIR = ROOT / ".agents" / "tracker"
CURRICULUM_PATH = TRACKER_DIR / "curriculum.json"
PROGRESS_PATH = TRACKER_DIR / "progress.json"
PROGRESS_MD = ROOT / "PROGRESS.md"
RENDER_SCRIPT = Path(__file__).resolve().parent / "render_html.py"

VALID_STEPS = ["notes", "internals", "implementation", "exercises", "review"]


def today_iso():
    return dt.date.today().isoformat()


def load_data():
    curriculum = json.loads(CURRICULUM_PATH.read_text(encoding="utf-8"))
    progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    started = progress.setdefault("started_paths", {})
    active = progress.get("active_career_path", "full_stack")
    started.setdefault(active, today_iso())
    return curriculum, progress


def save_progress(curriculum, progress, render=True):
    PROGRESS_PATH.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    write_progress_md(curriculum, progress)
    if render and RENDER_SCRIPT.exists():
        subprocess.run([sys.executable, str(RENDER_SCRIPT)], check=True, stdout=subprocess.DEVNULL)


def find_topic(curriculum, topic_id):
    for phase in curriculum["phases"]:
        for topic in phase["topics"]:
            if topic["id"] == topic_id:
                return phase, topic
    return None, None


def inspect_topic_prep(phase_folder, topic_folder):
    """Inspect whether a topic folder has full notes, reference code, or exercises beyond the starter template."""
    tdir = ROOT / phase_folder / topic_folder
    impl_dir = tdir / "implementations"
    ex_dir = tdir / "exercises"
    impl_files = (
        [p.name for p in impl_dir.iterdir() if p.is_file() and p.name != "README.md"]
        if impl_dir.exists()
        else []
    )
    ex_files = (
        [p.name for p in ex_dir.iterdir() if p.is_file() and p.name != "README.md"]
        if ex_dir.exists()
        else []
    )
    notes_path = tdir / "notes.md"
    notes_len = len(notes_path.read_text(encoding="utf-8", errors="replace")) if notes_path.exists() else 0
    prepared = bool(impl_files or ex_files or notes_len > 1500)
    return {
        "prepared": prepared,
        "impl_count": len(impl_files),
        "ex_file_count": len(ex_files),
    }


def inspect_all_topics(curriculum):
    return {
        topic["id"]: inspect_topic_prep(phase["folder"], topic["folder"])
        for phase in curriculum["phases"]
        for topic in phase["topics"]
    }


def get_track_topics(curriculum, track_id):
    allowed = set(curriculum["career_paths"][track_id]["phases"])
    items = []
    for phase in curriculum["phases"]:
        if phase["id"] in allowed:
            for topic in phase["topics"]:
                items.append((phase, topic))
    return items


def missing_prereqs(curriculum, progress, topic):
    missing = []
    for pid in topic.get("prereqs", []):
        st = progress["topics"].get(pid, {}).get("status", "not_started")
        if st != "completed":
            _, pt = find_topic(curriculum, pid)
            missing.append(f"{pid} ({pt['title'] if pt else pid})")
    return missing


def due_reviews(curriculum, progress, days=14):
    today = dt.date.today()
    due = []
    for phase in curriculum["phases"]:
        for topic in phase["topics"]:
            tstate = progress["topics"][topic["id"]]
            if tstate["status"] == "completed":
                ref = tstate.get("last_reviewed") or tstate.get("completed_at")
                score = tstate.get("mastery_score")
                needs_score = score is not None and score < 80
                stale = False
                if ref:
                    delta = (today - dt.date.fromisoformat(ref)).days
                    stale = delta >= days
                if needs_score or stale:
                    due.append((topic["id"], topic["title"], score, ref))
    return due


def write_progress_md(curriculum, progress):
    track_id = progress["active_career_path"]
    track = curriculum["career_paths"][track_id]
    track_topics = get_track_topics(curriculum, track_id)
    done_track = sum(1 for _, t in track_topics if progress["topics"][t["id"]]["status"] == "completed")
    done_all = sum(1 for v in progress["topics"].values() if v["status"] == "completed")
    total_all = len(progress["topics"])

    cur_phase, cur_topic = find_topic(curriculum, progress["current_topic"])
    cur_label = (
        f"Phase {cur_phase['id']} ({cur_phase['title']}) -> {cur_topic['id']} {cur_topic['title']}"
        if cur_topic else progress["current_topic"]
    )
    pct = int(round((done_track / max(1, len(track_topics))) * 100))

    lines = [
        "# Learning Path Progress",
        "",
        f"- **Active Career Path:** `{track_id}` — {track['name']}",
        f"- **Current Position:** {cur_label}",
        f"- **Current Step:** `{progress['current_step']}`",
        f"- **Track Readiness:** {done_track}/{len(track_topics)} topics ({pct}%)",
        f"- **Overall Curriculum:** {done_all}/{total_all} topics",
        "",
        "## Roadmap Checklist",
        "",
    ]

    allowed = set(track["phases"])
    for phase in curriculum["phases"]:
        in_track = "" if phase["id"] in allowed else " *(outside active track)*"
        p_done = sum(1 for t in phase["topics"] if progress["topics"][t["id"]]["status"] == "completed")
        lines.append(f"### Phase {phase['id']}: {phase['title']} ({p_done}/{len(phase['topics'])}){in_track}")
        for topic in phase["topics"]:
            tstate = progress["topics"][topic["id"]]
            st = tstate["status"]
            mark = "x" if st == "completed" else ("~" if st == "in_progress" else " ")
            score_str = f" | score {tstate['mastery_score']}%" if tstate.get("mastery_score") is not None else ""
            rel = f"./{phase['folder']}/{topic['folder']}/index.html"
            lines.append(f"- [{mark}] **{topic['id']}** [{topic['title']}]({rel}) — `{st}`{score_str}")
        lines.append("")

    PROGRESS_MD.write_text("\n".join(lines), encoding="utf-8")


def cmd_status(curriculum, progress):
    track_id = progress["active_career_path"]
    track = curriculum["career_paths"][track_id]
    track_topics = get_track_topics(curriculum, track_id)
    done_track = sum(1 for _, t in track_topics if progress["topics"][t["id"]]["status"] == "completed")
    cur_phase, cur_topic = find_topic(curriculum, progress["current_topic"])
    print(f"Career Path : {track_id} ({track['name']})")
    print(f"Readiness   : {done_track}/{len(track_topics)} topics ({int(round(100*done_track/max(1,len(track_topics))))}%)")
    if cur_phase and cur_topic:
        print(f"Phase       : {cur_phase['id']} - {cur_phase['title']}")
        print(f"Topic       : {cur_topic['id']} - {cur_topic['title']}")
        print(f"Folder      : {cur_phase['folder']}/{cur_topic['folder']}")
    print(f"Step        : {progress['current_step']}")


def cmd_brief(curriculum, progress):
    cmd_status(curriculum, progress)
    cur_phase, cur_topic = find_topic(curriculum, progress["current_topic"])
    if cur_phase and cur_topic:
        miss = missing_prereqs(curriculum, progress, cur_topic)
        print(f"Prereqs     : {'ALL SATISFIED' if not miss else 'MISSING -> ' + ', '.join(miss)}")
        tdir = ROOT / cur_phase["folder"] / cur_topic["folder"]
        impl_files = [p.name for p in (tdir / "implementations").iterdir() if p.is_file() and p.name != "README.md"] if (tdir / "implementations").exists() else []
        ex_files = [p.name for p in (tdir / "exercises").iterdir() if p.is_file() and p.name != "README.md"] if (tdir / "exercises").exists() else []
        print(f"Impl Files  : {impl_files or ['none yet']}")
        print(f"Ex Files    : {ex_files or ['none yet']}")
        print(f"Exercises   : {len(cur_topic['exercises'])} required")
        for ex in cur_topic["exercises"]:
            print(f"  - {ex}")

    track_topics = get_track_topics(curriculum, progress["active_career_path"])
    cur_idx = next((i for i, (_, t) in enumerate(track_topics) if t["id"] == progress["current_topic"]), -1)
    if cur_idx > 0:
        pp, pt = track_topics[cur_idx - 1]
        print(f"Prev Topic  : {pt['id']} {pt['title']} ({progress['topics'][pt['id']]['status']})")
    if cur_idx + 1 < len(track_topics):
        np_, nt = track_topics[cur_idx + 1]
        print(f"Next Topic  : {nt['id']} {nt['title']}")

    reviews = due_reviews(curriculum, progress)
    print(f"Review Due  : {len(reviews)} topic(s)")
    for tid, title, score, ref in reviews[:3]:
        print(f"  - {tid} {title} (score={score}, last={ref})")


def cmd_gap(curriculum, progress, track_id):
    tid = track_id or progress["active_career_path"]
    if tid not in curriculum["career_paths"]:
        raise SystemExit(f"Unknown career path '{tid}'. Choices: {', '.join(curriculum['career_paths'].keys())}")
    track = curriculum["career_paths"][tid]
    track_topics = get_track_topics(curriculum, tid)
    done = [(p, t) for p, t in track_topics if progress["topics"][t["id"]]["status"] == "completed"]
    rem = [(p, t) for p, t in track_topics if progress["topics"][t["id"]]["status"] != "completed"]
    pct = int(round(100 * len(done) / max(1, len(track_topics))))
    print(f"Career Gap Analysis: {tid} — {track['name']}")
    print(f"Readiness: {len(done)}/{len(track_topics)} topics ({pct}%)")
    print("Remaining Phases:")
    seen_p = []
    for p, t in rem:
        if p["id"] not in seen_p:
            seen_p.append(p["id"])
            p_rem = sum(1 for _, tt in rem if tt["id"].startswith(p["id"] + "."))
            print(f"  Phase {p['id']}: {p['title']} ({p_rem} remaining)")


def cmd_step(curriculum, progress, step_name):
    if step_name not in VALID_STEPS:
        raise SystemExit(f"Invalid step '{step_name}'. Choose from: {', '.join(VALID_STEPS)}")
    tid = progress["current_topic"]
    progress["current_step"] = step_name
    progress["topics"][tid]["status"] = "in_progress"
    progress["topics"][tid]["step"] = step_name
    save_progress(curriculum, progress)
    print(f"Updated {tid} step -> {step_name}")


def cmd_complete(curriculum, progress, topic_id, score):
    tid = topic_id or progress["current_topic"]
    phase, topic = find_topic(curriculum, tid)
    if not topic:
        raise SystemExit(f"Unknown topic id: {tid}")
    if score is not None and not (0 <= score <= 100):
        raise SystemExit("Score must be between 0 and 100")
    tstate = progress["topics"][tid]
    tstate["status"] = "completed"
    tstate["step"] = "completed"
    tstate["exercises_done"] = list(range(len(topic["exercises"])))
    tstate["completed_at"] = today_iso()
    tstate["last_reviewed"] = today_iso()
    if score is not None:
        tstate["mastery_score"] = score
    progress.setdefault("session_log", []).append(
        {"date": today_iso(), "action": "complete", "topic": tid, "score": score}
    )
    save_progress(curriculum, progress)
    print(f"Completed {tid}: {topic['title']} (score={score})")


def cmd_reviewed(curriculum, progress, topic_id, score):
    phase, topic = find_topic(curriculum, topic_id)
    if not topic:
        raise SystemExit(f"Unknown topic id: {topic_id}")
    tstate = progress["topics"][topic_id]
    tstate["last_reviewed"] = today_iso()
    if score is not None:
        tstate["mastery_score"] = score
    save_progress(curriculum, progress)
    print(f"Recorded recall review for {topic_id} (score={score})")


def cmd_next(curriculum, progress):
    track_topics = get_track_topics(curriculum, progress["active_career_path"])
    cur_tid = progress["current_topic"]
    cur_idx = next((i for i, (_, t) in enumerate(track_topics) if t["id"] == cur_tid), -1)

    target = None
    for _, t in track_topics[cur_idx + 1:]:
        if progress["topics"][t["id"]]["status"] != "completed":
            target = t
            break
    if target is None:
        for _, t in track_topics:
            if progress["topics"][t["id"]]["status"] != "completed":
                target = t
                break
    if target is None:
        print("All topics in active career path are completed.")
        return

    phase, _ = find_topic(curriculum, target["id"])
    progress["current_phase"] = phase["id"]
    progress["current_topic"] = target["id"]
    progress["current_step"] = "notes"
    if progress["topics"][target["id"]]["status"] == "not_started":
        progress["topics"][target["id"]]["status"] = "in_progress"
        progress["topics"][target["id"]]["step"] = "notes"
    save_progress(curriculum, progress)
    miss = missing_prereqs(curriculum, progress, target)
    print(f"Advanced to Phase {phase['id']} -> {target['id']} {target['title']}")
    if miss:
        print(f"Note - incomplete prerequisites: {', '.join(miss)}")


def cmd_goto(curriculum, progress, topic_id, force=False):
    phase, topic = find_topic(curriculum, topic_id)
    if not topic:
        raise SystemExit(f"Unknown topic id: {topic_id}")
    miss = missing_prereqs(curriculum, progress, topic)
    if miss and not force:
        print(f"Warning: {topic_id} has incomplete prerequisites: {', '.join(miss)}")
        print("Proceeding anyway? Pass --force to jump, or complete prerequisites first.")
        return
    progress["current_phase"] = phase["id"]
    progress["current_topic"] = topic["id"]
    progress["current_step"] = "notes"
    if progress["topics"][topic["id"]]["status"] == "not_started":
        progress["topics"][topic["id"]]["status"] = "in_progress"
        progress["topics"][topic["id"]]["step"] = "notes"
    save_progress(curriculum, progress)
    print(f"Moved to Phase {phase['id']} -> {topic['id']} {topic['title']}")


def cmd_career(curriculum, progress, track_id):
    if track_id not in curriculum["career_paths"]:
        raise SystemExit(f"Unknown career path '{track_id}'. Choices: {', '.join(curriculum['career_paths'].keys())}")
    progress["active_career_path"] = track_id
    progress.setdefault("started_paths", {}).setdefault(track_id, today_iso())
    track_topics = get_track_topics(curriculum, track_id)
    cur_tid = progress["current_topic"]
    in_track = any(t["id"] == cur_tid for _, t in track_topics)
    if not in_track or progress["topics"][cur_tid]["status"] == "completed":
        for phase, t in track_topics:
            if progress["topics"][t["id"]]["status"] != "completed":
                progress["current_phase"] = phase["id"]
                progress["current_topic"] = t["id"]
                progress["current_step"] = "notes"
                if progress["topics"][t["id"]]["status"] == "not_started":
                    progress["topics"][t["id"]]["status"] = "in_progress"
                    progress["topics"][t["id"]]["step"] = "notes"
                break
    save_progress(curriculum, progress)
    print(f"Switched career path -> {track_id}; current topic: {progress['current_topic']}")


def verify_topic_exercises(curriculum, progress, topic_id):
    """Execute verify_*.py suites for a topic and record verification status."""
    phase, topic = find_topic(curriculum, topic_id)
    if not topic:
        return False, f"Unknown topic id: {topic_id}"
    ex_dir = ROOT / phase["folder"] / topic["folder"] / "exercises"
    verifiers = sorted(ex_dir.glob("verify_*.py")) if ex_dir.exists() else []
    if not verifiers:
        return False, "No verify_*.py script found in exercises/."

    logs = []
    all_passed = True
    for vf in verifiers:
        try:
            res = subprocess.run(
                [sys.executable, vf.name],
                cwd=str(ex_dir),
                capture_output=True,
                text=True,
                timeout=15,
            )
            out = (res.stdout + "\n" + res.stderr).strip()
            logs.append(f"$ python {vf.name} (exit={res.returncode})\n{out}")
            if res.returncode != 0:
                all_passed = False
        except subprocess.TimeoutExpired:
            all_passed = False
            logs.append(f"$ python {vf.name} (TIMEOUT after 15s)")

    tstate = progress["topics"][topic_id]
    tstate["verified"] = all_passed
    if all_passed:
        tstate["exercises_done"] = list(range(len(topic["exercises"])))
    save_progress(curriculum, progress, render=True)
    return all_passed, "\n\n".join(logs)


def cmd_review_due(curriculum, progress):
    reviews = due_reviews(curriculum, progress)
    if not reviews:
        print("No completed topics currently due for active-recall review.")
        return
    for tid, title, score, ref in reviews:
        print(f"{tid} - {title} | score={score} | last={ref}")


def main():
    parser = argparse.ArgumentParser(description="Intelligent AI/ML Learning Path Tracker")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("brief")
    sub.add_parser("sync")
    sub.add_parser("review-due")
    sub.add_parser("next")

    p_gap = sub.add_parser("gap")
    p_gap.add_argument("track_id", nargs="?")

    p_step = sub.add_parser("step")
    p_step.add_argument("step_name")

    p_comp = sub.add_parser("complete")
    p_comp.add_argument("topic_id", nargs="?")
    p_comp.add_argument("--score", type=int, default=None)

    p_rev = sub.add_parser("reviewed")
    p_rev.add_argument("topic_id")
    p_rev.add_argument("--score", type=int, default=None)

    p_goto = sub.add_parser("goto")
    p_goto.add_argument("topic_id")
    p_goto.add_argument("--force", action="store_true")

    p_car = sub.add_parser("career")
    p_car.add_argument("track_id")

    args = parser.parse_args()
    curriculum, progress = load_data()

    if args.cmd == "status":
        cmd_status(curriculum, progress)
    elif args.cmd == "brief":
        cmd_brief(curriculum, progress)
    elif args.cmd == "sync":
        save_progress(curriculum, progress, render=True)
        print("Synced PROGRESS.md and HTML pages")
    elif args.cmd == "review-due":
        cmd_review_due(curriculum, progress)
    elif args.cmd == "gap":
        cmd_gap(curriculum, progress, args.track_id)
    elif args.cmd == "step":
        cmd_step(curriculum, progress, args.step_name)
    elif args.cmd == "complete":
        cmd_complete(curriculum, progress, args.topic_id, args.score)
    elif args.cmd == "reviewed":
        cmd_reviewed(curriculum, progress, args.topic_id, args.score)
    elif args.cmd == "next":
        cmd_next(curriculum, progress)
    elif args.cmd == "goto":
        cmd_goto(curriculum, progress, args.topic_id, args.force)
    elif args.cmd == "career":
        cmd_career(curriculum, progress, args.track_id)


if __name__ == "__main__":
    main()
