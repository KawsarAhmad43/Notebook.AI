import argparse
import json
import mimetypes
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tracker

ROOT = Path(__file__).resolve().parents[4]
LOCK = threading.Lock()


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/state":
            with LOCK:
                curriculum, progress = tracker.load_data()
                prep = tracker.inspect_all_topics(curriculum)
            self._send_json(200, {"curriculum": curriculum, "progress": progress, "prep": prep})
            return

        rel = urllib.parse.unquote(parsed.path.lstrip("/")) or "index.html"
        target = (ROOT / rel).resolve()
        if not str(target).startswith(str(ROOT.resolve())):
            self.send_error(403, "Forbidden")
            return
        if target.is_dir():
            target = target / "index.html"
        if not target.exists() or not target.is_file():
            self.send_error(404, "Not Found")
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix.lower() == ".md":
            ctype = "text/plain; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        data = self._read_json()

        with LOCK:
            curriculum, progress = tracker.load_data()

            if parsed.path == "/api/complete":
                tid = data.get("topic_id")
                score = data.get("score")
                tracker.cmd_complete(curriculum, progress, tid, score)
                self._send_json(200, {"ok": True, "topic_id": tid, "status": "completed"})
                return

            if parsed.path == "/api/reopen":
                tid = data.get("topic_id")
                if tid in progress["topics"]:
                    progress["topics"][tid]["status"] = "in_progress"
                    progress["topics"][tid]["step"] = "notes"
                    tracker.save_progress(curriculum, progress, render=True)
                    self._send_json(200, {"ok": True, "topic_id": tid, "status": "in_progress"})
                    return
                self._send_json(404, {"ok": False, "error": "Unknown topic"})
                return

            if parsed.path == "/api/exercise":
                tid = data.get("topic_id")
                idx = int(data.get("index", -1))
                done = bool(data.get("done", False))
                if tid in progress["topics"] and idx >= 0:
                    ex_list = set(progress["topics"][tid].get("exercises_done", []))
                    if done:
                        ex_list.add(idx)
                    else:
                        ex_list.discard(idx)
                    progress["topics"][tid]["exercises_done"] = sorted(ex_list)
                    tracker.save_progress(curriculum, progress, render=True)
                    self._send_json(200, {"ok": True, "exercises_done": progress["topics"][tid]["exercises_done"]})
                    return
                self._send_json(400, {"ok": False, "error": "Invalid exercise payload"})
                return

            if parsed.path == "/api/goto":
                tid = data.get("topic_id")
                tracker.cmd_goto(curriculum, progress, tid, force=True)
                self._send_json(200, {"ok": True, "current_topic": tid})
                return

            if parsed.path == "/api/career":
                track_id = data.get("track_id")
                tracker.cmd_career(curriculum, progress, track_id)
                self._send_json(200, {"ok": True, "active_career_path": track_id})
                return

            if parsed.path == "/api/verify":
                tid = data.get("topic_id")
                passed, output = tracker.verify_topic_exercises(curriculum, progress, tid)
                self._send_json(200, {"ok": True, "topic_id": tid, "passed": passed, "output": output})
                return

        self._send_json(404, {"ok": False, "error": "Unknown endpoint"})


def main():
    parser = argparse.ArgumentParser(description="Local AI/ML Pencilic Studio UI Server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}/index.html"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), StudioHandler)
    print(f"Serving AI/ML Notebook UI at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
