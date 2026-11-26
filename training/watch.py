# ./training/watch.py
"""
Browser dashboard for training runs: live charts, validation breakdown and prediction previews.

    python training/watch.py                       # newest run under training/runs/
    python training/watch.py training/runs/run1    # a specific run (or just its name)
    python training/watch.py --port 8765 --no-open

Read-only: it serves runs/<name>/metrics.jsonl (or a legacy log.txt, parsed) and previews/ from a
local server on 127.0.0.1, and the page polls every few seconds, so it can attach to a run that's
already going and be stopped and restarted freely. Needs only the standard library.
"""

import argparse
import json
import sys
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from monitor import load_records  # noqa: E402

RUNS = HERE / "runs"


def list_runs(runs_dir):
    out = []
    for d in sorted(p for p in Path(runs_dir).iterdir() if p.is_dir()):
        files = [d / "metrics.jsonl", d / "log.txt"]
        mtime = max((f.stat().st_mtime for f in files if f.exists()), default=None)
        if mtime is None:
            continue
        records, legacy = load_records(d)
        trains = [r for r in records if r["type"] == "train"]
        vals = [r for r in records if r["type"] == "val" and "f1" in r]
        starts = [r for r in records if r["type"] == "start"]
        out.append({"name": d.name, "mtime": mtime, "legacy": legacy,
                    "iter": trains[-1]["iter"] if trains else 0,
                    "total_iters": starts[-1].get("total_iters") if starts else None,
                    "best_f1": max((v["f1"] for v in vals), default=None)})
    out.sort(key=lambda r: -r["mtime"])
    return out


def make_handler(runs_dir):
    runs_dir = Path(runs_dir).resolve()
    page = (HERE / "dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body, ctype, status=200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj, status=200):
            self.send(json.dumps(obj).encode("utf-8"), "application/json", status)

        def run_dir(self, name):
            d = (runs_dir / name).resolve()
            return d if d.parent == runs_dir and d.is_dir() else None

        def do_GET(self):
            parts = [unquote(p) for p in urlparse(self.path).path.split("/") if p]
            if not parts:
                return self.send(page, "text/html; charset=utf-8")
            if parts == ["api", "runs"]:
                return self.send_json({"runs": list_runs(runs_dir), "now": time.time()})
            if len(parts) == 4 and parts[:2] == ["api", "run"] and parts[3] == "metrics":
                d = self.run_dir(parts[2])
                if d is None:
                    return self.send_json({"error": "no such run"}, 404)
                records, legacy = load_records(d)
                files = [d / "metrics.jsonl", d / "log.txt"]
                mtime = max((f.stat().st_mtime for f in files if f.exists()), default=None)
                return self.send_json({"run": d.name, "legacy": legacy, "mtime": mtime, "now": time.time(),
                                       "records": records})
            if len(parts) == 4 and parts[0] == "runs" and parts[2] == "previews":
                d = self.run_dir(parts[1])
                f = (d / "previews" / parts[3]).resolve() if d else None
                if f and f.parent == d / "previews" and f.suffix == ".jpg" and f.is_file():
                    return self.send(f.read_bytes(), "image/jpeg")
            self.send_json({"error": "not found"}, 404)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run directory or name (default: the newest run)")
    ap.add_argument("--runs", default=str(RUNS), help="folder holding the runs")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open a browser")
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    if args.run and Path(args.run).is_dir():
        runs_dir = Path(args.run).resolve().parent
    if not runs_dir.is_dir():
        sys.exit(f"no runs folder at {runs_dir}")
    run = Path(args.run).name if args.run else None

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runs_dir))
    url = f"http://127.0.0.1:{args.port}/" + (f"#{run}" if run else "")
    print(f"watching {runs_dir} at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
