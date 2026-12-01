"""The benchmark dashboard: reads the run folders (tools/runs) and the machine's health log, serves one page.

    python3 tools/dashboard/server.py                       # http://127.0.0.1:8770 on the lab, read-only
    ssh -N -L 8770:127.0.0.1:8770 multy-surya@100.77.125.24 # then open http://localhost:8770 on the Mac
    python3 tools/dashboard/server.py --allow-launch        # also lets the Launch wizard start a queue

It never touches a running job and costs training nothing: it only reads files. Listening on 127.0.0.1 keeps it off
the campus network; the SSH tunnel is the way in. Launching (opt-in) goes through runq.validate, so only our own
scripts with checked arguments can start, never an arbitrary command. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import mimetypes
import os
import re
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools" / "runs"))
import runfmt  # noqa: E402
import runq  # noqa: E402

STATIC = HERE / "static"
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]+$")


def health_latest(folder: Path) -> dict:
    files = sorted(glob.glob(str(folder / "health-*.csv")))
    if not files:
        return {}
    with open(files[-1], newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def health_series(folder: Path, hours: float = 6.0, key: str = "gpu_temperature_gpu") -> list[tuple[str, float]]:
    out = []
    for path in sorted(glob.glob(str(folder / "health-*.csv")))[-2:]:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    out.append((r["time"], float(r[key])))
                except (KeyError, ValueError):
                    pass
    return out[-int(hours * 60):]


def registered_tasks(repo: Path) -> list[str]:
    init = repo / "usv_lab" / "usv_lab" / "tasks" / "__init__.py"
    return re.findall(r'id="([^"]+)"', init.read_text()) if init.exists() else []


def scripts(repo: Path) -> list[dict]:
    out = []
    for p in sorted((repo / "usv_lab" / "scripts").glob("*.py")):
        doc = re.search(r'^"""(.*?)(?:\n|""")', p.read_text(errors="replace"), re.S)
        out.append({"script": f"usv_lab/scripts/{p.name}", "about": (doc.group(1).strip() if doc else "")[:160]})
    return out


def summary_row(run: runfmt.Run) -> dict:
    m = run.meta
    keep = ("id", "name", "kind", "task", "status", "queued", "started", "ended", "returncode", "summary", "git_commit")
    return {k: m.get(k) for k in keep}


class App:
    def __init__(self, root: Path, health: Path, repo: Path, isaaclab: Path, allow_launch: bool):
        self.root, self.health, self.repo, self.isaaclab, self.allow_launch = root, health, repo, isaaclab, allow_launch

    def overview(self) -> dict:
        runs = runfmt.list_runs(self.root)
        state_path = self.root / "queue_state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else None
        return {"generated": runfmt.now(), "runs": [summary_row(r) for r in runs[:500]], "queue": state,
                "machine": health_latest(self.health), "gpu_temp": health_series(self.health),
                "allow_launch": self.allow_launch}

    def run(self, run_id: str) -> dict | None:
        if not SAFE_ID.match(run_id) or not (self.root / run_id / "run.json").exists():
            return None
        r = runfmt.Run(self.root / run_id)
        return {"meta": r.meta, "checks": r.checks(), "metrics": r.metrics(), "media": r.media(), "log": r.log_tail(80)}

    def media_path(self, run_id: str, name: str) -> Path | None:
        if not (SAFE_ID.match(run_id) and SAFE_ID.match(name)):
            return None
        p = (self.root / run_id / "media" / name).resolve()
        return p if p.is_file() and p.parent == (self.root / run_id / "media").resolve() else None

    def wizard(self) -> dict:
        from doctor import run_checks                                        # tools/dashboard/doctor.py
        return {"tasks": registered_tasks(self.repo), "scripts": scripts(self.repo),
                "doctor": run_checks(self.isaaclab, self.repo), "allow_launch": self.allow_launch}

    def launch(self, jobs: list[dict]) -> dict:
        if not self.allow_launch:
            raise PermissionError("launching is off; start the server with --allow-launch")
        if not isinstance(jobs, list) or not jobs or len(jobs) > 50:
            raise ValueError("send a list of 1-50 jobs")
        for job in jobs:
            runq.validate(job, self.repo, self.isaaclab)
        qdir = self.root / "queues"
        qdir.mkdir(parents=True, exist_ok=True)
        qfile = qdir / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        qfile.write_text(json.dumps(jobs, indent=1))
        log = open(qdir / f"{qfile.stem}.runner.log", "w")
        subprocess.Popen([sys.executable, str(REPO / "tools" / "runs" / "runq.py"), "run", str(qfile), "--repo",
                          str(self.repo), "--isaaclab", str(self.isaaclab), "--root", str(self.root)],
                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        return {"queued": len(jobs), "queue_file": str(qfile)}


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "usv-dashboard/1"

        def log_message(self, fmt, *args):                                   # quiet: one line per error only
            if args and str(args[1]).startswith(("4", "5")):
                sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

        def send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_file(self, path: Path):
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self.send_file(STATIC / "index.html")
            if path.startswith("/static/"):
                name = path[len("/static/"):]
                p = (STATIC / name).resolve()
                if SAFE_ID.match(name) and p.is_file() and p.parent == STATIC.resolve():
                    return self.send_file(p)
                return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            if path == "/api/overview":
                return self.send_json(app.overview())
            if path == "/api/wizard":
                return self.send_json(app.wizard())
            m = re.match(r"^/api/run/([^/]+)$", path)
            if m:
                data = app.run(m.group(1))
                return self.send_json(data) if data else self.send_json({"error": "no such run"}, HTTPStatus.NOT_FOUND)
            m = re.match(r"^/media/([^/]+)/([^/]+)$", path)
            if m:
                p = app.media_path(m.group(1), m.group(2))
                return self.send_file(p) if p else self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if urlparse(self.path).path != "/api/launch":
                return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 200_000:
                    raise ValueError("request too large")
                return self.send_json(app.launch(json.loads(self.rfile.read(n) or b"null")))
            except PermissionError as e:
                return self.send_json({"error": str(e)}, HTTPStatus.FORBIDDEN)
            except (ValueError, json.JSONDecodeError) as e:
                return self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)

    return Handler


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--root", default=str(runfmt.ROOT))
    p.add_argument("--health", default="~/health")
    p.add_argument("--repo", default=str(REPO))
    p.add_argument("--isaaclab", default="~/IsaacLab")
    p.add_argument("--allow-launch", action="store_true")
    args = p.parse_args()
    sys.path.insert(0, str(HERE))
    app = App(Path(args.root).expanduser(), Path(args.health).expanduser(), Path(args.repo).expanduser(),
              Path(args.isaaclab).expanduser(), args.allow_launch)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"dashboard on http://{args.host}:{args.port} (runs: {app.root}, launch {'ON' if args.allow_launch else 'off'})",
          flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
