"""Dashboard server: endpoints, no file access outside the run folders, launch off by default and validated when on.

    python3 -m pytest tools/dashboard/test_dashboard.py
"""

import json
import os
import stat
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "runs"))
import runfmt  # noqa: E402
import server  # noqa: E402


def start(app):
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read(), r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get("Content-Type", "")


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture()
def world(tmp_path):
    root, health = tmp_path / "runs", tmp_path / "health"
    health.mkdir()
    (health / "health-2026-11-30.csv").write_text("time,gpu_temperature_gpu,gpu_power_draw\n2026-11-30T23:00:00-05:00,41,61.2\n")
    r = runfmt.Run.create("bench 1024", "bench", "Usv-Float-v0", root=root)
    r.set_status("running")
    r.ingest("BENCH clean: 48787.3 env-steps/s, 20.989 ms/step, 1.588 sim s per real s per boat", 1.0)
    r.ingest("CHECK PASS  thing: fine", 2.0)
    r.finish(0)
    (r.path / "media" / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (tmp_path / "secret.txt").write_text("do not serve")
    repo = HERE.parents[1]
    return tmp_path, root, health, repo, r


def test_pages_and_api(world):
    tmp, root, health, repo, run = world
    httpd, base = start(server.App(root, health, repo, tmp / "IsaacLab", allow_launch=False))
    try:
        s, body, ctype = get(base + "/")
        assert s == 200 and b"<title>USV Benchmarks</title>" in body and "text/html" in ctype
        for f in ("app.js", "style.css"):
            assert get(base + "/static/" + f)[0] == 200
        s, body, _ = get(base + "/api/overview")
        ov = json.loads(body)
        assert s == 200 and ov["runs"][0]["summary"]["headline"]["value"] == 48787.3 and ov["machine"]["gpu_temperature_gpu"] == "41"
        assert ov["allow_launch"] is False
        s, body, _ = get(base + f"/api/run/{run.meta['id']}")
        d = json.loads(body)
        assert d["checks"][0]["name"] == "thing" and d["media"] == ["shot.png"] and "env_steps_per_s" in d["metrics"]
        s, body, ctype = get(base + f"/media/{run.meta['id']}/shot.png")
        assert s == 200 and body.startswith(b"\x89PNG") and ctype == "image/png"
    finally:
        httpd.shutdown()


def test_nothing_outside_the_run_folders_is_served(world):
    tmp, root, health, repo, run = world
    httpd, base = start(server.App(root, health, repo, tmp / "IsaacLab", allow_launch=False))
    try:
        for path in ("/media/../secret.txt", f"/media/{run.meta['id']}/..%2F..%2Fsecret.txt", "/static/../server.py",
                     "/static/%2e%2e/server.py", "/api/run/..%2Fsecret.txt", "/api/run/nope", "/etc/passwd"):
            s, body, _ = get(base + path)
            assert s == 404 and b"do not serve" not in body and b"import" not in body, path
    finally:
        httpd.shutdown()


def test_launch_is_off_by_default_and_validated_when_on(world, monkeypatch):
    tmp, root, health, _, _ = world
    repo, lab = tmp / "repo", tmp / "IsaacLab"
    (repo / "usv_lab" / "scripts").mkdir(parents=True)
    (repo / "usv_lab" / "scripts" / "ok.py").write_text('print("CHECK PASS  launched: from the wizard", flush=True)\n')
    lab.mkdir()
    sh = lab / "isaaclab.sh"
    sh.write_text(f"#!/bin/bash\nshift\nexec {sys.executable} \"$@\"\n")
    sh.chmod(sh.stat().st_mode | stat.S_IEXEC)
    job = [{"name": "from wizard", "kind": "check", "script": "usv_lab/scripts/ok.py"}]
    httpd, base = start(server.App(root, health, repo, lab, allow_launch=False))
    try:
        assert post(base + "/api/launch", job)[0] == 403
    finally:
        httpd.shutdown()
    monkeypatch.setenv("USV_QUEUE_GAP", "0")
    monkeypatch.setenv("USV_ALLOW_NO_HEALTH", "1")
    httpd, base = start(server.App(root, health, repo, lab, allow_launch=True))
    try:
        assert post(base + "/api/launch", [{"name": "x", "kind": "check", "script": "../../bin/sh"}])[0] == 400
        assert post(base + "/api/launch", {"not": "a list"})[0] == 400
        s, out = post(base + "/api/launch", job)
        assert s == 200 and out["queued"] == 1
        for _ in range(100):                                             # the runner starts in the background
            runs = [r for r in runfmt.list_runs(root) if r.meta["name"] == "from wizard"]
            if runs and runs[0].meta["status"] == "passed":
                break
            time.sleep(0.1)
        assert runs and runs[0].meta["status"] == "passed" and runs[0].checks()[0]["name"] == "launched"
    finally:
        httpd.shutdown()


def test_wizard_endpoint_lists_tasks_scripts_and_doctor(world):
    tmp, root, health, repo, _ = world
    httpd, base = start(server.App(root, health, repo, tmp / "IsaacLab", allow_launch=False))
    try:
        s, body, _ = get(base + "/api/wizard")
        w = json.loads(body)
        assert s == 200 and "Usv-Float-v0" in w["tasks"] and "Usv-HoldCourse-v0" in w["tasks"]
        assert any(x["script"].endswith("bench.py") for x in w["scripts"])
        assert w["doctor"][0]["name"] == "Isaac Lab" and w["doctor"][0]["status"] == "fail"    # no Isaac Lab in tmp
    finally:
        httpd.shutdown()
