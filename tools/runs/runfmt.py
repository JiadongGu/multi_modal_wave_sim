"""The run format: one folder per run (check, benchmark, training, evaluation, diagnosis), the same for all of them.

    ~/runs/<id>/run.json       what ran, where, when, status, summary            (rewritten as the run goes)
                 metrics.csv    time_s,name,value  (long format: any number of series)
                 checks.jsonl   {"name", "pass", "detail"} per check
                 log.txt        the raw output
                 media/         pictures, video clips

Our scripts are not rewritten for it: `parse_line` understands the lines they already print (CHECK, BENCH, EVAL,
LIDAR, CORE, SMOKE, DIAG, skrl's progress bar), and the queue runner (queue.py) feeds every output line through it.
Standard library only, so it runs under any Python (the lab's system python3, the Mac).
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
import socket
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("USV_RUNS", "~/runs")).expanduser()
STATUSES = ("queued", "running", "passed", "failed", "crashed", "timeout", "cancelled")
KINDS = ("check", "bench", "train", "eval", "diag", "smoke", "other")


def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-")[:48] or "run"


def git_commit(path: str | os.PathLike | None) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


class Run:
    """One run folder. Writes are small appends plus an atomic rewrite of run.json, so a reader never sees half."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "run.json").read_text()) if (self.path / "run.json").exists() else {}

    @classmethod
    def create(cls, name: str, kind: str, task: str = "", command: list[str] | None = None, settings: dict | None = None,
               root: Path | None = None, repo: str | None = None, run_id: str | None = None) -> "Run":
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
        root = Path(root or ROOT)
        if run_id is None:
            # Names are cut to 48 characters, so two jobs queued in the same second can share a stem (refuel4:
            # "...agent-3840-sea-state-3" and "-5"): number the later ones instead of crashing the whole queue.
            stem = f"{dt.datetime.now():%Y%m%d-%H%M%S}_{kind}_{slug(name)}"
            run_id, k = stem, 2
            while (root / run_id).exists():
                run_id, k = f"{stem}-{k}", k + 1
        path = root / run_id
        (path / "media").mkdir(parents=True, exist_ok=False)
        run = cls(path)
        run.meta = {"id": run_id, "name": name, "kind": kind, "task": task, "command": command or [],
                    "settings": settings or {}, "machine": socket.gethostname(), "git_commit": git_commit(repo),
                    "queued": now(), "started": None, "ended": None, "status": "queued", "returncode": None,
                    "summary": {"checks_passed": 0, "checks_total": 0, "headline": None}}
        run.save()
        (path / "metrics.csv").write_text("time_s,name,value\n")
        (path / "checks.jsonl").touch()
        (path / "log.txt").touch()
        return run

    # -------------------------------------------------------------- writing
    def save(self) -> None:
        tmp = self.path / "run.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1))
        tmp.replace(self.path / "run.json")

    def set_status(self, status: str, returncode: int | None = None) -> None:
        if status not in STATUSES:
            raise ValueError(status)
        self.meta["status"] = status
        if status == "running" and not self.meta.get("started"):
            self.meta["started"] = now()
        if status not in ("queued", "running"):
            self.meta["ended"] = now()
            self.meta["returncode"] = returncode
        self.save()

    def metric(self, name: str, value: float, time_s: float) -> None:
        with open(self.path / "metrics.csv", "a", newline="") as f:
            csv.writer(f).writerow([f"{time_s:.2f}", name, f"{value:.6g}"])

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        with open(self.path / "checks.jsonl", "a") as f:
            f.write(json.dumps({"name": name, "pass": bool(ok), "detail": detail}) + "\n")
        s = self.meta["summary"]
        s["checks_total"] += 1
        s["checks_passed"] += int(bool(ok))
        self.save()

    def headline(self, label: str, value: float, unit: str) -> None:
        self.meta["summary"]["headline"] = {"label": label, "value": value, "unit": unit}
        self.save()

    def log(self, line: str) -> None:
        with open(self.path / "log.txt", "a") as f:
            f.write(line if line.endswith("\n") else line + "\n")

    def ingest(self, line: str, time_s: float) -> None:
        """Feed one output line: write whatever it carries (checks, metrics, headline)."""
        for kind, *rest in parse_line(line):
            if kind == "check":
                self.check(*rest)
            elif kind == "metric":
                self.metric(rest[0], rest[1], time_s)
            elif kind == "headline":
                self.headline(*rest)

    def finish(self, returncode: int, timed_out: bool = False) -> str:
        s = self.meta["summary"]
        if timed_out:
            status = "timeout"
        elif returncode != 0:
            status = "crashed"
        elif s["checks_total"] and s["checks_passed"] < s["checks_total"]:
            status = "failed"
        else:
            status = "passed"
        self.set_status(status, returncode)
        return status

    # -------------------------------------------------------------- reading
    def checks(self) -> list[dict]:
        out = []
        for line in (self.path / "checks.jsonl").read_text().splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def metrics(self) -> dict[str, list[tuple[float, float]]]:
        series: dict[str, list[tuple[float, float]]] = {}
        with open(self.path / "metrics.csv", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    series.setdefault(row["name"], []).append((float(row["time_s"]), float(row["value"])))
                except (KeyError, TypeError, ValueError):
                    continue
        return series

    def log_tail(self, lines: int = 60) -> list[str]:
        text = (self.path / "log.txt").read_text(errors="replace").splitlines()
        return text[-lines:]

    def media(self) -> list[str]:
        return sorted(p.name for p in (self.path / "media").iterdir() if p.is_file())


def list_runs(root: Path | None = None) -> list[Run]:
    root = Path(root or ROOT)
    if not root.exists():
        return []
    runs = [Run(p) for p in root.iterdir() if (p / "run.json").exists()]
    return sorted(runs, key=lambda r: r.meta.get("queued") or "", reverse=True)


# ------------------------------------------------------------------ parsing our scripts' output
_CHECK = re.compile(r"^(?:CHECK|CORE2?\s+\S+|WATER SUMMARY)\b.*?\b(PASS|FAIL)\b")
_BENCH = re.compile(r"^BENCH clean: ([\d.]+) env-steps/s, ([\d.]+) ms/step")
_LIDAR = re.compile(r"^LIDAR timing n=\s*(\d+):\s+([\d.]+) ms per scan, peak ([\d.]+) GB")
_EVAL = re.compile(r"^EVAL (?:policy|zero commands) .*?\|speed error\| ([\d.]+) m/s, mean \|heading error\| ([\d.]+) deg, "
                   r"within [\d.]+ m/s and \d+ deg: (\d+) %")
_SMOKE = re.compile(r"^SMOKE step\s+(\d+)\s+t=\s*([\d.]+)s\s+heave vs design: mean ([+-][\d.]+) m.*tilt max\s+([\d.]+) deg")
_TQDM = re.compile(r"(\d+)/(\d+) \[[^\]]*?([\d.]+)it/s\]")
_EVALR = re.compile(r"^EVAL RESULT (\S+) (\S+)(?: sea state (\d+))?: success ([\d.]+) %")
_DIAG = re.compile(r"^DIAG SUMMARY \S+: .*\|roll\| ([\d.]+) deg, \|pitch\| ([\d.]+) deg, \|yaw rate\| ([\d.]+) deg/s")


def parse_line(line: str) -> list[tuple]:
    """What a line of our scripts' output says, as ("check", name, ok, detail) / ("metric", name, value) /
    ("headline", label, value, unit). Unknown lines give []."""
    line = line.rstrip("\n")
    out: list[tuple] = []
    m = _CHECK.match(line)
    if m and not line.startswith("CHECK SUMMARY") and not line.startswith("CHECK info"):
        ok = m.group(1) == "PASS"
        if line.startswith("CHECK"):
            body = line.split(m.group(1), 1)[1].strip()
            name, _, detail = body.partition(":")
        elif line.startswith("WATER SUMMARY"):
            name, detail = "water summary", line.split(":", 1)[-1].strip()
        else:                                                    # CORE C1 W= 1024 what ... PASS
            parts = line.split()
            name = f"{parts[1]} W={parts[3]} " + " ".join(parts[4:-2])
            detail = parts[-2] if len(parts) > 2 else ""
        out.append(("check", name.strip(), ok, detail.strip()))
    if m := _BENCH.match(line):
        out += [("metric", "env_steps_per_s", float(m.group(1))), ("metric", "ms_per_step", float(m.group(2))),
                ("headline", "env-steps/s", float(m.group(1)), "steps/s")]
    if m := _LIDAR.match(line):
        out += [("metric", f"lidar_ms_n{m.group(1)}", float(m.group(2))), ("metric", f"lidar_gb_n{m.group(1)}", float(m.group(3)))]
    if m := _EVAL.match(line):
        out += [("metric", "speed_error_m_s", float(m.group(1))), ("metric", "heading_error_deg", float(m.group(2))),
                ("metric", "in_tolerance_pct", float(m.group(3))), ("headline", "in tolerance", float(m.group(3)), "%")]
    if m := _EVALR.match(line):
        out += [("metric", "success_pct", float(m.group(4))), ("headline", "success", float(m.group(4)), "%")]
    if m := _SMOKE.match(line):
        out += [("metric", "heave_mean_m", float(m.group(3))), ("metric", "tilt_max_deg", float(m.group(4)))]
    if m := _DIAG.match(line):
        out += [("metric", "roll_max_deg", float(m.group(1))), ("metric", "pitch_max_deg", float(m.group(2))),
                ("metric", "yaw_rate_max_deg_s", float(m.group(3)))]
    matches = list(_TQDM.finditer(line))                          # skrl progress: the bar redraws on one line
    if matches:
        m = matches[-1]
        done, total = int(m.group(1)), int(m.group(2))
        out += [("metric", "progress_pct", 100.0 * done / max(total, 1)), ("metric", "it_per_s", float(m.group(3)))]
    return out
