"""Work orders for the sector agents: who may change what, and what must be proven before a change lands (docs/TEAM.md).

    python3 tools/team/team.py new SECTOR "title"         # write an order from the template, then fill it in
    python3 tools/team/team.py start N                    # its own branch and folder (git worktree)
    python3 tools/team/team.py gate N                     # automatic checks on the committed work
    python3 tools/team/team.py verdict N PASS --by usv-verifier --mac "..." [--lab "..."] [--results "..."] [--look "..."]
    python3 tools/team/team.py merge N                    # only with a passed gate and verdict on this exact commit
    python3 tools/team/team.py status                     # every order, and sector notes that have gone stale

Orders, verdicts and notes are private: they live in $USV_TEAM_DIR (default ~/gz_ws/team), never in this public repo.
A gate or verdict belongs to one commit: any later commit voids it. Stdlib only.
Tests run on another machine if $USV_TEAM_DIR/test_host.json names one ({"host", "dir", "python"}); USV_TESTS_HERE=1 keeps them here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEAM = Path(os.environ.get("USV_TEAM_DIR", "~/gz_ws/team")).expanduser()
BASE = "usv-core"
LEVELS = ("mac", "lab", "results", "look")
STALE_DAYS = 14
TEST_JOBS = int(os.environ.get("USV_TEST_JOBS", 0)) or max(2, min(6, (os.cpu_count() or 4) - 2))
POLL_S = 10
TEST_LIMIT_S = 1800                                        # a test run that hangs is a failure, not a wait
# what must never be added to a public repo (the lab address and account are spelled in two halves on purpose)
PRIVATE = [(r"\b100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b", "a private network address"),
           ("multy" + "-surya", "the lab account name"), (r"-----BEGIN [A-Z ]*PRIVATE KEY", "a private key"),
           (r"\b(sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b", "an access token"),
           (r"[\w.+-]+@(gmail|umich|outlook|icloud)\.\w+", "an email address")]
TEMPLATE = """# Order {n:03d}: {title}

sector: {sector}
status: draft
confirm: mac
also_allowed:

## Goal
(one or two sentences: what changes for whom, and why now)

## Done when
- (something a stranger can measure: a number, a test name, a picture to compare)

## Known already
- (facts, file:line, earlier results, traps that apply; link, do not retell)

## Out of scope
-

## Report (the sector fills this in)
What changed:
Evidence (commands and their output):
Not checked:
Surprises, for the sector notes:
"""


def sh(*cmd, cwd=REPO, check=True) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode:
        raise SystemExit(f"{' '.join(map(str, cmd))}\n{(r.stdout + r.stderr).strip()}")
    return r.stdout.strip()


def expand(pattern: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", pattern)
    return [pattern] if not m else [pattern[:m.start()] + o + pattern[m.end():] for o in m.group(1).split(",")]


def matches(path: str, patterns: list[str]) -> bool:
    return any(path.startswith(p[:-2]) if p.endswith("/**") else fnmatch(path, p) and path.count("/") == p.count("/")
               for q in patterns for p in expand(q))


def config() -> dict:
    return json.loads((Path(__file__).parent / "sectors.json").read_text())


def owners(path: str, cfg: dict) -> list[str]:
    own = [s for s, d in cfg["sectors"].items() if matches(path, d["owns"])]
    return own + [k for k in ("shared", "anyone") if matches(path, cfg[k])]


def order_file(n: int) -> Path:
    hits = sorted((TEAM / "orders").glob(f"{n:03d}-*.md"))
    if len(hits) != 1:
        raise SystemExit(f"order {n:03d}: {len(hits)} files in {TEAM / 'orders'}")
    return hits[0]


def fields(p: Path) -> dict:
    return {k: v.strip() for k, v in re.findall(r"^(sector|status|confirm|also_allowed):(.*)$", p.read_text(), re.M)}


def set_status(p: Path, status: str) -> None:
    p.write_text(re.sub(r"^status:.*$", f"status: {status}", p.read_text(), count=1, flags=re.M))


def record(n: int) -> tuple[Path, dict]:
    f = TEAM / "orders" / f"{n:03d}.json"
    return f, (json.loads(f.read_text()) if f.exists() else {})


def tree(n: int) -> tuple[Path, str]:
    branch = "order/" + order_file(n).stem
    return TEAM / "trees" / f"{n:03d}", branch


def split(v: str) -> list[str]:
    return [x for x in re.split(r"[,\s]+", v) if x]


def problems(n: int, cfg: dict) -> tuple[list[str], list[str], str]:
    """(what is wrong, files changed, commit) for an order's committed work, without running tests."""
    p, (wt, _) = order_file(n), tree(n)
    f, bad = fields(p), []
    if not wt.exists():
        raise SystemExit(f"order {n:03d} was not started: {wt} is missing")
    head, text = sh("git", "rev-parse", "HEAD", cwd=wt), p.read_text()
    if sh("git", "status", "--porcelain", cwd=wt):
        bad.append("uncommitted files in the work folder")
    files = sh("git", "diff", "--name-only", f"{BASE}...HEAD", cwd=wt).splitlines()
    if not files:
        bad.append("nothing was changed")
    allowed = cfg["sectors"][f["sector"]]["owns"] + cfg["anyone"] + split(f.get("also_allowed", ""))
    for x in files:
        if not matches(x, allowed):
            bad.append(f"{x} belongs to {', '.join(owners(x, cfg)) or 'the lead'}: ask for it in also_allowed")
    added = [l[1:] for l in sh("git", "diff", "-U0", f"{BASE}...HEAD", cwd=wt).splitlines()
             if l.startswith("+") and not l.startswith("+++")]
    for pat, what in PRIVATE:
        if any(re.search(pat, l) for l in added):
            bad.append(f"adds {what} to a public repo")
    if any(x.endswith((".py", ".json", ".yaml", ".sh")) and "/tests/" not in x for x in files):
        log = sh("git", "diff", "-U0", f"{BASE}...HEAD", "--", "ARCHITECTURE.md", cwd=wt)
        if not re.search(r"^\+- 20\d\d-\d\d-\d\d: ", log, re.M):
            bad.append("no dated line in ARCHITECTURE.md's change log")
    if "(something a stranger can measure" in text or "(one or two sentences" in text:
        bad.append("the order's goal or done-when was never filled in")
    for part in ("What changed:", "Evidence (commands and their output):", "Not checked:"):
        after = text.split(part, 1)[-1].lstrip(" ")
        if part not in text or not after.strip() or re.match(r"\s*\n?(Evidence \(|Not checked:|Surprises,)", after):
            bad.append(f"report is missing: {part.rstrip(':')}")
    return bad, files, head


def pytest(paths: list[str], cwd: Path) -> tuple[bool, str]:
    host = TEAM / "test_host.json"
    if host.exists() and not os.environ.get("USV_TESTS_HERE"):
        return pytest_there(paths, cwd, json.loads(host.read_text()))
    return pytest_here(paths, cwd)


def pytest_there(paths: list[str], cwd: Path, h: dict) -> tuple[bool, str]:
    """The same on the test host: send the tracked files, start the run detached, ask until it is done (a lost line is no failure)."""
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3"]
    name, run = cwd.name, f"{cwd.name}-{time.strftime('%m%d-%H%M%S')}"
    start = (f"cd {h['dir']}/{name} && git init -q && git add -A && (setsid nohup sh -c '{h['python']} tools/team/team.py tests "
             f"{' '.join(paths)} > ../{run}.out 2>&1; echo $? > ../{run}.exit' > /dev/null 2>&1 < /dev/null &)")
    with tempfile.TemporaryDirectory() as tmp:
        for f in sh("git", "ls-files", cwd=cwd).splitlines():
            if not f.endswith(".png") and (cwd / f).is_file():
                (Path(tmp) / f).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cwd / f, Path(tmp) / f)
        for cmd in ([*ssh, h["host"], f"mkdir -p {h['dir']}/{name}"],
                    ["rsync", "-rlptzc", "--delete", "--exclude", ".git", "-e", " ".join(ssh), f"{tmp}/", f"{h['host']}:{h['dir']}/{name}/"],
                    [*ssh, h["host"], start]):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                return False, f"the test host did not take the run (USV_TESTS_HERE=1 runs the tests here):\n{r.stderr.strip()}"
    asked = 0.0                                                   # waiting counts only while the host answers: a laptop may sleep
    while asked < 2 * TEST_LIMIT_S:
        time.sleep(POLL_S)
        r = subprocess.run([*ssh, h["host"], f"cd {h['dir']} && cat {run}.exit && cat {run}.out"], capture_output=True, text=True)
        if r.returncode == 0:
            code, _, out = r.stdout.partition("\n")
            return code.strip() == "0", out.strip() + " (on the test host)"
        asked += POLL_S if r.returncode != 255 else 0                 # 255: ssh itself failed
    return False, f"no result from the test host after {2 * TEST_LIMIT_S / 60:.0f} minutes"


def pytest_here(paths: list[str], cwd: Path) -> tuple[bool, str]:
    """Every test file in its own process, TEST_JOBS at a time: several sail boats through minutes of simulated time. Files under
    "split" in sectors.json go test by test, first: one long file would otherwise hold up all the rest."""
    files = set()
    for x in paths:
        hits = cwd.glob(x) if "*" in x else [cwd / x]
        files |= {f for h in hits for f in (h.rglob("test_*.py") if h.is_dir() else [h]) if f.exists()}
    if not files:
        return False, "no tests found"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(cwd / "usv_core"), os.environ.get("PYTHONPATH")])),
           "OMP_NUM_THREADS": "1"}

    def parts(f: Path) -> list[str]:
        name, text = str(f.relative_to(cwd)), f.read_text()
        tests = re.findall(r"^def (test_\w+)", text, re.M) if name in config().get("split", []) and not re.search(r"^class Test", text, re.M) else []
        return [f"{name}::{t}" for t in tests] or [name]

    def one(name: str) -> tuple[bool, list[str]]:
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rsf", "--disable-warnings", name], cwd=cwd,
                               capture_output=True, text=True, env=env, timeout=TEST_LIMIT_S)
        except subprocess.TimeoutExpired:
            return False, [f"{name}: did not finish in {TEST_LIMIT_S / 60:.0f} minutes"]
        lines = r.stdout.strip().splitlines()
        skips = [l.replace("SKIPPED", "NOT RUN HERE") for l in lines if l.startswith("SKIPPED")]
        return r.returncode in (0, 5), skips + ([] if r.returncode in (0, 5) else [name, *lines[-12:]])

    jobs = sorted((x for f in files for x in parts(f)), key=lambda x: ("::" not in x, x))
    with ThreadPoolExecutor(TEST_JOBS) as pool:                   # exit code 5: the file only skips itself
        res = list(pool.map(one, jobs))
    bad = len({x.split("::")[0] for x, (ok, _) in zip(jobs, res) if not ok})
    notes = [l for ok, ls in res for l in ls]
    return not bad, "\n".join([*notes, f"{len(files) - bad} of {len(files)} test files pass"])


def unproven(n: int, head: str) -> list[str]:
    """What still stands between an order and its merge, for this commit."""
    _, rec = record(n)
    bad, g, v = [], rec.get("gate", {}), rec.get("verdict", {})
    if g.get("commit") != head or not g.get("ok"):
        bad.append("no passed gate for this commit")
    if v.get("commit") != head or v.get("result") != "PASS":
        bad.append("no PASS verdict for this commit")
    for level in split(fields(order_file(n))["confirm"]):
        if not v.get("evidence", {}).get(level):
            bad.append(f"no '{level}' evidence in the verdict")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("new"); c.add_argument("sector"); c.add_argument("title")
    for name in ("start", "gate", "merge"):
        sub.add_parser(name).add_argument("n", type=int)
    c = sub.add_parser("verdict"); c.add_argument("n", type=int); c.add_argument("result", choices=["PASS", "FAIL"])
    c.add_argument("--by", required=True); c.add_argument("--why", default="")
    for level in LEVELS:
        c.add_argument(f"--{level}", default="")
    sub.add_parser("status")
    sub.add_parser("tests", help="run these test files here").add_argument("paths", nargs="+")
    a = ap.parse_args()
    cfg = config()

    if a.cmd == "tests":
        ok, tail = pytest_here(a.paths, REPO)
        print(tail)
        return 0 if ok else 1

    if a.cmd == "new":
        if a.sector not in cfg["sectors"]:
            raise SystemExit(f"sectors: {', '.join(cfg['sectors'])}")
        d = TEAM / "orders"; d.mkdir(parents=True, exist_ok=True)
        n = 1 + max([int(p.name[:3]) for p in d.glob("[0-9][0-9][0-9]-*.md")], default=0)
        slug = re.sub(r"[^a-z0-9]+", "-", a.title.lower()).strip("-")[:48]
        p = d / f"{n:03d}-{slug}.md"
        p.write_text(TEMPLATE.format(n=n, title=a.title, sector=a.sector))
        print(p)
        return 0
    if a.cmd == "status":
        for p in sorted((TEAM / "orders").glob("[0-9][0-9][0-9]-*.md")):
            f = fields(p)
            print(f"{p.name[:3]}  {f['status']:<9} {f['sector']:<12} {p.stem[4:]}")
        for s in cfg["sectors"]:
            note = TEAM / "sectors" / f"{s}.md"
            days = (time.time() - note.stat().st_mtime) / 86400 if note.exists() else None
            if days is None or days > STALE_DAYS:
                print(f"NOTES {s}: " + ("missing" if days is None else f"not touched for {days:.0f} days"))
        return 0

    p, (wt, branch) = order_file(a.n), tree(a.n)
    f = fields(p)
    if a.cmd == "start":
        wt.parent.mkdir(parents=True, exist_ok=True)
        sh("git", "worktree", "add", "-b", branch, str(wt), BASE)
        set_status(p, "started")
        print(f"work in {wt} on {branch}; order: {p}")
        return 0
    bad, files, head = problems(a.n, cfg)
    path, rec = record(a.n)
    if a.cmd == "gate":
        ok, tail = pytest(cfg["sectors"][f["sector"]]["tests"], wt)
        bad += [] if ok else [f"tests fail:\n{tail}"]
        rec["gate"] = {"commit": head, "ok": not bad, "problems": bad, "files": files, "tests": tail,
                       "at": time.strftime("%Y-%m-%d %H:%M")}
        path.write_text(json.dumps(rec, indent=1))
        print("\n".join(f"- {b}" for b in bad) if bad else f"GATE PASSED at {head[:9]}: {len(files)} files, {tail}")
        return 1 if bad else 0
    if a.cmd == "verdict":
        rec["verdict"] = {"commit": head, "result": a.result, "by": a.by, "why": a.why,
                          "evidence": {k: getattr(a, k) for k in LEVELS if getattr(a, k)}, "at": time.strftime("%Y-%m-%d %H:%M")}
        path.write_text(json.dumps(rec, indent=1))
        set_status(p, "verified" if a.result == "PASS" else "returned")
        print(f"{a.result} recorded for {head[:9]}")
        return 0
    bad += unproven(a.n, head)
    if sh("git", "rev-parse", "--abbrev-ref", "HEAD") != BASE or sh("git", "status", "--porcelain", "-uno"):
        bad.append(f"the main checkout must be on {BASE} with no uncommitted changes")
    if bad:
        print("NOT MERGED:\n" + "\n".join(f"- {b}" for b in bad))
        return 1
    m = subprocess.run(["git", "merge", "--no-ff", "--no-commit", branch], cwd=REPO, capture_output=True, text=True)
    if m.returncode:
        sh("git", "merge", "--abort", check=False)
        print(f"NOT MERGED: it conflicts with {BASE}; the sector merges {BASE} into its branch and is gated again\n{m.stdout}")
        return 1
    ok, tail = pytest(cfg["full_tests"], REPO)
    if not ok:
        sh("git", "merge", "--abort")
        print(f"NOT MERGED: the full tests fail once combined\n{tail}")
        return 1
    sh("git", "commit", "-q", "-m", f"{p.read_text().splitlines()[0].lstrip('# ')}\n\n"
       "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>")
    sh("git", "worktree", "remove", str(wt))
    sh("git", "branch", "-d", branch)
    set_status(p, "merged")
    print(f"merged {branch} ({tail}); the lead pushes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
