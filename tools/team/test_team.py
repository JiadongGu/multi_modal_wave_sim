"""tools/team/team.py: every file has one owner, and nothing merges without a gate and a verdict on the same commit."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import team  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FILLED = ("What changed: a constant\nEvidence (commands and their output): pytest 1 passed\nNot checked: the lab\n"
          "Surprises, for the sector notes: none\n")


def git(cwd, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def test_every_code_file_has_exactly_one_owner():
    cfg = team.config()
    files = [f for f in git(REPO, "ls-files", "usv_core", "usv_lab", "tools/runs", "tools/lab", "tools/analysis").splitlines()
             if f.endswith(".py") and Path(f).name not in ("setup.py",) and not f.endswith("tests/__init__.py")]
    wrong = {f: team.owners(f, cfg) for f in files if len(team.owners(f, cfg)) != 1}
    assert not wrong, wrong


def test_patterns():
    assert team.matches("a/b/c.py", ["a/**"]) and not team.matches("ab/c.py", ["a/**"])
    assert team.matches("d/y_cfg.py", ["d/{x,y}_cfg.py"]) and not team.matches("d/e/y_cfg.py", ["d/*.py"])


@pytest.fixture
def project(tmp_path, monkeypatch):
    repo, home = tmp_path / "repo", tmp_path / "team"
    (repo / "usv_core/usv_core").mkdir(parents=True); (repo / "usv_core/tests").mkdir()
    (repo / "usv_core/usv_core/hull.py").write_text("X = 1\n")
    (repo / "usv_core/usv_core/lidar.py").write_text("Y = 1\n")
    (repo / "usv_core/tests/test_hull.py").write_text("def test_ok():\n    assert True\n")
    (repo / "ARCHITECTURE.md").write_text("## Change log\n")
    (repo / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n")
    git(repo, "init", "-q", "-b", team.BASE); git(repo, "add", "."); git(repo, "commit", "-qm", "base")
    git(repo, "config", "user.name", "t"); git(repo, "config", "user.email", "t@t")
    monkeypatch.setattr(team, "REPO", repo); monkeypatch.setattr(team, "TEAM", home)
    real = team.sh                                                           # its default folder is the real repo
    monkeypatch.setattr(team, "sh", lambda *c, cwd=repo, check=True: real(*c, cwd=cwd, check=check))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["team.py", *map(str, args)])
        return team.main()
    run("new", "physics", "Raise the bow")
    order = next((home / "orders").glob("001-*.md"))
    t = order.read_text().replace("(one or two sentences: what changes for whom, and why now)", "Bow.")
    t = t.replace("(something a stranger can measure: a number, a test name, a picture to compare)", "test_ok passes")
    order.write_text(t)
    run("start", 1)
    return run, home, repo, order, home / "trees" / "001"


def change(wt, order, path="usv_core/usv_core/hull.py", text="X = 2\n", log=True, report=True):
    (wt / path).write_text(text)
    if log:
        (wt / "ARCHITECTURE.md").write_text("## Change log\n- 2026-12-19: hull.X is 2.\n")
    if report:
        order.write_text(order.read_text().split("What changed:")[0] + FILLED)
    git(wt, "add", "."); git(wt, "commit", "-qm", "work")


def test_good_order_goes_through(project):
    run, home, repo, order, wt = project
    change(wt, order)
    assert run("merge", 1) == 1                                              # nothing proven yet
    assert run("gate", 1) == 0
    assert run("merge", 1) == 1                                              # a gate alone is not enough
    run("verdict", 1, "PASS", "--by", "usv-verifier", "--mac", "ran it")
    assert run("merge", 1) == 0
    assert (repo / "usv_core/usv_core/hull.py").read_text() == "X = 2\n" and not wt.exists()
    assert team.fields(order)["status"] == "merged"


def test_a_later_commit_voids_the_proof(project):
    run, home, repo, order, wt = project
    change(wt, order); run("gate", 1)
    run("verdict", 1, "PASS", "--by", "v", "--mac", "ran it")
    change(wt, order, text="X = 3\n", log=False)
    assert run("merge", 1) == 1


def test_every_promised_level_needs_evidence(project):
    run, home, repo, order, wt = project
    order.write_text(order.read_text().replace("confirm: mac", "confirm: mac, lab"))
    change(wt, order); run("gate", 1)
    run("verdict", 1, "PASS", "--by", "v", "--mac", "ran it")
    assert run("merge", 1) == 1
    run("verdict", 1, "PASS", "--by", "v", "--mac", "ran it", "--lab", "smoke: train, eval and viewer ran")
    assert run("merge", 1) == 0


@pytest.mark.parametrize("kw, why", [
    (dict(path="usv_core/usv_core/lidar.py"), "belongs to perception"), (dict(log=False), "change log"),
    (dict(report=False), "report is missing"), (dict(text="HOST = '100." + "101.102.103'\n"), "private network"),
    (dict(text="P = '/home/multy" + "-surya/x'\n"), "lab account")])
def test_the_gate_stops(project, kw, why):
    run, home, repo, order, wt = project
    change(wt, order, **kw)
    assert run("gate", 1) == 1
    assert why in " ".join(json.loads((home / "orders/001.json").read_text())["gate"]["problems"])


def test_failing_tests_stop_the_gate(project):
    run, home, repo, order, wt = project
    (wt / "usv_core/tests/test_hull.py").write_text("def test_ok():\n    assert False\n")
    change(wt, order)
    assert run("gate", 1) == 1


def test_a_conflict_is_left_clean(project):
    run, home, repo, order, wt = project
    change(wt, order); run("gate", 1)
    run("verdict", 1, "PASS", "--by", "v", "--mac", "ran it")
    (repo / "usv_core/usv_core/hull.py").write_text("X = 9\n")
    git(repo, "commit", "-qam", "someone else")
    assert run("merge", 1) == 1
    assert not git(repo, "status", "--porcelain") and (repo / "usv_core/usv_core/hull.py").read_text() == "X = 9\n"


def test_skipped_tests_are_said_out_loud(project):
    run, home, repo, order, wt = project
    (wt / "usv_core/tests/test_hull.py").write_text(
        "import pytest\n\ndef test_ok():\n    pass\n\ndef test_gpu():\n    pytest.skip('needs Warp')\n")
    change(wt, order)
    assert run("gate", 1) == 0
    assert "NOT RUN HERE" in json.loads((home / "orders/001.json").read_text())["gate"]["tests"]


def test_a_hanging_test_fails(project, monkeypatch):
    run, home, repo, order, wt = project
    monkeypatch.setattr(team, "TEST_LIMIT_S", 2)
    (wt / "usv_core/tests/test_hull.py").write_text("import time\n\ndef test_ok():\n    time.sleep(30)\n")
    change(wt, order)
    assert run("gate", 1) == 1


def test_tests_run_on_the_test_host(project, monkeypatch):
    """ssh and rsync stood in for by this machine: the lost line and the failing test both have to come through."""
    _, _, repo, order, wt = project
    change(wt, order)
    host = repo.parent / "host"; host.mkdir()
    (host / "bad.sh").write_text("echo checked; exit 1\n")
    calls, real = [], subprocess.run

    def fake(cmd, **kw):
        if cmd[0] == "ssh":
            calls.append(cmd[-1])
            if len(calls) == 3:                                   # the line drops on the first question
                return subprocess.CompletedProcess(cmd, 255, "", "lost")
            return real(["sh", "-c", cmd[-1].replace("setsid nohup ", "")], cwd=host, **kw)
        if cmd[0] == "rsync":
            return real(["cp", "-R", cmd[-2] + ".", str(host / cmd[-1].split(":")[1])], **kw)
        return real(cmd, **kw)

    monkeypatch.setattr(team.subprocess, "run", fake); monkeypatch.setattr(team, "POLL_S", 0.2)
    h = {"host": "h", "dir": "d", "python": "sh ../../bad.sh"}
    assert team.pytest_there(["x"], wt, h) == (False, "checked (on the test host)")
    h["python"] = "echo"
    ok, out = team.pytest_there(["usv_core/tests/test_hull.py"], wt, h)
    assert ok and "tests usv_core/tests/test_hull.py" in out and (host / "d/001/usv_core/usv_core/hull.py").exists()


def test_a_split_file_runs_every_test_and_fails_as_one_file(project, monkeypatch):
    _, _, repo, _, wt = project
    (wt / "usv_core/tests/test_hull.py").write_text("def test_a():\n    pass\n\ndef test_b():\n    assert False, 'b ran'\n\ndef test_c():\n    assert False, 'c ran'\n")
    monkeypatch.setattr(team, "config", lambda: {"split": ["usv_core/tests/test_hull.py"]})
    ok, out = team.pytest_here(["usv_core/tests"], wt)
    assert not ok and "b ran" in out and "c ran" in out and out.endswith("0 of 1 test files pass")


def test_split_files_exist_and_hide_no_tests():
    for f in team.config()["split"]:
        text = (REPO / f).read_text()
        assert "class Test" not in text and text.count("def test_") == len(team.re.findall(r"^def test_\w+", text, team.re.M)), f
