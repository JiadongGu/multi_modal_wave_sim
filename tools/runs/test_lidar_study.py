"""tools/runs/lidar_study.py: names, run lookup, lidar height from env.yaml, the pick; and the L10/L14 task registry."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lidar_study as ls  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TASKS = REPO / "usv_lab" / "usv_lab" / "tasks"


def test_names():
    assert ls.task("calm", 0.6) == "Usv-Corridor-v0"
    assert ls.task("ss3", 0.6) == "Usv-Corridor-SS3-v0"
    assert ls.task("ss3", 1.0) == "Usv-Corridor-SS3-L10-v0"
    assert ls.task("waves", 1.4) == "Usv-Corridor-Waves-L14-v0"
    assert ls.experiment("calm", 0.6) == "usv_corridor"
    assert ls.experiment("ss4", 1.4) == "usv_corridor_ss4_l14"
    assert ls.experiment("waves", 1.0) == "usv_corridor_waves_l10"


def test_every_study_task_is_registered_with_its_own_log_folder():
    reg = (TASKS / "__init__.py").read_text()
    cfg = (TASKS / "corridor_cfg.py").read_text()
    for sea in ls.SEAS:
        for h in ls.HEIGHTS:
            if not ls.HEIGHTS[h]:
                continue                                  # 0.6 m: the plain tasks
            suffix = ls.HEIGHTS[h]
            cls = {"calm": "", "ss3": "SS3", "ss4": "SS4", "waves": "Waves"}[sea] + suffix
            head = f"class Corridor{cls}EnvCfg("
            assert head in cfg, cls
            body = cfg.split(head, 1)[1].split("@configclass", 1)[0]
            # 1.4 m may be left to the boat's own sensor table (_lidar_at() without a number)
            assert f"_lidar_at({h})" in body or (h == 1.4 and "_lidar_at()" in body), cls
            y = TASKS / "agents" / f"skrl_corridor_{'' if sea == 'calm' else sea + '_'}{suffix.lower()}_ppo.yaml"
            assert y.exists(), y
            assert f'directory: "{ls.experiment(sea, h)}"' in y.read_text()
    assert 'for _h in ("L10", "L14")' in reg


ENV_YAML = """seed: 1
lidar:
  channels: 1
  vertical_fov: !!python/tuple
  - 0.0
  - 0.0
  horizontal_res: 9.0
  max_range: 60.0
  mount: !!python/tuple
  - 0.0
  - 0.0
  - {z}
  level: true
"""


def _run(root, exp, name, seed, z, final=True):
    d = root / exp / f"{name}_ppo_torch"
    (d / "params").mkdir(parents=True)
    (d / "params" / "agent.yaml").write_text(f"seed: {seed}\nmodels:\n  separate: true\n")
    (d / "params" / "env.yaml").write_text(ENV_YAML.format(z=z))
    (d / "checkpoints").mkdir()
    if final:
        (d / "checkpoints" / ls.FINAL).write_text("")
    return d


def test_find_run_by_seed_and_time(tmp_path):
    old = _run(tmp_path, "usv_corridor_ss3_l10", "2026-12-10_03-00-00", 1, 1.1)
    s1 = _run(tmp_path, "usv_corridor_ss3_l10", "2026-12-11_21-00-00", 1, 1.1)
    s2 = _run(tmp_path, "usv_corridor_ss3_l10", "2026-12-11_21-01-00", 2, 1.1)
    unfinished = _run(tmp_path, "usv_corridor_ss3_l10", "2026-12-11_22-00-00", 1, 1.1, final=False)
    since = "2026-12-11_20-00-00"
    assert ls.find_run("ss3", 1.0, 1, since, tmp_path) == s1
    assert ls.find_run("ss3", 1.0, 2, since, tmp_path) == s2
    assert ls.find_run("ss3", 1.0, 1, since, tmp_path, need=None) == unfinished
    assert ls.find_run("ss3", 1.0, 3, since, tmp_path) is None
    assert ls.run_lidar_z(old) == 1.1


def test_eval_jobs_cover_every_sea_and_report_missing(tmp_path):
    _run(tmp_path, "usv_corridor_ss3", "2026-12-11_21-00-00", 1, 0.7)
    jobs, missing = ls.eval_jobs([("ss3", 0.6, 1), ("ss3", 1.4, 1)], "2026-12-11_20-00-00", tmp_path)
    assert len(jobs) == 5 and missing == ["Usv-Corridor-SS3-L14-v0 seed 1"]
    tags = [j["args"][j["args"].index("--tag") + 1] for j in jobs]
    assert tags[0] == "lh-ss3-h06-s1_sea0" and tags[-1] == "lh-ss3-h06-s1_sea5w"
    a = jobs[1]["args"]
    assert "--wind" in a and a[a.index("--sea_state") + 1] == "2"
    assert "--wind" not in jobs[0]["args"]


def test_pick_needs_complete_rows_and_takes_best_mean():
    res = {}
    for h, base in ((0.6, 30.0), (1.0, 45.0), (1.4, 40.0)):
        for s in ls.SEEDS1:
            for c, _, _ in ls.TESTS:
                res[("ss3", h, s, c)] = {"success_pct": base + s}
    best, scores = ls.pick(res)
    assert best == 1.0 and abs(scores[1.0] - 46.5) < 1e-9
    del res[("ss3", 1.0, 2, "sea5w")]                      # one missing test: no pick at all (12 Dec)
    best, scores = ls.pick(res)
    assert best is None and 1.0 not in scores and set(scores) == {0.6, 1.4}


def test_results_parse_tags(tmp_path):
    (tmp_path / "result_a.json").write_text(json.dumps({"tag": "lh-ss3-h10-s2_sea4w", "success_pct": 12.5}))
    (tmp_path / "result_b.json").write_text(json.dumps({"tag": "c3 something", "success_pct": 1.0}))
    r = ls.results(str(tmp_path))
    assert list(r) == [("ss3", 1.0, 2, "sea4w")]


def test_queues_are_valid_runq_jobs():
    for jobs in ([ls.train_job(*r) for r in ls.round1()], [ls.train_job(*r) for r in ls.round2(1.0)]):
        for j in jobs:
            assert j["script"] == "isaaclab:train" and j["kind"] == "train"
            assert re.match(r"Usv-Corridor-", j["task"]) and j["args"][j["args"].index("--task") + 1] == j["task"]
    assert len(ls.round1()) == 6 and {h for _, h, _ in ls.round1()} == set(ls.HEIGHTS)


def test_round2_seed_and_seas():
    assert ls.round2(1.4) == [("calm", 1.4, 1), ("ss4", 1.4, 1), ("waves", 1.4, 1)]
    assert ls.round2(1.4, 2, ("waves", "calm")) == [("waves", 1.4, 2), ("calm", 1.4, 2)]
