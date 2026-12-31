"""Scenarios at the boat and in the task settings: the areas the wind pushes on are those of the drawn boat, and with_scenario sets what the file
says. No Isaac.

    PYTHONPATH=usv_core:usv_lab python3 -m pytest usv_lab/tests/test_scenario_boat.py -q
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from usv_core.scenario import load, parse, usv_bow
from usv_core.windage import WindageCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this copy of usv_lab, as in test_asv.py
from usv_lab import asv_mesh  # noqa: E402

_spec = importlib.util.spec_from_file_location("test_asv_for_scenarios", Path(__file__).with_name("test_asv.py"))
_asv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_asv)
isaac = _asv.isaac                                       # stand-ins for Isaac Lab; the tasks package imported fresh


def shadow(axis, h=0.01):
    """(x or y, z) of every cm^2 of the drawn boat's outline above the still water, seen along the other axis."""
    tri = np.concatenate([v[f] for _, _, v, f, _ in asv_mesh.build(True).list])
    p, grid = (np.stack([tri[..., axis], tri[..., 2]], -1) + (3.5, 1.0)) / h, np.zeros((700, 500), bool)
    for t in p:
        lo, hi = np.floor(t.min(0)).astype(int), np.ceil(t.max(0)).astype(int) + 1
        x, y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5, indexing="ij")
        a, b = t[1] - t[0], t[2] - t[0]
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) > 1e-9:
            u, w = ((x - t[0, 0]) * b[1] - (y - t[0, 1]) * b[0]) / det, (a[0] * (y - t[0, 1]) - a[1] * (x - t[0, 0])) / det
            grid[lo[0]:hi[0], lo[1]:hi[1]] |= (u >= 0) & (w >= 0) & (u + w <= 1)
    i, j = grid.nonzero()
    q = np.stack([i + 0.5, j + 0.5], -1) * h - (3.5, 1.0)
    return q[q[:, 1] > 0]


def test_the_wind_pushes_on_the_boat_that_is_drawn():
    c, side, front = WindageCfg(), shadow(0), shadow(1)
    assert len(side) * 1e-4 == pytest.approx(c.side_area, rel=0.02) and len(front) * 1e-4 == pytest.approx(c.front_area, rel=0.02)
    np.testing.assert_allclose(side.mean(0), (c.side_ahead, c.side_height), atol=0.015)
    assert front.mean(0)[1] == pytest.approx(c.front_height, abs=0.015)
    assert np.ptp(side[:, 0]) == pytest.approx(c.length, abs=0.03)


@pytest.fixture
def task(isaac, monkeypatch):
    """(settings of a task, with_scenario) with the tasks imported for this bow."""
    def make(name, bow="low"):
        monkeypatch.setenv("USV_BOW", bow)
        importlib.import_module("usv_lab.tasks")
        cfg = isaac[name]
        if isinstance(cfg, str):
            module, cls = cfg.split(":")
            cfg = getattr(importlib.import_module(module), cls)
        return cfg(), importlib.import_module("usv_lab.tasks.usv_manager_env_cfg").with_scenario
    return make


def test_a_task_without_a_scenario_has_none(task):
    cfg, _ = task("Usv-Corridor-SS3-v0")
    assert cfg.scenario is None and cfg.reset_yaw != (0.0, 0.0)


def test_with_scenario_sets_what_the_file_says(task):
    s = load("coastal_breeze")
    cfg, with_scenario = task("Usv-Float-v0", usv_bow(s))
    cfg.scene.num_envs = 4
    with_scenario(cfg, s)
    assert cfg.scenario is s and cfg.hull.bow_freeboard == 0.97 and cfg.scene.top_cam.width == 1280
    assert (cfg.episode_length_s, cfg.seed, cfg.sea_seed, cfg.reset_yaw) == (60.0, 11, 11, (0.0, 0.0))
    cfg.scene.num_envs = 512
    with pytest.raises(ValueError, match="at most 16 boats, not 512"):
        with_scenario(cfg, s)
    assert with_scenario(cfg, s, camera=False).scene.top_cam is None


def test_rain_without_a_camera_is_said(task, capsys):
    cfg, with_scenario = task("Usv-Float-v0")
    s = parse("air: {rain_mm_h: 5}\nsky: {clouds_share: 1}\nboat: {camera: training}")
    with_scenario(cfg, s, camera=False)
    assert "no camera, so nothing will show the rain" in capsys.readouterr().out
    with_scenario(cfg, s)
    assert "the camera shows it. The lidar does not" in capsys.readouterr().out
    with_scenario(cfg, parse("wind: {speed_ms: 5}"))
    assert capsys.readouterr().out == ""


def test_sensors_follow_the_file(task):
    cfg, with_scenario = task("Usv-HoldCourse-v0")
    assert cfg.lidar is None
    with_scenario(cfg, parse("boat: {lidar: yes, camera: training, wind_sensor: yes}"))
    assert cfg.lidar.mount[2] == pytest.approx(1.5) and cfg.scene.top_cam.width == 128
    assert list(vars(cfg.observations.policy))[-1] == "wind"
    with_scenario(cfg, parse("boat: {lidar: no}"))
    assert cfg.lidar is None and cfg.scene.top_cam is None


def test_what_cannot_be_is_refused(task):
    cfg, with_scenario = task("Usv-Corridor-Waves-v0")
    with pytest.raises(ValueError, match="USV_BOW=raised"):
        with_scenario(cfg, parse("boat: {raised_bow: yes}"))
    with pytest.raises(ValueError, match="steers by its lidar"):
        with_scenario(cfg, parse("boat: {lidar: no}"))
    height = cfg.lidar.mount
    with_scenario(cfg, parse("wind: {speed_ms: 5}"))
    assert cfg.lidar.mount == height and cfg.curriculum.sea is None and cfg.curriculum.corridor is not None
