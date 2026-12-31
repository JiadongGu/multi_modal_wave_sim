"""with_boat: today's tasks untouched, another boat in every task, its sensors where the file puts them. No Isaac.

    PYTHONPATH=usv_core:usv_lab python3 -m pytest usv_lab/tests/test_boats.py -q
"""

import copy
import importlib
import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from usv_core import HullGeometry, boatfile
from usv_core.scenario import parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this copy of usv_lab, as in test_asv.py
_spec = importlib.util.spec_from_file_location("test_asv_for_boats", Path(__file__).with_name("test_asv.py"))
_asv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_asv)
isaac = _asv.isaac                                       # stand-ins for Isaac Lab; the tasks package imported fresh

from usv_lab import asv, assets, boats  # noqa: E402

CAT = boatfile.build(boatfile.load("catamaran"))
CAT_FILE = boatfile.load("catamaran").path("model.file")


@pytest.fixture
def tasks(isaac, monkeypatch, tmp_path):
    """{task id: function that makes its settings}"""
    monkeypatch.setattr(assets, "CACHE", tmp_path)
    monkeypatch.delenv("USV_BOAT", raising=False)
    importlib.import_module("usv_lab.tasks")

    def make(entry):
        module, cls = entry.split(":")
        return lambda: getattr(importlib.import_module(module), cls)()

    return {k: make(v) for k, v in isaac.items()}


def differ(a, b, at="cfg"):
    """The settings that are not the same, each with its place."""
    if a is b or a == b:
        return []
    if hasattr(a, "__dict__") and type(a) is type(b) and not callable(a):
        a, b = vars(a), vars(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in {**a, **b} for d in differ(a.get(k, "absent"), b.get(k, "absent"), f"{at}.{k}")]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return [d for i, (p, q) in enumerate(zip(a, b)) for d in differ(p, q, f"{at}[{i}]")]
    return [f"{at}: {a!r} / {b!r}"[:300]]


def test_the_asv_file_changes_nothing_in_any_task(tasks):
    for name, make in tasks.items():
        a, b = make(), boats.with_boat(make(), "asv")
        assert a.boat is None and b.boat == "asv"
        b.boat = None
        assert differ(a, b) == [], name
        assert differ(boats.with_boat(make(), None), a) == []


def test_every_task_takes_the_catamaran(tasks, capsys):
    com = np.array(CAT.hull.com)
    for name, make in tasks.items():
        cfg = boats.with_boat(make(), "catamaran")
        assert cfg.hull is CAT.hull and cfg.thruster == CAT.thruster, name
        assert cfg.scene.boat.spawn.mass_props.mass == pytest.approx(620, rel=1e-3) and cfg.scene.boat.spawn.rigid_props
        assert cfg.scene.boat.init_state.pos == (0.0, 0.0, CAT.hull.com[2])
        for got, sensor in ((cfg.lidar and cfg.lidar.mount, "lidar"), (cfg.scene.imu and cfg.scene.imu.offset.pos, "imu"),
                            (cfg.scene.top_cam and cfg.scene.top_cam.offset.pos, "camera")):
            if got is not None:
                np.testing.assert_allclose(np.array(got) + com, CAT.sensors[sensor], atol=1e-9, err_msg=name)
        a = make()                                                     # what the task has, not the file, says which sensors there are
        assert [a.lidar is None, a.scene.imu is None, a.scene.top_cam is None] == [cfg.lidar is None, cfg.scene.imu is None, cfg.scene.top_cam is None]
    assert "A policy trained on another boat is not promised to work" in capsys.readouterr().out


def test_one_variable_switches_every_task(tasks, monkeypatch):
    monkeypatch.setenv("USV_BOAT", "catamaran")
    cfg = tasks["Usv-Corridor-SS3-v0"]()
    assert cfg.boat == "catamaran" and cfg.hull is CAT.hull and cfg.lidar.mount[2] == pytest.approx(1.86 - 0.55)
    assert boats.with_boat(cfg, "catamaran").boat == "catamaran"
    with pytest.raises(ValueError, match="two boats are asked for: asv here and USV_BOAT=catamaran"):
        boats.with_boat(cfg, "asv")


def test_boat_and_scenario_in_either_order(tasks, capsys):
    from usv_lab.tasks.usv_manager_env_cfg import with_scenario

    s = parse("boat: {camera: training, lidar: yes}\nwind: {speed_ms: 6}")
    first = with_scenario(boats.with_boat(tasks["Usv-Float-v0"](), "catamaran"), s)
    last = boats.with_boat(with_scenario(tasks["Usv-Float-v0"](), s), "catamaran")
    assert differ(first, last) == [] and first.scene.top_cam.width == 128
    np.testing.assert_allclose(np.array(first.scene.top_cam.offset.pos) + CAT.hull.com, CAT.sensors["camera"], atol=1e-9)
    make = lambda: boats.with_boat(tasks["Usv-Float-v0"](), "catamaran")
    with pytest.raises(ValueError, match="the splash is made for the bow of our ASV"):
        with_scenario(make(), parse("wind: {speed_ms: 6}\nspray: {detail: training}"))
    assert with_scenario(make(), parse("boat: {raised_bow: yes}")).hull is CAT.hull and "catamaran keeps its own bow" in capsys.readouterr().out
    with pytest.raises(ValueError, match="the boat asv has the low bow"):
        with_scenario(boats.with_boat(tasks["Usv-Float-v0"](), "asv"), parse("boat: {raised_bow: yes}"))


def own(tmp_path, **changes):
    b = boatfile.load("catamaran")
    values = {**b.values, "model.file": str(b.path("model.file")), **{k.replace("__", "."): v for k, v in changes.items()}}
    path = tmp_path / "mine.yaml"
    path.write_text(boatfile.to_yaml(boatfile.Boat("mine", values)))
    return path


def test_a_boat_without_a_sensor(tasks, tmp_path):
    cfg = boats.with_boat(tasks["Usv-Float-v0"](), own(tmp_path, sensors__camera="none", sensors__lidar="none", sensors__imu="none"))
    assert cfg.scene.top_cam is None and cfg.lidar is None and cfg.scene.imu is None
    with pytest.raises(ValueError, match="this task steers by its lidar, but mine has none"):
        boats.with_boat(tasks["Usv-Corridor-v0"](), tmp_path / "mine.yaml")
    with pytest.raises(ValueError, match="wants a camera, but mine has none"):
        from usv_lab.tasks.usv_manager_env_cfg import with_scenario
        with_scenario(cfg, parse("boat: {camera: training}"))


def test_the_camera_looks_where_the_file_says(tasks, tmp_path):
    cfg = boats.with_boat(tasks["Usv-Float-v0"](), own(tmp_path, sensors__camera_down_deg=20.0, sensors__camera_left_deg=90.0))
    ahead = _asv.turned(cfg.scene.top_cam.offset.rot, (1.0, 0.0, 0.0))
    np.testing.assert_allclose(ahead, (0, math.cos(math.radians(20)), -math.sin(math.radians(20))), atol=1e-9)


def test_force_model_and_realistic_motion_reach_the_task(tasks, tmp_path):
    from usv_core.rom import make_stand_in

    make_stand_in(tmp_path / "net.pt", depth=1, width=8)
    cfg = boats.with_boat(tasks["Usv-Float-v0"](), own(tmp_path, motion__realistic=True, motion__force_model="net.pt"))
    assert cfg.added_mass is not None and cfg.rom.path == str((tmp_path / "net.pt").resolve()) and cfg.rom.mode == "add"


def test_the_drawn_model_floats_where_the_physics_does(tasks):
    """The picture's corners, read back from the USD text, against the model: keel at the draft, about the centre of mass."""
    cfg = boats.with_boat(tasks["Usv-Float-v0"](), "catamaran")
    text = Path(cfg.scene.boat.spawn.usd_path).read_text()
    points = np.array([list(map(float, p.split(","))) for p in re.findall(r"\(([^()]*)\)", re.search(r"points = \[(.*?)\]", text).group(1))])
    low = -CAT.hull.draft - CAT.hull.com[2]
    assert points[:, 2].min() == pytest.approx(low, abs=1e-4) and points[:, 2].max() == pytest.approx(low + 1.91, abs=1e-3)
    assert np.ptp(points[:, 0]) == pytest.approx(5.07, abs=0.01) and points[:, 0].max() + CAT.hull.com[0] + CAT.up[0] == pytest.approx(5.07 / 2, abs=0.01)
    faces = len(re.search(r"faceVertexCounts = \[(.*?)\]", text).group(1).split(","))
    assert faces == len(CAT.model.tri) == text.split("displayColor")[1].split("]")[0].count("(") and "nan" not in text
    assert HullGeometry(cfg.hull).mass == cfg.scene.boat.spawn.mass_props.mass


def test_a_usd_model_is_taken_in_as_it_is(tasks, tmp_path, monkeypatch):
    """With its materials, by reference, turned and moved to where the physics has it; one with physics of its own as a plain mesh."""
    from usv_core import hull_mesh

    read = hull_mesh.read
    for plain in (True, False):                                        # what reading USD would say; the reading is tested in test_hull_mesh.py
        monkeypatch.setattr(hull_mesh, "read", lambda p: (read(boatfile.load("catamaran").path("model.file"))[0], {"unit": 1.0, "plain": plain}))
        (tmp_path / f"m{plain}.usda").write_text("#usda 1.0")
        cfg = boats.with_boat(tasks["Usv-Float-v0"](), own(tmp_path, model__file=str(tmp_path / f"m{plain}.usda")))
        text = Path(cfg.scene.boat.spawn.usd_path).read_text()
        assert (f"references = @{(tmp_path / f'm{plain}.usda').resolve()}@" in text) == plain == ("def Mesh" not in text)
        if plain:
            rows = np.array([list(map(float, r.split(","))) for r in re.findall(r"\(([^()]*)\)", text.split("transform = (")[1].split("\n")[0])])
            moved = np.c_[read(CAT_FILE)[0].reshape(-1, 3), np.ones(3 * len(CAT.model.tri))] @ rows
            np.testing.assert_allclose(moved[:, :3], CAT.model.tri.reshape(-1, 3) - np.array(CAT.up) - CAT.hull.com, atol=1e-6)


def test_a_policy_from_another_boat_is_named(tasks, tmp_path):
    cfg = tasks["Usv-Float-v0"]()
    (tmp_path / "params").mkdir()
    env = tmp_path / "params" / "env.yaml"
    env.write_text("hull:\n  boat: x\nseed: 3\n")                      # as older runs: no such line at the left edge
    assert boats.policy_note(cfg, tmp_path) is None and boats.policy_note(cfg, tmp_path / "no") is None
    boats.with_boat(cfg, "catamaran")
    assert "trained on asv and now drives catamaran: it is not promised to work" in boats.policy_note(cfg, tmp_path)
    env.write_text("boat: catamaran\n")
    assert boats.policy_note(cfg, tmp_path) is None
    assert "trained on catamaran and now drives asv" in boats.policy_note(tasks["Usv-Float-v0"](), tmp_path)


def test_our_boat_stays_as_the_two_files_say():
    made = boatfile.build(boatfile.load("asv"))
    assert made.hull.com == asv.COM and boatfile.ASV_BOW == asv.BOW and copy.copy(made.hull).length == asv.L
    for k in ("camera", "lidar", "imu"):
        assert made.sensors[k] == asv.SENSORS[k][0]
    b = boatfile.load("asv")
    assert (b["sensors.camera_down_deg"], b["sensors.camera_left_deg"]) == asv.SENSORS["camera"][1:]
