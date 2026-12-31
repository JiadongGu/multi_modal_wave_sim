"""Our standard boat: what is drawn, what the physics floats on, what stops spray and where the sensors are all agree. No Isaac.

    PYTHONPATH=usv_core python3 -m pytest usv_lab/tests/test_asv.py
"""

import copy
import importlib
import math
import re
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from usv_core import BodyState, HullCfg, HullGeometry
from usv_core.interference import SprayCfg, SprayCloud, outline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))         # this copy of usv_lab, not the folder of that name or an installed one
from usv_lab import asv, asv_mesh  # noqa: E402

TOLERANCE = 0.03                                                    # [m] the most that drawn and simulated shape may differ
SHELL = {"bottom", "side", "side_upper", "stem_low", "stem", "moulding", "strake", "bow_fender", "deck"}
STATIONS = np.r_[np.linspace(-3.06, 3.04, 62), -2.562, 2.9]
ASV = asv.AsvHull(com=asv.COM, bow_freeboard=asv.BOW)


@pytest.fixture(scope="module", params=["light", "full"])
def parts(request):
    return [(name.removesuffix("_r"), v, f) for name, _, v, f, _ in asv_mesh.build(request.param == "full").list]


def triangles(parts, names=None):
    return np.concatenate([v[f] for name, v, f in parts if names is None or name in names])


def crossings(tri, origins, axis):
    """Where lines along `axis` through `origins` [K, 3] pass through triangles [M, 3, 3]: a list of K arrays of coordinates."""
    i, j = [k for k in range(3) if k != axis]
    out = []
    for o in origins:
        near = tri[((tri[..., i].min(1) <= o[i]) & (tri[..., i].max(1) >= o[i])
                    & (tri[..., j].min(1) <= o[j]) & (tri[..., j].max(1) >= o[j]))]
        a, u, w = near[:, 0], near[:, 1] - near[:, 0], near[:, 2] - near[:, 0]
        det = u[:, i] * w[:, j] - u[:, j] * w[:, i]
        ok = np.abs(det) > 1e-12
        a, u, w, det = a[ok], u[ok], w[ok], det[ok]
        p, q = o[i] - a[:, i], o[j] - a[:, j]
        s, t = (p * w[:, j] - q * w[:, i]) / det, (u[:, i] * q - u[:, j] * p) / det
        hit = (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        out.append((a[:, axis] + s * u[:, axis] + t * w[:, axis])[hit])
    return out


def side_errors(tri, breadth, heights):
    """[(x, z, error)]: half breadth of the drawn shell less `breadth(x, z)`, measured square to the side, at every station."""
    eps, rows = 0.01, []
    for x in STATIONS:
        here = tri[(tri[..., 0].min(1) <= x + 1e-5) & (tri[..., 0].max(1) >= x + 1e-5)]
        for z in heights(x):
            ys = crossings(here, [(x + 1e-5, 0.0, z + 1e-5)], 1)[0]
            want = breadth(x, z)
            got = np.abs(ys).max() if len(ys) else 0.0
            slope = (breadth(min(x + eps, 3.05), z) - breadth(max(x - eps, -3.05), z)) / (min(x + eps, 3.05) - max(x - eps, -3.05))
            rows.append((x, z, (got - want) / math.hypot(1.0, slope)))
    return np.array(rows)


def solid(x, z):
    """What stops spray, as SprayCloud asks for it."""
    return max(float(outline(ASV, torch.tensor([x], dtype=torch.float64), torch.tensor([z], dtype=torch.float64))[0]), 0.0)


def test_the_drawn_hull_is_the_hull_of_the_physics_up_to_its_deck_line(parts):
    """Below the sheer, against HullCfg's own formulas."""
    hull = HullCfg(com=asv.COM, bow_freeboard=asv.BOW)
    breadth = lambda x, z: hull.breadth(x) / 2 * (1 - (min(z, 0.0) / hull.draft) ** 2)
    line = lambda x: hull.freeboard + float(hull.bow_rise(x))
    inside = STATIONS[np.abs(STATIONS) < 3.05]
    rows = side_errors(triangles(parts, SHELL), breadth, lambda x: np.r_[np.arange(-0.58, line(x) - 0.01, 0.02), line(x) - 0.01]
                       if x in inside else [])
    assert len(rows) > 3000 and np.abs(rows[:, 2]).max() < TOLERANCE, rows[np.abs(rows[:, 2]).argmax()]
    assert max(v[:, 2].max() for n, v, f in parts if n == "bottom") < 0.1                              # antifouling: under water only


def test_what_stops_spray_is_the_boat_as_drawn(parts):
    """Hull, after deck and its underside: along the boat and at several heights, light and full mesh. The narrower hull of
    HullCfg must fail here (the drawn after deck would let spray through)."""
    shell = triangles(parts, SHELL)
    top = lambda x: float(asv.edge(x)[1])
    heights = lambda x: np.r_[np.arange(-0.58, float(asv.sheer(x)) - 0.005, 0.02), np.linspace(float(asv.edge(x)[0]) + 0.012, top(x) - 0.012, 4)]
    rows = side_errors(shell, solid, heights)
    assert len(rows) > 3000 and np.abs(rows[:, 2]).max() < TOLERANCE, rows[np.abs(rows[:, 2]).argmax()]
    old = HullCfg(com=asv.COM, bow_freeboard=asv.BOW)
    plain = lambda x, z: max(float(outline(old, torch.tensor([x]), torch.tensor([z]))[0]), 0.0)
    assert side_errors(shell, plain, heights)[:, 2].max() > 0.5


def test_spray_lands_on_the_deck_that_is_drawn(parts):
    tri, worst = triangles(parts, {"deck", "moulding"}), 0.0
    for x in np.linspace(-3.0, 2.9, 40):
        for y in np.linspace(-0.93, 0.93, 9) * float(asv.width(x)):
            drawn = max(crossings(tri, [(x + 1e-5, y + 1e-5, 0.0)], 2)[0])
            deck = float(outline(ASV, torch.tensor([x], dtype=torch.float64), torch.tensor([0.0], dtype=torch.float64))[1])
            worst = max(worst, abs(drawn - deck))
    assert worst < TOLERANCE


def test_spray_does_not_show_inside_the_after_deck():
    """A puff beside the stern whose balls reach under and into the overhang: turned out of the drawn boat, on both sides."""
    places = torch.tensor([[-2.2, 1.05, 0.50], [-2.6, -0.98, 0.52], [-2.9, 0.95, 0.51], [-0.3, 1.5, 0.45]])
    clear = {}
    for hull in (ASV, HullCfg(com=asv.COM, bow_freeboard=asv.BOW)):
        cloud = SprayCloud(hull, 1, SprayCfg(puffs=96), seed=1)
        cloud.boat[0][:], cloud.boat[1][:] = 0.0, torch.eye(3, dtype=torch.float64)
        cloud.pos[0, : len(places)] = places - torch.tensor(asv.COM)
        cloud.radius[0, : len(places)], cloud.mass[0, : len(places)], cloud.drop[0, : len(places)] = 0.25, 0.1, 5e-4
        b = cloud.balls()
        q = b.pos[0, : len(places)].reshape(-1, 3) + torch.tensor(asv.COM)
        half, deck = ASV.outline(q[:, 0], q[:, 2])
        clear[type(hull)] = float(torch.minimum(half - q[:, 1].abs(), deck - q[:, 2]).max())             # > 0: a ball's middle inside
    assert clear[asv.AsvHull] <= 1e-6 < 0.05 < clear[HullCfg]


def test_the_physics_cannot_tell_the_two_hulls_apart():
    for bow in (None, asv.BOW):
        kw = dict(columns=(8, 4), com=asv.COM, bow_freeboard=bow)
        a, b = HullGeometry(asv.AsvHull(**kw)), HullGeometry(HullCfg(**kw))
        assert a.mass == b.mass and a.inertia() == b.inertia()
        same = [k for k, v in vars(b).items() if torch.is_tensor(v)]
        assert len(same) >= 3 and all(torch.equal(getattr(a, k), getattr(b, k)) for k in same)
    assert isinstance(replace(ASV, bow_freeboard=None), asv.AsvHull)
    assert (asv.L, asv.B, asv.T, asv.F) == (ASV.length, ASV.beam, ASV.draft, ASV.freeboard)


# ---- sensors: the tasks' own settings, read with stand-ins for Isaac


class _Settings:
    """Stands for any Isaac Lab class: takes the settings its class names and those it is given, as Isaac Lab's configclass does."""

    def __init__(self, *args, **kw):
        for c in reversed(type(self).__mro__):
            for k, v in vars(c).items():
                if not k.startswith("__") and not isinstance(v, (types.FunctionType, type, property, classmethod, staticmethod)):
                    setattr(self, k, copy.deepcopy(v))
        self.__dict__.update(kw)
        self.__post_init__()

    def __post_init__(self):
        pass


class _Module(types.ModuleType):
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        made = type(name, (_Settings,), {"OffsetCfg": _Settings, "InitialStateCfg": _Settings})
        setattr(self, name, made)
        return made


def _configclass(c):
    if not issubclass(c, _Settings):
        c.__init__ = _Settings.__init__
        c.__post_init__ = c.__dict__.get("__post_init__", _Settings.__post_init__)
    return c


@pytest.fixture
def isaac(monkeypatch):
    """Stand-ins for Isaac Lab and gymnasium; the tasks package imported fresh. -> {task id: its settings class}, filled by its import."""
    for name in ("isaaclab", "isaaclab.sim", "isaaclab.assets", "isaaclab.envs", "isaaclab.managers", "isaaclab.scene",
                 "isaaclab.sensors", "isaaclab.utils", "isaaclab.utils.math", "isaaclab.visualizers", "isaaclab_physx",
                 "isaaclab_physx.physics", "isaaclab_physx.sim", "isaaclab_physx.sim.schemas"):
        monkeypatch.setitem(sys.modules, name, _Module(name))
    monkeypatch.setattr(sys.modules["isaaclab"], "sim", sys.modules["isaaclab.sim"], raising=False)
    monkeypatch.setattr(sys.modules["isaaclab.utils"], "configclass", _configclass, raising=False)
    monkeypatch.setattr(asv, "asv_usd", lambda full=False: f"asv {full}")
    registered = {}
    gym = types.ModuleType("gymnasium")
    gym.register = lambda id, kwargs, **_: registered.setdefault(id, kwargs["env_cfg_entry_point"])
    monkeypatch.setitem(sys.modules, "gymnasium", gym)
    for k in ("USV_HULL_VISUAL", "USV_BOW", "USV_BOAT"):
        monkeypatch.delenv(k, raising=False)
    ours = lambda: [m for m in sys.modules if m.startswith(("usv_lab.tasks", "usv_lab.mdp"))]
    for name in ours():
        monkeypatch.delitem(sys.modules, name)
    yield registered
    for name in ours():
        del sys.modules[name]


@pytest.fixture
def settings(isaac, monkeypatch):
    """usv_env_cfg.py as a function of the environment's switches."""

    def load(**switches):
        for k, v in switches.items():
            monkeypatch.setenv(k, v)
        sys.modules.pop("usv_lab.tasks.usv_env_cfg", None)
        module = importlib.import_module("usv_lab.tasks.usv_env_cfg")
        for k in switches:
            monkeypatch.delenv(k)
        return module

    return load


def turned(q, v):
    """v turned by the quaternion (x, y, z, w)."""
    u, w = np.array(q[:3]), q[3]
    return np.array(v) + 2 * np.cross(u, np.cross(u, v) + w * np.array(v))


def test_sensors_are_drawn_where_the_table_says(settings, parts):
    """The lens and the lidar's window at SENSORS, looking the way the mounted camera looks."""
    cfg, com = settings(), np.array(asv.COM)
    glasses = [v for n, v, _ in parts if n == "camera_glass"]
    for name in ("camera", "aft_camera"):
        mount = cfg.boat_camera(name, video=name == "aft_camera").offset
        at, ahead = np.array(mount.pos) + com, turned(mount.rot, (1.0, 0.0, 0.0))
        np.testing.assert_allclose(at, asv.SENSORS[name][0], atol=1e-9)
        glass = min(glasses, key=lambda v: np.linalg.norm(v.mean(0) - at))
        assert np.linalg.norm(at - glass.mean(0)) < 0.02 and ((glass - at) @ ahead).max() < 0          # nothing of it in its own picture
        flat = np.linalg.svd(glass - glass.mean(0))[2][2]                                              # square to the glass
        assert abs(flat @ ahead) > math.cos(math.radians(1.0)), name
    window = next(v for n, v, _ in parts if n == "lidar_window")
    np.testing.assert_allclose((window.min(0) + window.max(0)) / 2, asv.SENSORS["lidar"][0], atol=0.005)


def test_every_task_has_its_sensors_where_they_are_drawn(isaac):
    """Every registered task, its settings made as Isaac makes them: lidar, cameras and IMU at SENSORS or absent. Only the lidars
    on the list of old heights may stand elsewhere, exactly where the list says, and the list names no task that has moved on."""
    importlib.import_module("usv_lab.tasks")
    assert len(isaac) >= 29 and set(asv.OLD_LIDAR_HEIGHTS) <= set(isaac)
    drawn, with_lidar, wrong = asv.SENSORS["lidar"][0], 0, []
    assert asv.in_body(drawn) == (0.0, 0.0, 1.5)                    # the decided place: 1.4 m above the water, as the tasks always had it
    for task, entry in isaac.items():
        module, name = entry.split(":")
        cfg = getattr(importlib.import_module(module), name)()
        if cfg.lidar is not None:
            with_lidar += 1
            want = (*drawn[:2], asv.OLD_LIDAR_HEIGHTS.get(task, drawn[2]))
            if not np.allclose(np.array(cfg.lidar.mount) + asv.COM, want, atol=1e-9):
                wrong.append((task, "lidar", cfg.lidar.mount))
        for sensor, place in (("top_cam", "camera"), ("aft_cam", "aft_camera"), ("imu", "imu")):
            mount = getattr(cfg.scene, sensor)
            if mount is not None and not np.allclose(np.array(mount.offset.pos) + asv.COM, asv.SENSORS[place][0], atol=1e-9):
                wrong.append((task, sensor, mount.offset.pos))
        if task in asv.OLD_LIDAR_HEIGHTS and (cfg.lidar is None or asv.OLD_LIDAR_HEIGHTS[task] == drawn[2]):
            wrong.append((task, "is on the list of old lidar heights for nothing"))
    assert wrong == [] and with_lidar >= 17


def test_switches(settings):
    cfg = settings()
    assert isinstance(cfg.HULL, asv.AsvHull) and cfg.UsvSceneCfg.boat.spawn.usd_path == "asv False" and cfg.UsvSceneCfg.aft_cam is None
    assert not hasattr(cfg.UsvSceneCfg.boat.spawn, "visual_material")                                  # keeps its own colours
    assert "wigley" in cfg.TANKER_BODY.spawn.usd_path and type(cfg.TANKER) is HullCfg
    assert settings(USV_HULL_VISUAL="asv_full").UsvSceneCfg.boat.spawn.usd_path == "asv True"
    for visual in ("wigley", "box"):
        assert type(settings(USV_HULL_VISUAL=visual).HULL) is HullCfg
    assert cfg.HULL.bow_freeboard is None                                                              # as the trained policies know it
    assert settings(USV_BOW="low").HULL.bow_freeboard is None and settings(USV_BOW="raised").HULL.bow_freeboard == asv.BOW


def test_no_level_lidar_beam_meets_the_boat(parts):
    """40 beams as the corridor's, the first straight ahead: the camera is above them, the arch's legs between two."""
    tri, o = triangles(parts), np.array(asv.SENSORS["lidar"][0])
    hit = []
    for k in range(40):
        a = 2 * math.pi * k / 40
        turn = np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        if (crossings((tri - o) @ turn.T, [(0.0, 1e-6, 1e-6)], 0)[0] > 0.08).any():                     # 8 cm: its own window
            hit.append(k)
    assert hit == []


def test_usd_text(tmp_path, monkeypatch):
    from usv_lab import assets

    monkeypatch.setattr(assets, "CACHE", tmp_path)
    path = Path(asv.asv_usd())
    text = path.read_text()
    assert 'defaultPrim = "Asv"' in text and text.count("def Mesh") == text.count("def Material") == 1
    assert text.count("def Mesh") * len(asv_mesh.MATERIALS) == asv_mesh.usda(True).count("def Mesh")
    assert "nan" not in text and path.stat().st_size < 3e6
    stamp = path.stat().st_mtime_ns
    assert asv.asv_usd() == str(path) and path.stat().st_mtime_ns == stamp
    for counts, index, points in zip(re.findall(r"faceVertexCounts = \[(.*?)\]", text), re.findall(r"faceVertexIndices = \[(.*?)\]", text),
                                     re.findall(r"points = \[(.*?)\]", text)):
        assert max(map(int, index.split(","))) < points.count("(") and len(index.split(",")) == 3 * len(counts.split(","))


def test_a_puff_against_the_stern_quarter_is_stopped():
    """One second of a cloud beside a still boat: nothing ends inside the outline."""
    from usv_core import FlatWater

    cloud = SprayCloud(ASV, 1, SprayCfg(puffs=96), seed=2)
    still = BodyState(pos=torch.tensor([[0.0, 0.0, -0.1]]), quat=torch.tensor([[0.0, 0.0, 0.0, 1.0]]), lin_vel=torch.zeros(1, 3), ang_vel=torch.zeros(1, 3))
    cloud.step(still, FlatWater(1), 0.0, 1 / 30)
    n = 40
    cloud.pos[0, :n] = torch.stack([torch.linspace(-3.0, 0.0, n), torch.full((n,), 1.7), torch.linspace(0.3, 0.6, n)], -1)
    cloud.vel[0, :n] = torch.tensor([0.0, -6.0, 1.0])
    cloud._from[0, :n] = cloud.pos[0, :n]
    cloud.radius[0, :n], cloud.mass[0, :n], cloud.drop[0, :n], cloud.age[0, :n] = 0.1, 0.05, 2e-3, 0.2
    for k in range(1, 20):
        cloud.step(still, FlatWater(1), k / 30, 1 / 30)
        q = cloud.pos[0][cloud.mass[0] > 0]
        half, deck = ASV.outline(q[:, 0], q[:, 2])
        assert (torch.minimum(half - q[:, 1].abs(), deck - q[:, 2]) <= 1e-3).all()
