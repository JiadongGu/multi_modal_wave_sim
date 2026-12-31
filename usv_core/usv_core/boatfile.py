"""One short file says what boat it is; everything in the simulator that depends on the boat follows from it.

    b = load("catamaran")                 # boats/catamaran.yaml, or a path to a file of your own
    made = build(b)                       # its hull, drag, propellers and sensor places, ready for the physics and the tasks
    print(check(b))                       # does it float, how deep, how level, what to trust

TABLE is the only place that knows the settings: the comments in the files, the table in docs/BOATS.md and the checks come from it. As in
scenario.py, a PLANNED row is refused as soon as a file uses it.

Places in a boat file are [ahead, left, up] in metres: ahead of the middle of the hull's length, left of the middle of its breadth, over its
lowest point. They can be measured on the boat with a tape. The still water line is worked out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import torch

from .added_mass import AddedMass, AddedMassCfg, without_heave_pitch
from .conventions import BodyState
from .damping import DampingCfg, HydroDamping, derived_coefficients
from .hull import ColumnBuoyancy, HullCfg, HullGeometry
from .hull_mesh import UNITS, Floating, Model, ModelError, float_hull
from .model import Composite, ModelContext
from .propulsion import ThrusterCfg, TwinThruster
from .rom import RomCfg, TorchModel
from .scenario import PLANNED, Row, _nearest, _num, _quoted
from .traffic import quat_from_euler
from .windage import WindageCfg

FOLDER = Path(__file__).resolve().parents[2] / "boats"
AXES = ("x", "-x", "y", "-y", "z", "-z")
ASV = HullCfg(com=(0.0, 0.0, -0.1))                 # the hull of `file: built_in`, as in usv_lab/asv.py (a test compares them)
ASV_BOW = 0.97
ASV_SHARE = ASV.freeboard / (ASV.draft + ASV.freeboard)

GROUPS = {
    "model": "the 3D model, and how it stands in its file",
    "weight": "",
    "propellers": "",
    "sensors": "places: [ahead of the middle of the hull, left of the middle, over its lowest point], in metres",
    "motion": "how it moves; left alone, rules of thumb",
}
TABLE = {r.name: r for r in [
    Row("model.file", None, "OBJ, STL or USD, beside this file; built_in: our standard ASV", "hull, picture, wind", words=("built_in",)),
    Row("model.unit", "m", "m, cm, mm, inch or foot", "hull, picture, wind", words=tuple(UNITS)),
    Row("model.ahead", "x", "axis of the model that points ahead: x, -x, y, -y, z or -z", "hull, picture, wind", words=AXES),
    Row("model.up", "z", "axis of the model that points up", "hull, picture, wind", words=AXES),
    Row("model.floats_on", "same", "another, simple model of the hull alone; same: the one above", "hull", words=("same",),
        more="For a drawn model with holes, or with parts that hang deep under the hull. Same unit, axes and zero as the first."),
    Row("weight.mass_kg", None, "ready to go, everything aboard", "draft, motion", "kg", 1.0, 5e6,
        more="How deep the boat floats is worked out from it."),
    Row("weight.centre", "from_model", "its middle [ahead, left, up]; from_model: that of the volume", "trim, motion", "m",
        words=("from_model",), more="A guess that is often too high: engines and batteries lie low."),
    Row("weight.turning", "rule", "radii of gyration [roll, pitch, yaw]; rule: 0.35 beam, 0.25 length", "motion", "m", words=("rule",),
        more="Weight far from the middle makes them larger and the boat slower to roll and turn."),
    Row("propellers.at", "rule", "a place for each; rule: two, as our ASV has them", "push", "m", words=("rule",),
        more="The rule: 0.42 of the length behind the middle, 0.22 of the beam to each side, 0.55 of the draft deep."),
    Row("propellers.push_n", 1000.0, "most that one of them can push", "push", "N", 0.0, 1e6),
    Row("propellers.swivel_deg", 35.0, "how far they turn to steer; 0: fixed, it steers by unequal push", "push", "degrees", 0.0, 60.0),
    Row("propellers.rudder", False, "a rudder behind them", "push", state=PLANNED,
        more="Steer with propellers that swivel, or with two fixed ones."),
    Row("sensors.camera", "none", "place of the camera", "the boat's camera", "m", words=("none",)),
    Row("sensors.camera_down_deg", 10.0, "how far it looks down", "the boat's camera", "degrees", -90.0, 90.0),
    Row("sensors.camera_left_deg", 0.0, "how far it looks left of ahead; 180: astern", "the boat's camera", "degrees", -180.0, 180.0),
    Row("sensors.lidar", "none", "place of the laser scanner; its level beams start there", "the boat's lidar", "m", words=("none",)),
    Row("sensors.imu", "none", "place of the motion sensor", "the boat's IMU", "m", words=("none",)),
    Row("motion.realistic", False, "yes: the water moves with the hull, slams, waves it makes", "forces of the water",
        more="Better for every new training. No: the motion every policy up to December 2026 was trained with."),
    Row("motion.raised_bow", False, "yes: high bow, as drawn. Only for built_in", "forces of the water"),
    Row("motion.top_speed_ms", "rule", "with full push, if you know it: sets the drag; rule: drag of 0.05", "drag", "m/s", 0.1, 30.0, ("rule",),
        more="The rule is a stand-in, not a measurement: 0.05 on the front of the box round the hull."),
    Row("motion.force_model", "none", "a trained force model for this boat, a .pt file with its .json", "forces of the water", words=("none",),
        more="docs/ROM_INTERFACE.md says how to make one."),
    Row("motion.force_mode", "add", "add: on top of our forces; replace: instead of them", "forces of the water", words=("add", "replace"),
        more="Replace switches off our buoyancy, drag and motion.realistic; push and wind stay ours."),
]}
PLACES = {"weight.centre", "weight.turning", "propellers.at", "sensors.camera", "sensors.lidar", "sensors.imu"}
FILES = {"model.file", "model.floats_on", "motion.force_model"}


class BoatError(ModelError):
    """problems: one sentence each, with the place in front."""

    def __init__(self, problems, where: str = "boat") -> None:
        self.problems = list(problems)
        ValueError.__init__(self, f"{where}: {len(self.problems)} thing{'s' * (len(self.problems) > 1)} to change\n"
                            + "\n".join(f"  - {p}" for p in self.problems))


@dataclass(frozen=True)
class Boat:
    """Checked however it is made: a wrong or PLANNED setting raises BoatError. values: {"group.setting": value}; b["weight.mass_kg"]."""

    name: str
    values: dict = field(default_factory=dict, hash=False)
    about: str = ""
    folder: Path = FOLDER

    def __post_init__(self) -> None:
        bad, out = [f"{k}: no such setting.{_nearest(k, TABLE)}" for k in self.values if k not in TABLE], {}
        for r in TABLE.values():
            v = self.values.get(r.name, r.default)
            out[r.name], wrong = (None, "has to be given.") if v is None else _value(r, v)
            if not wrong and r.state == PLANNED and out[r.name] != r.default:
                wrong = f"not simulated yet: nothing would happen. {r.more} Leave it at {show_value(r.default)}."
            if wrong:
                bad.append(f"{r.name}: {wrong}")
        object.__setattr__(self, "values", out)
        object.__setattr__(self, "about", " ".join(str(self.about or "").split()))
        if not bad:
            ours = self["model.file"] == "built_in"
            at = self["propellers.at"]
            if ours:
                bad += [f"{k}: built_in is a boat of its own. Leave this out." for k in ("model.unit", "model.ahead", "model.up", "model.floats_on")
                        if self[k] != TABLE[k].default]
            elif self["motion.raised_bow"]:
                bad.append("motion.raised_bow: only built_in has a second bow. The bow of a model is as it is drawn.")
            if self["model.ahead"][-1] == self["model.up"][-1]:
                bad.append("model.up: ahead and up are the same axis.")
            if self["propellers.swivel_deg"] == 0 and at != "rule" and not (max(p[1] for p in at) > 0 > min(p[1] for p in at)):
                bad.append("propellers.swivel_deg: fixed propellers steer by unequal push, so one has to be on each side. "
                           "Or let them swivel (an outboard: about 35).")
        if bad:
            raise BoatError(bad, self.name)

    def __getitem__(self, name: str):
        return self.values[name]

    def path(self, name: str) -> Path:
        return (Path(self.folder) / Path(self[name]).expanduser()).resolve()


# ---- reading and writing

def _numbers(v, n: int = 3):
    ok = isinstance(v, (list, tuple)) and len(v) == n and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and abs(x) < 1e3 for x in v)
    return tuple(float(x) for x in v) if ok else None


def _value(r: Row, v):
    """(value as the simulator wants it, what is wrong with it)."""
    if r.switch:
        return (v, None) if isinstance(v, bool) else (None, f"{v!r} is neither yes nor no.")
    if r.name in FILES:
        return (v.strip(), None) if isinstance(v, str) and v.strip() else (None, f"{v!r} is not the name of a file.")
    if isinstance(v, str) and v in r.words:
        return v, None
    if r.name in PLACES:
        if r.name == "propellers.at":
            many = [_numbers(p) for p in v] if isinstance(v, (list, tuple)) else []
            return (tuple(many), None) if 1 <= len(many) <= 8 and None not in many else (
                None, f"{v!r} is not a list of places. Write [[ahead, left, up], [ahead, left, up]] in metres, or {r.words[0]}.")
        got = _numbers(v)
        if got is None or (r.name == "weight.turning" and min(got) <= 0):
            return None, f"{v!r} is not three numbers in metres, like [1.0, 0.0, 1.5]." + (f" Or write {r.words[0]}." if r.words else "")
        return got, None
    if r.low is None:
        return None, f"{v!r} is not a choice.{_nearest(v, r.words)}"
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None, f"{v!r} is not a number alone{f' (the unit is {r.unit})' if r.unit else ''}." + (f" Or write {r.words[0]}." if r.words else "")
    if not r.low <= v <= r.high:
        return None, f"{_num(v)} is outside {_num(r.low)} to {_num(r.high)} {r.unit}."
    return float(v), None


def load(name) -> Boat:
    """A boat of boats/ by its name, or a file."""
    path = Path(name).expanduser()
    if path.suffix not in (".yaml", ".yml"):
        path = FOLDER / f"{name}.yaml"
        if not path.exists():
            raise BoatError([f"no boat of this name in boats/.{_nearest(name, names())}"], str(name))
    if not path.exists():
        raise BoatError(["there is no such file."], str(path))
    return parse(path.read_text(), path.stem, path.parent)


def parse(text: str, name: str = "boat", folder=FOLDER) -> Boat:
    import yaml

    class Once(yaml.SafeLoader):
        """Plain YAML keeps the last of two equal names without a word."""

    def mapping(loader, node):
        keys = [loader.construct_object(k, deep=True) for k, _ in node.value]
        twice = [k for i, k in enumerate(keys) if k in keys[:i]]
        if twice:
            raise BoatError([f"line {node.start_mark.line + 1} on: {twice[0]} stands there twice. Keep one."], name)
        return {k: loader.construct_object(v, deep=True) for k, (_, v) in zip(keys, node.value)}

    Once.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        data = yaml.load(text, Once)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        raise BoatError([f"line {mark.line + 1 if mark else '?'}: this cannot be read ({getattr(e, 'problem', e)}). Each setting is "
                         "`name: value`, two spaces in, under its group."], name) from None
    if not isinstance(data, dict):
        raise BoatError([f"this is not a list of settings. It has groups ({', '.join(GROUPS)}) with settings under them."], name)
    bad, values = [], {}
    for group, inside in data.items():
        if group == "about":
            continue
        if group not in GROUPS:
            bad.append(f"{group}: no such group.{_nearest(group, ['about', *GROUPS])}")
        elif inside is not None and not isinstance(inside, dict):
            bad.append(f"{group}: settings go under it, one a line.")
        else:
            for key, v in (inside or {}).items():
                if f"{group}.{key}" in TABLE:
                    values[f"{group}.{key}"] = v
                else:
                    bad.append(f"{group}.{key}: no such setting.{_nearest(key, [r.key for r in TABLE.values() if r.group == group])}")
    try:
        made = Boat(name, values, data.get("about") or "", Path(folder))
    except BoatError as e:
        bad += e.problems
    if bad:
        raise BoatError(bad, name)
    return made


def names() -> list[str]:
    return sorted(p.stem for p in FOLDER.glob("*.yaml"))


def show_value(v) -> str:
    """A value as it stands in a file."""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(show_value(x) for x in v) + "]"
    if isinstance(v, str):
        import yaml

        plain = yaml.safe_load(v) == v if v and not set(v) & set("#:[]{},&*!|>'\"%@`") else False
        return v if plain else _quoted(v)
    return _num(v)


def comment(r: Row) -> str:
    return f"{'PLANNED, not simulated yet: ' if r.state == PLANNED else ''}{f'[{r.unit}] ' if r.unit else ''}{r.means}"


def to_yaml(b: Boat) -> str:
    """The file of a boat, comments and all."""
    lines = ["# A boat for the simulator. More: docs/BOATS.md. After a change: python tools/boat.py check FILE", "", f"about: {_quoted(b.about)}"]
    for g, title in GROUPS.items():
        lines += ["", f"{g + ':':<40} # {title}" if title else f"{g}:"]
        lines += [f"{f'  {r.key}: {show_value(b[r.name])}':<40} # {comment(r)}" for r in TABLE.values() if r.group == g]
    return "\n".join(lines) + "\n"


# ---- from the file to the physics

@dataclass
class Built:
    """A boat ready for the physics. sensors: {"camera", "lidar", "imu": place in the frame of the hull (hull.py)}, only those there are."""

    hull: HullCfg
    damping: DampingCfg
    thruster: ThrusterCfg
    added_mass: AddedMassCfg | None
    sensors: dict
    model: Model | None = None                          # the drawn one; None: built_in
    floating: Floating | None = None
    up: tuple[float, float, float] = (0.0, 0.0, 0.0)     # zero of the hull's frame in the frame of the file's places
    drawn_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)      # and in the frame of the drawn Model
    notes: tuple = ()
    rom: RomCfg | None = None


def build(b: Boat) -> Built:
    """Raises BoatError if there is no boat in it. The model is cut once for each version of the files."""
    stamp = lambda k: None if b[k] in ("built_in", "same") or not b.path(k).exists() else b.path(k).stat().st_mtime_ns
    return replace(_build(b, repr(b.values), str(b.folder), *map(stamp, ("model.file", "model.floats_on"))), rom=_force_model(b))


@lru_cache(maxsize=16)
def _build(b: Boat, *version) -> Built:
    mass, notes, model, floating = b["weight.mass_kg"], [], None, None
    if b["model.file"] == "built_in":
        up = (0.0, 0.0, ASV.draft)
        at = b["weight.centre"]
        hull = replace(ASV, bow_freeboard=ASV_BOW if b["motion.raised_bow"] else None)
        own = HullGeometry(hull).mass
        if abs(mass - own) > 1.0:
            raise BoatError([f"weight.mass_kg: built_in weighs {own:.0f} kg, its draft is fixed. For another weight, import a model."], b.name)
        if at != "from_model" and _hull_place(at, up) != ASV.com:
            raise BoatError([f"weight.centre: that of built_in is {show_value(tuple(round(c + u, 3) for c, u in zip(ASV.com, up)))}. "
                             "For another, import a model."], b.name)
        if b["weight.turning"] != "rule":
            raise BoatError(["weight.turning: built_in keeps its rule. For other numbers, import a model."], b.name)
        drawn_origin = up
    else:
        turning, centre = (None if b[k] == w else b[k] for k, w in (("weight.turning", "rule"), ("weight.centre", "from_model")))
        axes = b["model.unit"], b["model.ahead"], b["model.up"]
        where = "model.file"
        try:
            model = Model.load(b.path("model.file"), *axes)
            body = model
            if b["model.floats_on"] != "same":
                where = "model.floats_on"
                body = Model.load(b.path(where), *axes)
                out = max(abs(body.tri.reshape(-1, 3) - body.shift).max(0) - abs(model.tri.reshape(-1, 3) - model.shift).max(0))
                if out > 0.1 * model.size[0]:
                    raise ModelError("this hull is not where the drawn boat is: both files need the same zero, unit and axes.")
            faults = body.faults()
            if faults:
                raise ModelError(*faults)
            where = "weight.mass_kg"
            floating = float_hull(body, mass, centre, turning, drawn=None if body is model else model)
        except ModelError as e:
            raise BoatError([f"{where}: {p}" for p in e.problems], b.name) from None
        hull, up = floating.hull, floating.hull.origin
        drawn_origin = tuple(float(v) for v in up + model.shift - body.shift)
        if body.open_edges():
            notes.append(f"The model is not closed ({body.open_edges()} open edges), but nothing is missing from its bottom, and that is what "
                         "counts. If draft or weight look wrong, close it (Blender: 3D-Print Toolbox, Make Manifold).")
    sensors = {k: _hull_place(b[f"sensors.{k}"], up) for k in ("camera", "lidar", "imu") if b[f"sensors.{k}"] != "none"}
    swivel, at = b["propellers.swivel_deg"], b["propellers.at"]
    screws = None if at == "rule" else tuple(_hull_place(p, up) for p in at)
    if model is None and screws and len(screws) == 2 and all(math.dist(p, q) < 1e-6 for p, q in zip(
            screws, [(-0.42 * hull.length, k * 0.22 * hull.beam, -0.55 * hull.draft) for k in (1, -1)])):
        screws = None                                                                        # today's boat, to the last bit
    count = 2 if screws is None else len(screws)
    plain = ThrusterCfg()
    thruster = ThrusterCfg(max_thrust=b["propellers.push_n"] * count / 2, positions=screws,
                           steer_max=plain.steer_max if swivel == 35 else math.radians(swivel),
                           differential=plain.differential if swivel > 0 else 1.0)
    damping, known = DampingCfg(), b["motion.top_speed_ms"]
    if known != "rule":
        lin, quad = derived_coefficients(HullGeometry(hull), damping)
        cd = damping.drag_coefficient[0] * count * b["propellers.push_n"] / (lin[0] * known + quad[0] * known**2)
        damping = replace(damping, drag_coefficient=(cd, *damping.drag_coefficient[1:]))
    if b["motion.realistic"] and floating is not None and floating.fullness > 0.85:
        raise BoatError(["motion.realistic: the bottom of this hull is nearly flat. Its slams would come out far too hard, so leave this at no."], b.name)
    return Built(hull, damping, thruster, AddedMassCfg() if b["motion.realistic"] else None, sensors, model, floating, tuple(map(float, up)),
                 drawn_origin, tuple(notes))


def _force_model(b: Boat) -> RomCfg | None:
    if b["motion.force_model"] == "none":
        return None
    path = b.path("motion.force_model")
    for p, what in ((path, "the network"), (path.with_suffix(".json"), "its description")):
        if not p.exists():
            raise BoatError([f"motion.force_model: {what}, {p.name}, is not there. It takes a .pt and a .json of one name (docs/ROM_INTERFACE.md)."], b.name)
    try:                                                                                     # once, on a boat at rest
        still = torch.zeros(1, 3)
        w = TorchModel(path, 1).wrench(BodyState(still, torch.tensor([[0.0, 0.0, 0.0, 1.0]]), still, still), ModelContext(0.0, 1 / 120, None, torch.zeros(1, 2)))
        if w.force.shape != (1, 3) or w.torque.shape != (1, 3) or not torch.isfinite(torch.cat([w.force, w.torque])).all():
            raise ValueError("it does not give six numbers")
    except Exception as e:
        raise BoatError([f"motion.force_model: {path.name} does not run: {str(e).strip().splitlines()[-1] if str(e).strip() else type(e).__name__}."], b.name) from None
    return RomCfg(str(path), b["motion.force_mode"])


def _hull_place(at, up) -> tuple[float, float, float]:
    """A place of the file in the frame of the hull (over the still water), free of rounding dust."""
    return tuple(round(a - u, 9) + 0.0 for a, u in zip(at, up))


# ---- what it does in the water

@dataclass
class Found:
    """What `check` works out, with the physics the tasks use. Lengths [m]; heel and trim [deg]: right side down and bow down are positive."""

    draft: float
    side: float
    heave: float
    heel: float
    trim: float
    back: dict                                          # {("roll", 10): righting arm [m], ...}; the weaker side; over 0 comes back
    periods: dict                                       # {"heave", "roll", "pitch": seconds; nan: does not swing}
    top_speed: float
    froude: float
    screws_dry: int


def _forces(buoyancy, weight, z, roll, pitch):
    """(up [N], rolling, pitching moment [N m]) on boats held at these places in still water, weight included."""
    z, roll, pitch = torch.broadcast_tensors(*(torch.as_tensor(v, dtype=torch.float64) for v in (z, roll, pitch)))
    n, zero = z.numel(), torch.zeros(z.numel(), dtype=torch.float64)
    still = torch.zeros(n, 3, dtype=torch.float64)
    s = BodyState(pos=torch.stack([zero, zero, z.reshape(-1)], -1), quat=quat_from_euler(roll.reshape(-1), pitch.reshape(-1), zero),
                  lin_vel=still, ang_vel=still)
    w = buoyancy.wrench(s, ModelContext(t=0.0, dt=0.0, sea=None, actions=None))
    return torch.stack([w.force[:, 2] - weight, w.torque[:, 0], w.torque[:, 1]], -1)


def _settle(buoyancy, weight, roll, pitch, low, high):
    """Height of the centre of mass at which the boat, held at this tilt, carries its weight."""
    a, b = low, high
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if float(_forces(buoyancy, weight, m, roll, pitch)[0, 0]) > 0 else (a, m)
    return (a + b) / 2


def measure(made: Built) -> Found:
    h, geo = made.hull, HullGeometry(made.hull)
    water, weight = ColumnBuoyancy(geo, slanted=made.added_mass is not None), geo.mass * h.gravity
    reach = h.length + h.beam + h.draft + h.freeboard
    q = torch.tensor([_settle(water, weight, 0.0, 0.0, -reach, reach), 0.0, 0.0], dtype=torch.float64)
    d = torch.tensor([1e-4 * h.draft, 1e-4, 1e-4], dtype=torch.float64)

    def slopes(q):
        return torch.stack([(_forces(water, weight, *(q + e))[0] - _forces(water, weight, *(q - e))[0]) / (2 * e.sum()) for e in torch.diag(d)], 1)

    for _ in range(60):                                                                      # it swings to rest: Newton, short steps
        step = torch.linalg.lstsq(slopes(q), -_forces(water, weight, *q)[0]).solution
        q = q + step * min(1.0, 0.05 / max(float(step[1:].abs().max()), 1e-12), 0.3 * h.draft / max(float(step[0].abs()), 1e-12))
        if float(step.abs().max()) < 1e-9 or float(q[1:].abs().max()) > 1.2:
            break
    z, roll, pitch = (float(v) for v in q)
    back = {}
    for axis, angle in (("roll", 10), ("roll", 30), ("pitch", 10)):
        arms = []
        for side in (1, -1):
            tilt = (roll + side * math.radians(angle), pitch) if axis == "roll" else (roll, pitch + side * math.radians(angle))
            at = _settle(water, weight, *tilt, -reach, reach)
            arms.append(-side * float(_forces(water, weight, at, *tilt)[0, 1 if axis == "roll" else 2]) / weight)
        back[axis, angle] = min(arms)
    K, inertia = -torch.diagonal(slopes(q)), geo.inertia()
    mass = [geo.mass, inertia[0], inertia[1]]
    if made.added_mass is not None:
        extra = AddedMass(geo, water, made.added_mass)._k
        mass[0], mass[2] = mass[0] + extra["slow"].sum(), mass[2] + (extra["slow"] * extra["x"] ** 2).sum()
    periods = {k: 2 * math.pi * math.sqrt(m / float(s)) if s > 0 else math.nan for k, m, s in zip(("heave", "roll", "pitch"), mass, K)}
    lin, quad = derived_coefficients(geo, made.damping)
    speed = (-lin[0] + math.sqrt(lin[0] ** 2 + 8 * quad[0] * made.thruster.max_thrust)) / (2 * quad[0])
    screws = TwinThruster(geo, made.thruster).screws[:, 2] + z
    return Found(h.draft, h.freeboard, z - h.com[2], math.degrees(roll), math.degrees(pitch), back, periods, speed,
                 speed / math.sqrt(h.gravity * h.length), int((screws >= 0).sum()))


def trust(made: Built) -> list[str]:
    """How far drag, added mass and wave making hold for a hull of these proportions."""
    h, f = made.hull, made.floating
    hulls = getattr(h, "hulls", 1)
    slim, flat = h.length / (h.beam if hulls == 1 else h.drag_widths[0] / hulls), h.beam / hulls / h.draft
    out = ["Weight, draft and trim: from the shape, good for any hull. Righting too, up to about 30 degrees"
           + ("." if made.added_mass else "; tilted that far the hull keeps out 13 % too little water, unless motion.realistic is on."),
           "Drag ahead: a stand-in, not measured for this or any other hull here, and the top speed follows from it. Give "
           "motion.top_speed_ms if you know it." if made.damping == DampingCfg() else "Drag ahead: set by the top speed you gave. Between, it grows with the square.",
           "Drag sideways and in turns: that of a flat plate as large as the hull. Fair for a slab side, too much for a round one."]
    speed = 0.4 * math.sqrt(h.gravity * h.length)
    out.append(f"Speed: the hull stays in the water at all speeds here. Over about {speed:.1f} m/s (Froude 0.4) a real one makes a deep wave, "
               "squats or begins to plane: nothing of that is in it.")
    if hulls > 1:
        out.append(f"{hulls} hulls: each pushes water and makes waves as if it were alone. What they do to each other (waves between them, one in "
                   "the lee of the other) is left out, and nothing here was ever compared with a tank test of two hulls.")
    line = (f"The water that moves with it, waves it makes, slams (motion.realistic, {'on' if made.added_mass else 'off'}): compared with tank tests of "
            f"slender single hulls only, 5 to 10 times as long as wide with rounded sections (Journee 1992, TU Delft report 909), up to Froude 0.4. ")
    if hulls > 1:
        line += f"Each of these is {slim:.1f} times as long as wide, but there are {hulls}: do not trust it, look at it."
    elif 5 <= slim <= 10:
        line += f"This one is {slim:.1f}: inside."
    else:
        line += f"This one is {slim:.1f}: outside. Heave and pitch are then a fair guess, not a result."
    out.append(line)
    if f is not None and f.fullness < 0.45:
        out.append(f"Something hangs deep under this hull (keel, pods, legs): it fills only {100 * f.fullness:.0f} % of its draft. Added mass and drag take the "
                   "draft for that of the hull. Give a hull without these parts as model.floats_on.")
    elif f is not None and f.fullness > 0.85:
        out.append("The bottom is nearly flat. Slams on flat bottoms are not in here.")
    out.append("Rolling: nothing but this plate drag stops it, so it rolls longer than a real boat.")
    return out


def check(b: Boat) -> tuple[str, bool]:
    """(what this boat does, in words; is it fit for the tasks)."""
    made = build(b)
    h, f, m = made.hull, made.floating, measure(made)
    wind = getattr(h, "windage", None) or WindageCfg()
    geo, bad, look = HullGeometry(h), [], list(made.notes)
    deep = m.draft - m.heave
    if abs(m.heel) > 5 or abs(m.trim) > 5:
        bad.append(f"It does not lie level: {abs(m.heel):.1f} degrees to the {'right' if m.heel > 0 else 'left'}, {abs(m.trim):.1f} degrees "
                   f"{'bow down' if m.trim > 0 else 'bow up'}. Move weight.centre.")
    elif abs(m.heel) > 1 or abs(m.trim) > 1:
        look.append(f"It does not lie quite level. weight.centre moves that: its middle of buoyancy is at "
                    f"{show_value(tuple(round(c + u, 2) for c, u in zip(geo.center_of_buoyancy, made.up)))}.")
    if min(m.back["roll", 10], m.back["pitch", 10]) <= 0:
        bad.append("It falls over: from 10 degrees it does not come back. The weight is too high or the hull too narrow.")
    elif m.back["roll", 30] <= 0:
        bad.append("It does not come back from 30 degrees: waves will turn it over. Lower weight.centre, or look whether the sides reach high enough.")
    count = 2 if made.thruster.positions is None else len(made.thruster.positions)
    if m.screws_dry:
        bad.append(f"{m.screws_dry} of {count} propellers {'is' if m.screws_dry == 1 else 'are'} over the water at rest and would not push. The water "
                   f"line is {made.up[2] + 0:.2f} m over the lowest point.")
    if made.thruster.positions and all(p[0] - h.com[0] > 0 for p in made.thruster.positions):
        look.append("All propellers are ahead of the middle. Is `ahead` the right way round?")
    if f is not None:
        if f.edge < 0.1 * h.draft:
            look.append(f"Water comes over its edge {f.edge:.2f} m over the water line. That is little.")
        if f.hollow > 0.05 * f.water_plane:
            look.append(f"{f.hollow:.2g} m^2 of it are open (cockpit, open boat). They count as dry for ever, however much water comes in.")
        tall = math.sqrt((h.draft + h.freeboard) * (1 - ASV_SHARE) / h.draft) - 1
        if tall > 0.03 and b["motion.top_speed_ms"] == "rule":
            look.append(f"High sides: {100 * h.freeboard / (h.draft + h.freeboard):.0f} % of the hull's height is over the water, {100 * ASV_SHARE:.0f} % of our ASV's. The "
                        f"drag rule counts the whole height as if it were in the water, so this top speed is about {100 * tall:.0f} % too low next to our ASV's, "
                        "and drag sideways and in turns is too high. Give motion.top_speed_ms if you know it.")
        if max(f.lost) > 0.1:
            look.append(f"The columns are coarse for this shape: {100 * max(f.lost):.0f} % of what rights it is lost.")
    model = "worked out from the model" if f is not None else "of our ASV's hull formula"
    up = lambda k: f"{m.periods[k]:.1f} s" if math.isfinite(m.periods[k]) else "none"
    arm = lambda k: f"{'comes back' if m.back[k] > 0 else 'DOES NOT COME BACK'} (righting arm {m.back[k]:.2f} m)"
    level = f"level within {max(abs(m.heel), abs(m.trim)):.1f} degrees" if max(abs(m.heel), abs(m.trim)) < 1 else \
        f"heel {m.heel:+.1f}, trim {m.trim:+.1f} degrees (+ right side down, + bow down)"
    size = f"{h.length:.2f} x {h.beam:.2f} m at the water line" + (f", {h.hulls} hulls" if getattr(h, "hulls", 1) > 1 else "")
    lines = [f"{b.name}: {'DOES NOT WORK' if bad else 'fine'}. {b.about}".rstrip(), *(f"  ! {t}" for t in bad), "", f"MEASURED, {model}",
             f"  floats         {deep:.2f} m deep, {m.side + m.heave:.2f} m of side over the water, {level}",
             f"  size           {size}; {geo.volume:.3g} m^3 of water make {geo.mass:.0f} kg"]
    if f is not None:
        lines.append(f"  can carry      {f.most:.0f} kg in all before water comes over its edge")
    lines += [f"  from 10 deg    {arm(('roll', 10))} sideways, {arm(('pitch', 10))} bow and stern",
              f"  from 30 deg    {arm(('roll', 30))} sideways",
              f"  wind meets     {wind.side_area:.2f} m^2 from the side, {wind.front_area:.2f} m^2 from ahead",
              "", "HALF MEASURED: shape and weight from the file, the rest by rule",
              f"  swings         up and down {up('heave')}, roll {up('roll')}, pitch {up('pitch')}"
              + (" (with the water that moves along)" if made.added_mass else " (without the water that moves along: motion.realistic is off)"),
              "", "RULES OF THUMB",
              f"  middle of mass {show_value(tuple(round(c + u, 3) for c, u in zip(h.com, made.up)))}"
              + (": GUESSED, the middle of the volume" if b["weight.centre"] == "from_model" and f is not None else ": given in the file"),
              f"  turning radii  {show_value(tuple(round(k * s, 2) for k, s in zip(h.gyration, (h.beam, h.length, h.length))))} m: "
              + ("0.35 beam, 0.25 length" if b["weight.turning"] == "rule" else "given in the file"),
              f"  top speed      {m.top_speed:.1f} m/s with {count} x {2 * made.thruster.max_thrust / count:.0f} N"
              + (" (drag 0.05, a stand-in)" if b["motion.top_speed_ms"] == "rule" else ", as given")
              + (f"; faster than this drag is good for (Froude {m.froude:.1f})" if m.froude > 0.4 else "")]
    if made.rom is not None:
        name = Path(made.rom.path).name
        look.insert(0, f"{name} replaces our buoyancy, drag and realistic motion; push and wind stay ours. Every number above on floating, "
                    "righting, swings and top speed is from our forces, not from it." if made.rom.mode == "replace" else
                    f"{name} adds its forces to ours. The numbers above are without it.")
    if look:
        lines += ["", "LOOK AT", *(f"  - {t}" for t in look)]
    return "\n".join(lines + ["", "HOW FAR TO TRUST IT", *(f"  - {t}" for t in trust(made))]), not bad
