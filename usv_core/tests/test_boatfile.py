"""Boat files: what they say is what the physics gets, today's boat to the last bit, and what is wrong is told in a sentence.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_boatfile.py -q
"""

import dataclasses
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from usv_core import BodyState, HullCfg, HullGeometry, ModelContext
from usv_core import boatfile as bf
from usv_core.damping import DampingCfg
from usv_core.propulsion import ThrusterCfg, TwinThruster
from usv_core.windage import Windage, WindageCfg

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from sim6dof import EGO, Boats  # noqa: E402

F64 = {"dtype": torch.float64}


def text(name="catamaran", **changes):
    """The file of a boat with settings changed: group__setting=value."""
    b = bf.load(name)
    values = dict(b.values)
    values.update({k.replace("__", ".", 1): v for k, v in changes.items()})
    return bf.Boat(b.name, values, b.about, b.folder)


def problems(**changes):
    with pytest.raises(bf.BoatError) as e:
        bf.build(text(**changes))
    return " ".join(e.value.problems)


def test_the_files_are_as_the_table_writes_them():
    assert bf.names() == ["asv", "catamaran"]
    for n in bf.names():
        assert (bf.FOLDER / f"{n}.yaml").read_text() == bf.to_yaml(bf.load(n)), "run: python tools/boat.py refresh"
        assert all(len(line) <= 140 for line in bf.to_yaml(bf.load(n)).splitlines())
    guide = (ROOT / "docs" / "BOATS.md").read_text()
    for r in bf.TABLE.values():
        assert f"| `{r.name}` |" in guide and r.full in guide, "run: python tools/boat.py refresh"


def test_the_asv_file_is_todays_boat_to_the_last_bit():
    made = bf.build(bf.load("asv"))
    assert made.hull == dataclasses.replace(EGO) == HullCfg(com=(0.0, 0.0, -0.1))
    assert (made.damping, made.thruster, made.added_mass, made.rom) == (DampingCfg(), ThrusterCfg(max_thrust=1000.0), None, None)
    assert made.sensors == {"camera": (1.0, 0.0, 1.55), "lidar": (0.0, 0.0, 1.4), "imu": (0.0, 0.0, 0.4)}
    found = bf.measure(made)                                                          # known: 5.3 m/s, roll 2.04 s, level at 0.6 m
    assert found.top_speed == pytest.approx(5.31, abs=0.01) and found.periods["roll"] == pytest.approx(2.05, abs=0.02)
    assert (found.heave, found.heel, found.trim) == pytest.approx((0, 0, 0), abs=1e-6)
    assert bf.build(text("asv", motion__raised_bow=True)).hull.bow_freeboard == 0.97


def test_the_catamaran_is_what_its_maker_writes(tmp_path):
    import shutil

    shutil.copy(ROOT / "boats" / "make_catamaran.py", tmp_path)
    subprocess.run([sys.executable, tmp_path / "make_catamaran.py"], check=True)
    for f in ("catamaran.obj", "catamaran.mtl"):
        assert (tmp_path / f).read_text() == (ROOT / "boats" / f).read_text()


def test_the_catamaran_floats_turns_and_stays_upright():
    made = bf.build(bf.load("catamaran"))
    h, m = made.hull, bf.measure(made)
    assert h.hulls == 2 and HullGeometry(h).mass == pytest.approx(620, rel=1e-3) and abs(m.heel) < 0.1 and abs(m.trim) < 1
    assert min(m.back.values()) > 0.5 and m.screws_dry == 0
    n = 8
    b = Boats(n, torch.linspace(0, 2 * math.pi, n + 1, **F64)[:-1], torch.zeros(n, **F64), code=3, seed=4, hull=h)
    b.model = type(b.model)({**b.model.models, "t": TwinThruster(b.geo, made.thruster)})
    turned, tilt, last = torch.zeros(n, **F64), 1.0, None
    for k in range(1800):                                                             # 60 s in sea state 3: ahead, and helm to the left
        go = torch.tensor([[0.4, 0.5 if k > 600 else 0.0]], **F64).expand(n, 2)
        b.step(lambda s: go)
        x, y, z, w = b.quat.unbind(-1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        if last is not None and k > 600:
            turned += torch.remainder(heading - last + math.pi, 2 * math.pi) - math.pi
        last, tilt = heading, min(tilt, float((1 - 2 * (x * x + y * y)).min()))
    assert tilt > math.cos(math.radians(30)) and (turned > math.radians(90)).all()
    assert ((b.pos[:, 2] - h.com[2]).abs() < 1.5).all()


def test_two_screws_push_as_they_always_did():
    """Against the formulas as they stood before other numbers of screws were allowed."""
    g = torch.Generator().manual_seed(1)
    a = torch.rand(500, 2, generator=g) * 3 - 1.5
    t = TwinThruster(HullGeometry(EGO), ThrusterCfg())
    surge, turn = a[:, 0].clamp(-1, 1), a[:, 1].clamp(-1, 1)
    old = torch.stack([surge - 0.3 * turn, surge + 0.3 * turn], -1)
    old = old / old.abs().amax(-1, keepdim=True).clamp_min(1.0)
    cmd, steer = t.commands(a)
    assert torch.equal(cmd, old) and torch.equal(steer, turn * 0.61) and t._thrust == 1000.0


def test_other_numbers_of_screws():
    push = lambda b, s, h: TwinThruster(HullGeometry(b.hull), b.thruster).wrench(
        BodyState(torch.zeros(1, 3, **F64), torch.tensor([[0, 0, 0, 1.0]], **F64), torch.zeros(1, 3, **F64), torch.zeros(1, 3, **F64)),
        ModelContext(sea=None, actions=torch.tensor([[s, h]], **F64)))
    one = bf.build(text(propellers__at=[[-2.4, 0, 0.1]], propellers__push_n=500, propellers__swivel_deg=30))
    w = push(one, 1.0, 0.0)
    assert w.force[0, 0] == pytest.approx(500) and w.torque[0, 2] == pytest.approx(0, abs=1e-9)
    w = push(one, 1.0, 1.0)                                                          # helm to the left turns it left
    assert w.force[0, 0] == pytest.approx(500 * math.cos(math.radians(30))) and w.torque[0, 2] > 0
    four = bf.build(text(propellers__at=[[x, s * 0.98, 0.1] for x in (-2.4, 2.0) for s in (1, -1)], propellers__push_n=100))
    assert push(four, 1.0, 0.0).force[0, 0] == pytest.approx(400)
    fixed = push(bf.build(bf.load("catamaran")), 0.0, 1.0)                              # turns on the spot, by unequal push alone
    assert fixed.force[0].abs().max() == pytest.approx(0, abs=1e-9) and fixed.torque[0, 2] == pytest.approx(2 * 300 * 0.98, rel=1e-6)


def test_a_known_top_speed_sets_the_drag():
    made = bf.build(text(motion__top_speed_ms=3.0))
    assert bf.measure(made).top_speed == pytest.approx(3.0, rel=1e-6)
    assert made.damping.drag_coefficient[1:] == (1.0, 1.0)


def test_high_sides_are_told():
    """The drag rule counts the whole height of the sides: the drawn ASV, 0.56 m high for 0.40, loses 7 % of its top speed by that."""
    said = bf.check(bf.load("catamaran"))[0]
    assert "High sides: 63 % of the hull's height is over the water, 40 % of our ASV's" in said and "about 27 % too low" in said
    assert "High sides" not in bf.check(bf.load("asv"))[0] and "High sides" not in bf.check(text(motion__top_speed_ms=3.0))[0]


def test_the_wind_meets_the_boat_of_the_model():
    made = bf.build(bf.load("catamaran"))
    g = HullGeometry(made.hull)
    assert Windage(g, None).cfg is made.hull.windage and Windage(HullGeometry(EGO), None).cfg == WindageCfg()
    # side: hulls 0.39 m high and 4.9 long, on them the case and the two legs; roughly
    assert 2.2 < made.hull.windage.side_area < 3.2 and made.hull.windage.front_area < made.hull.windage.side_area / 2


def test_places_are_measured_on_the_boat_whatever_the_water_line():
    light, heavy = (bf.build(text(weight__mass_kg=m)) for m in (500, 900))
    assert heavy.hull.draft > light.hull.draft + 0.05
    for made in (light, heavy):
        assert made.sensors["camera"][2] + made.hull.draft == pytest.approx(1.69) and made.sensors["camera"][0] + made.up[0] == pytest.approx(0.68)
        assert made.hull.com[2] + made.hull.draft == pytest.approx(0.55)


@pytest.mark.parametrize("change, says", [
    (dict(propellers__rudder=True), "propellers.rudder: not simulated yet"),
    (dict(weight__mass_kg=None), "weight.mass_kg: has to be given"),
    (dict(weight__mass_kg="620 kg"), "is not a number alone (the unit is kg)"),
    (dict(weight__mass_kg=50000), "weight.mass_kg: it sinks"),
    (dict(weight__mass_kg=3), "hardly touches the water"),
    (dict(model__file="nowhere.obj"), "model.file: there is no file"),
    (dict(model__unit="mm"), "model.file: in this unit the boat is"),
    (dict(model__unit="yard"), "is not a choice"),
    (dict(model__ahead="y"), "wider than long"),
    (dict(model__ahead="z"), "ahead and up are the same axis"),
    (dict(motion__raised_bow=True), "only built_in has a second bow"),
    (dict(propellers__at=[[-2, 0, 0.1]]), "one has to be on each side"),
    (dict(propellers__at=[1, 2, 3]), "is not a list of places"),
    (dict(sensors__camera=[1, 2]), "is not three numbers in metres"),
    (dict(sensors__radar=1), "sensors.radar: no such setting"),
    (dict(motion__force_model="mine.pt"), "motion.force_model: the network, mine.pt, is not there"),
])
def test_what_cannot_be_is_told_in_a_sentence(change, says):
    assert says in problems(**change)


def test_built_in_is_one_boat():
    for change, says in ((dict(weight__mass_kg=5000), "weighs 4535 kg"), (dict(weight__centre=(0, 0, 0.7)), "[0, 0, 0.5]"),
                         (dict(model__up="y", model__ahead="x"), "Leave this out")):
        with pytest.raises(bf.BoatError) as e:
            bf.build(text("asv", **change))
        assert says in str(e.value)


def test_reading_tells_the_line_and_the_nearest_name():
    for said, says in (("weight: {mass_kg: 1, mass_kg: 2}\nmodel: {file: a.obj}", "stands there twice"), ("- a", "not a list of settings"),
                       ("wieght:\n  mass_kg: 5", "Did you mean weight?"), ("model:\n  fiel: a.obj", "Did you mean file?"), ("a: [", "cannot be read")):
        with pytest.raises(bf.BoatError) as e:
            bf.parse(said)
        assert says in str(e.value)
    b = bf.parse("model: {file: a.obj}\nweight: {mass_kg: 5}")                       # four words are enough
    assert b["propellers.at"] == "rule" and bf.parse(bf.to_yaml(b)).values == b.values


def test_a_force_model_of_its_own(tmp_path):
    """The network docs/rom_example.py writes, as it comes."""
    spec = importlib.util.spec_from_file_location("rom_example", ROOT / "docs" / "rom_example.py")
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    example.export(example.MyRom(), tmp_path / "mine")
    b = bf.Boat("asv", {**bf.load("asv").values, "motion.force_model": "mine.pt", "motion.force_mode": "replace"}, "", tmp_path)
    assert (bf.build(b).rom.path, bf.build(b).rom.mode) == (str((tmp_path / "mine.pt").resolve()), "replace")
    said, fine = bf.check(b)
    assert fine and "mine.pt replaces our buoyancy, drag and realistic motion; push and wind stay ours" in said
    (tmp_path / "mine.json").unlink()
    with pytest.raises(bf.BoatError, match="its description, mine.json, is not there"):
        bf.build(b)
    (tmp_path / "mine.json").write_text('{"inputs": ["heave"]}')
    with pytest.raises(bf.BoatError, match="mine.pt does not run"):
        bf.build(b)


def run(*words):
    out = subprocess.run([sys.executable, ROOT / "tools" / "boat.py", *map(str, words)], capture_output=True, text=True)
    return out.returncode, out.stdout


def test_the_tool(tmp_path):
    code, said = run("check", "catamaran")
    assert code == 0 and "2 hulls" in said and "nothing here was ever compared with a tank test of two hulls" in said
    assert run("list")[0] == 0 and run("show", "asv")[1] == bf.to_yaml(bf.load("asv"))
    code, said = run("check", "catamarn")
    assert code == 1 and "Did you mean catamaran?" in said
    top = tmp_path / "top_heavy.yaml"
    values = {**bf.load("catamaran").values, "weight.centre": (-0.25, 0.0, 9.0), "model.file": str(ROOT / "boats" / "catamaran.obj")}
    top.write_text(bf.to_yaml(bf.Boat("top_heavy", values)))
    code, said = run("check", top)
    assert code == 1 and "DOES NOT WORK" in said and "falls over" in said
