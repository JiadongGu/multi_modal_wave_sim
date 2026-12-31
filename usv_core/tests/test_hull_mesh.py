"""Hulls from 3D models against hand calculation, against the formula hull, and against what goes wrong with models.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_hull_mesh.py -q
"""

import math
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from usv_core import AddedMassCfg, HullCfg, HullGeometry
from usv_core.damping import DampingCfg, derived_coefficients
from usv_core.hull_mesh import FINE, Model, ModelError, _lines, float_hull

sys.path.insert(0, str(Path(__file__).parent))
from sim6dof import EGO, Boats  # noqa: E402

RHO = 1025.0


def tri(points, faces):
    p = np.array(points, float)
    return np.array([[p[f[0]], p[b], p[c]] for f in faces for b, c in zip(f[1:], f[2:])])


def box(l, b, h, at=(0, 0, 0)):
    """Its low corner at `at`; faces look out: aft, ahead, right, left, below, above, two triangles each."""
    p = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * (l, b, h) + at
    return tri(p, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])


def tube(radius, length, n=360):
    """A closed cylinder lying along x."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    p = np.r_[np.c_[np.full(n, -length / 2), ring], np.c_[np.full(n, length / 2), ring]]
    return tri(p, [(i, n + i, n + (i + 1) % n, (i + 1) % n)[::-1] for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))])


def wigley(L=6.1, B=2.72, T=0.6, F=0.4, stations=121, rows=30):
    """The hull of the tasks as a closed mesh, drawn here from its formula alone."""
    z = np.r_[F, -T * np.linspace(0, 1, rows + 1)]
    x = np.linspace(-L / 2, L / 2, stations)
    half = B / 2 * (1 - (2 * x[:, None] / L) ** 2) * (1 - (np.minimum(z, 0) / T) ** 2)
    ring = np.stack([np.c_[half, -half[:, -2::-1]], np.broadcast_to(np.r_[z, z[-2::-1]], (stations, 2 * len(z) - 1))], -1)
    m = ring.shape[1]
    p = np.c_[np.repeat(x, m), ring.reshape(-1, 2)]
    return tri(p, [(a * m + k, a * m + (k + 1) % m, (a + 1) * m + (k + 1) % m, (a + 1) * m + k) for a in range(stations - 1) for k in range(m)])


def stiffness(hull):
    """(heave, roll, pitch) by lifting and tilting it a little, about its centre of mass."""
    from usv_core.boatfile import Built, measure
    from usv_core.propulsion import ThrusterCfg

    g = HullGeometry(hull)
    m = measure(Built(hull, DampingCfg(), ThrusterCfg(), None, {}))
    return [w * (2 * math.pi / m.periods[k]) ** 2 for k, w in zip(("heave", "roll", "pitch"), (g.mass, *g.inertia()))]


def test_a_box_floats_as_deep_as_its_weight_says():
    f = float_hull(Model.of(box(4, 2, 1)), RHO * 4 * 2 * 0.3, com=(0, 0, 0.4))
    h, g = f.hull, HullGeometry(f.hull)
    assert (h.length, h.beam, h.draft, h.freeboard) == pytest.approx((4, 2, 0.3, 0.7), rel=1e-4) and h.com[2] == pytest.approx(0.1, abs=1e-4)
    assert g.mass == pytest.approx(2460, rel=1e-5) and g.waterplane_area == pytest.approx(8, rel=1e-9)
    assert g.center_of_buoyancy == pytest.approx((0, 0, -0.15), abs=1e-4) and f.hollow == 0
    assert f.most == pytest.approx(8200, rel=1e-3) and f.edge == pytest.approx(0.7, rel=1e-3)
    assert f.second == pytest.approx((4 * 2**3 / 12, 2 * 4**3 / 12), rel=1e-3)
    # a grid of 8 x 4 loses 1/16 across and 1/64 along; the rest is hand calculation: rho g I - m g (over the middle of buoyancy)
    assert f.lost == pytest.approx((1 / 16, 1 / 64), abs=1e-3)
    heave, roll, pitch = stiffness(h)
    down = 2460 * h.gravity * 0.25
    assert heave == pytest.approx(RHO * h.gravity * 8, rel=2e-3)
    assert roll == pytest.approx(RHO * h.gravity * 32 / 12 * 15 / 16 - down, rel=5e-3)
    assert pitch == pytest.approx(RHO * h.gravity * 128 / 12 * 63 / 64 - down, rel=5e-3)
    assert h.windage.side_area == pytest.approx(4 * 0.7, rel=0.01) and h.windage.front_area == pytest.approx(2 * 0.7, rel=0.01)
    assert h.windage.side_height == pytest.approx(0.35, abs=0.005)


@pytest.mark.parametrize("deep", [0.25, 0.5, 0.8])                       # of the radius: under, half in, over the middle
def test_a_cylinder_floats_by_the_formula_of_the_segment(deep):
    r, L, d = 0.5, 3.0, deep
    area = r * r * math.acos((r - d) / r) - (r - d) * math.sqrt(2 * r * d - d * d)
    f = float_hull(Model.of(tube(r, L)), RHO * area * L)
    assert f.hull.draft == pytest.approx(d, rel=2e-3)
    assert f.water_plane == pytest.approx(2 * math.sqrt(2 * r * d - d * d) * L, rel=0.01)
    middle = -2 / 3 * (2 * r * d - d * d) ** 1.5 / area + r - d           # of the segment, over the water
    assert HullGeometry(f.hull).center_of_buoyancy[2] == pytest.approx(middle, abs=0.02 * r)


def test_our_asv_from_its_mesh_is_the_formula_hull():
    want = HullGeometry(EGO)
    f = float_hull(Model.of(wigley()), want.mass, com=(0, 0, 0.5))
    h, g = f.hull, HullGeometry(f.hull)
    assert h.draft == pytest.approx(0.6, rel=0.002) and h.freeboard == pytest.approx(0.4, rel=0.002)
    assert (h.length, h.beam) == pytest.approx((6.1, 2.72), rel=0.005)
    assert (g.volume, g.waterplane_area) == pytest.approx((want.volume, want.waterplane_area), rel=0.002)
    assert g.center_of_buoyancy == pytest.approx(want.center_of_buoyancy, abs=0.002)
    assert stiffness(h) == pytest.approx(stiffness(EGO), rel=0.01)
    for a, b in zip(derived_coefficients(g, DampingCfg()), derived_coefficients(want, DampingCfg())):
        assert a == pytest.approx(b, rel=0.03)
    assert float(h.breadth(1.0)) == pytest.approx(float(EGO.breadth(1.0)), rel=0.01) and h.breadth(4.0) == 0


@pytest.mark.parametrize("realistic", [None, AddedMassCfg()])
def test_our_asv_from_its_mesh_moves_as_the_formula_hull(realistic):
    """60 s under way in sea state 3, the same waves, headings all round."""
    hull = float_hull(Model.of(wigley()), HullGeometry(EGO).mass, com=(0, 0, 0.5)).hull
    n, seen = 12, []
    for h in (EGO, hull):
        b, log = Boats(n, torch.linspace(0, 2 * math.pi, n + 1, dtype=torch.float64)[:-1], torch.zeros(n, dtype=torch.float64), code=3, seed=5,
                       hull=h, added_mass=realistic), []
        for k in range(1800):
            go = torch.tensor([[0.5, 0.3 * math.sin(k / 120)]], dtype=torch.float64).expand(n, 2)
            b.step(lambda s: go)
            x, y, z, w = b.quat.unbind(-1)
            log.append(torch.stack([b.pos[:, 2], 2 * (w * x + y * z), 2 * (w * y - z * x), b.vel[:, :2].norm(dim=-1)], -1))
        log = torch.stack(log)[150:]
        swing = (log - log.mean(0))[..., :3].pow(2).mean((0, 1)).sqrt()
        seen.append([*swing.tolist(), log[..., 3].mean().item(), b.pos[:, :2].norm(dim=-1).mean().item()])
    assert seen[1] == pytest.approx(seen[0], rel=0.03)


def test_two_hulls_with_a_gap():
    parts = [box(3, 0.3, 0.5, (0, s * 0.65 - 0.15, 0)) for s in (1, -1)] + [box(2, 1.6, 0.1, (0.5, -0.8, 0.45))]
    f = float_hull(Model.of(np.concatenate(parts)), RHO * 3 * 0.6 * 0.2)
    h = f.hull
    assert h.hulls == 2 and h.draft == pytest.approx(0.2, rel=2e-3) and f.water_plane == pytest.approx(1.8, rel=0.01)
    assert f.second[0] == pytest.approx(2 * (3 * 0.3**3 / 12 + 0.9 * 0.65**2), rel=0.01) and f.lost[0] < 0.02
    x, y, area, low, high = np.array(h.table).T
    dry = low > 0                                                         # the bridge: over the water at rest, there when it dips in
    assert area[dry].sum() == pytest.approx(2 * 1.0, rel=0.02) and low[dry] == pytest.approx(0.25, abs=0.01) and abs(y[dry]).max() < 0.5
    assert h.drag_widths[0] == pytest.approx(0.6, rel=0.02)
    assert h.drag_widths[1] ** 4 == pytest.approx(1.6**4 - 1.0**4, rel=0.03)           # a plate with the middle cut out
    lin, quad = derived_coefficients(HullGeometry(h), DampingCfg())
    assert quad[0] == pytest.approx(0.5 * RHO * 0.05 * 0.6 * 0.55, rel=0.03) and quad[3] == pytest.approx(RHO / 64 * 3 * (1.6**4 - 1), rel=0.04)
    from usv_core import AddedMass, Composite

    one = float_hull(Model.of(box(3, 0.3, 0.5)), RHO * 3 * 0.3 * 0.2).hull              # two hulls carry twice the water of one
    both, single = (AddedMass(HullGeometry(k), Composite({}), AddedMassCfg())._k["m"].sum() for k in (h, one))
    assert both == pytest.approx(2 * single, rel=0.03)


# ---- files and axes

def as_obj(path, t):
    lines = ["# a comment", *(f"v {x!r} {y!r} {z!r}" for x, y, z in t.reshape(-1, 3).tolist())]
    lines += [f"f {3 * i + 1}/1/1 {3 * i + 2}//2 {3 * i + 3}" if i % 2 else f"f {3 * i - 3 * len(t)} {3 * i + 1 - 3 * len(t)} {3 * i + 2 - 3 * len(t)}"
              for i in range(len(t))]
    path.write_text("\n".join(lines))


def as_stl(path, t, text=False):
    if text:
        path.write_text("solid boat\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex {} {} {}\n".format(*p) for p in f)
                                                   + "endloop\nendfacet\n" for f in t.tolist()) + "endsolid\n")
    else:
        path.write_bytes(b"solid but binary".ljust(80) + struct.pack("<I", len(t)) + b"".join(
            struct.pack("<12fH", 0, 0, 0, *f.reshape(-1), 0) for f in t))


def test_every_file_unit_and_axis_gives_the_same_boat(tmp_path):
    t = wigley(stations=41, rows=8)
    t = np.concatenate([t, box(0.4, 0.3, 0.5, (1.0, 0.2, 0.39))])           # not the same left and right, nor ahead and astern
    want = float_hull(Model.of(t), 3000.0, com=(0.1, 0.05, 0.5))
    # file axes: x to the right, y up, z astern, in mm, far from zero
    turned = np.stack([-t[..., 1], t[..., 2], -t[..., 0]], -1) * 1000 + [500, -300, 9000]
    for name, write in (("a.obj", as_obj), ("b.stl", as_stl), ("c.stl", lambda p, q: as_stl(p, q, text=True))):
        write(tmp_path / name, turned)
        model = Model.load(tmp_path / name, "mm", ahead="-z", up="y")
        got = float_hull(model, 3000.0, com=(0.1, 0.05, 0.5))
        assert model.faults() == []
        np.testing.assert_allclose(np.array(got.hull.table), np.array(want.hull.table), atol=2e-3, err_msg=name)
        np.testing.assert_allclose(model.tri @ np.eye(3), Model.of(t).tri, atol=1e-5)


def as_usd(path, t, inside=""):
    """Centimetres, y up, scaled by 2 in an Xform; `inside`: more text in its root prim."""
    t = np.stack([t[..., 0], t[..., 2], -t[..., 1]], -1) * 50
    row = lambda v: ", ".join(map(str, v))
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "Boat"
    metersPerUnit = 0.01
    upAxis = "Y"
)
def Xform "Boat"
{{
    {inside}
    def Xform "body"
    {{
        double3 xformOp:scale = (2, 2, 2)
        uniform token[] xformOpOrder = ["xformOp:scale"]
        def Mesh "skin"
        {{
            int[] faceVertexCounts = [{row([3] * len(t))}]
            int[] faceVertexIndices = [{row(range(3 * len(t)))}]
            point3f[] points = [{row("({:.5f}, {:.5f}, {:.5f})".format(*p) for p in t.reshape(-1, 3))}]
        }}
        def Mesh "helper"
        {{
            uniform token purpose = "guide"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (900, 0, 0), (0, 900, 0)]
        }}
    }}
}}
''')


def has_pxr():
    return subprocess.run([sys.executable, "-c", "import pxr"], capture_output=True).returncode == 0


def test_usd_is_read_in_a_process_of_its_own(tmp_path):
    """pxr in the process that starts Isaac breaks Isaac: its renderer finds two of them (31 Dec 2026)."""
    as_usd(tmp_path / "a.usda", wigley(stations=41, rows=8))
    before = "pxr" in sys.modules
    if not has_pxr():
        with pytest.raises(ModelError, match="as in Isaac's Python"):
            Model.load(tmp_path / "a.usda", "cm", up="y")
        pytest.skip("no pxr here: the reading itself was not tested")
    m = Model.load(tmp_path / "a.usda", "cm", up="y")
    np.testing.assert_allclose(m.tri, Model.of(wigley(stations=41, rows=8)).tri, atol=1e-5)
    assert m.says["plain"] and m.faults() == [] and ("pxr" in sys.modules) == before
    assert "its unit is cm" in Model.load(tmp_path / "a.usda", "m", up="y").faults()[0]
    as_usd(tmp_path / "b.usda", wigley(stations=11, rows=4), 'def PhysicsFixedJoint "j" {\n    }')
    assert not Model.load(tmp_path / "b.usda", "cm", up="y").says["plain"]
    (tmp_path / "c.usda").write_text("#usda 1.0\nnonsense")
    with pytest.raises(ModelError, match="cannot be read"):
        Model.load(tmp_path / "c.usda")


def test_each_line_meets_a_closed_surface_an_even_number_of_times():
    """Also where lines pass exactly through corners and edges."""
    a, b = np.meshgrid(np.linspace(0, np.pi, 17), np.linspace(0, 2 * np.pi, 33)[:-1], indexing="ij")
    p = np.round(np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3) * 8) / 8
    at = lambda i, k: i * 32 + k % 32
    t = tri(p, [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(16) for k in range(32)])
    line, z, up = _lines(t, (-1 - 1 / 16, -1 - 1 / 16), np.array([1 / 8, 1 / 8]), (17, 17))       # lines on every multiple of 1/8
    n = np.bincount(line, minlength=289)
    assert (n % 2 == 0).all() and n.sum() > 300
    assert (np.bincount(line, np.where(up, 1, -1)) == 0).all()


# ---- what goes wrong with models

FACE = dict(aft=(0, 1), ahead=(2, 3), right=(4, 5), left=(6, 7), below=(8, 9), above=(10, 11))
without = lambda *names: np.delete(box(4, 2, 1), [i for n in names for i in FACE[n]], 0)


def test_what_a_model_that_is_not_closed_does():
    want = float_hull(Model.of(box(4, 2, 1)), 2460.0)
    for t in (without("left"), without("aft"), without("above"), box(4, 2, 1)[:, ::-1]):        # a side, the stern, the deck; inside out
        m = Model.of(t)
        got = float_hull(m, 2460.0)
        assert m.faults() == []
        np.testing.assert_allclose(np.array(got.hull.table), np.array(want.hull.table), atol=0.01)
    assert Model.of(without("left")).open_edges() == 4 and Model.of(box(4, 2, 1)).open_edges() == 0
    assert got.hollow == 0 and float_hull(Model.of(without("above")), 2460.0).hollow == pytest.approx(8, rel=0.02)
    for t in (without("below"), np.delete(box(4, 2, 1), 8, 0)):
        (said,) = Model.of(t).faults()
        assert "not closed" in said and "Make Manifold" in said and "floats_on" in said
    hole = np.concatenate([without("below"), box(4, 2, 0)[8:10] * [1, 0.45, 1], box(4, 2, 0)[8:10] * [1, 0.45, 1] + [0, 1.1, 0]])
    assert "not closed" in Model.of(hole).faults()[0]                                             # a slot of 0.2 m along the keel


def test_an_open_boat_is_dry_up_to_the_lowest_place_of_its_edge():
    """A box without a deck, its side cut down to 0.6 m over one metre: water runs in there."""
    skin = [without("above")[:6], without("above")[8:10]]                                         # no left side
    skin += [box(1.5, 0, 1, (0, 2, 0))[6:8], box(1, 0, 0.6, (1.5, 2, 0))[6:8], box(1.5, 0, 1, (2.5, 2, 0))[6:8]]
    f = float_hull(Model.of(np.concatenate(skin)), 2460.0)
    assert f.hull.draft == pytest.approx(0.3, rel=2e-3) and np.array(f.hull.table)[:, 4].max() == pytest.approx(0.3, abs=0.02)
    assert f.edge == pytest.approx(0.3, abs=0.02)


def test_what_stands_on_the_deck_keeps_no_water_out():
    """A roof on a thin post: the same columns as without. Only the wind sees it. A closed case on the deck does keep water out."""
    plain = float_hull(Model.of(box(4, 2, 1)), 2460.0, com=(0, 0, 0.5)).hull
    more = [box(3, 1.8, 0.05, (0.5, 0.1, 2.0)), box(0.04, 0.04, 1.1, (0.6, 0.2, 0.95))]
    got = float_hull(Model.of(np.concatenate([box(4, 2, 1), *more])), 2460.0, com=(0, 0, 0.5)).hull
    np.testing.assert_allclose(np.array(got.table), np.array(plain.table), atol=0.01)
    assert got.windage.side_area == pytest.approx(4 * 0.7 + 3 * 0.05 + 0.04, rel=0.02)
    case = float_hull(Model.of(np.concatenate([box(4, 2, 1), box(1, 1, 0.5, (1, 0.5, 1.0))])), 2460.0).hull
    assert np.array(case.table)[:, 4].max() == pytest.approx(1.2, abs=0.01)


def test_a_part_whose_faces_look_the_wrong_way():
    """A deck wider than the hull, drawn as two sheets, its underside turned round: no hole, and it begins at its underside."""
    wide = box(4, 3, 0.1, (0, -0.5, 0.9))[8:]                               # the two sheets alone
    wide[:2] = wide[:2, ::-1]
    m = Model.of(np.concatenate([box(4, 2, 1), wide]))
    f = float_hull(m, 2460.0)
    dry = np.array(f.hull.table)[np.array(f.hull.table)[:, 3] > 0]
    assert m.faults() == [] and f.hull.draft == pytest.approx(0.3, rel=5e-3)
    assert dry[:, 2].sum() == pytest.approx(4, rel=0.02) and dry[:, 3] == pytest.approx(0.6, abs=0.01) and dry[:, 4] == pytest.approx(0.7, abs=0.01)


@pytest.mark.parametrize("change, says", [
    (lambda t: t * 1000, "another unit. Try mm"),
    (lambda t: t[..., [1, 0, 2]] * [1, -1, 1], "wider than long"),
    (lambda t: t[..., [0, 2, 1]] * [1, 1, -1], "lies on its side"),
    (lambda t: t * [1, 1, 0], "flat"),
])
def test_a_model_that_stands_wrong_is_told_so(change, says):
    (said,) = Model.of(change(wigley(stations=41, rows=8))).faults()
    assert says in said


def test_weights_that_cannot_be():
    m = Model.of(box(4, 2, 1))
    with pytest.raises(ModelError, match="it sinks.*8200 kg, not 9000"):
        float_hull(m, 9000.0)
    with pytest.raises(ModelError, match="hardly touches the water"):
        float_hull(m, 10.0)


def test_files_that_cannot_be_read(tmp_path):
    for name, text, says in (("a.obj", "v 0 0 zero", "cannot be read"), ("b.obj", "v 0 0 0", "no surface"), ("c.dae", "", "OBJ, STL and USD"),
                             ("d.stl", "solid\nvertex 1 2 3\n", "damaged"), ("e.obj", "v 0 0 0\nf 1 2 3", "cannot be read")):
        (tmp_path / name).write_text(text)
        with pytest.raises(ModelError, match=says):
            Model.load(tmp_path / name)
    with pytest.raises(ModelError, match="no file"):
        Model.load(tmp_path / "none.obj")
    with pytest.raises(ModelError, match="same axis"):
        as_obj(tmp_path / "f.obj", box(1, 1, 1))
        Model.load(tmp_path / "f.obj", ahead="x", up="-x")


def test_formula_hulls_know_nothing_of_all_this():
    """The columns and drag of the hull every policy was trained on."""
    g = HullGeometry(EGO)
    assert g.mass == pytest.approx(4534.838858475625, rel=1e-14) and g.num_columns == 28
    lin, quad = derived_coefficients(g, DampingCfg())
    assert quad == [0.5 * 1025.0 * c * a for c, a in zip((0.05, 1.0, 1.0), (2.72 * 1.0, 6.1 * 1.0, 6.1 * 2.72))] + [
        1025.0 * 1.0 / 64.0 * v for v in (6.1 * 2.72**4, 2.72 * 6.1**4, 1.0 * 6.1**4)]
    assert replace(EGO, columns=(4, 2)).shape == "wigley" and FINE == (512, 256) and HullCfg().shape == "wigley"
