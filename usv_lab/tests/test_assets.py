"""Generated Wigley visual hull: right size, right volume, closed, written once. No Isaac needed.

    python3 -m pytest usv_lab/tests/test_assets.py
"""

import importlib.util
import math
from pathlib import Path

spec = importlib.util.spec_from_file_location("assets", Path(__file__).resolve().parents[1] / "usv_lab" / "assets.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class Hull:
    def __init__(self, length, beam, draft, freeboard, com, bow_freeboard=None):
        self.length, self.beam, self.draft, self.freeboard, self.com = length, beam, draft, freeboard, com
        self.bow_freeboard = bow_freeboard


def analytic_volume(L, B, T, F):
    """Wigley below the waterline: Cb = 4/9, so 4/9 L B T. Above it: the waterline area (2/3 L B) times F."""
    return 4 / 9 * L * B * T + 2 / 3 * L * B * F


def test_volume_matches_the_formula_for_ego_and_tanker():
    for L, B, T, F in ((6.10, 2.72, 0.6, 0.4), (60.0, 10.0, 4.0, 3.0)):
        pts, quads = assets.wigley_mesh(L, B, T, F, stations=81, depth_rows=16)
        assert math.isclose(assets.mesh_volume(pts, quads), analytic_volume(L, B, T, F), rel_tol=0.01)


def test_size_and_centre_of_mass_offset():
    L, B, T, F, com = 60.0, 10.0, 4.0, 3.0, (0.0, 0.0, -0.5)
    pts, _ = assets.wigley_mesh(L, B, T, F, com)
    xs, ys, zs = zip(*pts)
    assert math.isclose(max(xs) - min(xs), L) and math.isclose(max(ys) - min(ys), B)
    assert math.isclose(min(zs), -T - com[2]) and math.isclose(max(zs), F - com[2])     # keel and deck about the CoM


def test_every_edge_is_shared_by_two_faces():
    """Closed surface: each undirected edge between distinct points appears exactly twice."""
    pts, quads = assets.wigley_mesh(6.1, 2.72, 0.6, 0.4)
    count = {}
    for q in quads:
        for a, b in zip(q, q[1:] + q[:1]):
            if pts[a] != pts[b]:
                key = tuple(sorted((pts[a], pts[b])))
                count[key] = count.get(key, 0) + 1
    assert set(count.values()) == {2}


def test_usd_file_written_once_and_parsable(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "CACHE", tmp_path)
    p = Path(assets.wigley_usd(Hull(6.1, 2.72, 0.6, 0.4, (0.0, 0.0, -0.1))))
    text = p.read_text()
    assert text.startswith("#usda 1.0") and 'defaultPrim = "Hull"' in text
    n_faces = text.count("4, ") + 1                                      # faceVertexCounts entries
    assert n_faces > 100
    mtime = p.stat().st_mtime_ns
    assert assets.wigley_usd(Hull(6.1, 2.72, 0.6, 0.4, (0.0, 0.0, -0.1))) == str(p) and p.stat().st_mtime_ns == mtime


def test_raised_bow_is_drawn_where_the_physics_puts_it(tmp_path, monkeypatch):
    """Deck edge on HullCfg's own line at every station, hull below the waterline untouched, right extra volume, its own
    cached file."""
    from usv_core import HullCfg

    L, B, T, F, bow = 6.10, 2.72, 0.60, 0.40, 0.97
    cfg = HullCfg(length=L, beam=B, draft=T, freeboard=F, bow_freeboard=bow)
    flat, _ = assets.wigley_mesh(L, B, T, F, stations=81, depth_rows=16)
    pts, quads = assets.wigley_mesh(L, B, T, F, stations=81, depth_rows=16, bow_freeboard=bow)
    for (x, y, z), (x0, y0, z0) in zip(pts, flat):
        assert (x, y) == (x0, y0)
        assert math.isclose(z, F + cfg.bow_rise(x)) if z0 == F else z == z0
    assert math.isclose(max(z for *_, z in pts), bow)                                      # the stem head
    want = analytic_volume(L, B, T, F) + (bow - F) * B * L / 15                            # integral of b(x) (2x/L)^2, fore half
    assert math.isclose(assets.mesh_volume(pts, quads), want, rel_tol=0.01)

    monkeypatch.setattr(assets, "CACHE", tmp_path)
    low = assets.wigley_usd(Hull(L, B, T, F, (0.0, 0.0, -0.1)))
    high = assets.wigley_usd(Hull(L, B, T, F, (0.0, 0.0, -0.1), bow))
    assert low != high and "(3.05000, 1.36000, 1.07000)" in Path(high).read_text()         # extent: stem about the CoM
