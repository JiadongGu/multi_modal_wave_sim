"""Planing hull and lift (hull.py "planing", planing.py) against closed forms, Savitsky's formulas and Fridsma's towing tank."""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.sim6dof import EGO, KW, Boats
from usv_core import (AddedMass, AddedMassCfg, BodyState, ColumnBuoyancy, Composite, DampingCfg, HullCfg, HullGeometry,
                      HydroDamping, ModelContext, PlaningCfg, SineWaveField, ZeroModel, sea_state, without_heave_pitch)
from usv_core.conventions import body_to_world
from usv_core.planing import savitsky

G = 9.80665
ON = AddedMassCfg(planing=PlaningCfg())
# a light 4.8 m V-bottomed boat, floating level: the centre of mass over the centre of buoyancy
LIGHT = HullCfg(shape="planing", length=4.8, beam=1.8, draft=0.30, freeboard=0.60, deadrise=20.0, columns=(16, 6))
LIGHT = replace(LIGHT, com=(HullGeometry(LIGHT).center_of_buoyancy[0], 0.0, 0.15))


def wrapped(geo, cfg=ON, **kw):
    drag = HydroDamping(geo, without_heave_pitch(geo, DampingCfg()))
    return AddedMass(geo, Composite({"b": ColumnBuoyancy(geo, slanted=True), "d": drag}), cfg, **kw)


@pytest.mark.parametrize("draft", [0.12, 0.3])                          # chines dry, chines wet
def test_a_planing_hull_displaces_what_its_lines_say(draft):
    c = HullCfg(shape="planing", length=5.0, beam=1.0, draft=draft, freeboard=0.625 - draft, deadrise=20.0, columns=(16, 6))
    g, tan = HullGeometry(c), math.tan(math.radians(20))
    x = np.linspace(-2.5, 2.5, 100_001)
    h, wide = np.maximum(draft - c.keel_rise(x), 0), c.chine(x)
    chine = wide / 2 * tan
    area = np.where(h < chine, h * h / tan, wide * (h - chine / 2))     # triangle, or triangle and box
    volume = np.trapezoid(area, x)
    assert g.volume == pytest.approx(volume, rel=0.015)
    assert g.center_of_buoyancy[0] == pytest.approx(np.trapezoid(area * x, x) / volume, abs=0.03)
    assert g.waterplane_area == pytest.approx(np.trapezoid(c.breadth(x), x), rel=0.01)
    assert g.mass == pytest.approx(1025 * g.volume) and g.inertia()[1] == pytest.approx(g.mass * (0.25 * 5) ** 2)
    assert float(c.chine(-2.5)) == 1.0 and float(c.breadth(2.5)) == 0.0  # cut off aft, closed forward
    assert float(c.keel_rise(-2.5)) == 0.0 and float(c.keel_rise(2.5)) == pytest.approx(0.625)


def test_impossible_hulls_are_refused():
    for bad in (dict(deadrise=60.0), dict(deadrise=40.0, freeboard=0.1), dict(bow_length=9.0)):
        with pytest.raises(ValueError):
            HullCfg(shape="planing", **bad)


def test_planing_needs_a_cut_off_stern_and_the_columns():
    geo = HullGeometry(EGO)
    with pytest.raises(ValueError, match="cut-off stern"):
        AddedMass(geo, Composite([ColumnBuoyancy(geo)]), ON)
    geo = HullGeometry(LIGHT)
    with pytest.raises(ValueError, match="ColumnBuoyancy"):
        AddedMass(geo, Composite([ZeroModel()]), ON)


def held(beta, tau, lam, cv, cfg=PlaningCfg(froude=(0.0, 1e-6))):
    """(lift coefficient, centre / wetted length) of a hull 1 m wide held at trim tau, its keel wet over the length that gives a
    mean wetted length lam."""
    a, L, T = math.radians(tau), 5.0, 0.6
    keel = lam + math.tan(math.radians(beta)) / (2 * math.pi * math.tan(a))
    hull = HullCfg(shape="planing", length=L, beam=1.0, draft=T, freeboard=0.9, deadrise=beta, bow_length=0.4, columns=(40, 8),
                   com=(0.0, 0.0, -T), density=1000.0)
    geo = HullGeometry(hull)
    m = AddedMass(geo, Composite([ColumnBuoyancy(geo, slanted=True)]), AddedMassCfg(planing=cfg), mass=1e12, pitch_inertia=1e12)
    m.geo = copy.copy(geo)
    m.geo.cfg = replace(hull, gravity=0.0)                               # held still: nothing accelerates
    U = cv * math.sqrt(G)
    row = lambda *v: torch.tensor([v], **KW)
    w = m(BodyState(row(0, 0, (L / 2 - keel) * math.sin(a)), row(0, -math.sin(a / 2), 0, math.cos(a / 2)), row(U, 0, 0), row(0, 0, 0)),
          ModelContext(dt=0.0))
    square = float(w.force[0, 2]) * math.cos(a) - float(w.force[0, 0]) * math.sin(a)
    return float(w.force[0, 2]) / (500 * U * U), (L / 2 - float(w.torque[0, 1]) / square) / lam


@pytest.mark.parametrize("beta, tau, lam, cv", [(0, 6, 2, 3.0), (10, 4, 2, 1.0), (10, 10, 3, 2.0), (20, 4, 2, 3.0), (20, 6, 3, 2.0),
                                                (20, 12, 1.5, 6.0), (30, 8, 2, 2.0), (30, 5, 3, 6.0)])
def test_lift_and_its_centre_are_savitskys(beta, tau, lam, cv):
    lift, centre = savitsky(cv, tau, lam, beta)
    got = held(beta, tau, lam, cv)
    assert got[0] == pytest.approx(lift, rel=0.10)
    assert got[1] == pytest.approx(centre, abs=0.10)


def test_a_deep_stern_keeps_its_buoyancy_until_it_runs_dry():
    """4.5 t on a V bottom 2.72 m wide and 0.56 m deep: at 4 m/s it planes by its weight, but its stern is still wet
    (speed / sqrt(g x depth) = 1.7). Losing the buoyancy of a dry stern there would set it 10 cm down and 10 deg bow up."""
    c = HullCfg(shape="planing", length=6.1, beam=2.72, draft=0.56, freeboard=0.54, deadrise=18.0, columns=(16, 6))
    c = replace(c, com=(HullGeometry(c).center_of_buoyancy[0] - 0.15, 0.0, -0.05))
    trim, z, _ = tow(c, [0.0, 4.0, 8.0])
    assert 0.0 < float(z[1] - z[0]) < 0.08 and float(trim[1]) < 7.0
    assert float(z[2] - z[0]) > 0.12


def tow(hull, speeds, cfg=ON, seconds=10.0, dt=1 / 120):
    """(trim [deg], height [m]) of a boat towed in calm water at each speed, and the swing of the trim over the last 3 s."""
    geo, U = HullGeometry(hull), torch.tensor(speeds, **KW)
    m, o, late = wrapped(geo, cfg), 0 * U, []
    z, th, vz, q = o + hull.com[2], o, o, o
    for i in range(int(seconds / dt)):
        w = m(BodyState(torch.stack([U * i * dt, o, z], -1), torch.stack([o, torch.sin(th / 2), o, torch.cos(th / 2)], -1),
                        torch.stack([U, o, vz], -1), torch.stack([o, q, o], -1)), ModelContext(t=i * dt, dt=dt))
        vz, q = vz + (w.force[:, 2] / geo.mass - G) * dt, q + w.torque[:, 1] / geo.inertia()[1] * dt
        z, th = z + vz * dt, th + q * dt
        if i * dt > seconds - 3:
            late.append(-torch.rad2deg(th))
    late = torch.stack(late)
    return late.mean(0), z, late.amax(0) - late.amin(0)


def test_trim_and_rise_match_the_towing_tank():
    """Fridsma 1969 (Davidson Laboratory report 1275, fig. 11): deadrise 20 deg, 5 beams long, 0.608 b^3 of water displaced,
    centre of mass 65 % aft of the bow; Froude 0, 0.6, 0.9, 1.2, 1.5. The rise is low by up to 0.045 beam, as is Savitsky's own."""
    b = 0.2286
    hull = HullCfg(shape="planing", length=5 * b, beam=b, draft=0.2274 * b, freeboard=0.3976 * b, deadrise=20.0, columns=(16, 6),
                   com=(-0.15 * 5 * b, 0.0, 0.0666 * b), density=1000.0)
    assert HullGeometry(hull).volume / b**3 == pytest.approx(0.608, rel=0.01)
    trim, z, swing = tow(hull, [v * 0.2975 * math.sqrt(G * 5 * b) for v in (0, 2, 3, 4, 5)])
    assert trim.tolist() == pytest.approx([2.3, 4.95, 5.55, 5.75, 4.95], rel=0.2)
    assert ((z - z[0]) / b).tolist() == pytest.approx([0.0, 0.0, 0.043, 0.105, 0.135], abs=0.05)
    assert float(z[4] - z[0]) > 0.08 * b                                 # it does ride up
    assert swing.max() < 0.05                                            # and does not porpoise


def test_at_low_speed_the_forces_are_added_masss_own():
    geo = HullGeometry(LIGHT)
    n, g = 32, torch.Generator().manual_seed(0)
    q = torch.randn(n, 4, generator=g, **KW) * torch.tensor([0.1, 0.1, 1.0, 1.0])
    vel = torch.randn(n, 3, generator=g, **KW) * torch.tensor([0.4, 0.4, 1.0])
    s = BodyState(torch.randn(n, 3, generator=g, **KW) * 0.2, q / q.norm(dim=-1, keepdim=True), vel, 0.3 * torch.randn(n, 3, generator=g, **KW))
    ctx = ModelContext(dt=1 / 120)
    a, b = wrapped(geo)(s, ctx), wrapped(geo, AddedMassCfg())(s, ctx)
    ahead = s.lin_vel_body[:, 0] / math.sqrt(G * LIGHT.length)
    slow = ahead < 0.25                                                  # the speed that counts is along the hull
    assert slow.sum() > 20
    assert torch.allclose(a.force[slow], b.force[slow], rtol=1e-9) and torch.allclose(a.torque[slow], b.torque[slow], rtol=1e-9, atol=1e-6)


def test_floats_level_at_its_line():
    b = Boats(1, torch.zeros(1, **KW), torch.zeros(1, **KW), hull=LIGHT, added_mass=ON)
    b.pos[:, 2] += 0.05
    for _ in range(30 * 10):
        b.step(lambda s: torch.zeros(1, 2, **KW))
    assert float(b.pos[0, 2]) == pytest.approx(LIGHT.com[2], abs=3e-3)
    assert b.quat[0, :2].abs().max() < 5e-3


def test_rough_water_at_the_engines_step_agrees_with_a_finer_one():
    """SS3 wind sea from ahead at 5 m/s, 32 bit: finite, and 120 Hz gives the motion 480 Hz gives."""
    n, geo = 8, HullGeometry(LIGHT, dtype=torch.float32)
    sea, runs = SineWaveField(sea_state(3, period="wind"), n, seed=4), []
    for dt in (1 / 120, 1 / 480):
        m = wrapped(geo)
        z, vz, th, q = (torch.zeros(n) for _ in range(4))
        track, o = [], torch.zeros(n)
        for i in range(int(4 / dt)):
            s = BodyState(torch.stack([o + 5 * i * dt, o, z + 0.15], -1), torch.stack([o, torch.sin(th / 2), o, torch.cos(th / 2)], -1),
                          torch.stack([o + 5, o, vz], -1), torch.stack([o, q, o], -1))
            w = m(s, ModelContext(t=i * dt, dt=dt, sea=sea))
            vz, q = vz + (w.force[:, 2] / geo.mass - G) * dt, q + w.torque[:, 1] / geo.inertia()[1] * dt
            z, th = z + vz * dt, th + q * dt
            if i % round(1 / 30 / dt) == 0:
                track.append(torch.stack([z, th]))
        runs.append(torch.stack(track))
    assert runs[0].isfinite().all() and runs[0][:, 1].abs().max() < 1.0
    assert (runs[0] - runs[1]).std() < 0.1 * runs[1].std()


def test_a_fast_boat_that_buries_its_bow_comes_back_up():
    b = Boats(1, torch.zeros(1, **KW), torch.zeros(1, **KW), hull=LIGHT, added_mass=ON)
    b.quat = torch.tensor([[0.02, math.sin(math.radians(12)), 0.0, math.cos(math.radians(12))]], **KW)
    b.pos[0, 2], b.vel = -0.8, body_to_world(b.quat, torch.tensor([[7.0, 0.0, 1.0]], **KW))
    up = 1.0
    for _ in range(30 * 8):
        b.step(lambda s: torch.zeros(1, 2, **KW))
        up = min(up, 1 - 2 * float(b.quat[0, 0] ** 2 + b.quat[0, 1] ** 2))
    assert up > math.cos(math.radians(60)) and float(b.pos[0, 2]) == pytest.approx(LIGHT.com[2], abs=0.05)


def test_a_planing_boat_does_not_go_on_rolling():
    """Rolling at speed is resisted by the lift itself. With the box drag alone, boats that ran before the sea at 10-12 m/s rolled
    a little further each time until they were over."""
    late = []
    for speed, throttle in ((0.0, 0.0), (8.0, 0.4)):
        b = Boats(1, torch.zeros(1, **KW), torch.full((1,), speed, **KW), hull=LIGHT, added_mass=ON)
        b.omega[0, 0], rolls = 0.8, []
        for _ in range(30 * 4):
            b.step(lambda s: torch.tensor([[throttle, 0.0]], **KW))
            rolls.append(abs(2 * math.degrees(math.asin(float(b.quat[0, 0])))))
        assert max(rolls) > 3.0
        late.append(max(rolls[-45:]) / max(rolls))
    assert late[0] > 0.2 and late[1] < 0.2                               # at speed without that lift: 0.7
