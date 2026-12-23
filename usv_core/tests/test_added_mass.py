"""Added mass, wave making and slams (added_mass.py) against Lamb, Ursell/Frank, tank tests and a CFD wedge drop."""

import math

import numpy as np
import pytest
import torch

from tests.sim6dof import EGO, KW, Boats
from usv_core import (AddedMass, AddedMassCfg, BodyState, ColumnBuoyancy, Composite, DampingCfg, FlatWater, HullCfg,
                      HullGeometry, HydroDamping, ModelContext, SineWaveField, Wrench, ZeroModel, sea_state,
                      without_heave_pitch)
from usv_core.added_mass import ellipsoid_ratios, pile_up, section_coefficients
from usv_core.conventions import body_to_world
from usv_core.spectrum import WaveComponents

G = 9.81
# Journee 1992, TU Delft report 909, hull III: length 3 m, beam 0.3, draft 0.1875, KG 0.17, plain parabolic sections
WIGLEY_III = HullCfg(length=3.0, beam=0.3, draft=0.1875, freeboard=0.3, columns=(24, 6), com=(0.0, 0.0, -0.0175),
                     a2=0.2, density=1000.0)


def state(z=0.0, pitch=0.0, vel=(0.0, 0.0, 0.0), spin=(0.0, 0.0, 0.0)):
    t = lambda v: torch.tensor([v], **KW)
    return BodyState(t([0.0, 0.0, z]), t([0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)]), t(vel), t(spin))


def head_sea(length, froude, ratios, amp):
    """One regular head sea per wavelength ratio. (sea, boat speed, wave number, encounter frequency)"""
    k = 2 * math.pi / (torch.tensor(ratios, **KW) * length)
    n, w = len(ratios), torch.sqrt(G * k)
    one, col = torch.ones(n, **KW), lambda v: v.reshape(n, 1)
    sea = SineWaveField.from_components(WaveComponents(
        amp=col(amp * one), omega=col(w), k=col(k), direction=col(math.pi * one), cos_dir=col(-one), sin_dir=col(0 * one),
        phase=col(0 * one), hs=one, tp=one, heading=one, spread_s=one))
    speed = froude * math.sqrt(G * length)
    return sea, speed, k, w + k * speed


def tow(hull, froude, ratios, added_mass=True, amp=0.011, dt=1 / 120, seconds=24.0):
    """Heave / wave height and pitch x length / (2 pi x wave height) of a hull towed into regular waves, free in both."""
    geo = HullGeometry(hull)
    sea, U, k, we = head_sea(hull.length, froude, ratios, amp)
    drag = without_heave_pitch(geo, DampingCfg()) if added_mass else DampingCfg()
    model = Composite([ColumnBuoyancy(geo), HydroDamping(geo, drag)])
    model = AddedMass(geo, model) if added_mass else model
    n, o = len(ratios), torch.zeros(len(ratios), **KW)
    z, th, vz, q, sums, count = o, o, o, o, torch.zeros(4, n, **KW), o
    for i in range(int(seconds / dt)):
        t = i * dt
        s = BodyState(torch.stack([o + U * t, o, z + hull.com[2]], -1), torch.stack([o, torch.sin(th / 2), o, torch.cos(th / 2)], -1),
                      torch.stack([o + U, o, vz], -1), torch.stack([o, q, o], -1))
        w = model(s, ModelContext(t=t, dt=dt, sea=sea))
        vz, q = vz + (w.force[:, 2] / geo.mass - G) * dt, q + w.torque[:, 1] / geo.inertia()[1] * dt
        z, th = z + vz * dt, th + q * dt
        late = (seconds - t) < torch.floor(10 * we / (2 * math.pi)) * 2 * math.pi / we            # whole periods
        sums = sums + torch.stack([z * torch.cos(we * t), z * torch.sin(we * t), th * torch.cos(we * t), th * torch.sin(we * t)]) * late
        count = count + late
    a, b, c, d = 2 * sums / count / amp
    return a.hypot(b).tolist(), (c.hypot(d) * hull.length / (2 * math.pi)).tolist()


def test_three_dimensional_share_is_lambs():
    heave, pitch = ellipsoid_ratios(2.0002, 2.0, 1.0)                  # a sphere: half the water it displaces; strips say all
    assert heave == pytest.approx(0.5, rel=2e-3)
    assert pitch == pytest.approx(0.0, abs=1e-3)                       # spinning a sphere moves no water
    assert ellipsoid_ratios(400.0, 2.0, 1.0)[0] == pytest.approx(1.0, rel=2e-3)                   # a long cylinder
    # a flat disc, 8/3 rho a^3 broadside and 16/45 rho a^5 turning (Lamb art. 102, 108), over strips' 4/3 pi and 4/15 pi
    heave, pitch = ellipsoid_ratios(2.0, 1.99999, 1e-3)
    assert heave == pytest.approx(2 / math.pi, rel=5e-3)
    assert pitch == pytest.approx(4 / (3 * math.pi), rel=5e-3)


def test_section_waves_match_the_half_circle_and_the_energy_they_carry():
    a = np.linspace(0, math.pi / 2, 31)
    y, z = np.sin(a), -np.cos(a)
    full = 1000 * math.pi / 2
    m, _ = section_coefficients(y, z, math.sqrt(G * 0.8), 1000.0, G)
    assert m / full == pytest.approx(0.60, abs=0.02)                   # the well known minimum near w^2 a / g = 0.8 (Ursell 1949)
    nu = 0.05                                                          # long waves: height ratio 2 nu a x e^(...) -> N
    _, n = section_coefficients(y, z, math.sqrt(G * nu), 1000.0, G)
    assert math.sqrt(n * (G * nu) ** 1.5 / (1000 * G * G)) == pytest.approx(2 * nu, rel=0.15)


@pytest.mark.parametrize("beam, mass, damping", [(0.3, (0.417, 0.408, 0.450), (1.712, 1.464, 1.051)),     # tables 2-III, 2-IV
                                                 (0.6, (0.951, 0.944, 1.001), (2.716, 2.387, 1.758))])    # Fn 0.2, 25 mm
def test_heave_coefficients_match_the_forced_oscillation_tests(beam, mass, damping):
    L, T, B = 3.0, 0.1875, beam
    x = (np.arange(12) + 0.5) / 12 * L - L / 2
    u = np.cos(np.linspace(0, math.pi / 2, 25))
    b = HullCfg(length=L, beam=B, draft=T, a2=0.2).breadth(x)
    displaced = 1000 * 2 / 3 * T * b.sum() * L / 12
    for w, m, n in zip((3.89, 4.43, 5.53), mass, damping):
        both = np.array([section_coefficients(v / 2 * (1 - u * u), -u * T, w * math.sqrt(G / L), 1000.0, G) for v in b]).sum(0) * L / 12
        assert both[0] / displaced == pytest.approx(m, rel=0.1)
        assert both[1] / displaced / math.sqrt(G / L) == pytest.approx(n, rel=0.12)


def test_heave_and_pitch_in_head_waves_match_the_tank():
    """Table 8-III at Froude 0.4 (our boat's 3 m/s), both wave heights averaged. Without the water's inertia the answer at one
    hull length is 1.9 and the peak sits at 1.1 hull lengths."""
    heave, pitch = tow(WIGLEY_III, 0.4, [1.0, 1.25, 1.3, 1.75, 2.0])
    assert heave[0] == pytest.approx(0.585, rel=0.2)
    assert max(heave) == pytest.approx(2.16, rel=0.2)
    assert max(pitch) == pytest.approx(1.75, rel=0.2)
    assert heave[3:] == pytest.approx([1.295, 1.18], rel=0.1)
    old, _ = tow(WIGLEY_III, 0.4, [1.0], added_mass=False)
    assert old[0] > 1.5


def test_a_falling_wedge_is_stopped_as_hard_as_in_the_cfd_study():
    """37 deg, 0.2 m wide, 4.6842 kg/m, 3.07 m/s: 126.66 m/s2 (Lu et al., arXiv 2211.12290)."""
    half = math.tan(math.radians(37)) * 0.1
    geo = HullGeometry(HullCfg(shape="wedge", length=1.0, beam=0.2, draft=half, freeboard=0.2, columns=(2, 40), density=1000.0))
    for dt in (1e-4, 1e-3):
        model = AddedMass(geo, ColumnBuoyancy(geo), mass=4.6842, pitch_inertia=1e3)
        z, v, top = half, -3.07, 0.0
        while z > 0:
            a = float(model(state(z, vel=(0.0, 0.0, v)), ModelContext(dt=dt)).force[0, 2]) / 4.6842 - G
            top, v = max(top, a), v + a * dt
            z += v * dt
        assert top == pytest.approx(126.66, rel=0.15)
        assert v < 0                                                   # slowed, never thrown back
    assert pile_up(np.radians([0.0, 37.0, 60.0])) == pytest.approx([math.pi / 2, 1.13, 1.0], abs=0.01)


class Held(ZeroModel):
    """Just enough lift to carry the boat."""

    def __init__(self, geo):
        self.weight = geo.mass * geo.cfg.gravity                       # 9.80665; engines use 9.81, which is 0.03 %

    def wrench(self, s, ctx):
        f = torch.zeros(s.num_envs, 3, **KW)
        f[:, 2] = self.weight
        return Wrench(f, torch.zeros_like(f))


def test_gravity_counts_once_and_a_boat_at_rest_feels_nothing():
    geo = HullGeometry(EGO)
    w = AddedMass(geo, Held(geo)).wrench(state(EGO.com[2]), ModelContext(dt=1 / 120))
    assert float(w.force[0, 2]) == pytest.approx(geo.mass * geo.cfg.gravity, rel=1e-9)
    flying = state(5.0, vel=(0.0, 0.0, -2.0))                          # in the air there is no water to move
    assert AddedMass(geo, ZeroModel()).wrench(flying, ModelContext(dt=1 / 120)).force.abs().max() < 1e-6


def test_a_push_is_shared_with_the_water():
    """Extra lift F on a still boat: acceleration F / (M + A), so an engine that knows M only must be handed M F / (M + A)."""
    geo = HullGeometry(EGO)
    m = AddedMass(geo, Held(geo))
    m.model.weight += 1000.0
    f = float(m.wrench(state(EGO.com[2]), ModelContext(dt=1 / 120)).force[0, 2]) - geo.mass * geo.cfg.gravity
    water = m._k["m"].sum()
    assert water > geo.mass                                            # more water than boat: a lagged version would blow up
    assert f == pytest.approx(1000 * geo.mass / (geo.mass + water), rel=1e-6)


def test_moving_ahead_with_the_bow_up_gives_the_munk_moment_and_no_lift():
    geo = HullGeometry(EGO)
    m = AddedMass(geo, Held(geo))
    m._k["waves"] = 0 * m._k["waves"]                                  # no wave making: an ideal fluid
    U, w = 3.0, 0.2                                                    # ahead, and sinking along the hull's own vertical
    out = m.wrench(state(EGO.com[2], vel=(U, 0.0, -w)), ModelContext(dt=0.0))
    k = m._k
    water, turn = (k["slow"] * k["x"] ** 0).sum(), geo.inertia()[1] + (k["m"] * k["x"] ** 2).sum()
    assert abs(float(out.force[0, 2]) / (geo.mass * geo.cfg.gravity) - 1) < 1e-6
    assert float(out.torque[0, 1]) == pytest.approx(-U * w * water * geo.inertia()[1] / turn, rel=0.05)


def test_floats_level_in_calm_water_and_stops_bobbing():
    b = Boats(1, torch.zeros(1, **KW), torch.zeros(1, **KW), added_mass=AddedMassCfg())
    b.pos[:, 2] += 0.1
    for _ in range(30 * 12):
        b.step(lambda s: torch.zeros(1, 2, **KW))
    assert float(b.pos[0, 2]) == pytest.approx(EGO.com[2], abs=2e-3)   # at its design draft
    assert b.quat[0, :2].abs().max() < 1e-4
    assert b.vel.abs().max() < 1e-3


def test_rough_water_at_the_engines_step_agrees_with_a_finer_one():
    """SS5 head seas, 3 m/s, float32: nothing blows up, and 120 Hz gives the motion 360 Hz gives."""
    n = 8
    geo = HullGeometry(EGO, dtype=torch.float32)
    sea = SineWaveField(sea_state(5, period="wind"), n, seed=4)
    runs = []
    for dt in (1 / 120, 1 / 360):
        m = AddedMass(geo, Composite([ColumnBuoyancy(geo), HydroDamping(geo, without_heave_pitch(geo, DampingCfg()))]))
        z, vz, th, q = (torch.zeros(n) for _ in range(4))
        track, o = [], torch.zeros(n)
        for i in range(int(6 / dt)):
            s = BodyState(torch.stack([o + 3 * i * dt, o, z - 0.1], -1), torch.stack([o, torch.sin(th / 2), o, torch.cos(th / 2)], -1),
                          torch.stack([o + 3, o, vz], -1), torch.stack([o, q, o], -1))
            w = m(s, ModelContext(t=i * dt, dt=dt, sea=sea))
            vz, q = vz + (w.force[:, 2] / geo.mass - G) * dt, q + w.torque[:, 1] / geo.inertia()[1] * dt
            z, th = z + vz * dt, th + q * dt
            if i % round(1 / 30 / dt) == 0:
                track.append(torch.stack([z, th]))
        runs.append(torch.stack(track))
    assert runs[0].isfinite().all() and runs[0][:, 1].abs().max() < 1.0
    assert (runs[0] - runs[1]).std() < 0.05 * runs[1].std()


def test_memory_belongs_to_each_boat():
    geo = HullGeometry(EGO)
    s = BodyState(torch.zeros(3, 3, **KW), torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3, **KW),
                  torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, -0.5]], **KW), torch.zeros(3, 3, **KW))
    m, ctx = AddedMass(geo, ZeroModel()), ModelContext(dt=1 / 120)
    first = m(s, ctx).force
    second = m(s, ctx).force
    assert not torch.allclose(first, second)
    m.reset(torch.tensor([1]))
    third = m(s, ctx).force
    assert torch.equal(third[1], first[1]) and not torch.allclose(third[0], first[0])
    one = AddedMass(geo, ZeroModel())(BodyState(s.pos[2:], s.quat[2:], s.lin_vel[2:], s.ang_vel[2:]), ctx).force
    assert torch.allclose(one[0], first[2], rtol=1e-12)


def test_a_flat_bottom_is_refused():
    with pytest.raises(ValueError):
        AddedMass(HullGeometry(HullCfg(shape="box")), ZeroModel())


def test_a_boat_that_buries_its_bow_comes_back_up():
    """Surfing at 7 m/s, bow 30 deg down and 1.4 m under, as a boat that went on to turn over in SS4 did. With the wave making and
    the stern's momentum of a hull that cuts the surface, it dived to 4 m and stood at 52 deg."""
    b = Boats(1, torch.zeros(1, **KW), torch.zeros(1, **KW), added_mass=AddedMassCfg())
    b.quat = torch.tensor([[0.02, math.sin(math.radians(15)), 0.0, math.cos(math.radians(15))]], **KW)
    b.pos[0, 2], b.vel = -1.4, body_to_world(b.quat, torch.tensor([[7.0, 0.0, 1.7]], **KW))
    up, deepest = 1.0, 0.0
    for _ in range(30 * 8):
        b.step(lambda s: torch.zeros(1, 2, **KW))
        up, deepest = min(up, 1 - 2 * float(b.quat[0, 0] ** 2 + b.quat[0, 1] ** 2)), min(deepest, float(b.pos[0, 2]))
    assert deepest > -2.5 and up > math.cos(math.radians(42))
    assert float(b.pos[0, 2]) == pytest.approx(EGO.com[2], abs=0.05)


def test_a_boat_under_water_keeps_its_buoyancy_at_any_tilt():
    geo = HullGeometry(EGO)
    whole = float((geo.top - geo.bottom) @ geo.area) * 1025 * geo.cfg.gravity
    for pitch in (0.0, 0.5, 1.0, 1.4):
        s, ctx = state(-9.0, pitch), ModelContext()
        assert float(ColumnBuoyancy(geo, slanted=True)(s, ctx).force[0, 2]) == pytest.approx(whole, rel=1e-3)
        assert float(ColumnBuoyancy(geo)(s, ctx).force[0, 2]) == pytest.approx(whole * math.cos(pitch), rel=1e-3)


def test_off_leaves_the_old_boat_untouched_to_the_bit():
    for hull in (EGO, HullCfg(length=60.0, beam=10.0, draft=4.0, columns=(16, 4))):
        x = torch.linspace(-0.6, 0.6, 1001, **KW) * hull.length
        assert torch.equal(hull.breadth(x) / 2, (hull.beam / 2) * (1 - (2 * x / hull.length) ** 2))     # the formula before a2
    plain = Boats(1, torch.zeros(1, **KW), torch.zeros(1, **KW))
    assert type(plain.model) is Composite and torch.equal(plain.model.models["d"].quadratic, HydroDamping(plain.geo).quadratic)


def test_the_box_drag_keeps_its_other_axes():
    geo = HullGeometry(EGO)
    old, new = HydroDamping(geo, DampingCfg()), HydroDamping(geo, without_heave_pitch(geo, DampingCfg()))
    keep = [0, 1, 3, 5]
    assert torch.equal(old.quadratic[keep], new.quadratic[keep]) and torch.equal(old.linear[keep], new.linear[keep])
    assert new.quadratic[[2, 4]].abs().sum() == 0 and new.linear[[2, 4]].abs().sum() == 0


def test_motion_agrees_with_the_other_questions_a_sea_answers():
    sea = SineWaveField(sea_state(4), 2, dtype=torch.float64, seed=1)
    p = torch.tensor([[[1.0, 2.0, -0.4], [-3.0, 0.5, -1.0], [0.0, 0.0, 0.3]]] * 2, **KW)
    for s, pts in ((sea, p), (sea.select([1, 0, 1]), p[:1].expand(3, -1, -1))):
        h, felt, v, a = s.motion(pts, 2.0)
        assert torch.allclose(h, s.height(pts[..., :2], 2.0)) and torch.allclose(v, s.velocity(pts, 2.0))
        h2, felt2, v2, a2 = super(SineWaveField, sea).motion(p, 2.0)   # the general answer, by differences
    h, felt, v, a = sea.motion(p, 2.0)
    assert torch.allclose(a, a2, atol=1e-4) and torch.allclose(felt, felt2, atol=2e-3)
    assert (felt[:, 2] - h[:, 2]).abs().max() == 0                     # at the surface and above it: nothing has faded
    assert all(float(x.abs().max()) == 0 for x in FlatWater(2).motion(p, 0.0))
