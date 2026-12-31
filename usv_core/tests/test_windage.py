"""The wind's push on the boat (usv_core/windage.py), against the published formulas and simple balances.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_windage.py -q
"""

import math

import pytest
import torch

from .sim6dof import EGO, Boats
from usv_core import BodyState, HullGeometry, ModelContext, yaw_of
from usv_core.scenario import parse
from usv_core.weather import Weather, Wind, profile
from usv_core.windage import Windage

D = torch.float64
LOW = float(profile(torch.tensor(0.535, dtype=D)))

# (angle of the wind from the bow [deg]: along, to the lee side [N]; heel about the water line, turn [Nm]) at 10 m/s, 1.225 kg/m^3: computed with a line by line
# copy of MSS blendermann94.m, vessel 14 "speed boat", for AFw = 2.68, ALw = 5.64, sH = 0.535, sL = 0.03, Loa = 6.17
MSS = {0: (-90.2825, 0.0, 0.0, 0.0), 30: (-93.0424, 184.9883, 108.8656, 220.6943), 60: (-53.7180, 320.4092, 188.5608, 195.9330),
       90: (0.0, 310.9050, 182.9676, 9.3272), 135: (87.5973, 276.5198, 162.7319, -232.9024), 180: (98.4900, 0.0, 0.0, 0.0)}


def still(n=1, yaw=0.0, vel=(0.0, 0.0)):
    q = torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]] * n, dtype=D)
    return BodyState(torch.zeros(n, 3, dtype=D), q, torch.tensor([[*vel, 0.0]] * n, dtype=D), torch.zeros(n, 3, dtype=D))


def push(speed_here, from_deg, state=None):
    """(force, torque about the centre of mass) with a steady wind of this speed at the boat's own height."""
    wind = Wind(parse(f"wind: {{speed_ms: {speed_here / LOW}, from_deg: {from_deg}, gust_share: 0}}"), dtype=D)
    w = Windage(HullGeometry(EGO), wind).wrench(state or still(), ModelContext())
    return w.force[0], w.torque[0]


@pytest.mark.parametrize("deg", MSS)
@pytest.mark.parametrize("side", [1, -1])
def test_force_and_turn_as_published(deg, side):
    """side 1: wind from the right. The boat is then pushed to its left (+y), heels to the left and, with the wind from ahead, turns to the left."""
    along, lee, heel, turn = MSS[deg]
    f, m = push(10.0, side * deg)
    down = 0.1                                                                  # the centre of mass lies so far under the water line
    want_f = torch.tensor([along, side * lee, 0.0], dtype=D)
    want_m = torch.tensor([-side * (heel + down * lee), along * (0.646 + down), side * turn], dtype=D)
    torch.testing.assert_close(f, want_f, atol=2e-3, rtol=1e-4)
    torch.testing.assert_close(m, want_m, atol=2e-3, rtol=1e-4)


@pytest.mark.parametrize("n", [1, 2])
def test_a_boat_whose_attitude_is_part_of_isaacs_poses(n):
    """Isaac hands out columns 3 to 6 of [N, 7] poses. With one boat they lie in one piece, but not where complex numbers may lie: a CUDA error there."""
    poses = torch.cat([torch.zeros(n, 3, dtype=D), still(n, yaw=0.4).quat], 1)
    state = still(n)
    state.quat = poses[:, 3:]
    weather = Wind(parse("wind: {speed_ms: 9, from_deg: 30}"), n, dtype=D)
    here, own = (Windage(HullGeometry(EGO), weather).wrench(s, ModelContext()) for s in (state, still(n, yaw=0.4)))
    assert torch.equal(here.force, own.force) and torch.equal(here.torque, own.torque)


def test_it_turns_with_the_boat():
    """Boat and wind turned together: the same push, turned."""
    f0, m0 = push(8.0, 50.0)
    a = 0.7                                                                     # to the left; the scenario counts to the right
    f1, m1 = push(8.0, 50.0 - math.degrees(a), still(yaw=a))
    c, s = math.cos(a), math.sin(a)
    R = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=D)
    torch.testing.assert_close(f1, R @ f0)
    torch.testing.assert_close(m1, R @ m0)


def test_a_heeling_boat_feels_the_wind_by_where_its_bow_points():
    q = torch.nn.functional.normalize(torch.randn(50, 4, dtype=D, generator=torch.Generator().manual_seed(1)), dim=-1)
    s = BodyState(torch.zeros(50, 3, dtype=D), q, torch.zeros(50, 3, dtype=D), torch.zeros(50, 3, dtype=D))
    w = Windage(HullGeometry(EGO), Wind(parse("wind: {speed_ms: 10, from_deg: 30, gust_share: 0}"), 50, dtype=D))
    yaw, going = yaw_of(q), math.radians(150)
    torch.testing.assert_close(w.felt(s, 0.0, 10.0), 10 * torch.stack([torch.cos(going - yaw), torch.sin(going - yaw)], -1))


def test_a_boat_that_drifts_with_the_wind_feels_none():
    f, m = push(6.0, 90.0, still(vel=(0.0, 6.0)))
    assert f.abs().max() < 1e-9 and m.abs().max() < 1e-9
    f, _ = push(6.0, 0.0, still(vel=(4.0, 0.0)))                                # 6 m/s from ahead at 4 m/s ahead: 10 m/s
    assert float(f[0]) == pytest.approx(MSS[0][0], rel=1e-4)


def test_drift_with_engines_off_is_where_push_and_drag_balance():
    """Flat water, steady 12 m/s abeam. Drag across: (305 + 3050 v) v x the wet share (damping.py), push as above at the wind the boat still feels.
    Small craft at sea drift downwind at 2.5-6.5 % of the 10 m wind (skiffs to sport boats; Allen and Plourde 1999 as tabulated in
    OpenDrift's OBJECTPROP.DAT). Ours, deeper and with the drag of a box, stays under that on flat water: about 2 %."""
    s = parse("wind: {speed_ms: 12, from_deg: 90, gust_share: 0}\nsea: {height_m: 0, swell: yes}")
    b = Boats(1, torch.zeros(1, dtype=D), torch.zeros(1, dtype=D))
    b.model.models["wind"] = Windage(b.geo, Weather(s, 1, dtype=D).wind)
    # held at its heading: free, the pull across at the middle turns it slowly, which this balance does not have
    for _ in range(30 * 60):
        b.step(lambda st: torch.zeros(1, 2, dtype=D))
        b.omega[:, 2] = 0.0
    v = float(b.vel[0, 1])
    want = 0.5 * 1.225 * 0.9 * 5.64 * (12 * LOW - v) ** 2
    assert want == pytest.approx((305 + 3050 * v) * v, rel=0.06)
    assert 0.015 < v / 12 < 0.03


def test_no_wind_in_the_scenario_no_model():
    assert Weather(parse("sea: {swell: yes, height_m: 1, period_s: 6}"), 2).wind is None
