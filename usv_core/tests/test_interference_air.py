"""Haze and falling rain (interference_air.py): the law of each, and the streaks against a count of the drops.

Needs Warp; runs on the processor.     python3 -m pytest usv_core/tests/test_interference_air.py
"""

import math

import pytest
import torch

pytest.importorskip("warp")

from usv_core import quat_from_euler  # noqa: E402
from usv_core.interference_air import FAINT, NEAREST, extinction, falling  # noqa: E402
from usv_core.interference_camera import rain_drops  # noqa: E402

W, H = 320, 240
F = W / 2 / math.tan(math.radians(47 / 2))
K = torch.tensor([[F, 0.0, W / 2], [0.0, F, H / 2], [0.0, 0.0, 1.0]])


def look(rain, n=8, wind=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), yaw=0.0, depth=math.inf, most=4000, seed=1, height=50.0, scale=1.0, pitch=0.0):
    k = K.clone()
    k[:2] *= scale
    h, w = round(H * scale), round(W * scale)
    return falling(torch.full((n,), float(rain)), torch.tensor(wind).expand(n, 3), torch.tensor(vel).expand(n, 3),
                   quat_from_euler(torch.zeros(n), torch.full((n,), pitch), torch.full((n,), yaw)), k, torch.full((n, h, w), depth), torch.full((n,), height), most=most,
                   gen=torch.Generator().manual_seed(seed))


def lean(picture):
    """[deg] the way the streaks run, from straight down towards the right of the picture (-90 to 90)."""
    x, y = picture[:, :, 2:] - picture[:, :, :-2], picture[:, 2:] - picture[:, :-2]
    x, y = x[:, 1:-1], y[:, :, 1:-1]
    a, b, c = (x * x).sum(), (y * y).sum(), (x * y).sum()                                     # the light changes most across them
    across = 0.5 * math.atan2(float(2 * c), float(a - b))
    return -math.degrees(across)


def test_visibility_is_where_two_percent_are_left_and_rain_takes_its_own():
    assert math.exp(-float(extinction(2.0)) * 2000) == pytest.approx(0.02, abs=0.001)
    seen = [3.9 / 1000 / (float(extinction(1e9, r))) for r in (5.0, 10.0, 20.0, 50.0)]
    assert seen == pytest.approx([7.4, 4.4, 2.65, 1.35], rel=0.02)                            # Shipley et al. 1974, by hand
    assert float(extinction(4.0, 10.0)) == pytest.approx(float(extinction(4.0)) + float(extinction(1e9, 10.0)), rel=1e-6)
    size, _, many = rain_drops(torch.tensor([10.0]))
    takes = float((many * math.pi / 4 * size ** 2).sum())                                      # what these drops cover, and twice that with the light they bend
    assert takes < float(extinction(1e9, 10.0)) < 2 * takes


@pytest.mark.parametrize("wind, vel, yaw, wanted", [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, 0.0),                                              # straight down
    ((0.0, -6.0, 0.0), (0.0, 0.0, 0.0), 0.0, 45.0),                                            # blown to the right
    ((0.0, 6.0, 0.0), (0.0, 0.0, 0.0), 0.0, -45.0),
    ((0.0, 0.0, 0.0), (0.0, 6.0, 0.0), 0.0, 45.0),                                             # the boat slides left: the same to its camera
    ((6.0, 0.0, 0.0), (0.0, 0.0, 0.0), math.pi / 2, 45.0),                                     # another heading: x is to its right
])
def test_streaks_lean_with_wind_heading_and_the_boats_speed(wind, vel, yaw, wanted):
    size, fall, many = rain_drops(torch.tensor([20.0]))
    got = lean(look(20.0, wind=wind, vel=vel, yaw=yaw))
    slow, fast = (math.degrees(math.atan2(6.0, v)) for v in (9.0, 5.0))                         # drops of 4.6 and 1.3 mm
    assert abs(got) < 6 if wanted == 0 else slow - 8 < got * wanted / 45.0 < fast + 8, got


def test_drops_come_out_of_the_point_the_boat_drives_to():
    fast = look(30.0, vel=(25.0, 0.0, 0.0), pitch=0.0)
    left, right = lean(fast[:, 140:, :100]), lean(fast[:, 140:, 220:])                          # under the horizon on either side: outwards and down
    assert left < -15 < 15 < right


def test_they_cover_what_the_drops_near_the_camera_do():
    """The light taken in all, against the drops of each size counted by hand up to where they get too faint to be drawn."""
    rain, seen = 20.0, look(20.0, n=60)
    size, fall, many = (v.double() for v in rain_drops(torch.tensor([rain])))
    near = torch.minimum(size ** 2 * F / (fall / 300 * FAINT), torch.tensor(30.0))
    near = torch.where((size / (fall / 300) > FAINT) & (near > NEAREST), near, 0.0)
    share = float((many[0] * math.pi / 4 * size ** 2 * (near - NEAREST).clamp_min(0)).sum())    # of any line of sight
    assert float(seen.mean()) == pytest.approx(share, rel=0.15)
    assert float(seen.max()) < 0.6 and float((seen > 0.02).float().mean()) < 0.05               # few and faint


def test_more_rain_more_streaks_none_without_and_none_before_a_near_thing():
    share = [float(look(r).mean()) for r in (0.0, 5.0, 20.0, 50.0)]
    assert share[0] == 0.0 < share[1] < 0.6 * share[2] < 0.6 * share[3] * 1.2
    assert look(20.0, depth=0.05).max() == 0 and 0 < float(look(20.0, depth=0.5).mean()) < 0.6 * share[2]
    under = look(20.0, height=0.0)                                                             # no rain under water: the lower half is empty but for lines across the edge
    assert float(under[:, 150:].mean()) < 0.05 * float(under[:, :100].mean())


def test_small_pictures_and_few_drops_show_the_near_ones_and_every_boat_its_own():
    few = look(50.0, most=24, scale=0.4)
    assert 0 < float(few.mean()) and not torch.equal(few[0], few[1])
    assert torch.equal(look(20.0, seed=3), look(20.0, seed=3)) and not torch.equal(look(20.0, seed=3), look(20.0, seed=4))
    mixed = falling(torch.tensor([0.0, 30.0]), torch.zeros(2, 3), torch.zeros(2, 3), quat_from_euler(*torch.zeros(3, 2)), K, torch.full((2, H, W, 1), math.inf),
                    torch.full((2,), 5.0), gen=torch.Generator().manual_seed(0))
    assert mixed[0].max() == 0 < mixed[1].max()
