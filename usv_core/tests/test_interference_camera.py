"""Spray in a camera's picture and water on its lens (interference_camera.py): the formula, what may hide what, the lidar seeing the same
puff, where the water on the glass comes from, and every setting at its limits together.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_interference_camera.py -q
"""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from usv_core import HullCfg, quat_from_euler
from usv_core import interference_camera as ic
from usv_core.conventions import quat_to_matrix
from usv_core import BodyState, FlatWater
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.interference_beams import cross
from usv_core.interference_camera import CameraCfg, LensWater, through_spray

W, H, FOCAL = 128, 96, 100.0
K = torch.tensor([[FOCAL, 0.0, W / 2], [0.0, FOCAL, H / 2], [0.0, 0.0, 1.0]])
CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))


def cloud(puffs, n=1, drop=1e-4, vel=(0.0, 0.0, 0.0), dev="cpu"):
    """Puffs (x, y, z, radius, depth across the middle) around every boat, drops of one size."""
    p = torch.tensor(puffs, dtype=torch.float32, device=dev).reshape(1, -1, 5).expand(n, -1, -1)
    return SimpleNamespace(pos=p[..., :3], radius=p[..., 3], drop=torch.full_like(p[..., 3], drop), depth=lambda: p[..., 4],
                           vel=torch.tensor(vel, device=dev).expand(n, p.shape[1], 3))


def scene(n=1, wall=20.0, dev="cpu"):
    """Upper third sky, lower part a wall with a pattern."""
    g = torch.Generator().manual_seed(1)
    rgb = (torch.rand(1, H, W, 3, generator=g) * 120).to(torch.uint8)
    far = torch.full((1, H, W, 1), wall)
    rgb[:, :H // 3], far[:, :H // 3] = 200, math.inf
    return rgb.expand(n, -1, -1, -1).to(dev), far.expand(n, -1, -1, -1).to(dev)


def look(c, n=1, wall=20.0, quat=(0.0, 0.0, 0.0, 1.0), vel=None, glass=None, dev="cpu", rgb=None, light=None, **kw):
    picture, far = scene(n, wall, dev)
    return through_spray(picture if rgb is None else rgb, far, torch.zeros(n, 3, device=dev), torch.tensor(quat, device=dev).expand(n, 4), K, c, vel,
                         None if glass is not None else CameraCfg(**kw), glass, light)


def slammed(n=8, cfg=None, seconds=0.32, dev="cpu", seed=1, after=0.0):
    """A cloud some time after the bows of n boats came down on flat water at 3 m/s; the boats' state at that moment."""
    hull = HullCfg(shape="wigley", length=6.1, beam=2.72, draft=0.6, freeboard=0.4, com=(0.0, 0.0, -0.1), bow_freeboard=0.97)
    c, sea, zero = SprayCloud(hull, n, cfg, device=dev, seed=seed), FlatWater(n, device=dev), torch.zeros(n, 3, device=dev)
    for i in range(round((seconds + after) * 60) + 1):
        keel, speed = max(0.1 - 3.0 * i / 60, -0.5), 3.0 if i < 12 else 0.0
        state = BodyState(torch.tensor([[3.0 * i / 60, 0.0, 0.5 + keel]], device=dev).expand(n, 3), torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=dev).expand(n, 4),
                          torch.tensor([[3.0, 0.0, -speed]], device=dev).expand(n, 3), zero)
        c.step(state, sea, i / 60, 1 / 60, (-8.0, 0.0))
    return c, state


def test_nothing_behind_a_surface_shows():
    behind = cloud([[12.0, 0.5, 0.0, 1.5, 4.0], [10.2, -1.0, 0.0, 0.1, 9.0]], vel=(0.0, 4.0, 0.0), drop=2e-3)
    v = look(behind, wall=10.0)
    assert bool((v.lost[:, H // 3:] == 0).all()) and bool((v.rgb[:, H // 3:] == scene()[0][:, H // 3:]).all())
    near = cloud([[0.5, 0.0, 0.0, 0.45, 0.4]], vel=(0.0, 4.0, 0.0), drop=2e-3)           # single drops too: all of them beyond 3 cm
    assert bool((look(near, wall=0.03).lost[:, H // 3:] == 0).all())


def test_no_spray_and_a_dry_lens_change_nothing():
    picture, _ = scene(3)
    c = cloud([[4.0, 0.0, 0.0, 1.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.0]], n=3)
    glass = LensWater(3, K, (W, H))
    v = look(c, 3, glass=glass)
    assert torch.equal(v.rgb, picture) and not v.lost.any() and not v.wet.any()
    real = SprayCloud(HullCfg(), 3)
    real.vel.add_(float("nan"))                                             # what empty slots hold does not matter
    for _ in range(5):
        glass.step(real, torch.zeros(3, 3), quat_from_euler(*torch.zeros(3, 3)), torch.ones(3, 3), 1 / 30)
    assert torch.equal(look(real, 3, glass=glass).rgb, picture)
    smooth = picture.float() * 0.987
    assert torch.equal(look(c, 3, rgb=smooth).rgb, smooth)                  # floats too
    # boat 1 in spray: the others keep their pictures
    only = cloud([[4.0, 0.0, 0.0, 1.0, 1.0]], n=3)
    deep = only.depth() * torch.tensor([[0.0], [1.0], [0.0]])
    only.depth = lambda: deep
    v = look(only, 3)
    assert torch.equal(v.rgb[0], picture[0]) and torch.equal(v.rgb[2], picture[2]) and not torch.equal(v.rgb[1], picture[1])


@pytest.mark.parametrize("dev", ["cpu", CUDA])
@pytest.mark.parametrize("wide", [47.0, 90.0])
@pytest.mark.parametrize("cfg", [None, SprayCfg.light()], ids=["full", "light"])
def test_camera_and_lidar_see_the_same_spray(cfg, wide, dev):
    """A burst from the boat's own camera, at 128 x 96: within 20 % the same light hidden as for the lidar on the same rays, and at the same place."""
    n, yaw = 8, 0.0 if wide == 90 else 1.2                                                   # the narrow lens, ahead, looks past the wings: turned to one
    c, state = slammed(n, cfg, dev=dev)
    focal, eye = W / 2 / math.tan(math.radians(wide) / 2), state.pos + torch.tensor([1.0, 0.0, 1.5], device=dev)
    lens = torch.tensor([[focal, 0.0, W / 2], [0.0, focal, H / 2], [0.0, 0.0, 1.0]])
    turn = quat_from_euler(*torch.tensor([[0.0], [math.radians(20)], [yaw]])).to(dev).expand(n, 4)
    y, x = torch.meshgrid((torch.arange(H, device=dev) + 0.5 - H / 2) / focal, (torch.arange(W, device=dev) + 0.5 - W / 2) / focal, indexing="ij")
    d = torch.stack([torch.ones_like(x), -x, -y], -1).reshape(-1, 3)
    slant, far = d.norm(dim=-1), torch.full((n, H, W), 30.0, device=dev)
    beam = cross(eye, (d / slant[:, None] @ quat_to_matrix(turn)[0].T).expand(n, -1, 3), 30.0 * slant.expand(n, -1), c, 0.5, 1.5, 40.0)
    want = 1 - torch.exp(-beam.depth.reshape(n, H, W))
    lost = through_spray(torch.zeros(n, H, W, 3, dtype=torch.uint8, device=dev), far, eye, turn, lens, c, state.lin_vel).lost
    assert float(want.mean()) > 0.01 and abs(float(lost.mean() / want.mean()) - 1) < 0.2
    a, b = (torch.nn.functional.avg_pool2d(v[:, None], 16).flatten() for v in (lost, want))
    assert float(torch.corrcoef(torch.stack([a, b]))[0, 1]) > 0.95


def test_the_light_setting_hides_as_much_as_the_full_one():
    out = []
    for cfg in (None, SprayCfg.light()):
        c, state = slammed(48, cfg)
        eye, turn = state.pos + torch.tensor([1.0, 0.0, 1.5]), quat_from_euler(*torch.tensor([[0.0], [math.radians(20)], [0.0]])).expand(48, 4)
        lens = torch.tensor([[64.0, 0.0, W / 2], [0.0, 64.0, H / 2], [0.0, 0.0, 1.0]])
        out.append(through_spray(torch.zeros(48, H, W, 3, dtype=torch.uint8), torch.full((48, H, W), 30.0), eye, turn, lens, c, state.lin_vel).lost.mean(0))
    assert abs(float(out[1].mean() / out[0].mean()) - 1) < 0.3                                # one moment on flat water; over a sea about 0.1
    a, b = (torch.nn.functional.avg_pool2d(v[None, None], 16).flatten() for v in out)
    assert float(torch.corrcoef(torch.stack([a, b]))[0, 1]) > 0.9


def test_the_same_cloud_gives_the_same_picture_and_it_moves_with_the_spray():
    """No dice in the camera: specks do not flicker. Moving cloud and camera together changes nothing."""
    c, state = slammed(2)
    eye, turn = state.pos + torch.tensor([1.0, 0.0, 1.5]), quat_from_euler(*torch.tensor([[0.0], [0.3], [1.2]])).expand(2, 4)
    rgb, far = scene(2)
    one, two = (through_spray(rgb, far, eye, turn, K, c, state.lin_vel) for _ in range(2))
    assert torch.equal(one.rgb, two.rgb) and float(one.lost.mean()) > 0.01
    c.pos += torch.tensor([4.0, -2.0, 0.5])
    c.boat = c.boat[0] + torch.tensor([4.0, -2.0, 0.5]), c.boat[1]
    assert float((through_spray(rgb, far, eye + torch.tensor([4.0, -2.0, 0.5]), turn, K, c, state.lin_vel).lost - one.lost).abs().max()) < 0.02


def test_what_is_lost_no_longer_shows():
    """A white wall against a black one, behind the same spray under the same sky."""
    c = cloud([[2.0, 0.0, 0.0, 0.5, 2.0]], drop=1e-3)
    pictures = [look(c, rgb=torch.full((1, H, W, 3), v), light=torch.full((3,), 0.1)) for v in (0.0, 250.0)]
    light = [(v.rgb[0, H // 3:, :, 0].double() / 255) ** ic.GAMMA for v in pictures]
    through = (light[1] - light[0]) / (250 / 255) ** ic.GAMMA
    assert float((1 - through - pictures[0].lost[0, H // 3:].double()).abs().max()) < 1e-4 and float(light[0].max()) > 0.05


def test_spray_is_white_and_darker_under_other_spray():
    ball = [2.0, 0.0, 0.0, 0.4, 4.0]
    v = look(cloud([ball]))
    white = ((v.rgb[0, H // 2 - 6:H // 2 + 6, W // 2 - 6:W // 2 + 6].float() / 255) ** ic.GAMMA).mean((0, 1)) / v.lost[0, H // 2 - 6:H // 2 + 6, W // 2 - 6:W // 2 + 6].mean()
    sky = (200 / 255) ** ic.GAMMA
    assert 0.7 * sky < float(white.min()) and float(white.max()) < 1.15 * sky                 # about as bright as the sky of the picture (some of the wall shines through)
    roof = cloud([ball, [2.0, 0.0, 1.2, 0.9, 500.0]])                                         # a thick puff above
    under = (look(roof).rgb[0, H // 2 + 8, W // 2 - 4:W // 2 + 4].float() / 255) ** ic.GAMMA
    alone = (v.rgb[0, H // 2 + 8, W // 2 - 4:W // 2 + 4].float() / 255) ** ic.GAMMA
    assert float(under.mean()) < 0.85 * float(alone.mean()) and float(under[:, 2].mean()) > float(under[:, 0].mean())


def test_boats_left_out_have_no_spray_in_view(monkeypatch):
    """Puffs all around the camera, many at the very edge of the view: looking at every boat gives the same light lost."""
    g, n = torch.Generator().manual_seed(4), 300
    p = torch.cat([torch.rand(n, 1, 3, generator=g) * 12 - 6, torch.rand(n, 1, 1, generator=g) * 1.5, torch.full((n, 1, 1), 2.0)], -1)
    c = SimpleNamespace(pos=p[..., :3], radius=p[..., 3], drop=torch.full((n, 1), 1e-3), depth=lambda: p[..., 4], vel=torch.zeros(n, 1, 3))
    seen = look(c, n).lost
    monkeypatch.setattr(ic, "_in_view", lambda to, *rest: torch.ones(n, dtype=torch.bool))
    assert torch.allclose(look(c, n).lost, seen, atol=1e-6) and 10 < int((seen.amax((1, 2)) > 0).sum()) < 200


@pytest.mark.parametrize("speed, exposure", [(2.0, 1e-2), (8.0, 1e-2), (8.0, 4e-2)])
def test_streaks_are_as_long_as_the_way_during_the_exposure(speed, exposure):
    """One tiny ball, 2 mm, half a metre off: the light it gives spreads along its path, and only there."""
    c = cloud([[0.5, 0.0, 0.0, 1e-3, 1.0]], drop=2e-3, vel=(0.0, -speed, 0.0))
    seen = (look(c, exposure=exposure, rgb=torch.zeros(1, H, W, 3), light=torch.ones(3)).rgb[0, ..., 0].double() / 255) ** ic.GAMMA
    x = torch.arange(W, dtype=torch.float64)
    p, q = seen.sum(0) / seen.sum(), seen.sum(1) / seen.sum()
    std = lambda v: float(((v * x[:len(v)] ** 2).sum() - (v * x[:len(v)]).sum() ** 2).sqrt())
    way = min(speed * exposure * FOCAL / 0.5, 0.25 * W)                                      # [px] never longer than a quarter of the picture
    assert abs(std(p) / math.sqrt(way ** 2 / 12 + 0.6 ** 2) - 1) < 0.25 and std(q) < 1.0


def test_white_water_shows_on_the_water_and_not_on_the_boat_or_beyond():
    c, state = slammed(2, SprayCfg(foam=60.0), after=1.5)
    assert not c.mass.any()                                                                   # all down
    c.foam[:] = 5.0
    eye, turn = state.pos + torch.tensor([1.0, 0.0, 1.5]), quat_from_euler(*torch.tensor([[0.0], [math.radians(20)], [0.0]])).expand(2, 4)
    y, x = torch.meshgrid((torch.arange(H) + 0.5 - H / 2) / FOCAL, (torch.arange(W) + 0.5 - W / 2) / FOCAL, indexing="ij")
    ray = torch.stack([torch.ones_like(x), -x, -y], -1) @ quat_to_matrix(turn)[0].T
    water = torch.where(ray[..., 2] < 0, -eye[0, 2] / ray[..., 2], math.inf)                  # flat, at z = 0
    point = eye[0] + ray * water[..., None]
    rgb = torch.full((2, H, W, 3), 60, dtype=torch.uint8)
    rgb[:, ~torch.isfinite(water)] = 200
    v = through_spray(rgb, water.expand(2, -1, -1), eye, turn, K, c)
    white = v.rgb[0].float().mean(-1) > 100
    off = point - state.pos[0]
    near = (off[..., :2].abs().amax(-1) < 8) & torch.isfinite(water)
    side = near & (off[..., 1].abs() > 1.5)
    assert float(white[side].float().mean()) > 0.9 and not v.lost.any()
    assert not white[(off[..., :2].abs().amax(-1) > 10) & torch.isfinite(water)].any() and torch.equal(v.rgb[:, ~torch.isfinite(water)], rgb[:, ~torch.isfinite(water)])
    for high, behind in ((0.5, -9.0), (0.79, 1.7)):                                            # now a deck in front of it, or the lid of a hatch 4-11 cm over the deck
        deck = (state.pos[0, 2] + high - eye[0, 2]) / ray[..., 2]
        at = eye[0] + ray * deck[..., None] - state.pos[0]
        on = (ray[..., 2] < 0) & (at[..., 1].abs() < 0.3) & (at[..., 0] < 2.4) & (at[..., 0] > behind)
        far = torch.where(on, deck, water)
        painted = through_spray(rgb, far.expand(2, -1, -1), eye, turn, K, c).rgb[0].float().mean(-1) > 100
        assert int(on.sum()) > 200 and not painted[on].any() and bool(painted[side & ~on].float().mean() > 0.9)
    lifted = through_spray(rgb, (water * 0.4).expand(2, -1, -1), eye, turn, K, c).rgb          # a surface well over the water: a wall, another boat
    assert torch.equal(lifted, rgb)
    c.foam[:] = 0.0
    assert torch.equal(through_spray(rgb, water.expand(2, -1, -1), eye, turn, K, c).rgb, rgb)


# ------------------------------------------------------------------ water on the glass

LEVEL = torch.tensor([[0.0, 0.0, 0.0, 1.0]])



def test_white_water_leaves_what_stands_higher_than_the_deck_alone_if_the_sea_is_known():
    """A deck house just after a hit, seen from beside the boat: near the surface as the water is, but above the hull."""
    c, state = slammed(1, SprayCfg(foam=60.0), after=1.5)
    c.foam[:] = 5.0
    eye, turn = state.pos + torch.tensor([0.0, -5.0, 2.0]), quat_from_euler(torch.zeros(1), torch.tensor([math.radians(20)]), torch.tensor([math.pi / 2]))
    y, x = torch.meshgrid((torch.arange(H) + 0.5 - H / 2) / FOCAL, (torch.arange(W) + 0.5 - W / 2) / FOCAL, indexing="ij")
    ray = torch.stack([torch.ones_like(x), -x, -y], -1) @ quat_to_matrix(turn)[0].T
    water = torch.where(ray[..., 2] < 0, -eye[0, 2] / ray[..., 2], math.inf)
    wall = (-0.4 - eye[0, 1] + state.pos[0, 1]) / ray[..., 1]                                  # the side of a house 0.8 m wide, up to 0.8 m over the water
    at = eye[0] + ray * wall[..., None] - state.pos[0]
    house = (at[..., 0].abs() < 1.0) & (at[..., 2] + state.pos[0, 2] < 0.8) & (at[..., 2] + state.pos[0, 2] > -0.2)
    rgb, far = torch.full((1, H, W, 3), 60, dtype=torch.uint8), torch.where(house, wall, water)[None]
    rgb[torch.isinf(far)] = 200                                                                # the light of the white water is the sky's
    guessed, known = (through_spray(rgb, far, eye, turn, K, c, sea=m).rgb[0] for m in (None, ~house[None]))
    assert house.sum() > 100 and (guessed[house].float().mean(-1) > 100).float().mean() > 0.05 and (known[house] == 60).all()
    beside = ~house & torch.isfinite(water) & ((eye[0] + ray * water[..., None] - state.pos[0])[..., :2].abs().amax(-1) < 6)
    assert (known[beside].float().mean(-1) > 100).float().mean() > 0.8                         # the sea round it is white all the same

def rain(n, drop=1e-3, depth=0.2, speed=5.0, seed=0, dt=1 / 30, **kw):
    """One step with the camera inside a wide puff that flies at the lens."""
    glass = LensWater(n, K, (W, H), CameraCfg(**kw), seed=seed)
    c = cloud([[0.0, 0.0, 0.0, 3.0, depth]], n, drop, (-speed, 0.0, 0.0))
    glass.step(c, torch.zeros(n, 3), LEVEL.expand(n, 4), torch.zeros(n, 3), dt)
    return glass, c


def test_what_lands_follows_from_the_water_that_reaches_the_glass():
    """Drops per m^3 x area x way; twice the depth or the speed, twice the drops; none from behind, none from spray that misses."""
    for drop, depth, speed in ((1e-3, 0.2, 5.0), (1e-3, 0.4, 5.0), (1e-3, 0.2, 10.0), (3e-3, 2.0, 5.0)):
        glass, _ = rain(4000, drop, depth, speed)
        want = depth / 6.0 / (math.pi / 2 * drop ** 2) * glass.area * speed / 30
        assert abs(float(glass.arrivals.mean()) / want - 1) < 0.1
        kilos = want * 1025 * math.pi / 6 * drop ** 3
        assert abs(float(glass.landed.mean()) / kilos - 1) < 0.1
    assert float(rain(200, speed=-5.0)[0].arrivals.sum()) == 0
    glass = LensWater(200, K, (W, H))
    for x, y in ((0.0, 3.2), (3.5, 0.0)):                                                  # beside, and still ahead after the step
        glass.step(cloud([[x, y, 0.0, 3.0, 5.0]], 200, 1e-3, (-5.0, 0.0, 0.0)), torch.zeros(200, 3), LEVEL.expand(200, 4), torch.zeros(200, 3), 1 / 30)
    assert float(glass.arrivals.sum()) == 0 and not bool(glass.wet().any())
    # a small fast puff that flew past between two steps still wets it
    glass.step(cloud([[-1.0, 0.0, 0.0, 0.2, 20.0]], 200, 1e-3, (-60.0, 0.0, 0.0)), torch.zeros(200, 3), LEVEL.expand(200, 4), torch.zeros(200, 3), 1 / 30)
    assert float(glass.arrivals.mean()) > 1
    moving = LensWater(4000, K, (W, H))                                                     # the boat running into hanging spray is the same
    moving.step(cloud([[0.0, 0.0, 0.0, 3.0, 0.2]], 4000, 1e-3), torch.zeros(4000, 3), LEVEL.expand(4000, 4), torch.tensor([[5.0, 0.0, 0.0]]).expand(4000, 3), 1 / 30)
    assert abs(float(moving.arrivals.mean()) / float(rain(4000)[0].arrivals.mean()) - 1) < 0.1


def test_the_step_length_does_not_matter():
    """Ten short steps wet the glass as much as one long one."""
    long_, _ = rain(4000, dt=0.1)
    short, c = LensWater(4000, K, (W, H), seed=5), cloud([[0.0, 0.0, 0.0, 3.0, 0.2]], 4000, 1e-3, (-5.0, 0.0, 0.0))
    for i in range(10):
        p = c.pos + c.vel * (i - 9) * 0.01
        short.step(SimpleNamespace(pos=p, vel=c.vel, radius=c.radius, drop=c.drop, depth=c.depth), torch.zeros(4000, 3), LEVEL.expand(4000, 4),
                   torch.zeros(4000, 3), 0.01)
    assert abs(float(short.landed.mean()) / float(long_.landed.mean()) - 1) < 0.1


def drop_at(volume, n=1, place=(0.0, 0.0), **kw):
    glass = LensWater(n, K, (W, H), CameraCfg(**kw))
    glass.volume[:, 0], glass.place[:, 0] = volume, torch.tensor(place)
    return glass


def idle(glass, seconds, quat=LEVEL, dt=1 / 30, wind=None):
    n = glass.num_boats
    none = cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n)
    for _ in range(round(seconds / dt)):
        glass.step(none, torch.zeros(n, 3), quat.expand(n, 4), torch.zeros(n, 3), dt, wind)
    return glass


@pytest.mark.parametrize("coated", [False, True])
def test_large_drops_run_small_ones_hold(coated):
    glass = drop_at(1e-9, coated=coated)
    limit = (glass.hold / (1025 * 9.81 * glass.bulk)) ** 0.5                                # base radius that gravity just moves
    assert 0.5e-3 < limit < 5e-3
    for part, quat, way in ((0.95, LEVEL, (0, 0)), (1.2, LEVEL, (0, 1)), (1.2, quat_from_euler(*torch.tensor([[math.pi / 2], [0.0], [0.0]])), (1, 0)),
                            (1.2, quat_from_euler(*torch.tensor([[0.0], [-math.pi / 2], [0.0]])), (0, 0))):
        glass = idle(drop_at(glass.bulk * (part * limit) ** 3, coated=coated, humidity=1.0), 1 / 30, quat)     # upright, on its side, facing up
        moved = glass.place[0, 0]
        assert bool((moved.abs() > 1e-6).tolist() == [bool(v) for v in way]) and bool((moved >= -1e-9).all())
    assert not bool(idle(drop_at(glass.bulk * (3 * limit) ** 3, coated=coated), 3.0).wet().any())               # and leaves the glass


def test_drops_dry_merge_and_are_wiped():
    glass = drop_at(1e-10)
    a = float(glass.base()[0, 0])
    rate = math.pi * ic.SPREAD * 0.2 * ic.VAPOUR / ic.WATER * (0.27 * glass.angle ** 2 + 1.30)                 # still air, 80 % humidity
    life = 3 * glass.bulk * a ** 2 / (2 * rate)
    assert 60 < life < 3600
    half = float(idle(drop_at(1e-10), life / 2, dt=0.5).volume[0, 0])
    assert abs(half / (1e-10 * 0.5 ** 1.5) - 1) < 0.05
    assert not bool(idle(drop_at(1e-10), 1.1 * life, dt=0.5).wet().any())
    assert float(idle(drop_at(1e-10), life / 2, dt=0.5, wind=(8.0, 0.0)).volume.sum()) < 0.5 * half
    assert float(idle(drop_at(1e-10, humidity=1.0), life, dt=0.5).volume[0, 0]) == pytest.approx(1e-10, rel=1e-4)

    two = drop_at(2e-9, humidity=1.0)
    two.volume[0, 1], two.place[0, 1] = 1e-9, torch.tensor([1e-3, 0.0])
    two.volume[0, 2], two.place[0, 2] = 1e-9, torch.tensor([-5e-3, -3e-3])
    two._merge()
    assert float(two.volume.sum()) == pytest.approx(4e-9, rel=1e-5) and int((two.volume > 0).sum()) == 2
    assert float(two.volume.max()) == pytest.approx(3e-9, rel=1e-5) and float(two.place[0, 0, 0]) == pytest.approx(1e-3 / 3, rel=1e-3)

    glass = idle(drop_at(1e-9, n=50, wiper=2.0, humidity=1.0), 1.0)
    assert 10 < int(glass.wet().sum()) < 40                                                                     # each at its own moment
    assert not bool(idle(glass, 1.1).wet().any())
    glass = drop_at(1e-9, n=3)
    glass.reset([1])
    assert glass.wet().tolist() == [True, False, True]


def test_mist_fogs_the_glass_and_dries_at_once():
    glass, _ = rain(1, drop=1e-4, depth=0.5)
    assert float(glass.haze[0]) > 0.02 and not bool((glass.volume > 0).any())
    v = look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]]), glass=glass)
    assert torch.allclose(v.wet, 1 - torch.exp(-glass.haze[0]), atol=1e-5) and not v.lost.any()
    was = float(glass.haze[0])
    assert float(idle(glass, 120.0).haze[0]) < 0.1 * was


def test_a_drop_is_a_soft_veil_of_the_scene_around_it():
    """In front of the pupil the drop has no edge; with a pinhole and the glass far away it has one, and shows the scene upside down."""
    radius = 1.5e-3
    glass = drop_at(1.0)
    glass.volume[0, 0] = glass.bulk * radius ** 3
    v = look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]]), glass=glass)
    row = v.wet[0, H // 2]
    share = (radius / 1e-3) ** 2                                                            # drop and pupil seen on one line: all under water
    assert float(row[W // 2]) > 0.95 and share > 1
    level = lambda q: float((row > q).sum()) / 2
    assert level(0.1) - level(0.9) > 0.5 * level(0.5)                                       # soft
    assert abs(level(0.5) - radius / 0.04 * FOCAL) < 2.5                                   # as wide as the drop, seen from the pupil
    assert bool((v.rgb[0][v.wet[0] == 0] == scene()[0][0][v.wet[0] == 0]).all())

    tele = torch.tensor([[400.0, 0.0, W / 2], [0.0, 400.0, H / 2], [0.0, 0.0, 1.0]])
    sharp = LensWater(1, tele, (W, H), CameraCfg(pupil=1e-4, glass=0.1))
    sharp.volume[0, 0] = sharp.bulk * (1e-2) ** 3                                           # 40 pixels from middle to edge
    for value in (None, 140):
        rgb = torch.full((1, H, W, 3), value or 30, dtype=torch.uint8)
        if value is None:
            rgb[:, :H // 2] = 220
        v = through_spray(rgb, scene()[1], torch.zeros(1, 3), LEVEL, tele, cloud([[4.0, 0.0, 0.0, 1.0, 0.0]]), glass=sharp)
        if value:
            assert int((v.rgb.int() - value).abs().max()) <= 1                              # water neither adds light nor takes it
        else:
            row = v.wet[0, H // 2]
            assert level(0.1) - level(0.9) < 3 and abs(level(0.5) - 40) < 2
            seen = v.rgb[0, :, W // 2].float().mean(-1)
            assert bool((seen[12:40] < 60).all()) and bool((seen[56:84] > 180).all())       # the bright half is below now
            assert bool((seen[:6] == 220).all()) and bool((seen[-6:] == 30).all())


@pytest.mark.parametrize("dev", ["cpu", CUDA])
def test_every_setting_at_its_limits_together(dev):
    """Two ends of every setting with two ends of the spray, the camera inside it or not: finite numbers within range, nothing added to
    the water, and no light that was not there."""
    names = ("exposure", "pupil", "glass", "sky", "sea", "humidity", "dim")
    top = lambda name, hi: ic.LIMITS[name][hi] if name != "wiper" else 1.0
    g = torch.Generator().manual_seed(0)
    for ends in itertools.product((0, 1), repeat=len(names)):
        kw = {k: top(k, e) for k, e in zip(names, ends)}
        angle = dict(zip(("advancing", "receding"), ((5.0, 1.0), (150.0, 150.0), (150.0, 1.0))[sum(ends) % 3]))
        more = dict(zip(("drag", "veil", "uneven"), (ic.LIMITS[k][e] for k, e in zip(("drag", "veil", "uneven"), ends[1:4]))))
        cfg = CameraCfg(wiper=float(ends[0]), drops=(None, "tracked", "noise")[(ends[0] + 2 * ends[1] + ends[4]) % 3], vary=0.5 * ends[2], **kw, **angle, **more)
        for drop, speed in ((14e-6, 60.0), (7.7e-3, 0.0)):
            n = 3
            p = torch.rand(n, 40, 5, generator=g, device="cpu") * torch.tensor([6.0, 4.0, 2.0, 1.0, 1.0]) - torch.tensor([1.0, 2.0, 1.0, 0.0, 0.0])
            p[1, 0] = torch.tensor([0.0, 0.0, 0.0, 1e-3, 1.0])
            c = cloud([[0.0] * 5] * 40, n, drop, (-speed, speed, 0.0), dev)
            deep = (10 ** (p[..., 4] * 14 - 8)).to(dev)
            c.pos, c.radius, c.depth = p[..., :3].to(dev), p[..., 3].to(dev), lambda: deep
            glass = LensWater(n, K, (W, H), cfg, device=dev)
            pos, quat = torch.zeros(n, 3, device=dev), quat_from_euler(*(torch.rand(3, n, generator=g) * 3)).to(dev)
            for _ in range(3):
                glass.step(c, pos, quat, pos + 1, 1 / 30, (30.0, 0.0), torch.tensor([0.0, 20.0, 900.0]) if ends[4] else None)
            rgb, far = scene(n, dev=dev)
            v = through_spray(rgb, far, pos, quat, K, c, pos + 1, glass=glass)
            for x in (v.lost, v.wet, glass.volume, glass.place, glass.haze, glass.film):
                assert bool(torch.isfinite(x).all())
            assert all(bool(((x >= 0) & (x <= 1 + 1e-5)).all()) for x in (v.lost, v.wet)) and bool((glass.volume >= 0).all())
            assert bool((glass.film >= 0).all()) and bool((glass.water() <= glass.landed * 1.001 + 1e-12).all())
    for name, (lo, hi) in ic.LIMITS.items():
        for bad in (lo - 1e-6, hi * 1.01 + 1e-6, float("nan")):
            if bad != math.inf:
                with pytest.raises(ValueError):
                    CameraCfg(**{name: bad})


# ------------------------------------------------------------------ rain

AHEAD = torch.tensor([[3.0, 0.0, 0.0]])


def showers(n=64, rate=10.0, seconds=1.0, wind=(0.0, 0.0), vel=(0.0, 0.0, 0.0), turn=(0.0, 0.0, 0.0), spray=None, dt=1 / 30, **kw):
    """A glass after some seconds of rain; turn: roll, pitch, yaw of the camera [deg]."""
    glass = LensWater(n, K, (W, H), CameraCfg.weather(**{"humidity": 1.0, **kw}), seed=2)
    quat = quat_from_euler(*(torch.full((n,), math.radians(a)) for a in turn))
    for _ in range(round(seconds / dt)):
        glass.step(spray or cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n), torch.zeros(n, 3), quat, torch.tensor(vel).expand(n, 3), dt, wind, rate)
    return glass


def flux(glass, seconds=1.0):
    """Water that landed, against what falls on level ground at 10 mm/h."""
    return float(glass.landed.mean()) / (1025 * glass.area * 10 / 3.6e6 * seconds)


def test_no_rain_is_as_before_and_the_generator_is_not_touched():
    kept = []
    for args in ((), (None,), (0.0,), (torch.zeros(50),)):
        glass = LensWater(50, K, (W, H), seed=3)
        for _ in range(5):
            glass.step(cloud([[0.0, 0.0, 0.0, 3.0, 0.2]], 50, 1e-3, (-5.0, 0.0, 0.0)), torch.zeros(50, 3), LEVEL.expand(50, 4), torch.zeros(50, 3), 1 / 30, (3.0, 0.0), *args)
        kept.append((glass.volume, glass.place, glass.landed, look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]], 50), 50, glass=glass).rgb))
    assert all(torch.equal(a, b) for other in kept[1:] for a, b in zip(kept[0], other)) and kept[0][0].any()
    for bad in (-1.0, float("nan"), math.inf):
        with pytest.raises(ValueError):
            glass.step(cloud([[0.0] * 5], 50), torch.zeros(50, 3), LEVEL.expand(50, 4), torch.zeros(50, 3), 1 / 30, None, bad)


def test_rain_lands_as_fast_as_it_flies_into_the_glass():
    """Facing up it gets the rate, facing away nothing, and in between what the formula says of wind, heading, tilt, roll and the camera's speed."""
    for rate in (2.0, 10.0, 60.0):
        assert flux(showers(2000, rate, turn=(0, -90, 0))) == pytest.approx(rate / 10, rel=0.03)
    assert flux(showers(turn=(0, 90, 0))) == 0 and flux(showers(wind=(5.0, 0.0))) == 0 and flux(showers(turn=(0, 10, 0))) == 0
    by = [flux(showers(1000, wind=(-10 * math.cos(a), -10 * math.sin(a)), vel=(3.0, 0.0, 0.0), turn=(0, 10, 0))) for a in (0, math.pi / 4, math.pi / 2, math.pi)]
    assert by[0] > by[1] > by[2] > by[3] == 0 and by[0] == pytest.approx(2.26, abs=0.1) and by[2] == pytest.approx(0.39, abs=0.05)

    size, fall, many = ic.rain_drops(torch.tensor([10.0]))
    water = many[0] * math.pi / 6 * size ** 3
    for roll, pitch, yaw in ((0, 25, 0), (0, -25, 0), (30, 20, 0), (0, 0, 60), (25, -10, 200), (90, 30, 90)):
        q = quat_from_euler(*(torch.tensor([math.radians(a)]) for a in (roll, pitch, yaw)))
        out = quat_to_matrix(q)[0, :, 0]
        into = -((torch.tensor([-6.0, 3.0, 0.0]) - torch.tensor([2.0, 1.0, 0.5])).expand(30, 3) - fall[:, None] * torch.tensor([0.0, 0.0, 1.0])) @ out
        want = float((water * into.clamp_min(0)).sum() / (water * fall).sum())
        got = flux(showers(2000, wind=(-6.0, 3.0), vel=(2.0, 1.0, 0.5), turn=(roll, pitch, yaw)))
        assert got == pytest.approx(want, rel=0.04, abs=1e-3), (roll, pitch, yaw)
    each = LensWater(3, K, (W, H), CameraCfg.weather())                                                 # a rate for each boat
    each.step(cloud([[0.0] * 5], 3), torch.zeros(3, 3), LEVEL.expand(3, 4), AHEAD.expand(3, 3), 1.0, None, torch.tensor([0.0, 5.0, 50.0]))
    assert float(each.landed[0]) == 0 and not bool(each.wet()[0]) and float(each.landed[2]) > 3 * float(each.landed[1]) > 0


def test_rain_and_splash_add_up():
    puff = cloud([[0.0, 0.0, 0.0, 3.0, 0.2]], 2000, 1e-3, (-5.0, 0.0, 0.0))
    alone, both = showers(2000, vel=(3.0, 0.0, 0.0), dt=0.1), showers(2000, vel=(3.0, 0.0, 0.0), spray=puff, dt=0.1)
    splash = showers(2000, 0.0, vel=(3.0, 0.0, 0.0), spray=puff, dt=0.1)
    assert float(both.landed.mean()) == pytest.approx(float(alone.landed.mean() + splash.landed.mean()), rel=0.03)
    assert float(both.arrivals.mean()) == pytest.approx(float(alone.arrivals.mean() + splash.arrivals.mean()), rel=0.03)
    mist = cloud([[0.0, 0.0, 0.0, 3.0, 0.01]], 50, 1e-4, (-5.0, 0.0, 0.0))                            # fine spray and rain in one step
    assert float((showers(50, vel=(3.0, 0.0, 0.0), spray=mist).landed - showers(50, vel=(3.0, 0.0, 0.0)).landed).mean()) > 0


def under(glass):
    n = glass.num_boats
    return look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]], n), n, glass=glass).wet.mean((1, 2))


@pytest.mark.parametrize("rate", [10.0, 50.0])
def test_as_much_glass_is_wet_with_few_slots_as_with_many_and_no_water_is_lost(rate):
    share = []
    for slots, drops in ((12, "tracked"), (32, "tracked"), (128, "tracked"), (32, "noise")):
        glass = showers(24, rate, 30.0, (-10.0, 0.0), (3.0, 0.0, 0.0), (0, 10, 0), slots=slots, drops=drops)
        assert bool(((glass.water() + glass.left) / glass.landed - 1).abs().max() < 2e-3)               # on the glass or over its edge
        assert float(glass.left.min()) > 0
        share.append(float(under(glass).mean()))
    assert max(share[:3]) < 1.2 * min(share[:3]) and 0.2 < share[1] < 0.6
    glass.wipe([0])
    assert not bool(glass.wet()[0]) and float(under(glass)[0]) == 0 and bool(glass.wet()[1])


WEATHER = {"light rain": (2.0, 99.0, None), "heavy rain": (10.0, 99.0, None), "cloudburst": (50.0, 99.0, None), "a shower, then dry": (10.0, 10.0, None),
           "splash": (0.0, 0.0, (1e-3, 0.5)), "fine splash": (0.0, 0.0, (5e-4, 0.05)), "much splash": (0.0, 0.0, (5e-4, 2.0)), "both": (10.0, 99.0, (1e-3, 0.5))}


@pytest.mark.parametrize("name", WEATHER)
def test_noise_covers_as_much_as_tracked_drops(name):
    """One amount of water, two ways to draw it: the same share of the picture within 20 %, 5, 10 and 40 s after the start."""
    (rate, until, splash), n, got = WEATHER[name], 24, {}
    puff = splash and cloud([[0.0, 0.0, 0.0, 3.0, splash[1]]], n, splash[0], (-5.0, 0.0, 0.0))
    none, quat, vel = cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n)), AHEAD.expand(n, 3)
    for drops in ("tracked", "noise"):
        glass = LensWater(n, K, (W, H), CameraCfg.weather(drops), seed=1)
        for i in range(400):
            glass.step(puff if puff and i < 3 else none, torch.zeros(n, 3), quat, vel, 0.1, (-10.0, 0.0), rate if i < 10 * until else None)
            if i + 1 in (50, 100, 400):
                got[drops, i] = float(under(glass).mean())
        got[drops, "landed"] = float(glass.landed.mean())
    for key in (49, 99, 399, "landed"):
        assert got["noise", key] == pytest.approx(got["tracked", key], rel=0.2), (key, got)
    assert got["noise", 49] > 0.01


@pytest.mark.parametrize("wind", [14.0, 25.0])
def test_a_cross_wind_blows_noise_drops_off_the_glass_as_it_does_tracked_ones(wind):
    """Six seconds of rain from ahead, then the boat turns and the wind goes across the glass: it takes the larger drops and they wipe small ones."""
    n, got, wide = 32, {}, torch.tensor([[160.0, 0.0, 160.0], [0.0, 160.0, 90.0], [0.0, 0.0, 1.0]])
    none, quat = cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n))
    picture, far = torch.full((n, 180, 320, 3), 90, dtype=torch.uint8), torch.full((n, 180, 320), 30.0)
    for drops in ("tracked", "noise"):
        glass, got[drops] = LensWater(n, wide, (320, 180), CameraCfg.weather(drops), seed=1), []
        for i in range(540):
            blow = (-10.0, 0.0) if i < 180 else (0.0, -wind)
            glass.step(none, torch.zeros(n, 3), quat, AHEAD.expand(n, 3), 1 / 30, blow, 10.0 if i < 180 else None)
            if i + 1 in (180, 360, 540):
                got[drops].append(float(through_spray(picture, far, torch.zeros(n, 3), quat, wide, none, glass=glass).wet.mean()))
        got[drops].append(1e3 * float(glass.left.mean()))
    assert all(a == pytest.approx(b, rel=0.2) for a, b in zip(got["noise"][:3], got["tracked"][:3])), got
    assert got["noise"][2] < 0.95 * got["noise"][0] and got["noise"][3] > 0, got


def test_noise_stays_put_bends_the_picture_and_differs_from_boat_to_boat():
    g, n = torch.Generator().manual_seed(5), 12
    rgb = (torch.rand(1, 3, W // 8, H // 8, generator=g) * 255).repeat_interleave(8, 2).repeat_interleave(8, 3).permute(0, 3, 2, 1).to(torch.uint8).expand(n, -1, -1, -1)
    glass = showers(n, 2.0, 25.0, (-10.0, 0.0), (3.0, 0.0, 0.0), (0, 10, 0), drops="noise")
    none, quat = cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n))
    draw = lambda: look(none, n, glass=glass, rgb=rgb)
    first, again = draw(), draw()
    assert torch.equal(first.rgb, again.rgb) and torch.equal(first.wet, again.wet)
    for _ in range(30):                                                                                 # 1 s of rain later: the same drops
        glass.step(none, torch.zeros(n, 3), quat, AHEAD.expand(n, 3), 1 / 30, (-10.0, 0.0), 2.0)
    later = draw()
    alike = lambda a, b: torch.stack([torch.corrcoef(torch.stack([x.flatten(), y.flatten()]))[0, 1] for x, y in zip(a, b)])
    assert float(alike(first.wet, later.wet).min()) > 0.9 and not torch.equal(first.wet, later.wet)
    assert float(alike(first.wet, first.wet.roll(1, 0)).abs().max()) < 0.4                              # no two boats alike
    assert float(first.wet.mean((1, 2)).std()) > 0.01 and bool((glass.look.amax(0) - glass.look.amin(0) > 0.2).all())
    assert float((first.rgb.int() - rgb.int()).abs().float().mean()) > 3                                # where it is wet it shows other places
    was, volumes = glass.drift.clone(), glass.base()
    assert float(volumes.amax()) > 2 * float((3 * 1e-10) ** (1 / 3)) or bool((volumes > 1e-3).any())    # a few big ones among them
    glass.reset([3])
    assert not bool(glass.wet()[3]) and not torch.equal(glass.drift[3], was[3]) and torch.equal(glass.drift[4], was[4])


def test_big_noise_drops_stay_for_seconds_and_now_and_then_slide_down():
    n = 30
    glass, last, slides, sits = showers(n, 10.0, 20.0, (-10.0, 0.0), (3.0, 0.0, 0.0), (0, 10, 0), drops="noise"), None, 0, 0
    none, quat = cloud([[0.0, 0.0, 0.0, 1.0, 0.0]], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n))
    for i in range(300):
        was, round_ = glass.place.clone(), glass.phase.floor()
        glass.step(none, torch.zeros(n, 3), quat, AHEAD.expand(n, 3), 1 / 30, (-10.0, 0.0), 10.0)
        moved = (glass.place - was) * (glass.phase.floor() == round_)[..., None]
        assert float(moved[..., 1].min()) >= -1e-6 and float(moved[..., 0].abs().max()) < 1e-5          # never up or sideways
        slides, sits = slides + int((moved[..., 1] > 1e-5).sum()), sits + moved[..., 1].numel()
    assert 0.005 < slides / sits < 0.3


@pytest.mark.parametrize("drops", ["tracked", "noise"])
def test_the_share_of_covered_glass_can_be_set(drops):
    """For water that comes from elsewhere, as after a wave."""
    glass = LensWater(40, K, (W, H), CameraCfg.weather(drops, vary=0.0), seed=1)
    want = torch.tensor([0.0, 0.05, 0.15, 0.3]).repeat(10)
    glass.cover(want)
    got = under(glass).view(10, 4).mean(0)
    assert torch.allclose(got, want[:4], atol=0.03) and float(got[0]) == 0 and bool((got.diff() > 0).all())
    glass.cover(0.0, [2])
    glass.cover(1.0, [0])                                                                               # more than small drops can cover
    assert not bool(glass.wet()[2]) and 0.25 < float(under(glass)[0]) < 0.45


def test_the_pattern_covers_what_its_drops_cover():
    """The stages of filling, drawn, hide the share of glass that the drops they are made of cover (seen through a small pupil)."""
    sharp = torch.tensor([[1000.0, 0.0, 320.0], [0.0, 1000.0, 240.0], [0.0, 0.0, 1.0]])
    glass = LensWater(8, sharp, (640, 480), CameraCfg(pupil=1e-4), seed=1)
    glass.step(cloud([[0.0] * 5], 8), torch.zeros(8, 3), LEVEL.expand(8, 4), torch.zeros(8, 3), 1e-3, (-1.0, 0.0), 1.0)
    full, _, shots = glass.stages
    was = 0.0
    for level in (5, 10, 15):
        glass.volume[:], glass.film[:] = 0, full * level / (ic.LEVELS - 1)
        want = float((math.pi * shots[level][0] ** 2).sum()) / (ic.TILE[0] * ic.TILE[1])
        v = through_spray(torch.full((8, 480, 640, 3), 90, dtype=torch.uint8), torch.full((8, 480, 640), 9.0), torch.zeros(8, 3), LEVEL.expand(8, 4), sharp, cloud([[0.0] * 5], 8), glass=glass)
        assert float(v.wet.mean()) == pytest.approx(want, rel=0.12) and want > was and int((v.rgb.int() - 90).abs().max()) <= 1
        was = want


def test_running_drops_take_the_small_ones_along():
    glass = showers(1, 10.0, 10.0, (-10.0, 0.0), (3.0, 0.0, 0.0))
    glass.volume[:] = 0
    glass.volume[0, 0], glass.place[0, 0] = 5e-8, torch.tensor([0.0, glass.window[2]])
    before = glass.film.clone()
    idle(glass, 0.2)
    middle = glass.cells[0] // 2
    assert float(glass.film[0, 1:4, middle].mean()) < 0.6 * float(before[0, 1:4, middle].mean())
    assert float(glass.film[0, :, 0].mean()) > 0.95 * float(before[0, :, 0].mean())


# ------------------------------------------------------------------ a hit renews the drops


def hits(drops, amounts, n=6, renew=True, only=None, seed=1, drop=1e-3):
    """Glasses that are struck by `amounts` of spray (depth of the puff), each followed by 2 s of nothing: the glass; what is wet and which drops
    each cell shows after each."""
    glass, seen = LensWater(n, K, (W, H), CameraCfg.weather(drops, renew=renew, humidity=1.0), seed=seed), []
    none, quat = cloud([[0.0] * 5], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n))
    for depth in amounts:
        puff = cloud([[0.0, 0.0, 0.0, 3.0, depth]], n, drop, (-5.0, 0.0, 0.0))
        if only is not None:
            puff.radius = puff.radius.clone()
            puff.radius[[i for i in range(n) if i not in only]] = 0
        for i in range(60):
            was = glass.batch.clone() if renew else None
            glass.step(puff if i < 3 else none, torch.zeros(n, 3), quat, AHEAD.expand(n, 3), 1 / 30, (-10.0, 0.0))
            if renew and not torch.equal(was, glass.batch):                                             # nothing is seen to change: it is under water
                assert float(look(none, n, glass=glass).wet[struck(glass, was, glass.batch)[0]].min()) > 0.99
        seen.append((look(none, n, glass=glass).wet, getattr(glass, "batch", torch.zeros(1)).clone()))
    return glass, seen


def struck(glass, was, now):
    """[N, H, W] pixels whose cells of the glass were hit in between, and those with no such cell near them."""
    x0, x1, y0, y1 = glass.window
    (fx, fy, cx, cy), far = glass.lens, glass.cfg.glass
    x, y = ((torch.arange(W) + 0.5 - cx) / fx * far - x0) / (x1 - x0), ((torch.arange(H) + 0.5 - cy) / fy * far - y0) / (y1 - y0)
    at = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)[None].expand(len(now), -1, -1, -1) * 2 - 1
    hit = (was != now).float()[:, None]
    wide, core = torch.nn.functional.max_pool2d(hit, 3, 1, 1), 1 - torch.nn.functional.max_pool2d(1 - hit, 3, 1, 1)
    pick = lambda m: torch.nn.functional.grid_sample(m, at, mode="nearest", align_corners=False)[:, 0] > 0.5
    return pick(core), ~pick(wide)


def alike(a, b):
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


@pytest.mark.parametrize("drops", ["tracked", "noise"])
def test_a_hit_leaves_other_drops_where_it_lands_and_the_old_ones_elsewhere(drops):
    amounts = (0.7, 0.7, 0.7)                                                                           # weak hits: part of the glass each time
    glass, seen = hits(drops, amounts, 24)
    _, same = hits(drops, amounts, 24, renew=False)
    for (a, was), (b, now), (c, _), (d, _) in zip(seen, seen[1:], same, same[1:]):
        hit, dry = struck(glass, was, now)
        assert 0.1 < float(hit.float().mean()) < 0.9 and float(dry.float().mean()) > 0.02
        assert alike(a[hit], b[hit]) < 0.25 and alike(c[hit], d[hit]) > 0.5                             # as it was before: the same drops again
        assert alike(a[dry], b[dry]) > 0.5
    assert not bool((glass.sheet > 0).any()) and bool(((glass.water() + glass.left) / glass.landed - 1).abs().max() < 2e-3)
    assert float(seen[-1][0].mean()) == pytest.approx(float(same[-1][0].mean()), rel=0.1)               # as much is covered as before
    whole, strong = hits(drops, (5.0, 5.0, 5.0), 12)                                                    # strong ones: all of it, never the same twice
    assert all(alike(strong[i][0].flatten(), strong[j][0].flatten()) < 0.25 for i, j in ((0, 1), (1, 2), (0, 2)))


@pytest.mark.parametrize("drops", ["tracked", "noise"])
def test_large_drops_are_swept_away_too(drops):
    glass, _ = hits(drops, (0.0,), 24)
    if drops == "tracked":
        glass.volume[:, :4], glass.place[:, :4] = 1e-8, torch.tensor([[-0.01, -0.005], [0.01, -0.005], [-0.01, 0.005], [0.01, 0.005]])
    else:
        glass.heavy[:, 6] = 0.2 * glass.stages[0]
        glass._sit(torch.zeros(24, 2))
    was, wide, none = glass.place.clone(), glass.volume > 0, cloud([[0.0] * 5], 24)
    puff = cloud([[0.0, 0.0, 0.0, 3.0, 15.0]], 24, 1e-3, (-5.0, 0.0, 0.0))
    glass.step(none, torch.zeros(24, 3), LEVEL.expand(24, 4), torch.zeros(24, 3), 1 / 30)
    assert float((glass.place - was)[wide].norm(dim=-1).max()) < 2e-3                                   # nothing hit it: they stay
    glass.step(puff, torch.zeros(24, 3), LEVEL.expand(24, 4), torch.zeros(24, 3), 1 / 30)
    kept = wide & (glass.volume > 0)
    assert int(kept.sum()) > 30 and float(((glass.place - was)[kept].norm(dim=-1) > 2e-3).float().mean()) > 0.9


@pytest.mark.parametrize("drops", ["tracked", "noise"])
def test_without_a_hit_the_drops_stay_and_each_boat_is_on_its_own(drops):
    glass, seen = hits(drops, (0.02, 0.02, 0.02), 6)                                                    # drizzle blown up from the sea
    assert int(glass.batch.max()) == 0
    assert all(torch.equal(a[0], b[0]) for a, b in zip(seen, hits(drops, (0.02, 0.02, 0.02), 6, renew=False)[1]))
    both, one = hits(drops, (2.0, 2.0), 6, only=[0, 1, 4])[1], hits(drops, (2.0, 2.0), 6, only=[1])[1]
    assert all(torch.equal(a[0][1], b[0][1]) for a, b in zip(both, one)) and bool((both[1][1][[0, 1, 4]] > 0).any(-1).any(-1).all()) and not bool(both[1][1][[2, 3, 5]].any())
    assert not torch.equal(both[1][0][0], both[1][0][1])


def hidden(glass, place, radius):
    """[N, k] is a drop of this base radius at `place` [N, k, 2] all under a fresh sheet of water?"""
    x0, x1, y0, y1 = glass.window
    (nx, ny), (x, y) = glass.cells, glass._centres
    dx = ((place[..., 0, None] - x).abs() - (x1 - x0) / nx / 2).clamp_min(0)[:, :, None, :]
    dy = ((place[..., 1, None] - y).abs() - (y1 - y0) / ny / 2).clamp_min(0)[:, :, :, None]
    far = torch.where(glass.sheet[:, None] < ic.FULL, (dx ** 2 + dy ** 2).sqrt(), math.inf)
    return far.amin((2, 3)) > radius


@pytest.mark.parametrize("drops", ["tracked", "noise"])
@pytest.mark.parametrize("rate, small", [(10.0, 0.45), (50.0, 0.7)])
def test_in_rain_no_large_drop_is_seen_to_jump_or_to_appear(drops, rate, small):
    """Each large drop, step by step, 10 s without a hit. noise: one that begins a new round has at most `small` of the largest drop's width (2.6 mm base
    radius) after its first step, as without renewal (0.41 and 0.64 measured); one that sits keeps its place. Both kinds: what _renew moves (the
    rest are drops that land, merge and run) was and is all under the sheet."""
    n = 16
    glass = showers(n, rate, 5.0, (-10.0, 0.0), (3.0, 0.0, 0.0), (0, 10, 0), drops=drops)
    none, quat, renew, seen = cloud([[0.0] * 5], n), quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(10)), torch.zeros(n)), glass._renew, 0

    def watched(*args):
        was, wide = glass.place.clone(), torch.where(glass.volume > 0, glass.base(), -1.0)
        renew(*args)
        moved = (wide > 0) & (glass.place != was).any(-1)
        assert bool((hidden(glass, was, wide) & hidden(glass, glass.place, wide))[moved].all())
    glass._renew = watched
    for _ in range(300):
        was, phase = glass.place.clone(), glass.phase.clone() if drops == "noise" else None
        glass.step(none, torch.zeros(n, 3), quat, AHEAD.expand(n, 3), 1 / 30, (-10.0, 0.0), rate)
        seen += int((glass.volume > 0).sum())
        if drops == "noise":
            new, wide = glass.phase.floor() != phase.floor(), glass.base()
            assert bool((~new | (wide <= small * glass.largest) | hidden(glass, glass.place, wide)).all())
            sits = ~new & (torch.remainder(glass.phase, 1.0) < ic.SLIDE)
            assert torch.equal(glass.place[sits], was[sits])
    assert seen > 1000


@pytest.mark.parametrize("drops", ["tracked", "noise"])
def test_rain_renews_the_glass_drop_by_drop(drops):
    share = lambda rate, seconds: float((showers(64, rate, seconds, (-10.0, 0.0), (3.0, 0.0, 0.0), (0, 10, 0), drops=drops).batch > 0).float().mean())
    assert share(2.0, 10.0) < 0.15 and share(50.0, 1.0) < 0.35 and share(50.0, 20.0) > 0.7


# ------------------------------------------------------------------ wind and the boat's motion


def way(turn, wind, part=1.2, **kw):
    """Where a drop goes in 1/30 s that is `part` times as large as gravity alone just moves: right, down [m]."""
    cfg = {"humidity": 1.0, **kw}
    glass = LensWater(1, K, (W, H), CameraCfg.weather(**cfg))
    glass.volume[0, 0] = glass.bulk * (part * glass.largest) ** 3
    return idle(glass, 1 / 30, quat_from_euler(*(torch.tensor([math.radians(a)]) for a in turn)), wind=wind).place[0, 0]


def test_wind_and_tilt_drive_the_drops():
    down = way((0, 0, 0), None)
    assert float(down[0]) == pytest.approx(0, abs=1e-9) and float(down[1]) > 0
    for roll in (20, -20):                                                                              # to starboard (right side down) and back
        x, y = way((roll, 0, 0), None).tolist()
        assert x * roll > 0 and y > 0 and abs(x / y) == pytest.approx(math.tan(math.radians(20)), rel=0.02)
    x, y = way((0, 0, 0), (0.0, -20.0)).tolist()                                                        # the left is +y: this wind goes right
    assert x > 2 * y > 0
    x, y = way((0, 0, 0), (0.0, 20.0)).tolist()
    assert -x > 2 * y > 0
    assert float(way((0, 0, 0), (0.0, 0.0, 20.0))[1]) < 0                                               # an updraught carries them up
    assert torch.equal(way((0, 0, 0), (0.0, -20.0), drag=0.0), down)
    # equal to the weight of a drop that gravity just moves: 12 m/s, and less wind does not hold it
    assert abs(float(way((0, 0, 0), (0.0, 0.0, 12.1), 1.0)[1])) < 1e-6
    x, y = way((0, 0, 0), (0.0, -12.1), 1.02).tolist()
    assert x / y == pytest.approx(1.0, abs=0.06)


def test_the_boats_turning_moves_the_camera():
    """vel is that of the camera: a boat that pitches on the spot swings it into the rain. The tools add rate x lever; so must an env."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("lens_wetness", Path(__file__).resolve().parents[2] / "tools" / "perception" / "lens_wetness.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    mount, tilt, zero = torch.tensor([[1.0, 0.0, 1.65]]), quat_from_euler(*torch.tensor([[0.0], [math.radians(10)], [0.0]])), torch.zeros(1, 3)
    bow_down = BodyState(zero, LEVEL, zero, torch.tensor([[0.0, 1.0, 0.0]]))
    pos, quat, vel = tool.camera(bow_down, mount, tilt)
    assert torch.allclose(vel, torch.tensor([[1.65, 0.0, -1.0]])) and torch.allclose(quat, tilt)       # up 1.65 m: ahead; ahead 1 m: down
    turned = quat_from_euler(*torch.tensor([[0.0], [1e-3], [0.0]]))
    assert torch.allclose((tool.camera(BodyState(zero, turned, zero, zero), mount, tilt)[0] - pos) / 1e-3, vel, atol=2e-3)
    still, swung = (flux(showers(2000, vel=tuple(v), turn=(0, 10, 0))) for v in ((0.0, 0.0, 0.0), vel[0].tolist()))
    size, fall, many = ic.rain_drops(torch.tensor([10.0]))
    water, into = many[0] * size ** 3, 1.65 * math.cos(math.radians(10)) + (1.0 - fall) * math.sin(math.radians(10))
    assert still == 0 and swung == pytest.approx(float((water * into.clamp_min(0)).sum() / (water * fall).sum()), rel=0.05) and swung > 0.1


def test_drops_carry_light_from_all_around():
    """Over the dark part of a picture a drop is lighter with `veil`; without, it shows what lies behind it. An even picture stays even."""
    rgb = torch.full((1, H, W, 3), 20, dtype=torch.uint8)
    rgb[:, :H // 3] = 220
    seen = []
    for veil in (0.0, 0.25):
        glass = drop_at(4e-9, place=(0.0, 0.012), veil=veil)
        seen.append(float(look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]]), glass=glass, rgb=rgb).rgb[0, H // 2 + 30, W // 2].float().mean()))
    assert seen[0] < 25 and seen[1] > 50
    glass = showers(1, 10.0, 5.0, (-10.0, 0.0))
    assert int((look(cloud([[4.0, 0.0, 0.0, 1.0, 0.0]]), glass=glass, rgb=torch.full((1, H, W, 3), 90, dtype=torch.uint8)).rgb.int() - 90).abs().max()) <= 1


def test_a_slam_reaches_the_camera_of_its_own_boat_only():
    """Spray of one of two boats."""
    hull = HullCfg()
    c = SprayCloud(hull, 2, seed=2)
    c.mass[0, :30], c.radius[0, :30], c.drop[0, :30] = 0.05, 0.4, 1e-3
    c.pos[0, :30] = torch.rand(30, 3, generator=torch.Generator().manual_seed(0)) * torch.tensor([2.0, 2.0, 1.0]) + torch.tensor([2.0, -1.0, -0.5])
    v = look(c, 2)
    assert float(v.lost[0].mean()) > 0.05 and not v.lost[1].any() and torch.equal(v.rgb[1], scene(2)[0][1])
    with pytest.raises(ValueError):
        look(c, 3)
