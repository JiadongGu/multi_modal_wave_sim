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
    deck = (state.pos[0, 2] + 0.5 - eye[0, 2]) / ray[..., 2]                                   # now a deck in front of it: at 0.4 m over the water line
    on = (ray[..., 2] < 0) & ((eye[0] + ray * deck[..., None] - state.pos[0])[..., 1].abs() < 0.3) & ((eye[0] + ray * deck[..., None] - state.pos[0])[..., 0] < 2.4)
    far = torch.where(on, deck, water)
    painted = through_spray(rgb, far.expand(2, -1, -1), eye, turn, K, c).rgb[0].float().mean(-1) > 100
    assert int(on.sum()) > 200 and not painted[on].any() and bool(painted[side & ~on].float().mean() > 0.9)
    lifted = through_spray(rgb, (water * 0.4).expand(2, -1, -1), eye, turn, K, c).rgb          # a surface well over the water: a wall, another boat
    assert torch.equal(lifted, rgb)
    c.foam[:] = 0.0
    assert torch.equal(through_spray(rgb, water.expand(2, -1, -1), eye, turn, K, c).rgb, rgb)


# ------------------------------------------------------------------ water on the glass

LEVEL = torch.tensor([[0.0, 0.0, 0.0, 1.0]])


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
        cfg = CameraCfg(wiper=float(ends[0]), **kw, **angle)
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
                glass.step(c, pos, quat, pos + 1, 1 / 30, (30.0, 0.0))
            rgb, far = scene(n, dev=dev)
            v = through_spray(rgb, far, pos, quat, K, c, pos + 1, glass=glass)
            for x in (v.lost, v.wet, glass.volume, glass.place, glass.haze):
                assert bool(torch.isfinite(x).all())
            assert all(bool(((x >= 0) & (x <= 1 + 1e-5)).all()) for x in (v.lost, v.wet)) and bool((glass.volume >= 0).all())
            assert bool((1025 * glass.volume.double().sum(-1) <= glass.landed * 1.001 + 1e-12).all())
    for name, (lo, hi) in ic.LIMITS.items():
        for bad in (lo - 1e-6, hi * 1.01 + 1e-6, float("nan")):
            if bad != math.inf:
                with pytest.raises(ValueError):
                    CameraCfg(**{name: bad})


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
