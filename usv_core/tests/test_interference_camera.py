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
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.interference_beams import cross
from usv_core.interference_camera import CameraCfg, LensWater, through_spray

W, H, FOCAL = 128, 96, 100.0
K = torch.tensor([[FOCAL, 0.0, W / 2], [0.0, FOCAL, H / 2], [0.0, 0.0, 1.0]])
EVEN = dict(grain=False)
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


def look(c, n=1, wall=20.0, quat=(0.0, 0.0, 0.0, 1.0), seed=0, vel=None, glass=None, dev="cpu", rgb=None, light=None, **kw):
    picture, far = scene(n, wall, dev)
    return through_spray(picture if rgb is None else rgb, far, torch.zeros(n, 3, device=dev), torch.tensor(quat, device=dev).expand(n, 4), K, c, vel,
                         None if glass is not None else CameraCfg(**kw), glass, light, generator=torch.Generator(dev).manual_seed(seed))


def rays():
    x, y = torch.meshgrid((torch.arange(W) + 0.5 - W / 2) / FOCAL, (torch.arange(H) + 0.5 - H / 2) / FOCAL, indexing="xy")
    d = torch.stack([torch.ones_like(x), -x, -y], -1).reshape(1, -1, 3)
    return d / d.norm(dim=-1, keepdim=True), d.norm(dim=-1)


@pytest.mark.parametrize("dev", ["cpu", CUDA])
@pytest.mark.parametrize("wall", [2.5, 4.0, 5.0, 20.0])
@pytest.mark.parametrize("depth", [0.02, 0.5, 3.0])
def test_one_puff_before_a_wall(wall, depth, dev):
    """A puff from 3 to 5 m: the light lost in the middle follows from its depth and how much of it is in front of the wall."""
    v = look(cloud([[4.0, 0.0, 0.0, 1.0, depth]], dev=dev), wall=wall, dev=dev, **EVEN)
    want = 1 - math.exp(-depth * min(max(wall - 3.0, 0.0), 2.0) / 2)
    assert abs(float(v.lost[0, H // 2, W // 2]) - want) < 1e-3 + 2e-3 * want
    if wall == 2.5:                                                         # all of it behind the wall, some before the sky
        picture, _ = scene(dev=dev)
        assert bool((v.rgb[:, H // 3:] == picture[:, H // 3:]).all()) and bool((v.lost[:, H // 3:] == 0).all())
        assert bool((v.lost[:, :H // 3] > 0).any())


@pytest.mark.parametrize("cfg", [EVEN, {}])
def test_nothing_behind_a_surface_shows(cfg):
    behind = cloud([[12.0, 0.5, 0.0, 1.5, 4.0], [10.2, -1.0, 0.0, 0.1, 9.0]], vel=(0.0, 4.0, 0.0), drop=2e-3)
    v = look(behind, wall=10.0, **cfg)
    assert bool((v.lost[:, H // 3:] == 0).all()) and bool((v.rgb[:, H // 3:] == scene()[0][:, H // 3:]).all())
    near = cloud([[0.5, 0.0, 0.0, 0.45, 0.4]], vel=(0.0, 4.0, 0.0), drop=2e-3)           # single drops too: all of them beyond 5 cm
    assert bool((look(near, wall=0.05, **cfg).lost[:, H // 3:] == 0).all())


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


def spray(depth, x, y, r, n, lumps, drop=1e-3, dev="cpu", ragged=1.0):
    """One puff ahead of each of n cameras, as a SprayCloud holds it: boat i, slot i, so each its own lumps."""
    c = SprayCloud(HullCfg(), n, SprayCfg(lumps=lumps, ragged=ragged, puffs=12, fingers=1), device=dev)
    c.radius[range(n), range(n)], c.drop[range(n), range(n)] = r, drop
    c.mass[range(n), range(n)] = depth * math.pi * c.hull.density * drop * r ** 2 / 4.5
    c.pos[range(n), range(n)] = torch.tensor([x, y, 0.2], device=dev)
    c.vel[range(n), range(n)] = torch.tensor([-2.0, 3.0, 0.0], device=dev)
    assert float((c.depth().amax(1) / depth - 1).abs().max()) < 1e-5
    return c


@pytest.mark.parametrize("wide", [47.0, 90.0])
@pytest.mark.parametrize("lumps, ragged, dev", [(1, 0.0, "cpu"), (8, 1.0, "cpu"),
                                                *(pytest.param(k, e, "cuda", marks=CUDA.marks) for k, e in ((1, 0.0), (8, 1.0), (16, 1.0), (16, 2.0)))])
def test_camera_and_lidar_lose_the_same_light_ray_by_ray(lumps, ragged, wide, dev):
    """Default settings: thin to the thickest of our bursts, far, near, around the camera, at the side of the picture; whole, or cut by a wall
    at its middle, just behind its front, or behind its middle. Each ray on its own, and all of a picture together. (Rays that graze a ball as
    thick as a wall are at the edge of float32: up to 1 in 10,000 may differ by more than 0.01.)"""
    n, focal, turn = 6, W / 2 / math.tan(math.radians(wide) / 2), quat_from_euler(*torch.tensor([[0.0], [math.radians(10)], [0.4]])).to(dev)
    lens = torch.tensor([[focal, 0.0, W / 2], [0.0, focal, H / 2], [0.0, 0.0, 1.0]])
    y, x = torch.meshgrid((torch.arange(H, device=dev) + 0.5 - H / 2) / focal, (torch.arange(W, device=dev) + 0.5 - W / 2) / focal, indexing="ij")
    d = torch.stack([torch.ones_like(x), -x, -y], -1).reshape(-1, 3)
    slant, seen = d.norm(dim=-1), 0
    d = (d / slant[:, None] @ quat_to_matrix(turn)[0].T).expand(n, -1, 3)
    for depth in (0.5, 5.0, 144.0, 440.0):
        for ahead, aside, r in ((12.0, 5.0, 0.3), (5.0, 2.0, 1.0), (2.2, 0.0, 1.0), (1.2, 0.3, 1.0), (0.5, 0.0, 1.0), (0.4, 0.1, 0.2)):
            c, reach = spray(depth, ahead, aside, r, n, lumps, dev=dev, ragged=ragged), math.hypot(ahead, aside)
            for wall in (20.0, reach, max(reach - 0.8 * r, 0.06), reach + 0.5 * r):
                far = torch.full((n, H, W), wall, device=dev)
                beam = cross(torch.zeros(n, 3, device=dev), d, wall * slant.expand(n, -1), c, 0.5, 1.5, 40.0)
                want = 1 - torch.exp(-beam.depth.reshape(n, H, W))
                lost = through_spray(torch.zeros(n, H, W, 3, dtype=torch.uint8, device=dev), far, torch.zeros(n, 3, device=dev), turn.expand(n, 4), lens, c,
                                     torch.ones(n, 3, device=dev), generator=torch.Generator(dev).manual_seed(0)).lost
                off = (lost - want).abs()
                assert float((off > 0.01).double().mean()) < 1e-4, (depth, ahead, r, wall, float(off.max()))
                assert float((lost.sum((1, 2)) - want.sum((1, 2))).abs().max()) <= 1e-3 * float(want.sum((1, 2)).max()) + 1e-6
                seen += float(want.max()) > 0.1
    assert seen > 50


def test_what_the_picture_loses_is_what_drawn_says_and_on_average_lost():
    """The share of a white wall's light that no longer shows, against a black one. Near drops and grain move it about, they do not add to it."""
    c = spray(3.0, 1.2, 0.0, 1.0, 1, 8)
    pictures = [look(c, rgb=torch.full((1, H, W, 3), v), light=torch.full((3,), 0.1)) for v in (0.0, 250.0)]
    light = [(v.rgb[0, H // 3:, :, 0].double() / 255) ** ic.GAMMA for v in pictures]
    through = (light[1] - light[0]) / (250 / 255) ** ic.GAMMA
    drawn = pictures[0].drawn[0, H // 3:].double()
    assert float((1 - through - drawn).abs().max()) < 1e-4 and float(light[0].std()) > 0.01
    for depth, x, r in ((0.3, 0.7, 0.6), (3.0, 1.2, 1.0), (30.0, 3.0, 1.0)):                                # drops all around, and far away
        c = spray(depth, x, 0.0, r, 1, 8)
        views = [look(c, seed=s) for s in range(40)]
        lost, drawn = views[0].lost[0].double(), torch.stack([v.drawn[0].double() for v in views])
        assert all(torch.equal(v.lost, views[0].lost) for v in views) and float((drawn[0] - lost).abs().max()) > 0.02
        assert abs(float(drawn.mean() / lost.mean()) - 1) < 0.03, (depth, float(drawn.mean() / lost.mean()))


def test_thick_spray_has_light_and_shade():
    thick = cloud([[4.0, 0.0, 0.0, 1.2, 60.0]])
    v = look(thick, **EVEN)
    column = (v.rgb[0, :, W // 2].float().mean(-1) / 255) ** ic.GAMMA
    inside = v.lost[0, :, W // 2] > 0.9
    top, bottom = column[inside][:4].mean(), column[inside][-4:].mean()
    assert float(top) > 1.4 * float(bottom)
    roof = cloud([[4.0, 0.0, 0.0, 0.5, 1.0], [4.0, 0.0, 3.8, 1.5, 500.0]])  # a thick puff above, out of the picture
    lit, dark = (through_spray(*scene(), torch.zeros(1, 3), torch.tensor([[0.0, 0, 0, 1]]), K, c, cfg=CameraCfg(**EVEN)).rgb[0, H // 2, W // 2].float().mean()
                 for c in (cloud([[4.0, 0.0, 0.0, 0.5, 1.0]]), roof))
    assert float(dark) < 0.97 * float(lit)                                  # as picture values: a tenth less light
    tilted = quat_from_euler(torch.tensor([math.pi]), torch.zeros(1), torch.zeros(1))[0].tolist()               # upside down: light from below
    column = (look(thick, quat=tilted, **EVEN).rgb[0, H // 3:, W // 2].float().mean(-1))
    assert float(column[inside[H // 3:]][-4:].mean()) > float(column[inside[H // 3:]][:4].mean())


@pytest.mark.parametrize("cfg", [EVEN, {}])
def test_boats_left_out_have_no_spray_in_view(cfg, monkeypatch):
    """Puffs all around the camera, many at the very edge of the view: looking at every boat gives the same light lost."""
    g, n = torch.Generator().manual_seed(4), 300
    p = torch.cat([torch.rand(n, 1, 3, generator=g) * 12 - 6, torch.rand(n, 1, 1, generator=g) * 1.5, torch.full((n, 1, 1), 2.0)], -1)
    c = SimpleNamespace(pos=p[..., :3], radius=p[..., 3], drop=torch.full((n, 1), 1e-3), depth=lambda: p[..., 4], vel=torch.zeros(n, 1, 3))
    cfg = dict(cfg, grain=False)
    seen = look(c, n, **cfg).lost
    monkeypatch.setattr(ic, "_in_view", lambda to, *rest: torch.ones(n, dtype=torch.bool))
    assert torch.equal(look(c, n, **cfg).lost > 1e-6, seen > 1e-6) and 10 < int((seen.amax((1, 2)) > 0).sum()) < 150


def test_what_hides_what():
    """A dark near puff before a bright far one is not the same as the other way round; far beyond the wall neither counts."""
    blue = torch.tensor([0.2, 0.4, 1.0])
    a = cloud([[2.0, 0.0, 0.0, 0.4, 50.0], [6.0, 0.0, 0.0, 1.2, 50.0]])
    picture, far = scene()
    v = through_spray(picture, far, torch.zeros(1, 3), torch.tensor([[0.0, 0, 0, 1]]), K, a, cfg=CameraCfg(**EVEN), sky=blue)
    alone = through_spray(picture, far, torch.zeros(1, 3), torch.tensor([[0.0, 0, 0, 1]]), K, cloud([[2.0, 0.0, 0.0, 0.4, 50.0]]),
                          cfg=CameraCfg(**EVEN), sky=blue)
    mid = v.rgb[0, H // 2, W // 2].int()
    assert int((mid - alone.rgb[0, H // 2, W // 2].int()).abs().max()) <= 3 and int(mid[2]) > int(mid[0])


@pytest.mark.parametrize("speed, exposure", [(2.0, 1e-2), (8.0, 1e-2), (8.0, 4e-2), (0.0, 1e-2)])
def test_streaks_are_as_long_as_the_way_during_the_exposure(speed, exposure, monkeypatch):
    """One drop, 2 mm, at a known place: its light lost is as much as its size says, along the path it takes."""
    monkeypatch.setattr(ic, "NEAR", (0.45, 0.55))
    monkeypatch.setattr(ic, "EACH", 2000)
    c = cloud([[0.5, 0.0, 0.0, 0.04, 2e-3]], drop=2e-3, vel=(0.0, -speed, 0.0))             # one drop in it on average
    seen, spread = [], []
    for s in range(400):
        lost = look(c, seed=s, exposure=exposure, rgb=torch.zeros(1, H, W, 3), light=torch.ones(3), sky=1.0, sea=1.0).rgb[0, ..., 0].double()
        lost = (lost / 255) ** ic.GAMMA                                                     # the light it gives, before a black wall
        lost = torch.where(lost > 1e-3, lost, 0.0)
        if 0 < int((lost.sum(1) > 0).sum()) < 14 and lost[:, 12:-12].sum() > 0.999 * lost.sum():          # one streak, whole
            x = torch.arange(W, dtype=torch.float64)
            p = lost.sum(0) / lost.sum()
            seen.append(float(lost.sum())), spread.append(float(((p * x ** 2).sum() - (p * x).sum() ** 2).sqrt()))
    assert len(seen) >= 5
    size = math.pi / 2 * 2e-3 ** 2 * (FOCAL / 0.5) ** 2                                     # [px^2] taken by one drop at half a metre
    assert 0.6 * size < sorted(seen)[len(seen) // 2] < 1.7 * size
    way = speed * exposure * FOCAL / 0.5                                                    # [px]
    blur = math.sqrt(0.25 + (FOCAL / 0.5 * 2e-3 / 4) ** 2 * 3)
    assert abs(sorted(spread)[len(spread) // 2] / math.sqrt(way ** 2 / 12 + blur ** 2) - 1) < 0.25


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
    assert abs(level(0.5) - radius / 0.015 * FOCAL) < 2.5                                   # as wide as the drop, seen from the pupil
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
    names = ("exposure", "pupil", "glass", "sky", "sea", "humidity")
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
    """The real cloud of order 005, thrown by one of two boats."""
    hull = HullCfg()
    c = SprayCloud(hull, 2, seed=2)
    c.mass[0, :30], c.radius[0, :30], c.drop[0, :30] = 0.05, 0.4, 1e-3
    c.pos[0, :30] = torch.rand(30, 3, generator=torch.Generator().manual_seed(0)) * torch.tensor([2.0, 2.0, 1.0]) + torch.tensor([2.0, -1.0, -0.5])
    v = look(c, 2)
    assert float(v.lost[0].mean()) > 0.05 and not v.lost[1].any() and torch.equal(v.rgb[1], scene(2)[0][1])
    with pytest.raises(ValueError):
        look(c, 3)
