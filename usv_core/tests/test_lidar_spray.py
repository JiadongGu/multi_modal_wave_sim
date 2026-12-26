"""Lidar beams through spray (SeaLidar.scan(..., spray=)): light lost, echoes of the spray, the truth kept beside them, and every
limit of the settings together.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_lidar_spray.py -q
"""

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from tests.test_lidar_2d import F64, objects, pose, ring
from tests.test_lidar_water import gen, rough_scan
from usv_core import FlatWater, HullCfg, LidarCfg, SeaLidar, circle
from usv_core import lidar_warp
from usv_core.interference import Balls, SprayCfg, SprayCloud, split
from usv_core.interference_beams import cross
from usv_core.lidar import MAX_REF_RANGE, NONE, OBJECT, SPRAY, SPRAY_LIMITS, WATER

DROPS = (14e-6, 1e-3, 7.7e-3)                                               # [m] the finest to the largest of interference.py
WALL = 20.0                                                                # [m] a post ahead: beam 0 of `ring` meets it here


def cloud(puffs, n=1, drop=1e-5, dtype=F64):
    """Puffs (x, y, z, radius, depth across the middle) around every boat; drops so fine that every beam holds thousands."""
    p = torch.tensor(puffs, dtype=dtype).reshape(1, -1, 5).expand(n, -1, -1)
    return SimpleNamespace(pos=p[..., :3], radius=p[..., 3], drop=torch.full_like(p[..., 3], drop), depth=lambda: p[..., 4])


def look(puffs, n=4000, wall=True, seed=0, **kw):
    """n boats at once: beam 0 of a level ring 2 m up, at a post 20 m ahead."""
    o = objects([circle(WALL + 0.5, 0.0, 0.5, top=5.0)], n=n) if wall else None
    return ring(**kw).scan(pose(n=n), FlatWater(n, dtype=F64), 0.0, objects=o, generator=gen(seed), spray=cloud(puffs, n))


def share(scan, kind, beam=0):
    return float((scan.source[:, beam] == kind).double().mean())


@pytest.mark.parametrize("depth", [0.0, 0.3, 1.0, 1.5, 1.7, 1.9, 2.5, 50.0])
def test_one_puff_in_front_of_a_wall(depth):
    """The puff ends at 4 m and echoes closer than 5 m are off: only the light lost on the way to the wall and back counts."""
    s = look([[3.0, 0.0, 2.0, 1.0, depth]], blind=5.0)
    light = math.exp(-2 * depth)
    needed = (WALL / 90.0) ** 2                                            # for a 10 % target, as a share of what it gives
    want = 0.9 ** ((needed / light) ** 5 - needed ** 5) if light > 1e-30 else 0.0
    assert torch.allclose(s.light[:, 0], torch.full((4000,), light, dtype=F64), rtol=1e-9)
    assert abs(share(s, OBJECT) - want) < 0.03 and share(s, OBJECT) + share(s, NONE) == 1.0
    assert bool((s.clear[:, 0] - WALL).abs().max() < 1e-9) and bool((s.clear_source[:, 0] == OBJECT).all())
    if depth == 0.0:
        assert share(s, OBJECT) == 1.0


def test_a_brighter_wall_and_a_stronger_lidar_see_further_into_spray():
    puff = [[3.0, 0.0, 2.0, 1.0, 1.7]]
    base = share(look(puff, blind=5.0), OBJECT)
    assert 0.3 < base < 0.7
    assert share(look(puff, blind=5.0, reflectance=0.8), OBJECT) > 0.99 and share(look(puff, blind=5.0, ref_range=200.0), OBJECT) > 0.99
    assert share(look(puff, blind=5.0, ref_range=45.0), OBJECT) < 0.01


def by_hand(depth, near, length, ratio=40.0, pulse=1.5, steps=200_000):
    """Echo of an even layer of spray, summed slice by slice: light from the metres of one pulse, and its mean range."""
    k, m = depth / length, min(pulse, length)
    z = near + (torch.arange(steps, dtype=F64) + 0.5) * m / steps
    light = math.pi / ratio * k * torch.exp(-2 * k * (z - near)) / z ** 2 * m / steps
    return float(light.sum()), float((light * z).sum() / light.sum())


@pytest.mark.parametrize("near, length", [(1.0, 0.4), (3.0, 1.0), (6.0, 3.0)])
def test_the_echo_is_the_light_thrown_back(near, length):
    for depth in (1e-6, 1e-3, 0.0099, 0.0101, 0.1, 0.5, 2.0, 20.0):
        puff = cloud([[near + length / 2, 0.0, 0.0, length / 2, depth]], drop=1e-9)
        b = cross(torch.zeros(1, 3, dtype=F64), torch.tensor([[[1.0, 0.0, 0.0]]], dtype=F64), torch.full((1, 1), 60.0, dtype=F64),
                  puff, 0.5, 1.5, 40.0)
        signal, middle = by_hand(depth, near, length)
        assert abs(float(b.depth) - depth) < 1e-9 * max(depth, 1)
        assert abs(float(b.signal) / signal - 1) < 0.05                    # exact when thin or thick, 5 % at worst in between
        assert abs(float(b.range) - middle) < 0.03 * length


def test_few_drops_make_echoes_rare_bright_and_scattered():
    """1 m of thin spray 4 m away, the same light taken out by drops of 2 mm or of 0.01 mm."""
    n, depth, ray = 20000, 0.02, torch.tensor([[[1.0, 0.0, 0.0]]], dtype=F64)
    run = lambda drop: cross(torch.zeros(n, 3, dtype=F64), ray.expand(n, 1, 3), torch.full((n, 1), 60.0, dtype=F64),
                             cloud([[4.0, 0.0, 0.0, 0.5, depth]], n, drop=drop), 0.5, 1.5, 40.0, generator=gen())
    coarse, fine = run(2e-3), run(1e-5)
    width = 0.0095 + math.radians(0.18) * 4.0
    held = depth * math.pi / 4 * width ** 2 / (math.pi / 2 * 2e-3 ** 2)    # drops in the beam: light taken out / light one takes out
    assert 0.5 < held < 2.0
    assert abs(float((coarse.signal == 0).double().mean()) - math.exp(-held)) < 0.02
    assert abs(float(coarse.signal.mean() / fine.signal.mean()) - 1) < 0.05 and torch.equal(coarse.depth, fine.depth)
    assert bool((fine.signal > 0).all()) and float(fine.signal.std() / fine.signal.mean()) < 0.02
    one = coarse.range[coarse.signal > 0]
    assert 0.2 < float(one.std()) < 0.32 and float(fine.range.std()) < 0.01             # one drop anywhere in 1 m: 0.29 m
    assert 3.5 <= float(one.min()) and float(one.max()) <= 4.5


def test_puffs_add_up_wherever_they_are_cut():
    """Two puffs in the same place are one of twice the depth; what lies behind the wall does nothing; light is lost only once."""
    beam = torch.zeros(1, 3, dtype=F64), torch.tensor([[[1.0, 0.0, 0.0]]], dtype=F64)
    run = lambda puffs, limit=60.0: cross(*beam, torch.full((1, 1), limit, dtype=F64), cloud(puffs), 0.5, 1.5, 40.0)
    one, two = run([[5, 0, 0, 1, 0.8]]), run([[5, 0, 0, 1, 0.5], [5, 0, 0, 1, 0.3]])
    assert all(torch.allclose(a, b, rtol=1e-12) for a, b in zip(one, two))
    cut = run([[5, 0, 0, 1, 0.8]], limit=5.0)                              # the wall stands in the middle of the puff
    assert abs(float(cut.depth) - 0.4) < 1e-12 and 4.0 < float(cut.range) < 5.0
    assert [float(v) for v in run([[5, 0, 0, 1, 0.8]], limit=3.9)] == [0.0, 0.0, math.inf]
    alone, behind = run([[9, 0, 0, 1, 0.8]]), run([[5, 0, 0, 1, 1.0], [9, 0, 0, 1, 0.8]])
    assert float(behind.range) < 6.0 and float(behind.signal) > float(alone.signal)
    veiled = run([[0.2, 0, 0, 0.2, 1.0], [9, 0, 0, 1, 0.8]])               # a veil inside the blind zone: takes light, gives no echo
    assert abs(float(veiled.signal) / float(alone.signal) - math.exp(-2)) < 1e-9 and float(veiled.range) == float(alone.range)


def test_spray_returns_are_labelled_and_the_stronger_one_wins():
    near = look([[3.0, 0.0, 2.0, 0.5, 0.2]])                               # 3 m away: brighter than the wall
    assert share(near, SPRAY) == 1.0 and bool(((near.ranges[:, 0] > 2.5) & (near.ranges[:, 0] < 3.5)).all())
    assert bool((near.clear[:, 0] - WALL).abs().max() < 1e-9)
    assert torch.allclose(near.hits[:, 0, 0], near.ranges[:, 0])
    thin = [[18.0, 0.0, 2.0, 0.5, 0.1]]                                    # seen alone, but fainter than a wall 2 m behind it
    assert share(look(thin, wall=False), SPRAY) > 0.95 and share(look(thin), OBJECT) == 1.0
    sky = look([[18.0, 0.0, 2.0, 0.5, 2.0]], wall=False)                   # nothing behind it
    assert share(sky, SPRAY) > 0.5 and bool((sky.clear_source[:, 0] == NONE).all())


def test_a_fainter_echo_returns_less_often():
    """Nothing behind the spray: the share of echoes follows the lidar's rule, from always to never."""
    shares = []
    for depth in (0.3, 0.1, 0.05, 0.03, 0.01):
        s = look([[30.0, 0.0, 2.0, 0.5, depth]], wall=False)
        b = cross(torch.tensor([[0, 0, 2.0]], dtype=F64), torch.tensor([[[1.0, 0, 0]]], dtype=F64), torch.full((1, 1), 60.0, dtype=F64),
                  cloud([[30.0, 0.0, 2.0, 0.5, depth]]), 0.5, 1.5, 40.0)
        want = 0.9 ** ((0.10 / 90.0 ** 2 / float(b.signal)) ** 5)
        assert abs(share(s, SPRAY) - want) < 0.03
        shares.append(share(s, SPRAY))
    assert shares == sorted(shares, reverse=True) and shares[0] > 0.6 and shares[-1] == 0.0


def test_a_beam_that_misses_and_an_empty_cloud_change_nothing():
    miss = look([[3.0, 1.01, 2.0, 1.0, 9.0], [-3.0, 0.0, 2.0, 1.0, 9.0], [3.0, 0.0, 2.0, 0.0, 9.0], [3.0, 0.0, 2.0, 1.0, 0.0]], n=50)
    assert share(miss, OBJECT) == 1.0 and bool((miss.light[:, 0] == 1.0).all())
    assert share(miss, SPRAY, beam=2) == 1.0                               # another beam does meet the first puff
    for kw in ({}, {"water": "angle"}):
        dry, _ = rough_scan(**kw)
        lid = SeaLidar(LidarCfg(channels=6, vertical_fov=(-20.0, 5.0), horizontal_res=15.0, mount=(0.0, 0.0, 2.0), **kw), dtype=F64)
        from usv_core import SeaCfg, SineWaveField
        sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), num_envs=2, dtype=F64, seed=3)
        empty = SprayCloud(HullCfg(), 2, dtype=F64)                        # nobody has slammed yet
        s = lid.scan(pose(n=2, yaw=0.4, roll=0.1), sea, 5.0, objects=objects([circle(8.0, 3.0, 1.0, top=3.0)], n=2),
                     generator=gen(), spray=empty)
        assert torch.equal(s.ranges, dry.ranges) and torch.equal(s.source, dry.source) and torch.equal(s.hits, dry.hits)
        assert torch.equal(s.clear, dry.ranges) and torch.equal(s.clear_source, dry.source) and bool((s.light == 1.0).all())
        assert dry.clear is None and dry.clear_source is None and dry.light is None


def test_a_lidar_inside_a_puff():
    """Half the puff lies ahead of every beam: half the depth, and an echo from all around, not closer than the blind zone."""
    s = look([[0.0, 0.0, 2.0, 2.0, 1.0]], n=200, wall=False)
    assert torch.allclose(s.light, torch.full_like(s.light, math.exp(-1.0)), rtol=1e-9)
    assert bool((s.source == SPRAY).all()) and 0.5 < float(s.ranges.min()) <= float(s.ranges.max()) < 2.0
    thick = look([[0.0, 0.0, 2.0, 2.0, 1e4]], n=200)                       # one sees nothing but its near edge
    assert bool((thick.source[:, 0] != OBJECT).all()) and float(thick.light.max()) < 1e-300


def test_water_through_spray_loses_by_its_own_rule():
    """Straight down on flat water: clear under "angle", it returns for certain; a puff below the lidar takes that away."""
    for water in ("solid", "angle"):
        lid = SeaLidar(LidarCfg(channels=1, vertical_fov=(-90.0, -90.0), horizontal_res=360.0, mount=(0.0, 0.0, 3.0), water=water, blind=5.0),
                       dtype=F64)
        got = []
        for depth in (0.0, 1.0, 30.0):
            s = lid.scan(pose(n=500), FlatWater(500, dtype=F64), 0.0, generator=gen(), spray=cloud([[0, 0, 1.5, 0.5, depth]], 500))
            assert bool((s.clear_source == WATER).all())
            got.append(share(s, WATER))
        assert got[0] == 1.0 and got[1] > 0.99 and got[2] == 0.0


def test_settings_that_make_no_sense_are_refused():
    for name, (lo, hi) in SPRAY_LIMITS.items():
        for bad in (0.0, -1.0, lo * 0.99, hi * 1.01, math.inf, math.nan):
            with pytest.raises(ValueError, match=name):
                SeaLidar(LidarCfg(**{name: bad}))
    with pytest.raises(ValueError, match="ref_range"):
        look([[3, 0, 2, 1, 1]], n=1, ref_range=0.0)
    with pytest.raises(ValueError, match="boats"):
        ring().scan(pose(n=2), FlatWater(2, dtype=F64), 0.0, spray=cloud([[3, 0, 2, 1, 1]], 3))


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_every_limit_with_the_others_at_theirs(dtype):
    """All corners of the settings, against puffs from dust to a wall of water, around and far from the lidar."""
    puffs = [[x, 0.0, 2.0, r, d] for x in (0.0, 2.0, 59.0) for r in (0.01, 1.0, 50.0) for d in (1e-30, 1.0, 1e30)] + [[0] * 5]
    n = len(puffs)
    c = SimpleNamespace(pos=torch.tensor(puffs, dtype=dtype)[:, None, :3], radius=torch.tensor(puffs, dtype=dtype)[:, None, 3],
                        drop=torch.tensor(DROPS, dtype=dtype).repeat(n)[:n, None],
                        depth=lambda: torch.tensor(puffs, dtype=dtype)[:, None, 4])
    s0 = pose(n=n)
    s0 = type(s0)(*(getattr(s0, f).to(dtype) for f in ("pos", "quat", "lin_vel", "ang_vel")))
    names = list(SPRAY_LIMITS) + ["ref_range", "water"]
    for values in itertools.product(*SPRAY_LIMITS.values(), (1e-3, MAX_REF_RANGE), ("solid", "angle")):
        kw = dict(zip(names, values))
        lid = SeaLidar(LidarCfg(channels=2, vertical_fov=(-30.0, 0.0), horizontal_res=120.0, mount=(0, 0, 2.0), max_range=60.0, **kw), dtype=dtype)
        s = lid.scan(s0, FlatWater(n, dtype=dtype), 0.0, generator=gen(), spray=c)
        assert not bool(torch.isnan(s.ranges).any() | torch.isnan(s.light).any()), kw
        assert torch.equal(torch.isfinite(s.ranges), s.source != NONE), kw
        echo = s.source == SPRAY
        assert bool((s.ranges[echo] >= kw["blind"] * 0.999).all()) and bool((s.ranges[echo] <= 60.0 * 1.001).all()), kw
        assert 0.0 <= float(s.light.min()) and float(s.light.max()) <= 1.0, kw
        assert bool((s.source[-1] == s.clear_source[-1]).all()) and bool((s.light[-1] == 1.0).all()), kw       # the empty slot
        if kw["ref_range"] < 1:
            assert int(echo.sum()) == 0 or kw["blind"] < 1, kw              # a blind lidar reports no echo


def test_a_boat_with_not_a_number_sees_nothing_new():
    s0 = pose(n=2)
    s0.pos[0] = math.nan
    s = ring().scan(s0, FlatWater(2, dtype=F64), 0.0, generator=gen(), spray=cloud([[3, 0, 2, 1, 1.0]], 2))
    assert not bool((s.source[0] == SPRAY).any()) and bool((s.source[1] == SPRAY).any())


def test_a_slam_reaches_the_lidar():
    """The cloud of interference.py: a bow that drops on the water throws spray that a lidar 0.6 m up reports."""
    hull, n = HullCfg(shape="wigley", length=6.1, beam=2.72, draft=0.6, freeboard=0.4, com=(0, 0, -0.1), bow_freeboard=0.97), 16
    spray, sea, lid = SprayCloud(hull, n, dtype=F64, seed=1), FlatWater(n, dtype=F64), ring()
    lid = SeaLidar(LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, mount=(0, 0, 0.7), max_range=60.0, level=True), dtype=F64)
    total = 0
    for i in range(40):
        s0 = pose(n=n)
        s0.pos[:, 2], s0.lin_vel[:, 2] = -0.1 + max(0.0, 0.9 - 2.5 * i / 30), -2.5
        spray.step(s0, sea, i / 30, 1 / 30)
        s = lid.scan(s0, sea, i / 30, generator=gen(i), spray=spray)
        total += int((s.source == SPRAY).sum())
        assert bool((s.light < 1.0)[s.source == SPRAY].all())
    assert bool((spray.slams == 1).all()) and total > 50


@pytest.mark.parametrize("lumps, ragged", [(1, 0.0), (8, 0.0), (8, 1.0)])
def test_the_lumps_of_the_cloud_are_what_the_beams_meet(lumps, ragged):
    """A SprayCloud gives the same as its balls handed over as puffs, one by one; with one even lump, the same as its puffs."""
    c, g = SprayCloud(HullCfg(), 6, SprayCfg(source="wedge", lumps=lumps, ragged=ragged, puffs=24, fingers=2), dtype=F64), gen()
    c.pos[:], c.radius[:] = torch.rand(6, 24, 3, generator=g, dtype=F64) * 6 - 3, 0.2 + torch.rand(6, 24, generator=g, dtype=F64)
    c.mass[:], c.drop[:] = 3.0 * torch.rand(6, 24, generator=g, dtype=F64), 2e-3
    b = c.balls()
    flat = SimpleNamespace(pos=b.pos.flatten(1, 2), radius=b.radius.flatten(1), drop=c.drop.repeat_interleave(lumps, 1), depth=lambda: b.depth.flatten(1),
                           balls=lambda: Balls(b.pos.flatten(1, 2)[:, :, None], *(v.flatten(1)[..., None] for v in (b.radius, b.depth, b.phase)), ragged))
    even = SimpleNamespace(pos=c.pos, radius=c.radius, drop=c.drop, depth=c.depth)
    d = torch.nn.functional.normalize(torch.randn(6, 300, 3, generator=g, dtype=F64), dim=-1)
    got, want, whole = (cross(torch.zeros(6, 3, dtype=F64), d, torch.full((6, 300), 60.0, dtype=F64), v, 0.5, 1.5, 40.0, "torch", gen())
                        for v in (c, flat, even))
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and float((got.depth > 0.1).double().mean()) > 0.1
    if lumps == 1:
        assert all(torch.equal(a, b) for a, b in zip(got, whole))
    else:
        assert float((got.depth - whole.depth).abs().max()) > 1.0                           # some see a gap, others a lump
        assert bool((got.depth[whole.depth == 0] == 0).all())                               # and none where there was no puff


@pytest.mark.parametrize("lumps, ragged", [(1, 0.0), (8, 0.0), (8, 1.0), (16, 2.0)])
@pytest.mark.skipif(not lidar_warp.available("cuda" if torch.cuda.is_available() else "cpu"), reason="needs Warp and an NVIDIA GPU")
def test_torch_and_warp_agree(lumps, ragged):
    """With drops too many to count, beam by beam; with a few large drops, in the share of echoes, their mean and their scatter."""
    n, g = 64, torch.Generator("cuda").manual_seed(0)
    r = lambda *shape: torch.rand(*shape, generator=g, device="cuda")
    depth = 10 ** (5 * r(n, 96) - 4) * (r(n, 96) > 0.3)
    p = SimpleNamespace(pos=r(n, 96, 3) * 12 - 6, radius=0.05 + 1.5 * r(n, 96), drop=torch.full((n, 96), 1e-9, device="cuda"), depth=lambda: depth)
    kind = torch.arange(96, device="cuda").expand(n, -1)
    p.balls = lambda: split(p.pos, p.radius, depth, kind, lumps, ragged)
    d = torch.nn.functional.normalize(r(n, 200, 3) - 0.5, dim=-1)
    run = lambda limit, blind, pulse: [cross(torch.zeros(n, 3, device="cuda"), d, limit, p, blind, pulse, 40.0, how, g) for how in ("torch", "warp")]
    for blind, pulse in ((0.5, 1.5), (0.1, 0.1), (5.0, 5.0)):
        a, b = run(60 * r(n, 200), blind, pulse)
        assert torch.allclose(a.depth, b.depth, rtol=2e-3, atol=1e-6) and float((a.signal > 0).float().mean()) > 0.1
        assert float(((a.signal - b.signal).abs() > 5e-3 * a.signal + 1e-9).float().mean()) < 2e-3
        assert float(((a.range - b.range).nan_to_num(0.0).abs() > 0.01).float().mean()) < 2e-3
    depth, p.drop = 1e-2 * depth.clamp(max=1.0), 1e-3 + 2e-3 * r(n, 96)
    a, b = run(torch.full((n, 200), 60.0, device="cuda"), 0.5, 1.5)
    hit = [v.signal > 0 for v in (a, b)]
    assert 0.02 < float(hit[0].float().mean()) < 0.98 and abs(float(hit[0].float().mean() - hit[1].float().mean())) < 0.02
    assert abs(float(a.signal.sum() / b.signal.sum()) - 1) < 0.2
    for f in (torch.mean, torch.std):
        assert abs(float(f(a.range[hit[0]]) / f(b.range[hit[1]])) - 1) < 0.1
