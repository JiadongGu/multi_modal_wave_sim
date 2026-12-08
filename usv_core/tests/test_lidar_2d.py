"""The 2D / 2.5D lidar mode (LidarCfg.level), the source tags, noise and dropouts, and the sector reduction.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_lidar_2d.py -q
"""

import math

import torch

from usv_core import BodyState, FlatWater, LidarCfg, SeaLidar, VesselBoxes, WorldObjects, box, circle
from usv_core.conventions import body_to_world
from usv_core.lidar import NONE, OBJECT, VESSEL, WATER, sectors

F64 = torch.float64


def pose(n=1, yaw=0.0, roll=0.0, pitch=0.0):
    cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    q = torch.tensor([[sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                       cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy]], dtype=F64).repeat(n, 1)
    z = torch.zeros(n, 3, dtype=F64)
    return BodyState(pos=z.clone(), quat=q, lin_vel=z.clone(), ang_vel=z.clone())


def ring(rows=(0.0, 0.0), channels=1, **kw):
    return SeaLidar(LidarCfg(channels=channels, vertical_fov=rows, horizontal_res=9.0, mount=(0.0, 0.0, 2.0),
                             max_range=100.0, **kw), dtype=F64)


def objects(shapes, n=1):
    o = WorldObjects(n, len(shapes), dtype=F64)
    for w in range(n):
        o.set(w, shapes)
    return o


def test_level_ring_stays_level_when_the_hull_rolls_and_pitches():
    sea = FlatWater(1, dtype=F64)
    tilted = pose(roll=math.radians(15), pitch=math.radians(5))
    fixed = ring().scan(tilted, sea, 0.0)
    level = ring(level=True).scan(tilted, sea, 0.0)
    assert bool(torch.isfinite(fixed.ranges).any())                       # the hull-fixed ring dips into the water
    assert int((fixed.source == WATER).sum()) > 0
    assert bool(torch.isinf(level.ranges).all()) and bool((level.source == NONE).all())   # the level one does not


def test_level_ring_range_and_bearing_with_heading_and_roll():
    """Bow to +y (yaw 90 deg), rolled 10 deg: the pillar at (20, 0) is dead to starboard (body azimuth -90 deg =
    sector 30 of 40); the range is from where the rolled mount actually is to the pillar's surface along +x."""
    st = pose(yaw=math.pi / 2, roll=math.radians(10))
    lid = ring(level=True)
    scan = lid.scan(st, FlatWater(1, dtype=F64), 0.0, objects=objects([circle(20.0, 0.0, 1.0, top=4.0)]))
    origin = (st.pos + body_to_world(st.quat, torch.tensor([[0.0, 0.0, 2.0]], dtype=F64)))[0]
    expect = 20.0 - math.sqrt(1.0 - float(origin[1]) ** 2) - float(origin[0])
    assert abs(float(scan.ranges[0, 30]) - expect) < 1e-9 and int(scan.source[0, 30]) == OBJECT
    assert int(torch.isfinite(scan.ranges[0]).sum()) <= 3                # only the sectors facing the pillar


def test_source_tags_water_object_vessel_and_sky():
    """Rows -10, 0, +10 deg at 2 m, level boat: low rays meet the water at 2 / sin(10 deg) = 11.5 m; a pillar (top
    4 m) 8 m ahead is seen by all three rows; another hull 15 m astern by the low and level rows; open sky is NONE."""
    lid = ring(rows=(-10.0, 10.0), channels=3, level=True)
    hull = VesselBoxes(torch.tensor([[[-15.0, 0.0]]], dtype=F64), torch.tensor([[[5.0, 2.0]]], dtype=F64),
                       torch.zeros(1, 1, dtype=F64), torch.tensor([[2.5]], dtype=F64), torch.ones(1, 1, dtype=torch.bool))
    scan = lid.scan(pose(), FlatWater(1, dtype=F64), 0.0, objects=objects([circle(8.0, 0.0, 1.0, top=4.0)]), vessels=hull)
    src = scan.source.reshape(3, 40)
    ahead, astern, side = 0, 20, 10
    assert [int(src[row, ahead]) for row in range(3)] == [OBJECT, OBJECT, OBJECT]
    assert int(src[0, astern]) == VESSEL and int(src[1, astern]) == VESSEL
    assert int(src[0, side]) == WATER and abs(float(scan.ranges.reshape(3, 40)[0, side]) - 2 / math.sin(math.radians(10))) < 1e-4   # march + 10 bisections
    assert int(src[2, side]) == NONE and math.isinf(float(scan.ranges.reshape(3, 40)[2, side]))


def test_two_rows_see_a_low_pontoon_that_one_row_passes_over():
    """Pontoon top 0.6 m, 15 m ahead. A level ray at 2 m passes over it; a -6 deg row is at 0.42 m there."""
    obj = objects([box(16.0, 0.0, 1.0, 4.0, top=0.6)])
    one = ring(level=True).scan(pose(), FlatWater(1, dtype=F64), 0.0, objects=obj)
    two_lidar = ring(rows=(-6.0, 0.0), channels=2, level=True)
    two = two_lidar.scan(pose(), FlatWater(1, dtype=F64), 0.0, objects=obj)
    assert math.isinf(float(one.ranges[0, 0]))
    sec = sectors(two.ranges, two_lidar.cfg)
    assert sec.shape == (1, 40) and abs(float(sec[0, 0]) - 15.0 / math.cos(math.radians(6))) < 1e-6


def test_noise_and_dropouts():
    n = 256
    obj = objects([circle(10.0, 0.0, 1.0, top=4.0), circle(-10.0, 0.0, 1.0, top=4.0),
                   circle(0.0, 10.0, 1.0, top=4.0), circle(0.0, -10.0, 1.0, top=4.0)], n=n)
    st, sea = pose(n=n), FlatWater(n, dtype=F64)
    clean = ring(level=True).scan(st, sea, 0.0, objects=obj)
    same = ring(level=True, noise_std=0.0).scan(st, sea, 0.0, objects=obj)
    assert torch.equal(clean.ranges, same.ranges)
    noisy = ring(level=True, noise_std=0.1).scan(st, sea, 0.0, objects=obj, generator=torch.Generator().manual_seed(0))
    found = torch.isfinite(clean.ranges)
    err = (noisy.ranges - clean.ranges)[found]
    assert abs(float(err.mean())) < 0.02 and abs(float(err.std()) - 0.1) < 0.01
    assert torch.equal(torch.isfinite(noisy.ranges), found)               # noise never creates or removes a return
    gone = ring(level=True, dropout=1.0).scan(st, sea, 0.0, objects=obj, generator=torch.Generator().manual_seed(0))
    assert bool(torch.isinf(gone.ranges).all()) and bool((gone.source == NONE).all())
    half = ring(level=True, dropout=0.5).scan(st, sea, 0.0, objects=obj, generator=torch.Generator().manual_seed(1))
    kept = float(torch.isfinite(half.ranges)[found].double().mean())
    assert 0.45 < kept < 0.55
