"""Lidar against objects and other vessels: hand-checked distances, tops of low objects, per-world isolation."""

import math
import time

import pytest
import torch

from usv_core import (BodyState, FlatWater, LidarCfg, SeaCfg, SeaLidar, SineWaveField, VesselBoxes, WorldObjects, box,
                      capsule, circle)


def still(n=1, pos=(0.0, 0.0, 0.0), yaw=0.0):
    q = torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]]).repeat(n, 1)
    p = torch.tensor([pos], dtype=torch.float32).repeat(n, 1)
    return BodyState(pos=p, quat=q, lin_vel=torch.zeros(n, 3), ang_vel=torch.zeros(n, 3))


def lidar(elevation_deg: float) -> SeaLidar:
    """One channel at a fixed elevation, 4 rays: forward, port, aft, starboard. Mount 1.5 m above the CoM."""
    return SeaLidar(LidarCfg(channels=1, vertical_fov=(elevation_deg, elevation_deg), horizontal_res=90.0, mount=(0.0, 0.0, 1.5)))


def test_horizontal_ray_hits_a_pillar_side():
    objects = WorldObjects(1, 4)
    objects.set(0, [circle(10.0, 0.0, 1.0, top=5.0)])
    r = lidar(0.0).scan(still(), FlatWater(1), 0.0, objects=objects).ranges[0]
    assert r[0].item() == pytest.approx(9.0, abs=1e-4)                       # forward: pillar face at x = 9
    assert torch.isinf(r[1:]).all()                                           # level rays never meet flat water


def test_downward_ray_lands_on_a_low_pontoon_top_and_misses_beside_it():
    objects = WorldObjects(1, 4)
    objects.set(0, [box(6.0, 0.0, 2.0, 2.0, top=0.5)])                        # pontoon x 4..8, deck 0.5 m up
    r = lidar(-10.0).scan(still(), FlatWater(1), 0.0, objects=objects).ranges[0]
    down = math.sin(math.radians(10.0))
    assert r[0].item() == pytest.approx((1.5 - 0.5) / down, abs=1e-3)       # passes over the edge, lands on the deck
    assert r[1].item() == pytest.approx(1.5 / down, abs=1e-3)               # port ray: no pontoon, hits the water


def test_the_sea_wins_when_it_is_nearer():
    objects = WorldObjects(1, 4)
    objects.set(0, [circle(20.0, 0.0, 1.0, top=5.0)])                         # beyond where the ray reaches the water
    r = lidar(-10.0).scan(still(), FlatWater(1), 0.0, objects=objects).ranges[0]
    assert r[0].item() == pytest.approx(1.5 / math.sin(math.radians(10.0)), abs=1e-3)


def test_capsule_wall_and_world_isolation():
    objects = WorldObjects(2, 4)
    objects.set(0, [capsule(-20.0, 12.0, 20.0, 12.0, 0.5, top=3.0)])          # wall along x at y = 12, 1 m thick
    r = lidar(0.0).scan(still(2), FlatWater(2), 0.0, objects=objects).ranges
    assert r[0, 1].item() == pytest.approx(11.5, abs=1e-4)                   # world 0, port ray hits the wall face
    assert torch.isinf(r[1]).all()                                            # world 1 has no wall


def test_another_vessel_is_seen_but_not_your_own_hull():
    # world 0: ego (6.1 x 2.72 m, deck 0.4 m above its CoM) at the origin, tanker (60 x 10 m, deck 3 m up) 25 m to port
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 25.0, 0.0]])
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1)
    boxes, slot = VesselBoxes.build(1, torch.tensor([0, 0]), pos, quat,
                                    half_length=torch.tensor([3.05, 30.0]), half_beam=torch.tensor([1.36, 5.0]),
                                    deck_above_com=torch.tensor([0.4, 3.0]))
    assert slot.tolist() == [0, 1]
    ego = still()
    level = lidar(0.0).scan(ego, FlatWater(1), 0.0, vessels=boxes, rows=[0], self_slot=slot[:1]).ranges[0]
    assert level[1].item() == pytest.approx(20.0, abs=1e-4)                   # port ray: tanker's side at y = 20
    steep = lidar(-30.0)
    with_self = steep.scan(ego, FlatWater(1), 0.0, vessels=boxes, rows=[0]).ranges[0]
    without_self = steep.scan(ego, FlatWater(1), 0.0, vessels=boxes, rows=[0], self_slot=slot[:1]).ranges[0]
    assert with_self[0].item() == pytest.approx((1.5 - 0.4) / 0.5, abs=1e-3)  # would hit its own deck at 2.2 m
    assert without_self[0].item() == pytest.approx(1.5 / 0.5, abs=1e-3)       # own hull left out: hits the water at 3 m


def test_vessel_slots_are_assigned_per_world():
    world = torch.tensor([1, 0, 1, 0, 1])
    pos = torch.zeros(5, 3)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(5, 1)
    boxes, slot = VesselBoxes.build(2, world, pos, quat, 1.0, 1.0, 1.0)
    assert slot.tolist() == [0, 0, 1, 1, 2]
    assert boxes.active.sum(-1).tolist() == [2, 3]
    with pytest.raises(ValueError):
        VesselBoxes.build(2, world, pos, quat, 1.0, 1.0, 1.0, max_per_world=2)


def test_no_objects_means_the_same_scan_as_before():
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), 3, seed=0)
    g = torch.Generator().manual_seed(1)
    q = torch.randn(3, 4, generator=g) * torch.tensor([0.1, 0.1, 1.0, 1.0])
    s = BodyState(pos=torch.randn(3, 3, generator=g), quat=q / q.norm(dim=-1, keepdim=True),
                  lin_vel=torch.zeros(3, 3), ang_vel=torch.zeros(3, 3))
    lid = SeaLidar(LidarCfg())
    plain = lid.scan(s, sea, 2.0).ranges
    empty = lid.scan(s, sea, 2.0, objects=WorldObjects(3, 4)).ranges
    assert torch.equal(torch.nan_to_num(plain, posinf=-1), torch.nan_to_num(empty, posinf=-1))


def test_speed_256_worlds_16_objects():
    n = 256
    objects = WorldObjects(n, 16)
    g = torch.Generator().manual_seed(0)
    objects.kind = torch.randint(0, 3, (n, 16), generator=g)
    objects.a = torch.randn(n, 16, 2, generator=g) * 40
    objects.b = torch.rand(n, 16, 2, generator=g) * 5 + 1
    objects.radius = torch.rand(n, 16, generator=g)
    objects.top = torch.rand(n, 16, generator=g) * 4
    objects.active[:] = True
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), n, seed=0)
    lid = SeaLidar(LidarCfg())
    s = still(n)
    t0 = time.perf_counter()
    base = lid.scan(s, sea, 1.0).ranges
    t1 = time.perf_counter()
    with_obj = lid.scan(s, sea, 1.0, objects=objects).ranges
    t2 = time.perf_counter()
    assert (torch.nan_to_num(with_obj, posinf=1e9) <= torch.nan_to_num(base, posinf=1e9)).all()   # objects only shorten rays
    print(f"lidar, 256 worlds x 2,880 rays on CPU: sea only {1e3 * (t1 - t0):.0f} ms, + 16 objects {1e3 * (t2 - t1):.0f} ms")
