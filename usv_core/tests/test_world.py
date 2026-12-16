"""World objects: signed distances against hand calculations, per-world isolation, vessel clearance, berths."""

import math
import time

import pytest
import torch

from usv_core import Berths, Fleet, VesselGroup, WorldObjects, box, capsule, circle, footprint_outline, polyline
from usv_core.model import ZeroModel


def yaw_quat(yaw: float, n: int = 1) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]]).repeat(n, 1)


def sd(objects, points, world=0):
    xy = torch.zeros(objects.num_worlds, len(points), 2)
    xy[world] = torch.tensor(points)
    return objects.signed_distance(xy)[0][world]


def test_circle_capsule_box_match_hand_calculations():
    w = WorldObjects(1, 4)
    w.set(0, [circle(10.0, 0.0, 2.0)])
    d = sd(w, [(0.0, 0.0), (10.0, 0.0), (13.0, 4.0)])
    assert torch.allclose(d, torch.tensor([8.0, -2.0, 3.0]))                 # outside, centre (inside), diagonal
    w.set(0, [capsule(0.0, 0.0, 10.0, 0.0, 1.0)])
    d = sd(w, [(5.0, 4.0), (-3.0, 4.0), (5.0, 0.5)])
    assert torch.allclose(d, torch.tensor([3.0, 4.0, -0.5]))                 # beside, past the end (corner 5 m), inside
    w.set(0, [box(0.0, 0.0, 4.0, 2.0, yaw=math.pi / 2)])                       # 8 x 4 box turned 90 deg: long along y
    d = sd(w, [(0.0, 7.0), (5.0, 0.0), (0.0, 0.0), (6.0, 7.0)])
    assert torch.allclose(d, torch.tensor([3.0, 3.0, -2.0, 5.0]), atol=1e-5)  # end, side, centre, corner: 4 and 3 past -> 5


def test_nearest_of_several_and_inactive_slots_ignored():
    w = WorldObjects(1, 5)
    w.set(0, [circle(20.0, 0.0, 1.0), circle(5.0, 0.0, 1.0)])
    dist, idx = w.signed_distance(torch.zeros(1, 1, 2))
    assert dist.item() == pytest.approx(4.0) and idx.item() == 1
    w.clear([0])
    assert torch.isinf(w.signed_distance(torch.zeros(1, 1, 2))[0]).all()     # empty world: no object anywhere
    assert int(w.count()[0]) == 0


def test_each_world_only_sees_its_own_objects():
    w = WorldObjects(3, 4)
    w.set(0, [circle(3.0, 0.0, 1.0)])
    w.set(2, [box(0.0, 10.0, 1.0, 1.0)])
    dist = w.signed_distance(torch.zeros(3, 1, 2))[0][:, 0]
    assert dist[0] == pytest.approx(2.0) and torch.isinf(dist[1]) and dist[2] == pytest.approx(9.0)


def test_vessel_beside_a_pier_reports_the_gap_and_touching_is_a_collision():
    w = WorldObjects(2, 4)
    pier = capsule(-20.0, 5.0, 20.0, 5.0, 1.0)                                # pier along x, its edge at y = 4
    w.set(0, [pier])
    w.set(1, [pier])
    outline = footprint_outline(6.0, 2.0, n=24)                              # 6 m x 2 m hull
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 3.1, 0.0]])                    # world 1's hull reaches y = 4.1: inside
    gap, idx, point = w.clearance(pos, yaw_quat(0.0, 2), outline)
    assert gap[0].item() == pytest.approx(3.0, abs=1e-4)                      # hull side at y = 1, pier edge at y = 4
    assert torch.allclose(point[0], torch.tensor([0.0, 1.0]), atol=1e-4)
    assert gap[1] < 0
    assert w.collided(pos, yaw_quat(0.0, 2), outline).tolist() == [False, True]
    # turned 90 deg the hull points at the pier: its bow is 3 m out, so the gap shrinks to 1 m
    gap_turned = w.clearance(pos[:1], yaw_quat(math.pi / 2), outline, rows=[0])[0]
    assert gap_turned.item() == pytest.approx(1.0, abs=1e-4)


def test_direction_points_away_from_the_nearest_object():
    w = WorldObjects(1, 2)
    w.set(0, [circle(10.0, 0.0, 2.0)])
    d = w.direction(torch.tensor([[[0.0, 0.0], [10.0, 5.0]]]))[0]
    assert torch.allclose(d, torch.tensor([[-1.0, 0.0], [0.0, 1.0]]), atol=1e-3)


def test_rows_with_several_vessels_per_world_and_a_treadmill_shift():
    w = WorldObjects(2, 3)
    w.set(0, [circle(15.0, 0.0, 1.0)])
    w.set(1, [circle(-15.0, 0.0, 1.0)])
    ego = VesselGroup.per_world("ego", 2, 2, ZeroModel())                    # two vessels in each world
    fleet = Fleet(2, [ego])
    outline = footprint_outline(4.0, 1.0)
    plot = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-5.0, 0.0, 0.0]])
    q = yaw_quat(0.0, 4)

    def gaps():
        voyage = plot + fleet.world_offset[ego.world]
        return w.clearance(voyage, q, outline, rows=ego.world)[0]

    before = gaps()
    assert torch.allclose(before, torch.tensor([12.0, 7.0, 12.0, 7.0]), atol=1e-4)
    shift = torch.tensor([[6.0, 0.0, 0.0], [0.0, 0.0, 0.0]])                  # world 0 moved back 6 m
    plot = plot - shift[ego.world]
    fleet.apply_shift(shift)
    assert torch.allclose(gaps(), before, atol=1e-4)                          # objects stay put in the sea


def test_polyline_wall_and_assets_registry():
    w = WorldObjects(1, 6)
    wall = polyline([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)], half_thickness=0.5, asset="harbour_wall")
    w.set(0, wall + [circle(30.0, 0.0, 1.0, asset="buoy_red")])
    d = sd(w, [(5.0, 3.0), (13.0, 5.0)])
    assert torch.allclose(d, torch.tensor([2.5, 2.5]))
    assert w.assets == ["harbour_wall", "buoy_red"]
    assert w.asset_id[0, :3].tolist() == [0, 0, 1]
    with pytest.raises(ValueError):
        w.set(0, [circle(0, 0, 1)] * 7)                                       # more than the slots allow


def test_rect_outline_for_boxy_hulls_and_berth_errors():
    rect = footprint_outline(4.0, 2.0, n=8, style="rect")
    assert rect[:, 0].abs().max() == pytest.approx(2.0) and rect[:, 1].abs().max() == pytest.approx(1.0)
    assert any(torch.allclose(p, torch.tensor([2.0, 1.0])) for p in rect)    # reaches the corner, unlike an ellipse
    berths = Berths(torch.tensor([[10.0, 0.0]]), torch.tensor([math.pi / 2]))
    dist, err = berths.error(torch.tensor([[7.0, 4.0, 0.0]]), torch.tensor([-math.pi]))
    assert dist.item() == pytest.approx(5.0) and err.item() == pytest.approx(math.pi / 2)


def test_speed_4096_worlds_16_objects():
    w = WorldObjects(4096, 16)
    g = torch.Generator().manual_seed(0)
    w.kind = torch.randint(0, 3, (4096, 16), generator=g)
    w.a = torch.randn(4096, 16, 2, generator=g) * 40
    w.b = torch.rand(4096, 16, 2, generator=g) * 5 + 1
    w.radius = torch.rand(4096, 16, generator=g)
    w.active[:] = True
    outline = footprint_outline(6.0, 2.7)
    pos = torch.zeros(4096, 3)
    t0 = time.perf_counter()
    gap = w.clearance(pos, yaw_quat(0.3, 4096), outline)[0]
    dt = time.perf_counter() - t0
    assert torch.isfinite(gap).all()
    print(f"clearance for 4,096 worlds x 16 objects x 12 footprint points: {dt * 1e3:.1f} ms on CPU")
    assert dt < 2.0


def test_set_slot_matches_set_per_world_and_respects_active():
    import math as _m
    W = 3
    a, b = WorldObjects(W, 2), WorldObjects(W, 2)
    centres = torch.tensor([[5.0, 0.0], [0.0, 8.0], [-3.0, -3.0]])
    for w in range(W):
        a.set(w, [circle(*centres[w].tolist(), 1.5, top=4.0)])
    b.set_slot(0, "circle", centres, radius=1.5, top=4.0)
    pts = torch.tensor([[[0.0, 0.0], [5.0, 3.0]]] * W)
    assert torch.allclose(a.signed_distance(pts)[0], b.signed_distance(pts)[0])
    b.set_slot(1, "box", torch.tensor([[20.0, 0.0]] * W), torch.tensor([[6.0, 1.5]] * W), yaw=torch.tensor([0.0, _m.pi / 2, 0.0]),
               top=0.6, active=torch.tensor([True, False, True]))
    assert b.count().tolist() == [2, 1, 2]
    d, idx = b.signed_distance(torch.tensor([[[12.0, 0.0]]] * W))
    assert abs(d[0, 0].item() - 2.0) < 1e-5 and idx[0, 0].item() == 1          # box face at x = 14
    assert idx[1, 0].item() == 0                                                 # world 1's box is off: only its circle
