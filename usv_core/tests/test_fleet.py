"""Several vessels per world: shared seas, per-kind force models, treadmill offsets shared within a world."""

import pytest
import torch

from usv_core import (BodyState, ColumnBuoyancy, Composite, FlatWater, Fleet, HullCfg, HullGeometry, HydroDamping,
                      LidarCfg, ModelContext, SeaCfg, SeaLidar, SineWaveField, TwinThruster, VesselGroup)

EGO = HullCfg(shape="wigley", length=6.1, beam=2.72, draft=0.6, freeboard=0.4, columns=(8, 4), com=(0.0, 0.0, -0.1))
TANKER = HullCfg(shape="wigley", length=60.0, beam=10.0, draft=4.0, freeboard=3.0, columns=(8, 4), com=(0.0, 0.0, -0.5))


def forces_for(cfg):
    geo = HullGeometry(cfg)
    return Composite({"b": ColumnBuoyancy(geo), "d": HydroDamping(geo), "t": TwinThruster(geo)})


def boats(n, seed=0, spread=20.0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, 4, generator=g) * torch.tensor([0.1, 0.1, 1.0, 1.0])
    q = q / q.norm(dim=-1, keepdim=True)
    return BodyState(pos=torch.randn(n, 3, generator=g) * torch.tensor([spread, spread, 0.3]), quat=q,
                     lin_vel=torch.randn(n, 3, generator=g), ang_vel=torch.randn(n, 3, generator=g) * 0.3)


def ctx(n, t=4.2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return ModelContext(t=t, dt=1 / 120, actions=torch.rand(n, 2, generator=g) * 2 - 1)


def test_one_vessel_per_world_is_bit_identical_to_the_single_boat_path():
    sea = SineWaveField(SeaCfg(hs=(0.5, 2.0), tp=(5.0, 9.0)), 8, seed=0)
    model = forces_for(EGO)
    s, c = boats(8), ctx(8)
    direct = model(s, ModelContext(t=c.t, dt=c.dt, sea=sea, actions=c.actions))
    group = VesselGroup.per_world("ego", 8, 1, forces_for(EGO))
    via_group = group.wrench(s, c, sea)
    assert torch.equal(direct.force, via_group.force) and torch.equal(direct.torque, via_group.torque)


def test_vessels_in_one_world_share_its_sea_and_other_worlds_differ():
    sea = SineWaveField(SeaCfg(hs=(1.0, 3.0), tp=(5.0, 9.0)), 3, seed=2)
    view = sea.select([0, 0, 1])
    xy = torch.tensor([[3.0, -2.0]]).expand(3, 1, 2)
    h = view.height(xy, 5.0)[:, 0]
    assert h[0] == h[1]
    assert h[0] != h[2]
    own = sea.height(xy, 5.0)[:, 0]                                # each world's sea asked directly (3 rows)
    assert torch.equal(h[0], own[0]) and torch.equal(h[2], own[1])
    assert torch.equal(view.slope(xy, 5.0)[2], sea.slope(xy, 5.0)[1])


def test_per_world_clocks_are_picked_per_vessel():
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), 2, seed=3)
    t_world = torch.tensor([1.0, 7.0])
    view = sea.select([1, 0, 1])
    xy = torch.zeros(3, 1, 2)
    h = view.height(xy, t_world)[:, 0]
    alone = sea.height(torch.zeros(2, 1, 2), t_world)[:, 0]
    assert torch.allclose(h, torch.stack([alone[1], alone[0], alone[1]]))


def test_two_hull_kinds_in_one_world_each_use_their_own_geometry():
    n_worlds = 4
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.5)), n_worlds, seed=4)
    ego = VesselGroup.per_world("ego", n_worlds, 1, forces_for(EGO))
    tanker = VesselGroup.per_world("tanker", n_worlds, 1, forces_for(TANKER))
    fleet = Fleet(n_worlds, [ego, tanker])
    s_ego, s_tanker = boats(n_worlds, seed=5), boats(n_worlds, seed=6)
    s_tanker.pos[:, 1] += 25.0                                          # tanker 25 m abeam
    w_ego = fleet["ego"].wrench(s_ego, ctx(n_worlds), sea)
    w_tanker = fleet["tanker"].wrench(s_tanker, ctx(n_worlds, seed=7), sea)
    # each equals the same hull simulated alone in that world's sea
    alone_ego = forces_for(EGO)(s_ego, ModelContext(t=4.2, dt=1 / 120, sea=sea, actions=ctx(n_worlds).actions))
    alone_tanker = forces_for(TANKER)(s_tanker, ModelContext(t=4.2, dt=1 / 120, sea=sea, actions=ctx(n_worlds, seed=7).actions))
    assert torch.equal(w_ego.force, alone_ego.force) and torch.equal(w_tanker.force, alone_tanker.force)
    # the 60 m hull carries far more buoyancy than the 6 m one
    assert w_tanker.force[:, 2].abs().mean() > 50 * w_ego.force[:, 2].abs().mean()


def test_views_follow_a_resampled_world_sea():
    sea = SineWaveField(SeaCfg(hs=(1.0, 3.0)), 3, seed=8)
    view = sea.select([0, 1, 2, 1])
    xy = torch.tensor([[1.0, 1.0]]).expand(4, 1, 2)
    before = view.height(xy, 2.0)[:, 0].clone()
    sea.resample(torch.tensor([1]))                                     # world 1 gets a new sea
    after = view.height(xy, 2.0)[:, 0]
    assert after[0] == before[0] and after[2] == before[2]              # worlds 0 and 2 untouched
    assert after[1] != before[1] and after[1] == after[3]               # both world-1 vessels see the new sea
    sea.resample()                                                      # all worlds
    assert not torch.equal(view.height(xy, 2.0)[:, 0], after)


def test_treadmill_shift_moves_every_vessel_of_a_world_and_leaves_forces_unchanged():
    n_worlds = 3
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), n_worlds, seed=9)
    ego = VesselGroup.per_world("ego", n_worlds, 1, forces_for(EGO))
    tanker = VesselGroup.per_world("tanker", n_worlds, 1, forces_for(TANKER))
    fleet = Fleet(n_worlds, [ego, tanker])
    plot_ego, plot_tanker = boats(n_worlds, seed=10, spread=8.0), boats(n_worlds, seed=11, spread=8.0)
    plot_ego.pos[1:, :2] *= 0.3                                         # worlds 1, 2: well inside the radius
    plot_ego.pos[0, :2] = torch.tensor([14.0, -3.0])                    # world 0's boat strayed past 10 m
    plot_tanker.pos[:, 1] += 25.0

    def forces():
        return (ego.wrench(ego.voyage_state(plot_ego, fleet.world_offset), ctx(n_worlds), sea),
                tanker.wrench(tanker.voyage_state(plot_tanker, fleet.world_offset), ctx(n_worlds, seed=12), sea))

    before = forces()
    spacing_before = plot_tanker.pos - plot_ego.pos
    shift = fleet.treadmill_shift(plot_ego.pos, radius=10.0)
    assert torch.count_nonzero(shift[1:]) == 0 and torch.allclose(shift[0], torch.tensor([14.0, -3.0, 0.0]))
    plot_ego.pos = plot_ego.pos - shift[ego.world]                       # the engine moves every vessel of world 0
    plot_tanker.pos = plot_tanker.pos - shift[tanker.world]
    fleet.apply_shift(shift)
    after = forces()
    for b, a in zip(before, after):
        assert torch.allclose(b.force, a.force, atol=1e-3) and torch.allclose(b.torque, a.torque, atol=1e-2)
    assert torch.allclose(plot_tanker.pos - plot_ego.pos, spacing_before)          # vessels keep their spacing
    fleet.reset_worlds([0])
    assert torch.count_nonzero(fleet.world_offset) == 0


def test_lidar_against_a_view_matches_one_boat_per_world():
    sea = SineWaveField(SeaCfg(hs=(1.0, 2.0)), 2, seed=13)
    lidar = SeaLidar(LidarCfg(channels=4, horizontal_res=30.0))
    s = boats(2, seed=14, spread=5.0)
    s.pos[:, 2] = 0.0
    direct = lidar.scan(s, sea, 3.0)
    two_per_world = BodyState(pos=s.pos.repeat_interleave(2, 0), quat=s.quat.repeat_interleave(2, 0),
                              lin_vel=s.lin_vel.repeat_interleave(2, 0), ang_vel=s.ang_vel.repeat_interleave(2, 0))
    view = sea.select([0, 0, 1, 1])
    scan = lidar.scan(two_per_world, view, 3.0)
    assert torch.equal(scan.ranges[0::2], direct.ranges) and torch.equal(scan.ranges[1::2], direct.ranges)


def test_flat_water_views_and_sea_state():
    flat = FlatWater(3).select([2, 2, 0, 1])
    assert flat.num_envs == 4 and torch.count_nonzero(flat.height(torch.ones(4, 5, 2), 1.0)) == 0
    sea = SineWaveField(SeaCfg(hs=(1.0, 3.0)), 3, seed=15)
    view = sea.select([2, 0])
    assert torch.equal(view.sea_state()["hs"], sea.sea_state()["hs"][[2, 0]])
    assert torch.equal(view.height_bound(), sea.height_bound()[[2, 0]])


def test_misuse_is_refused():
    sea = SineWaveField(SeaCfg(), 2)
    with pytest.raises(RuntimeError):
        sea.select([0, 1]).resample()                                    # resample the world sea, not a view
    with pytest.raises(IndexError):
        sea.select([0, 2])                                               # no world 2
    with pytest.raises(IndexError):
        Fleet(2, [VesselGroup("ego", torch.tensor([0, 3]), forces_for(EGO))])
    with pytest.raises(ValueError):
        Fleet(2, [VesselGroup.per_world("a", 2, 1, forces_for(EGO)), VesselGroup.per_world("a", 2, 1, forces_for(EGO))])
