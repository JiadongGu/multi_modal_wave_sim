"""The corridor builder (usv_core.corridor): walls, a clear fairway, clutter rules, frames, subset resets.

    PYTHONPATH=usv_core python3 -m pytest usv_core/tests/test_corridor.py -q
"""

import math

import torch

from usv_core import WorldObjects
from usv_core.corridor import CorridorCfg, build_corridor, corridor_ends, corridor_slots
from usv_core.world import BOX

DT = torch.float64


def build(n=64, cfg=None, origin=None, heading=None, seed=0):
    cfg = cfg or CorridorCfg()
    objs = WorldObjects(n, corridor_slots(cfg), dtype=DT)
    origin = torch.zeros(n, 2, dtype=DT) if origin is None else origin
    heading = torch.zeros(n, dtype=DT) if heading is None else heading
    build_corridor(cfg, objs, torch.arange(n), origin, heading, torch.Generator().manual_seed(seed))
    return cfg, objs, origin, heading


def local(p, origin, heading):
    """Voyage-frame points [n, ..., 2] -> channel (s, t)."""
    rel = p - origin.reshape(origin.shape[0], *([1] * (p.dim() - 2)), 2)
    c, s = torch.cos(heading), torch.sin(heading)
    c, s = c.reshape(-1, *([1] * (p.dim() - 2))), s.reshape(-1, *([1] * (p.dim() - 2)))
    return torch.stack([c * rel[..., 0] + s * rel[..., 1], -s * rel[..., 0] + c * rel[..., 1]], -1)


def grid(cfg, s_range, t_range, ns=80, nt=25):
    s = torch.linspace(*s_range, ns, dtype=DT)
    t = torch.linspace(*t_range, nt, dtype=DT)
    S, T = torch.meshgrid(s, t, indexing="ij")
    return torch.stack([S.reshape(-1), T.reshape(-1)], -1)


def clutter_only(objs):
    o = WorldObjects(objs.num_worlds, objs.max_shapes, dtype=DT)
    for name in ("kind", "a", "b", "radius", "yaw", "top", "active"):
        setattr(o, name, getattr(objs, name).clone())
    o.active[:, :2] = False
    return o


def to_world(pts_local, origin, heading):
    c, s = torch.cos(heading)[:, None], torch.sin(heading)[:, None]
    x, y = pts_local[None, :, 0], pts_local[None, :, 1]
    return origin[:, None, :] + torch.stack([c * x - s * y, s * x + c * y], -1)


def test_walls_bound_the_channel_and_the_fairway_is_always_clear():
    cfg, objs, origin, heading = build()
    # points just inside the quay faces are free; just beyond them is inside a wall
    inner = to_world(torch.tensor([[100.0, cfg.width / 2 - 0.05], [100.0, -cfg.width / 2 + 0.05]], dtype=DT), origin, heading)
    outer = to_world(torch.tensor([[100.0, cfg.width / 2 + 0.2], [100.0, -cfg.width / 2 - 0.2]], dtype=DT), origin, heading)
    walls = WorldObjects(objs.num_worlds, 2, dtype=DT)
    for name in ("kind", "a", "b", "radius", "yaw", "top", "active"):
        setattr(walls, name, getattr(objs, name)[:, :2].clone())
    assert bool((walls.signed_distance(inner)[0] > 0).all()) and bool((walls.signed_distance(outer)[0] < 0).all())
    # every point of the fairway, the whole length, is outside all clutter
    fair = to_world(grid(cfg, (0.0, cfg.length), (-cfg.fairway / 2, cfg.fairway / 2)), origin, heading)
    assert float(clutter_only(objs).signed_distance(fair)[0].min()) >= -1e-9


def test_ends_clear_counts_gaps_and_everything_inside_the_quays():
    cfg, objs, origin, heading = build(n=128)
    c = clutter_only(objs)
    for s_range in ((0.0, cfg.end_clear), (cfg.length - cfg.end_clear, cfg.length)):
        pts = to_world(grid(cfg, s_range, (-cfg.width / 2, cfg.width / 2), ns=20, nt=40), origin, heading)
        assert float(c.signed_distance(pts)[0].min()) >= -1e-9
    on = objs.active[:, 2:]
    count = on.sum(-1)
    assert int(count.max()) <= cfg.clutter[1] and float(count.double().mean()) >= cfg.clutter[0]
    # footprints inside the quays: sample each item's outline and check |t| <= width / 2
    half = objs.b[:, 2:]
    rad = objs.radius[:, 2:]
    ang = torch.linspace(0, 2 * math.pi, 33, dtype=DT)[:-1]
    for k in range(cfg.clutter[1]):
        box = objs.kind[:, 2 + k] == BOX
        ex = torch.where(box[:, None], half[:, k, 0:1] * torch.sign(torch.cos(ang))[None], rad[:, k, None] * torch.cos(ang)[None])
        ey = torch.where(box[:, None], half[:, k, 1:2] * torch.sign(torch.sin(ang))[None], rad[:, k, None] * torch.sin(ang)[None])
        pts = objs.a[:, 2 + k, None, :] + torch.stack([ex, ey], -1)                  # heading 0: local = world axes
        t = local(pts, origin, heading)[..., 1]
        assert bool(((t.abs() <= cfg.width / 2 + 1e-9) | ~on[:, k, None]).all())
    # bounding-circle gaps
    bound = torch.where(objs.kind[:, 2:] == BOX, half.norm(dim=-1), rad)
    for i in range(cfg.clutter[1]):
        for j in range(i + 1, cfg.clutter[1]):
            gap = (objs.a[:, 2 + i] - objs.a[:, 2 + j]).norm(dim=-1) - bound[:, i] - bound[:, j]
            both = on[:, i] & on[:, j]
            assert bool(((gap >= cfg.min_gap - 1e-9) | ~both).all())


def test_rotated_and_moved_channel_keeps_its_shape():
    n = 16
    origin = torch.tensor([[100.0, -50.0]], dtype=DT).repeat(n, 1)
    heading = torch.full((n,), math.pi / 2, dtype=DT)
    cfg, objs, _, _ = build(n=n, origin=origin, heading=heading, seed=3)
    _, ref, _, _ = build(n=n, seed=3)                                   # same draws, unrotated
    assert torch.allclose(local(objs.a, origin, heading), ref.a, atol=1e-9)
    start, goal = corridor_ends(cfg, origin, heading)
    assert torch.allclose(start, torch.tensor([[100.0, -50.0 + cfg.end_clear / 2]], dtype=DT).repeat(n, 1))
    assert torch.allclose(goal, torch.tensor([[100.0, -50.0 + cfg.length - cfg.end_clear / 2]], dtype=DT).repeat(n, 1))
    fair = to_world(grid(cfg, (0.0, cfg.length), (-cfg.fairway / 2, cfg.fairway / 2)), origin, heading)
    assert float(clutter_only(objs).signed_distance(fair)[0].min()) >= -1e-9


def test_resetting_some_worlds_leaves_the_others_alone():
    cfg, objs, origin, heading = build(n=8, seed=1)
    before = objs.a.clone(), objs.active.clone()
    build_corridor(cfg, objs, torch.tensor([2, 5]), origin[[2, 5]], heading[[2, 5]], torch.Generator().manual_seed(9))
    keep = torch.tensor([0, 1, 3, 4, 6, 7])
    assert torch.equal(objs.a[keep], before[0][keep]) and torch.equal(objs.active[keep], before[1][keep])
    assert not torch.equal(objs.a[[2, 5]], before[0][[2, 5]])


def traffic_scene(n=96, seed=0, tcfg=None):
    from usv_core import Traffic, footprint_outline
    from usv_core.corridor import CorridorTrafficCfg, place_corridor_traffic
    cfg = CorridorCfg()
    tcfg = tcfg or CorridorTrafficCfg()
    origin, heading = torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT)
    start, goal = corridor_ends(cfg, origin, heading)
    outline = footprint_outline(6.10, 2.72).to(DT)
    tr = Traffic(n, max_vessels=8, max_waypoints=8, dtype=DT)
    count = place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, heading, start, heading, outline,
                                   torch.Generator().manual_seed(seed))
    return cfg, tcfg, tr, start, outline, count


def test_traffic_is_fair_to_a_still_ego_and_keeps_its_distances():
    cfg, tcfg, tr, start, outline, count = traffic_scene()
    assert int(count.max()) <= tcfg.count[1] and float(count.double().mean()) >= tcfg.count[0]
    on = tr.active
    d_ego = (tr.pos - start[:, None]).norm(dim=-1)
    assert bool(((d_ego >= tcfg.start_gap + tcfg.length / 2 - 1e-9) | ~on).all())
    for i in range(8):
        for j in range(i + 1, 8):
            both = on[:, i] & on[:, j]
            assert bool((((tr.pos[:, i] - tr.pos[:, j]).norm(dim=-1) >= tcfg.spacing - 1e-9) | ~both).all())
    # a still ego is not touched for still_ttc seconds (checked here at 10 Hz, finer than the placement check)
    z = torch.zeros(start.shape[0], dtype=DT)
    quat = torch.stack([z, z, z, z + 1], -1)
    ego3 = torch.cat([start, z[:, None]], -1)
    for _ in range(int(tcfg.still_ttc * 10)):
        assert float(tr.objects().clearance(ego3, quat, outline)[0].min()) > 0.0
        tr.step(0.1)


def test_lanes_keep_to_starboard_and_hulls_stay_inside_the_quays():
    cfg, tcfg, tr, start, outline, count = traffic_scene(seed=4)
    on = tr.active
    vx = torch.cos(tr.heading)
    lane = on & (tr.pos[..., 0] > 0) & (tr.pos[..., 0] < cfg.length) & (vx.abs() > 0.99)     # lane boats on a straight
    assert bool(((tr.pos[..., 1] < 0) == (vx > 0))[lane].all())                             # +s on t < 0
    for _ in range(1200):                                                                   # 2 minutes
        tr.step(0.1)
        c, s = torch.cos(tr.heading), torch.sin(tr.heading)
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            corner_x = tr.pos[..., 0] + sx * tr.half_length * c - sy * tr.half_beam * s
            corner_y = tr.pos[..., 1] + sx * tr.half_length * s + sy * tr.half_beam * c
            inside = (corner_x > 0) & (corner_x < cfg.length) & on
            assert bool((corner_y[inside].abs() <= cfg.width / 2).all()), float(corner_y[inside].abs().max())


def test_per_world_counts_override_the_drawn_ones():
    """A curriculum sets each world's clutter and traffic count: worlds asked for 0 get none, the rest get theirs."""
    from usv_core import Traffic, footprint_outline
    from usv_core.corridor import CorridorTrafficCfg, place_corridor_traffic
    n = 32
    cfg, tcfg = CorridorCfg(), CorridorTrafficCfg()
    objs = WorldObjects(n, corridor_slots(cfg), dtype=DT)
    origin, heading = torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT)
    want = torch.arange(n) % 3                                           # 0, 1, 2 clutter items
    build_corridor(cfg, objs, torch.arange(n), origin, heading, torch.Generator().manual_seed(0), count=want)
    assert torch.equal(objs.active[:, 2:].sum(-1), want)
    tr = Traffic(n, max_vessels=8, max_waypoints=8, dtype=DT)
    start, _ = corridor_ends(cfg, origin, heading)
    boats = torch.tensor([0, 2] * (n // 2))
    got = place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, heading, start, heading,
                                 footprint_outline(6.1, 2.72).to(DT), torch.Generator().manual_seed(0), count=boats)
    assert bool((got[boats == 0] == 0).all()) and bool((got <= boats).all()) and float(got[boats == 2].double().mean()) > 1.5


HARD = dict(intrusions=(2, 5))


def hard_scene(n=96, seed=0, p_ferry=0.3, p_jog=0.4):
    from usv_core import Traffic, footprint_outline
    from usv_core.corridor import CorridorTrafficCfg, place_corridor_traffic
    cfg = CorridorCfg(**HARD)
    tcfg = CorridorTrafficCfg(length=12.0, beam=4.0, p_ferry=p_ferry, p_jog=p_jog)
    g = torch.Generator().manual_seed(seed)
    objs = WorldObjects(n, corridor_slots(cfg), dtype=DT)
    origin, heading = torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT)
    build_corridor(cfg, objs, torch.arange(n), origin, heading, g)
    start, _ = corridor_ends(cfg, origin, heading)
    outline = footprint_outline(6.10, 2.72).to(DT)
    tr = Traffic(n, max_vessels=8, max_waypoints=8, dtype=DT)
    place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, heading, start, heading, outline, g, objects=objs)
    return cfg, tcfg, objs, tr, start, outline


def free_runs(objs, cfg, n, ds=1.0, dt_=0.1):
    """[n, S] longest free run across the channel [m] at each s (free: outside every object)."""
    s = torch.arange(0.0, cfg.length + 1e-9, ds, dtype=DT)
    t = torch.arange(-cfg.width / 2 + dt_ / 2, cfg.width / 2, dt_, dtype=DT)
    S, T = torch.meshgrid(s, t, indexing="ij")
    pts = torch.stack([S.reshape(-1), T.reshape(-1)], -1)[None].expand(n, -1, 2)
    free = (objs.signed_distance(pts)[0] > 0).reshape(n, len(s), len(t))
    best = torch.zeros(n, len(s), dtype=DT)
    run = torch.zeros(n, len(s), dtype=DT)
    for j in range(len(t)):
        run = torch.where(free[:, :, j], run + dt_, torch.zeros_like(run))
        best = torch.maximum(best, run)
    return best


def test_intrusions_block_the_axis_but_keep_off_the_lanes_and_leave_a_passage():
    cfg, tcfg, objs, *_ = hard_scene()
    n = objs.num_worlds
    intr = objs.active[:, 2 + cfg.clutter[1]:]
    assert int(intr.sum(-1).min()) >= cfg.intrusions[0] - 1 and int(intr.sum(-1).max()) <= cfg.intrusions[1]
    clutter_and_intr = clutter_only(objs)
    for lane in (-cfg.lane_offset, cfg.lane_offset):                       # lanes stay lane_keepout clear
        pts = to_world(grid(cfg, (0.0, cfg.length), (lane, lane), ns=400, nt=1), torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT))
        assert float(clutter_and_intr.signed_distance(pts)[0].min()) >= cfg.lane_keepout - 1e-6
    axis = to_world(grid(cfg, (0.0, cfg.length), (0.0, 0.0), ns=400, nt=1), torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT))
    blocked = (clutter_and_intr.signed_distance(axis)[0] < 2.72 / 2).any(-1)  # a boat on the axis would touch something
    assert 0.3 < float(blocked.double().mean()) < 1.0
    gap = 2 * (cfg.lane_offset - cfg.lane_keepout)
    assert float(free_runs(objs, cfg, n).min()) >= gap - 0.2               # always a way through


def test_hard_traffic_paths_clear_of_objects_fair_and_crossing_the_axis():
    cfg, tcfg, objs, tr, start, outline = hard_scene(seed=2)
    n = objs.num_worlds
    z = torch.zeros(n, dtype=DT)
    quat = torch.stack([z, z, z, z + 1], -1)
    ego3 = torch.cat([start, z[:, None]], -1)
    on = tr.active.clone()
    crossed = torch.zeros(n, dtype=torch.bool)
    for step in range(1200):                                               # 2 minutes
        if step < tcfg.still_ttc * 10:
            assert float(tr.objects().clearance(ego3, quat, outline)[0].min()) > 0.0   # fair to a still ego
        c, s = torch.cos(tr.heading), torch.sin(tr.heading)
        for fx in (-1.0, -0.5, 0.0, 0.5, 1.0):                             # points along the hull's sides and ends
            for fy in (-1.0, 0.0, 1.0):
                px = tr.pos[..., 0] + fx * tr.half_length * c - fy * tr.half_beam * s
                py = tr.pos[..., 1] + fx * tr.half_length * s + fy * tr.half_beam * c
                d = clutter_only(objs).signed_distance(torch.stack([px, py], -1))[0]
                assert bool(((d > 0) | ~on).all()), float(d[on].min())
        inside = (tr.pos[..., 0] > 0) & (tr.pos[..., 0] < cfg.length)
        crossed |= ((tr.pos[..., 1].abs() < 1.0) & inside & on).any(-1)
        tr.step(0.1)
    assert float(crossed.double().mean()) > 0.2                            # jogs and ferries cross the boat's line


def test_per_world_shares_switch_ferries_and_jogs_off():
    from usv_core import Traffic, footprint_outline
    from usv_core.corridor import CorridorTrafficCfg, place_corridor_traffic
    n = 48
    cfg = CorridorCfg(**HARD)
    tcfg = CorridorTrafficCfg(length=12.0, beam=4.0, p_ferry=1.0, p_jog=1.0)
    objs = WorldObjects(n, corridor_slots(cfg), dtype=DT)
    origin, heading = torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT)
    build_corridor(cfg, objs, torch.arange(n), origin, heading, torch.Generator().manual_seed(1))
    start, _ = corridor_ends(cfg, origin, heading)
    tr = Traffic(n, max_vessels=8, max_waypoints=8, dtype=DT)
    place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, heading, start, heading,
                           footprint_outline(6.1, 2.72).to(DT), torch.Generator().manual_seed(1), objects=objs,
                           p_ferry=torch.zeros(n, dtype=DT), p_jog=torch.zeros(n, dtype=DT))
    on = tr.active
    assert bool((tr.n_waypoints[on] == 4).all())                           # no jog paths
    assert bool(((tr.pos[..., 1].abs() - cfg.lane_offset).abs()[on] < 1e-6).all())   # every boat on a lane: no ferries


def test_traffic_placement_in_world_batches_keeps_the_rules(monkeypatch):
    """Many worlds are placed PLACE_CHUNK at a time (bounded memory): the same fill rate as one batch, and the per-world
    counts and fairness hold across batch edges."""
    import usv_core.corridor as corridor
    from usv_core import Traffic, footprint_outline
    cfg, tcfg, n = CorridorCfg(), corridor.CorridorTrafficCfg(), 120
    origin, heading = torch.zeros(n, 2, dtype=DT), torch.zeros(n, dtype=DT)
    start, _ = corridor_ends(cfg, origin, heading)
    want = torch.arange(n) % 4 + 1

    def place(chunk):
        monkeypatch.setattr(corridor, "PLACE_CHUNK", chunk)
        tr = Traffic(n, max_vessels=8, max_waypoints=8, dtype=DT)
        got = corridor.place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, heading, start, heading,
                                              footprint_outline(6.10, 2.72).to(DT), torch.Generator().manual_seed(1),
                                              count=want)
        return tr, got

    tr, got = place(7)
    _, whole = place(10_000)
    assert got.shape == (n,) and bool((got <= want).all()) and bool((tr.active.sum(-1) == got).all())
    assert abs(float(got.double().mean()) - float(whole.double().mean())) < 0.25
    d_ego = (tr.pos - start[:, None]).norm(dim=-1)
    assert bool(((d_ego >= tcfg.start_gap + tcfg.length / 2 - 1e-9) | ~tr.active).all())


def test_traffic_hulls_never_pass_through_each_other():
    """Scripted traffic ignores other boats; placement runs every world's boats together for the episode and drops a
    boat that would meet an earlier one, so no two traffic hulls overlap within 100 s (40 % of worlds did before)."""
    import math
    from usv_core import Traffic, WorldObjects, build_corridor, corridor_slots, footprint_outline
    from usv_core.corridor import CorridorTrafficCfg, place_corridor_traffic
    n, S = 96, 6
    cfg = CorridorCfg(intrusions=(2, 5))
    tcfg = CorridorTrafficCfg(count=(2, 6), length=12.0, beam=4.0, deck=1.5, p_ferry=0.2, p_jog=0.3)
    g = torch.Generator().manual_seed(3)
    psi = (torch.rand(n, generator=g) * 2 - 1) * math.pi
    origin = -7.5 * torch.stack([torch.cos(psi), torch.sin(psi)], -1)
    objs = WorldObjects(n, corridor_slots(cfg))
    build_corridor(cfg, objs, torch.arange(n), origin, psi, g)
    start, _ = corridor_ends(cfg, origin, psi, inset=7.5)
    tr = Traffic(n, max_vessels=S, max_waypoints=8)
    got = place_corridor_traffic(cfg, tcfg, tr, torch.arange(n), origin, psi, start, psi, footprint_outline(6.1, 2.72), g,
                                 objects=objs)
    assert float(got.float().mean()) > 1.5
    u = torch.tensor([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [0, 0]], dtype=tr.pos.dtype)
    eye = torch.eye(S, dtype=torch.bool)
    for _ in range(400):                                                    # 100 s at 0.25 s: finer than the check
        hl = torch.stack([tr.half_length, tr.half_beam], -1)
        c, s = torch.cos(tr.heading), torch.sin(tr.heading)
        loc = u[None, None] * hl[:, :, None]
        pts = tr.pos[:, :, None] + torch.stack([c[..., None] * loc[..., 0] - s[..., None] * loc[..., 1],
                                                s[..., None] * loc[..., 0] + c[..., None] * loc[..., 1]], -1)
        d = tr.objects()._sdf_all(pts.reshape(n, S * 9, 2)).reshape(n, S, 9, S).amin(2)
        on = tr.active[:, :, None] & tr.active[:, None, :] & ~eye
        assert not bool((on & (d < 0)).any())
        tr.step(0.25)
