"""A harbour channel ("corridor") for every world at once: quay walls, clutter along the quays, a clear fairway.

Local frame of a channel: s along its axis (0 at the start end, `length` at the goal end), t across it (port of the
axis positive). A world's channel is placed by its start point `origin` [2] and axis `heading`, in the voyage frame
(world.py), so  p = origin + s (cos h, sin h) + t (-sin h, cos h).

    walls     two capsules along s, their inner faces at t = +-width / 2
    clutter   moored boats (boxes alongside a quay), piles and buoys (circles), only between the fairway edge and
              the quays, never within `end_clear` of either end; at least `min_gap` apart (bounding circles); a slot
              that finds no room in `tries` draws stays empty
    fairway   |t| < fairway / 2 is always free of clutter, so a straight run along the axis is clear

Slots in world.WorldObjects: 0 and 1 the walls, 2 .. 2 + clutter[1] - 1 the clutter (corridor_slots(cfg) in all).
Everything is drawn per world in batched tensors, so resetting thousands of worlds is a few tensor ops per slot.
Traffic on lanes through the fairway: corridor_lanes(); start and goal: corridor_ends().
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .traffic import Traffic
from .world import BOX, CIRCLE, WorldObjects, place_outline


@dataclass
class CorridorCfg:
    length: float = 200.0                            # [m] start end to goal end
    width: float = 60.0                              # [m] between the inner faces of the quay walls
    wall_half_thickness: float = 0.5                 # [m]
    wall_top: float = 2.0                            # [m] above the mean water level
    fairway: float = 24.0                            # [m] width along the axis kept free of clutter
    end_clear: float = 15.0                          # [m] no clutter this close to either end
    clutter: tuple[int, int] = (4, 10)               # items per world (inclusive range)
    p_moored: float = 0.5                            # share of moored boats; the rest split piles / buoys
    p_pile: float = 0.3
    moored_length: tuple[float, float] = (8.0, 16.0)
    moored_beam: tuple[float, float] = (2.5, 4.5)
    moored_gap: tuple[float, float] = (0.3, 1.5)    # [m] from the quay face to the moored hull's side
    moored_top: float = 1.5
    pile_radius: tuple[float, float] = (0.3, 0.6)
    pile_top: float = 3.0
    buoy_radius: tuple[float, float] = (0.5, 1.0)
    buoy_top: float = 1.0
    min_gap: float = 3.0                             # [m] between clutter items' bounding circles
    tries: int = 8


def corridor_slots(cfg: CorridorCfg) -> int:
    """Object slots a scene needs for this corridor (2 walls + the most clutter)."""
    return 2 + cfg.clutter[1]


def _axes(heading: torch.Tensor):
    u = torch.stack([torch.cos(heading), torch.sin(heading)], -1)        # along the axis
    v = torch.stack([-torch.sin(heading), torch.cos(heading)], -1)       # across, to port
    return u, v


def corridor_point(origin, heading, s, t) -> torch.Tensor:
    """[n, 2] voyage-frame point of local (s, t) [n] in channels (origin [n, 2], heading [n])."""
    u, v = _axes(heading)
    return origin + s[..., None] * u + t[..., None] * v


def corridor_ends(cfg: CorridorCfg, origin, heading, inset: float | None = None):
    """(start [n, 2], goal [n, 2]) on the axis, `inset` metres inside each end (default end_clear / 2)."""
    d = cfg.end_clear / 2 if inset is None else inset
    z = torch.zeros_like(heading)
    return (corridor_point(origin, heading, z + d, z), corridor_point(origin, heading, z + cfg.length - d, z))


def build_corridor(cfg: CorridorCfg, objects: WorldObjects, world_ids, origin: torch.Tensor, heading: torch.Tensor,
                   generator: torch.Generator | None = None, count: torch.Tensor | None = None) -> None:
    """Write the channel of worlds `world_ids` [n] into `objects` (origin [n, 2], heading [n], voyage frame).
    count [n]: clutter items per world (default: drawn from cfg.clutter), e.g. from a curriculum level."""
    w = torch.as_tensor(world_ids, dtype=torch.long, device=objects.active.device)
    n = w.numel()
    if n == 0:
        return
    if objects.max_shapes < corridor_slots(cfg):
        raise ValueError(f"the corridor needs {corridor_slots(cfg)} object slots, the scene has {objects.max_shapes}")
    dev, dt = objects.a.device, objects.a.dtype
    origin, heading = origin.to(device=dev, dtype=dt), heading.to(device=dev, dtype=dt)
    rnd = lambda *shape: torch.rand(*shape, generator=generator, device=dev, dtype=dt)
    u_ = lambda lo_hi, *shape: lo_hi[0] + (lo_hi[1] - lo_hi[0]) * rnd(*shape)
    zero = torch.zeros(n, device=dev, dtype=dt)

    # quay walls: inner faces at t = +-width / 2
    off = cfg.width / 2 + cfg.wall_half_thickness
    for slot, side in ((0, 1.0), (1, -1.0)):
        a = corridor_point(origin, heading, zero, zero + side * off)
        b = corridor_point(origin, heading, zero + cfg.length, zero + side * off)
        objects.set_rows(w, slot, "capsule", a, b, radius=cfg.wall_half_thickness, top=cfg.wall_top)

    if count is None:
        count = torch.randint(cfg.clutter[0], cfg.clutter[1] + 1, (n,), generator=generator, device=dev)
    count = torch.as_tensor(count, device=dev).clamp(0, cfg.clutter[1])
    placed_c = []                                     # (centre [n, 2] local (s, t), bounding radius [n], active [n])
    half_band = cfg.width / 2
    for k in range(cfg.clutter[1]):
        want = k < count
        centre = torch.zeros(n, 2, device=dev, dtype=dt)
        size = torch.zeros(n, 2, device=dev, dtype=dt)                 # box half-sizes, or (radius, 0)
        kind = torch.full((n,), CIRCLE, dtype=torch.long, device=dev)
        top = torch.zeros(n, device=dev, dtype=dt)
        bound = torch.zeros(n, device=dev, dtype=dt)
        ok = torch.zeros(n, dtype=torch.bool, device=dev)
        for _ in range(cfg.tries):
            todo = want & ~ok
            if not bool(todo.any()):
                break
            pick = rnd(n)
            moored = pick < cfg.p_moored
            pile = ~moored & (pick < cfg.p_moored + cfg.p_pile)
            side = torch.where(rnd(n) < 0.5, -1.0, 1.0).to(dt)
            # moored boat alongside a quay
            hl, hb = 0.5 * u_(cfg.moored_length, n), 0.5 * u_(cfg.moored_beam, n)
            t_m = side * (half_band - u_(cfg.moored_gap, n) - hb)
            # pile or buoy anywhere between the fairway edge and the quay
            r_c = torch.where(pile, u_(cfg.pile_radius, n), u_(cfg.buoy_radius, n))
            lo, hi = cfg.fairway / 2 + r_c, half_band - r_c
            t_c = side * (lo + (hi - lo) * rnd(n))
            r_bound = torch.where(moored, torch.sqrt(hl * hl + hb * hb), r_c)
            s_lo, s_hi = cfg.end_clear + r_bound, cfg.length - cfg.end_clear - r_bound
            s_c = s_lo + (s_hi - s_lo) * rnd(n)
            t_val = torch.where(moored, t_m, t_c)
            fits = (s_hi > s_lo) & torch.where(moored, (t_m.abs() - hb) >= cfg.fairway / 2, hi > lo)
            cand = torch.stack([s_c, t_val], -1)
            for c_prev, r_prev, on_prev in placed_c:
                gap = (cand - c_prev).norm(dim=-1) - r_prev - r_bound
                fits &= ~on_prev | (gap >= cfg.min_gap)
            take = todo & fits
            centre = torch.where(take[:, None], cand, centre)
            size = torch.where(take[:, None], torch.where(moored[:, None], torch.stack([hl, hb], -1),
                                                          torch.stack([r_c, zero], -1)), size)
            kind = torch.where(take, torch.where(moored, torch.full_like(kind, BOX), torch.full_like(kind, CIRCLE)), kind)
            top = torch.where(take, torch.where(moored, zero + cfg.moored_top,
                                                torch.where(pile, zero + cfg.pile_top, zero + cfg.buoy_top)), top)
            bound = torch.where(take, r_bound, bound)
            ok |= take
        placed_c.append((centre, bound, ok))
        world_c = corridor_point(origin, heading, centre[:, 0], centre[:, 1])
        is_box = kind == BOX
        b = torch.where(is_box[:, None], size, torch.zeros_like(size))
        radius = torch.where(is_box, zero, size[:, 0])
        objects.set_rows(w, 2 + k, kind, world_c, b, radius=radius, yaw=heading, top=top, active=ok)


@dataclass
class CorridorTrafficCfg:
    """Traffic in the channel: boats on two lanes (keeping to starboard, so heading +s on t < 0), running past each
    end by `turn_out` and turning back, and ferries shuttling across the channel at a fixed s (the crossing
    encounters). Kinematic, never giving way (usv_core.Traffic). Every boat placed must be fair: `start_gap` from the
    ego at least, `spacing` from other boats, and not touching an ego that stays still at its start for `still_ttc`
    seconds (the T2 encounter check: 5.3 % of T2 scenes were unwinnable without such a rule)."""

    count: tuple[int, int] = (2, 6)                  # boats per world (inclusive)
    speed: tuple[float, float] = (2.0, 4.0)          # [m/s]
    p_ferry: float = 0.2                             # share of ferries among the boats
    length: float = 20.0                             # [m] hull
    beam: float = 5.0
    deck: float = 2.0
    lane: float = 0.25                               # lane offset from the axis, as a fraction of the fairway
    turn_out: float = 30.0                           # [m] lanes run this far past each end before turning back
    ferry_margin: float = 17.0                       # [m] ferries turn this far inside the quay faces: centre swing
                                                     # (~turn radius) + half a hull must stay off the wall
    ferry_width: float = 12.0                        # [m] width of a ferry's shuttle loop along s
    spacing: float = 40.0                            # [m] between boats' centres at placement
    start_gap: float = 24.0                          # [m] from the ego's centre to a boat's centre, beyond its half-length
    still_ttc: float = 10.0                          # [s] no contact with a still ego within this
    check_dt: float = 0.5                            # [s] step of that check
    tries: int = 6


def corridor_lanes(cfg: CorridorCfg, tcfg: CorridorTrafficCfg | None = None) -> tuple[float, float]:
    """(t of the lane heading +s, t of the lane heading -s) [m]: keep to starboard."""
    off = (tcfg or CorridorTrafficCfg()).lane * cfg.fairway
    return -off, off


def _lane_paths(cfg: CorridorCfg, tcfg: CorridorTrafficCfg, n, dev, dt, rnd):
    """Local racetrack paths [n, 4, 2] for lane boats and a start on them (s, t, next waypoint)."""
    t_up, t_down = corridor_lanes(cfg, tcfg)
    lo, hi = -tcfg.turn_out, cfg.length + tcfg.turn_out
    track = torch.tensor([[lo, t_up], [hi, t_up], [hi, t_down], [lo, t_down]], device=dev, dtype=dt).expand(n, 4, 2)
    up = rnd(n) < 0.5
    s_lo, s_hi = -tcfg.turn_out / 2, cfg.length + tcfg.turn_out / 2               # on the lanes' straights
    s0 = s_lo + (s_hi - s_lo) * rnd(n)
    t0 = torch.where(up, torch.full_like(s0, t_up), torch.full_like(s0, t_down))
    nxt = torch.where(up, torch.ones(n, dtype=torch.long, device=dev), torch.full((n,), 3, dtype=torch.long, device=dev))
    return track, torch.stack([s0, t0], -1), nxt


def _ferry_paths(cfg: CorridorCfg, tcfg: CorridorTrafficCfg, n, dev, dt, rnd):
    """Local shuttle loops [n, 4, 2] across the channel at a random s, and a start on them."""
    span = cfg.width / 2 - tcfg.ferry_margin
    s_f = cfg.end_clear + 20.0 + (cfg.length - 2 * cfg.end_clear - 40.0) * rnd(n)
    h = tcfg.ferry_width / 2
    track = torch.stack([torch.stack([s_f - h, -span + 0 * s_f], -1), torch.stack([s_f - h, span + 0 * s_f], -1),
                         torch.stack([s_f + h, span + 0 * s_f], -1), torch.stack([s_f + h, -span + 0 * s_f], -1)], 1)
    across = rnd(n) < 0.5
    t0 = -span + 2 * span * rnd(n)
    s0 = torch.where(across, s_f - h, s_f + h)
    nxt = torch.where(across, torch.ones(n, dtype=torch.long, device=dev), torch.full((n,), 3, dtype=torch.long, device=dev))
    return track, torch.stack([s0, t0], -1), nxt


def place_corridor_traffic(cfg: CorridorCfg, tcfg: CorridorTrafficCfg, traffic: Traffic, world_ids, origin, heading,
                           ego_pos, ego_heading, ego_outline, generator: torch.Generator | None = None,
                           count: torch.Tensor | None = None) -> torch.Tensor:
    """Fill traffic slots 0.. of worlds `world_ids` [n] with fair lane boats and ferries; returns [n] boats placed.
    count [n]: boats wanted per world (default: drawn from tcfg.count), e.g. from a curriculum level.

    ego_pos [n, 2] and ego_heading [n]: where the ego starts; ego_outline [P, 2]: its footprint (world.footprint_outline).
    A slot whose draws all fail the fairness checks within `tries` stays empty."""
    w = torch.as_tensor(world_ids, dtype=torch.long, device=traffic.pos.device)
    n = w.numel()
    dev, dt = traffic.pos.device, traffic.pos.dtype
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=dev)
    if traffic.max_waypoints < 4:
        raise ValueError("corridor traffic needs 4 waypoints per boat")
    origin, heading = origin.to(device=dev, dtype=dt), heading.to(device=dev, dtype=dt)
    ego_pos, ego_heading = ego_pos.to(device=dev, dtype=dt), ego_heading.to(device=dev, dtype=dt)
    rnd = lambda *shape: torch.rand(*shape, generator=generator, device=dev, dtype=dt)
    slots = min(tcfg.count[1], traffic.max_vessels)
    if count is None:
        count = torch.randint(tcfg.count[0], tcfg.count[1] + 1, (n,), generator=generator, device=dev)
    count = torch.as_tensor(count, device=dev).clamp(0, slots)
    traffic.active[w, :slots] = False
    z = torch.zeros(n, device=dev, dtype=dt)
    ego_quat = torch.stack([z, z, torch.sin(ego_heading / 2), torch.cos(ego_heading / 2)], -1)   # (x, y, z, w), level
    ego3 = torch.cat([ego_pos, torch.zeros(n, 1, device=dev, dtype=dt)], -1)
    placed = []                                                   # centres [n, 2] and active [n] of earlier slots
    probe = Traffic(n, max_vessels=1, max_waypoints=4, device=dev, dtype=dt)
    rows = torch.arange(n, device=dev)
    for k in range(slots):
        want = k < count
        ok = torch.zeros(n, dtype=torch.bool, device=dev)
        for _ in range(tcfg.tries):
            todo = want & ~ok
            if not bool(todo.any()):
                break
            ferry = rnd(n) < tcfg.p_ferry
            lt, ls, ln = _lane_paths(cfg, tcfg, n, dev, dt, rnd)
            ft, fs, fn = _ferry_paths(cfg, tcfg, n, dev, dt, rnd)
            track = torch.where(ferry[:, None, None], ft, lt)
            start_l = torch.where(ferry[:, None], fs, ls)
            nxt = torch.where(ferry, fn, ln)
            pts = corridor_point(origin[:, None].expand(n, 4, 2).reshape(-1, 2), heading[:, None].expand(n, 4).reshape(-1),
                                 track[..., 0].reshape(-1), track[..., 1].reshape(-1)).reshape(n, 4, 2)
            start = corridor_point(origin, heading, start_l[:, 0], start_l[:, 1])
            speed = tcfg.speed[0] + (tcfg.speed[1] - tcfg.speed[0]) * rnd(n)
            radius = torch.where(ferry, torch.full_like(speed, tcfg.ferry_width / 2),
                                 torch.full_like(speed, abs(corridor_lanes(cfg, tcfg)[0])))
            turn_rate = 1.3 * speed / radius.clamp_min(1.0)
            # fairness: away from the ego, spaced from other boats, and no contact with a still ego for still_ttc
            fits = (start - ego_pos).norm(dim=-1) >= tcfg.start_gap + tcfg.length / 2
            for c_prev, on_prev in placed:
                fits &= ~on_prev | ((start - c_prev).norm(dim=-1) >= tcfg.spacing)
            probe.set_waypoints_rows(rows, 0, pts, 4, speed, loop=True, start=start, next_wp=nxt, turn_rate=turn_rate,
                                     arrive_radius=3.0, length=tcfg.length, beam=tcfg.beam, deck=tcfg.deck)
            clear = torch.ones(n, dtype=torch.bool, device=dev)
            for _step in range(int(round(tcfg.still_ttc / tcfg.check_dt)) + 1):
                gap = probe.objects().clearance(ego3, ego_quat, ego_outline)[0]
                clear &= gap > 0.0
                probe.step(tcfg.check_dt)
            take = todo & fits & clear
            if bool(take.any()):
                sel = take.nonzero().squeeze(-1)
                traffic.set_waypoints_rows(w[sel], k, pts[sel], 4, speed[sel], loop=True, start=start[sel],
                                           next_wp=nxt[sel], turn_rate=turn_rate[sel], arrive_radius=3.0,
                                           length=tcfg.length, beam=tcfg.beam, deck=tcfg.deck)
            ok |= take
        placed.append((traffic.pos[w, k].clone(), ok.clone()))
    return traffic.active[w, :slots].sum(-1)
