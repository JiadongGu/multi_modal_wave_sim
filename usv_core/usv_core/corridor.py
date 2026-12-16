"""A harbour channel ("corridor") for every world at once: quay walls, clutter along the quays, a clear fairway.

Local frame of a channel: s along its axis (0 at the start end, `length` at the goal end), t across it (port of the
axis positive). A world's channel is placed by its start point `origin` [2] and axis `heading`, in the voyage frame
(world.py), so  p = origin + s (cos h, sin h) + t (-sin h, cos h).

    walls     two capsules along s, their inner faces at t = +-width / 2
    clutter   moored boats (boxes alongside a quay), piles and buoys (circles), only between the fairway edge and
              the quays, never within `end_clear` of either end; at least `min_gap` apart (bounding circles); a slot
              that finds no room in `tries` draws stays empty
    fairway   |t| < fairway / 2 is always free of clutter, so a straight run along the axis is clear

Slots in world.WorldObjects: 0 and 1 the walls, then clutter[1] clutter slots, then intrusions[1] fairway intrusions
(buoys / piles on the axis or at the fairway edge, jetties jutting in), corridor_slots(cfg) in all. With intrusions the
fairway is no longer clear, but a gap of 2 (lane_offset - lane_keepout) m stays open on each side of the axis.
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
    # Fairway intrusions (the hard part: without them a boat could just drive the axis). Every one stays
    # `lane_keepout` m clear of both traffic lanes (t = +-lane_offset), so traffic never runs through one and a gap of
    # at least 2 (lane_offset - lane_keepout) m stays open on each side of the axis wherever an intrusion sits.
    intrusions: tuple[int, int] = (0, 0)             # per world (inclusive); tasks / curricula raise it
    p_jetty: float = 0.4                             # share of jetties (boxes jutting from the fairway edge)
    p_centre: float = 0.5                            # of the rest: share on the axis (else at the fairway edge)
    intrusion_radius: tuple[float, float] = (0.4, 1.0)
    jetty_along: tuple[float, float] = (1.5, 3.0)    # [m] half-size along the channel
    jetty_reach: tuple[float, float] = (0.0, 2.0)    # [m] how far inside the lane keep-out band edge it ends
    lane_offset: float = 6.0                         # [m] traffic lanes at t = +-this (CorridorTrafficCfg.lane x fairway)
    lane_keepout: float = 4.0                        # [m] intrusions stay this far from a lane line (hull + margin)


def corridor_slots(cfg: CorridorCfg) -> int:
    """Object slots a scene needs for this corridor (2 walls + the most clutter + the most intrusions)."""
    return 2 + cfg.clutter[1] + cfg.intrusions[1]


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
                   generator: torch.Generator | None = None, count: torch.Tensor | None = None,
                   intrusions: torch.Tensor | None = None) -> None:
    """Write the channel of worlds `world_ids` [n] into `objects` (origin [n, 2], heading [n], voyage frame).
    count / intrusions [n]: clutter items / fairway intrusions per world (default: drawn from cfg.clutter /
    cfg.intrusions), e.g. from a curriculum level."""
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

    # fairway intrusions, after the clutter (they keep min_gap from it too)
    if cfg.intrusions[1] == 0:
        return
    if intrusions is None:
        intrusions = torch.randint(cfg.intrusions[0], cfg.intrusions[1] + 1, (n,), generator=generator, device=dev)
    intrusions = torch.as_tensor(intrusions, device=dev).clamp(0, cfg.intrusions[1])
    inner = cfg.lane_offset - cfg.lane_keepout               # an axis item reaches at most this far from the axis
    outer = cfg.lane_offset + cfg.lane_keepout               # an edge item / jetty starts at least this far out
    base = 2 + cfg.clutter[1]
    for k in range(cfg.intrusions[1]):
        want = k < intrusions
        centre = torch.zeros(n, 2, device=dev, dtype=dt)
        size = torch.zeros(n, 2, device=dev, dtype=dt)
        kind = torch.full((n,), CIRCLE, dtype=torch.long, device=dev)
        top = torch.zeros(n, device=dev, dtype=dt)
        bound = torch.zeros(n, device=dev, dtype=dt)
        ok = torch.zeros(n, dtype=torch.bool, device=dev)
        for _ in range(cfg.tries):
            todo = want & ~ok
            if not bool(todo.any()):
                break
            pick = rnd(n)
            jetty = pick < cfg.p_jetty
            on_axis = ~jetty & (rnd(n) < cfg.p_centre)
            side = torch.where(rnd(n) < 0.5, -1.0, 1.0).to(dt)
            r_c = u_(cfg.intrusion_radius, n)
            pile = rnd(n) < 0.5
            # axis item: |t| + r <= inner; edge item: |t| - r >= outer and |t| + r <= fairway / 2 + 1
            t_axis = (inner - r_c).clamp_min(0.0) * (2 * rnd(n) - 1)
            t_edge = side * (outer + r_c + (cfg.fairway / 2 + 1.0 - outer - 2 * r_c).clamp_min(0.0) * rnd(n))
            # jetty: a box across the channel from the clutter band in to |t| = outer + reach
            ha = u_(cfg.jetty_along, n)
            t_in = outer + u_(cfg.jetty_reach, n)
            t_out = cfg.fairway / 2 + 4.0
            hc = (t_out - t_in) / 2
            t_j = side * (t_in + hc)
            t_val = torch.where(jetty, t_j, torch.where(on_axis, t_axis, t_edge))
            r_bound = torch.where(jetty, torch.sqrt(ha * ha + hc * hc), r_c)
            s_lo, s_hi = cfg.end_clear + r_bound, cfg.length - cfg.end_clear - r_bound
            cand = torch.stack([s_lo + (s_hi - s_lo) * rnd(n), t_val], -1)
            fits = s_hi > s_lo
            for c_prev, r_prev, on_prev in placed_c:
                gap = (cand - c_prev).norm(dim=-1) - r_prev - r_bound
                fits &= ~on_prev | (gap >= cfg.min_gap)
            take = todo & fits
            centre = torch.where(take[:, None], cand, centre)
            size = torch.where(take[:, None], torch.where(jetty[:, None], torch.stack([ha, hc], -1),
                                                          torch.stack([r_c, zero], -1)), size)
            kind = torch.where(take, torch.where(jetty, torch.full_like(kind, BOX), torch.full_like(kind, CIRCLE)), kind)
            top = torch.where(take, torch.where(jetty, zero + cfg.moored_top,
                                                torch.where(pile, zero + cfg.pile_top, zero + cfg.buoy_top)), top)
            bound = torch.where(take, r_bound, bound)
            ok |= take
        placed_c.append((centre, bound, ok))
        world_c = corridor_point(origin, heading, centre[:, 0], centre[:, 1])
        is_box = kind == BOX
        b = torch.where(is_box[:, None], size, torch.zeros_like(size))
        radius = torch.where(is_box, zero, size[:, 0])
        objects.set_rows(w, base + k, kind, world_c, b, radius=radius, yaw=heading, top=top, active=ok)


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
    p_jog: float = 0.0                               # share of up-lane boats that swing out to the axis mid-channel
                                                     # (to overtake) and back: traffic crossing the boat's own line
    jog_length: tuple[float, float, float] = (25.0, 30.0, 25.0)   # [m] out, along the axis, back
    path_clear: float = 1.5                          # [m] a boat's path keeps this off every object, beyond half its beam
    # Traffic is scripted and does not see other boats: after placing a world's boats, all of them are run together for
    # `mutual_horizon` s (steps of `mutual_dt`) and a boat whose hull comes within `mutual_clear` m of an earlier one's
    # is removed, so no two hulls ever pass through each other (Jiadong, 9 Dec). 0 switches it off.
    mutual_horizon: float = 100.0
    mutual_dt: float = 1.0
    mutual_clear: float = 2.0                        # [m], covers relative motion between 1 s samples
                                                     # (ferries: half length + half beam, they turn 90 deg)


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


def _jog_paths(cfg: CorridorCfg, tcfg: CorridorTrafficCfg, n, dev, dt, rnd):
    """Local up-lane racetracks [n, 8, 2] with a swing out to the axis mid-channel, and a start before the swing."""
    t_up, t_down = corridor_lanes(cfg, tcfg)
    lo, hi = -tcfg.turn_out, cfg.length + tcfg.turn_out
    out, run, back = tcfg.jog_length
    j_lo, j_hi = cfg.end_clear + out + 20.0, cfg.length - cfg.end_clear - run - back - 5.0
    s_j = j_lo + (j_hi - j_lo) * rnd(n)
    z = torch.zeros(n, device=dev, dtype=dt)
    pts = [(z + lo, z + t_up), (s_j - out, z + t_up), (s_j, z), (s_j + run, z), (s_j + run + back, z + t_up),
           (z + hi, z + t_up), (z + hi, z + t_down), (z + lo, z + t_down)]
    track = torch.stack([torch.stack(p, -1) for p in pts], 1)
    s0 = -tcfg.turn_out / 2 + (s_j - out - 5.0 + tcfg.turn_out / 2) * rnd(n)
    return track, torch.stack([s0, z + t_up], -1), torch.ones(n, dtype=torch.long, device=dev)


def _path_clearance(objects: WorldObjects, rows, pts: torch.Tensor, n_points: torch.Tensor, per_leg: int = 24):
    """[n, K] smallest signed distance to any object along each leg of the closed polyline paths pts [n, K, 2] (leg i:
    point i to the next; first n_points used; unused legs inf)."""
    n, k = pts.shape[:2]
    idx = torch.arange(k, device=pts.device)
    nxt = torch.where(idx[None] + 1 < n_points[:, None], idx[None] + 1, torch.zeros_like(idx[None]))   # wrap around
    p1 = torch.gather(pts, 1, nxt[..., None].expand(n, k, 2))
    f = torch.linspace(0.0, 1.0, per_leg, device=pts.device, dtype=pts.dtype)
    samples = pts[:, :, None] + (p1 - pts)[:, :, None] * f[None, None, :, None]                # [n, K, F, 2]
    d = objects.signed_distance(samples.reshape(n, k * per_leg, 2), rows)[0].reshape(n, k, per_leg).amin(-1)
    used = idx[None] < n_points[:, None]
    return torch.where(used, d, torch.full_like(d, math.inf))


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


PLACE_CHUNK = 256                                  # at most this many worlds per batch in place_corridor_traffic,
PLACE_ROWS = 256 * 36                              # and at most this many candidate rows (worlds x slots x tries): 48
                                                   # tries in 4 parallel evaluations ran the GPU out of memory (9 Dec)


def place_corridor_traffic(cfg: CorridorCfg, tcfg: CorridorTrafficCfg, traffic: Traffic, world_ids, origin, heading,
                           ego_pos, ego_heading, ego_outline, generator: torch.Generator | None = None,
                           count: torch.Tensor | None = None, objects: WorldObjects | None = None,
                           p_ferry: torch.Tensor | None = None, p_jog: torch.Tensor | None = None) -> torch.Tensor:
    """Fill traffic slots 0.. of worlds `world_ids` [n] with fair lane boats and ferries; returns [n] boats placed.
    count [n]: boats wanted per world (default: drawn from tcfg.count), e.g. from a curriculum level.
    objects: the worlds' channel (build_corridor), so no boat's path comes within half its beam + path_clear of any
    object (traffic is kinematic: it would sail through a buoy). p_ferry / p_jog [n]: per-world shares (curriculum).

    ego_pos [n, 2] and ego_heading [n]: where the ego starts; ego_outline [P, 2]: its footprint (world.footprint_outline).
    A slot whose draws all fail the fairness checks within `tries` stays empty."""
    w = torch.as_tensor(world_ids, dtype=torch.long, device=traffic.pos.device)
    n = w.numel()
    chunk = max(1, min(PLACE_CHUNK, PLACE_ROWS // max(1, min(tcfg.count[1], traffic.max_vessels) * max(1, tcfg.tries))))
    if n > chunk:            # bounded memory: the candidate checks are n x slots x tries rows (all 2,048 worlds: 15 GB)
        cut = lambda t, a, b: t[a:b] if torch.is_tensor(t) and t.dim() > 0 else t        # per-world [n] values only
        return torch.cat([place_corridor_traffic(
            cfg, tcfg, traffic, w[a:a + chunk], origin[a:a + chunk], heading[a:a + chunk],
            ego_pos[a:a + chunk], ego_heading[a:a + chunk], ego_outline, generator,
            cut(count, a, a + chunk), objects, cut(p_ferry, a, a + chunk), cut(p_jog, a, a + chunk))
            for a in range(0, n, chunk)])
    dev, dt = traffic.pos.device, traffic.pos.dtype
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=dev)
    if traffic.max_waypoints < 8:
        raise ValueError("corridor traffic needs 8 waypoints per boat")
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
    # Every (slot, try) draw of every world is drawn and checked at once (m = n x S x T candidate rows, ordered world,
    # slot, try): the per-boat checks (start gap, path clear of objects, no contact with a still ego for still_ttc) do
    # not depend on the other boats, so one look-ahead rollout covers them all. Then slot by slot each world takes its
    # first passing draw that is also spaced from the boats it already took. (One rollout per slot and try made a reset
    # ~0.85 s of tiny GPU launches; with crashes ending episodes at random times that hit almost every step; 8 Dec.)
    S, T = slots, max(1, tcfg.tries)
    if S == 0:
        return torch.zeros(n, dtype=torch.long, device=dev)
    m = n * S * T
    rep = lambda t: t.repeat_interleave(S * T, 0)
    pf = torch.full((n,), tcfg.p_ferry, device=dev, dtype=dt) if p_ferry is None else torch.as_tensor(p_ferry, device=dev, dtype=dt)
    pj = torch.full((n,), tcfg.p_jog, device=dev, dtype=dt) if p_jog is None else torch.as_tensor(p_jog, device=dev, dtype=dt)
    origin_m, heading_m = rep(origin), rep(heading)
    ferry = rnd(m) < rep(pf)
    jog = ~ferry & (rnd(m) < rep(pj))
    pad = lambda t: torch.cat([t, t[:, -1:].expand(m, 8 - t.shape[1], 2)], 1)
    lt, ls, ln = _lane_paths(cfg, tcfg, m, dev, dt, rnd)
    ft, fs, fn = _ferry_paths(cfg, tcfg, m, dev, dt, rnd)
    jt, js, jn = _jog_paths(cfg, tcfg, m, dev, dt, rnd)
    track = torch.where(ferry[:, None, None], pad(ft), torch.where(jog[:, None, None], jt, pad(lt)))
    start_l = torch.where(ferry[:, None], fs, torch.where(jog[:, None], js, ls))
    nxt = torch.where(ferry, fn, torch.where(jog, jn, ln))
    npts = torch.where(jog, torch.full_like(nxt, 8), torch.full_like(nxt, 4))
    pts = corridor_point(origin_m[:, None].expand(m, 8, 2).reshape(-1, 2), heading_m[:, None].expand(m, 8).reshape(-1),
                         track[..., 0].reshape(-1), track[..., 1].reshape(-1)).reshape(m, 8, 2)
    start = corridor_point(origin_m, heading_m, start_l[:, 0], start_l[:, 1])
    speed = tcfg.speed[0] + (tcfg.speed[1] - tcfg.speed[0]) * rnd(m)
    radius = torch.where(ferry, torch.full_like(speed, tcfg.ferry_width / 2),
                         torch.full_like(speed, abs(corridor_lanes(cfg, tcfg)[0])))
    turn_rate = 1.3 * speed / radius.clamp_min(1.0)
    # fairness: away from the ego, no path through an object, and no contact with a still ego for still_ttc
    good = (start - rep(ego_pos)).norm(dim=-1) >= tcfg.start_gap + tcfg.length / 2
    if objects is not None:                      # turning hulls sweep wider than their beam: ferries turn 90 deg
        legs = torch.arange(8, device=dev)[None]                             # on every leg; jogs ~13 deg on legs 1-3
        need = torch.full((m, 8), tcfg.beam / 2 + tcfg.path_clear, device=dev, dtype=dt)
        need = torch.where(ferry[:, None], torch.full_like(need, tcfg.length / 2 + tcfg.beam / 2 + tcfg.path_clear), need)
        need = torch.where(jog[:, None] & (legs >= 1) & (legs <= 3), need + 1.5, need)
        good &= (_path_clearance(objects, rep(w), pts, npts) >= need).all(-1)
    probe = Traffic(m, max_vessels=1, max_waypoints=8, device=dev, dtype=dt)
    probe.set_waypoints_rows(torch.arange(m, device=dev), 0, pts, npts, speed, loop=True, start=start, next_wp=nxt,
                             turn_rate=turn_rate, arrive_radius=3.0, length=tcfg.length, beam=tcfg.beam, deck=tcfg.deck)
    ego3_m, ego_quat_m = rep(ego3), rep(ego_quat)
    for _step in range(int(round(tcfg.still_ttc / tcfg.check_dt)) + 1):
        good &= probe.objects().clearance(ego3_m, ego_quat_m, ego_outline)[0] > 0.0
        probe.step(tcfg.check_dt)
    good = good.reshape(n, S, T)
    start = start.reshape(n, S, T, 2)
    rows = torch.arange(n, device=dev)
    taken = []                                    # (start [n, 2], placed [n]) of earlier slots
    for k in range(S):
        ok = good[:, k]                                                            # [n, T]
        for c_prev, on_prev in taken:
            ok = ok & (~on_prev[:, None] | ((start[:, k] - c_prev[:, None]).norm(dim=-1) >= tcfg.spacing))
        take = (k < count) & ok.any(-1)
        t_pick = ok.to(torch.int8).argmax(-1)                                      # each world's first passing draw
        c = (rows * S + k) * T + t_pick                                            # its candidate row
        sel = take.nonzero().squeeze(-1)
        if sel.numel():
            cs = c[sel]
            traffic.set_waypoints_rows(w[sel], k, pts[cs], npts[cs], speed[cs], loop=True, start=start[sel, k, t_pick[sel]],
                                       next_wp=nxt[cs], turn_rate=turn_rate[cs], arrive_radius=3.0,
                                       length=tcfg.length, beam=tcfg.beam, deck=tcfg.deck)
        taken.append((start[rows, k, t_pick], take))
    if tcfg.mutual_horizon > 0 and S > 1:
        _drop_mutual_conflicts(tcfg, traffic, w, S)
    return traffic.active[w, :slots].sum(-1)


def _drop_mutual_conflicts(tcfg: CorridorTrafficCfg, traffic: Traffic, w: torch.Tensor, S: int) -> None:
    """Run slots 0..S-1 of worlds w together for tcfg.mutual_horizon s; deactivate every boat whose hull (11 points on
    its rectangle and axis) comes within tcfg.mutual_clear m of an earlier slot's hull box at any step.
    The steps only record poses; the hull-vs-hull distances of every step are one batched call (a distance check per
    step made a reset ~260 ms slower on the lab GPU, 9 Dec)."""
    n, dev, dt = w.numel(), traffic.pos.device, traffic.pos.dtype
    probe = Traffic(n, max_vessels=S, max_waypoints=traffic.max_waypoints, device=dev, dtype=dt)
    for name, v in vars(traffic).items():
        if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == traffic.num_worlds and v.shape[1] == traffic.max_vessels:
            setattr(probe, name, v[w][:, :S].clone())
    T = int(round(tcfg.mutual_horizon / tcfg.mutual_dt)) + 1
    pos, head, on = [], [], []
    for _ in range(T):
        pos.append(probe.pos.clone()), head.append(probe.heading.clone()), on.append(probe.active.clone())
        probe.step(tcfg.mutual_dt)
    pos, head, on = torch.stack(pos, 1), torch.stack(head, 1), torch.stack(on, 1)            # [n, T, S, ...]
    u = torch.tensor([[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1], [0, 0], [0.5, 0], [-0.5, 0]],
                     device=dev, dtype=dt)                                        # [P, 2] rectangle edge and axis points
    P = u.shape[0]
    hl = torch.stack([probe.half_length, probe.half_beam], -1)[:, None]                         # [n, 1, S, 2]
    c, sn = torch.cos(head), torch.sin(head)
    loc = u[None, None, None] * hl[..., None, :]                                               # [n, 1, S, P, 2]
    pts = pos[..., None, :] + torch.stack([c[..., None] * loc[..., 0] - sn[..., None] * loc[..., 1],
                                          sn[..., None] * loc[..., 0] + c[..., None] * loc[..., 1]], -1)   # [n,T,S,P,2]
    boxes = WorldObjects(n * T, S, device=dev, dtype=dt)
    boxes.kind[:] = BOX
    boxes.a, boxes.b = pos.reshape(n * T, S, 2), hl.expand(n, T, S, 2).reshape(n * T, S, 2)
    boxes.yaw, boxes.active = head.reshape(n * T, S), on.reshape(n * T, S)
    d = boxes._sdf_all(pts.reshape(n * T, S * P, 2)).reshape(n, T, S, P, S).amin(3)              # [n, T, S, S]
    eye = torch.eye(S, dtype=torch.bool, device=dev)
    conflict = ((d < tcfg.mutual_clear) & on[..., :, None] & on[..., None, :] & ~eye).any(1)    # [n, S, S]
    conflict = conflict | conflict.transpose(1, 2)
    keep = traffic.active[w, :S].clone()
    for k in range(1, S):                                     # later slots give way to the boats already kept
        drop = keep[:, k] & (conflict[:, k, :k] & keep[:, :k]).any(-1)
        keep[:, k] &= ~drop
    traffic.active[w, :S] = keep
