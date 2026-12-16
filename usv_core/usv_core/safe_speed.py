"""Safe speeds: for each direction the boat could head, which speeds avoid touching anything within a look-ahead.

The exact labels behind a velocity-obstacle method (VOP-Nav, arXiv 2607.15036, Algorithm 1 and Eq. 12-15),
computed from what the simulator knows: every obstacle's shape and every traffic boat's position, velocity and hull.
Used as a policy input, as a reward term, and as training labels for a network that predicts them from a sensor.

Grid: `directions` headings (world frame, or relative to the ego's heading) x `speeds` speeds from 0 to v_max.
A cell (heading, speed) is a velocity v the ego might adopt. It is in CONTACT if, holding that velocity (and every
traffic boat holding its own), the ego's bounding circle touches any shape within `horizon` seconds; REACHABLE if
the boat can get there within the horizon (optional: the velocity vector changes at `accel`, the heading at
`turn_rate`); while it changes, the boat follows the curved path of that change (stopping first carries it on
towards whatever is ahead), so far-off velocities are judged on the path actually sailed; SAFE if both.

Per direction, the paper's bounds [lo, hi]: the first run of safe speeds, lowest first. Standing still unsafe
(a boat closing in) gives lo > 0: the boat must move at least that fast that way. No safe speed: lo = hi = nan.

Shapes are the ones collisions use (world.WorldObjects; traffic hulls as boxes, as Traffic.objects()), each grown
by the ego's radius (Minkowski sum with a circle: circles and capsules stay exact; boxes become rounded boxes).
The test per shape is a segment-vs-shape time interval in the shape's own moving frame, so it is exact for the
given look-ahead, not sampled in time. Waves: pass `drift` (where waves will push the ego over the look-ahead, e.g.
from one forward rollout, tools/analysis/drift_vs_velocity.py: good to ~5 s) and an extra `margin`.

Coordinates: voyage frame, metres, seconds; directions counter-clockwise from +x (world) or from the bow (body).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .world import BOX, CAPSULE, CIRCLE, WorldObjects, _interval_box, _interval_circle


@dataclass
class SafeSpeedCfg:
    directions: int = 360            # headings in the grid (paper: 360)
    speeds: int = 32                 # speeds from 0 to v_max, inclusive
    v_max: float = 5.0               # [m/s] fastest speed considered (the default hull tops out near 5.3 m/s)
    horizon: float = 10.0            # [s] look-ahead (paper: not stated)
    ego_radius: float = 3.05         # [m] the ego's bounding circle (default hull: half of 6.10 m)
    margin: float = 0.5              # [m] added to every shape
    accel: float | None = None       # [m/s^2] speed change rate for reachability; None = any velocity at once
    turn_rate: float | None = None   # [rad/s] heading change rate for reachability; None = instant
    pieces: int = 4                  # straight pieces that follow the curved path while the velocity changes
    frame: str = "world"             # "world": directions from +x; "body": from the ego's heading


@dataclass
class SafeSpeeds:
    """contact / reachable / safe: [N, D, K] bool. lo, hi: [N, D] [m/s] (nan where no speed is safe).
    angles: [N, D] world-frame heading of each direction [rad]. speeds: [K] [m/s]."""

    contact: torch.Tensor
    reachable: torch.Tensor
    safe: torch.Tensor
    lo: torch.Tensor
    hi: torch.Tensor
    angles: torch.Tensor
    speeds: torch.Tensor


def _hit(t_in: torch.Tensor, t_out: torch.Tensor, t1: torch.Tensor) -> torch.Tensor:
    """Inside the shape at some time in [0, t1]."""
    return (t_in <= t_out) & (t_out >= 0.0) & (t_in <= t1)


def _contact_static_shape(px, py, wx, wy, t1, kind, ax, ay, bx, by, r, yaw, grow):
    """[...] True if the point p + w t, t in [0, t1], comes within `grow` of one shape (all args broadcast).
    Shape as in world.WorldObjects: circle (a, r), capsule (a -> b, r), box (centre a, half-sizes b, yaw)."""
    rr = r + grow
    circle_a = _hit(*_interval_circle(px, py, wx, wy, ax, ay, rr), t1)
    circle_b = _hit(*_interval_circle(px, py, wx, wy, bx, by, rr), t1)
    seg_len = torch.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
    seg_yaw = torch.atan2(by - ay, bx - ax)
    mid = _hit(*_interval_box(px, py, wx, wy, 0.5 * (ax + bx), 0.5 * (ay + by), 0.5 * seg_len, rr, seg_yaw), t1)
    capsule = circle_a | circle_b | mid
    # rounded box: the box grown along x, along y, and a circle on each corner
    c, s = torch.cos(yaw), torch.sin(yaw)
    box = (_hit(*_interval_box(px, py, wx, wy, ax, ay, bx + grow, by, yaw), t1)
           | _hit(*_interval_box(px, py, wx, wy, ax, ay, bx, by + grow, yaw), t1))
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        cx = ax + c * sx * bx - s * sy * by
        cy = ay + s * sx * bx + c * sy * by
        box = box | _hit(*_interval_circle(px, py, wx, wy, cx, cy, grow), t1)
    return torch.where(kind == CIRCLE, circle_a, torch.where(kind == BOX, box, capsule))


def _legs_contact(p0, v0, v, td, horizon, shape_args, grow, pieces: int):
    """Contact of the ego with one shape moving at `vs` (inside shape_args). The ego's velocity changes from v0 to
    v at a constant rate over td seconds (a parabola, followed as `pieces` straight pieces; td = 0: none), then
    holds v until the horizon. Positions in the shape's moving frame; [N, D, K] results."""
    kind, ax, ay, bx, by, r, yaw, vsx, vsy = shape_args
    vs = torch.stack(torch.broadcast_tensors(vsx, vsy), -1)
    t_a = torch.clamp(td, max=horizon)
    acc = torch.where(td[..., None] > 0, (v - v0) / td.clamp_min(1e-9)[..., None], torch.zeros_like(v))
    path = lambda t: p0 + v0 * t[..., None] + 0.5 * acc * (t * t)[..., None] - vs * t[..., None]
    hit = torch.zeros(t_a.shape, dtype=torch.bool, device=t_a.device)
    if pieces > 0:
        prev, q_prev = torch.zeros_like(t_a), path(torch.zeros_like(t_a))
        for m in range(1, pieces + 1):
            t_m = t_a * (m / pieces)
            q_m = path(t_m)
            span = (t_m - prev).clamp_min(1e-9)
            w = (q_m - q_prev) / span[..., None]
            seg = _contact_static_shape(q_prev[..., 0], q_prev[..., 1], w[..., 0], w[..., 1], t_m - prev,
                                        kind, ax, ay, bx, by, r, yaw, grow)
            hit = hit | (seg & (td > 0))
            prev, q_prev = t_m, q_m
    else:
        q_prev = p0
    q1 = torch.where((td > 0)[..., None], path(t_a), p0)
    wx, wy = v[..., 0] - vsx, v[..., 1] - vsy                              # then hold v
    t_b = (horizon - t_a).clamp_min(0.0)
    return hit | _contact_static_shape(q1[..., 0], q1[..., 1], wx, wy, t_b, kind, ax, ay, bx, by, r, yaw, grow)


def safe_speeds(cfg: SafeSpeedCfg, ego_pos: torch.Tensor, ego_vel: torch.Tensor, ego_heading: torch.Tensor | None = None,
                objects: WorldObjects | None = None, traffic=None, rows=None,
                drift: torch.Tensor | None = None, margin: torch.Tensor | None = None) -> SafeSpeeds:
    """Safe-speed grid for N egos.

    ego_pos, ego_vel: [N, 2] voyage frame. ego_heading: [N] (needed for frame="body" and turn_rate).
    objects: static shapes (WorldObjects, one row of slots per world). traffic: a usv_core.Traffic (hulls as boxes,
    holding course and speed). rows: [N] world of each ego (default: ego i is in world i).
    drift: [N, 2] where waves push the ego over the horizon [m] (added as a steady drift velocity drift / horizon).
    margin: [N] extra growth of every shape [m] (e.g. the drift's uncertainty)."""
    n, dev, dt = ego_pos.shape[0], ego_pos.device, ego_pos.dtype
    D, K = cfg.directions, cfg.speeds
    base = torch.arange(D, device=dev, dtype=dt) * (2.0 * math.pi / D)
    if cfg.frame == "body":
        if ego_heading is None:
            raise ValueError("frame='body' needs ego_heading")
        angles = base[None] + ego_heading[:, None]
    elif cfg.frame == "world":
        angles = base[None].expand(n, D)
    else:
        raise ValueError("frame must be 'world' or 'body'")
    speeds = torch.linspace(0.0, cfg.v_max, K, device=dev, dtype=dt)
    u = torch.stack([torch.cos(angles), torch.sin(angles)], -1)                        # [N, D, 2]
    v = u[:, :, None, :] * speeds[None, None, :, None]                                 # [N, D, K, 2]
    v0 = ego_vel[:, None, None, :2].expand(n, D, K, 2)
    if drift is not None:                                                              # waves push both legs
        push = (drift / cfg.horizon)[:, None, None, :]
        v, v0 = v + push, v0 + push

    # reachability: time to change speed and heading; meanwhile the boat keeps its current velocity
    td = torch.zeros(n, D, K, device=dev, dtype=dt)
    reachable = torch.ones(n, D, K, dtype=torch.bool, device=dev)
    if cfg.accel is not None:                                       # the whole velocity vector changes at accel
        td = torch.maximum(td, (u[:, :, None, :] * speeds[None, None, :, None] - ego_vel[:, None, None, :2])
                           .norm(dim=-1) / cfg.accel)
    if cfg.turn_rate is not None:
        if ego_heading is None:
            raise ValueError("turn_rate needs ego_heading")
        dpsi = (torch.remainder(angles - ego_heading[:, None] + math.pi, 2.0 * math.pi) - math.pi).abs()
        dpsi = torch.minimum(dpsi, math.pi - dpsi)                  # bow or stern towards it (going astern)
        turn = (dpsi / cfg.turn_rate)[:, :, None].expand(n, D, K)
        turn = torch.where(speeds[None, None, :] > 0, turn, torch.zeros_like(turn))  # stopping needs no turn
        td = torch.maximum(td, turn)
    limited = cfg.accel is not None or cfg.turn_rate is not None    # else no transition path to follow
    if limited:
        reachable = td <= cfg.horizon

    grow = torch.full((n,), cfg.ego_radius + cfg.margin, device=dev, dtype=dt)
    if margin is not None:
        grow = grow + margin
    g = grow[:, None, None]
    contact = torch.zeros(n, D, K, dtype=torch.bool, device=dev)
    zero = torch.zeros(n, 1, 1, device=dev, dtype=dt)

    def add(kind, a, b, radius, yaw, active, vel):
        nonlocal contact
        for k in range(kind.shape[1]):
            on = active[:, k]
            if not bool(on.any()):
                continue
            col = lambda t: t[:, k, None, None]
            shape = (col(kind), col(a[..., 0]), col(a[..., 1]), col(b[..., 0]), col(b[..., 1]), col(radius),
                     col(yaw), zero if vel is None else col(vel[..., 0]), zero if vel is None else col(vel[..., 1]))
            p0 = ego_pos[:, None, None, :2].expand(n, D, K, 2)
            hit = _legs_contact(p0, v0, v, td, cfg.horizon, shape, g, cfg.pieces if limited else 0)
            contact = contact | (hit & on[:, None, None])

    if objects is not None:
        r = torch.arange(n, device=dev) if rows is None else torch.as_tensor(rows, device=dev)
        add(objects.kind[r], objects.a[r], objects.b[r], objects.radius[r], objects.yaw[r], objects.active[r], None)
    if traffic is not None:
        r = torch.arange(n, device=dev) if rows is None else torch.as_tensor(rows, device=dev)
        hb = torch.stack([traffic.half_length, traffic.half_beam], -1)[r]
        kind = torch.full_like(traffic.active[r], BOX, dtype=torch.long)
        add(kind, traffic.pos[r], hb, torch.zeros_like(traffic.heading[r]), traffic.heading[r], traffic.active[r],
            traffic.velocity()[r])

    safe = reachable & ~contact
    lo, hi = bounds(safe, speeds)
    return SafeSpeeds(contact, reachable, safe, lo, hi, angles, speeds)


def bounds(safe: torch.Tensor, speeds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per direction, the first run of safe speeds (lowest first): (lo, hi) [N, D]; nan where none is safe."""
    k = safe.shape[-1]
    idx = torch.arange(k, device=safe.device)
    any_safe = safe.any(-1)
    first = torch.where(safe, idx, torch.full_like(idx, k)).min(-1).values                  # first safe index
    after = (idx[None, None, :] > first[..., None]) & ~safe                                  # unsafe after it
    end = torch.where(after, idx, torch.full_like(idx, k)).min(-1).values - 1                # last of the run
    f, e = first.clamp(max=k - 1), end.clamp(min=0, max=k - 1)
    nan = torch.full(first.shape, float("nan"), device=safe.device, dtype=speeds.dtype)
    return torch.where(any_safe, speeds[f], nan), torch.where(any_safe, speeds[e], nan)


def vo_penalty(ss: SafeSpeeds, vel: torch.Tensor, k: int = 5, eps: float = 1e-3) -> torch.Tensor:
    """[N] the paper's velocity-obstacle reward (Eq. 12-15): 0 while the speed is inside the safe range for the
    direction of travel, otherwise minus how far outside it [m/s]. The range is interpolated from the k nearest
    directions, weighted by inverse angular distance. No safe speed in those directions: minus the speed itself,
    and at least minus 1 m/s (nothing is safe: any motion counts against)."""
    speed = vel[:, :2].norm(dim=-1)
    theta = torch.atan2(vel[:, 1], vel[:, 0])
    gap = torch.remainder(ss.angles - theta[:, None] + math.pi, 2.0 * math.pi) - math.pi     # [N, D]
    dist, idx = gap.abs().topk(k, dim=-1, largest=False)
    w = 1.0 / (dist + eps)
    lo, hi = ss.lo.gather(1, idx), ss.hi.gather(1, idx)
    ok = ~torch.isnan(lo)
    w = torch.where(ok, w, torch.zeros_like(w))
    wsum = w.sum(-1)
    lo_i = (torch.nan_to_num(lo) * w).sum(-1) / wsum.clamp_min(1e-12)
    hi_i = (torch.nan_to_num(hi) * w).sum(-1) / wsum.clamp_min(1e-12)
    pen = torch.where(speed < lo_i, speed - lo_i, torch.where(speed > hi_i, hi_i - speed, torch.zeros_like(speed)))
    none = wsum <= 0
    return torch.where(none, -speed.clamp_min(1.0), pen)
