"""Scripted traffic: vessels that follow a course or a path instead of being simulated, for all worlds at once.

    steady      fixed speed and heading (a tanker on its refuelling course, simple crossing traffic)
    waypoints   a path of points at a set speed, turning smoothly with a maximum turn rate; can loop

Positions are in the voyage frame (the sea's frame, see fleet.py), so the treadmill does not disturb them.
Traffic is kinematic: the sea does not push it, nothing collides with it physically. Optionally it rides the
waves (height and tilt from the surface under its hull) so cameras and lidars see a boat that rises and pitches.

Each step it can hand out:
    pose()            positions and attitudes, for drawing and for the lidar
    boxes()           hull boxes (world.VesselBoxes) for other vessels' lidars
    objects()         hull boxes as world.WorldObjects, for the ego vessel's clearance and collision checks
    cpa(ego...)       closest point of approach and time to it, against an ego vessel

encounter() builds a traffic vessel's start so it meets the ego vessel on purpose: head-on, crossing from either
side, or overtaking, passing at a chosen distance at a chosen time.

Full-physics vessels (a tanker that truly rolls in the waves) are fleet.VesselGroup instead; both can be used.
"""

from __future__ import annotations

import math

import torch

from .world import BOX, VesselBoxes, WorldObjects

STEADY, WAYPOINTS = 0, 1


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def quat_from_euler(roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """(x, y, z, w) from roll, pitch, yaw (rotations about x, y, z, applied z then y then x)."""
    cr, sr = torch.cos(roll / 2), torch.sin(roll / 2)
    cp, sp = torch.cos(pitch / 2), torch.sin(pitch / 2)
    cy, sy = torch.cos(yaw / 2), torch.sin(yaw / 2)
    return torch.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
                        cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], -1)


class Traffic:
    """Up to `max_vessels` scripted vessels per world, each with up to `max_waypoints` path points."""

    def __init__(self, num_worlds: int, max_vessels: int = 8, max_waypoints: int = 8, device="cpu", dtype=torch.float32):
        self.num_worlds, self.max_vessels, self.max_waypoints = num_worlds, max_vessels, max_waypoints
        W, M, K = num_worlds, max_vessels, max_waypoints
        kw = {"device": device, "dtype": dtype}
        self.pos = torch.zeros(W, M, 2, **kw)                 # voyage frame [m]
        self.heading = torch.zeros(W, M, **kw)                # [rad], 0 = +x
        self.speed = torch.zeros(W, M, **kw)                  # [m/s]
        self.turn_rate = torch.full((W, M), 0.2, **kw)        # max [rad/s]
        self.mode = torch.zeros(W, M, dtype=torch.long, device=device)
        self.waypoints = torch.zeros(W, M, K, 2, **kw)
        self.n_waypoints = torch.zeros(W, M, dtype=torch.long, device=device)
        self.next_wp = torch.zeros(W, M, dtype=torch.long, device=device)
        self.loop = torch.zeros(W, M, dtype=torch.bool, device=device)
        self.arrive_radius = torch.full((W, M), 3.0, **kw)    # waypoint counts as reached inside this [m]
        self.half_length = torch.full((W, M), 10.0, **kw)
        self.half_beam = torch.full((W, M), 2.5, **kw)
        self.deck = torch.full((W, M), 2.0, **kw)             # deck height above the waterline [m]
        self.ride = torch.zeros(W, M, dtype=torch.bool, device=device)   # follow the wave surface
        self.active = torch.zeros(W, M, dtype=torch.bool, device=device)
        self.asset = [[""] * M for _ in range(W)]             # visual model names, for the simulator

    # ------------------------------------------------------------------ setting up

    def _common(self, w, k, length, beam, deck, ride, asset):
        self.half_length[w, k], self.half_beam[w, k], self.deck[w, k] = 0.5 * length, 0.5 * beam, deck
        self.ride[w, k] = ride
        self.asset[w][k] = asset
        self.active[w, k] = True

    def set_steady(self, world: int, slot: int, x: float, y: float, heading: float, speed: float,
                   length=20.0, beam=5.0, deck=2.0, ride=False, asset="") -> None:
        self.pos[world, slot] = torch.tensor([x, y], dtype=self.pos.dtype)
        self.heading[world, slot], self.speed[world, slot] = heading, speed
        self.mode[world, slot] = STEADY
        self._common(world, slot, length, beam, deck, ride, asset)

    def set_waypoints(self, world: int, slot: int, points, speed: float, loop=False, start=None, turn_rate=0.2,
                      arrive_radius=3.0, length=20.0, beam=5.0, deck=2.0, ride=False, asset="") -> None:
        """Follow `points` in order at `speed`. Starts at `start` (default: the first point, heading to the second)."""
        pts = torch.tensor(points, dtype=self.pos.dtype)
        if not 1 <= len(pts) <= self.max_waypoints:
            raise ValueError(f"need 1..{self.max_waypoints} waypoints, got {len(pts)}")
        self.waypoints[world, slot, : len(pts)] = pts
        self.n_waypoints[world, slot] = len(pts)
        p0 = pts[0] if start is None else torch.tensor(start, dtype=self.pos.dtype)
        first = 1 if start is None and len(pts) > 1 else 0
        target = pts[first]
        self.pos[world, slot] = p0
        self.heading[world, slot] = math.atan2(float(target[1] - p0[1]), float(target[0] - p0[0])) if not torch.equal(target, p0) else 0.0
        self.next_wp[world, slot] = first
        self.speed[world, slot], self.turn_rate[world, slot] = speed, turn_rate
        self.arrive_radius[world, slot], self.loop[world, slot] = arrive_radius, loop
        self.mode[world, slot] = WAYPOINTS
        self._common(world, slot, length, beam, deck, ride, asset)

    def set_waypoints_rows(self, world_ids, slot: int, points, n_points, speed, loop=False, start=None, next_wp=None,
                           turn_rate=0.2, arrive_radius=3.0, length=20.0, beam=5.0, deck=2.0, ride=False,
                           active=True) -> None:
        """set_waypoints for many worlds at once (one slot), for resets of thousands of worlds.

        points [n, K, 2] (K <= max_waypoints; rows use their first n_points), n_points int or [n]; speed, turn_rate,
        arrive_radius, sizes, loop, active: numbers or [n]. start [n, 2] and next_wp [n] place each boat anywhere on its
        path heading for waypoint next_wp (default: at the first point, heading for the second, as set_waypoints)."""
        w = torch.as_tensor(world_ids, dtype=torch.long, device=self.pos.device)
        n = w.numel()
        kw = {"device": self.pos.device, "dtype": self.pos.dtype}
        val = lambda x: torch.as_tensor(x, **kw).expand(n)
        pts = torch.as_tensor(points, **kw)
        k = pts.shape[1]
        if not 1 <= k <= self.max_waypoints:
            raise ValueError(f"need 1..{self.max_waypoints} waypoints, got {k}")
        npts = torch.as_tensor(n_points, dtype=torch.long, device=self.pos.device).expand(n)
        self.waypoints[w, slot] = 0.0
        self.waypoints[w, slot, :k] = pts
        self.n_waypoints[w, slot] = npts
        rows = torch.arange(n, device=self.pos.device)
        if start is None:
            p0 = pts[:, 0]
            nxt = torch.where(npts > 1, torch.ones_like(npts), torch.zeros_like(npts))
        else:
            p0 = torch.as_tensor(start, **kw)
            nxt = torch.zeros_like(npts) if next_wp is None else torch.as_tensor(next_wp, dtype=torch.long,
                                                                                    device=self.pos.device).expand(n)
        target = pts[rows, nxt.clamp(max=k - 1)]
        d = target - p0
        same = d.norm(dim=-1) < 1e-12
        self.pos[w, slot] = p0
        self.heading[w, slot] = torch.where(same, torch.zeros(n, **kw), torch.atan2(d[:, 1], d[:, 0]))
        self.next_wp[w, slot] = nxt
        self.speed[w, slot], self.turn_rate[w, slot] = val(speed), val(turn_rate)
        self.arrive_radius[w, slot] = val(arrive_radius)
        self.loop[w, slot] = torch.as_tensor(loop, dtype=torch.bool, device=self.pos.device).expand(n)
        self.mode[w, slot] = WAYPOINTS
        self.half_length[w, slot], self.half_beam[w, slot], self.deck[w, slot] = 0.5 * val(length), 0.5 * val(beam), val(deck)
        self.ride[w, slot] = torch.as_tensor(ride, dtype=torch.bool, device=self.pos.device).expand(n)
        self.active[w, slot] = torch.as_tensor(active, dtype=torch.bool, device=self.pos.device).expand(n)

    def set_steady_rows(self, world_ids, slot: int, pos, heading, speed, length=20.0, beam=5.0, deck=2.0,
                        ride=False, active=True) -> None:
        """set_steady for many worlds at once (one slot): pos [n, 2], heading [n], speed [n]; sizes and `active` are
        numbers or [n]. For resets of thousands of worlds, where a Python loop over set_steady is too slow. Visual
        model names (`asset`) are left as they are."""
        w = torch.as_tensor(world_ids, dtype=torch.long, device=self.pos.device)
        kw = {"device": self.pos.device, "dtype": self.pos.dtype}
        val = lambda x: torch.as_tensor(x, **kw).expand(w.numel())
        self.pos[w, slot] = torch.as_tensor(pos, **kw)
        self.heading[w, slot], self.speed[w, slot] = val(heading), val(speed)
        self.mode[w, slot] = STEADY
        self.half_length[w, slot], self.half_beam[w, slot], self.deck[w, slot] = 0.5 * val(length), 0.5 * val(beam), val(deck)
        self.ride[w, slot] = torch.as_tensor(ride, dtype=torch.bool, device=self.pos.device).expand(w.numel())
        self.active[w, slot] = torch.as_tensor(active, dtype=torch.bool, device=self.pos.device).expand(w.numel())

    def clear(self, world_ids) -> None:
        world_ids = torch.as_tensor(world_ids, dtype=torch.long, device=self.active.device)
        self.active[world_ids] = False
        for w in world_ids.tolist():
            self.asset[w] = [""] * self.max_vessels

    # ------------------------------------------------------------------ moving

    def step(self, dt: float) -> None:
        """Advance every active vessel by dt seconds."""
        wp = self.mode == WAYPOINTS
        if bool((wp & self.active).any()):
            idx = self.next_wp.clamp(max=self.max_waypoints - 1)
            target = torch.gather(self.waypoints, 2, idx[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
            to_target = target - self.pos
            desired = torch.atan2(to_target[..., 1], to_target[..., 0])
            turn = _wrap(desired - self.heading).clamp(-self.turn_rate * dt, self.turn_rate * dt)
            self.heading = torch.where(wp, _wrap(self.heading + turn), self.heading)
        self.pos = self.pos + torch.where(self.active[..., None], (self.speed * dt)[..., None] *
                                          torch.stack([torch.cos(self.heading), torch.sin(self.heading)], -1),
                                          torch.zeros_like(self.pos))
        if bool((wp & self.active).any()):
            idx = self.next_wp.clamp(max=self.max_waypoints - 1)
            target = torch.gather(self.waypoints, 2, idx[..., None, None].expand(-1, -1, 1, 2))[:, :, 0]
            reached = wp & self.active & ((target - self.pos).norm(dim=-1) < self.arrive_radius)
            nxt = self.next_wp + reached.long()
            done = nxt >= self.n_waypoints
            nxt = torch.where(done & self.loop, torch.zeros_like(nxt), nxt)
            finished = done & ~self.loop & reached
            self.next_wp = torch.where(finished, self.next_wp, nxt)
            self.mode = torch.where(finished, torch.full_like(self.mode, STEADY), self.mode)   # carry on straight

    # ------------------------------------------------------------------ outputs

    def pose(self, sea=None, t=0.0) -> tuple[torch.Tensor, torch.Tensor]:
        """(position [W, M, 3], attitude (x, y, z, w) [W, M, 4]). Vessels with ride=True take their height and tilt
        from the sea under their hull (`sea` answers per world); the rest sit level at z = 0."""
        W, M = self.num_worlds, self.max_vessels
        z = torch.zeros(W, M, dtype=self.pos.dtype, device=self.pos.device)
        roll, pitch = torch.zeros_like(z), torch.zeros_like(z)
        if sea is not None and bool((self.ride & self.active).any()):
            c, s = torch.cos(self.heading), torch.sin(self.heading)
            fwd = torch.stack([c, s], -1) * self.half_length[..., None]
            left = torch.stack([-s, c], -1) * self.half_beam[..., None]
            pts = torch.stack([self.pos + fwd, self.pos - fwd, self.pos + left, self.pos - left], 2)   # bow, stern, port, stbd
            eta = sea.height(pts.reshape(W, M * 4, 2), t).reshape(W, M, 4)
            ride = self.ride & self.active
            z = torch.where(ride, eta.mean(-1), z)
            pitch = torch.where(ride, -torch.atan2(eta[..., 0] - eta[..., 1], 2 * self.half_length), pitch)  # bow up = -pitch
            roll = torch.where(ride, torch.atan2(eta[..., 2] - eta[..., 3], 2 * self.half_beam), roll)        # port up = +roll
        pos3 = torch.cat([self.pos, z[..., None]], -1)
        return pos3, quat_from_euler(roll, pitch, self.heading)

    def boxes(self, sea=None, t=0.0) -> VesselBoxes:
        """Hull boxes for lidars (deck height follows the wave riding)."""
        pos3, _ = self.pose(sea, t)
        return VesselBoxes(self.pos.clone(), torch.stack([self.half_length, self.half_beam], -1), self.heading.clone(),
                           pos3[..., 2] + self.deck, self.active.clone())

    def objects(self) -> WorldObjects:
        """Hull boxes as WorldObjects, for an ego vessel's clearance() / collided() against traffic."""
        o = WorldObjects(self.num_worlds, self.max_vessels, device=self.pos.device, dtype=self.pos.dtype)
        o.kind[:] = BOX
        o.a, o.b = self.pos.clone(), torch.stack([self.half_length, self.half_beam], -1)
        o.yaw, o.top, o.active = self.heading.clone(), self.deck.clone(), self.active.clone()
        return o

    def velocity(self) -> torch.Tensor:
        """[W, M, 2] horizontal velocity."""
        return self.speed[..., None] * torch.stack([torch.cos(self.heading), torch.sin(self.heading)], -1)

    def cpa(self, ego_pos: torch.Tensor, ego_vel: torch.Tensor, rows=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Closest point of approach between each traffic vessel and the ego vessel of its world, if both hold
        course and speed: (distance [B, M], time to it [B, M], clamped at 0 for vessels already past).
        ego_pos, ego_vel: [B, 2] (B = worlds, or rows with `rows` giving each row's world)."""
        p, v = (self.pos, self.velocity()) if rows is None else (self.pos[rows], self.velocity()[rows])
        rel_p = p - ego_pos[:, None, :2]
        rel_v = v - ego_vel[:, None, :2]
        vv = (rel_v * rel_v).sum(-1)
        tcpa = torch.where(vv > 1e-12, -(rel_p * rel_v).sum(-1) / vv.clamp_min(1e-12), torch.zeros_like(vv)).clamp_min(0.0)
        dcpa = (rel_p + tcpa[..., None] * rel_v).norm(dim=-1)
        return dcpa, tcpa


def encounter(kind: str, ego_pos: torch.Tensor, ego_heading: torch.Tensor, ego_speed: torch.Tensor,
              t_meet: torch.Tensor, cpa: torch.Tensor, speed: torch.Tensor, side: float = 1.0):
    """Where a traffic vessel must start (position [N, 2], heading [N]) so that, both holding course, it passes
    the ego vessel at distance `cpa` exactly `t_meet` seconds from now.

    kind: "head_on" (opposite course), "crossing_starboard" (comes from the ego's right), "crossing_port"
    (from its left), "overtaking" (same course; the faster of the two catches up). side: +1 passes on the ego's
    left of the relative track, -1 on its right."""
    offsets = {"head_on": math.pi, "crossing_starboard": math.pi / 2, "crossing_port": -math.pi / 2, "overtaking": 0.0}
    if kind not in offsets:
        raise ValueError(f"kind must be one of {sorted(offsets)}")
    heading = _wrap(ego_heading + offsets[kind])
    v_ego = ego_speed[:, None] * torch.stack([torch.cos(ego_heading), torch.sin(ego_heading)], -1)
    v_tr = speed[:, None] * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
    rel_v = v_tr - v_ego
    norm = rel_v.norm(dim=-1, keepdim=True)
    if bool((norm < 1e-6).any()):
        raise ValueError("traffic and ego have the same velocity: they never meet (overtaking needs different speeds)")
    n = torch.stack([-rel_v[:, 1], rel_v[:, 0]], -1) / norm * side          # perpendicular to the relative track
    meet_ego = ego_pos[:, :2] + v_ego * t_meet[:, None]
    meet_traffic = meet_ego + cpa[:, None] * n
    return meet_traffic - v_tr * t_meet[:, None], heading


def course_conflicts(start: torch.Tensor, vel: torch.Tensor, duration: float, half_length: float,
                     obstacles=None, others=None, margin: float = 2.0) -> torch.Tensor:
    """[n] bool: would a boat sailing straight from `start` [n, 2] at `vel` [n, 2] for `duration` s pass through an
    obstacle or another scripted boat? Traffic never steers, so a course that crosses one would sail through it.

    obstacles: (centres [n, S, 2], extents [n, S], active [n, S]): conflict when the course passes closer than
               extent + half_length + margin to a centre.
    others:    (starts [n, M, 2], velocities [n, M, 2], half lengths [n, M], active [n, M]) of boats already placed:
               conflict when the two come closer than the sum of half lengths + margin within `duration`."""
    hit = torch.zeros(start.shape[0], dtype=torch.bool, device=start.device)
    vv = (vel * vel).sum(-1).clamp_min(1e-9)
    if obstacles is not None:
        c, ext, act = obstacles
        t = (((c - start[:, None]) * vel[:, None]).sum(-1) / vv[:, None]).clamp(0.0, duration)
        d = (start[:, None] + t[..., None] * vel[:, None] - c).norm(dim=-1)
        hit |= (act & (d < ext + half_length + margin)).any(-1)
    if others is not None:
        p, v, hl, act = others
        rel_p, rel_v = start[:, None] - p, vel[:, None] - v
        rvv = (rel_v * rel_v).sum(-1).clamp_min(1e-9)
        t = (-(rel_p * rel_v).sum(-1) / rvv).clamp(0.0, duration)
        d = (rel_p + t[..., None] * rel_v).norm(dim=-1)
        hit |= (act & (d < hl + half_length + margin)).any(-1)
    return hit
