"""Which side the bow throws its spray to: our boat at 3 m/s in SS4 wind seas, waves from dead ahead to abeam of either bow.

    PYTHONPATH=usv_core python3 tools/perception/spray_sides.py sail 45 7 rec/45_7.pt [--sea 4] [--boats 64] [--seconds 60]
    PYTHONPATH=usv_core python3 tools/perception/spray_sides.py table rec/*.pt
    PYTHONPATH=usv_core python3 tools/perception/spray_sides.py roll

`sail` records the boat's motion (waves from 45 deg off the left bow, seed 7; minus: the right bow); it is slow, one process a file.
`table` runs the spray over the recordings, a line per course, then the slams sorted by roll and by the slant of the water; on
another version of interference.py it gives that version's table for the same motion. `roll`: a boat dropped upright or rolled on
flat water, and one moving sideways. left: share of the water thrown to the left (the streaks share it out at random), and what the law gives without that noise
(water drawn x side speed squared, summed); +- standard error over boats.
Hits the spray does not see, a minute: the keel coming back at slam speed at other stations without a bow slam within 0.3 s
(bottom), and water climbing over 0.2 m up the flat of the side amidships, closing at slam speed (side)."""

import argparse
import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "usv_core" / "tests")]
from sim6dof import EGO, KW, THRUST, Boats  # noqa: E402

from usv_core import (AddedMassCfg, Autopilot, AutopilotCfg, BodyState, DampingCfg, FlatWater, HullGeometry, SineWaveField,  # noqa: E402
                      cruise_command, sea_state)
from usv_core.conventions import body_to_world, world_to_body  # noqa: E402
from usv_core.interference import SLAM_FROUDE, SprayCfg, SprayCloud  # noqa: E402

WEDGE = dict(source="wedge", puffs=96, foam=0.0)                                   # the split between the sides is the wedge's

spec = importlib.util.spec_from_file_location("water_look", ROOT / "usv_lab" / "usv_lab" / "tasks" / "water_look.py")
water_look = importlib.util.module_from_spec(spec)
spec.loader.exec_module(water_look)

HULL, SPEED, SKIP, HZ = replace(EGO, bow_freeboard=0.97), 3.0, 10, 30
ENOUGH = SLAM_FROUDE * math.sqrt(9.81 * HULL.length)


def the_sea(a):
    sea = SineWaveField(sea_state(a["sea"], period="wind"), a["boats"], dtype=torch.float64, seed=a["seed"])
    return sea, sea.waves.heading.to(torch.float64)


def sail(a):
    n = a["boats"]
    sea, way = the_sea(a)
    psi = way + math.pi - math.radians(a["course"])
    boat = Boats(n, psi, torch.full((n,), SPEED, **KW), hull=HULL, added_mass=AddedMassCfg())
    boat.sea = sea
    pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), dtype=torch.float64)
    pilot.speed[:], pilot.heading[:] = SPEED, psi
    pilot.feedforward[:] = cruise_command(HullGeometry(HULL), DampingCfg(), THRUST, SPEED)
    t, x = [], []
    for _ in range((SKIP + a["seconds"]) * HZ):
        boat.step(lambda s: pilot(s, 1 / HZ))
        t.append(boat.t)
        x.append(torch.cat([boat.pos, boat.quat, boat.vel, boat.omega], -1))
    torch.save({**a, "t": t[SKIP * HZ:], "x": torch.stack(x[SKIP * HZ:])}, a["file"])


def thrown_left(cloud, state):
    """[N] water [kg] just thrown to the left and to the right, and its mean speed outward against the boat."""
    new = cloud.mass * ((cloud.age < 1.5 / HZ) & cloud.slam[:, None])
    y = world_to_body(state.quat, cloud.pos - state.pos[:, None])[..., 1]
    out = world_to_body(state.quat, cloud.vel - state.lin_vel[:, None])[..., 1].abs()
    left, right = new * (y > 0), new * (y < 0)
    return left.sum(1), right.sum(1), (out * left).sum(1), (out * right).sum(1)


def replay(file, spray=""):
    rec = torch.load(file)
    n = rec["boats"]
    sea, way = the_sea(rec)
    wind = 0.8 * water_look.wind_speed(sea.waves.hs, sea.waves.tp).clamp(max=water_look.WHITECAP_MAX_WIND)
    wind = wind[:, None] * torch.stack([torch.cos(way), torch.sin(way)], -1)
    cloud = SprayCloud(HULL, n, eval(f"SprayCfg(**{{**WEDGE, **dict({spray})}})"), dtype=torch.float64, seed=rec["seed"])
    xs = torch.tensor([0.4, 0.2, 0.0, -0.2, -0.4], **KW) * HULL.length
    keel = torch.stack([xs, 0 * xs, 0 * xs - HULL.draft], -1) - torch.tensor(HULL.com, **KW)
    flat = torch.tensor([[0.0, s * HULL.beam / 2, 0.2] for s in (1, -1)], **KW) - torch.tensor(HULL.com, **KW)
    slams, gaps, closings, dry = [], [], [], []
    mist = torch.zeros(n, 2, **KW)
    for t, x in zip(rec["t"], rec["x"]):
        s = BodyState(*x.split([3, 4, 3, 3], -1))
        cloud.step(s, sea, t, 1 / HZ, wind)
        y = world_to_body(s.quat, cloud.pos - s.pos[:, None])[..., 1]
        fine = cloud.mass * (cloud.drop < 3e-4)
        mist += torch.stack([(fine * (y > 0)).sum(1), (fine * (y < 0)).sum(1)], 1)
        points = s.pos[:, None] + body_to_world(s.quat, torch.cat([keel, flat]).expand(n, 7, 3))
        height = sea.height(points[..., :2], t)
        gaps.append((points[..., 2] - height)[:, :5])
        dry.append((points[..., 2] - height)[:, 5:])
        speed = s.lin_vel[:, None] + torch.linalg.cross(s.ang_vel[:, None].expand(n, 2, 3), points[:, 5:] - s.pos[:, None])
        closings.append(world_to_body(s.quat, speed - sea.velocity(points[:, 5:], t))[..., 1] * torch.tensor([1.0, -1.0], **KW))
        if cloud.slam.any():
            e = cloud.slam.nonzero()[:, 0]
            up = world_to_body(s.quat, torch.tensor([[0.0, 0.0, 1.0]], **KW).expand(n, 3))
            k = s.pos[:, None] + body_to_world(s.quat, (keel[:1] + torch.tensor([[0, 0.49, 0], [0, -0.49, 0]], **KW)).expand(n, 2, 3))
            g = k[..., 2] - sea.height(k[..., :2], t)
            law = cloud.draw["water"][:, None] * cloud.sides ** 2 if hasattr(cloud, "sides") else torch.full((n, 2), math.nan, **KW)
            slant = torch.asin(((g[:, 1] - g[:, 0]) / 0.98).clamp(-1, 1))
            slams.append(torch.stack([torch.arange(n, **KW), cloud.closing, *thrown_left(cloud, s),
                                      torch.rad2deg(torch.asin(up[:, 1])), torch.rad2deg(slant), *law.T], 1)[e])
    gaps, dry, closings = torch.stack(gaps), torch.stack(dry), torch.stack(closings)
    back = (gaps[:-1] > 0) & (gaps[1:] <= 0) & ((gaps[:-1] - gaps[1:]) * HZ > ENOUGH)                  # [T, N, 5 stations]
    near = torch.nn.functional.max_pool1d(back[..., 0].double().T[:, None], 19, 1, 9)[:, 0].T > 0
    bottom = torch.nn.functional.max_pool1d((back[..., 1:].any(-1) & ~near).double().T[:, None], 10, 10)[:, 0].sum(1)   # one per 0.3 s
    side = ((dry[:-1] > 0) & (dry[1:] <= 0) & (closings[1:] > ENOUGH)).double().sum(0)
    return {"rec": rec, "slams": torch.cat(slams) if slams else torch.zeros(0, 10, **KW), "thrown": cloud.thrown, "mist": mist,
            "bottom": bottom, "side": side, "gap": (cloud.thrown - cloud.in_air() - cloud.landed - cloud.thinned).abs().max().item()}


def per_boat(slams, n):
    """[n] left and right water of each boat; columns 1 and 2 of `slams` if it has only three."""
    return [torch.zeros(n, **KW).index_add(0, slams[:, 0].long(), slams[:, c]) for c in ((1, 2) if slams.shape[1] == 3 else (2, 3))]


def share(left, right):
    """Share to the left over all boats and its standard error (ratio estimate, boats as samples)."""
    if not left.sum() + right.sum() > 0:
        return "  -  "
    p = left.sum() / (left + right).sum()
    e = (((left - p * (left + right)) ** 2).sum()).sqrt() / (left + right).sum()
    return f"{100 * p:3.0f} +- {100 * e:.0f}"


def table(files, spray):
    runs, everything = {}, []
    for f in files:
        r = replay(f, spray)
        runs.setdefault((r["rec"]["sea"], r["rec"]["course"]), []).append(r)
    print("sea course | slams/min  V [m/s] | thrown [kg/min] | left [%], by the law | outward speed left, right [m/s] | mist aloft on the left [%] | "
          "unseen a minute: bottom, side left, side right")
    for (sea, course), rs in sorted(runs.items(), key=lambda kv: (kv[0][0], abs(kv[0][1]), -kv[0][1])):
        n, minutes = rs[0]["rec"]["boats"], rs[0]["rec"]["seconds"] / 60
        s = torch.cat([torch.cat([r["slams"][:, :1] + i * n, r["slams"][:, 1:]], 1) for i, r in enumerate(rs)])
        kg, m = torch.cat([r["thrown"] for r in rs]) / minutes, n * len(rs) * minutes
        mist, side = torch.cat([r["mist"] for r in rs]), torch.cat([r["side"] for r in rs]).sum(0) / m
        out = [(s[:, 4 + i].sum() / s[:, 2 + i].sum()).item() for i in (0, 1)]
        print(f"SS{sea} {course:+4.0f} | {len(s) / m:4.2f}  {s[:, 1].median() if len(s) else math.nan:4.2f} | {kg.mean():5.1f} +- "
              f"{kg.std() / len(kg) ** 0.5:4.1f} | {share(*per_boat(s, n * len(rs)))}, {share(*per_boat(s[:, [0, 8, 9]], n * len(rs)))} | {out[0]:.1f}, {out[1]:.1f} | {share(mist[:, 0], mist[:, 1])} | "
              f"{torch.cat([r['bottom'] for r in rs]).sum() / m:.2f}, {side[0]:.2f}, {side[1]:.2f}", flush=True)
        everything.append(torch.cat([s[:, :1] + 1e4 * len(everything), s[:, 1:]], 1))
    s = torch.cat(everything)
    for name, c in (("roll, left side up", 6), ("water against the hull, higher on the left", 7)):
        for lo, hi in ((-90, -12), (-12, -6), (-6, -2), (-2, 2), (2, 6), (6, 12), (12, 90)):
            b = s[(s[:, c] >= lo) & (s[:, c] < hi)]
            if len(b):
                print(f"{name} {lo:+d} to {hi:+d} deg: {len(b)} slams, left {share(b[:, 2], b[:, 3])}, by the law {share(b[:, 8], b[:, 9])} %, outward speed "
                      f"{b[:, 4].sum() / b[:, 2].sum():.1f}, {b[:, 5].sum() / b[:, 3].sum():.1f}")
    print(f"ledger: worst gap {max(r['gap'] for rs in runs.values() for r in rs):.1e} kg")


def roll():
    n = 2048
    for angle, across in [(a, 0.0) for a in (0, 5, 10, 15, 20, -15)] + [(0, v) for v in (0.5, 1.0, 2.0, -1.0)]:
        sea, cloud = FlatWater(n, **KW), SprayCloud(HULL, n, SprayCfg(**WEDGE), dtype=torch.float64)
        quat = torch.tensor([[-math.sin(math.radians(angle) / 2), 0.0, 0.0, math.cos(math.radians(angle) / 2)]], **KW).expand(n, 4)
        keel = body_to_world(quat[:1], cloud._keel[None])[0]
        for i in range(8):
            pos = torch.tensor([[0.0, across * i / HZ, 0.1 - 2.0 * i / HZ]], **KW) - keel
            s = BodyState(pos.expand(n, 3), quat, torch.tensor([[0.0, across, -2.0]], **KW).expand(n, 3), torch.zeros(n, 3, **KW))
            cloud.step(s, sea, i / HZ, 1 / HZ)
            if cloud.slam.any():
                left, right, fast_left, fast_right = (v.sum() for v in thrown_left(cloud, s))
                print(f"left side down {angle:+3d} deg, moving left {across:+.1f} m/s, falling 2.0: left {100 * left / (left + right):.0f} %, "
                      f"outward speed {fast_left / left:.1f}, {fast_right / right:.1f} m/s, {cloud.thrown.mean():.1f} kg")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("sail", "table", "roll"))
    p.add_argument("rest", nargs="*")
    p.add_argument("--sea", type=int, default=4)
    p.add_argument("--boats", type=int, default=64)
    p.add_argument("--seconds", type=int, default=60)
    p.add_argument("--spray", default="")
    a, others = p.parse_known_args()
    a.rest += others                                                            # a course may be negative
    if a.what == "sail":
        sail({"course": float(a.rest[0]), "seed": int(a.rest[1]), "file": a.rest[2], "sea": a.sea, "boats": a.boats, "seconds": a.seconds})
    elif a.what == "table":
        table(a.rest, a.spray)
    else:
        roll()


if __name__ == "__main__":
    main()
