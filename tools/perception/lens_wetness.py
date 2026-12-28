"""How wet the ASV camera's glass gets from rain and splash, by wind, heading and motion.

    PYTHONPATH=usv_core:usv_lab python3 tools/perception/lens_wetness.py table [--boats 32] [--seconds 30] [--seed 3] [--drops noise]
    PYTHONPATH=usv_core:usv_lab python3 tools/perception/lens_wetness.py film RUN BOAT OUT.mp4 [--rain 10] [--first 12] [--last 41] [--sky 0.8] [--drops noise]

table: share of the 90 degree picture under water after so many seconds on a glass that was dry, mean over the boats (+- standard error), for wind
12 m/s at 10 m (10 at the camera) from ahead, 45, 90, 135 and 180 degrees; still, 3 m/s on flat water, and 3 m/s in sea states 3 and 4 with waves that run
with the wind (motion of usv_core/tests/sim6dof.py); splash alone, rain of 2 and 10 mm/h alone, and both. The splash is the real SprayCloud on the
ASV in that wind.
film: a recording (spray_record.py) as it is beside the same with rain and splash, with arrows for heading and wind (needs ffmpeg and OpenCV).
--sky: paint a sky with that share of clouds over the recorded one (its dome lies on its side in Isaac: the pole of the picture is on the horizon).
"""

import argparse
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "usv_core"), str(ROOT / "usv_lab"), str(ROOT / "usv_core" / "tests")]

from usv_core import (AddedMassCfg, Autopilot, AutopilotCfg, BodyState, DampingCfg, HullGeometry, SineWaveField, body_to_world,  # noqa: E402
                      cruise_command, quat_from_euler, sea_state)
from usv_core.conventions import quat_to_matrix  # noqa: E402
from usv_core.interference import SprayCfg, SprayCloud  # noqa: E402
from usv_core.interference_camera import CameraCfg, LensWater, through_spray  # noqa: E402

AT_CAMERA = 0.83                                        # wind 1.55 m up / at 10 m


def quat_mul(a, b):
    (ax, ay, az, aw), (bx, by, bz, bw) = a.unbind(-1), b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def camera(state, mount, tilt):
    """Place, direction and speed of the camera: the boat's turning moves it too."""
    arm = body_to_world(state.quat, mount.to(state.pos))
    return state.pos + arm, quat_mul(state.quat, tilt.to(state.quat)), state.lin_vel + torch.cross(state.ang_vel, arm, dim=-1)


def share(glass, quat, wide=320, high=180):
    """[N] share of the picture under water."""
    n, dev = glass.num_boats, glass.device
    none = SimpleNamespace(pos=torch.zeros(n, 1, 3, device=dev), vel=torch.zeros(n, 1, 3, device=dev), radius=torch.zeros(n, 1, device=dev),
                           drop=torch.full((n, 1), 1e-3, device=dev), depth=lambda: torch.zeros(n, 1, device=dev))
    grey = torch.full((n, high, wide, 3), 128, dtype=torch.uint8, device=dev)
    return through_spray(grey, torch.full((n, high, wide), 30.0, device=dev), torch.zeros(n, 3, device=dev), quat.float(),
                         torch.tensor([[glass.lens[0], 0, glass.lens[2]], [0, glass.lens[1], glass.lens[3]], [0, 0, 1.0]]), none, glass=glass).wet.mean((1, 2))


def table(a):
    from sim6dof import KW, THRUST, Boats
    from usv_lab.asv import BOW, COM, SENSORS, AsvHull, in_body

    hull = AsvHull(shape="wigley", length=6.10, beam=2.72, draft=0.60, freeboard=0.40, bow_freeboard=BOW, columns=(8, 4), com=COM)
    place, down, _ = SENSORS["camera"]
    n, zero = a.boats, torch.zeros(a.boats)
    mount, tilt = torch.tensor(in_body(place)).expand(n, 3), quat_from_euler(zero, zero + math.radians(down), zero)
    K = torch.tensor([[160.0, 0.0, 160.0], [0.0, 160.0, 90.0], [0.0, 0.0, 1.0]])
    rains = {"splash": None, "rain 2": 2.0, "rain 10": 10.0, "both, 2": 2.0, "both, 10": 10.0}
    print(f"{n} boats, {a.seconds} s, seed {a.seed}, drops {a.drops}; share of the picture under water, %")
    print(f"{'boat':26s}{'wind from':>10s}" + "".join(f"{k:>14s}" for k in rains) + "   slams a minute")
    for sea_code, speed, name in ((0, 0.0, "still, flat water"), (0, 3.0, "3 m/s, flat water"), (3, 3.0, "3 m/s, sea state 3"), (4, 3.0, "3 m/s, sea state 4")):
        for off in (0, 45, 90, 135, 180):
            sea = SineWaveField(sea_state(sea_code, period="wind"), n, dtype=torch.float64, seed=a.seed) if sea_code else None
            way = sea.waves.heading.to(torch.float64) if sea else torch.zeros(n, **KW)              # where wind and waves go
            psi = way + math.pi - math.radians(off)                                                 # wind so far to the left of ahead
            boat = Boats(n, psi, torch.full((n,), speed, **KW), hull=hull, added_mass=AddedMassCfg())
            boat.sea = sea or boat.sea
            pilot = Autopilot(n, AutopilotCfg(speed_gain=0.5, speed_integral=0.05, heading_gain=3.0, yaw_rate_gain=1.0), dtype=torch.float64)
            pilot.speed[:], pilot.heading[:] = speed, psi
            pilot.feedforward[:] = cruise_command(HullGeometry(hull), DampingCfg(), THRUST, speed) if speed else 0.0
            wind = 12.0 * AT_CAMERA * torch.stack([way.cos(), way.sin()], -1)
            cloud = SprayCloud(hull, n, SprayCfg.light(), dtype=torch.float64, seed=a.seed) if sea else None
            still = SimpleNamespace(pos=torch.zeros(n, 1, 3), vel=torch.zeros(n, 1, 3), radius=torch.zeros(n, 1), drop=torch.full((n, 1), 1e-3), depth=lambda: torch.zeros(n, 1))
            glass = {k: LensWater(n, K, (320, 180), CameraCfg.weather(a.drops), seed=a.seed) for k in rains}
            for i in range(round((10 + a.seconds) * 30) if sea else a.seconds * 30):
                if sea or i == 0:
                    boat.step(lambda s: pilot(s, 1 / 30))
                if cloud:
                    cloud.step(boat.state, sea, boat.t, 1 / 30, wind)
                if sea and i < 300:                                                                 # the boats settle into the sea, the glass is dry
                    continue
                pos, quat, vel = camera(boat.state, mount, tilt)
                for k, g in glass.items():
                    g.step(still if k.startswith("rain") or not cloud else cloud, pos if cloud else torch.zeros(n, 3), quat, vel.float(), 1 / 30, wind.float(), rains[k])
            cells = []
            for g in glass.values():
                s = share(g, quat) * 100
                cells.append(f"{float(s.mean()):5.1f} +-{float(s.std()) / n ** 0.5:4.1f}")
            print(f"{name:26s}{off:>10d}" + "".join(f"{c:>14s}" for c in cells) + (f"{float(cloud.slams.double().mean()) / (10 + a.seconds) * 60:12.1f}" if cloud else f"{0:12d}"), flush=True)


def film(a):
    import cv2
    import numpy as np

    from usv_core.spectrum import WaveComponents

    b, dev = a.boat, "cuda" if torch.cuda.is_available() else "cpu"
    rec = torch.load(a.run + "/run.pt", weights_only=False)
    sea = SineWaveField.from_components(WaveComponents(**{k: v[b:b + 1].to(dev) for k, v in rec["waves"].items()}))
    states, wind, dt, K, mount = rec["state"][b].to(dev).float(), rec["wind"][b:b + 1].to(dev), rec["dt"], rec["K"], rec["mount"].to(dev)[None]
    cloud, glass, video = SprayCloud(rec["hull"], 1, SprayCfg(), device=dev, seed=a.seed), None, None
    first, last = round(a.first / dt), round(a.last / dt)
    if a.sky is not None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("sky", ROOT / "usv_lab" / "usv_lab" / "tasks" / "sky.py")
        sky = importlib.util.module_from_spec(spec)
        sys.modules["sky"] = sky
        spec.loader.exec_module(sky)
        dome = sky.sky_image(sky.SkyCfg(clouds=a.sky, sun_elev=50.0, brightness=0.8))[0][..., ::-1]
    for i in range(max(0, first - 90), last):
        r = states[i:i + 1]
        s = BodyState(r[:, 1:4], r[:, 4:8], r[:, 8:11], r[:, 11:14])
        cloud.step(s, sea, float(r[0, 0]), dt, wind)
        if i < first:
            continue
        arm = body_to_world(s.quat, mount)
        pos, vel, name = s.pos + arm, s.lin_vel + torch.cross(s.ang_vel, arm, dim=-1), f"{a.run}/{b:02d}/{i:05d}"
        clean = cv2.imread(name + ".jpg")
        h, w = clean.shape[:2]
        glass = glass or LensWater(1, K, (w, h), CameraCfg.weather(a.drops), device=dev, seed=a.seed)
        glass.step(cloud, pos, r[:, 14:18], vel, dt, wind, a.rain)
        far = torch.tensor(cv2.imread(name + ".png", -1).astype(np.float32) / 100, device=dev)[None]
        if a.sky is not None:
            x, y = np.meshgrid((np.arange(w) + 0.5 - float(K[0, 2])) / float(K[0, 0]), (np.arange(h) + 0.5 - float(K[1, 2])) / float(K[1, 1]))
            ray = np.stack([np.ones_like(x), -x, -y], -1) @ quat_to_matrix(r[:, 14:18])[0].cpu().numpy().T
            u = (np.arctan2(ray[..., 1], ray[..., 0]) / (2 * np.pi) % 1).astype(np.float32) * dome.shape[1]
            v = (0.5 - np.arctan2(ray[..., 2], np.hypot(ray[..., 0], ray[..., 1])) / np.pi).astype(np.float32) * dome.shape[0]
            clean = np.where((far[0].cpu().numpy() > 654)[..., None], cv2.remap(dome.copy(), u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP), clean)
        rgb = torch.tensor(clean[..., ::-1].copy(), device=dev)[None]
        view = through_spray(rgb, torch.where(far > 654, math.inf, far), pos, r[:, 14:18], K, cloud, vel, glass=glass)
        wet = view.rgb[0].cpu().numpy()[..., ::-1].copy()
        row = quat_to_matrix(s.quat)[0, :, 0]
        ahead, blow = math.atan2(float(row[1]), float(row[0])), math.atan2(float(wind[0, 1]), float(wind[0, 0]))
        c, up = (w - 70, 70), lambda angle, long: np.array([-math.sin(angle), -math.cos(angle)]) * long        # seen from above, the bow up
        cv2.circle(wet, c, 56, (40, 40, 40), -1, cv2.LINE_AA)
        for angle, long, colour, wide in ((0.0, 44, (255, 255, 255), 3), (blow - ahead, 40, (60, 190, 255), 3)):
            v = up(angle, long)
            cv2.arrowedLine(wet, tuple(int(q) for q in np.array(c) - v), tuple(int(q) for q in np.array(c) + v), colour, wide, cv2.LINE_AA, 0, 0.3)
        cv2.rectangle(wet, (0, h - 34), (w, h), (30, 30, 30), -1)
        from_ = math.degrees((blow - ahead + math.pi + math.pi) % (2 * math.pi) - math.pi)
        cv2.putText(wet, f"rain {a.rain:g} mm/h, wind {float(wind.norm()):.0f} m/s from {abs(from_):3.0f} deg {'left' if from_ > 0 else 'right'} of the bow, {float(view.wet.mean()) * 100:2.0f} % under water",
                    (10, h - 11), 0, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(wet, "bow", (w - 130, 30), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(wet, "wind", (w - 130, 50), 0, 0.5, (60, 190, 255), 1, cv2.LINE_AA)
        picture = np.hstack([clean, wet])
        if video is None:
            video = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{2 * w}x{h}", "-r", str(round(1 / dt)), "-i", "-",
                                      "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
        video.stdin.write(picture.tobytes())
        if (i - first) % 60 == 0:
            print(f"FILM {i * dt:.1f} s, wind from {from_:.0f} deg, {float(view.wet.mean()) * 100:.1f} % under water, spray takes {float(view.lost.mean()) * 100:.1f} %", flush=True)
            cv2.imwrite(f"{a.out[:-4]}_{i:05d}.jpg", picture, [1, 90])
    video.stdin.close()
    raise SystemExit(video.wait())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    does = p.add_subparsers(dest="do", required=True)
    t, f = does.add_parser("table"), does.add_parser("film")
    t.add_argument("--boats", type=int, default=32)
    t.add_argument("--seconds", type=int, default=30)
    f.add_argument("run"), f.add_argument("boat", type=int), f.add_argument("out")
    f.add_argument("--rain", type=float, default=10.0)
    f.add_argument("--sky", type=float, default=None)
    f.add_argument("--first", type=float, default=12.0)
    f.add_argument("--last", type=float, default=41.0)
    for q in (t, f):
        q.add_argument("--seed", type=int, default=3)
        q.add_argument("--drops", default="tracked", choices=("tracked", "noise"))
    a = p.parse_args()
    {"table": table, "film": film}[a.do](a)
