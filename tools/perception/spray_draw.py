"""Draw spray on a recording of the boat's camera (spray_record.py), without Isaac: to choose its look, for stills and videos.

    PYTHONPATH=usv_core python3 tools/perception/spray_draw.py RUN BOAT OUT.jpg 16.5,16.6,16.9 [key=value ...]
    PYTHONPATH=usv_core python3 tools/perception/spray_draw.py RUN BOAT OUT.mp4 16.1-17.4 [key=value ...]

Times in seconds: a list gives a sheet, a stretch a video (needs ffmpeg). key: any field of SprayCfg or CameraCfg, "seed", "light=True" (the
setting for training), "text=False" (no line of numbers on the stills), "white" (light on the spray, 0-1; default 0.8, since the plain grey behind
these scenes is not the sky that lights them; None: from the picture).
"""

import ast
import math
import os
import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from usv_core.conventions import BodyState, body_to_world
from usv_core.interference import SprayCfg, SprayCloud
from usv_core.interference_camera import CameraCfg, LensWater, through_spray
from usv_core.spectrum import WaveComponents
from usv_core.waves import SineWaveField

run, boat, out, when = os.path.expanduser(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
opt = {k: ast.literal_eval(v) for k, v in (a.split("=", 1) for a in sys.argv[5:])}
seed, light, text, white = opt.pop("seed", 1), opt.pop("light", False), opt.pop("text", True), opt.pop("white", 0.8)
spray, camera = ({k: v for k, v in opt.items() if k in c.__dataclass_fields__} for c in (SprayCfg, CameraCfg))
if len(spray) + len(camera) != len(opt):
    raise SystemExit(f"unknown setting among {sorted(opt)}")
rec, dev = torch.load(run + "/run.pt", weights_only=False), "cuda" if torch.cuda.is_available() else "cpu"
sea = SineWaveField.from_components(WaveComponents(**{k: v[boat:boat + 1].to(dev) for k, v in rec["waves"].items()}))
states, wind, dt, K, mount = rec["state"][boat].to(dev).float(), rec["wind"][boat:boat + 1].to(dev), rec["dt"], rec["K"], rec["mount"].to(dev)[None]
if "-" in when:
    first, last = (round(float(v) / dt) for v in when.split("-"))
    frames = list(range(first, last))
else:
    frames = [round(float(v) / dt) for v in when.split(",")]
cloud = SprayCloud(rec["hull"], 1, SprayCfg.light(**spray) if light else SprayCfg(**spray), device=dev, seed=seed)
cfg, glass, video, made = CameraCfg(**camera), None, None, []


def distance(name):
    """The recording keeps whole centimetres: smooth its steps where the surface is smooth, not over edges."""
    far = torch.tensor(cv2.imread(name, -1).astype(np.float32) / 100, device=dev)[None]
    up, low = F.max_pool2d(far[None], 7, 1, 3)[0], -F.max_pool2d(-far[None], 7, 1, 3)[0]
    even = F.avg_pool2d(F.pad(far[None], (3, 3, 3, 3), mode="replicate"), 7, 1)[0]
    far = torch.where((up - low) < 0.04 * far.clamp(max=20) + 0.06, even, far)
    return torch.where(far > 654, math.inf, far)


for i in range(max(0, frames[0] - 90), frames[-1] + 1):                                       # 3 s earlier: what is in the air and on the lens
    r = states[i:i + 1]
    s = BodyState(r[:, 1:4], r[:, 4:8], r[:, 8:11], r[:, 11:14])
    cloud.step(s, sea, float(r[0, 0]), dt, wind)
    if bool(cloud.slam[0]):
        print(f"slam at {i * dt:.2f} s, {float(cloud.closing[0]):.1f} m/s")
    arm = body_to_world(s.quat, mount)
    pos, vel = s.pos + arm, s.lin_vel + torch.cross(s.ang_vel, arm, dim=-1)
    name = f"{run}/{boat:02d}/{i:05d}"
    if i not in frames and glass is None and not os.path.exists(name + ".jpg"):
        continue
    if glass is None:
        height, width = cv2.imread(name + ".jpg").shape[:2]
        glass = LensWater(1, K, (width, height), cfg, device=dev, seed=seed)
    glass.step(cloud, pos, r[:, 14:18], vel, dt, wind)
    if i not in frames:
        continue
    rgb = torch.tensor(cv2.imread(name + ".jpg")[..., ::-1].copy(), device=dev)[None]
    view = through_spray(rgb, distance(name + ".png"), pos, r[:, 14:18], K, cloud, vel, glass=glass, sky=None if white is None else torch.full((3,), white))
    picture = view.rgb[0].cpu().numpy()[..., ::-1].copy()
    if out.endswith(".mp4"):
        if video is None:
            video = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(round(1 / dt)), "-i", "-",
                                      "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)
        video.stdin.write(picture.tobytes())
        continue
    if text:
        cv2.putText(picture, f"{i * dt:.2f} s  {float(cloud.in_air()[0]):.1f} kg up, {float(view.lost.mean()) * 100:.0f} % hidden", (6, 16), 0, 0.45, (0, 0, 180), 1, cv2.LINE_AA)
    made.append(picture)
if video is not None:
    video.stdin.close()
    video.wait()
else:
    made += [np.zeros_like(made[0])] * (len(made) % 2)
    cv2.imwrite(out, np.vstack([np.hstack(made[k:k + 2]) for k in range(0, len(made), 2)]), [1, 92])
