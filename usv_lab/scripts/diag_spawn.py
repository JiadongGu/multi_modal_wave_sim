"""Why does the tanker get kicked at spawn in waves? Per-substep trace of its forces and motion after reset.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/diag_spawn.py --variant level|rest|waves_plane|ego_only

level        the tanker as now: level, at cruise speed, at the wave height under its centre
rest         same, but at rest with the autopilot off (no thrust)
waves_plane  heaved, pitched and rolled to the wave surface under the hull (TankerCfg.spawn_on_waves)
ego_only     the one-boat task in the same sea, for comparison (the ego's known spawn dip)
Prints the first 16 physics substeps (force and torque of each part, angular velocity, roll/pitch) for world 0,
then the worst roll, pitch and yaw rate over the first 2 s across all worlds.
"""

import argparse
import math
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--variant", choices=["level", "rest", "waves_plane", "ego_only"], default="level")
ours.add_argument("--num_envs", type=int, default=4)
mine, rest = ours.parse_known_args()
parser = argparse.ArgumentParser(parents=[ours])
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0], *rest]
for k, v in vars(mine).items():
    setattr(args, k, v)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402
from usv_core import ModelContext  # noqa: E402

TASK = "Usv-Float-v0" if args.variant == "ego_only" else "Usv-Float-Tanker-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(TASK, "")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.reset_yaw = (0.0, 0.0)
cfg.seed = 3
if args.variant != "ego_only":
    cfg.terminations.lost_tanker.params["max_distance"] = 1e6
    if args.variant == "rest":
        cfg.tanker.speed = 0.0
    if args.variant == "waves_plane":
        cfg.tanker.spawn_on_waves = True


def euler(q):
    x, y, z, w = q.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    return torch.rad2deg(roll), torch.rad2deg(pitch)


with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg)
    u = env.unwrapped
    group = u.fleet["ego" if args.variant == "ego_only" else "tanker"]
    model = group.model
    trace = []

    class Recorder:
        """Stands in for the group's model: records each part's wrench for world 0, returns the same total."""

        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def __call__(self, state, ctx: ModelContext):
            parts = self.inner.parts(state, ctx)
            total = None
            for w in parts.values():
                total = w if total is None else type(w)(total.force + w.force, total.torque + w.torque)
            r, p = euler(state.quat[0:1])
            trace.append({"t": ctx.t, "roll": float(r), "pitch": float(p),
                          "w": [round(math.degrees(v), 2) for v in state.ang_vel[0].tolist()],
                          "parts": {k: ([round(v / 1e3, 1) for v in w.force[0].tolist()],
                                        [round(v / 1e3, 1) for v in w.torque[0].tolist()]) for k, w in parts.items()}})
            return total

    group.model = Recorder(model)
    if args.variant == "ego_only":
        u.model = group.model                 # the ego's forces come from env.model in the action term
    env.reset()
    zero = torch.zeros(u.num_envs, 2, device=u.device)
    worst = {"roll": 0.0, "pitch": 0.0, "yaw_rate": 0.0}
    for k in range(60):                                            # 2 s
        with torch.inference_mode():
            env.step(zero)
        s = u.boat_state() if args.variant == "ego_only" else u.tanker_state()
        r, p = euler(s.quat)
        worst["roll"] = max(worst["roll"], float(r.abs().max()))
        worst["pitch"] = max(worst["pitch"], float(p.abs().max()))
        worst["yaw_rate"] = max(worst["yaw_rate"], float(torch.rad2deg(s.ang_vel_body[:, 2]).abs().max()))
    print(f"DIAG variant {args.variant}: world 0, first 16 physics substeps (forces kN, torques kN m, world frame)")
    for row in trace[:16]:
        parts = "  ".join(f"{k}: F {f} T {t}" for k, (f, t) in row["parts"].items())
        print(f"DIAG t={row['t']:.4f}s roll {row['roll']:+6.2f} pitch {row['pitch']:+6.2f} w(deg/s) {row['w']}  {parts}",
              flush=True)
    print(f"DIAG SUMMARY {args.variant}: worst over 2 s, {u.num_envs} worlds: |roll| {worst['roll']:.1f} deg, "
          f"|pitch| {worst['pitch']:.1f} deg, |yaw rate| {worst['yaw_rate']:.1f} deg/s", flush=True)
    env.close()
