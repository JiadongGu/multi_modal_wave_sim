"""Headless check: boats are created, float near their design draft, and nothing goes NaN.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/smoke.py --num_envs 16 --steps 300 [--sea flat]
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

# Our own flags first, then strip them from sys.argv: the launcher re-reads the
# command line internally and rejects flags it does not know.
ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-Float-v0", help="registered task id (usv_lab/tasks/__init__.py)")
ours.add_argument("--num_envs", type=int, default=16)
ours.add_argument("--steps", type=int, default=300, help="policy steps (each is `decimation` physics steps)")
ours.add_argument("--sea", choices=["waves", "flat"], default="waves")
ours.add_argument("--throttle", type=float, default=0.0)
ours.add_argument("--debug", action="store_true")
ours.add_argument("--seed", type=int, default=None, help="fixed seed (parity runs)")
ours.add_argument("--boat", default=None, help="a boat of boats/ or a boat file (docs/BOATS.md); default: our ASV")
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
from usv_lab.boats import with_boat  # noqa: E402

TASK = args.task
launcher_argv, sys.argv = sys.argv, sys.argv[:1]   # Hydra (config loader) reads argv too; give it none
cfg, _ = resolve_task_config(TASK, "")
sys.argv = launcher_argv
cfg = with_boat(cfg, args.boat)
cfg.scene.num_envs = args.num_envs
if args.seed is not None:
    cfg.seed = args.seed
if args.sea == "flat":
    cfg.sea.hs = (1e-6, 1e-6)

with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    u = env.unwrapped
    design_z = cfg.hull.com[2]
    action = torch.tensor([[args.throttle, 0.0]], device=u.device).repeat(u.num_envs, 1)
    from usv_core import ModelContext, world_to_body
    print(f"SMOKE engine mass {u.boat.data.body_mass.torch[0].tolist()}  inertia diag "
          f"{u.boat.data.body_inertia.torch[0, 0, [0, 4, 8]].tolist()}  (hull says {u.geo.mass:.0f} kg, {[round(v) for v in u.geo.inertia()]})",
          flush=True)
    resets = 0
    for i in range(args.steps):
        with torch.inference_mode():
            _, _, terminated, truncated, _ = env.step(action)
        resets += int((terminated | truncated).sum())
        if i % 60 == 0 or i == args.steps - 1:
            s = u.boat_state()
            z = s.pos[:, 2] - design_z
            speed = s.lin_vel_body[:, 0]
            up_z = -world_to_body(s.quat, u._down)[:, 2]
            print(f"SMOKE step {i:4d}  t={u.sim_time:6.2f}s  heave vs design: mean {z.mean():+.3f} m"
                  f" [{z.min():+.3f}, {z.max():+.3f}]  surge {speed.mean():+.2f} m/s"
                  f"  tilt max {torch.rad2deg(torch.arccos(up_z.clamp(-1, 1))).max():5.1f} deg"
                  f"  resets so far {resets}  finite={bool(torch.isfinite(s.pos).all())}", flush=True)
            plot_r = u.plot_position()[:, :2].norm(dim=-1)
            voyage = s.pos[:, :2].norm(dim=-1)
            print(f"   treadmill: max distance from plot centre {plot_r.max():5.1f} m"
                  f"   voyage distance mean {voyage.mean():6.1f} m (max {voyage.max():6.1f})", flush=True)
            if args.debug:
                ctx = ModelContext(t=u.sim_time, dt=u.physics_dt, sea=u.sea, actions=u.actuators.state)
                parts = u.model.parts(s, ctx)
                print("   commands", u.actuators.state.mean(0).tolist(),
                      " | " + "  ".join(f"{k}: F={v.force.mean(0).round(decimals=0).tolist()}" for k, v in parts.items()),
                      flush=True)
    env.close()
print("SMOKE DONE", flush=True)
