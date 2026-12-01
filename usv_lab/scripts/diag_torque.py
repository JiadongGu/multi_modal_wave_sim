"""Does PhysX turn our torque into the spin it should? One known torque, one physics substep, flat water, at rest.

    ./isaaclab.sh -p <repo>/usv_lab/scripts/diag_torque.py

For the ego and the tanker: after settling, set the body's permanent wrench to (its weight up, a known pitch or yaw
torque), take ONE physics step, and compare the change in angular velocity with torque / inertia * dt. Done mid-run
("steady") and again on the first step after a reset ("after reset"), where the spawn kick appears.
"""

import argparse
import sys

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser()
parser.add_argument("--waves", action="store_true")
add_launcher_args(parser)
args = parser.parse_args()

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

import usv_lab.tasks  # noqa: E402,F401
from isaaclab_tasks.utils import resolve_task_config  # noqa: E402

TASK = "Usv-Float-Tanker-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(TASK, "")
sys.argv = launcher_argv
cfg.scene.num_envs = 2
if not args.waves:
    cfg.sea.hs = (1e-6, 1e-6)
cfg.tanker.speed = 0.0
cfg.reset_yaw = (0.0, 0.0)
cfg.terminations.lost_tanker.params["max_distance"] = 1e6


def T(x):
    return x.torch if hasattr(x, "torch") else x


with launch_simulation(cfg, args):
    env = gym.make(TASK, cfg=cfg)
    env.reset()
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    zero = torch.zeros(n, 2, device=dev)
    g = 9.81

    def probe(label):
        for name, body, geo in (("ego", u.boat, u.geo), ("tanker", u.tanker, u.tanker_geo)):
            inertia = torch.tensor(geo.inertia(), device=dev)
            for axis, tau in ((1, 0.001 * geo.mass * geo.cfg.length), (2, 0.001 * geo.mass * geo.cfg.length)):
                w0 = T(body.data.root_com_ang_vel_w).clone()
                force = torch.zeros(n, 1, 3, device=dev)
                force[:, 0, 2] = geo.mass * g
                torque = torch.zeros(n, 1, 3, device=dev)
                torque[:, 0, axis] = tau
                body.permanent_wrench_composer.set_forces_and_torques_index(forces=force, torques=torque, is_global=True)
                u.scene.write_data_to_sim()
                u.sim.step(render=False)
                u.scene.update(u.physics_dt)
                dw = (T(body.data.root_com_ang_vel_w) - w0)[0, axis].item()
                expected = tau / inertia[axis].item() * u.physics_dt
                print(f"TORQUE {'waves' if args.waves else 'flat'} {label:12s} {name:6s} axis {'xyz'[axis]}: torque {tau:,.0f} N m -> d(omega) {dw:+.3e} rad/s, "
                      f"expected {expected:+.3e} (ratio {dw / expected if expected else float('nan'):.2f})", flush=True)
                body.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))

    with torch.inference_mode():
        for _ in range(60):
            env.step(zero)
        probe("steady")
        env.reset()
        probe("after reset")
    env.close()
