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
        # the tanker's real first wrench in waves (diag_spawn D_rest, world 0, t=0), on a level tanker at rest
        t = u.tanker
        w0 = T(t.data.root_com_ang_vel_w).clone()
        geo = u.tanker_geo
        cases = {"vertical only": ((0.0, 0.0, 12746.9e3), (0.0, 0.0, 0.0)),
                 "pitch torque": ((0.0, 0.0, 12746.9e3), (0.0, -16097.6e3, 0.0)),
                 "yaw torque": ((0.0, 0.0, 12746.9e3), (0.0, 0.0, -5571.9e3)),
                 "full first wrench": ((-143.3e3, -97.4e3, 12746.9e3), (286.6e3, -16097.6e3, -5571.9e3))}
        inertia = torch.tensor(geo.inertia(), device=dev)
        for label, (f, tq) in cases.items():
            env.reset()
            w0 = T(t.data.root_com_ang_vel_w).clone()
            print(f"TORQUE state after reset: tanker link pose {[round(v, 4) for v in T(t.data.root_link_pose_w)[0].tolist()]} "
                  f"com pos {[round(v, 3) for v in T(t.data.root_com_pos_w)[0].tolist()]} ang vel {[round(v, 4) for v in w0[0].tolist()]} "
                  f"lin vel {[round(v, 3) for v in T(t.data.root_com_lin_vel_w)[0].tolist()]}", flush=True)
            force = torch.tensor(f, device=dev).expand(n, 1, 3).clone()
            torque = torch.tensor(tq, device=dev).expand(n, 1, 3).clone()
            t.permanent_wrench_composer.set_forces_and_torques_index(forces=force, torques=torque, is_global=True)
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(u.physics_dt)
            dw = (T(t.data.root_com_ang_vel_w) - w0)[0]
            exp = torch.tensor(tq, device=dev) / inertia * u.physics_dt
            print(f"TORQUE replay {label:18s}: d(omega) {[f'{v:+.2e}' for v in dw.tolist()]} rad/s, "
                  f"expected {[f'{v:+.2e}' for v in exp.tolist()]}", flush=True)
        # the env's own step right after a reset: real model, then a model that returns the constant first wrench
        from usv_core import Wrench

        class Const:
            def __init__(self, inner):
                self.inner = inner

            def __getattr__(self, k):
                return getattr(self.inner, k)

            weight_only = False

            def __call__(self, state, ctx):
                nn = state.pos.shape[0]
                if self.weight_only:
                    f = torch.tensor((0.0, 0.0, u.tanker_geo.mass * 9.81), device=dev).expand(nn, 3)
                    return Wrench(f.clone(), torch.zeros(nn, 3, device=dev))
                f = torch.tensor((-143.3e3, -97.4e3, 12746.9e3), device=dev).expand(nn, 3)
                tq = torch.tensor((286.6e3, -16097.6e3, -5571.9e3), device=dev).expand(nn, 3)
                return Wrench(f.clone(), tq.clone())

        real_model = u.fleet["tanker"].model
        for label in ("env.step, real model", "env.step, constant wrench", "env.step, weight only"):
            env.reset()
            u.fleet["tanker"].model = real_model
            if label != "env.step, real model":
                c = Const(real_model)
                c.weight_only = label.endswith("weight only")
                u.fleet["tanker"].model = c
            w0 = T(t.data.root_com_ang_vel_w).clone()
            env.step(zero)
            dw = (T(t.data.root_com_ang_vel_w) - w0)[0]
            print(f"TORQUE {label:26s}: after one policy step (4 substeps) d(omega) "
                  f"{[f'{v:+.2e}' for v in dw.tolist()]} rad/s", flush=True)
    env.close()
