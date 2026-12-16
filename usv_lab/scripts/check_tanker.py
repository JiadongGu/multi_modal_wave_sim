"""Checks for the second vessel (docs/ISAAC_TEST_PLAN.md E1-E3, E5, G5, touch, autopilot). Run twice:

    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_tanker.py --sea flat  --out ~/tanker_check
    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_tanker.py --sea waves

flat:  E1 tanker floats at its design draft; E3 treadmill keeps the gap and voyage positions, no IMU jump;
       E5 ego camera depth on the tanker's side = the exact ray-plane distance, and another world's tanker never
       shows; G5 lidar hits the tanker side at the exact range, never the ego's own hull; touching ends the episode.
waves: E2 the tanker's forces read the same sea as its world; the autopilot holds 3 m/s and its heading.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-Float-Tanker-v0")
ours.add_argument("--sea", choices=["flat", "waves"], default="flat")
ours.add_argument("--num_envs", type=int, default=4)
ours.add_argument("--spawn_on_waves", action="store_true", help="tanker starts on the wave surface (TankerCfg)")
ours.add_argument("--out", type=str, default=os.path.expanduser("~/tanker_check"))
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
from usv_core import body_to_world, world_to_body, yaw_of  # noqa: E402

launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(args.task, "")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.reset_yaw = (0.0, 0.0)                                    # every ego faces +x
cfg.terminations.lost_tanker.params["max_distance"] = 1e6     # the ego stays put while the tanker sails off
if args.sea == "flat":
    cfg.sea.hs = (1e-6, 1e-6)
cfg.tanker.spawn_on_waves = args.spawn_on_waves
os.makedirs(args.out, exist_ok=True)
results = []


def check(name, ok, detail):
    results.append((name, ok))
    print(f"CHECK {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def T(x):
    return x.torch if hasattr(x, "torch") else x


with launch_simulation(cfg, args):
    genv = gym.make(args.task, cfg=cfg)
    genv.reset()
    u = genv.unwrapped
    n, dev = u.num_envs, u.device
    ids = torch.arange(n, device=dev)
    zero = torch.zeros(n, 2, device=dev)
    still = torch.zeros(n, 6, device=dev)
    tc = cfg.tanker.hull
    for name, body, geo in (("ego", u.boat, u.geo), ("tanker", u.tanker, u.tanker_geo)):
        print(f"CHECK info {name}: engine mass {T(body.data.body_mass)[0].tolist()} inertia diag "
              f"{T(body.data.body_inertia)[0, 0, [0, 4, 8]].tolist()} (hull says {geo.mass:,.0f} kg, "
              f"{[round(v) for v in geo.inertia()]})", flush=True)

    def run(steps, action=zero):
        for _ in range(steps):
            with torch.inference_mode():
                genv.step(action)

    def settle_render(steps=12):
        for _ in range(steps):
            u.scene.write_data_to_sim()
            u.sim.step(render=True)
            u.scene.update(u.physics_dt)

    def hold_tanker_still():
        with torch.inference_mode():                         # the autopilot's buffers were last written in a step
            u.tanker_autopilot.set(ids, 0.0, yaw_of(T(u.tanker.data.root_link_quat_w)), 0.0)
            u.tanker_actuators.reset(ids)
        u.tanker.write_root_velocity_to_sim_index(root_velocity=still)

    if args.sea == "waves":
        # E2: the tanker's forces read its own world's sea
        t = u.tanker_state()
        xy = t.pos[:, None, :2]
        a = u.fleet["tanker"].sea(u.sea).height(xy, u.sim_time)
        b = u.sea.height(xy, u.sim_time)
        check("E2 tanker reads its world's sea", bool(torch.equal(a, b)),
              f"sea height under each tanker via its group {[round(v, 3) for v in a[:, 0].tolist()]} vs the world sea")
        # autopilot in waves: 55 s, judged on the last 30 s
        heading = u.tanker_autopilot.heading.clone()
        du, dpsi = [], []
        def euler(q):
            x, y, z, w = q.unbind(-1)
            roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
            return torch.rad2deg(roll), torch.rad2deg(pitch)

        for k in range(int(55.0 / u.step_dt)):
            run(1)
            if k % 150 == 0:
                s = u.tanker_state()
                r_, p_ = euler(s.quat)
                e = torch.rad2deg(torch.atan2(torch.sin(heading - yaw_of(s.quat)), torch.cos(heading - yaw_of(s.quat))))
                cmd = u.tanker_actuators.state
                print(f"TRACE t={k * u.step_dt:5.1f}s " + " | ".join(
                    f"w{i}: u {s.lin_vel_body[i, 0]:+.2f} v {s.lin_vel_body[i, 1]:+.2f} head err {e[i]:+6.1f} "
                    f"roll {r_[i]:+5.1f} pitch {p_[i]:+5.1f} r {math.degrees(s.ang_vel_body[i, 2]):+5.2f}d/s "
                    f"cmd {cmd[i, 0]:+.2f},{cmd[i, 1]:+.2f}" for i in range(min(2, n))), flush=True)
            if k * u.step_dt > 25.0:
                s = u.tanker_state()
                du.append((s.lin_vel_body[:, 0] - cfg.tanker.speed).abs())
                e = heading - yaw_of(s.quat)
                dpsi.append(torch.rad2deg(torch.atan2(torch.sin(e), torch.cos(e))).abs())
        du, dpsi = torch.stack(du), torch.stack(dpsi)
        check("autopilot holds speed and heading in waves", float(du.mean()) < 0.2 and float(dpsi.max()) < 3.0,
              f"|speed - {cfg.tanker.speed}| mean {du.mean():.3f} m/s (max {du.max():.3f}); |heading error| max "
              f"{dpsi.max():.2f} deg, mean {dpsi.mean():.2f} deg (Hs {[round(v, 2) for v in u.sea.waves.hs.tolist()]})")
    else:
        # E1: floats at its design draft (at rest, flat water)
        hold_tanker_still()
        run(600)
        z = T(u.tanker.data.root_com_pos_w)[:, 2] - u.scene.env_origins[:, 2]
        err = (z - tc.com[2]).abs().max().item()
        check("E1 tanker floats at its design draft", err < 0.005,
              f"CoM height vs design: worst {err * 1000:.1f} mm over {n} worlds (mass {u.tanker_geo.mass:,.0f} kg)")

        # E3: treadmill with two vessels: both teleported to x = +12 m (beyond the 10 m radius), then one step
        for body in (u.boat, u.tanker):
            pose = T(body.data.root_link_pose_w).clone()
            pose[:, 0] += 12.0 - (T(u.boat.data.root_com_pos_w)[:, 0] - u.scene.env_origins[:, 0])
            body.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            body.write_root_velocity_to_sim_index(root_velocity=still)
        settle_render(4)
        e0, t0, off0 = u.boat_state().pos.clone(), u.tanker_state().pos.clone(), u.sea_offset.clone()
        imu0 = T(u.imu.data.lin_acc_b).clone()
        run(1)
        e1, t1, off1 = u.boat_state().pos.clone(), u.tanker_state().pos.clone(), u.sea_offset.clone()
        imu1 = T(u.imu.data.lin_acc_b).clone()
        rel = ((t1 - e1) - (t0 - e0)).norm(dim=-1).max().item()
        jump = max((e1 - e0).norm(dim=-1).max().item(), (t1 - t0).norm(dim=-1).max().item())
        moved = (off1 - off0)[:, 0]
        check("E3 treadmill with two vessels", bool((moved > 11.9).all()) and rel < 1e-3 and jump < 1e-3
              and (imu1 - imu0).abs().max().item() < 0.05,
              f"offset moved {[round(v, 2) for v in moved.tolist()]} m; gap change {rel * 1000:.3f} mm; voyage jump "
              f"{jump * 1000:.3f} mm; IMU change {(imu1 - imu0).abs().max().item():.4f} m/s^2")

        # layout for the sensors: ego at its plot centre facing +x, tanker broadside 25 m ahead (side at 20 m)
        def layout(tanker_world_xy=None):
            pe = T(u.boat.data.root_link_pose_w).clone()
            pe[:, :2] = u.scene.env_origins[:, :2]
            pe[:, 2] = u.scene.env_origins[:, 2] + cfg.hull.com[2]
            pe[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
            pt = T(u.tanker.data.root_link_pose_w).clone()
            pt[:, 0] = u.scene.env_origins[:, 0] + 25.0
            pt[:, 1] = u.scene.env_origins[:, 1]
            pt[:, 2] = u.scene.env_origins[:, 2] + tc.com[2]
            pt[:, 3:7] = torch.tensor([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)], device=dev)
            if tanker_world_xy is not None:
                pt[1, :2] = tanker_world_xy
            u.boat.write_root_pose_to_sim_index(root_pose=pe, env_ids=ids)
            u.tanker.write_root_pose_to_sim_index(root_pose=pt, env_ids=ids)
            for body in (u.boat, u.tanker):
                body.write_root_velocity_to_sim_index(root_velocity=still)
            settle_render()

        hold_tanker_still()
        layout()
        from isaaclab.sensors import save_images_to_file
        save_images_to_file(T(u.camera.data.output["rgb"]).float() / 255.0, os.path.join(args.out, "ego_camera_rgb.png"))
        # E5: camera depth on the tanker's side vs the exact ray-plane distance
        cam = u.camera
        depth = T(cam.data.output["distance_to_image_plane"])[..., 0]           # [N, H, W]
        K = T(cam.data.intrinsic_matrices)[0]
        q = T(cam.data.quat_w_ros)[0:1]
        c = T(cam.data.pos_w)[0]
        from usv_lab.tasks.usv_env_cfg import HULL_VISUAL
        centre = T(u.tanker.data.root_com_pos_w)[0]
        water_z = u.scene.env_origins[0, 2]
        if HULL_VISUAL == "box":                 # flat side; the backdrop 3 m down hides anything below it
            z_lo, z_hi = max(float(centre[2]) - (tc.draft + tc.freeboard) / 2, float(water_z) - 3.0) + 0.2, \
                float(centre[2]) + (tc.draft + tc.freeboard) / 2 - 0.2

            def half_breadth(local_x):
                return tc.beam / 2
        else:                                    # Wigley: above the waterline the side is vertical, curved in plan
            z_lo, z_hi = float(water_z) + 0.15, float(water_z) + tc.freeboard - 0.15

            def half_breadth(local_x):
                return tc.beam / 2 * (1 - (2 * local_x / tc.length) ** 2)
        face_x = centre[0] - tc.beam / 2                                   # (used by the lidar check below)
        H, W = depth.shape[1:]
        errs = []
        for v in range(H):
            for col in range(W // 2 - 8, W // 2 + 9):
                ray = torch.linalg.solve(K, torch.tensor([col + 0.5, v + 0.5, 1.0], device=dev))
                w = body_to_world(q, ray[None])[0]
                if w[0] <= 1e-6:
                    continue
                d = (centre[0] - tc.beam / 2 - c[0]) / w[0]
                for _ in range(4):                                         # tanker broadside: its x runs along world y
                    hit = c + d * w
                    d = (centre[0] - half_breadth(float(hit[1] - centre[1])) - c[0]) / w[0]
                hit = c + d * w
                if z_lo < float(hit[2]) < z_hi:
                    errs.append(abs(float(depth[0, v, col] - d)))
        worst = max(errs) if errs else float("inf")
        check("E5 camera depth on the tanker side", bool(errs) and worst < 0.02,
              f"{len(errs)} pixels on the tanker's side ({HULL_VISUAL} hull), worst |depth - exact| {worst * 100:.2f} cm, "
              f"median {sorted(errs)[len(errs) // 2] * 100 if errs else float('nan'):.2f} cm")
        before = depth[0].clone()
        # env 1's tanker broadside 12 m in front of env 0's camera, in world coordinates
        layout(tanker_world_xy=torch.stack([c[0] + 12.0 + tc.beam / 2, c[1]]))
        after = T(cam.data.output["distance_to_image_plane"])[0, ..., 0]
        change = (torch.nan_to_num(after, posinf=200.0) - torch.nan_to_num(before, posinf=200.0)).abs().mean().item()
        check("E5 another world's tanker never shows", change < 0.05,
              f"env 0 depth image mean change {change:.4f} m with env 1's tanker 12 m in front of its camera")
        layout()

        # G5: lidar sees the tanker's side at the exact range and never its own hull
        u._next_lidar_time = 0.0
        u.update_lidar()
        hits, rng = u.lidar_hits[0], u.lidar_ranges[0]
        ego = u.boat_state()
        on_face = torch.isfinite(rng) & ((hits[:, 0] - (face_x - u.scene.env_origins[0, 0] + u.sea_offset[0, 0])).abs() < 0.01)
        nearest = float(rng[on_face].min()) if on_face.any() else float("inf")
        rel_h = world_to_body(ego.quat[0:1].expand(hits.shape[0], 4), hits - ego.pos[0])
        own = int((torch.isfinite(rng) & (rel_h[:, 0].abs() <= cfg.hull.length / 2) &
                   (rel_h[:, 1].abs() <= cfg.hull.beam / 2) & (rel_h[:, 2] > -cfg.hull.draft)).sum())
        expected = 25.0 - tc.beam / 2                                   # mount above the CoM: horizontal 20 m
        check("G5 lidar sees the tanker, not its own hull", on_face.any() and abs(nearest - expected / math.cos(math.radians(1))) < 0.01
              and own == 0, f"{int(on_face.sum())} rays on the tanker side, nearest {nearest:.3f} m (expected "
              f"{expected:.3f} m at 0 deg; the nearest channel is 1 deg up: {expected / math.cos(math.radians(1)):.3f}); "
              f"own-hull hits {own}")

        # touch: env 2's tanker placed right on its ego -> that episode ends on the next step, the others do not
        pt = T(u.tanker.data.root_link_pose_w).clone()
        pt[2, :2] = T(u.boat.data.root_link_pose_w)[2, :2]
        u.tanker.write_root_pose_to_sim_index(root_pose=pt, env_ids=ids)
        gap = u.tanker_gap()
        with torch.inference_mode():
            _, _, term, _, _ = genv.step(zero)
        touched = u.termination_manager.get_term("touched_tanker")
        check("touching the tanker ends the episode", bool(term[2]) and bool(touched[2]) and not bool(touched[[0, 1, 3]].any()),
              f"gap {[round(v, 2) for v in gap.tolist()]} m; terminated {term.tolist()}")

    print(f"CHECK SUMMARY {sum(ok for _, ok in results)}/{len(results)} PASS", flush=True)
    genv.close()
