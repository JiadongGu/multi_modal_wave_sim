"""Checks for scripted traffic in the scene (harness step 2). Run twice:

    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_traffic.py --sea waves
    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_traffic.py --sea flat --out ~/traffic_check

waves: K1 every drawn boat sits where usv_core.Traffic says (position, wave-riding height, attitude) for 6 s of
       encounters; K2 after a treadmill jump too; K3 unused slots stay parked under the sea.
flat:  K4 the lidar hits a traffic boat's hull box exactly and nothing else; K5 camera depth on its side = the exact
       ray-hull distance (Wigley side above the waterline); K6 another world's boat never shows in this world's
       camera; K7 touching a boat ends that episode only; K8 the nearest-traffic observation reads the layout.
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--task", default="Usv-Float-Traffic-v0")
ours.add_argument("--sea", choices=["flat", "waves"], default="waves")
ours.add_argument("--num_envs", type=int, default=4)
ours.add_argument("--out", type=str, default=os.path.expanduser("~/traffic_check"))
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
from usv_core import body_to_world, world_to_body  # noqa: E402

launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(args.task, "")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.reset_yaw = (0.0, 0.0)                                    # every ego faces +x
cfg.traffic.count = (cfg.traffic.slots - 1, cfg.traffic.slots - 1)   # one slot always unused (K3)
if args.sea == "flat":
    cfg.sea.hs = (1e-6, 1e-6)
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
    tr, th = u.traffic, cfg.traffic.hull
    com_z = th.com[2]

    def run(steps, action=zero):
        for _ in range(steps):
            with torch.inference_mode():
                genv.step(action)

    def settle_render(steps=12):
        for _ in range(steps):
            u.scene.write_data_to_sim()
            u.sim.step(render=True)
            u.scene.update(u.physics_dt)

    def drawn_vs_table():
        """Worst (horizontal, vertical [m], attitude [rad]) gap between drawn bodies and the table, active slots."""
        pos3, quat = tr.pose(u.sea, u.sim_time)
        dxy = dz = dq = 0.0
        for k, body in enumerate(u.traffic_bodies):
            on = tr.active[:, k]
            if not bool(on.any()):
                continue
            p = T(body.data.root_link_pose_w)
            voyage = p[:, :2] - u.scene.env_origins[:, :2] + u.sea_offset[:, :2]
            dxy = max(dxy, (voyage - pos3[:, k, :2]).norm(dim=-1)[on].max().item())
            dz = max(dz, (p[:, 2] - u.scene.env_origins[:, 2] - com_z - pos3[:, k, 2]).abs()[on].max().item())
            # rotation between the two (x, y, z, w) quaternions, in float64: acos(dot) in float32 cannot resolve
            # angles below ~0.04 deg (bug_log 2026-12-01), so take 2 atan2(|vector part|, |w|) of q_drawn * conj(q_table)
            a, b = p[:, 3:7].double(), quat[:, k].double()
            av, aw, bv, bw = a[:, :3], a[:, 3], -b[:, :3], b[:, 3]
            rel_v = aw[:, None] * bv + bw[:, None] * av + torch.cross(av, bv, dim=-1)
            rel_w = aw * bw - (av * bv).sum(-1)
            ang = 2 * torch.atan2(rel_v.norm(dim=-1), rel_w.abs())
            dq = max(dq, ang[on].max().item())
        return dxy, dz, dq

    if args.sea == "waves":
        worst = [0.0, 0.0, 0.0]
        start = tr.pos.clone()
        for _ in range(180):                                          # 6 s
            run(1)
            worst = [max(a, b) for a, b in zip(worst, drawn_vs_table())]
        travelled = (tr.pos - start).norm(dim=-1)[tr.active]
        heave = tr.pose(u.sea, u.sim_time)[0][..., 2][tr.active]
        check("K1 drawn boats follow the traffic table in waves",
              worst[0] < 1e-3 and worst[1] < 1e-3 and worst[2] < 1e-3 and bool((travelled > 15.0).all()),
              f"worst horizontal {worst[0] * 1000:.3f} mm, vertical {worst[1] * 1000:.3f} mm, attitude "
              f"{math.degrees(worst[2]):.4f} deg over 6 s; boats travelled {travelled.min():.1f}-{travelled.max():.1f} m; "
              f"wave height under them now {heave.min():+.2f} to {heave.max():+.2f} m")

        # K2: treadmill jump: the ego teleported to x = +12 m (beyond the 10 m radius), then one step
        pe = T(u.boat.data.root_link_pose_w).clone()
        pe[:, 0] += 12.0 - (T(u.boat.data.root_com_pos_w)[:, 0] - u.scene.env_origins[:, 0])
        u.boat.write_root_pose_to_sim_index(root_pose=pe, env_ids=ids)
        u.boat.write_root_velocity_to_sim_index(root_velocity=still)
        off0, v0 = u.sea_offset.clone(), tr.pos.clone()
        run(1)
        moved = (u.sea_offset - off0)[:, 0]
        step_len = (tr.pos - v0).norm(dim=-1)[tr.active]
        expect = tr.speed[tr.active] * u.step_dt
        dxy, dz, dq = drawn_vs_table()
        check("K2 treadmill jump moves drawn traffic with the world, not in the sea",
              bool((moved > 11.9).all()) and dxy < 1e-3 and dz < 1e-3 and (step_len - expect).abs().max().item() < 1e-4,
              f"offset moved {[round(v, 2) for v in moved.tolist()]} m; drawn vs table {dxy * 1000:.3f} mm; voyage step "
              f"= speed x dt within {(step_len - expect).abs().max().item() * 1000:.4f} mm")

        parked = [T(b.data.root_link_pose_w)[:, 2] - u.scene.env_origins[:, 2] for b in u.traffic_bodies]
        unused = [(k, w) for k in range(tr.max_vessels) for w in range(n) if not bool(tr.active[w, k])]
        low = all(float(parked[k][w]) < -50.0 for k, w in unused)
        check("K3 unused slots stay parked under the sea", bool(unused) and low,
              f"{len(unused)} unused slot(s); heights {[round(float(parked[k][w]), 1) for k, w in unused][:6]} m")
    else:
        def layout(other_world_xy=None):
            """Ego at its plot centre facing +x; traffic slot 0 broadside, centre 20 m ahead, stopped; others off."""
            pe = T(u.boat.data.root_link_pose_w).clone()
            pe[:, :2] = u.scene.env_origins[:, :2]
            pe[:, 2] = u.scene.env_origins[:, 2] + cfg.hull.com[2]
            pe[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
            u.boat.write_root_pose_to_sim_index(root_pose=pe, env_ids=ids)
            u.boat.write_root_velocity_to_sim_index(root_velocity=still)
            u.sea_offset[:] = 0.0
            tr.active[:] = False
            pos = torch.tensor([[20.0, 0.0]], device=dev).repeat(n, 1)
            if other_world_xy is not None:                           # world 1's boat, given in world coordinates
                pos[1] = other_world_xy - u.scene.env_origins[1, :2]
            tr.set_steady_rows(ids, 0, pos, math.pi / 2, 0.0, length=th.length, beam=th.beam, deck=th.freeboard,
                               ride=True)
            u.draw_traffic(None, u.sim_time)
            settle_render()

        layout()
        from isaaclab.sensors import save_images_to_file
        save_images_to_file(T(u.camera.data.output["rgb"]).float() / 255.0, os.path.join(args.out, "ego_camera_rgb.png"))

        # K4: lidar. Every hit near the boat lies on its hull box (side face at x = 18 m, or its top), some on the side.
        u._next_lidar_time = 0.0
        u.update_lidar()
        hits, rng = u.lidar_hits[0], u.lidar_ranges[0]
        ego = u.boat_state()
        face = 20.0 - th.beam / 2
        near = torch.isfinite(rng) & ((hits[:, 0] - 20.0).abs() <= th.beam / 2 + 0.05) & (hits[:, 1].abs() <= th.length / 2 + 0.05) & (hits[:, 2] > 0.05)     # above the water
        on_side = near & ((hits[:, 0] - face).abs() < 0.01)
        on_top = near & ((hits[:, 2] - th.freeboard).abs() < 0.01)
        stray = int((near & ~on_side & ~on_top).sum())
        rel_h = world_to_body(ego.quat[0:1].expand(hits.shape[0], 4), hits - ego.pos[0])
        own = int((torch.isfinite(rng) & (rel_h[:, 0].abs() <= cfg.hull.length / 2) &
                   (rel_h[:, 1].abs() <= cfg.hull.beam / 2) & (rel_h[:, 2] > -cfg.hull.draft)).sum())
        check("K4 lidar hits the traffic hull box exactly", int(on_side.sum()) > 0 and stray == 0 and own == 0,
              f"{int(on_side.sum())} hits on the side face (x = {face:.1f} m within 1 cm), {int(on_top.sum())} on top, "
              f"{stray} elsewhere on the boat, {own} on the ego's own hull")

        # K5: camera depth on the boat's side vs the exact ray-hull distance (Wigley: vertical side, curved in plan)
        cam = u.camera
        depth = T(cam.data.output["distance_to_image_plane"])[..., 0]
        K = T(cam.data.intrinsic_matrices)[0]
        q = T(cam.data.quat_w_ros)[0:1]
        c = T(cam.data.pos_w)[0]
        centre = T(u.traffic_bodies[0].data.root_link_pose_w)[0, :3]
        water_z = float(u.scene.env_origins[0, 2])
        z_lo, z_hi = water_z + 0.15, water_z + th.freeboard - 0.15
        H, W = depth.shape[1:]
        errs = []
        for v in range(H):
            for col in range(W // 2 - 8, W // 2 + 9):
                ray = torch.linalg.solve(K, torch.tensor([col + 0.5, v + 0.5, 1.0], device=dev))
                w = body_to_world(q, ray[None])[0]
                if w[0] <= 1e-6:
                    continue
                d = (centre[0] - th.beam / 2 - c[0]) / w[0]
                for _ in range(4):                                     # broadside: the boat's x runs along world y
                    hit = c + d * w
                    half = th.beam / 2 * (1 - (2 * float(hit[1] - centre[1]) / th.length) ** 2)
                    d = (centre[0] - half - c[0]) / w[0]
                hit = c + d * w
                if z_lo < float(hit[2]) < z_hi and abs(float(hit[1] - centre[1])) < th.length / 2 - 1.0:
                    errs.append(abs(float(depth[0, v, col] - d)))
        worst = max(errs) if errs else float("inf")
        med = sorted(errs)[len(errs) // 2] if errs else float("nan")
        check("K5 camera depth on the traffic boat's side", bool(errs) and worst < 0.02,
              f"{len(errs)} pixels on its side, worst |depth - exact| {worst * 100:.2f} cm, median {med * 100:.2f} cm")

        # K6: world 1's boat broadside 10 m in front of world 0's camera, in world coordinates
        before = depth[0].clone()
        layout(other_world_xy=torch.stack([c[0] + 10.0 + th.beam / 2, c[1]]))
        after = T(cam.data.output["distance_to_image_plane"])[0, ..., 0]
        change = (torch.nan_to_num(after, posinf=200.0) - torch.nan_to_num(before, posinf=200.0)).abs().mean().item()
        check("K6 another world's traffic never shows", change < 0.05,
              f"world 0 depth image mean change {change:.4f} m with world 1's boat 10 m in front of its camera")
        layout()

        # K8: the observation reads boat 0 dead ahead at 20 m, keeping pace (all still)
        obs = u.observation_manager.compute_group("policy")
        o = obs[0, -10:].tolist()
        ok8 = abs(o[0] - 1.0) < 0.01 and abs(o[1]) < 0.01 and abs(o[2]) < 0.02 and abs(o[3]) < 0.02 and abs(o[4] - 1.0) < 0.01 \
            and abs(o[5] - 5.0) < 1e-6 and abs(o[9] - 5.0) < 1e-6
        check("K8 nearest-traffic observation", ok8, f"world 0: {[round(x, 3) for x in o]} (expect 1, 0, 0, 0, 1 then "
              f"5, 0, 0, 0, 5 for the empty second entry)")

        # K7: world 2's boat right on its ego -> that episode ends on the next step, the others do not
        pos = tr.pos.clone()
        pos[2] = u.boat_state().pos[2, :2]
        tr.pos[:] = pos
        gap = u.traffic_gap()
        with torch.inference_mode():
            _, _, term, _, _ = genv.step(zero)
        hit = u.termination_manager.get_term("hit_traffic")
        check("K7 touching a traffic boat ends that episode", bool(term[2]) and bool(hit[2]) and not bool(hit[[0, 1, 3]].any()),
              f"gap {[round(v, 2) for v in gap.tolist()]} m; terminated {term.tolist()}")

    print(f"CHECK SUMMARY {sum(ok for _, ok in results)}/{len(results)} PASS", flush=True)
    genv.close()
