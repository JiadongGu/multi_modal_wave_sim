"""Checks for obstacles in the scene (docs/ISAAC_TEST_PLAN.md F, G2), flat water, Usv-Float-Obstacles-v0:

    ./isaaclab.sh -p <repo>/usv_lab/scripts/check_objects.py --out ~/objects_check

F1  every active slot is drawn where the WorldObjects table says (< 1 mm); unused slots are parked far below
F2  the treadmill carries obstacles with the boat: table (voyage) positions unchanged, drawn positions moved back
G2  a pillar 15 m ahead: lidar range and camera depth both equal the exact ray-cylinder distance (lidar 1 cm, camera 2 cm)
F4  another world's pillar placed in front of world 0's camera never shows in it
F5  touching an obstacle ends that episode only
"""

import argparse
import math
import os
import sys

from isaaclab.app import add_launcher_args, launch_simulation

ours = argparse.ArgumentParser(add_help=False)
ours.add_argument("--num_envs", type=int, default=4)
ours.add_argument("--out", type=str, default=os.path.expanduser("~/objects_check"))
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
from usv_core import body_to_world  # noqa: E402

TASK = "Usv-Float-Obstacles-v0"
launcher_argv, sys.argv = sys.argv, sys.argv[:1]
cfg, _ = resolve_task_config(TASK, "")
sys.argv = launcher_argv
cfg.scene.num_envs = args.num_envs
cfg.sea.hs = (1e-6, 1e-6)
cfg.reset_yaw = (0.0, 0.0)
cfg.obstacles.count = (6, 6)
os.makedirs(args.out, exist_ok=True)
results = []


def check(name, ok, detail):
    results.append((name, ok))
    print(f"CHECK {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)


def T(x):
    return x.torch if hasattr(x, "torch") else x


with launch_simulation(cfg, args):
    from isaaclab.sensors import save_images_to_file

    env = gym.make(TASK, cfg=cfg)
    env.reset()
    u = env.unwrapped
    n, dev = u.num_envs, u.device
    ids = torch.arange(n, device=dev)
    zero = torch.zeros(n, 2, device=dev)
    o = u.objects

    def run(steps):
        for _ in range(steps):
            with torch.inference_mode():
                env.step(zero)

    def settle_render(steps=12):
        for _ in range(steps):
            u.scene.write_data_to_sim()
            u.sim.step(render=True)
            u.scene.update(u.physics_dt)

    def drawn_plot(k):
        return T(u.obstacle_bodies[k].data.root_link_pos_w) - u.scene.env_origins

    run(2)
    # F1
    worst, parked_ok = 0.0, True
    for k in range(len(u.obstacle_bodies)):
        p = drawn_plot(k)
        on = o.active[:, k]
        want = o.a[:, k] - u.sea_offset[:, :2]
        if on.any():
            worst = max(worst, (p[on, :2] - want[on]).norm(dim=-1).max().item())
        if (~on).any():
            parked_ok &= bool((p[~on, 2] < -50).all())
    check("F1 obstacles drawn where the table says", worst < 1e-3 and parked_ok,
          f"worst horizontal error {worst * 1000:.3f} mm over {int(o.active.sum())} active slots; unused parked: {parked_ok}")

    # F2: teleport the boat 12 m out, one step: the treadmill moves it (and the obstacles) back
    pose = T(u.boat.data.root_link_pose_w).clone()
    pose[:, 0] = u.scene.env_origins[:, 0] + 12.0
    pose[:, 1] = u.scene.env_origins[:, 1]
    u.boat.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.boat.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
    settle_render(4)
    table0, off0, drawn0 = o.a.clone(), u.sea_offset.clone(), torch.stack([drawn_plot(k) for k in range(o.max_shapes)], 1)
    run(1)
    table1, off1, drawn1 = o.a.clone(), u.sea_offset.clone(), torch.stack([drawn_plot(k) for k in range(o.max_shapes)], 1)
    moved = (off1 - off0)[:, 0]
    shift = (drawn1 - drawn0)[..., 0][o.active]
    check("F2 treadmill carries the obstacles", bool(torch.equal(table0, table1)) and bool((moved > 11.9).all())
          and (shift + moved.repeat_interleave(o.active.sum(1))).abs().max().item() < 1e-3,
          f"world offset moved {[round(v, 2) for v in moved.tolist()]} m; table unchanged; drawn obstacles moved back by the same")

    # G2: only slot 0 (pillar, r 1.5 m), 15 m ahead of every boat; boat at its plot centre facing +x
    slot = u.obstacle_slots[0]
    with torch.inference_mode():
        o.active[:] = False
        o.active[:, 0] = True
        o.a[:, 0] = u.sea_offset[:, :2] + torch.tensor([15.0, 0.0], device=dev)
        o.yaw[:, 0] = 0.0
    pose = T(u.boat.data.root_link_pose_w).clone()
    pose[:, :2] = u.scene.env_origins[:, :2]
    pose[:, 2] = u.scene.env_origins[:, 2] + cfg.hull.com[2]
    pose[:, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev)
    u.boat.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    u.boat.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=dev))
    u.place_obstacle_bodies(ids)
    settle_render()
    save_images_to_file(T(u.camera.data.output["rgb"]).float() / 255.0, os.path.join(args.out, "pillar_ahead_rgb.png"))
    u._next_lidar_time = 0.0
    u.update_lidar()
    ego = u.boat_state()
    centre = o.a[0, 0]
    hits, rng = u.lidar_hits[0], u.lidar_ranges[0]
    on_pillar = torch.isfinite(rng) & (((hits[:, :2] - centre).norm(dim=-1) - slot.radius).abs() < 0.02)
    mount = ego.pos[0] + body_to_world(ego.quat[0:1], torch.tensor([cfg.lidar.mount], device=dev))[0]
    errs_l = []
    for i in on_pillar.nonzero().flatten().tolist():
        d = (hits[i] - mount) / rng[i]
        oc = mount[:2] - centre
        a2, b2, c2 = (d[:2] ** 2).sum(), 2 * (oc * d[:2]).sum(), (oc ** 2).sum() - slot.radius ** 2
        t = (-b2 - torch.sqrt(b2 * b2 - 4 * a2 * c2)) / (2 * a2)
        errs_l.append(abs(float(t - rng[i])))
    cam = u.camera
    depth = T(cam.data.output["distance_to_image_plane"])[0, ..., 0]
    K, q, c = T(cam.data.intrinsic_matrices)[0], T(cam.data.quat_w_ros)[0:1], T(cam.data.pos_w)[0]
    centre_w = centre - u.sea_offset[0, :2] + u.scene.env_origins[0, :2]
    water_z = float(u.scene.env_origins[0, 2])
    errs_c = []
    H, W = depth.shape
    for v in range(H):
        for col in range(W // 2 - 6, W // 2 + 7):
            ray = torch.linalg.solve(K, torch.tensor([col + 0.5, v + 0.5, 1.0], device=dev))
            w = body_to_world(q, ray[None])[0]
            oc = c[:2] - centre_w
            a2, b2, c2 = (w[:2] ** 2).sum(), 2 * (oc * w[:2]).sum(), (oc ** 2).sum() - slot.radius ** 2
            disc = b2 * b2 - 4 * a2 * c2
            if disc <= 0:
                continue
            t = (-b2 - torch.sqrt(disc)) / (2 * a2)
            z = float(c[2] + t * w[2])
            if water_z - 2.8 < z < water_z + slot.top - 0.2 and t > 0:
                errs_c.append(abs(float(depth[v, col] - t)))
    worst_l = max(errs_l) if errs_l else float("inf")
    worst_c = max(errs_c) if errs_c else float("inf")
    check("G2 lidar and camera both measure the pillar exactly", worst_l < 0.01 and worst_c < 0.02,
          f"lidar: {len(errs_l)} rays on the pillar, worst {worst_l * 100:.2f} cm; camera: {len(errs_c)} pixels, worst "
          f"{worst_c * 100:.2f} cm (exact ray-cylinder distance)")

    # F4: env 1's pillar 10 m in front of env 0's camera, in world coordinates
    before = torch.nan_to_num(depth.clone(), posinf=200.0)
    with torch.inference_mode():
        o.a[1, 0] = (c[:2] + torch.tensor([10.0, 0.0], device=dev)) - u.scene.env_origins[1, :2] + u.sea_offset[1, :2]
    u.place_obstacle_bodies(ids)
    settle_render()
    after = torch.nan_to_num(T(cam.data.output["distance_to_image_plane"])[0, ..., 0], posinf=200.0)
    change = (after - before).abs().mean().item()
    check("F4 another world's obstacle never shows", change < 0.05,
          f"world 0 depth mean change {change:.4f} m with world 1's pillar 10 m in front of its camera")

    # F5: world 2's pillar placed on its boat -> that episode ends, the others do not
    with torch.inference_mode():
        o.a[:, 0] = u.sea_offset[:, :2] + torch.tensor([15.0, 0.0], device=dev)
        o.a[2, 0] = u.boat_state().pos[2, :2]
    u.place_obstacle_bodies(ids)
    gap = u.obstacle_gap()
    with torch.inference_mode():
        _, _, term, _, _ = env.step(zero)
    hit = u.termination_manager.get_term("hit_obstacle")
    check("F5 touching an obstacle ends the episode", bool(term[2]) and bool(hit[2]) and not bool(hit[[0, 1, 3]].any()),
          f"gap {[round(v, 2) for v in gap.tolist()]} m; terminated {term.tolist()}")
    print(f"CHECK SUMMARY {sum(ok for _, ok in results)}/{len(results)} PASS", flush=True)
    env.close()
