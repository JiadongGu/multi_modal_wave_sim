"""What water in the boat camera's picture costs on the GPU: none, today's drawn water (a mesh for each boat), or the fast water of tasks/water_fast.py.

    python3 tools/perception/bench_water.py [--boats 2048]                                    # the fast water alone, no Isaac: where its time goes
    ./isaaclab.sh -p tools/perception/bench_water.py --isaac [--boats 2048] [--mesh]          # as part of a step, with the ASV and its camera

Alone: empty pictures of 128 x 96, every boat in its own sea; median of 40 with the GPU waited for. The boat in view saves time, so these are the
dearest pictures. In Isaac: one run, blocks of 60 steps in turn without and with the fast water (or, --mesh, all with today's drawn water),
each step reads the pictures as a policy would. Run it alone on the card.
"""

import argparse
import math
import os
import subprocess
import sys
import time

import torch

SEA = dict(hs=(0.87, 0.87), tp=(3.8, 3.8))                                  # coastal_breeze


def alone(boats: int) -> None:
    from usv_core import SeaCfg, SineWaveField, quat_from_euler
    from usv_lab.tasks import water_fast as wf

    dev = "cuda"
    print(f"load {os.getloadavg()[0]:.0f}, {torch.cuda.get_device_name()}")

    def run(name, n=boats, fov=47.0, waves=32, size=(128, 96), down=10.0, **change):
        was = {k: getattr(wf, k) for k in change}
        for k, v in change.items():
            setattr(wf, k, v)
        w, h = size
        f = w / 2 / math.tan(math.radians(fov / 2))
        K = [[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]]
        sea = SineWaveField(SeaCfg(num_waves=waves, **SEA), n, device=dev, seed=3)
        water = wf.FastWater(n, device=dev)
        pos = torch.zeros(n, 3, device=dev)
        pos[:, 2] = sea.height(pos[:, None, :2], 5.0)[:, 0] + 1.5
        turn = torch.arange(n) * 2.4
        quat = quat_from_euler(torch.zeros(n), torch.full((n,), math.radians(down)), turn).to(dev)
        rgb, depth = torch.zeros(n, h, w, 3, dtype=torch.uint8, device=dev), torch.full((n, h, w, 1), math.inf, device=dev)
        torch.cuda.reset_peak_memory_stats()
        ms = []
        for i in range(45):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            water.draw(rgb, depth, pos, quat, K, sea, 5.0 + i / 30)
            torch.cuda.synchronize()
            ms.append(1e3 * (time.perf_counter() - t0))
        ms = sorted(ms[5:])
        print(f"{name:58s} {ms[len(ms) // 2]:7.2f} ms  (95 % under {ms[int(0.95 * len(ms))]:.2f}); peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        for k, v in was.items():
            setattr(wf, k, v)

    run(f"{boats} boats, 128 x 96, 47 deg, 32 waves")
    run("  90 deg", fov=90.0)
    run("  512 boats", n=min(512, boats))
    run("  512 boats, 90 deg", n=min(512, boats), fov=90.0)
    run("  half the waves (16)", waves=16)
    run("  48 waves", waves=48)
    run("  sky only (looking 40 deg up)", down=-40.0)
    run("  no search for the crossing (one step)", STEPS=1)
    run("  one picture of 640 x 480", n=1, size=(640, 480))


def in_isaac() -> None:
    from isaaclab.app import add_launcher_args, launch_simulation

    ours = argparse.ArgumentParser(add_help=False)
    ours.add_argument("--isaac", action="store_true")
    ours.add_argument("--boats", type=int, default=2048)
    ours.add_argument("--mesh", action="store_true")
    ours.add_argument("--fov", type=float, default=0.0)
    ours.add_argument("--blocks", type=int, default=4)
    ours.add_argument("--picture", default="", help="save what the first 16 boats see at the end")
    _, rest = ours.parse_known_args()
    parser = argparse.ArgumentParser(parents=[ours])
    add_launcher_args(parser)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]

    import gymnasium as gym

    import isaaclab.sim as sim_utils
    import usv_lab.tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config
    from usv_core import SeaCfg
    from usv_lab.tasks.water_fast import FastWater, dark_floor

    cfg, _ = resolve_task_config("Usv-Float-v0", "")
    cfg.scene.num_envs, cfg.sea, cfg.lidar, cfg.scene.imu = args.boats, SeaCfg(**SEA), None, None
    cfg.draw_water_envs = args.boats if args.mesh else 0
    if not args.mesh:
        dark_floor(cfg.scene)
    if args.fov:
        cfg.scene.top_cam.spawn = sim_utils.PinholeCameraCfg(clipping_range=(0.1, 200.0), horizontal_aperture=20.955,
                                                             focal_length=20.955 / 2 / math.tan(math.radians(args.fov / 2)))
    with launch_simulation(cfg, args):
        env = gym.make("Usv-Float-v0", cfg=cfg)
        env.reset()
        u = env.unwrapped
        n = u.num_envs
        plain = lambda v: v.torch if hasattr(v, "torch") else v
        water = FastWater(n, device=u.device)
        K = plain(u.camera.data.intrinsic_matrices)[0].cpu()
        gen = torch.Generator(device=u.device).manual_seed(0)
        state = {"i": 0, "action": None, "share": 0.0}

        def steps(count, fast, own=None):
            for _ in range(count):
                if state["i"] % 150 == 0:                                    # a new held command every 5 s
                    state["action"] = torch.rand(n, 2, device=u.device, generator=gen) * torch.tensor([1.0, 2.0], device=u.device) - torch.tensor([0.0, 1.0], device=u.device)
                state["i"] += 1
                with torch.inference_mode():
                    env.step(state["action"])
                    data = u.camera.data                                     # asking for it is what draws the pictures
                    rgb, depth = plain(data.output["rgb"]), plain(data.output["distance_to_image_plane"])
                    if fast:
                        if own is not None:
                            torch.cuda.synchronize()
                            t0 = time.perf_counter()
                        out, _ = water.draw(rgb, depth, plain(data.pos_w) - u.scene.env_origins + u.sea_offset, plain(data.quat_w_world), K, u.sea, u.sim_time)
                        if own is not None:
                            torch.cuda.synchronize()
                            own.append(1e3 * (time.perf_counter() - t0))
                            state["share"] = float((out == rgb[..., :3]).all(-1).float().mean())

        def clock(count, fast):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            steps(count, fast)
            torch.cuda.synchronize()
            return 1e3 * (time.perf_counter() - t0) / count

        steps(50, not args.mesh)
        took = {False: [], True: []}
        for _ in range(args.blocks):
            for fast in ((False,) if args.mesh else (False, True)):
                took[fast].append(clock(60, fast))
        used = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        mine = [int(line.split(",")[1]) for line in used.splitlines() if line.split(",")[0].strip() == str(os.getpid())]
        mean = lambda v: sum(v) / len(v)
        show = lambda v: f"{mean(v):.1f} ms a step (blocks {', '.join(f'{x:.1f}' for x in v)})"
        name = "today's drawn water" if args.mesh else "no water"
        print(f"WATER {n} boats, {round(2 * math.degrees(math.atan(float(K[0, 2] / K[0, 0]))))} deg: {name} {show(took[False])}; {mine[0] / 1024 if mine else 0:.1f} GB on the card", flush=True)
        if not args.mesh:
            own = []
            steps(30, True, own)
            print(f"WATER   fast water {show(took[True])}: {mean(took[True]) - mean(took[False]):.1f} ms more; its own time {sorted(own)[15]:.1f} ms, "
                  f"{100 * state['share']:.0f} % of the pixels are the boat", flush=True)
        if args.picture:
            from PIL import Image

            data = u.camera.data
            rgb, depth = plain(data.output["rgb"])[..., :3], plain(data.output["distance_to_image_plane"])
            if not args.mesh:
                rgb, _ = water.draw(rgb, depth, plain(data.pos_w) - u.scene.env_origins + u.sea_offset, plain(data.quat_w_world), K, u.sea, u.sim_time)
            h, w = rgb.shape[1:3]
            Image.fromarray(rgb[:16].reshape(4, 4, h, w, 3).permute(0, 2, 1, 3, 4).reshape(4 * h, 4 * w, 3).cpu().numpy()).save(args.picture)
        env.close()


if __name__ == "__main__":
    if "--isaac" in sys.argv:
        in_isaac()
    else:
        p = argparse.ArgumentParser()
        p.add_argument("--boats", type=int, default=2048)
        alone(p.parse_args().boats)
