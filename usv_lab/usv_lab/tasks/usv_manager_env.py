"""The boat environment, built from Isaac Lab's manager pieces ("terms"). Every task uses this class.

Each step (same order as the retired direct env, checked identical 2026-11-30):
    action term   process_actions  once per policy step: lidar scan, treadmill, water drawing
                  apply_actions    every physics substep: actuators, then usv_core's forces
    observation terms               body velocities, gravity direction, actuator state (same 11 numbers)
    termination terms               capsized, non-finite, time out
    reward term                     zero (no task yet)
    water                           created by the env just before the simulation first starts (_init_sim)
    event term    reset            new sea, boat back to its plot centre on the wave surface
The pieces are in usv_lab/mdp/ (imported by settings files before Isaac starts, so they must not import any env
class: that loads USD too early). The sea, force model, treadmill offset and lidar live on the env, so every term
(and the scripts) reads them by name (`boat_state()`, `sea`, `geo`, `sim_time`, ...).

Treadmill (keeping boats on their plot)
---------------------------------------
Each boat has a plot of `env_spacing` metres around its env origin. When a boat
gets more than `recenter_radius` from the plot centre, it is moved back to the
centre with its velocity, heading and tilt unchanged, and the distance it was
moved is added to its `sea_offset`. Every position the physics sees is
plot position + sea_offset, so the boat keeps meeting the waves it would have
met had it kept going: forces depend only on the sea there and on relative
positions, so the move is invisible to the physics. The boat feels open sea;
in the scene it never leaves its plot.
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from usv_core import (Actuators, BodyState, ColumnBuoyancy, Composite, FlatWater, HullGeometry, HydroDamping, SeaLidar,
                      SineWaveField, TorchModel, TwinThruster)

from usv_lab.mdp import create_water

from .timing import StepTimer


class UsvManagerEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self.timer = StepTimer()
        self.reset_count = 0
        self.water = None                                    # created just before the simulation first starts
        self.feed = None
        super().__init__(cfg, render_mode, **kwargs)
        self.sim.step = self.timer.wrap(self.sim.step, "physics")
        self.sim.render = self.timer.wrap(self.sim.render, "render")
        self.scene.write_data_to_sim = self.timer.wrap(self.scene.write_data_to_sim, "write_sim")
        self.scene.update = self.timer.wrap(self.scene.update, "scene_update")
        if cfg.live_feed:
            from .live_feed import LiveFeed

            self.feed = LiveFeed(self)

    def _init_sim(self):
        """Isaac Lab builds the scene and starts the simulation in here. The water meshes must exist before that
        first start (Fabric, which the renderer draws from, is filled then), and a "prestartup" event is refused
        with replicated scenes, so the first sim.reset() creates the water and then runs as usual."""
        real_reset = self.sim.reset

        def reset_with_water(*args, **kwargs):
            self.sim.reset = real_reset
            create_water(self)
            return real_reset(*args, **kwargs)

        self.sim.reset = reset_with_water
        super()._init_sim()

    def load_managers(self):
        """Runs after the simulation has started and before the terms are built: the terms read this state."""
        self._init_usv()
        super().load_managers()

    def _init_usv(self) -> None:
        cfg, dev = self.cfg, self.device
        self.boat = self.scene["boat"]
        self.imu = self.scene.sensors.get("imu")
        self.camera = self.scene.sensors.get("top_cam")
        self.geo = HullGeometry(cfg.hull, device=dev, dtype=torch.float32)
        # Mass and inertia from the hull, not the engine: the body has no collision shape, so PhysX would fall back to
        # a tiny default inertia (~170x too small) and the hull capsizes on flat water.
        inertia = torch.diag(torch.tensor(self.geo.inertia(), device=dev)).reshape(1, 1, 9).repeat(self.num_envs, 1, 1)
        self.boat.set_masses_index(masses=torch.full((self.num_envs, 1), self.geo.mass, device=dev))
        self.boat.set_inertias_index(inertias=inertia)
        self.sea = (SineWaveField(cfg.sea, self.num_envs, device=dev, seed=cfg.sea_seed) if cfg.sea is not None
                    else FlatWater(self.num_envs, device=dev))
        models = {
            "buoyancy": ColumnBuoyancy(self.geo),
            "damping": HydroDamping(self.geo, cfg.damping),
            "thrust": TwinThruster(self.geo, cfg.thruster),
        }
        if cfg.rom is not None:
            rom = TorchModel(cfg.rom.path, self.num_envs, device=dev, mode=cfg.rom.mode)
            if cfg.rom.mode == "replace":
                del models["buoyancy"], models["damping"]
            rom.wrench = self.timer.wrap(rom.wrench, "rom")
            models["rom"] = rom
        self.model = Composite(models)
        self.actuators = Actuators(self.num_envs, cfg.actuators, device=dev)
        self.requested = torch.zeros(self.num_envs, 2, device=dev)
        self.lidar = SeaLidar(cfg.lidar, device=dev) if cfg.lidar is not None else None
        if self.lidar is not None:
            self.lidar_ranges = torch.full((self.num_envs, self.lidar.num_rays), float("inf"), device=dev)
            self.lidar_hits = torch.full((self.num_envs, self.lidar.num_rays, 3), float("inf"), device=dev)
            self._next_lidar_time = 0.0
        self.sim_time = 0.0
        self._down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(self.num_envs, 3)
        self.sea_offset = torch.zeros(self.num_envs, 3, device=dev)
        if self.water is not None:
            self.water.bind_fabric()

    # ------------------------------------------------------------------ physics helpers

    def plot_position(self) -> torch.Tensor:
        """[N, 3] CoM position relative to the boat's own plot centre (what the scene shows)."""
        return self.boat.data.root_com_pos_w.torch - self.scene.env_origins

    def boat_state(self) -> BodyState:
        """The boats as the physics sees them: plot position + treadmill offset (the 'true' voyage position)."""
        d = self.boat.data
        return BodyState(
            pos=self.plot_position() + self.sea_offset,
            quat=d.root_link_quat_w.torch,
            lin_vel=d.root_com_lin_vel_w.torch,
            ang_vel=d.root_com_ang_vel_w.torch,
        )

    def update_lidar(self) -> None:
        """Scan when the lidar is due, before any treadmill move so position and offset agree."""
        if self.lidar is None or self.sim_time < self._next_lidar_time:
            return
        scan = self.lidar.scan(self.boat_state(), self.sea, self.sim_time)
        self.lidar_ranges, self.lidar_hits = scan.ranges, scan.hits
        self._next_lidar_time = self.sim_time + self.cfg.lidar.update_period

    def recenter(self) -> None:
        """Treadmill: move boats that strayed back to their plot centre and remember how far."""
        plot = self.plot_position()
        far = plot[:, :2].norm(dim=-1) > self.cfg.recenter_radius
        if not bool(far.any()):
            return
        ids = far.nonzero(as_tuple=False).squeeze(-1)
        shift = torch.zeros_like(plot[ids])
        shift[:, :2] = plot[ids, :2]                        # horizontal only; height and attitude untouched
        self.sea_offset[ids] += shift
        pose = self.boat.data.root_link_pose_w.torch[ids].clone()   # (x, y, z, qx, qy, qz, qw)
        pose[:, :3] -= shift
        self.boat.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)   # velocities are not touched

    def reset(self, *args, **kwargs):
        """With cfg.random_episode_start, the first reset also spreads the boats over their episode (as rsl_rl's
        init_at_random_ep_len): otherwise all of them time out on the same step and PPO sees them in lockstep."""
        out = super().reset(*args, **kwargs)
        if getattr(self.cfg, "random_episode_start", False) and not getattr(self, "_spread", False):
            self._spread = True
            self.episode_length_buf[:] = torch.randint_like(self.episode_length_buf, high=int(self.max_episode_length))
        return out

    def step(self, action):
        out = super().step(action)
        if self.feed is not None:
            self.feed.tick()
        return out
