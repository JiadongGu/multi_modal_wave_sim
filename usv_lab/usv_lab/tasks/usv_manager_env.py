"""The floating-boat environment built from Isaac Lab's manager pieces ("terms"), next to the direct version.

Same physics as usv_env.py, same order in each step; only the bookkeeping moves:
    action term   process_actions  once per policy step: lidar scan, treadmill, water drawing
                  apply_actions    every physics substep: actuators, then usv_core's forces
    observation terms               body velocities, gravity direction, actuator state (same 11 numbers)
    termination terms               capsized, non-finite, time out
    reward term                     zero (no task yet)
    water                           created by the env just before the simulation first starts (_init_sim)
    event term    reset            new sea, boat back to its plot centre on the wave surface
The pieces are in usv_manager_mdp.py (imported by the settings file before Isaac starts, so it must
not import any env class: that loads USD too early). The sea, force model, treadmill offset and lidar live on the env, so every term (and the existing scripts) reads
them by the same names as in the direct env (`boat_state()`, `sea`, `geo`, `sim_time`, ...).
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv

from usv_core import (Actuators, ColumnBuoyancy, Composite, FlatWater, HullGeometry, HydroDamping, SeaLidar,
                      SineWaveField, TorchModel, TwinThruster)

from .timing import StepTimer
from .usv_manager_mdp import create_water
from .usv_env import UsvEnv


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
        # mass and inertia from the hull (the body has no collider; see usv_env.py)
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

    # the same physics helpers as the direct env (they only read the attributes set above)
    plot_position = UsvEnv.plot_position
    boat_state = UsvEnv.boat_state
    update_lidar = UsvEnv.update_lidar
    recenter = UsvEnv.recenter

    def step(self, action):
        out = super().step(action)
        if self.feed is not None:
            self.feed.tick()
        return out
