"""The floating-boat environment built from Isaac Lab's manager pieces ("terms"), next to the direct version.

Same physics as usv_env.py, same order in each step; only the bookkeeping moves:
    action term   process_actions  once per policy step: lidar scan, treadmill, water drawing
                  apply_actions    every physics substep: actuators, then usv_core's forces
    observation terms               body velocities, gravity direction, actuator state (same 11 numbers)
    termination terms               capsized, non-finite, time out
    reward term                     zero (no task yet)
    event terms   prestartup       create the water meshes (before the simulation first starts)
                  reset            new sea, boat back to its plot centre on the wave surface
The sea, force model, treadmill offset and lidar live on the env, so every term (and the existing scripts) reads
them by the same names as in the direct env (`boat_state()`, `sea`, `geo`, `sim_time`, ...).
"""

from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import sample_uniform

from usv_core import (Actuators, ColumnBuoyancy, Composite, FlatWater, HullGeometry, HydroDamping, ModelContext,
                      SeaLidar, SineWaveField, TorchModel, TwinThruster, world_to_body)

from .timing import StepTimer
from .usv_env import UsvEnv


class UsvManagerEnv(ManagerBasedRLEnv):
    def __init__(self, cfg, render_mode: str | None = None, **kwargs):
        self.timer = StepTimer()
        self.reset_count = 0
        self.water = None                                    # set by the prestartup water event, if any
        self.feed = None
        super().__init__(cfg, render_mode, **kwargs)
        self.sim.step = self.timer.wrap(self.sim.step, "physics")
        self.sim.render = self.timer.wrap(self.sim.render, "render")
        self.scene.write_data_to_sim = self.timer.wrap(self.scene.write_data_to_sim, "write_sim")
        self.scene.update = self.timer.wrap(self.scene.update, "scene_update")
        if cfg.live_feed:
            from .live_feed import LiveFeed

            self.feed = LiveFeed(self)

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


# ---------------------------------------------------------------- action term

class UsvThrustAction(ActionTerm):
    """(surge, turn) in [-1, 1] -> actuators -> usv_core forces on the boat, every physics substep."""

    cfg: "UsvThrustActionCfg"
    _env: UsvManagerEnv

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, 2, device=env.device)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._env.requested

    def process_actions(self, actions: torch.Tensor):
        env = self._env
        self._raw[:] = actions
        env.requested = actions.clamp(-1.0, 1.0)
        with env.timer("lidar"):
            env.update_lidar()
        with env.timer("treadmill"):
            env.recenter()
        if env.water is not None:
            with env.timer("water"):
                env.water.update(env.sea, env.sim_time + env.step_dt, env.plot_position()[:, :2], env.sea_offset)

    def apply_actions(self):
        env = self._env
        dt = env.physics_dt
        with env.timer("forces"):
            commands = env.actuators.step(env.requested, dt)
            ctx = ModelContext(t=env.sim_time, dt=dt, sea=env.sea, actions=commands)
            w = env.model(env.boat_state(), ctx)
            env.boat.permanent_wrench_composer.set_forces_and_torques_index(
                forces=w.force[:, None, :], torques=w.torque[:, None, :], is_global=True
            )
        env.sim_time += dt


@configclass
class UsvThrustActionCfg(ActionTermCfg):
    class_type: type = UsvThrustAction
    asset_name: str = "boat"


# ---------------------------------------------------------------- observation terms

def body_lin_vel(env: UsvManagerEnv) -> torch.Tensor:
    return env.boat_state().lin_vel_body


def body_ang_vel(env: UsvManagerEnv) -> torch.Tensor:
    return env.boat_state().ang_vel_body


def gravity_in_body(env: UsvManagerEnv) -> torch.Tensor:
    return world_to_body(env.boat.data.root_link_quat_w.torch, env._down)


def actuator_state(env: UsvManagerEnv) -> torch.Tensor:
    return env.actuators.state


# ---------------------------------------------------------------- termination and reward terms

def capsized(env: UsvManagerEnv) -> torch.Tensor:
    up_z = -world_to_body(env.boat.data.root_link_quat_w.torch, env._down)[:, 2]
    return up_z < env.cfg.capsize_up_z


def not_finite(env: UsvManagerEnv) -> torch.Tensor:
    return ~torch.isfinite(env.boat_state().pos).all(-1)


def time_out(env: UsvManagerEnv) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length - 1          # same rule as the direct env


def zero_reward(env: UsvManagerEnv) -> torch.Tensor:
    return torch.zeros(env.num_envs, device=env.device)


# ---------------------------------------------------------------- event terms

def create_water(env: UsvManagerEnv, env_ids=None) -> None:
    """Prestartup: the water meshes must exist before the simulation first starts, or they are never drawn."""
    if env.cfg.draw_water_envs <= 0:
        return
    from .water_visual import WaterPatches

    n = env.scene.num_envs
    env.water = WaterPatches(list(range(min(env.cfg.draw_water_envs, n))), env.cfg.water_patch_size,
                             env.cfg.water_resolution, env.cfg.recenter_radius, env.scene.env_origins.device,
                             gpu=env.cfg.water_gpu)


def reset_boats(env: UsvManagerEnv, env_ids) -> None:
    """New sea, treadmill offset cleared, boat at its plot centre on the local wave surface (as usv_env.py)."""
    with env.timer("reset"):
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = env.boat._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        n = env_ids.numel()
        env.reset_count += n
        env.sea.resample(env_ids)
        env.sea_offset[env_ids] = 0.0
        eta = env.sea.height(torch.zeros(env.num_envs, 1, 2, device=env.device), env.sim_time)[env_ids, 0]
        pose = env.boat.data.default_root_pose.torch[env_ids].clone()
        pose[:, :3] += env.scene.env_origins[env_ids]
        pose[:, 2] += eta
        yaw = sample_uniform(*env.cfg.reset_yaw, (n,), env.device)
        pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        env.boat.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        env.boat.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=env.device), env_ids=env_ids)
        env.actuators.reset(env_ids)
        env.model.reset(env_ids)
        env.requested[env_ids] = 0.0
