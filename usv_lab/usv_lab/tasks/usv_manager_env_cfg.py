"""Settings for the floating-boat environment (Usv-Float-v0): which pieces (terms) it is built from.

Scene and hull come from usv_env_cfg.py. A task is this file with other observation / reward / termination terms.
"""

from __future__ import annotations

import math
import os

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from usv_core import ActuatorCfg, AddedMassCfg, AutopilotCfg, DampingCfg, HullCfg, LidarCfg, RomCfg, SeaCfg, ThrusterCfg
from usv_core.scenario import notes, usv_bow

from usv_lab import mdp
from usv_lab.asv import SENSORS, in_body
from usv_lab.boats import place_sensors, with_boat
from usv_lab.mdp.observations import felt_wind
from .usv_env_cfg import DECK_Z, HULL, RAISED_BOW, TANKER, TRAFFIC, UsvSceneCfg, boat_camera


@configclass
class TankerCfg:
    """A physics-driven second vessel steered by an autopilot (not learning). Its body is scene.tanker."""

    hull: HullCfg = TANKER
    damping: DampingCfg = DampingCfg()
    added_mass: AddedMassCfg | None = None       # as for the ego (UsvFloatManagerEnvCfg)
    thruster: ThrusterCfg = ThrusterCfg(max_thrust=25_000.0)   # per screw: 50 kN gives ~5 m/s top speed
    actuators: ActuatorCfg = ActuatorCfg()
    autopilot: AutopilotCfg = AutopilotCfg()
    offset: tuple[float, float] = (0.0, 25.0)   # start position in the ego's frame at reset [m]: 25 m to port
    offset_jitter: tuple[float, float] = (0.0, 0.0)   # +- uniform added to offset per reset (ahead, port) [m]
    speed: float = 3.0                          # cruise speed [m/s], held from the start; heading = the ego's
    spawn_on_waves: bool = False                # start heaved/pitched/rolled to the wave surface under the hull


@configclass
class TrafficCfg:
    """Scripted traffic (usv_core.Traffic): per episode, `count` boats each set on an encounter with the ego,
    passing it at a distance drawn from `cpa` (either side) after `t_meet` seconds, if the ego held its start
    heading at `ego_speed`. The boats hold course and speed and ride the waves; nothing pushes them."""
    hull: HullCfg = TRAFFIC
    slots: int = 4                                # scene bodies per world (traffic_cfg.TrafficSceneCfg must match)
    count: tuple[int, int] = (2, 4)               # boats used per episode
    kinds: tuple[str, ...] = ("head_on", "crossing_starboard", "crossing_port", "overtaking")
    t_meet: tuple[float, float] = (15.0, 35.0)    # [s]
    cpa: tuple[float, float] = (0.0, 12.0)        # closest approach between centres [m]
    speed: tuple[float, float] = (3.0, 5.0)       # [m/s]; above ego_speed so overtaking boats catch up
    ego_speed: float = 1.5                        # the ego speed the encounters are planned for [m/s]
    ride: bool = True
    tries: int = 6                                # re-draws of a boat whose course crosses another boat (or obstacle)
    # Re-draw boats whose course crosses an obstacle. Off: encounters aim at the route and obstacles sit on it, so 79 %
    # of first draws cross one and re-drawing kept mostly wide passes (bug_log 2026-12-02); T2 moves the obstacles
    # out of the traffic's way instead (mdp.place_obstacles_on_route).
    avoid_obstacles: bool = False
    # Traffic curriculum (mdp.traffic_levels): per level (boats lo, boats hi, passing distance lo, hi [m]); a world's
    # level picks its row. Empty: every world gets `count` and `cpa` above.
    levels: tuple[tuple[float, float, float, float], ...] = ()


@configclass
class ActionsCfg:
    thrust = mdp.UsvThrustActionCfg()


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)          # 3, body frame
        ang_vel = ObsTerm(func=mdp.body_ang_vel)          # 3, body frame
        gravity = ObsTerm(func=mdp.gravity_in_body)       # 3, unit vector
        commands = ObsTerm(func=mdp.actuator_state)       # 2, what the actuators deliver now

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class RewardsCfg:
    none = RewTerm(func=mdp.zero_reward, weight=1.0)       # no task yet


@configclass
class UsvFloatManagerEnvCfg(ManagerBasedRLEnvCfg):
    """Boats floating in irregular seas, driven by (surge, turn) in [-1, 1]. No task and no reward."""

    decimation = 4                       # physics 120 Hz, policy 30 Hz
    episode_length_s = 60.0
    sim: SimulationCfg = SimulationCfg(dt=1 / 120, render_interval=4, physics=PhysxCfg())
    scene: UsvSceneCfg = UsvSceneCfg(num_envs=16, env_spacing=100.0, replicate_physics=True)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()

    hull: HullCfg = HULL
    sea: SeaCfg | None = SeaCfg(hs=(0.5, 2.0), tp=(5.0, 9.0))   # None: flat water (no wave maths at all)
    damping: DampingCfg = DampingCfg()
    # AddedMassCfg(): the water's inertia, the waves the hull makes, and slams (usv_core/added_mass.py), in place of the
    # heave and pitch drag. None: off, the physics every policy up to 19 Dec 2026 was trained in.
    added_mass: AddedMassCfg | None = None
    thruster: ThrusterCfg = ThrusterCfg(max_thrust=1000.0)
    actuators: ActuatorCfg = ActuatorCfg()
    # one lidar per boat, 1 m above the deck centre; None switches it off
    lidar: LidarCfg | None = LidarCfg(mount=in_body(SENSORS["lidar"][0]))
    sea_seed: int = 0
    # a usv_core.scenario.Scenario: wind, sea, current and spray come from it, not from `sea`. None: no wind, as always.
    # Set it with `with_scenario` below, which also sets the boat, its sensors, the length and the seed.
    scenario: object | None = None
    # the boat file this task runs with (usv_lab/boats.py), or None: our standard ASV. Set it with `with_boat` or USV_BOAT.
    boat: str | None = None
    # a trained reduced-order model (usv_core/rom.py), or None. mode: add | replace | cost_only
    rom: RomCfg | None = None
    # a second vessel (tasks set this together with scene.tanker), or None
    tanker: TankerCfg | None = None
    # obstacle slots (obstacles_cfg.py sets this with a scene that has obstacle_0..k), or None
    obstacles: object | None = None
    traffic: TrafficCfg | None = None

    capsize_up_z = 0.2                   # reset when the hull's up axis has z below this (> ~78 degrees of tilt)
    recenter_radius = 10.0               # treadmill: move a boat back to its plot centre beyond this [m]
    reset_yaw = (-math.pi, math.pi)
    random_episode_start = False         # spread the boats over the episode at the first reset (training)
    nonfinite_reward = 0.0               # reward handed out for a world whose numbers went non-finite (guard.py)

    # Live feed for scripts/live_view.py (see live_feed.py): off unless switched on
    live_feed = False
    live_feed_dir = "~/usv_feed"
    live_feed_period_s = 1.0             # wall-clock seconds between updates
    live_feed_sensors = False            # also show camera and lidar (only those the run already has)
    live_feed_boats = 4                  # boats whose camera and lidar are shown

    # Drawn water (visual only): the first `draw_water_envs` environments get their own sea mesh.
    # Patch + 2 x recenter_radius must stay below env_spacing so patches never overlap.
    draw_water_envs = 0
    water_patch_size = 80.0              # [m], centred on the boat
    water_resolution = 96                # vertices per side
    water_gpu = True                     # write the meshes on the GPU (water_kernel.py); False: through the CPU
    water_stretch = 0.0                  # > 0: graded patch, fine at the boat, coarse to the horizon (water_visual.py)
    # Render-only looks (10 Dec; off by default, so training and evaluation are untouched): a water material
    # (ior 1.33; roughness 0.06 for videos, ~0.2 for policy cameras), breaking-wave foam, and a painted sky with sun.
    water_roughness = None               # None: the renderer's default material
    water_foam = False
    sky = None                           # tasks/sky.py SkyCfg, or None for the plain dome light

    def __post_init__(self):
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-230.0, -230.0, 170.0), lookat=(0.0, 0.0, 0.0))
        with_boat(self, os.environ.get("USV_BOAT") or None)


MOST_VIDEO_CAMERAS = 16                  # 1280 x 720 each


def with_scenario(cfg: UsvFloatManagerEnvCfg, s, camera: bool = True) -> UsvFloatManagerEnvCfg:
    """This task in the world of a scenario (docs/SCENARIOS.md). Changes and returns cfg. Call it last: it replaces the task's sea.

    The bow is chosen when usv_env_cfg.py is imported, so set os.environ["USV_BOW"] = usv_bow(s) before importing usv_lab.tasks.
    camera=False leaves the scenario's camera out, for tests that do not look through it."""
    if cfg.boat is None and s.boat.raised_bow != RAISED_BOW:
        raise ValueError(f"the scenario wants the {usv_bow(s)} bow: set USV_BOW={usv_bow(s)} before usv_lab.tasks is imported")
    if getattr(cfg, "corridor", None) is not None and not s.boat.lidar:
        raise ValueError("boat.lidar: this task steers by its lidar, so the scenario cannot leave it out")
    if camera and s.boat.camera == "video" and cfg.scene.num_envs > MOST_VIDEO_CAMERAS:
        raise ValueError(f"boat.camera: the video camera is for at most {MOST_VIDEO_CAMERAS} boats, not {cfg.scene.num_envs}. "
                         "Fewer boats, `camera: training`, or --no_camera for a test that does not look through it")
    for line in notes(s, camera):
        print(f"[scenario] {line}", flush=True)
    cfg.scenario = s
    cfg.seed = cfg.sea_seed = s.run.seed
    cfg.reset_yaw = (0.0, 0.0)                                   # the scenario's angles count from the way the boat points at the start
    if s.run.length_s != "task":
        cfg.episode_length_s = s.run.length_s
    if getattr(getattr(cfg, "curriculum", None), "sea", None) is not None:
        cfg.curriculum.sea = None                                # the scenario says which sea
    if not s.boat.lidar:
        cfg.lidar = None
    elif cfg.lidar is None:
        cfg.lidar = LidarCfg(mount=in_body(SENSORS["lidar"][0]))
    cfg.scene.top_cam = None if s.boat.camera == "off" or not camera else boat_camera(video=s.boat.camera == "video")
    if s.boat.wind_sensor:
        for name in ("policy", "critic"):
            if getattr(cfg.observations, name, None) is not None:
                getattr(cfg.observations, name).wind = ObsTerm(func=felt_wind)                      # 2, last
    if cfg.boat is not None:
        place_sensors(cfg)
    return cfg
