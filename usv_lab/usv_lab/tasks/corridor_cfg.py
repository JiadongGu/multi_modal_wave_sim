"""Usv-Corridor-v0: run a harbour channel to the far end past moored boats, piles, buoys and lane traffic.

The channel (usv_core.corridor): 200 m long, quay walls 60 m apart, 4-10 clutter items along the quays, 2-5 intrusions
into the 24 m fairway (buoys / piles on the axis, items and jetties at its edge; always an 8 m gap each side of the
axis), lane traffic keeping to starboard, ferries crossing and overtakers swinging out to the axis, every boat placed
fair to the ego (it cannot be hit while standing still for the first 10 s) and clear of every object. The ego is the 6 m Wigley (swappable through the force-model socket). Its sensor
is a 2D lidar for ranging (Tim, 7 Dec): horizon-level, 40 sectors, the last 5 scans; the critic also sees the exact
clutter and traffic, where the boat is in its channel, time left, its curriculum level and the wave height.
Success: within 5 m of the goal (on the axis, near the far end) before the time-out, touching nothing.
Rewards and endings are T2's (transit_cfg.py) except a collision costs -100 (CorridorRewardsCfg), checked on the Mac
with scripted episodes (tests/test_corridor_task.py).
Spec: docs/CORRIDOR_SPEC.md.
"""

from __future__ import annotations

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from usv_core import CorridorCfg, CorridorTrafficCfg, LidarCfg, sea_state

from usv_lab import mdp
from usv_lab.asv import SENSORS, in_body

from .transit_cfg import RewardsCfg, TerminationsCfg, TransitCfg
from .usv_env_cfg import DECK_Z, UsvSceneCfg, traffic_body
from .usv_manager_env_cfg import TrafficCfg, UsvFloatManagerEnvCfg

# Curriculum rows: (clutter lo, hi, traffic lo, hi, fairway intrusions lo, hi, share of ferries, share of up-lane boats
# that swing out to the axis, goal distance up the channel [m]) per level. The last row is the full task, as the
# config's own ranges below (the evaluation switches the curriculum off and uses those; the goal is then at the far end).
# Goal distance: PPO seed 1 (8 Dec) never reached a 185 m goal from scratch, crashed while exploring (-100 each) and
# learned to sit still (99.9 % time-outs); a near goal first lets moving pay before the full run.
CORRIDOR_LEVELS = (
    (0, 2, 0, 0, 0, 0, 0.0, 0.0, 40.0),      # 0: walls and a little clutter, fairway clear, goal 40 m up
    (2, 6, 0, 1, 0, 1, 0.0, 0.0, 80.0),      # 1: more clutter, one boat, maybe one intrusion
    (4, 8, 1, 3, 1, 2, 0.1, 0.1, 120.0),     # 2: the axis starts to be blocked; first ferries and overtakers
    (4, 10, 2, 5, 2, 4, 0.2, 0.2, 160.0),    # 3
    (4, 10, 2, 6, 2, 5, 0.2, 0.3, 185.0),    # 4: the full task (the far end)
)


# Lidar height above the calm waterline [m] (10 Dec, Jiadong): 0.6 m. At deck + 1 m (1.4 m) the level beam passed over
# every buoy (1.0 m tall) even in calm water and, in waves, over half the moored boats (tools/analysis/lidar_misses.py).
LIDAR_HEIGHT = 0.6
COM_BELOW_WATER = 0.1                                # HULL.com z = (freeboard - draft) / 2 below the design waterline


@configclass
class VopCfg:
    """Safe-speed map settings (mdp/vop.py): the grid SafeSpeedPilot uses (72 x 13, 15 s, accel 0.4, 1 m margin)."""
    directions: int = 72
    speeds: int = 13
    v_max: float = 3.6
    horizon: float = 15.0
    margin: float = 1.0
    accel: float | None = 0.4
    period: float = 0.5                              # [s] between rebuilds (2 Hz)
    wave_k: float = 0.0                              # > 0: wave-aware, every shape grows by wave_k * sqrt(Hs) [m]


@configclass
class CorridorTaskCfg:
    channel: CorridorCfg = CorridorCfg()
    traffic: CorridorTrafficCfg = CorridorTrafficCfg()
    start_inset: float = 7.5                         # [m] the boat starts this far inside the start end, on the axis
    goal_inset: float = 7.5                          # [m] the goal sits this far inside the far end
    levels: tuple = CORRIDOR_LEVELS                  # () switches the curriculum off: counts from channel / traffic
    lidar_history: int = 5                           # scans kept for the policy (env.lidar_stack)


@configclass
class CorridorSceneCfg(UsvSceneCfg):
    traffic_0: RigidObjectCfg = traffic_body(0)
    traffic_1: RigidObjectCfg = traffic_body(1)
    traffic_2: RigidObjectCfg = traffic_body(2)
    traffic_3: RigidObjectCfg = traffic_body(3)
    traffic_4: RigidObjectCfg = traffic_body(4)
    traffic_5: RigidObjectCfg = traffic_body(5)


@configclass
class CorridorRewardsCfg(RewardsCfg):
    """T2's terms, but a collision costs -100 once (weight x dt), not -40: progress is paid as the boat goes, and on a
    185 m course a crash late in the run kept more progress (up to ~62) than -40 took away, so crashing halfway
    scored above waiting (Mac check, 8 Dec: -17.2 vs -20.0). -100 > 62 + 20 (most progress + a whole time-out) keeps
    every collision below every time-out, at any distance (tests/test_corridor_task.py)."""
    hit_obstacle = RewTerm(func=mdp.ended_by, weight=-3000.0, params={"term": "hit_obstacle"})   # -100 once
    hit_traffic = RewTerm(func=mdp.ended_by, weight=-3000.0, params={"term": "hit_traffic"})     # -100 once


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)                              # 3
        ang_vel = ObsTerm(func=mdp.body_ang_vel)                              # 3
        gravity = ObsTerm(func=mdp.gravity_in_body)                           # 3
        actuators = ObsTerm(func=mdp.actuator_state)                          # 2
        goal = ObsTerm(func=mdp.goal_error)                                   # 3
        previous_action = ObsTerm(func=mdp.previous_action)                   # 2
        lidar = ObsTerm(func=mdp.lidar_stack)                                 # 5 x 40

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        clutter = ObsTerm(func=mdp.nearest_clutter, params={"k": 6})          # 18
        traffic = ObsTerm(func=mdp.nearest_traffic, params={"k": 6})          # 30
        channel = ObsTerm(func=mdp.channel_pose)                              # 4
        time_left = ObsTerm(func=mdp.time_left)                               # 1
        hs = ObsTerm(func=mdp.sea_hs)                                         # 1

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    corridor = EventTerm(func=mdp.place_corridor, mode="reset")               # channel, goal, fair traffic


@configclass
class CurriculumCfg:
    corridor = CurrTerm(func=mdp.corridor_levels)


@configclass
class CorridorEnvCfg(UsvFloatManagerEnvCfg):
    episode_length_s = 100.0                          # 185 m at ~2.5 m/s is ~75 s
    sea = sea_state(2)                                # smooth: a sheltered harbour (waves are a later knob)
    scene: CorridorSceneCfg = CorridorSceneCfg(num_envs=16, env_spacing=150.0, replicate_physics=True)
    traffic: TrafficCfg = TrafficCfg(slots=6, count=(0, 0), levels=())       # bodies + hull; placement: corridor
    nonfinite_reward = -100.0                         # a world whose physics blew up: scored as a collision (guard.py)
    corridor: CorridorTaskCfg = CorridorTaskCfg(channel=CorridorCfg(intrusions=(2, 5)),
                                                traffic=CorridorTrafficCfg(count=(2, 6), p_ferry=0.2, p_jog=0.3))
    transit: TransitCfg = TransitCfg()                # goal reach radius 5 m, near miss from 3 m (T2's terms)
    lidar: LidarCfg = LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                               mount=(0.0, 0.0, LIDAR_HEIGHT + COM_BELOW_WATER), level=True, update_period=0.1,
                               noise_std=0.05, dropout=0.01)
    vop: VopCfg | None = None                         # safe-speed maps (mdp/vop.py): set by the Study C variants
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: CorridorRewardsCfg = CorridorRewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    random_episode_start = True

    def __post_init__(self):
        super().__post_init__()
        self.scene.top_cam = None
        self.scene.imu = None


# ---------------------------------------------------------------- waves (Part 3 / study A, 9 Dec)
# The corridor in wind seas (ECKV-consistent chop, sea_state(code, period="wind")): a sea-state curriculum 2 -> 5,
# and fixed sea states 3 and 4. Everything else as Usv-Corridor-v0 (calm: open-ocean sea state 2, ~flat).

@configclass
class CorridorWavesCurriculumCfg(CurriculumCfg):
    sea = CurrTerm(func=mdp.corridor_sea_levels, params={"levels": (2, 3, 4, 5)})


@configclass
class CorridorWavesEnvCfg(CorridorEnvCfg):
    sea = sea_state(2, period="wind")
    curriculum: CorridorWavesCurriculumCfg = CorridorWavesCurriculumCfg()


@configclass
class CorridorSS3EnvCfg(CorridorEnvCfg):
    sea = sea_state(3, period="wind")


@configclass
class CorridorSS4EnvCfg(CorridorEnvCfg):
    sea = sea_state(4, period="wind")


# ---------------------------------------------------------------- Study C (VOP-Nav), 10 Dec
# The paper's ablation with exact safe-speed maps: the map as a reward only, as an input only, or both; in calm water
# (the replication) and in the wave curriculum (plain and wave-aware maps). Basic = Usv-Corridor-v0 / -Waves-v0.
# Lidar height study: Usv-Corridor-Waves-L10-v0 (1.0 m; the default is 0.6 m, last night's runs had 1.4 m).

@configclass
class VopRewardsCfg(CorridorRewardsCfg):
    vop = RewTerm(func=mdp.vop_reward, weight=1.0)    # -1 per (m/s outside the safe range) per second


@configclass
class VopObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        vop = ObsTerm(func=mdp.vop_map)                                       # 2 x 72

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        vop = ObsTerm(func=mdp.vop_map)                                       # 2 x 72

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class CorridorVopRewEnvCfg(CorridorEnvCfg):
    vop: VopCfg = VopCfg()
    rewards: VopRewardsCfg = VopRewardsCfg()


@configclass
class CorridorVopInEnvCfg(CorridorEnvCfg):
    vop: VopCfg = VopCfg()
    observations: VopObservationsCfg = VopObservationsCfg()


@configclass
class CorridorVopBothEnvCfg(CorridorEnvCfg):
    vop: VopCfg = VopCfg()
    rewards: VopRewardsCfg = VopRewardsCfg()
    observations: VopObservationsCfg = VopObservationsCfg()


@configclass
class CorridorWavesVopBothEnvCfg(CorridorWavesEnvCfg):
    vop: VopCfg = VopCfg()
    rewards: VopRewardsCfg = VopRewardsCfg()
    observations: VopObservationsCfg = VopObservationsCfg()


@configclass
class CorridorWavesVopWaveEnvCfg(CorridorWavesEnvCfg):
    vop: VopCfg = VopCfg(wave_k=1.9)                 # tools/analysis/drift_wind.py: mean 5 s drift ~1.9 sqrt(Hs)
    rewards: VopRewardsCfg = VopRewardsCfg()
    observations: VopObservationsCfg = VopObservationsCfg()


def _lidar_at(height: float | None = None) -> LidarCfg:
    """The corridor lidar where our boat has it (usv_lab.asv.SENSORS), or with its centre `height` m above the calm
    waterline: heights of old policies, listed in usv_lab.asv.OLD_LIDAR_HEIGHTS. Everything else as CorridorEnvCfg."""
    x, y, z = SENSORS["lidar"][0]
    return LidarCfg(channels=1, vertical_fov=(0.0, 0.0), horizontal_res=9.0, max_range=60.0,
                    mount=in_body((x, y, z if height is None else height)), level=True, update_period=0.1, noise_std=0.05, dropout=0.01)


# Lidar height study (11 Dec): every training sea at 1.0 m (-L10) and 1.4 m (-L14); 0.6 m is the plain task.
@configclass
class CorridorL10EnvCfg(CorridorEnvCfg):
    lidar: LidarCfg = _lidar_at(1.0)


@configclass
class CorridorSS3L10EnvCfg(CorridorSS3EnvCfg):
    lidar: LidarCfg = _lidar_at(1.0)


@configclass
class CorridorSS4L10EnvCfg(CorridorSS4EnvCfg):
    lidar: LidarCfg = _lidar_at(1.0)


@configclass
class CorridorWavesL10EnvCfg(CorridorWavesEnvCfg):
    lidar: LidarCfg = _lidar_at(1.0)


@configclass
class CorridorL14EnvCfg(CorridorEnvCfg):
    lidar: LidarCfg = _lidar_at()


@configclass
class CorridorSS3L14EnvCfg(CorridorSS3EnvCfg):
    lidar: LidarCfg = _lidar_at()


@configclass
class CorridorSS4L14EnvCfg(CorridorSS4EnvCfg):
    lidar: LidarCfg = _lidar_at()


@configclass
class CorridorWavesL14EnvCfg(CorridorWavesEnvCfg):
    lidar: LidarCfg = _lidar_at()
