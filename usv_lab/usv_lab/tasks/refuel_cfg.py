"""T1 Refuel alongside: hold a slot 25 m off a tanker's starboard side while it steams at 3 m/s, in waves.

The tanker is physics-driven (its own hull, buoyancy and autopilot) and starts 25 m to port of the ego, give or
take 10 m along and 5 m across, already at cruise speed; the ego starts moving at 2-3.5 m/s on the same heading.
The slot is fixed in the tanker's frame (mdp.alongside), so it turns and heaves with it.

Sea state curriculum: each world starts at sea state 3 and moves up one level (to 6) after an episode held in the
slot >= 60 % of the time, down one after an episode that ended early or held < 20 % (mdp.sea_state_levels).
Success (evaluation, eval_task.py): within 2 m of the slot and 10 deg of the tanker's heading for >= 90 % of the
last 60 s of the 90 s episode, without touching or losing the tanker.
Privileged observations (exact state), sensors off.
"""

from __future__ import annotations

import math

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_core import sea_state

from usv_lab import mdp

from .float_tanker_cfg import FloatTankerEnvCfg
from .usv_manager_env_cfg import TankerCfg


@configclass
class AlongsideCfg:
    slot: tuple[float, float] = (0.0, -25.0)       # in the tanker's frame (ahead, to port) [m]: 25 m to starboard
    tolerance: float = 2.0                         # [m]
    heading_tolerance: float = math.radians(10.0)  # [rad]
    hold_s: float = 60.0                           # evaluation window: the last hold_s seconds


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)
        ang_vel = ObsTerm(func=mdp.body_ang_vel)
        gravity = ObsTerm(func=mdp.gravity_in_body)
        actuators = ObsTerm(func=mdp.actuator_state)
        alongside = ObsTerm(func=mdp.alongside_error)      # 7: slot ahead/port, heading err sin/cos, rel vel, gap

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")                  # also places the tanker
    alongside = EventTerm(func=mdp.reset_alongside, mode="reset", params={"start_speed": (2.0, 3.5)})


@configclass
class RewardsCfg:
    # metres closer per step: a signal from any distance. 10, not 1: closing 10 m now pays ~3.3, about 1.5 s of holding,
    # so the approach is worth learning within the discount horizon (bug_log 2026-12-01)
    progress = RewTerm(func=mdp.slot_progress, weight=10.0)
    position = RewTerm(func=mdp.slot_position, weight=1.0, params={"sigma": 2.0})
    heading = RewTerm(func=mdp.slot_heading, weight=0.3, params={"sigma": 0.3})
    speed = RewTerm(func=mdp.slot_speed, weight=0.3, params={"sigma": 0.5})
    hold = RewTerm(func=mdp.slot_hold, weight=0.5)                # in tolerance; also keeps the slot clock
    ended = RewTerm(func=mdp.ended_badly, weight=-50.0)           # touched or lost the tanker, capsized
    touched = RewTerm(func=mdp.ended_by, weight=-150.0, params={"term": "touched_tanker"})   # on top: -200 in all
    smooth = RewTerm(func=mdp.action_rate, weight=-0.05)


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    touched_tanker = DoneTerm(func=mdp.touched_vessel)
    lost_tanker = DoneTerm(func=mdp.vessel_too_far, params={"max_distance": 60.0})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    sea_state = CurrTerm(func=mdp.sea_state_levels, params={"levels": (3, 4, 5, 6), "promote": 0.6, "demote": 0.2})


@configclass
class RefuelEnvCfg(FloatTankerEnvCfg):
    episode_length_s = 90.0
    sea = sea_state(3)
    tanker: TankerCfg = TankerCfg(offset_jitter=(10.0, 5.0))
    alongside: AlongsideCfg = AlongsideCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    random_episode_start = True

    def __post_init__(self):
        super().__post_init__()
        self.lidar = None                                         # privileged state; sensors off for training
        self.scene.top_cam = None
        self.scene.imu = None


# ---------------------------------------------------------------- residual: the policy corrects the SlotKeeper baseline

@configclass
class ResidualActionsCfg:
    thrust = mdp.UsvThrustActionCfg(residual_scale=0.5)     # command = SlotKeeper + 0.5 x action, clipped to [-1, 1]


@configclass
class ResidualObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        baseline = ObsTerm(func=mdp.base_command)           # 2: what the controller asked for this step

    policy: PolicyCfg = PolicyCfg()


@configclass
class ResidualRewardsCfg(RewardsCfg):
    # stay a correction unless it pays: v4 (-0.02) added wobble, 2x the baseline's RMS error (bug_log 2026-12-01)
    correction = RewTerm(func=mdp.residual_size, weight=-0.1)


@configclass
class RefuelResidualEnvCfg(RefuelEnvCfg):
    """Usv-Refuel-Residual-v0: as Usv-Refuel-v0, but the action is a correction to usv_core.SlotKeeper (the plain
    controller baseline). Action 0 reproduces the baseline exactly, so learning starts from it and the evaluation
    answers whether RL improves on a tuned controller."""
    actions: ResidualActionsCfg = ResidualActionsCfg()
    observations: ResidualObservationsCfg = ResidualObservationsCfg()
    rewards: ResidualRewardsCfg = ResidualRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        # gentler climb: v4 promoted at 60 % held and spent most of training at sea states 5-6
        self.curriculum.sea_state.params = {**self.curriculum.sea_state.params, "promote": 0.8}
