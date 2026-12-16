"""Station keeping (USVBench's station-keeping tasks, in waves): reach a point 2-10 m away and hold it and a heading.

Success (evaluation): within 2 m of the target for at least 90 % of the last 10 s of the episode.
Built only from usv_lab.mdp pieces; privileged observations (exact state), sensors off.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from usv_lab import mdp

from .hold_course_cfg import HoldCourseEnvCfg


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lin_vel = ObsTerm(func=mdp.body_lin_vel)
        ang_vel = ObsTerm(func=mdp.body_ang_vel)
        gravity = ObsTerm(func=mdp.gravity_in_body)
        actuators = ObsTerm(func=mdp.actuator_state)
        target = ObsTerm(func=mdp.station_error)          # 5: target ahead/port, distance, heading error sin/cos

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    reset_boats = EventTerm(func=mdp.reset_boats, mode="reset")
    new_station = EventTerm(func=mdp.sample_station, mode="reset", params={"radius": (2.0, 10.0)})


@configclass
class RewardsCfg:
    progress = RewTerm(func=mdp.station_progress, weight=1.0)      # metres closer per step: a signal from any distance
    position = RewTerm(func=mdp.track_station, weight=1.0, params={"sigma": 2.0})   # paid for holding the spot
    heading = RewTerm(func=mdp.station_heading, weight=0.5, params={"sigma": 0.5})
    smooth = RewTerm(func=mdp.action_rate, weight=-0.05)


@configclass
class TerminationsCfg:
    capsized = DoneTerm(func=mdp.capsized)
    not_finite = DoneTerm(func=mdp.not_finite)
    left_station = DoneTerm(func=mdp.left_station, params={"max_distance": 40.0})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class StationKeepEnvCfg(HoldCourseEnvCfg):
    episode_length_s = 40.0
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
