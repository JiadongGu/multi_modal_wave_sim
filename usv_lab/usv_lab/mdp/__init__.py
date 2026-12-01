"""The toolbox: pieces (terms) every boat task is built from. Moving, sensing, rewards, endings, starting.

Safe to import before Isaac starts (no isaaclab.envs import anywhere in this package).
"""

from .actions import UsvThrustAction, UsvThrustActionCfg
from .events import create_water, reset_boats, sample_course
from .observations import actuator_state, body_ang_vel, body_lin_vel, course, course_error, gravity_in_body, yaw
from .rewards import action_rate, track_heading, track_speed, zero_reward
from .terminations import capsized, not_finite, time_out, touched_vessel, vessel_too_far
