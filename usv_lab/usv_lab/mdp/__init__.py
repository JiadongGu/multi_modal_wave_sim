"""The toolbox: pieces (terms) every boat task is built from. Moving, sensing, rewards, endings, starting.

Safe to import before Isaac starts (no isaaclab.envs import anywhere in this package).
"""

from .actions import UsvThrustAction, UsvThrustActionCfg
from .events import create_water, place_obstacles, reset_boats, sample_course, sample_station, sample_waypoints
from .observations import (actuator_state, body_ang_vel, body_lin_vel, course, course_error, gravity_in_body, nearest_obstacles,
                           nearest_traffic,
                           station,
                           station_error, to_body_xy, waypoint_targets, waypoints, yaw)
from .rewards import (action_rate, cross_track, line_distance, off_line, station_heading, station_progress, track_heading,
                      track_speed, track_station, waypoint_progress, zero_reward)
from .terminations import (all_waypoints_reached, capsized, hit_obstacle, hit_traffic, left_station, not_finite, time_out, touched_vessel,
                           vessel_too_far)
from .alongside import (alongside_error, base_command, ended_badly, ended_by, residual_size, in_slot, reset_alongside, sea_state_levels, slot, slot_errors,
                        slot_heading, slot_hold, slot_position, slot_progress, slot_speed)
from .transit import (goal_distance, goal_error, goal_progress, goal_reached, near_miss, nearest_gap,
                      place_obstacles_on_route, replace_traffic, sample_goal, sea_hs, time_left, time_spent,
                      traffic_level_obs, traffic_levels, traffic_plan)
from .corridor import (channel_pose, corridor_levels, corridor_sea_levels, lidar_stack, nearest_clutter, place_corridor,
                       previous_action)
from .vop import vop_labels, vop_map, vop_mark_reset, vop_reward  # noqa: F401
