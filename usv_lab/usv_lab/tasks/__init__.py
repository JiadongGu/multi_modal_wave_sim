"""Task registration. Imported by Isaac Lab through the `isaaclab.tasks` entry point."""

import gymnasium as gym

gym.register(
    id="Usv-Float-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.usv_manager_env_cfg:UsvFloatManagerEnvCfg"},
)

gym.register(
    id="Usv-HoldCourse-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hold_course_cfg:HoldCourseEnvCfg",
        "skrl_cfg_entry_point": f"{__name__}.agents:skrl_hold_course_ppo.yaml",
    },
)

gym.register(
    id="Usv-Float-Tanker-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.float_tanker_cfg:FloatTankerEnvCfg"},
)

for _id, _cfg, _agent in (("Usv-StationKeep-v0", "station_keep_cfg:StationKeepEnvCfg", "skrl_station_keep_ppo.yaml"),
                          ("Usv-Waypoints-v0", "waypoints_cfg:WaypointsEnvCfg", "skrl_waypoints_ppo.yaml"),
                          ("Usv-PathFollow-v0", "waypoints_cfg:PathFollowEnvCfg", "skrl_path_follow_ppo.yaml")):
    gym.register(
        id=_id,
        entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.{_cfg}", "skrl_cfg_entry_point": f"{__name__}.agents:{_agent}"},
    )

gym.register(
    id="Usv-Float-Obstacles-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.obstacles_cfg:FloatObstaclesEnvCfg"},
)

gym.register(
    id="Usv-Float-Traffic-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.traffic_cfg:FloatTrafficEnvCfg"},
)

gym.register(
    id="Usv-Refuel-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.refuel_cfg:RefuelEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_refuel_ppo.yaml"},
)

gym.register(
    id="Usv-Refuel-Residual-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.refuel_cfg:RefuelResidualEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_refuel_residual_ppo.yaml"},
)

gym.register(
    id="Usv-Transit-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.transit_cfg:TransitEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_transit_ppo.yaml"},
)

gym.register(
    id="Usv-Transit-Critic-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.transit_cfg:TransitCriticEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_transit_critic_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-Waves-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorWavesEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_waves_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-SS3-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorSS3EnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_ss3_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-SS4-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorSS4EnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_ss4_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-VOP-Rew-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorVopRewEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_vop_rew_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-VOP-In-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorVopInEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_vop_in_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-VOP-Both-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorVopBothEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_vop_both_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-Waves-VOP-Both-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorWavesVopBothEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_waves_vop_both_ppo.yaml"},
)

gym.register(
    id="Usv-Corridor-Waves-VOP-Wave-v0",
    entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:CorridorWavesVopWaveEnvCfg",
            "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_waves_vop_wave_ppo.yaml"},
)

# Lidar height study (11 Dec): Usv-Corridor[-SS3|-SS4|-Waves]-L10/-L14-v0 (lidar 1.0 / 1.4 m; plain tasks 0.6 m).
for _sea, _cls in (("", ""), ("SS3-", "SS3"), ("SS4-", "SS4"), ("Waves-", "Waves")):
    for _h in ("L10", "L14"):
        gym.register(
            id=f"Usv-Corridor-{_sea}{_h}-v0",
            entry_point=f"{__name__}.usv_manager_env:UsvManagerEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.corridor_cfg:Corridor{_cls}{_h}EnvCfg",
                    "skrl_cfg_entry_point": f"{__name__}.agents:skrl_corridor_{_sea.lower().replace('-', '_')}{_h.lower()}_ppo.yaml"},
        )
