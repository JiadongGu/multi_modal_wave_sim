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
