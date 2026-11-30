"""A separate task; existing Dogleg and Holepass assets are unchanged."""
import gymnasium as gym

gym.register(
    id="Robotics-Dogleg-Holepass-v2",
    entry_point=f"{__name__}.env:HolepassV2Env",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV2FlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg"},
)
