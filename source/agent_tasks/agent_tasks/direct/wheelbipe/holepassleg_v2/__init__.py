"""A separate task; existing Dogleg and Holepass assets are unchanged."""
import gymnasium as gym

gym.register(
    id="Robotics-Dogleg-Holepass-v2",
    entry_point=f"{__name__}.env:HolepassV2Env",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV2FlatEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg"},
)

# A separate curriculum branch. The original flat ID keeps its original class.
gym.register(
    id="Robotics-Dogleg-Holepass-HeightResponse-v2",
    entry_point=f"{__name__}.height_response_env_v2:HolepassV2HeightResponseEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.height_response_env_cfg_v2:HolepassV2HeightResponseEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-Landing-v2",
    entry_point=f"{__name__}.landing_env_v2:HolepassV2LandingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.landing_env_cfg_v2:HolepassV2LandingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-Progressive-Pretraining-v2",
    entry_point=(
        f"{__name__}.progressive_pretraining_env_v2:"
        "HolepassV2ProgressivePretrainingEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.progressive_pretraining_cfg_v2:"
            "HolepassV2ProgressivePretrainingEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-Jump-Stair-v2",
    entry_point=(
        f"{__name__}.jump_stair_env_v2:HolepassV2JumpStairEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.jump_stair_cfg_v2:HolepassV2JumpStairEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-Moving-Jump-v2",
    entry_point=(
        f"{__name__}.jump_stair_env_v2:HolepassV2JumpStairEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.moving_jump_cfg_v2:HolepassV2MovingJumpEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-Rough-v2",
    entry_point=(
        f"{__name__}.rough_env_v2:HolepassV2RoughEnv"
    ),
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            f"{__name__}.rough_env_cfg_v2:HolepassV2RoughEnvCfg"
        ),
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg_v2:HolepassV2PPORunnerCfg",
    },
)
