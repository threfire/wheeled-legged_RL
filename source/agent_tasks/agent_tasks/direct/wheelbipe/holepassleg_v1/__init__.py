"""Independent Holepass-v1 task; does not alter existing V14 registrations."""

import gymnasium as gym


gym.register(
    id="Robotics-Dogleg-Holepass-v1",
    entry_point=f"{__name__}.env:HolepassV1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV1EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HolepassV1PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-JumpHeight-Finetune-v1",
    entry_point=f"{__name__}.env:HolepassV1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV1JumpHeightFinetuneEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HolepassV1PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-JumpHeight-Curriculum-v1",
    entry_point=f"{__name__}.env:HolepassV1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV1JumpHeightCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HolepassV1PPORunnerCfg",
    },
)

gym.register(
    id="Robotics-Dogleg-Holepass-JumpRefine-v1",
    entry_point=f"{__name__}.env:HolepassV1Env",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:HolepassV1JumpRefineEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:HolepassV1PPORunnerCfg",
    },
)
