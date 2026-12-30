"""V3 整车与裸骨架训练任务，与 V2 共享控制器、奖励与课程实现。"""
import gymnasium as gym

for suffix, environment, config in (
    ("", "env:HolepassV2Env", "FlatCfg"),
    ("-HeightResponse", "height_response_env_v2:HolepassV2HeightResponseEnv", "HeightCfg"),
    ("-Progressive-Pretraining", "progressive_pretraining_env_v2:HolepassV2ProgressivePretrainingEnv", "ProgressiveCfg"),
    ("-Moving-Jump", "jump_stair_env_v2:HolepassV2JumpStairEnv", "MovingCfg"),
    ("-MJump-Transfer", "jump_stair_env_v2:HolepassV2JumpStairEnv", "ProgressiveMJumpCfg"),
    ("-Extension-Turn", "jump_stair_env_v2:HolepassV2JumpStairEnv", "HighSpeedTurnCfg"),
    ("-Extension-Pellets", "rough_env:RoughCourseEnv", "PelletCfg"),
    ("-Extension-SplitLevel", "rough_env:RoughCourseEnv", "SplitLevelCfg"),
    ("-Extension-Stairs", "rough_env:RoughCourseEnv", "StairsCfg"),
    ("-Extension-Adaptive", "adaptive_env:AdaptiveCourseEnv", "AdaptiveCfg"),
):
    package = __package__ if environment.startswith(("rough_env:", "adaptive_env:")) else f"{__package__.rsplit('.', 1)[0]}.holepassleg_v2"
    gym.register(
        id=f"Robotics-Dogleg-Holepass{suffix}-v3",
        entry_point=f"{package}.{environment}",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.env_cfg:RunnerCfg",
        },
    )

for suffix, course in (("MJump-Transfer", "MJump"), ("Extension-Adaptive", "Adaptive")):
    gym.register(
        id=f"Robotics-Dogleg-Holepass-History-{suffix}-v3",
        entry_point=f"{__name__}.history_env:History{course}Env",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.history_env:History{course}Cfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.history_env:HistoryRunnerCfg",
        },
    )
