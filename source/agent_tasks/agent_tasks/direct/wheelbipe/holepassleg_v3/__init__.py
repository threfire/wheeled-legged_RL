"""V3 整车与裸骨架训练任务，与 V2 共享控制器、奖励与课程实现。"""
import gymnasium as gym

for suffix, environment, config in (
    ("", "env:HolepassV2Env", "FlatCfg"),
    ("-HeightResponse", "height_response_env_v2:HolepassV2HeightResponseEnv", "HeightCfg"),
    ("-Progressive-Pretraining", "progressive_pretraining_env_v2:HolepassV2ProgressivePretrainingEnv", "ProgressiveCfg"),
    ("-Moving-Jump", "jump_stair_env_v2:HolepassV2JumpStairEnv", "MovingCfg"),
):
    gym.register(
        id=f"Robotics-Dogleg-Holepass{suffix}-v3",
        entry_point=f"{__package__.rsplit('.', 1)[0]}.holepassleg_v2.{environment}",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.env_cfg:RunnerCfg",
        },
    )
