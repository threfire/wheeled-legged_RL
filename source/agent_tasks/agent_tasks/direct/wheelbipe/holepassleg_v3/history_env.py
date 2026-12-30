"""与 V3 整车相同的两阶段课程，独立实验名、观测空间和策略。"""

from isaaclab.utils import configclass

from ..holepassleg_v2.jump_stair_env_v2 import HolepassV2JumpStairEnv
from .adaptive_env import AdaptiveCourseEnv
from .env_cfg import AdaptiveCfg, ProgressiveMJumpCfg, RunnerCfg
from .history_model import FRAME_DIM, POLICY_DIM
from .history_observations import HistoryObservations
from .history_ppo import register_history_policy


@configclass
class HistoryRunnerCfg(RunnerCfg):
    experiment_name = "holepassleg_v3_history"

    def __post_init__(self):
        super().__post_init__()
        self.policy.class_name = register_history_policy()


def _configure_history(cfg):
    if cfg.observation_space != FRAME_DIM or cfg.observation_noise_model is not None:
        raise ValueError("V3-History 需要 V3 的 35 维单帧观测，仅使用环境内的噪声和延迟")
    cfg.observation_space = POLICY_DIM


@configclass
class HistoryMJumpCfg(ProgressiveMJumpCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_history(self)


@configclass
class HistoryAdaptiveCfg(AdaptiveCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_history(self)


class HistoryMJumpEnv(HistoryObservations, HolepassV2JumpStairEnv):
    pass


class HistoryAdaptiveEnv(HistoryObservations, AdaptiveCourseEnv):
    pass
