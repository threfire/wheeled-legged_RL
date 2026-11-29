"""Dormant jump-course configuration. Deliberately not registered in Gym."""

from dataclasses import asdict

from isaaclab.utils import configclass

from .dogleg_contactfix_compare_env_cfg import DoglegUnifiedContactfixCompareEnvCfg
from .dogleg_jump_course import JumpCourseCfg


@configclass
class DoglegUnifiedJumpEnvCfg(DoglegUnifiedContactfixCompareEnvCfg):
    """Draft based on the current half-mesh/half-box Flat configuration.

    Registration must use DoglegUnifiedJumpEnv, not the standard DoglegEnv.
    Keep disabled until the user explicitly requests training integration.
    """

    unified_jump_course_cfg = asdict(JumpCourseCfg())

    def __post_init__(self):
        super().__post_init__()
        if self.unified_jump_course_cfg.get("enabled", False):
            for name, weight in self.unified_jump_course_cfg["reward_weights"].items():
                self.rewards[name] = weight
