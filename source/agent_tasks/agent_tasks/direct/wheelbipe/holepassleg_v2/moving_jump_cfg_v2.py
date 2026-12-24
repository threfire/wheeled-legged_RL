"""Stationary jump practice followed by low-speed moving jumps."""

import copy

from isaaclab.utils import configclass

from .jump_stair_cfg_v2 import HolepassV2JumpStairEnvCfg


@configclass
class HolepassV2MovingJumpEnvCfg(HolepassV2JumpStairEnvCfg):
    """Keep jumpstair rewards but replace the stair stage with moving jumps."""

    moving_jump_lin_vel_x_range = (0.20, 0.40)

    def __post_init__(self):
        super().__post_init__()

        # Keep the jumpstair jump setup and rewards. Iteration 500 is a
        # continuation of in-place jumps; iteration 1000 adds a 10% moving
        # jump bucket while retaining the 20% in-place bucket.
        self.stair_course_cfg = copy.deepcopy(self.stair_course_cfg)
        self.stair_course_cfg["reset_fraction"] = 0.0

        self.unified_jump_course_cfg = copy.deepcopy(self.unified_jump_course_cfg)
        self.unified_jump_course_cfg.update(
            iteration_start=0,
            reset_fraction=0.20,
            zero_command_fraction=0.20,
            reset_fraction_stages=((1000, 0.30),),
        )
