"""Raised-platform course used by the Holepass-v2 jump-to-stair schedule."""

from dataclasses import dataclass

# The geometry/state tracker is shared with the already-tested Holepass-v1
# platform course.  The v2 environment owns its scene and reward integration;
# this local name keeps the new curriculum independent at the task boundary.
from ..holepassleg_v1.platform_course import PlatformCourse as _PlatformCourse
from ..holepassleg_v1.platform_course import PlatformCourseCfg as _PlatformCourseCfg


@dataclass
class StairCourseCfg(_PlatformCourseCfg):
    """Platform targets scale with stair height instead of flat-jump targets."""

    initial_jump_root_peak_m: float = 0.65
    jump_root_peak_m: float = 0.85
    initial_jump_wheel_center_m: float = 0.32
    jump_wheel_center_m: float = 0.52
    initial_jump_minimum_peak_m: float = 0.60
    jump_minimum_peak_m: float = 0.80


class StairCourse(_PlatformCourse):
    def __init__(self, count, device, cfg):
        super().__init__(count, device, cfg)
        self.jump_root_peak = self.stable_time.new_full(
            (count,), cfg.initial_jump_root_peak_m
        )
        self.jump_wheel_center = self.stable_time.new_full(
            (count,), cfg.initial_jump_wheel_center_m
        )
        self.jump_minimum_peak = self.stable_time.new_full(
            (count,), cfg.initial_jump_minimum_peak_m
        )

    def reset(self, ids, iteration, draw=None, jump_fraction=0.0):
        super().reset(ids, iteration, draw, jump_fraction)
        if iteration < self.cfg.difficulty_increase_iteration:
            self.jump_root_peak[ids] = self.cfg.initial_jump_root_peak_m
            self.jump_wheel_center[ids] = self.cfg.initial_jump_wheel_center_m
            self.jump_minimum_peak[ids] = self.cfg.initial_jump_minimum_peak_m
        else:
            self.jump_root_peak[ids] = self.cfg.jump_root_peak_m
            self.jump_wheel_center[ids] = self.cfg.jump_wheel_center_m
            self.jump_minimum_peak[ids] = self.cfg.jump_minimum_peak_m

__all__ = ["StairCourse", "StairCourseCfg"]
