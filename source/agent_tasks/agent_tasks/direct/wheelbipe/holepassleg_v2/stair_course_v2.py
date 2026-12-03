"""Raised-platform course used by the Holepass-v2 jump-to-stair schedule."""

# The geometry/state tracker is shared with the already-tested Holepass-v1
# platform course.  The v2 environment owns its scene and reward integration;
# this local name keeps the new curriculum independent at the task boundary.
from ..holepassleg_v1.platform_course import PlatformCourse as StairCourse
from ..holepassleg_v1.platform_course import PlatformCourseCfg as StairCourseCfg

__all__ = ["StairCourse", "StairCourseCfg"]
