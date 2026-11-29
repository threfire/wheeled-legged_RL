"""Holepass-v1: Dogleg Flat with gated one-policy jumping and no recovery."""

from dataclasses import asdict

from isaaclab.utils import configclass

from .dogleg_env_cfg import DoglegUnifiedEnvCfg
from .jump_course import JumpCourseCfg
from .platform_course import PlatformCourseCfg


@configclass
class HolepassV1EnvCfg(DoglegUnifiedEnvCfg):
    """Keep tested contactfix locomotion; replace recovery with a jump course."""

    unified_jump_course_cfg = asdict(JumpCourseCfg(
        enabled=True,
        iteration_start=1000,
        reset_fraction=0.15,
        reset_fraction_stages=((2000, 0.30),),
    ))

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16384
        self.terrain.num_envs = 16384
        self.commands.ranges.lin_vel_x = (-2.7, 2.7)
        self.height_range = [0.20, 0.42]
        # Explicitly empty: ordinary random/predefined ground leg resets remain,
        # but there are no forward/backward fallen-root recovery reset modes.
        self.predefined_reset_air = {"enabled": False, "modes": ()}
        for name, weight in self.unified_jump_course_cfg["reward_weights"].items():
            self.rewards[name] = weight


@configclass
class HolepassV1JumpHeightFinetuneEnvCfg(HolepassV1EnvCfg):
    """Height-qualified jump fine-tuning without dash or spin curricula."""

    unified_jump_course_cfg = asdict(JumpCourseCfg(
        enabled=True,
        iteration_start=0,
        reset_fraction=0.30,
        zero_command_fraction=0.25,
        minimum_peak_height_m=0.45,
        trigger_delay_s=(0.5, 1.0),
        takeoff_timeout_s=0.6,
        total_timeout_s=1.6,
        landing_stable_s=0.20,
        minimum_root_height_m=0.190,
        hard_root_height_m=0.175,
    ))

    def __post_init__(self):
        # Do not mutate the parent class's curriculum dictionary when another
        # task configuration is instantiated in the same Python process.
        self.unified_jump_course_cfg = dict(self.unified_jump_course_cfg)
        super().__post_init__()
        # Keep ordinary velocity commands only; no high-speed dash or spin
        # special-mode buckets during this focused jump fine-tuning run.
        for mode_name in ("dash", "spin_low", "spin_mid"):
            self.commands.special_modes[mode_name].rel_envs = 0.0
        self.unified_jump_course_cfg["iteration_start"] = 0
        self.unified_jump_course_cfg["reset_fraction"] = 0.30
        self.unified_jump_course_cfg["zero_command_fraction"] = 0.25
        self.unified_jump_course_cfg["reset_fraction_stages"] = ()
        self.unified_jump_course_cfg["minimum_peak_height_m"] = 0.45
        self.unified_jump_course_cfg["trigger_delay_s"] = (0.5, 1.0)
        self.unified_jump_course_cfg["takeoff_timeout_s"] = 0.6
        self.unified_jump_course_cfg["total_timeout_s"] = 1.6
        self.unified_jump_course_cfg["landing_stable_s"] = 0.20
        self.unified_jump_course_cfg["minimum_root_height_m"] = 0.190
        self.unified_jump_course_cfg["hard_root_height_m"] = 0.175


@configclass
class HolepassV1JumpHeightCurriculumEnvCfg(HolepassV1JumpHeightFinetuneEnvCfg):
    """Fresh-iteration height curriculum initialized from a 4500-step policy.

    The checkpoint supplies policy weights only.  This config deliberately
    counts its own iterations from zero: 0.45 m through iteration 999,
    0.50 m from 1000, and 0.55 m from 2000 onward.
    """

    def __post_init__(self):
        self.unified_jump_course_cfg = dict(self.unified_jump_course_cfg)
        super().__post_init__()
        self.unified_jump_course_cfg["target_root_height_m"] = 0.45
        self.unified_jump_course_cfg["target_root_height_stages"] = (
            (1000, 0.50),
            (2000, 0.55),
        )


@configclass
class HolepassV1JumpRefineEnvCfg(HolepassV1JumpHeightFinetuneEnvCfg):
    """Train a 0.45 m airborne peak followed by a stable landing."""

    virtual_gas_spring_enabled: bool = True
    platform_course_cfg: dict = asdict(PlatformCourseCfg())

    def __post_init__(self):
        super().__post_init__()
        self.unified_jump_course_cfg.update(
            iteration_start=1000,
            target_root_height_m=0.45,
            target_root_height_stages=(),
            minimum_airborne_s=0.08,
            minimum_airborne_rise_m=0.02,
            airborne_tuck_max_leg_m=0.20,
        )
        weights = dict(self.unified_jump_course_cfg["reward_weights"])
        weights.update({
            "jump_flight": 0.0,
            "jump_encourage": 0.0,
            "jump_upward_velocity": 0.0,
            # A wheel-supported upward motion provides feedback before the
            # inherited policy learns to generate positive liftoff velocity.
            "jump_push_velocity": 12.0,
            "jump_liftoff": 1.5,
            "jump_flight_height": 0.50,
            "jump_leg_tuck": 0.35,
            "jump_leg_extension_speed": 2.0,
            "jump_leg_asymmetry": -1.0,
            "jump_roll": -2.0,
            "jump_takeoff_extend": 1.5,
            "jump_takeoff_contact": -0.25,
            "jump_leg_short": 0.0,
            "jump_sequence_time": -1.0,
            "jump_leg_short_safety": 0.0,
            "jump_upright": 2.0,
            "jump_successful_landing": 1.5,
            "jump_missed_landing": -0.50,
        })
        self.unified_jump_course_cfg["reward_weights"] = weights
        self.rewards.update(weights)
        self.rewards.update(platform_wheel_clearance=3.0, platform_wheels_on_top=2.0, platform_success=4.0)
