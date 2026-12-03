"""Focused jump-to-stair curriculum for Holepass-leg v2."""

import copy
from dataclasses import asdict

from isaaclab.utils import configclass

from .progressive_pretraining_cfg_v2 import HolepassV2ProgressivePretrainingEnvCfg
from .jump_course_v2 import JumpCourseCfg
from .stair_course_v2 import StairCourseCfg


@configclass
class HolepassV2JumpStairEnvCfg(HolepassV2ProgressivePretrainingEnvCfg):
    """0-500 jump, 500-1500 22 cm stair, 1500-3000 42 cm stair."""

    stair_course_cfg = asdict(StairCourseCfg(
        iteration_start=500,
        difficulty_increase_iteration=1500,
        iteration_end=3000,
        reset_fraction=0.20,
        initial_height_m=0.22,
        height_m=0.42,
        spawn_distance_range_m=(1.20, 1.80),
        jump_distance_m=0.60,
        jump_flag_distance_range_m=(0.45, 0.65),
        jump_flag_fraction=1.0,
        jump_flag_duration_s=2.5,
        initial_approach_speed_range_mps=(0.25, 0.50),
        approach_speed_range_mps=(0.20, 0.40),
        stable_s=0.20,
        timeout_s=5.0,
    ))

    def __post_init__(self):
        super().__post_init__()

        # This run is intentionally limited to the requested jump and stair
        # curriculum; inherited height-step, airborne-reset and high-tuck
        # buckets would otherwise overlap the two experiments.
        self.height_command_special_modes_cfg = copy.deepcopy(
            self.height_command_special_modes_cfg
        )
        for mode in self.height_command_special_modes_cfg.get("modes", {}).values():
            mode["rel_envs"] = 0.0
        self.predefined_reset_air = {"enabled": False, "modes": ()}
        self.airborne_state_machine_cfg = copy.deepcopy(self.airborne_state_machine_cfg)
        self.airborne_state_machine_cfg["enabled"] = False
        self.high_tuck_course = copy.deepcopy(self.high_tuck_course)
        self.high_tuck_course["probability"] = 0.0
        for name in ("dash", "spin_low", "spin_mid"):
            self.commands.special_modes[name].rel_envs = 0.0

        self.unified_jump_course_cfg = asdict(JumpCourseCfg(
            enabled=True,
            iteration_start=0,
            reset_fraction=0.20,
            zero_command_fraction=0.20,
            reset_fraction_stages=((500, 0.0),),
            target_root_height_m=0.80,
            target_wheel_center_height_m=0.45,
            takeoff_timeout_s=0.80,
            total_timeout_s=2.20,
            landing_stable_s=0.20,
            minimum_root_height_m=0.17,
            hard_root_height_m=0.165,
            minimum_peak_height_m=0.75,
            push_velocity_saturation_mps=3.0,
            flight_leg_target_m=0.16,
            airborne_tuck_max_leg_m=None,
            reward_weights={
                "jump_encourage": 1.0,
                "jump_upward_velocity": 6.0,
                "jump_push_velocity": 0.0,
                "jump_flight_height": 0.0,
                "jump_peak_height_error": -10.0,
                "jump_wheel_center_height_error": -10.0,
                "jump_leg_tuck": 0.20,
                "jump_flight_leg_length_error": -2.0,
                "jump_leg_extension_speed": 0.0,
                "jump_leg_asymmetry": 0.0,
                "jump_roll": -1.0,
                "jump_takeoff_extend": 0.5,
                "jump_takeoff_contact": 0.0,
                "jump_leg_short": 1.5,
                "jump_wheel_clearance": 1.5,
                "jump_low_body_height": -3.0,
                "jump_sequence_time": -0.25,
                "jump_leg_short_safety": -3.0,
                "jump_upright": 3.5,
                "jump_successful_landing": 2.0,
                "jump_missed_landing": -0.75,
            },
        ))
        self.jump_phase_height_commands = {
            "preload_m": 0.18,
            "flight_tuck_m": 0.18,
            "landing_m": 0.20,
            "vertical_velocity_peak_min_mps": 0.50,
            "vertical_velocity_peak_drop_mps": 0.05,
        }
        self.rewards.update(self.unified_jump_course_cfg["reward_weights"])
        self.rewards.update(
            stair_wheel_clearance=2.0,
            stair_wheels_on_top=2.0,
            stair_landing_stability=3.0,
            stair_success=5.0,
        )
