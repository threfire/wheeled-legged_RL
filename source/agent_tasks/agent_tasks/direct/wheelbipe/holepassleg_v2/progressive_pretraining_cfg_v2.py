"""Cumulative flat pretraining schedule for Holepass-leg v2."""

import copy
from dataclasses import asdict

from isaaclab.utils import configclass

from .height_response_env_cfg_v2 import HolepassV2HeightResponseEnvCfg
from .jump_course_v2 import JumpCourseCfg


@configclass
class HolepassV2ProgressivePretrainingEnvCfg(HolepassV2HeightResponseEnvCfg):
    """Height response, airborne recovery, high tuck, then stationary jumps."""

    unified_jump_course_cfg = asdict(JumpCourseCfg(
        enabled=True,
        iteration_start=2200,
        reset_fraction=0.20,
        zero_command_fraction=0.20,
        target_root_height_m=0.45,
        target_root_height_stages=((2200, 0.45), (2700, 0.55), (3200, 0.65)),
        target_wheel_center_height_m=0.15,
        target_wheel_center_height_stages=((2200, 0.15), (2700, 0.25), (3200, 0.35)),
        takeoff_timeout_s=0.6,
        total_timeout_s=1.6,
        landing_stable_s=0.20,
        minimum_root_height_m=0.170,
        hard_root_height_m=0.165,
        push_velocity_saturation_mps=3.0,
        minimum_peak_height_m=0.45,
        minimum_airborne_s=0.0,
        minimum_airborne_rise_m=0.0,
        airborne_tuck_max_leg_m=None,
        reward_weights={
            # Fudan-style upward-speed shaping: a light general jump cue and
            # a stronger positive-vz reward while airborne. Keep the custom
            # peak-height and wheel-height objectives below unchanged.
            "jump_encourage": 1.0,
            "jump_upward_velocity": 6.0,
            "jump_push_velocity": 0.0,
            "jump_flight_height": 0.0,
            "jump_peak_height_error": -10.0,
            "jump_wheel_center_height_error": -10.0,
            "jump_leg_tuck": 0.20,
            "jump_low_body_height": -3.0,
            "jump_upright": 2.0,
            "jump_successful_landing": 1.5,
            "jump_missed_landing": -0.50,
        },
    ))

    jump_phase_height_commands = {
        "preload_m": 0.18,
        "flight_tuck_m": 0.18,
        "landing_m": 0.30,
        "vertical_velocity_peak_min_mps": 0.50,
        "vertical_velocity_peak_drop_mps": 0.05,
    }
    height_step_command_ranges = {
        "lin_vel_x": (-1.0, 1.0),
        "ang_vel_z": (-1.0, 1.0),
    }

    def __post_init__(self):
        super().__post_init__()
        self.height_command_special_modes_cfg = copy.deepcopy(
            self.height_command_special_modes_cfg
        )
        self.height_command_special_modes_cfg.update(
            min_episode_time=0.0,
            normal_commands_only=True,
            max_abs_lin_vel_x=None,
            max_abs_ang_vel_z=None,
        )
        modes = self.height_command_special_modes_cfg["modes"]
        modes["height_step_small"].update(
            rel_envs=0.20,
            iteration_start=200,
        )
        modes["height_step_fast"].update(
            rel_envs=0.20,
            iteration_start=700,
        )

        # Keep the three inherited velocity modes active from iteration zero,
        # but reserve only five percent of eligible non-standing envs each.
        for name in ("dash", "spin_low", "spin_mid"):
            mode = self.commands.special_modes[name]
            mode.rel_envs = 0.05
            mode.iteration_start = 0

        # The V14-style airborne reset is introduced at iteration 1200.
        self.predefined_reset_air = copy.deepcopy(self.predefined_reset_air)
        for mode in self.predefined_reset_air.get("modes", ()):
            mode["iteration_start"] = 1200
            pose_range = mode.setdefault("pose_range", {})
            # pose_range.z is an offset from the default root z (0.38 m).
            # Set its lower sample so the actual terrain-relative root height
            # can start at 0.17 m, as requested for this pretraining group.
            pose_range["z"] = (0.17 - 0.38, pose_range.get("z", (0.0, 0.42))[1])
        self.airborne_state_machine_cfg = copy.deepcopy(self.airborne_state_machine_cfg)
        self.airborne_state_machine_cfg["iteration_start"] = 1200

        self.high_tuck_course = copy.deepcopy(self.high_tuck_course)
        self.high_tuck_course["iteration_start"] = 1700
        self.high_tuck_course["airborne_fraction"] = 0.50
        self.high_tuck_course["airborne_initial_height_range"] = (0.45, 0.55)
        self.high_tuck_course["airborne_wheel_clearance_m"] = 0.005

        self.unified_jump_course_cfg = copy.deepcopy(self.unified_jump_course_cfg)
        self.rewards.update(self.unified_jump_course_cfg["reward_weights"])
        # Continue the accepted yaw01 baseline from the inherited checkpoint.
        self.rewards["track_ang_vel_z_square"] = -0.1
        self.rewards.update(
            height_step_early_tracking=0.0,
            height_step_directed_vertical_speed=6.0,
            height_step_mean_vertical_speed=0.0,
            height_step_vertical_speed_variance=0.0,
            track_height_exp_tight=1.25,
            track_height_square=-1.25,
        )
