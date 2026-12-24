"""V14 rotation-rough terrain adapted to the independent Holepass-v2 task."""

import copy

from isaaclab.utils import configclass

import agent_tasks.manager.mdp.isaaclab as mdp
from agent_world.assets.holepassleg_v2 import ASSET_DIR

from .cfg_utils_v2 import (
    HOLEPASS_V2_ROTATION_TERRAIN_COMMAND_OVERRIDES_1,
    HOLEPASS_V2_ROTATION_TERRAIN_COMMAND_OVERRIDES_2,
    _apply_holepass_v2_rough_runtime_cfg,
)
from .progressive_pretraining_cfg_v2 import HolepassV2ProgressivePretrainingEnvCfg


@configclass
class HolepassV2RoughEnvCfg(HolepassV2ProgressivePretrainingEnvCfg):
    """Rough locomotion, slope spinning, and a small retained jump bucket."""

    rough_terrain_generator_cfg = copy.deepcopy(mdp.RM_ROTATION_TERRAINS_CFG_99)
    rough_terrain_command_overrides_cfg = copy.deepcopy(
        HOLEPASS_V2_ROTATION_TERRAIN_COMMAND_OVERRIDES_1
    )
    rough_height_offset_curriculum_cfg = {
        "enabled": False,
        "interval": 500,
        "max_iteration": 5000,
        "num_levels": 11,
        "steps_per_iteration": 24,
        "random_reset_up_to_current_level": False,
        "random_reset_after_max": True,
        "randomize_type_on_random_reset": True,
    }
    rough_terrain_boundary_reset_cfg = {
        "enabled": True,
        "margin": 0.5,
        "use_inner_terrain_area": False,
    }
    moving_jump_lin_vel_x_range = (0.20, 0.40)

    def __post_init__(self):
        super().__post_init__()
        self.robot_cfg.spawn.usd_path = str(ASSET_DIR / "holepassleg_v2_upper_simple.usda")
        # V14 Rotation-Rough does not include a terrain with guaranteed
        # adjacent height families. Add one four-quadrant patch so the robot
        # regularly straddles a slope, an inverse slope, stairs, and rough
        # ground at once.
        self.rough_terrain_generator_cfg = copy.deepcopy(
            self.rough_terrain_generator_cfg
        )
        self.rough_terrain_generator_cfg.sub_terrains["fort_for_rm"] = copy.deepcopy(
            mdp.FOUR_QUAD_MIX_FOR_RM
        )
        self.rough_terrain_command_overrides_cfg = copy.deepcopy(
            self.rough_terrain_command_overrides_cfg
        )
        self.rough_terrain_command_overrides_cfg["fort_for_rm"] = copy.deepcopy(
            HOLEPASS_V2_ROTATION_TERRAIN_COMMAND_OVERRIDES_2["fort_for_rm"]
        )
        _apply_holepass_v2_rough_runtime_cfg(self)

        # The imported CAD USD has an extra base_link container, as in the
        # Holepass-v2 contact/IK validation asset.
        self.height_scanner.prim_path = "/World/envs/env_.*/Robot/base_link/base_link"
        self.left_wheel_height_scanner.prim_path = (
            "/World/envs/env_.*/Robot/base_link/left_wheel_link"
        )
        self.right_wheel_height_scanner.prim_path = (
            "/World/envs/env_.*/Robot/base_link/right_wheel_link"
        )

        # Rough locomotion owns the terrain curriculum. Turn off the inherited
        # flat height-step/high-tuck buckets, but retain a small jump bucket.
        for mode in self.height_command_special_modes_cfg.get("modes", {}).values():
            mode["rel_envs"] = 0.0
        self.high_tuck_course = copy.deepcopy(self.high_tuck_course)
        self.high_tuck_course["probability"] = 0.0

        # Keep V14 Rough-v1's air-recovery exposure from the beginning. Its
        # reset lower bound was already adapted to Holepass-v2's 17 cm limit.
        self.predefined_reset_air = copy.deepcopy(self.predefined_reset_air)
        self.predefined_reset_air["enabled"] = True
        for mode in self.predefined_reset_air.get("modes", ()):
            mode["iteration_start"] = 0
        self.airborne_state_machine_cfg = copy.deepcopy(self.airborne_state_machine_cfg)
        self.airborne_state_machine_cfg["enabled"] = True
        self.airborne_state_machine_cfg["iteration_start"] = 0
        terrain_resample = copy.deepcopy(
            self.airborne_state_machine_cfg.get("terrain_command_resample", {})
        )
        terrain_resample["enabled"] = True
        terrain_resample["lin_vel_x_sign_from_current"] = True
        terrain_resample["profiles"] = {
            name: {
                "lin_vel_x": (-1.5, 1.5),
                "lin_vel_y": (0.0, 0.0),
                "ang_vel_z": (-1.0, 1.0),
            }
            for name in self.rough_terrain_generator_cfg.sub_terrains
        }
        self.airborne_state_machine_cfg["terrain_command_resample"] = terrain_resample

        # Match the V14 Rough-v1 mix: dash 20%, each spin tier 10%.
        for name, fraction in (("dash", 0.20), ("spin_low", 0.10), ("spin_mid", 0.10)):
            self.commands.special_modes[name].iteration_start = 0
            self.commands.special_modes[name].rel_envs = fraction

        # V14 Rotation-Rough relaxes effort/power penalties to keep enough
        # drive authority on uneven contacts; keep the rest of Holepass-v2's
        # accepted flat reward map unchanged.
        self.rewards["joint_torque"] = -1.0e-5
        self.rewards["wheel_power"] = -1.0e-5

        # Match the 2500pt moving-jump timing and rewards, while retaining
        # Rough's 5% reset bucket split 2:1 stationary to moving.
        self.unified_jump_course_cfg = copy.deepcopy(self.unified_jump_course_cfg)
        self.unified_jump_course_cfg.update(
            enabled=True,
            iteration_start=0,
            reset_fraction=0.05,
            zero_command_fraction=0.05 * (2.0 / 3.0),
            reset_fraction_stages=(),
            target_root_height_m=0.80,
            target_root_height_stages=(),
            target_wheel_center_height_m=0.45,
            target_wheel_center_height_stages=(),
            minimum_peak_height_m=0.75,
            takeoff_timeout_s=0.80,
            total_timeout_s=2.20,
            hard_root_height_m=None,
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
        )
        self.jump_phase_height_commands = copy.deepcopy(self.jump_phase_height_commands)
        self.jump_phase_height_commands["landing_m"] = 0.20
        self.rewards.update(self.unified_jump_course_cfg["reward_weights"])

        # Dense rough terrain has more simultaneous contacts than flat runs.
        self.sim.physx.gpu_collision_stack_size = 2**28
