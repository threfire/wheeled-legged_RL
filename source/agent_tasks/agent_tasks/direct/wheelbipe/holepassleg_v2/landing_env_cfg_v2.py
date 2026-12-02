"""V14 Flat-v1 landing pretraining adapted to the Holepass v2 mechanism."""
import copy
import math

from isaaclab.utils import configclass

from .env_cfg import HolepassV2FlatEnvCfg


@configclass
class HolepassV2LandingEnvCfg(HolepassV2FlatEnvCfg):
    predefined_reset_air = {
        "enabled": True,
        "modes": (
            {
                "name": "air_1",
                "prob": 0.30,
                "iteration_start": 0,
                "iteration_end": -1,
                "pose_range": {
                    "z": (0.12, 0.42),
                    "roll": (-0.1, 0.1),
                    "pitch": (-0.2, 0.2),
                    "yaw": (-math.pi, math.pi),
                },
                "velocity_range": {
                    "x": (-2.5, 2.5), "y": (-0.5, 0.5), "z": (0.0, 0.0),
                    "roll": (-0.05, 0.05), "pitch": (-0.1, 0.1), "yaw": (-0.5, 0.5),
                },
                "command_limits": {
                    "duration_s": 3.0,
                    "lin_vel_x": (-2.5, 2.5),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-0.5 * math.pi, 0.5 * math.pi),
                    "height": (0.18, 0.42),
                },
                "leg_length_range": (0.15, 0.35),
                "leg_angle_range": (-0.25 * math.pi, 0.25 * math.pi),
            },
        ),
    }
    high_tuck_course = {
        "iteration_start": 1500,
        "probability": 0.15,
        "initial_height_range": (0.35, 0.42),
        "low_height_m": 0.18,
        "height_tolerance_m": 0.02,
        "stable_duration_s": 0.20,
        "stable_vertical_speed_mps": 0.10,
        "setup_timeout_s": 4.0,
        "hold_low_s": 1.20,
        "wheel_contact_force_n": 1.0,
        "lift_clearance_m": 0.01,
    }

    def __post_init__(self):
        super().__post_init__()
        # On the flat plane ground z is zero, so absolute height matches the
        # landing machine's relative height without extra terrain ray sensors.
        self.enable_state_machines = True
        self.airborne_state_machine_cfg = copy.deepcopy(self.airborne_state_machine_cfg)
        airborne = self.airborne_state_machine_cfg
        airborne["enabled"] = True
        for mode in self.commands.special_modes.values():
            mode.iteration_start = 0

        airborne["reward_scales"].update(
            undesired_contact=25.0, flat_orientation_y_v=0.0,
            termination=6.0, track_height_square=0.0, foot_bound_square=0.0,
        )
        # The rear2 limit term in V14 Flat-v1 uses V14's joint geometry.
        # Holepass v2 keeps its own actuator and mechanism limits.
        airborne["reward_additions"].update(
            airborne_wheel_heading_x_centering={
                "type": "wheel_heading_x_centering",
                "wheel_contact_duration_s": 0.02, "base_contact_duration_s": 0.02,
                "wheel_heading_z_max": -0.1, "sigma": 0.02,
            },
            airborne_air_wheel_zero_torque_exp={
                "type": "wheel_zero_torque_exp", "sigma": 1.5,
                "before_wheel_contact_duration_s": 0.02, "contact_mode": "any_wheel",
            },
            airborne_precontact_wheel_directional_speed={
                "type": "wheel_directional_speed", "start": 0.0, "full": 10.0,
                "command_x_threshold": 1.0, "root_x_threshold": 1.0, "reduce": "min",
                "before_wheel_contact_duration_s": 0.02, "contact_mode": "any_wheel",
            },
            airborne_precontact_wheel_directional_speed_shortfall={
                "type": "wheel_directional_speed_shortfall", "start": 0.0, "full": 10.0,
                "command_x_threshold": 1.0, "root_x_threshold": 1.0, "reduce": "min",
                "require_wheel_contact_timer_started": True,
                "before_wheel_contact_duration_s": 0.05, "contact_mode": "any_wheel",
            },
        )
        self.rewards.update(
            airborne_wheel_heading_x_centering=10.0,
            airborne_air_wheel_zero_torque_exp=20.0,
            airborne_precontact_wheel_directional_speed=10.0,
            airborne_precontact_wheel_directional_speed_shortfall=-10.0,
        )
