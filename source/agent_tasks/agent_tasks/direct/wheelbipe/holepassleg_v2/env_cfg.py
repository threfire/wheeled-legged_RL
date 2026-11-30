"""Independent Holepass-leg v2 flat configuration; six policy actions."""
import copy
import math
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
import agent_tasks.manager.mdp.isaaclab as mdp
from agent_world.assets.holepassleg_v2 import HolepassV2_CFG, MODEL
from .mechanism_env_cfg_v2 import HolepassV2MechanismEnvCfg, HolepassV2MechanismEventCfg
from .ppo_cfg_v2 import HolepassV2PPORunnerCfg
from .rewards_cfg_v2 import apply_holepass_v2_rewards


@configclass
class HolepassV2EventCfg(HolepassV2MechanismEventCfg):
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_vel_b, mode="reset",
        params={"pose_range": {"roll": (-.15, .15), "pitch": (-.15, .15), "yaw": (-3.14, 3.14)},
                "velocity_range": {}},
    )
    # Restore V14's spring-specific reset randomization with the new name.
    spring_damping = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset", min_step_count_between_reset=720,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_gas_spring_slider"),
                "stiffness_distribution_params": (.01, .01),
                "damping_distribution_params": (.5, 1.5), "operation": "scale", "distribution": "uniform"},
    )


@configclass
class HolepassV2FlatEnvCfg(HolepassV2MechanismEnvCfg):
    # These CAD rollers have their own names; the inherited .*_guide_link
    # expression matches none of them. Include all eight in both contact lists.
    chassis_roller_body_names: tuple[str, ...] = tuple(
        f"chassis_roller_{index}_link" for index in range(1, 9)
    )
    training_progress_steps_per_iteration = 24
    termination_duration_steps = 20
    height_range = [0.18, 0.42]
    robot_cfg = HolepassV2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    events = HolepassV2EventCfg()
    use_spring = True
    spring_name = [".*_gas_spring_slider"]
    virtual_gas_spring_enabled = False
    # Absolute targets in the new XML's zero frame. The full validated IK
    # domain needs about -194.2..150.5 deg; retain a software margin, no hard
    # angular stops and no inherited default-pose shift of the clipping window.
    leg_target_limits_relative_to_default = False
    lower_joint_limit = math.radians(-200.)
    upper_joint_limit = math.radians(200.)
    use_joint_vel_random_start = True
    leg_joint_vel_range = [-math.pi / 2., math.pi / 2.]
    wheel_joint_vel_range = [-50., 50.]
    gimbal_yaw_velocity_range = (-math.pi, math.pi)
    # Velocity sampling must not be overridden by the inherited fixed heading.
    gimbal_heading_control_cfg = {"enabled": False}
    spring_settings = dict(mode="linear", constant_force=240., random_force=[-50., 50.],
                           spring_offset=MODEL["spring"]["q_max_m"],
                           linear_up=MODEL["spring"]["compressed_force_N"],
                           linear_down=MODEL["spring"]["extended_force_N"],
                           linear_length=MODEL["spring"]["stroke_m"],
                           damping=False, rand_stretch_damping_range=[300., 800.],
                           rand_contract_damping_range=[300., 800.])

    def __post_init__(self):
        super().__post_init__()
        # Keep the V14 numerical baseline, but make the reward selection owned
        # by Holepass-v2. Apply after the copied base post-init settings.
        apply_holepass_v2_rewards(self)
        # Override the inherited V14 timing after its __post_init__: physics
        # 250 Hz, policy/control 50 Hz. Scope this change to Holepass-v2.
        self.sim.dt = 1. / 250.
        self.decimation = 5
        self.sim.render_interval = self.decimation
        self.contact_sensor.update_period = self.sim.dt
        # Sample inside the actual 109.5-397 mm mechanical envelope.
        self.leg_length_range = list(MODEL["ik"]["reset_length_range_m"])
        self.predefined_reset_ground = copy.deepcopy(self.predefined_reset_ground)
        self.predefined_reset_ground["leg_length"] = self.leg_length_range.copy()
        for mode in self.predefined_reset_ground.get("modes", {}).values():
            mode["leg_length"] = self.leg_length_range.copy()

