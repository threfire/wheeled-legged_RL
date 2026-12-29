"""Independent Holepass-leg v2 flat configuration; six policy actions."""
import copy
import math
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
import agent_tasks.manager.mdp.isaaclab as mdp
from agent_world.assets.holepassleg_v2 import HolepassV2_CFG, MODEL
from agent_world.assets.holepass_wheel import fitted_wheels
from .mechanism_env_cfg_v2 import HolepassV2MechanismEnvCfg, HolepassV2MechanismEventCfg
from .ppo_cfg_v2 import HolepassV2PPORunnerCfg
from .rewards_cfg_v2 import apply_holepass_v2_rewards


@configclass
class HolepassV2EventCfg(HolepassV2MechanismEventCfg):
    # 主动髋关节阻力由辨识执行器计算，不再叠加旧版绝对摩擦。
    leg_front_joint_frictions = None
    leg_rear_joint_frictions = None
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
                "damping_distribution_params": (.8, 1.2), "operation": "scale", "distribution": "uniform"},
    )


@configclass
class HolepassV2FlatEnvCfg(HolepassV2MechanismEnvCfg):
    # These CAD rollers have their own names; the inherited .*_guide_link
    # expression matches none of them. Include all eight in both contact lists.
    chassis_roller_body_names: tuple[str, ...] = tuple(
        f"chassis_roller_{index}_link" for index in range(1, 9)
    )
    training_progress_steps_per_iteration = 24
    use_identified_wheels: bool = True
    use_wheel_pi: bool = True
    # 纯延迟使用毫秒偏移量，其余按各轴标称值缩放。
    hip_plant_ranges = dict(inertia=(.85, 1.15), coulomb=(.6, 1.4), viscous=(.7, 1.3),
                            delay_ms=(-1., 1.), tau=(.8, 1.2))
    wheel_plant_ranges = dict(coulomb=(.6, 1.4), viscous=(.7, 1.3), inertia=(.85, 1.15))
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
                           seal_friction_N=40., seal_friction_half_range_N=10., seal_velocity_mps=.01,
                           spring_offset=MODEL["spring"]["q_max_m"],
                           linear_up=MODEL["spring"]["compressed_force_N"],
                           linear_down=MODEL["spring"]["extended_force_N"],
                           linear_length=MODEL["spring"]["stroke_m"],
                           # 关闭旧版分段阻尼，滑块执行器和 spring_damping 事件统一管理。
                           damping=False)

    def __post_init__(self):
        super().__post_init__()
        spring = self.spring_settings
        if not (0 <= spring["seal_friction_half_range_N"] <= spring["seal_friction_N"]
                and spring["seal_velocity_mps"] > 0):
            raise ValueError("气弹簧摩擦范围须非负，平滑速度须为正")
        # Keep the V14 numerical baseline, but make the reward selection owned
        # by Holepass-v2. Apply after the copied base post-init settings.
        apply_holepass_v2_rewards(self)
        # Override the inherited V14 timing after its __post_init__: physics
        # 250 Hz, policy/control 50 Hz. Scope this change to Holepass-v2.
        self.sim.dt = 1. / 250.
        self.robot_cfg = self.robot_cfg.copy()
        self.act_delay_cfg = {**self.act_delay_cfg, "leg_actions": [0, 1]}
        if self.events is not None and self.events.robot_joint_stiffness_and_damping is not None:
            # 滑块只使用专属阻尼事件，避免通用增益事件再次缩放。
            self.events.robot_joint_stiffness_and_damping.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names="(?!.*_gas_spring_slider$).*"
            )
        if self.use_identified_wheels:
            self.robot_cfg.actuators["wheel"] = fitted_wheels(
                self.robot_cfg.actuators["wheel"], MODEL, 4, self.use_wheel_pi and self.use_wheel_vel_control
            )
            # 轮轴阻力在 WheelDrive 逐回合抽样，避免 PhysX 旧事件重复施加。
            if self.events is not None:
                self.events.wheel_joint_frictions = None
            for name, (low, high) in self.wheel_plant_ranges.items():
                if not 0 < low <= high:
                    raise ValueError(f"无效的轮端随机化范围 {name}")
            wheel = self.robot_cfg.actuators["wheel"]
            for name, cad in wheel.link_inertia.items():
                if self.wheel_plant_ranges["inertia"][0] * (cad + wheel.armature[name]) <= cad:
                    raise ValueError(f"{name} 随机总惯量必须大于轮体 CAD 惯量")
            self.act_delay_cfg = {**self.act_delay_cfg, "wheel_actions": [0, 1]}
        self.decimation = 5
        self.sim.render_interval = self.decimation
        self.contact_sensor.update_period = self.sim.dt
        # Sample inside the actual 109.5-397 mm mechanical envelope.
        self.leg_length_range = list(MODEL["ik"]["reset_length_range_m"])
        self.predefined_reset_ground = copy.deepcopy(self.predefined_reset_ground)
        self.predefined_reset_ground["leg_length"] = self.leg_length_range.copy()
        for mode in self.predefined_reset_ground.get("modes", {}).values():
            mode["leg_length"] = self.leg_length_range.copy()

