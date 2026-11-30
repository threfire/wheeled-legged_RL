# Holepass-leg v2 local snapshot of wheelbipe_V14/env_cfg.py (flat and events).
# Numerical settings and method bodies preserved; edit this v2 copy independently.

# =============================================================================
# Copyright (c) 2026 SCUTRobotLab
# SPDX-License-Identifier: MIT
#
# Part of the wheeled-legged_RL project.
# See LICENSE for full license terms.
#
# Authors:
#     Zhang Zhirui <2231625449@qq.com>
#     Cui Yu       <ctty694@gmail.com>
# =============================================================================

from collections import OrderedDict
from dataclasses import field
import copy
import torch

import agent_tasks.manager.mdp.isaaclab as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelCfg, UniformNoiseCfg
from .base_env_cfg_v2 import HolepassV2BaseEventCfg, HolepassV2LocomotionBaseEnvCfg
from agent_world.assets.holepassleg_v2 import HolepassV2_CFG
from agent_tasks.manager.mdp.terrain import TerrainCommandOverrideCfg
from .cfg_utils_v2 import *
from .rewards_cfg_v2 import HOLEPASS_V2_REWARD_WEIGHTS


@configclass
class HolepassV2LocomotionEventCfg(HolepassV2BaseEventCfg):
    """Event configuration for the Wheelbipe V14 direct RL environments."""

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            # "mass_distribution_params": (1.0, 1.4),
            "mass_distribution_params": (0.9, 1.3),
            "operation": "scale",
        },
    )
    # add_gimbal_mass = EventTerm(
    #     func=mdp.randomize_rigid_body_mass,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["gimbal_yaw_link", "gimbal_pitch_link"]),
    #         "mass_distribution_params": (0.9, 1.1),
    #         "operation": "scale",
    #     },
    # )
    base_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    base_inertia = None
    add_leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=[
                    ".*_front1_link",
                    ".*_front2_link",
                    ".*_front3_link",
                    ".*_front4_link",
                    ".*_rear1_link",
                    ".*_rear2_link",
                    ".*_spring1_link",
                    ".*_spring2_link",
                    "gimbal_yaw_link",
                    "gimbal_pitch_link",
                ],
            ),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    # add_leg_mass = None
    add_wheel_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_link"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    wheels_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_link"),
            "inertia_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    wheels_inertia = None
    # gimbal_com = EventTerm(
    #     func=mdp.randomize_rigid_body_com,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["gimbal_yaw_link", "gimbal_pitch_link"]),
    #         "com_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "z": (-0.01, 0.01)},
    #     },
    # )
    # gimbal_inertia = EventTerm(
    #     func=mdp.randomize_rigid_body_inertia,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names=["gimbal_yaw_link", "gimbal_pitch_link"]),
    #         "inertia_distribution_params": (0.8, 1.2),
    #         "operation": "scale",
    #     },
    # )
    # gimbal_inertia = None
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.04, 0.04), "y": (-0.02, 0.02), "z": (-0.02, 0.02)},
        },
    )
    base_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "static_friction_range": (0.01, 0.1),
            "dynamic_friction_range": (0.01, 0.1),
            "restitution_range": (0.02, 0.2),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    guide_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_guide_link"),
            "static_friction_range": (0.1, 0.7),
            "dynamic_friction_range": (0.1, 0.7),
            "restitution_range": (0.01, 0.1),
            "num_buckets": 8,
            "make_consistent": True,
        },
    )
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_wheel_link"),
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.02, 0.2),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    # legs_act_joint_frictions = EventTerm(
    #     func=mdp.randomize_joint_parameters_v1,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_rear1_joint", ".*_front1_joint"]),
    #         "static_friction_distribution_params": (0.25, 1.0),
    #         "dynamic_friction_distribution_params": (0.15, 0.6),
    #         "viscous_friction_distribution_params": (0.05, 0.25),
    #         # "armatuleft_wheel_link material=static=1.1905 dynamic=0.9076 restitution=0.1467 contact=|F|=10.43 peak=33.36re_distribution_params": (0.001, 0.003),
    #         "operation": "add",
    #         "distribution": "uniform",
    #     },
    # )
    leg_front_joint_frictions = EventTerm(
        func=mdp.randomize_joint_parameters_v1,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_front1_joint"]),
            # "static_friction_distribution_params": (2.0, 4.0),
            # "dynamic_friction_distribution_params": (1.0, 2.0),
            # "viscous_friction_distribution_params": (0.02, 0.1),
            # "armature_distribution_params": (0.001, 0.003),
            # "static_friction_distribution_params": (1.5, 2.0),
            # "dynamic_friction_distribution_params": (1.4, 1.8),
            # "viscous_friction_distribution_params": (0.01, 0.1),
            "static_friction_distribution_params": (0.25, 1.0),
            "dynamic_friction_distribution_params": (0.25, 1.0),
            "viscous_friction_distribution_params": (0.05, 0.2),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    leg_rear_joint_frictions = EventTerm(
        func=mdp.randomize_joint_parameters_v1,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_rear1_joint"]),
            # "static_friction_distribution_params": (1.5, 3.0),
            # "dynamic_friction_distribution_params": (0.75, 1.5),
            # "viscous_friction_distribution_params": (0.01, 0.1),
            # "armature_distribution_params": (0.001, 0.003),
            # "static_friction_distribution_params": (0.9, 1.4),
            # "dynamic_friction_distribution_params": (0.8, 1.2),
            # "viscous_friction_distribution_params": (0.01, 0.1),
            "static_friction_distribution_params": (0.25, 1.0),
            "dynamic_friction_distribution_params": (0.25, 1.0),
            "viscous_friction_distribution_params": (0.05, 0.2),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    wheel_joint_frictions = EventTerm(
        func=mdp.randomize_joint_parameters_v1,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            "static_friction_distribution_params": (0.05, 0.25),
            # "static_friction_distribution_params": (0.025, 0.125),
            # "dynamic_friction_distribution_params": (0.025, 0.125),
            # "dynamic_friction_distribution_params": (0.05, 0.25),
            "viscous_friction_distribution_params": (0.0, 0.01),
            # "viscous_friction_distribution_params": (0.0, 0.005),
            # "armature_distribution_params": (0.00, 0.003),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    # wheel_joint_frictions = None
    legs_inact_joint_frictions = EventTerm(
        func=mdp.randomize_joint_parameters_v1,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    ".*_rear2_joint",
                    ".*_front2_joint",
                    ".*_front3_joint",
                    ".*_front4_joint",
                    ".*_spring1_joint",
                ],
            ),
            "static_friction_distribution_params": (0.05, 0.1),
            # "dynamic_friction_distribution_params": (0.025, 0.05),
            # "dynamic_friction_distribution_params": (0.05, 0.1),
            "viscous_friction_distribution_params": (0.01, 0.025),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    # spring_frictions = EventTerm(
    #     func=mdp.randomize_joint_parameters_v1,
    #     mode="startup",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", joint_names=".*_spring2_joint"),
    #         "static_friction_distribution_params": (0.1, 1.0),
    #         "viscous_friction_distribution_params": (25., 75.),
    #         "operation": "add",
    #         "distribution": "uniform",
    #     },
    # )
    gimbal_joint_frictions = EventTerm(
        func=mdp.randomize_joint_parameters_v1,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["gimbal_yaw_joint", "gimbal_pitch_joint"]),
            "static_friction_distribution_params": (0.002, 0.01),
            # "dynamic_friction_distribution_params": (0.001, 0.005),
            # "dynamic_friction_distribution_params": (0.002, 0.01),
            "viscous_friction_distribution_params": (0.002, 0.01),
            # "armature_distribution_params": (0.0, 0.002),
            "operation": "add",
            "distribution": "uniform",
        },
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            # "stiffness_distribution_params": (0.75, 1.5),
            # "damping_distribution_params": (0.75, 1.5),
            "stiffness_distribution_params": (0.75, 1.25),
            "damping_distribution_params": (0.75, 1.25),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    spring_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_spring2_joint"),
            "stiffness_distribution_params": (0.01, 0.01),
            # "damping_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.5, 1.5),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    leg_effort_noise = EventTerm(
        func=mdp.randomize_actuator_effort_output,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*_front1_joint",".*_rear1_joint"]),
            # 输出力矩扰动：tau = clip(tau_nominal * scale + bias + N(0, noise_std))
            # 默认配置不改变行为，需要训练时可把 scale/bias/noise_std 的范围放开。
            "effort_scale_distribution_params": (0.8, 1.1),
            "effort_bias_distribution_params": (0.0, 0.0),
            "effort_noise_std_distribution_params": (0.0, 0.0),
            "distribution": "uniform",
        },
    )
    wheel_effort_noise = EventTerm(
        func=mdp.randomize_actuator_effort_output,
        min_step_count_between_reset=720,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wheel_joint"),
            # 输出力矩扰动：tau = clip(tau_nominal * scale + bias + N(0, noise_std))
            # 默认配置不改变行为，需要训练时可把 scale/bias/noise_std 的范围放开。
            "effort_scale_distribution_params": (0.9, 1.1),
            "effort_bias_distribution_params": (0.0, 0.0),
            "effort_noise_std_distribution_params": (0.0, 0.0),
            "distribution": "uniform",
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform_vel_b,
        mode="reset",
        params={
            "pose_range": {
                "roll": (-0.15, 0.15),
                "pitch": (-0.15, 0.15),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {},
        },
    )


@configclass
class HolepassV2LocomotionEnvCfg(HolepassV2LocomotionBaseEnvCfg):
    """Configuration for the Wheelbipe V14 direct RL environment with flat terrain."""

    # PPO runner 每轮采集步数，用于从 common_step_counter 外推训练 iteration。
    training_progress_steps_per_iteration = 24

    # Temporarily disable domain randomization for V14 training.
    events = HolepassV2LocomotionEventCfg()
    # curriculum = CurriculumCfgV14()
    curriculum = None
    play_keep_done_reset = True
    # reset_heading_axis_aligned_only = True
    robot_cfg: ArticulationCfg = HolepassV2_CFG.replace(prim_path="/World/envs/env_.*/Robot").copy()
    # robot_cfg: ArticulationCfg = Wheelbipe_HOLEPASS_V2_No_Gimbal_CFG.replace(prim_path="/World/envs/env_.*/Robot").copy()
    # robot_cfg = Wheelbipe_HOLEPASS_V2_2_NG_CFG.replace(prim_path="/World/envs/env_.*/Robot").copy()

    legs_act_name = robot_cfg.actuators["legs_act"].joint_names_expr
    legs_inact_name = robot_cfg.actuators["legs_inact"].joint_names_expr
    wheel_name = robot_cfg.actuators["wheel"].joint_names_expr
    spring_name = robot_cfg.actuators["spring"].joint_names_expr
    gimbal_yaw_name = robot_cfg.actuators["gimbal_yaw"].joint_names_expr
    gimbal_pitch_name = robot_cfg.actuators["gimbal_pitch"].joint_names_expr
    use_gimbal = True
    # gimbal_yaw_name = None
    # gimbal_pitch_name = None

    gimbal_pitch_target_pos: float = -0.5
    gimbal_yaw_velocity_range: tuple[float, float] = (-torch.pi, torch.pi)
    ordered_leg_joint_names = HOLEPASS_V2_ORDERED_LEG_JOINT_NAMES
    ordered_leg_body_names = HOLEPASS_V2_ORDERED_LEG_BODY_NAMES
    # links_length = HOLEPASS_V2_LINKS_LENGTH
    # alpha_offset = HOLEPASS_V2_ALPHA_OFFSET

    mute_wheel_pos_obs = True
    default_height_cmd = 0.22

    obs_delay_cfg = {
        "root_ang_vel_b": [1, 4],
        "projected_gravity_b": [1, 4],
        "joint_pos": [1, 4],
        "joint_vel": [1, 4],
    }
    # obs_delay_cfg = {
    #     "root_ang_vel_b": [2, 5],
    #     "projected_gravity_b": [2, 5],
    #     "joint_pos": [2, 5],
    #     "joint_vel": [2, 5],
    # }
    obs_history_len = 10
    obs_default_time_lag = 1
    use_obs_delay = True

    act_delay_cfg = {
        "leg_actions": [1, 3],
        "wheel_actions": [1, 3],
    }
    # act_delay_cfg = {
    #     "leg_actions": [1, 4],
    #     "wheel_actions": [1, 4],
    # }
    use_act_delay = True

    # Temporarily disable observation noise for V14 training.
    ''' noise '''
    self_obs_noise_cfg = {
        'root_ang_vel_b': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.25, n_max=0.25)),
        'projected_gravity_b': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.05, n_max=0.05)),
        'joint_pos': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.025, n_max=0.025)),
        'leg_joint_vel': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.5, n_max=0.5)),
        'wheel_joint_vel': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-1.0, n_max=1.0)),
        'joint_torque': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.25, n_max=0.25)),
        'lin_vel': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.1, n_max=0.1)),
        'height': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.01, n_max=0.01)),
    }

    # self_act_noise_cfg = {
    #     'leg_actions': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.025, n_max=0.025)),
    #     'wheel_actions': NoiseModelCfg(noise_cfg=UniformNoiseCfg(n_min=-0.5, n_max=0.5)),
    # }
    self_act_noise_cfg = None

    spring_settings = dict(
        mode = 'linear', # 'constant','linear','curve'
        constant_force = 240., # 固定弹簧力
        random_force = [-50.,50.], # 随机弹簧力范围
        # spring_offset = 0.03876, # 初始位置弹簧压缩行程m
        spring_offset = 0.06076,
        linear_up = 600.*1.0, # 线性模式下最大压缩弹簧力N
        linear_down = 400.*1.0, # 线性模式下最小压缩弹簧力N
        linear_length = 0.07, # 线性模式下弹簧力从最小到最大变化的行程m
        damping = False,
        rand_stretch_damping_range = [300,800],
        rand_contract_damping_range = [300,800],
    )

    use_leg_length_as_height = False
    height_range = [0.20, 0.42]
    terrain_command_overrides: dict[str, TerrainCommandOverrideCfg] = field(default_factory=dict)
    terrain_command_switch_hold_steps: int = 0
    use_absolute_height = True
    use_wheel_vel_control = True
    front_rear_joint_limit_rewards_enabled = False
    rear2_rear1_joint_limit_lower = -1.0 / 180.0 * torch.pi
    rear2_rear1_joint_limit_upper = 68.5 / 180.0 * torch.pi
    rear2_rear1_joint_limit_boundary_ratio = 0.03
    rear2_rear1_joint_limit_lower_boundary_ratio = 0.03
    rear2_rear1_joint_limit_upper_boundary_ratio = 0.03
    rear2_rear1_joint_limit_vel_threshold = 10.0

    links_length = [0.1134,0.135,0.210]
    alpha_offset = [-6.61/180.*torch.pi,
                    torch.pi,
                    29.7/180.*torch.pi,
                    (180.-6.61-2*29.7)/180.*torch.pi,
                    (29.7)/180.*torch.pi,
                    29.7/180.*torch.pi]
    leg_length_range = [0.13,0.32]
    leg_angle_range = [-0.5*torch.pi,0.75*torch.pi]
    use_predefined_leg_random_start = True
    predefined_reset_ground = copy.deepcopy(HOLEPASS_V2_PREDEFINED_RESET_GROUND)
    enable_state_machines = False
    termination_duration_enabled = True
    termination_duration_steps = 20
    reset_heading_target_terminate_enabled = False
    reset_heading_target_terminate_threshold_deg = 20.0
    ctrl_mode_obs_enabled = True
    ctrl_mode_obs_dim = 7
    ctrl_mode_obs_layout = (
        "normal",
        "stair",
        "slope",
        "recover",
        "jump",
        "height_target",
        "state_time",
    )
    # Backward-compatible aliases. Prefer ctrl_mode_obs_* for new configs.
    jump_takeoff_extra_obs_enabled = ctrl_mode_obs_enabled
    jump_takeoff_extra_obs_dim = ctrl_mode_obs_dim
    jump_takeoff_extra_obs_layout = ctrl_mode_obs_layout
    jump_takeoff_extra_obs_slope_terrain_names = (
        "slope_for_rm_low",
        "slope_for_rm_high",
        "inv_slope_for_rm_low",
        "inv_slope_for_rm_high",
        "stair_slope_for_rm_low",
        "stair_slope_for_rm_high",
        "inv_stair_slope_for_rm_low",
        "inv_stair_slope_for_rm_high",
        "cliff_inv_stair_slope_for_rm",
        "cliff_inv_stair_slope_tall_for_rm",
    )

    airborne_state_machine_cfg = {
        "enabled": False,
        "allowed_terrain_names": (),
        "not_allowed_terrain_names": (),
        "enter": {
            "wheel_radius": 0.06,
            "body_height_threshold": 0.3,
            "wheel_clearance_threshold": 0.08,
            "duration_s": 0.02,
        },
        "target_height": {
            # 关闭后 airborne 状态机不再修改高度奖励的目标高度，
            # 也不再改写高度奖励使用的参考高度计算口径。
            "enabled": False,
            "bias": 0.12,
            "max": 0.36,
        },
        "landing_trajectory": {
            "enabled": False,
            # 任一轮接触计时达到该阈值后，若还在下落，则初始化一次落地缓冲轨迹。
            "start_wheel_contact_duration_s": 0.02,
            # 固定时长结束时的参考高度；若触发起点低于 target_height + min_height_margin，则不规划。
            "target_height": 0.22,
            # 固定时长结束时的参考 z 速度，默认 0，且不会允许配置为正值。
            "end_vel_z": 0.0,
            "min_height_margin": 0.02,
            # 只有 z 方向速度小于 -min_down_vel 时才触发，避免轻微噪声启动轨迹。
            "min_down_vel": 0.2,
            # 固定二次轨迹总时长；到 duration_s 时刚好到达终点高度和终点速度。
            "duration_s": 0.3,
            # 可选加速度上限；若二次轨迹所需常加速度超过该值，则不启动本次轨迹。
            "max_abs_acc": 30.0,
        },
        "exit": {
            "wheel_contact_force_threshold": 20.0,
            "wheel_contact_height_threshold": 0.15,
            "wheel_contact_duration_s": 0.3,
            "base_contact_force_threshold": 5.0,
            "base_contact_duration_s": 0.25,
            "max_duration_s": 1.,
        },
        "reward_scales": {
            "undesired_contact": 25.0,
            # "flat_orientation_y_v": 2.0,
            # "flat_orientation_x_v": 2.0,
            "foot_bound_square": 1.0,
            # "track_height_exp_tight": 1.0,
            # "track_height_square": 0.0,
            "termination": 3,
        },
        "reward_full": {
        },
        "reward_additions": {
        },
        "terrain_command_resample": {
            "enabled": False,
            # 进入 airborne 时按概率决定是否启用本次 airborne 临时速度命令覆盖。
            # profiles 的 key 默认就是地形名；也可在 profile 内用 terrain_names 指定多个地形。
            "prob": 0.15,
            # True 时，lin_vel_x 重采样符号跟当前目标速度保持一致：
            # 当前目标为正则只采样 >=0，为负则只采样 <=0。
            "lin_vel_x_sign_from_current": True,
            "profiles": {
                "high_stair_for_rm": {
                    "lin_vel_x": [(-1.5, 1.5)],
                    # "lin_vel_x": [(-0., 0.)],
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
                "high_speed_stair_for_rm": {
                    "lin_vel_x": [(-1.5, 1.5)],
                    # "lin_vel_x": [(-0., 0.)],
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
                "low_speed_stair_for_rm": {
                    "lin_vel_x": [(-1.5, 1.5)],
                    # "lin_vel_x": [(-0., 0.)],
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
            },
        },
    }
    jump_takeoff_permission_cfg = {
        # 独立于 special_modes 的跳跃许可层。采样到许可的 env 才允许
        # jump_takeoff_state_machine 的 random/flag/manual trigger 生效。
        "enabled": False,
        # 每次 command resample 时，对所有 env 独立采样许可的比例。
        # 它不占用 special_mode 桶，因此可以和 spin/dash 等模式同时存在。
        "rel_envs": 0.0,
        "iteration_start": 0,
        "iteration_end": -1,
        "steps_per_iteration": 24,
        # None 表示只提供跳跃许可，不覆盖速度命令。
        # 配置后优先级高于 normal/special_mode，低于 terrain command override。
        "ranges": None,
        # None 表示不覆盖 height_cmd。配置后同样低于 terrain height override。
        "height_range": None,
    }
    wheel_forward_scan_cfg = {
        "enabled": False,
        "scan": {
            "forward_offset": 0.5,
        },
        "detect": {
            "step_height_min": 0.12,
            "step_height_max": 0.14,
            "wall_height": 0.14,
        },
        "height_cmd": {
            "bias": 0.16,
            "hold_s": 2.0,
            "max": 0.40,
        },
    }
    undesired_contact_force_threshold = 3.0
    desired_contact_force_threshold = 5.0

    use_frame_stack = False
    num_obs_hist = 1
    num_privileged_obs_hist = 1

    vel_upright_gate_enabled: bool = False
    vel_upright_gate_sigma: float = 0.1
    vel_orientation_y_gate_enabled: bool = False
    vel_orientation_y_gate_full_deg: float = 5.0
    vel_orientation_y_gate_zero_deg: float = 20.0
    vel_height_gate_enabled: bool = False
    vel_height_gate_mode: str = "linear_band"
    vel_height_gate_full_error: float = 0.05
    vel_height_gate_zero_error: float = 0.1
    vel_height_gate_tracker_sigma: float = 0.02
    height_upright_gate_enabled: bool = False
    height_upright_gate_sigma: float = 0.1
    stand_still_deadzone_enabled: bool = True
    stand_still_deadzone_threshold: float = 0.1
    wheel_motor_z_axis_align_ref_y_offset: float = 0.20855
    wheel_motor_z_axis_align_tolerance: float = 0.0
    wheel_motor_z_axis_align_sigma: float = 0.01
    wheel_motor_z_axis_align_tight_sigma: float = 0.001
    play_wheel_motor_z_axis_align_debug: bool = False
    play_wheel_motor_z_axis_align_debug_interval: int = 50
    play_wheel_motor_z_axis_align_debug_env_id: int = 0
    play_wheel_material_debug: bool = True
    play_wheel_material_debug_interval: int = 50
    play_wheel_material_debug_env_id: int = 0

    debug_value_diagnosis: bool = False
    debug_value_diagnosis_interval: int = 50
    debug_value_diagnosis_topk: int = 3
    debug_value_diagnosis_threshold_only: bool = False
    debug_value_diagnosis_thresholds: dict = {
        "reward_total_abs": 1.0,
        "reward_term_abs": 0.5,
        "state_joint_vel_wheel_abs": 120.0,
        "state_root_lin_vel_b_abs": 20.0,
        "state_root_ang_vel_b_abs": 20.0,
        "state_applied_torque_abs": 350.0,
        "obs_policy_abs": 100.0,
        "obs_critic_abs": 100.0,
    }
    obs_input_clip_cfg: dict = HOLEPASS_V2_BASIC_OBS_CLIP
    # Promote the stable observation scaling from experiment 001 into the default
    # V14 flat task so the policy is not dominated by high-magnitude velocity terms.
    obs_input_scale_enabled: bool = True
    obs_input_scale_streams: tuple[str, ...] = ("policy","critic")
    obs_input_scale_cfg: dict = HOLEPASS_V2_BASIC_OBS_SCALE
    joint_pos_obs_encoding: str = "raw"
    privileged_extra_obs_enabled: bool = True
    privileged_extra_obs_dim: int = 39
    num_single_privileged_obs = 71
    state_space = 71
    privileged_extra_joint_count: int = 6
    privileged_extra_wheel_count: int = 2
    privileged_extra_body_count: int = 1
    privileged_extra_inertia_body_count: int = 0
    privileged_extra_material_body_count: int = 2
    # privileged extra obs 的实体选择使用名字/正则配置，避免依赖 robot 内部 body/joint 顺序。
    privileged_extra_joint_names: tuple[str, ...] = (
        ".*_rear1_joint",
        ".*_front1_joint",
        ".*_wheel_joint",
    )
    privileged_extra_wheel_body_names: tuple[str, ...] = (
        "left_wheel_link",
        "right_wheel_link",
    )
    privileged_extra_body_names: tuple[str, ...] = (
        "base_link",
        # *HOLEPASS_V2_ORDERED_LEG_BODY_NAMES,
        # "left_wheel_link",
        # "right_wheel_link",
        # "gimbal_yaw_link",
        # "gimbal_pitch_link",
    )
    privileged_extra_inertia_body_names: tuple[str, ...] = (
        # "base_link",
        # "left_wheel_link",
        # "right_wheel_link",
        # "gimbal_yaw_link",
        # "gimbal_pitch_link",
    )
    privileged_extra_material_body_names: tuple[str, ...] = (
        "left_wheel_link",
        "right_wheel_link",
    )
    obs_input_clip_cfg = HOLEPASS_V2_EXTRA_OBS_CLIP
    obs_input_scale_cfg = HOLEPASS_V2_EXTRA_OBS_SCALE
    debug_obs_alert_threshold: float = 120.0
    debug_obs_alert_topk: int = 3
    debug_obs_alert_print_interval: int = 1

    # REWARD MAP HOLEPASS_V2_FLAT:
    # - 仅直接作用于 HolepassV2LocomotionEnvCfg 及继承后未重写 rewards 的 flat 类任务。
    # - Log 只会显示实际进入 reward_terms 且 cfg.rewards 中存在的键。
    orientation_x_bias = 2.
    orientation_x_sigma = 3.
    orientation_x_A = 2.
    orientation_y_bias = 2.
    orientation_y_sigma = 3.
    orientation_y_A = 2.
    orientation_x_square_sigma = 4.
    orientation_y_square_sigma = 2.
    flat_pitch_tanh_sigma = 0.1
    flat_roll_tanh_sigma = 0.05
    foot_bound_dist = 0.12
    foot_bound_square_sigma = 2.
    foot_bound_exp_pen_sigma = 0.2
    foot_bound_exp_sigma = 0.02
    foot_bound_ssquare_sigma = 8.
    lin_vel_xy_sigma = 0.5
    lin_vel_xy_tight_sigma = 0.1
    lin_vel_xy_soft_sigma = 1.5
    high_speed_pen_sigma = 1.0
    ang_vel_z_sigma = 0.25
    ang_vel_z_square_sigma = 0.5
    high_angVel_pen_sigma = 1.0
    height_sigma = 0.025
    height_square_sigma = 10.
    base_height_bound = 0.2
    pen_base_too_low_sigma = 5.
    orientation_y_exp_sigma = 0.02
    orientation_x_exp_sigma = 0.01
    lin_vel_err_constraint = 1.0
    ang_vel_err_constraint = 0.8
    height_err_constraint = 0.15
    no_fork_square_sigma = 5.
    rewards = copy.deepcopy(HOLEPASS_V2_REWARD_WEIGHTS)

    def __post_init__(self):
        super().__post_init__()
        _apply_holepass_v2_flat_runtime_optimizations(self)
        # if getattr(self.terrain, "terrain_type", None) == "plane":
        #     self.terrain = copy.deepcopy(self.terrain)
        #     self.terrain.physics_material = None
        if bool(getattr(self, "use_leg_length_as_height", False)):
            self.use_absolute_height = False
            self.enable_state_machines = False
            self.airborne_state_machine_cfg = copy.deepcopy(self.airborne_state_machine_cfg)
            self.airborne_state_machine_cfg["enabled"] = False
            self.wheel_forward_scan_cfg = copy.deepcopy(self.wheel_forward_scan_cfg)
            self.wheel_forward_scan_cfg["enabled"] = False

        self._apply_ctrl_mode_obs_cfg()

        if bool(getattr(self, "use_absolute_height", False)):
            self.height_scanner = None
            _disable_holepass_v2_wheel_height_scanners(self)
        else:
            _enable_holepass_v2_body_height_scanner(self)
            if bool(self.airborne_state_machine_cfg.get("enabled", False)) or bool(
                getattr(self, "wheel_forward_scan_cfg", {}).get("enabled", False)
            ) or bool(
                getattr(self, "stair_state_machine_cfg", {}).get("enabled", False)
            ) or bool(
                getattr(self, "jump_takeoff_state_machine_cfg", {}).get("enabled", False)
            ):
                _enable_holepass_v2_wheel_height_scanners(self)
            else:
                _disable_holepass_v2_wheel_height_scanners(self)

        if hasattr(self, "use_frame_stack") and self.use_frame_stack:
            self.observation_space = self.num_obs_hist * getattr(self, "num_single_obs", 28)
        self.state_space = self.num_privileged_obs_hist * getattr(self, "num_single_privileged_obs", 32)

        # self.commands = mdp.UniformVelocityCommandCfg(
        #     asset_name="robot",
        #     resampling_time_range=(7.0, 15.0),
        #     rel_standing_envs=0.1,
        #     rel_heading_envs=0.5,
        #     heading_command=True,
        #     heading_control_stiffness=1.0,
        #     debug_vis=False,
        #     ranges=mdp.UniformVelocityCommandCfg.Ranges(
        #         lin_vel_x=(-2.5, 2.5),
        #         lin_vel_y=(0.0, 0.0),
        #         ang_vel_z=(-torch.pi, torch.pi),
        #         heading=(-torch.pi, torch.pi),
        #     ),
        # )

        # ── SpecialModeUniformVelocityCommand ──
        # 各特殊模式按 rel_envs 占非站立环境的比例独立分配（互斥、无优先级）。
        # 每个 env 单独掷 U(0,1) 选桶，兼容逐 env 重采样；模式顺序每次随机打乱。
        # 模式可配置 iteration_start/iteration_end 按训练轮次启停；
        # iteration 由 env 根据 common_step_counter 外推，无需 runner 每轮回调。
        # 模式 ranges 的每个字段支持单区间 ``(low, high)`` 或多区间 ``[(l1,h1), (l2,h2)]``，
        # 多区间时按宽度比例随机选一段再均匀采样。
        self.commands = mdp.SpecialModeUniformVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(5.0, 15.0),
            rel_standing_envs=0.1,
            rel_heading_envs=0.5,
            heading_command=True,
            heading_control_stiffness=5.0,
            debug_vis=False,
            special_mode_min_episode_time=5.0,
            special_mode_require_stable=False,
            special_mode_stable_projected_gravity_xy_norm_max=0.5,
            special_mode_stable_root_lin_vel_b_abs_max=3.0,
            special_mode_stable_root_ang_vel_b_abs_max=10.0,
            ranges=mdp.SpecialModeUniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-2.7, 2.7),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-2.*torch.pi, 2.*torch.pi),
                heading=(-torch.pi, torch.pi),
            ),
            special_modes={
                # 模式0 — 纯自旋：20% 非站立环境
                "spin_low": mdp.SpecialModeEntryCfg(
                    rel_envs=0.15,
                    iteration_start=3000,
                    iteration_end=-1,      # 永不过期
                    disable_jump_takeoff=False,
                    debug_print=False,
                    ranges=mdp.SpecialModeEntryCfg.Ranges(
                        lin_vel_x=(-0.1, 0.1),
                        lin_vel_y=(0.0, 0.0),
                        ang_vel_z=[(2.*torch.pi, 3.25*torch.pi), (-3.25*torch.pi, -2.*torch.pi)],
                    ),
                ),
                "spin_mid": mdp.SpecialModeEntryCfg(
                    rel_envs=0.15,
                    iteration_start=4000,
                    iteration_end=-1,      # 永不过期
                    disable_jump_takeoff=False,
                    debug_print=False,
                    ranges=mdp.SpecialModeEntryCfg.Ranges(
                        lin_vel_x=(-0.1, 0.1),
                        lin_vel_y=(0.0, 0.0),
                        ang_vel_z=[(3.25*torch.pi, 4.5*torch.pi), (-4.5*torch.pi, -3.25*torch.pi)],
                    ),
                ),
                # "spin_high": mdp.SpecialModeEntryCfg(
                #     rel_envs=0.1,
                #     iteration_start=5000,
                #     iteration_end=-1,      # 永不过期
                #     debug_print=False,
                #     ranges=mdp.SpecialModeEntryCfg.Ranges(
                #         lin_vel_x=(-0.1, 0.1),
                #         lin_vel_y=(0.0, 0.0),
                #         ang_vel_z=[(4.5*torch.pi, 5.5*torch.pi), (-4.5*torch.pi, -5.5*torch.pi)],
                #     ),
                # ),
                # 模式1 — 高速前冲/后退：20% 非站立环境
                "dash": mdp.SpecialModeEntryCfg(
                    rel_envs=0.3,
                    iteration_start=2000,
                    iteration_end=-1,
                    disable_jump_takeoff=True,
                    debug_print=False,
                    ranges=mdp.SpecialModeEntryCfg.Ranges(
                        lin_vel_x=[(2.0, 3.0), (-3.0, -2.0)],  # 多区间：向前或向后高速
                        lin_vel_y=(0.0, 0.0),
                        ang_vel_z=[(-2.*torch.pi, 2.*torch.pi)],
                    ),
                ),
            },
        )
        self.height_command_special_modes_cfg = {
            "enabled": False,
            "min_episode_time": 0.0,
            "modes": {
                "height_sine": {
                    "rel_envs": 0.0,
                    "iteration_start": 0,
                    "iteration_end": -1,
                    "height_wave": mdp.HeightWaveCfg(
                        mean=0.3,
                        mean_range=(0.25,0.35),
                        amplitude=0.1,
                        amplitude_range=(0.05,0.1),
                        frequency_hz=1.0,
                        frequency_range_hz=(1.0,2.5),
                        phase=0.0,
                        random_phase=True,
                        clamp_range=(0.20, 0.40),
                    ),
                },
                "height_step": {
                    "rel_envs": 0.0,
                    "iteration_start": 0,
                    "iteration_end": -1,
                    "height_step": mdp.HeightStepCfg(
                        mean=0.3,
                        mean_range=(0.25, 0.35),
                        amplitude=0.05,
                        amplitude_range=(0.1, 0.2),
                        frequency_hz=1.0,
                        frequency_range_hz=(1.0, 2.5),
                        phase=0.0,
                        random_phase=True,
                        clamp_range=(0.20, 0.40),
                    ),
                },
            },
        }

        self.decimation = 4
        self.sim.dt = 1 / 200.0
        self.max_wheel_torque = 20.0

    def _apply_ctrl_mode_obs_cfg(self, enabled: bool | None = None):
        # ctrl_mode_obs 独立于状态机 cfg 生效（jump_takeoff_state_machine_cfg 已移除）。
        extra_obs_cfg: dict = {}
        use_extra_obs = (
            bool(
                getattr(
                    self,
                    "ctrl_mode_obs_enabled",
                    getattr(self, "jump_takeoff_extra_obs_enabled", False),
                )
            )
            if enabled is None
            else bool(enabled)
        )
        extra_obs_dim = int(
            getattr(self, "ctrl_mode_obs_dim", getattr(self, "jump_takeoff_extra_obs_dim", 7))
        )
        extra_obs_layout = tuple(
            getattr(
                self,
                "ctrl_mode_obs_layout",
                getattr(
                    self,
                    "jump_takeoff_extra_obs_layout",
                    (
                        "normal",
                        "stair",
                        "slope",
                        "recover",
                        "jump",
                        "height_target",
                        "state_time",
                    ),
                ),
            )
        )
        extra_obs_cfg.update(
            {
                "enabled": use_extra_obs,
                "dim": extra_obs_dim,
                "layout": extra_obs_layout,
            }
        )
        self.ctrl_mode_obs_enabled = use_extra_obs
        self.ctrl_mode_obs_dim = extra_obs_dim
        self.ctrl_mode_obs_layout = extra_obs_layout
        # Backward-compatible mirrors for older state-machine/config code.
        self.jump_takeoff_extra_obs_enabled = use_extra_obs
        self.jump_takeoff_extra_obs_dim = extra_obs_dim
        self.jump_takeoff_extra_obs_layout = extra_obs_layout
        if not use_extra_obs:
            return

        current_extra_dim = int(getattr(self, "_ctrl_mode_obs_applied_dim", 0))
        extra_obs_delta = max(extra_obs_dim - current_extra_dim, 0)
        self._ctrl_mode_obs_applied_dim = max(current_extra_dim, extra_obs_dim)
        self._jump_takeoff_extra_obs_applied_dim = self._ctrl_mode_obs_applied_dim
        if extra_obs_delta > 0:
            self.num_single_obs = int(getattr(self, "num_single_obs", 28)) + extra_obs_delta
            self.num_single_privileged_obs = (
                int(getattr(self, "num_single_privileged_obs", 32)) + extra_obs_delta
            )
            if isinstance(getattr(self, "observation_space", None), dict):
                observation_space = dict(self.observation_space)
                if "policy" in observation_space:
                    observation_space["policy"] = int(observation_space["policy"]) + extra_obs_delta
                if "critic" in observation_space:
                    observation_space["critic"] = int(observation_space["critic"]) + extra_obs_delta
                self.observation_space = observation_space
            else:
                self.observation_space = int(
                    getattr(self, "observation_space", self.num_single_obs)
                ) + extra_obs_delta
            if isinstance(getattr(self, "state_space", None), dict):
                state_space = dict(self.state_space)
                if "critic" in state_space:
                    state_space["critic"] = int(state_space["critic"]) + extra_obs_delta
                self.state_space = state_space
            elif getattr(self, "state_space", None):
                self.state_space = int(self.state_space) + extra_obs_delta
            else:
                self.state_space = (
                    int(getattr(self, "num_privileged_obs_hist", 1))
                    * self.num_single_privileged_obs
                )
        scale_cfg = dict(getattr(self, "obs_input_scale_cfg", {}))
        scale_cfg["ctrl_mode_obs"] = [1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 1.0]
        scale_cfg.pop("jump_takeoff_obs", None)
        self.obs_input_scale_cfg = scale_cfg

    def _apply_jump_takeoff_extra_obs_cfg(self, enabled: bool | None = None):
        """Backward-compatible alias; ctrl_mode_obs is the canonical name."""
        self._apply_ctrl_mode_obs_cfg(enabled=enabled)

