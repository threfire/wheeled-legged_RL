"""V3 默认使用完整整车，HPV3_ASSET=frame 选择裸骨架。"""
import copy
import os

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
from agent_tasks.manager.mdp.terrain import TerrainCommandOverrideCfg
from .course_terrain import spherical_pellets, split_level, symmetric_stairs
from agent_world.assets.holepassleg_v2 import ASSET_DIR, MODEL
from ..holepassleg_v2.env_cfg import HolepassV2FlatEnvCfg
from ..holepassleg_v2.height_response_env_cfg_v2 import HolepassV2HeightResponseEnvCfg
from ..holepassleg_v2.progressive_pretraining_cfg_v2 import HolepassV2ProgressivePretrainingEnvCfg
from ..holepassleg_v2.moving_jump_cfg_v2 import HolepassV2MovingJumpEnvCfg
from ..holepassleg_v2.ppo_cfg_v2 import HolepassV2PPORunnerCfg
from ..holepassleg_v2.rough_env_cfg_v2 import HolepassV2RoughEnvCfg
import agent_tasks.manager.mdp.isaaclab as mdp


@configclass
class RunnerCfg(HolepassV2PPORunnerCfg):
    experiment_name = "holepassleg_v3"

    def __post_init__(self):
        super().__post_init__()
        # 显式固定 RSL-RL 3.x 的两组输入，避免新版 Isaac Lab 留下 MISSING。
        self.obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        self.policy.actor_obs_normalization = False
        self.policy.critic_obs_normalization = False

    def runner_dict(self):
        """新 Isaac Lab 配置类可带有 4.x 才引入的 PPO 选项。仅省略与 3.x 相同的默认值。"""
        from inspect import signature
        from rsl_rl.algorithms import PPO

        config = self.to_dict()
        params = signature(PPO.__init__).parameters
        for key, default in (("optimizer", "adam"), ("share_cnn_encoders", False)):
            if key not in params and config["algorithm"].get(key) == default:
                config["algorithm"].pop(key)
        return config


def _configure_robot(cfg):
    spring = cfg.spring_settings
    if (spring["linear_down"], spring["linear_up"], spring["seal_friction_N"]) != (450., 650., 40.):
        raise ValueError("请先同步 Real2Sim 校准后的 V2 资产、气弹簧和训练配置")
    if not (cfg.use_identified_wheels and cfg.use_wheel_pi and cfg.use_wheel_vel_control):
        raise ValueError("V3 需要辨识轮端模型及 PI 速度控制")
    robot = cfg.robot_cfg.copy()
    robot.actuators["spring"].damping = 50.0
    fused = os.environ.get("HPV3_FUSED", "1")
    if fused not in ("0", "1"):
        raise ValueError("HPV3_FUSED 仅支持 0（PyTorch）或 1（Warp）")
    robot.actuators["legs_act"].fused = fused == "1"
    robot.actuators["wheel"].fused = fused == "1"
    cfg.spring_settings = dict(spring, fused=fused == "1")
    cfg.robot_cfg = robot
    asset = os.environ.get("HPV3_ASSET", "full")
    if asset == "full":
        return
    if asset != "frame":
        raise ValueError("HPV3_ASSET 仅支持 full 或 frame")
    cfg.use_gimbal = False
    cfg.gimbal_yaw_name = []
    cfg.gimbal_pitch_name = []
    cfg.chassis_roller_body_names = ()
    robot.spawn.usd_path = str(ASSET_DIR.parent / "holepassleg_v3" / "holepassleg_v3.usdc")
    for group in ("gimbal_yaw", "gimbal_pitch", "passive"):
        del robot.actuators[group]
    robot.init_state.joint_pos = {
        name: q for name, q in robot.init_state.joint_pos.items()
        if name.startswith(("left_", "right_"))
    }
    if len(robot.init_state.joint_pos) != 18:
        raise ValueError("裸骨架应包含两侧各 9 个树形关节")
    if cfg.events is not None:
        cfg.events.gimbal_joint_frictions = None
        # 保留 CAD 腿轮质量，质量不确定性集中在机架，避免超出整机范围。
        cfg.events.add_leg_mass = None
        cfg.events.add_wheel_mass = None
        frame_mass = 10.75 - sum(b["mass"] for b in MODEL["bodies"]
                                 if b["name"].startswith(("left_", "right_")))
        cfg.events.add_base_mass.params["mass_distribution_params"] = (
            1 - .25 / frame_mass, 1 + .25 / frame_mass
        )


@configclass
class FlatCfg(HolepassV2FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)


@configclass
class HeightCfg(HolepassV2HeightResponseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)


@configclass
class ProgressiveCfg(HolepassV2ProgressivePretrainingEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)


@configclass
class MovingCfg(HolepassV2MovingJumpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)


@configclass
class ProgressiveMJumpCfg(MovingCfg):
    """V2 2500-MJump 课程，叠加 V3 整车适配和 70/30 复习采样。"""

    def __post_init__(self):
        super().__post_init__()
        self.commands.special_modes["dash"].iteration_start = 0
        self.commands.special_modes["dash"].rel_envs = 0.20
        self.commands.special_modes["spin_low"].iteration_start = 0
        self.commands.special_modes["spin_low"].rel_envs = 0.10
        self.commands.special_modes["spin_mid"].iteration_start = 0
        self.commands.special_modes["spin_mid"].rel_envs = 0.10
        self.unified_jump_course_cfg.update(
            enabled=True,
            landing_event_rewards=True,
            iteration_start=0,
            reset_fraction=0.30,
            zero_command_fraction=0.20,
            reset_fraction_stages=(),
            target_root_height_m=0.80,
            target_root_height_stages=(),
            target_wheel_center_height_m=0.45,
            target_wheel_center_height_stages=(),
            takeoff_timeout_s=0.80,
            total_timeout_s=2.20,
            hard_root_height_m=None,
        )


def _extension_commands(commands, *, review):
    """特殊模式在非站立指令中互斥。按阶段内轮次开启，避免高速和大角速度同时取极值。"""
    commands.resampling_time_range = (2.0, 4.0)
    commands.special_mode_min_episode_time = 0.0
    commands.ranges.lin_vel_x = (-1.5, 1.5)
    commands.ranges.ang_vel_z = (-2.5, 2.5)
    modes = commands.special_modes
    modes["dash"].ranges.ang_vel_z = (-0.5, 0.5)
    for name, fraction in (("dash", 0.20), ("spin_low", 0.10), ("spin_mid", 0.10)):
        modes[name].iteration_start = 0
        modes[name].rel_envs = fraction

    def turn(name, fraction, start, end, speed, yaw):
        def signed(lo, hi):
            return [(lo, hi), (-hi, -lo)]

        modes[name] = mdp.SpecialModeEntryCfg(
            rel_envs=fraction, iteration_start=start, iteration_end=end,
            disable_jump_takeoff=True, debug_print=False,
            ranges=mdp.SpecialModeEntryCfg.Ranges(
                lin_vel_x=signed(*speed), lin_vel_y=(0.0, 0.0), ang_vel_z=signed(*yaw),
            ),
        )

    if not review:
        turn("turn_entry", 0.25, 0, 300, (1.5, 2.0), (0.6, 1.3))
    start = 0 if review else 300
    share = 0.10 if review else 0.25
    turn("fast_turn", share / 2, start, -1, (2.0, 2.5), (1.0, 2.0))
    turn("tight_turn", share / 2, start, -1, (1.5, 2.0), (1.5, 2.5))


@configclass
class HighSpeedTurnCfg(ProgressiveMJumpCfg):
    """保留完整 MJump 跳跃状态机和奖励，关闭额外跳台。"""

    def __post_init__(self):
        super().__post_init__()
        _extension_commands(self.commands, review=False)
        self.unified_jump_course_cfg.update(reset_fraction=0.05, zero_command_fraction=0.05 * 2 / 3)


@configclass
class SphericalPelletTerrainCfg(SubTerrainBaseCfg):
    function = spherical_pellets
    diameter_m: float = 0.017
    spacing_m: float = 0.30
    ground_thickness: float = 0.05


@configclass
class SplitLevelTerrainCfg(SubTerrainBaseCfg):
    function = split_level
    approach_m: float = 0.75
    height_range_m: tuple[float, float] = (0.02, 0.08)
    ground_thickness: float = 0.05


@configclass
class StairTerrainCfg(SubTerrainBaseCfg):
    function = symmetric_stairs
    approach_m: float = 1.0
    height_range_m: tuple[float, float] = (0.02, 0.06)
    step_count: int = 1
    tread_m: float = 0.32
    descending: bool = False
    ground_thickness: float = 0.05


# 每列 5%，平地固定占据最前面的 14 列。旧地形只在下个阶段降低占比。
_TERRAIN_COLUMNS = {
    "pellet": (6, 0, 0),
    "split_level": (2, 4, 0),
    "stairs": (1, 1, 4),
    "adaptive": (1, 1, 0),  # 四种直台阶和滚动球在 AdaptiveCfg 中单独配置
}


@configclass
class RoughCourseCfg(HolepassV2RoughEnvCfg):
    """按复位时的阶段内轮次解锁难度，保留较易行用于复习。"""

    rough_course = "pellet"
    reset_heading_axis_aligned_candidates_deg = (0.0, 180.0)

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        if os.environ.get("HPV3_ASSET", "full") == "full":
            self.robot_cfg.spawn.usd_path = str(ASSET_DIR / "holepassleg_v2.usdc")
        _extension_commands(self.commands, review=self.rough_course != "adaptive")
        self.rough_terrain_boundary_reset_cfg["use_inner_terrain_area"] = True
        self.rough_height_offset_curriculum_cfg.update(
            enabled=True, interval=150, max_iteration=600, num_levels=5,
            random_reset_up_to_current_level=True, randomize_type_on_random_reset=False,
        )
        # V2 已经完成射线传感器的整车层级绑定，仅替换生成器，避免重建错误的轮侧路径。
        generator = copy.deepcopy(self.rough_terrain_generator_cfg)
        generator.num_rows = self.rough_height_offset_curriculum_cfg["num_levels"]
        generator.num_cols = 20
        generator.curriculum = True
        pellets, split, stairs = _TERRAIN_COLUMNS[self.rough_course]
        plane = copy.deepcopy(mdp.PLANE_FOR_RM_ROT)
        plane.proportion = 0.70
        tiles = {
            "plane_for_rm_rot": plane,
            "pellet_17mm": SphericalPelletTerrainCfg(proportion=pellets / generator.num_cols),
        }
        profiles = self.rough_terrain_command_overrides_cfg
        profiles["pellet_17mm"] = TerrainCommandOverrideCfg(
            height_range=[(0.20, 0.42)], disable_predefined_reset_air=True,
        )
        if split:
            tiles["split_level"] = SplitLevelTerrainCfg(proportion=split / generator.num_cols)
            profiles["split_level"] = TerrainCommandOverrideCfg(
                height_range=[(0.22, 0.38)], lin_vel_x=[(0.4, 1.2), (-1.2, -0.4)],
                lin_vel_y=(0.0, 0.0), ang_vel_z_non_heading=(0.0, 0.0),
                reset_heading_axis_aligned_only=True, disable_special_mode=True,
                disable_predefined_reset_air=True,
            )
        if stairs:
            down = copy.deepcopy(mdp.STAIR_FOR_RM_ROT)
            down.proportion = stairs / (2 * generator.num_cols)
            tiles["stair_for_rm_rot"] = down
            # V14 正金字塔从顶层出发。反向练习用轮半径以内的低阶，
            # 中央平台要覆盖高度场生成器取出生高度的中心 2 m 窗口。
            up = copy.deepcopy(down)
            up.inverted = True
            up.platform_width = 3.0
            up.step_height_range = (0.02, 0.06)
            tiles["stair_up"] = up
            profiles["stair_up"] = copy.deepcopy(profiles["stair_for_rm_rot"])
            profiles["stair_up"].lin_vel_x = [(0.5, 1.5), (-1.5, -0.5)]
            profiles["stair_up"].ang_vel_z_non_heading = (0.0, 0.0)
        generator.sub_terrains = tiles
        self.rough_terrain_generator_cfg = generator
        self.terrain.terrain_generator = copy.deepcopy(generator)
        self.terrain.max_init_terrain_level = 0
        self.terrain_command_overrides = {k: profiles[k] for k in tiles}
        self.rough_terrain_command_overrides_cfg = copy.deepcopy(self.terrain_command_overrides)
        resample = self.airborne_state_machine_cfg["terrain_command_resample"]
        resample["profiles"] = {k: copy.deepcopy(resample["profiles"]["plane_for_rm_rot"]) for k in tiles}


@configclass
class PelletCfg(RoughCourseCfg):
    rough_course = "pellet"


@configclass
class SplitLevelCfg(RoughCourseCfg):
    rough_course = "split_level"


@configclass
class StairsCfg(RoughCourseCfg):
    rough_course = "stairs"


def _configure_base_review(cfg):
    # 复位时先处理起身和高姿态收腿，车高阶跃从后续普通指令开始抽取。
    steps = cfg.height_command_special_modes_cfg
    steps.update(enabled=True, reward_best_error=True,
                 min_episode_time=cfg.predefined_reset_ground["start_reset_time"])
    for name in ("height_step_small", "height_step_fast"):
        steps["modes"][name].update(iteration_start=0, rel_envs=0.05)
    cfg.rewards.update(height_step_directed_vertical_speed=6.0, height_step_settled=.2)
    # 基础组复位先预留 2%，只对已预留的环境执行收腿，避免二次抽样。
    cfg.high_tuck_course.update(iteration_start=0, probability=1.0, base_reset_share=.02, airborne_fraction=0.0)


@configclass
class AdaptiveCfg(RoughCourseCfg):
    """地图列数仅决定几何布局，实际训练份额由回合反馈决定。"""

    rough_course = "adaptive"
    adaptive_course_cfg = dict(
        base_share=0.60, interval=50, min_episodes=32, ema_rate=0.20, max_share_change=0.02,
    )
    # 质量与滑动摩擦的中心值沿用项目 MuJoCo 弹丸。范围是训练初值，尚未实测标定。
    rolling_ball_cfg = dict(
        diameter_m=0.017, pitch_m=0.30, track_half_width_m=0.2237, lane_jitter_m=0.012,
        mass_kg=(0.0029, 0.0035), sliding_friction=(0.50, 0.80), restitution=(0.20, 0.55),
        angular_damping=(0.5, 2.5), recycle_steps=4, clearance_m=0.55,
    )

    def __post_init__(self):
        from .adaptive_env import AdaptiveVelocityCommand

        super().__post_init__()
        _configure_base_review(self)
        self.unified_jump_course_cfg.update(landing_event_rewards=True)
        self.commands.class_type = AdaptiveVelocityCommand
        for mode in ("turn_entry", "fast_turn", "tight_turn"):
            self.commands.special_modes[mode].rel_envs = 0.0
        # 球场需要驶出起步区，避免把原地自旋或站立的回合计成没有通过障碍。
        pellet = self.terrain_command_overrides["pellet_17mm"]
        pellet.lin_vel_x = [(0.7, 1.8), (-1.8, -0.7)]
        pellet.ang_vel_z_non_heading = (-0.4, 0.4)
        pellet.reset_heading_axis_aligned_only = True
        pellet.disable_special_mode = True
        tiles = self.rough_terrain_generator_cfg.sub_terrains
        tiles["plane_for_rm_rot"].proportion = 0.60
        profiles = self.airborne_state_machine_cfg["terrain_command_resample"]["profiles"]
        # 朝向在 0° 和 180° 中随机选，台阶对称布置，始终按车体前向接近。
        # 各项依次为地形、首级距离、单级高度、级数、前进速度、机身高度指令。
        for key, approach, rise, count, speed, height in (
            ("stair_roll",    1.00, (0.02, 0.06), 4, (0.55, 1.25), (0.23, 0.34)),
            ("stair_retract", 1.00, (0.08, 0.20), 1, (0.85, 1.60), (0.34, 0.39)),
            ("stair_jump",    1.60, (0.15, 0.25), 1, (1.10, 1.65), (0.25, 0.33)),
            ("stair_down",    1.00, (0.15, 0.25), 1, (0.55, 1.40), (0.23, 0.34)),
        ):
            tiles[key] = StairTerrainCfg(
                proportion=0.05, approach_m=approach, height_range_m=rise,
                step_count=count, descending=key == "stair_down",
            )
            self.terrain_command_overrides[key] = TerrainCommandOverrideCfg(
                height_range=[height], lin_vel_x=speed, lin_vel_y=(0., 0.), ang_vel_z_non_heading=(0., 0.),
                reset_heading_axis_aligned_only=True, disable_predefined_reset_air=True,
                disable_special_mode=True, disable_jump_takeoff=True,
            )
            profiles[key] = dict(lin_vel_x=speed, lin_vel_y=(0., 0.), ang_vel_z=(0., 0.))
        self.rewards.update(
            stair_forward_progress=1.5, stair_tread=.5, stair_climb_finish=2.,
            stair_high_approach=.5, stair_lift_start=.3, stair_wheel_lift=1.5,
            stair_over_lip=1., stair_reextend=1., stair_clearance=1., stair_stable_finish=4.,
            down_arrival_speed=-.4, down_impulse=-.4, down_pitch=-1.,
            down_bounce=-.5, down_resume=.75, terrain_stable_pass=.75,
        )
        # 最后两列是滚动球专用平面，没有固定凸起。
        tiles["rolling_17mm"] = copy.deepcopy(mdp.PLANE_FOR_RM_ROT)
        tiles["rolling_17mm"].proportion = 0.10
        self.terrain.terrain_generator = copy.deepcopy(self.rough_terrain_generator_cfg)
        self.terrain_command_overrides["rolling_17mm"] = copy.deepcopy(pellet)
        self.rough_terrain_command_overrides_cfg = copy.deepcopy(self.terrain_command_overrides)
        profiles["rolling_17mm"] = copy.deepcopy(profiles["pellet_17mm"])
