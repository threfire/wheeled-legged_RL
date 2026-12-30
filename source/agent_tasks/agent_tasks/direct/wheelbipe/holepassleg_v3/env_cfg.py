"""V3 默认使用完整整车，HPV3_ASSET=frame 选择裸骨架。"""
import copy
import os

import numpy as np
import trimesh
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.utils import configclass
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


def _configure_robot(cfg):
    spring = cfg.spring_settings
    if (spring["linear_down"], spring["linear_up"], spring["seal_friction_N"]) != (450., 650., 40.):
        raise ValueError("请先同步 Real2Sim 校准后的 V2 资产、气弹簧和训练配置")
    if not (cfg.use_identified_wheels and cfg.use_wheel_pi and cfg.use_wheel_vel_control):
        raise ValueError("V3 需要辨识轮端模型及 PI 速度控制")
    robot = cfg.robot_cfg.copy()
    robot.actuators["spring"].damping = 50.0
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


@configclass
class HighSpeedTurnCfg(FlatCfg):
    """高速移动转弯课程，保留 70% 平地复习并保留 5% 跳跃。"""

    def __post_init__(self):
        super().__post_init__()
        self.commands.special_modes["dash"].iteration_start = 0
        self.commands.special_modes["dash"].rel_envs = 0.20
        self.commands.special_modes["spin_low"].iteration_start = 0
        self.commands.special_modes["spin_low"].rel_envs = 0.10
        self.commands.special_modes["spin_mid"].iteration_start = 0
        self.commands.special_modes["spin_mid"].rel_envs = 0.10
        self.commands.special_modes["fast_turn"] = mdp.SpecialModeEntryCfg(
            rel_envs=0.25,
            iteration_start=0,
            iteration_end=-1,
            disable_jump_takeoff=True,
            debug_print=False,
            ranges=mdp.SpecialModeEntryCfg.Ranges(
                lin_vel_x=[(1.5, 2.5), (-2.5, -1.5)],
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=[(1.0, 2.5), (-2.5, -1.0)],
            ),
        )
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
            hard_root_height_m=None,
        )


def _spherical_pellet_terrain(difficulty: float, cfg):
    """Generate static 17 mm diameter spheres resting on a flat collision floor."""
    del difficulty
    length, width = cfg.size
    radius = cfg.diameter_m * 0.5
    spacing = cfg.spacing_m
    ground = trimesh.creation.box(
        extents=(length, width, cfg.ground_thickness),
        transform=trimesh.transformations.translation_matrix(
            (length * 0.5, width * 0.5, -cfg.ground_thickness * 0.5)
        ),
    )
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    x_values = np.arange(spacing * 0.5, length, spacing)
    y_values = np.arange(spacing * 0.5, width, spacing)
    spheres = []
    for x in x_values:
        for y in y_values:
            mesh = sphere.copy()
            mesh.apply_translation((
                x + np.random.uniform(-0.04, 0.04),
                y + np.random.uniform(-0.04, 0.04),
                radius,
            ))
            spheres.append(mesh)
    return [ground, trimesh.util.concatenate(spheres)], np.asarray((length * 0.5, width * 0.5, 0.0))


@configclass
class SphericalPelletTerrainCfg(SubTerrainBaseCfg):
    function = _spherical_pellet_terrain
    diameter_m: float = 0.017
    spacing_m: float = 0.30
    ground_thickness: float = 0.05


@configclass
class RoughCourseCfg(HolepassV2RoughEnvCfg):
    """Rough course with the full V3 asset and 70/30 flat/challenge terrain mix."""

    rough_course = "pellet"

    def __post_init__(self):
        super().__post_init__()
        _configure_robot(self)
        if os.environ.get("HPV3_ASSET", "full") == "full":
            robot = self.robot_cfg.copy()
            robot.spawn.usd_path = str(ASSET_DIR / "holepassleg_v2.usdc")
            self.robot_cfg = robot
        generator = copy.deepcopy(self.rough_terrain_generator_cfg)
        plane = copy.deepcopy(mdp.PLANE_FOR_RM_ROT)
        plane.proportion = 0.70
        if self.rough_course == "pellet":
            challenge = SphericalPelletTerrainCfg(proportion=0.30)
            challenge_name = "pellet_17mm"
        elif self.rough_course == "split_level":
            challenge = copy.deepcopy(mdp.FOUR_QUAD_MIX_FOR_RM)
            challenge.proportion = 0.30
            challenge_name = "fort_for_rm"
        elif self.rough_course == "stairs":
            challenge = copy.deepcopy(mdp.STAIR_FOR_RM_ROT)
            challenge.proportion = 0.30
            challenge_name = "stair_for_rm_rot"
        else:
            raise ValueError(f"Unknown V3 rough course {self.rough_course!r}")
        generator.sub_terrains = {
            "plane_for_rm_rot": plane,
            challenge_name: challenge,
        }
        self.rough_terrain_generator_cfg = generator
        _apply_rough_course_terrain(self)
        for name, fraction in (("dash", 0.20), ("spin_low", 0.10), ("spin_mid", 0.10)):
            self.commands.special_modes[name].iteration_start = 0
            self.commands.special_modes[name].rel_envs = fraction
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
            hard_root_height_m=None,
        )


def _apply_rough_course_terrain(cfg):
    from ..holepassleg_v2.cfg_utils_v2 import _apply_holepass_v2_rough_runtime_cfg

    _apply_holepass_v2_rough_runtime_cfg(cfg)


@configclass
class PelletCfg(RoughCourseCfg):
    rough_course = "pellet"


@configclass
class SplitLevelCfg(RoughCourseCfg):
    rough_course = "split_level"


@configclass
class StairsCfg(RoughCourseCfg):
    rough_course = "stairs"
