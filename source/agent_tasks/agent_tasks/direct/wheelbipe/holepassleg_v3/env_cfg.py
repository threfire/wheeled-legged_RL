"""V3 默认使用完整整车，HPV3_ASSET=frame 选择裸骨架。"""
import os

from isaaclab.utils import configclass
from agent_world.assets.holepassleg_v2 import ASSET_DIR, MODEL
from ..holepassleg_v2.env_cfg import HolepassV2FlatEnvCfg
from ..holepassleg_v2.height_response_env_cfg_v2 import HolepassV2HeightResponseEnvCfg
from ..holepassleg_v2.progressive_pretraining_cfg_v2 import HolepassV2ProgressivePretrainingEnvCfg
from ..holepassleg_v2.moving_jump_cfg_v2 import HolepassV2MovingJumpEnvCfg
from ..holepassleg_v2.ppo_cfg_v2 import HolepassV2PPORunnerCfg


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
