"""V2 pretraining sequence for height response, landing and high-to-low tuck."""
import copy

from isaaclab.utils import configclass

from .height_response_cfg_v2 import HEIGHT_RESPONSE_CURRICULUM, HEIGHT_RESPONSE_REWARDS
from .landing_env_cfg_v2 import HolepassV2LandingEnvCfg


@configclass
class HolepassV2HeightResponseEnvCfg(HolepassV2LandingEnvCfg):
    # The CAD mount points 0.48008 degrees up at joint zero with a level chassis.
    gimbal_pitch_target_pos = -0.00837895655

    def __post_init__(self):
        super().__post_init__()
        # Initialize the passive linkage at the same closed pose as the pitch drive.
        joint_pos = {
            **self.robot_cfg.init_state.joint_pos,
            "gimbal_pitch_joint": self.gimbal_pitch_target_pos,
            "pitch_drive_joint": -0.00839133942,
            "pitch_crank_rod_joint": 0.00829086130,
        }
        self.robot_cfg = self.robot_cfg.replace(
            init_state=self.robot_cfg.init_state.replace(joint_pos=joint_pos)
        )
        self.height_command_special_modes_cfg = copy.deepcopy(HEIGHT_RESPONSE_CURRICULUM)
        self.rewards.update(HEIGHT_RESPONSE_REWARDS)
        # Keep the standing penalty and reduce how quickly it falls with speed.
        self.orientation_y_sigma = 5.0
        self.predefined_reset_air["modes"][0]["iteration_start"] = 2500
        self.airborne_state_machine_cfg["iteration_start"] = 2500
        self.high_tuck_course["iteration_start"] = 4000
