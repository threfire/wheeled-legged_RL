"""Real prismatic gas springs; the policy continues to command 4 legs + 2 wheels."""
import numpy as np
import torch
from agent_world.assets.holepassleg_v2 import ASSET_DIR
from .mechanism_env_v2 import HolepassV2MechanismEnv


class HolepassV2Env(HolepassV2MechanismEnv):
    def _inverse_kinematics(self, leg_length, leg_angle):
        if not hasattr(self, "_gas_ik_table"):
            with np.load(ASSET_DIR / "model_data.npz") as data:
                if str(data["joint_coordinates"]) != "both_hips_relative_to_base":
                    raise ValueError("Regenerate Holepass-v2 IK for the two chassis-mounted hip drives")
                self._gas_ik_lengths = torch.tensor(data["lengths"], device=self.device, dtype=torch.float)
                self._gas_ik_table = torch.tensor(data["joint_pos"], device=self.device, dtype=torch.float)
                self._gas_ik_sides = torch.arange(2, device=self.device)[None, :]
        lengths = self._gas_ik_lengths
        if torch.any(leg_length < lengths[0]-1e-6) or torch.any(leg_length > lengths[-1]+1e-6):
            raise ValueError("Gas-spring Dogleg IK length must be in [.1095,.397] m")
        i1 = torch.searchsorted(lengths, leg_length.contiguous(), right=True).clamp(1, len(lengths)-1)
        i0 = i1-1
        weight = ((leg_length-lengths[i0])/(lengths[i1]-lengths[i0])).unsqueeze(-1)
        side = self._gas_ik_sides
        q = self._gas_ik_table[side, i0]*(1-weight)+self._gas_ik_table[side, i1]*weight
        q[:, :, :2] -= leg_angle.unsqueeze(-1)
        self._gas_reset_aux = q[:, :, 6:].clone()
        return q[:, :, :6]

    def _custom_reset_random(self, env_ids):
        self._gas_reset_aux = None
        super()._custom_reset_random(env_ids)
        if self.cfg.events is not None:
            self.robot.actuators["legs_act"].randomize_plant(self.robot, env_ids)
            if self.cfg.use_identified_wheels:
                self.robot.actuators["wheel"].randomize_plant(self.robot, env_ids, self.cfg.wheel_plant_ranges)
        if self.spring_seal_friction is not None:
            settings = self.cfg.spring_settings
            mean = settings["seal_friction_N"]
            half = settings["seal_friction_half_range_N"]
            # 各环境、各侧独立抽样，整回合保持。只更新本次复位的环境。
            if half > 0:
                self.spring_seal_friction[env_ids] = self.spring_seal_friction.new_empty(
                    (len(env_ids), self.spring_seal_friction.shape[1])
                ).uniform_(mean - half, mean + half)
            else:
                self.spring_seal_friction[env_ids] = mean
        if self._gas_reset_aux is not None:
            # 只复用当前实例的关节映射，复位位置和随机参数仍逐批计算。
            if not hasattr(self, "_gas_reset_joint_ids"):
                names = [f"{side}_{name}" for side in ("left", "right")
                         for name in ("gas_spring_rear_mount", "gas_spring_slider")]
                self._gas_reset_joint_ids, _ = self.robot.find_joints(names, preserve_order=True)
            q = self._gas_reset_aux.reshape(len(env_ids), 4)
            self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), self._gas_reset_joint_ids, env_ids)

    def _apply_spring(self):
        # 两侧 q 增大均表示伸长。滑块执行器负责标称阻尼，复位事件只缩放一次。
        settings = self.cfg.spring_settings
        if settings.get("fused") and settings["mode"] == "linear" and len(self._spring_idx) == 2:
            from agent_world.assets.holepass_fused import spring_step
            force = spring_step(self, settings)
            self.robot.set_joint_effort_target(force, joint_ids=self._spring_idx)
            return
        if settings["mode"] == "constant":
            force = torch.full_like(self.spring_force, settings["constant_force"])
        elif settings["mode"] == "linear":
            q = self.robot.data.joint_pos[:, self._spring_idx]
            # 先按机械行程限制静推力，再叠加每侧固定的回合偏置。
            compression = (settings["spring_offset"]-q).clamp(0., settings["linear_length"])
            force = settings["linear_down"] + (settings["linear_up"]-settings["linear_down"])*compression/settings["linear_length"]
        else:
            raise ValueError("Supported passive gas-spring modes: constant, linear")
        force = force + self.spring_force_rand
        self.spring_force = force
        vel = self.robot.data.joint_vel[:, self._spring_idx]
        force = force - self.spring_seal_friction * torch.tanh(vel / settings["seal_velocity_mps"])
        if settings["damping"]:
            force = force - torch.where(vel >= 0, self.spring_stretch_damping, self.spring_contract_damping)*vel
        self.robot.set_joint_effort_target(force, joint_ids=self._spring_idx)
