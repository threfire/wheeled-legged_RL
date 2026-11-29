"""Dogleg asset bookkeeping for Holepass-v1; no recovery state machine."""

import torch
from isaaclab.utils.math import quat_apply

from .v14_env import WheelbipeV14Env
from .dogleg_ik import dogleg_inverse_kinematics


class DoglegEnv(WheelbipeV14Env):
    """Local Dogleg mechanics and neutral/reset IK."""

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if cfg.virtual_gas_spring_enabled:
            spring = cfg.spring_settings
            if not 0.0 < spring["linear_length"] < cfg.virtual_gas_spring_extended_length_m:
                raise ValueError("Gas spring stroke must be positive and shorter than its extended length")
            if spring["mode"] != "linear" or spring["damping"]:
                raise ValueError("Dogleg gas springs use V14's linear curve and actuator damping")
            self._gas_spring_body_ids, _ = self.robot.find_bodies(
                ["left_front1_link", "left_front2_link", "right_front1_link", "right_front2_link"],
                preserve_order=True,
            )
            self._gas_spring_offsets = torch.tensor(cfg.virtual_gas_spring_mounts_m, device=self.device)
            if self._gas_spring_offsets.shape != (4, 3):
                raise ValueError("Dogleg gas springs need four link-local hole centers")
            self._gas_spring_bias = torch.zeros((self.num_envs, 2), device=self.device)
            self._gas_spring_damping = torch.full_like(self._gas_spring_bias, 50.0)
            self._gas_spring_force = torch.zeros_like(self._gas_spring_bias)
            self._gas_spring_length = torch.zeros_like(self._gas_spring_bias)

    def _setup_scene(self):
        preview = getattr(self.cfg, "single_env_preview", None)
        if preview is not None:
            from scripts.utils.single_env_preview import hide_other_environments

            self._preview_hidden_env_count = hide_other_environments(
                self.sim.get_initial_stage(), self.cfg.scene.num_envs, preview["env_index"]
            )
            print(
                f"[Preview] Hidden {self._preview_hidden_env_count} environments before robot spawning/cloning.",
                flush=True,
            )
        super()._setup_scene()

    def _inverse_kinematics(self, leg_length: torch.Tensor, leg_angle: torch.Tensor) -> torch.Tensor:
        return dogleg_inverse_kinematics(leg_length, leg_angle)

    def _custom_reset_random(self, env_ids):
        super()._custom_reset_random(env_ids)
        if self.cfg.virtual_gas_spring_enabled:
            force_range = self.cfg.spring_settings["random_force"]
            shape = (len(env_ids), 2)
            if force_range is not None:
                self._gas_spring_bias[env_ids] = self._gas_spring_bias.new_empty(shape).uniform_(*force_range)
            self._gas_spring_damping[env_ids] = self._gas_spring_damping.new_empty(shape).uniform_(
                *self.cfg.virtual_gas_spring_damping_range
            )

    def _apply_action(self):
        super()._apply_action()
        if self.cfg.virtual_gas_spring_enabled:
            self._apply_virtual_gas_springs()

    def _apply_virtual_gas_springs(self):
        data = self.robot.data
        spring = self.cfg.spring_settings
        ids = self._gas_spring_body_ids
        offset_w = quat_apply(data.body_link_quat_w[:, ids], self._gas_spring_offsets.expand(self.num_envs, -1, -1))
        hole_pos = data.body_link_pos_w[:, ids] + offset_w
        com_to_hole = hole_pos - data.body_com_pos_w[:, ids]
        com_vel = data.body_com_vel_w[:, ids]
        hole_vel = com_vel[..., :3] + torch.cross(com_vel[..., 3:], com_to_hole, dim=-1)

        spring_vector = hole_pos[:, 1::2] - hole_pos[:, ::2]
        self._gas_spring_length = torch.linalg.vector_norm(spring_vector, dim=-1)
        axis = spring_vector / self._gas_spring_length.clamp_min(1e-6).unsqueeze(-1)
        extension_speed = ((hole_vel[:, 1::2] - hole_vel[:, ::2]) * axis).sum(dim=-1)
        compression = (self.cfg.virtual_gas_spring_extended_length_m - self._gas_spring_length).clamp(
            0.0, spring["linear_length"]
        )
        cylinder_force = spring["linear_down"] + (spring["linear_up"] - spring["linear_down"]) * (
            compression / spring["linear_length"]
        )
        cylinder_force = cylinder_force + self._gas_spring_bias - self._gas_spring_damping * extension_speed
        limit = self.cfg.virtual_gas_spring_force_limit_n
        self._gas_spring_force = torch.nan_to_num(cylinder_force, nan=0.0).clamp(-limit, limit)
        # Apply opposite axial forces at each thigh/calf hole. PhysX takes
        # the torque about each body's center of mass.
        calf_force = axis * self._gas_spring_force.unsqueeze(-1)
        forces = torch.stack((-calf_force, calf_force), dim=2).reshape(self.num_envs, 4, 3)
        forces = torch.nan_to_num(forces, posinf=0.0, neginf=0.0)
        torques = torch.cross(com_to_hole, forces, dim=-1)
        self.robot.instantaneous_wrench_composer.add_forces_and_torques(
            forces=forces,
            torques=torch.nan_to_num(torques, posinf=0.0, neginf=0.0),
            body_ids=ids,
            is_global=True,
        )

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.cfg.virtual_gas_spring_enabled and self.common_step_counter > 0:
            forces = self._gas_spring_force[env_ids].reshape(-1, 2).mean(dim=0)
            logs = self.extras.setdefault("log", {})
            logs["Episode/GasSpring/left_cylinder_force_n"] = forces[0]
            logs["Episode/GasSpring/right_cylinder_force_n"] = forces[1]
            lengths = self._gas_spring_length[env_ids].reshape(-1, 2).mean(dim=0)
            logs["Episode/GasSpring/left_mount_distance_m"] = lengths[0]
            logs["Episode/GasSpring/right_mount_distance_m"] = lengths[1]

    def _validate_v14_bookkeeping(self) -> None:
        checks = {
            "legs_act": (len(self._legs_act_idx), 4),
            "wheel": (len(self._wheel_idx), 2),
            "ordered_leg_joint_idx": (len(self._ordered_leg_joint_idx), 12),
            "ordered_leg_body_idx": (len(self._ordered_leg_body_idx), 12),
        }
        if self._use_gimbal:
            checks["gimbal_yaw"] = (len(self._gimbal_yaw_idx), 1)
            checks["gimbal_pitch"] = (len(self._gimbal_pitch_idx), 1)
        bad_checks = [
            f"{name}={actual} (expected {expected})"
            for name, (actual, expected) in checks.items()
            if actual != expected
        ]
        if bad_checks:
            raise RuntimeError("Dogleg asset discovery mismatch: " + ", ".join(bad_checks))
