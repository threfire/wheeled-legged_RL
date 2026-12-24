"""Progressive Holepass-v2 pretraining through stationary jumps."""

import torch

from .height_response_env_v2 import HolepassV2HeightResponseEnv
from .jump_course_v2 import JumpCourse, JumpCourseCfg


class HolepassV2ProgressivePretrainingEnv(HolepassV2HeightResponseEnv):
    def __init__(self, *args, **kwargs):
        self._progressive_jump_course = None
        self._progressive_jump_last_step = -1
        super().__init__(*args, **kwargs)

    def _jump_course(self):
        cfg = getattr(self.cfg, "unified_jump_course_cfg", {}) or {}
        if not cfg.get("enabled", False):
            return None
        if self._progressive_jump_course is None:
            self._progressive_jump_course = JumpCourse(
                self.num_envs, self.device, JumpCourseCfg(**dict(cfg))
            )
        return self._progressive_jump_course

    def _jump_iteration(self) -> int:
        getter = getattr(self, "_get_training_iteration", None)
        return int(getter()) if callable(getter) else int(getattr(self, "_training_iteration", 0))

    def _jump_height(self) -> torch.Tensor:
        return self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]

    def _jump_contact_forces(self) -> torch.Tensor:
        return torch.linalg.vector_norm(
            self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx], dim=-1
        )

    def _jump_wheel_bottom_clearance(self) -> torch.Tensor:
        wheel_z = self.robot.data.body_pos_w[:, self._wheel_link_idx, 2]
        ground_z = self.terrain.env_origins[:, 2].unsqueeze(-1)
        return wheel_z - ground_z - 0.06

    def _jump_wheel_center_height(self) -> torch.Tensor:
        wheel_z = self.robot.data.body_pos_w[:, self._wheel_link_idx, 2]
        ground_z = self.terrain.env_origins[:, 2].unsqueeze(-1)
        return wheel_z - ground_z

    def _jump_leg_lengths(self) -> torch.Tensor:
        _, wheel_pos_b, _, _, _ = self._get_root_quat_inv_and_wheel_pos_b()
        return torch.linalg.vector_norm(wheel_pos_b, dim=-1)

    def _ensure_step_velocity_commands(self) -> None:
        if hasattr(self, "_progressive_step_velocity_command"):
            return
        self._progressive_step_velocity_command = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device
        )

    def _ensure_jump_velocity_commands(self) -> None:
        if hasattr(self, "_progressive_jump_velocity_command"):
            return
        self._progressive_jump_velocity_command = torch.zeros(
            self.num_envs, 3, dtype=torch.float, device=self.device
        )

    def _height_command_candidate_mask(self, env_ids) -> torch.Tensor:
        mask = super()._height_command_candidate_mask(env_ids)
        standing = getattr(self.command_generator, "is_standing_env", None)
        if standing is not None:
            mask &= ~standing[env_ids]
        return mask

    def _resample_height_command_special_modes(self, env_ids) -> None:
        ids = self._as_env_ids_tensor(env_ids)
        super()._resample_height_command_special_modes(ids)
        if ids.numel() == 0:
            return
        self._ensure_step_velocity_commands()
        selected = ids[self.height_command_special_mode_id[ids] >= 0]
        if selected.numel() == 0:
            return
        ranges = self.cfg.height_step_command_ranges
        self._progressive_step_velocity_command[selected, 0] = torch.empty(
            selected.numel(), device=self.device
        ).uniform_(*ranges["lin_vel_x"])
        self._progressive_step_velocity_command[selected, 1] = 0.0
        self._progressive_step_velocity_command[selected, 2] = torch.empty(
            selected.numel(), device=self.device
        ).uniform_(*ranges["ang_vel_z"])

    def _get_predefined_reset_air_disabled_mask(self, env_ids=None) -> torch.Tensor:
        disabled = super()._get_predefined_reset_air_disabled_mask(env_ids)
        course = self._jump_course()
        if course is not None:
            ids = self._as_env_ids_tensor(env_ids)
            disabled |= course.selected[ids]
        return disabled

    def _get_effective_height_cmd(self) -> torch.Tensor:
        height = super()._get_effective_height_cmd()
        course = self._jump_course()
        if course is None:
            return height

        active = course.pending | course.active
        if not torch.any(active):
            return height

        cfg = self.cfg.jump_phase_height_commands
        phase_height = torch.full_like(height, float(cfg["preload_m"]))
        phase_height = torch.where(
            course.phase == course.PUSH,
            course.target_root_height,
            phase_height,
        )
        phase_height = torch.where(
            course.phase == course.FLIGHT,
            torch.where(
                course.tuck_target_active,
                torch.full_like(height, float(cfg["flight_tuck_m"])),
                course.target_root_height,
            ),
            phase_height,
        )
        phase_height = torch.where(
            course.phase == course.LAND,
            torch.full_like(height, float(cfg["landing_m"])),
            phase_height,
        )
        return torch.where(active, phase_height, height)

    def _on_command_updated(self) -> None:
        super()._on_command_updated()
        self._ensure_step_velocity_commands()
        step_mask = self.height_command_special_mode_id >= 0
        if torch.any(step_mask):
            self.command[step_mask, :3] = self._progressive_step_velocity_command[step_mask]
            self.command_generator.command[step_mask, :3] = (
                self._progressive_step_velocity_command[step_mask]
            )
            velocity_command = getattr(self.command_generator, "vel_command_b", None)
            if velocity_command is not None:
                velocity_command[step_mask, :3] = self._progressive_step_velocity_command[step_mask]
            heading_mask = getattr(self.command_generator, "is_heading_env", None)
            if heading_mask is not None:
                heading_mask[step_mask] = False
        course = self._jump_course()
        if course is None or not torch.any(course.selected):
            return
        selected = course.selected
        self._ensure_jump_velocity_commands()
        self.command[selected, :3] = self._progressive_jump_velocity_command[selected]
        generator_command = getattr(self.command_generator, "command", None)
        if generator_command is not None:
            generator_command[selected, :3] = self._progressive_jump_velocity_command[selected]
        velocity_command = getattr(self.command_generator, "vel_command_b", None)
        if velocity_command is not None:
            velocity_command[selected, :3] = self._progressive_jump_velocity_command[selected]
        special_mode_id = getattr(self.command_generator, "special_mode_id", None)
        if special_mode_id is not None:
            special_mode_id[selected] = -1

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        terminated, timed_out = super()._get_dones()
        course = self._jump_course()
        if course is None:
            return terminated, timed_out
        step = int(self.common_step_counter)
        if step == self._progressive_jump_last_step:
            return terminated, timed_out
        self._progressive_jump_last_step = step
        course.set_iteration(self._jump_iteration())
        blocked = terminated | timed_out | (self._tuck_phase != 0)
        special_mode = getattr(self.command_generator, "special_mode_id", None)
        if special_mode is not None:
            blocked |= special_mode >= 0
        events = course.update(
            dt=self.step_dt,
            contact_force=self._jump_contact_forces(),
            upright_cos=-self.robot.data.projected_gravity_b[:, 2],
            root_height=self._jump_height(),
            vz=self.robot.data.root_lin_vel_w[:, 2],
            tilt_rate=torch.linalg.vector_norm(self.robot.data.root_ang_vel_b[:, :2], dim=-1),
            blocked=blocked,
            leg_length=self._jump_leg_lengths(),
        )
        peak_cfg = self.cfg.jump_phase_height_commands
        course.update_tuck_target_at_velocity_peak(
            self.robot.data.root_lin_vel_w[:, 2],
            minimum_peak_mps=peak_cfg["vertical_velocity_peak_min_mps"],
            decline_mps=peak_cfg["vertical_velocity_peak_drop_mps"],
        )
        return terminated | events["fail"], timed_out

    def _get_ctrl_mode_obs_raw(self) -> torch.Tensor:
        obs = super()._get_ctrl_mode_obs_raw()
        course = self._jump_course()
        if course is None or obs.shape[-1] < 7 or not torch.any(course.selected):
            return obs
        obs = obs.clone()
        selected = course.selected
        active = course.active & selected
        obs[selected, :5] = 0.0
        obs[selected, 0] = (~active[selected]).float()
        obs[active, 4] = 1.0
        obs[selected, 5] = self._get_effective_height_cmd()[selected]
        obs[active, 6] = course.time[active]
        return obs

    def _postprocess_reward_terms(self, reward_terms: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        course = self._jump_course()
        if course is None:
            return reward_terms

        active = course.active | course.just_succeeded | course.just_missed
        for name in (
            "track_height_exp", "track_height_exp_soft", "track_height_exp_tight",
            "track_height_square", "track_height_exp_both_wheels_contact", "lin_vel_z",
        ):
            if name in reward_terms:
                reward_terms[name] *= (~active).float()
        for name in ("leg_joint_vel", "leg_joint_acc", "action_smoothness_leg", "action_smoothness_wheel"):
            if name in reward_terms:
                reward_terms[name] *= torch.where(active, 0.1, 1.0)

        reward_terms.update(course.reward_terms(
            contact_force=self._jump_contact_forces(),
            root_height=self._jump_height(),
            vz=self.robot.data.root_lin_vel_w[:, 2],
            leg_length=self._jump_leg_lengths(),
            wheel_bottom_clearance=self._jump_wheel_bottom_clearance(),
            wheel_center_height=self._jump_wheel_center_height(),
            upright_cos=-self.robot.data.projected_gravity_b[:, 2],
            roll_error=self.robot.data.projected_gravity_b[:, 1],
        ))
        return reward_terms

    def _jump_reset_logs(self, ids: torch.Tensor) -> dict[str, float]:
        course = self._jump_course()
        if course is None:
            return {}
        attempted = course.triggered[ids]
        if not torch.any(attempted):
            return {}
        attempted_ids = ids[attempted]
        logs = {
            "Episode/Jump/attempts": float(len(attempted_ids)),
            "Episode/Jump/successes": float(course.succeeded[attempted_ids].sum().item()),
            "Episode/Jump/success_rate": float(course.succeeded[attempted_ids].float().mean().item()),
            "Episode/Jump/airborne_rate": float(course.was_airborne[attempted_ids].float().mean().item()),
            "Episode/Jump/peak_root_height_m": float(course.peak_height[attempted_ids].mean().item()),
            "Episode/Jump/target_peak_root_height_m": float(
                course.target_root_height[attempted_ids].mean().item()
            ),
            "Episode/Jump/target_wheel_center_height_m": float(
                course.target_wheel_center_height[attempted_ids].mean().item()
            ),
            "Episode/Jump/peak_upward_velocity_mps": float(
                course.peak_upward_velocity[attempted_ids].mean().item()
            ),
            "Episode/Jump/airborne_duration_s": float(course.airborne_duration[attempted_ids].mean().item()),
        }
        logs["Episode/Jump/zero_command_fraction"] = float(
            course.zero_command_selected[attempted_ids].float().mean().item()
        )
        return logs

    def _reset_idx(self, env_ids) -> None:
        course = self._jump_course()
        ids = self.robot._ALL_INDICES if env_ids is None else self._as_env_ids_tensor(env_ids)
        logs = self._jump_reset_logs(ids)
        if course is not None:
            course.reset(ids, self._jump_iteration())
            self._ensure_jump_velocity_commands()
            self._progressive_jump_velocity_command[ids] = 0.0
            moving = course.selected[ids] & ~course.zero_command_selected[ids]
            velocity_range = getattr(self.cfg, "moving_jump_lin_vel_x_range", None)
            moving_ids = ids[moving]
            if velocity_range is not None and moving_ids.numel() > 0:
                self._progressive_jump_velocity_command[moving_ids, 0] = torch.empty(
                    moving_ids.numel(), device=self.device
                ).uniform_(*velocity_range)
        super()._reset_idx(env_ids)
        if logs:
            self.extras.setdefault("log", {}).update(logs)
