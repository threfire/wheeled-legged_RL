"""Early height tracking followed by the v2 landing and high-tuck courses."""
import torch

from .landing_env_v2 import HolepassV2LandingEnv


class HolepassV2HeightResponseEnv(HolepassV2LandingEnv):
    def _init_special_height_wave_state(self):
        super()._init_special_height_wave_state()
        self._height_step_target = torch.zeros(self.num_envs, device=self.device)
        self._height_step_next_update = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._response_target = torch.full((self.num_envs,), float("nan"), device=self.device)
        self._response_active = torch.zeros_like(self._response_target, dtype=torch.bool)
        self._response_initial_error = torch.zeros_like(self._response_target)
        self._response_direction = torch.zeros_like(self._response_target)
        self._reward_best_error = self._height_command_special_modes_cfg().get("reward_best_error", False)
        if self._reward_best_error:
            self._response_best_error = torch.zeros_like(self._response_target)
            self._response_stable_time = torch.zeros_like(self._response_target)
            self._response_settled = torch.zeros_like(self._response_active)
        self._height_response_logs = {}

    def _height_command_candidate_mask(self, env_ids):
        cfg = self._height_command_special_modes_cfg()
        mask = (
            (self._tuck_phase[env_ids] == 0)
            & ~self.height_reward_airborne_state[env_ids]
            & (self.predefined_reset_air_command_limit_remaining_time[env_ids] <= 0.0)
        )
        jump_course = getattr(self, "_progressive_jump_course", None)
        if jump_course is not None:
            mask &= ~jump_course.selected[env_ids]
        generator = self.command_generator
        if bool(cfg.get("normal_commands_only", False)):
            mask &= generator.special_mode_id[env_ids] < 0
        command = generator.command[env_ids]
        for axis, key in ((0, "max_abs_lin_vel_x"), (2, "max_abs_ang_vel_z")):
            limit = cfg.get(key)
            if limit is not None:
                mask &= torch.abs(command[:, axis]) <= float(limit)
        return mask

    def _resample_height_command_special_modes(self, env_ids):
        ids = self._as_env_ids_tensor(env_ids)
        if not hasattr(self, "height_command_special_mode_id"):
            self._init_special_height_wave_state()
        # Clear old assignments even if a new dash/spin command excludes them.
        self.height_command_special_mode_id[ids] = -1
        self._height_step_next_update[ids] = 0
        self._response_target[ids] = float("nan")
        self._response_initial_error[ids] = 0.0
        self._response_direction[ids] = 0.0
        candidates = ids[self._height_command_candidate_mask(ids)]
        super()._resample_height_command_special_modes(candidates)

    def _apply_height_command_special_modes(self, height_cmd):
        if not hasattr(self, "height_command_special_mode_id"):
            self._init_special_height_wave_state()
        if not torch.any(self.height_command_special_mode_id >= 0):
            return height_cmd

        output = height_cmd.clone()
        for mode_idx, _, mode_cfg in self._height_command_special_mode_entries():
            ids = (self.height_command_special_mode_id == mode_idx).nonzero(as_tuple=False).flatten()
            if ids.numel() == 0:
                continue
            if not self._is_height_command_special_mode_active(mode_cfg):
                self.height_command_special_mode_id[ids] = -1
                continue
            # Heading commands can accelerate after the original sampling.
            eligible = self._height_command_candidate_mask(ids)
            self.height_command_special_mode_id[ids[~eligible]] = -1
            ids = ids[eligible]
            due = self.episode_length_buf[ids] >= self._height_step_next_update[ids]
            update_ids = ids[due]
            _, step_cfg = self._get_height_command_profile_cfg(mode_cfg)
            if update_ids.numel() > 0:
                height_min, height_max = self._cfg_value(step_cfg, "height_range")
                hold_min, hold_max = self._cfg_value(step_cfg, "hold_time_range_s")
                self._height_step_target[update_ids] = torch.empty(
                    update_ids.numel(), device=self.device
                ).uniform_(height_min, height_max)
                hold_time = torch.empty_like(self._height_step_target[update_ids]).uniform_(
                    hold_min, hold_max
                )
                hold_steps = (hold_time / self.step_dt).round().long().clamp_min(1)
                self._height_step_next_update[update_ids] = self.episode_length_buf[update_ids] + hold_steps
            output[ids] = self._height_step_target[ids]
        return output

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        # DirectRLEnv advances the episode clock before scoring this action.
        # Latch the target at the same clock as the action's observation.
        target = self._get_effective_height_cmd()
        active = self.height_command_special_mode_id >= 0
        changed = active & (
            ~torch.isfinite(self._response_target)
            | ((target - self._response_target).abs() > 1.0e-4)
        )
        self._response_initial_error = torch.where(
            changed, (target - self._get_observed_height()).abs(),
            torch.where(active, self._response_initial_error, 0.0),
        )
        self._response_direction = torch.where(
            changed,
            torch.sign(target - self._get_observed_height()),
            torch.where(active, self._response_direction, 0.0),
        )
        self._response_target = torch.where(active, target, float("nan"))
        self._response_active = active
        if self._reward_best_error:
            # 在动作执行前锁定该目标的初始误差，首个控制步的进展也应计入。
            self._response_best_error = torch.where(changed, self._response_initial_error, self._response_best_error)
            self._response_stable_time = torch.where(changed, 0., self._response_stable_time)
            self._response_settled &= ~changed

    def _get_height_reward_target_height(self):
        target = super()._get_height_reward_target_height()
        active = self._response_active & ~self.height_reward_airborne_state
        return torch.where(active, self._response_target, target)

    def _postprocess_reward_terms(self, reward_terms):
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        active_f = self._response_active.float()
        count = active_f.sum().clamp_min(1.0)
        height = self._get_observed_height()
        target = torch.where(self._response_active, self._response_target, height)
        height_error = (target - height).abs()
        sampling = self._response_active & ~self.reset_terminated & ~self.height_reward_airborne_state
        vertical_speed = self.robot.data.root_lin_vel_w[:, 2]
        directed_speed = vertical_speed * self._response_direction
        if self._reward_best_error:
            # 只奖励刷新本次目标的最小绝对误差，离开后回到原位没有新增收益。
            sampling &= torch.isfinite(height_error)
            progress = torch.where(sampling, (self._response_best_error - height_error).clamp_min(0.), 0.)
            self._response_best_error -= progress
            speed_reward_active = progress > 0.
            stable = sampling & (height_error <= 0.010 + 1.e-6)
            self._response_stable_time = torch.where(stable, self._response_stable_time + self.step_dt, 0.)
            settled = (self._response_stable_time + 1.e-6 >= 0.10) & ~self._response_settled
            self._response_settled |= settled
            # 汇总器统一乘以 step_dt，进展量和一次性达标奖在这里转成每秒速率。
            reward_terms["height_step_directed_vertical_speed"] = progress / self.step_dt
            reward_terms["height_step_settled"] = settled.float() / self.step_dt
        else:
            remaining_error = (target - height) * self._response_direction
            speed_reward_active = sampling & (self._response_initial_error > 1.0e-4) & (remaining_error > 0.01)
            reward_terms["height_step_directed_vertical_speed"] = torch.where(
                speed_reward_active, directed_speed.clamp(min=0.0), 0.0
            )
        reward_terms["height_step_mean_vertical_speed"] = torch.zeros_like(height)
        reward_terms["height_step_vertical_speed_variance"] = torch.zeros_like(height)
        reward_terms["height_step_early_tracking"] = torch.zeros_like(height)

        logs = {
            "HeightCurriculum/active_fraction": active_f.mean(),
            "HeightCurriculum/mean_abs_error_m": height_error.sum() / count,
            "HeightCurriculum/within_2cm": ((height_error <= 0.02) & self._response_active).float().sum() / count,
            "HeightCurriculum/speed_reward_active_fraction": speed_reward_active.float().mean(),
            "HeightCurriculum/instantaneous_mean_directed_vertical_speed_mps": (
                torch.where(speed_reward_active, directed_speed, 0.0).sum()
                / speed_reward_active.sum().clamp_min(1)
            ),
        }
        self._height_response_logs = logs
        return reward_terms

    def step(self, actions):
        result = super().step(actions)
        # The parent replaces the log dictionary on reset. Add step metrics afterwards.
        self.extras.setdefault("log", {}).update(self._height_response_logs)
        return result
