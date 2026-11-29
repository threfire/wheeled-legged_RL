"""Unregistered Dogleg environment adapter for a single-policy jump course.

Nothing imports this adapter from the production task registry. A future task
must explicitly select both this environment and its companion configuration.
"""

import torch

from .dogleg_env import DoglegEnv
from .dogleg_jump_course import JumpCourse, JumpCourseCfg


class DoglegUnifiedJumpEnv(DoglegEnv):
    def _jump_course(self):
        cfg = getattr(self.cfg, "unified_jump_course_cfg", {})
        if not cfg.get("enabled", False):
            return None
        if not hasattr(self, "_unified_jump_course"):
            self._unified_jump_course = JumpCourse(
                self.num_envs, self.device, JumpCourseCfg(**dict(cfg))
            )
            self._unified_jump_last_step = -1
        return self._unified_jump_course

    def _jump_contact_forces(self):
        return torch.linalg.norm(
            self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx], dim=-1
        )

    def _jump_height(self):
        # This draft is for Flat: origins identify local ground. Rough will
        # need a terrain-height reference before it can use this adapter.
        return self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        course = self._jump_course()
        if course is None:
            return terminated, timed_out
        step = int(self.common_step_counter)
        if self._unified_jump_last_step == step:
            return terminated, timed_out
        self._unified_jump_last_step = step
        blocked = terminated | timed_out
        for name in ("_recovery_active", "wheel_forward_stair_state"):
            mask = getattr(self, name, None)
            if mask is not None:
                blocked = blocked | mask
        legacy_jump_phase = getattr(self, "jump_takeoff_phase", None)
        if legacy_jump_phase is not None:
            blocked = blocked | (legacy_jump_phase != 0)
        special_mode = getattr(self.command_generator, "special_mode_id", None)
        if special_mode is not None:
            blocked = blocked | (special_mode >= 0)
        events = course.update(
            dt=self.step_dt,
            episode_time=self.episode_length_buf.float() * self.step_dt,
            contact_force=self._jump_contact_forces(),
            upright_cos=-self.robot.data.projected_gravity_b[:, 2],
            root_height=self._jump_height(),
            vz=self.robot.data.root_lin_vel_w[:, 2],
            tilt_rate=torch.linalg.norm(self.robot.data.root_ang_vel_b[:, :2], dim=-1),
            blocked=blocked,
        )
        # Failure ends the episode; contact and numerical safety terminations
        # are never suppressed by this jump adapter.
        return terminated | events["fail"], timed_out

    def _get_ctrl_mode_obs_raw(self):
        obs = super()._get_ctrl_mode_obs_raw()
        course = self._jump_course()
        if course is None or obs.shape[-1] < 7:
            return obs
        obs = obs.clone()
        active = course.active
        obs[:, :5] = torch.where(active.unsqueeze(1), torch.zeros_like(obs[:, :5]), obs[:, :5])
        obs[:, 4] = torch.where(active, torch.ones_like(obs[:, 4]), obs[:, 4])
        obs[:, 5] = torch.where(active, course.cfg.target_root_height_m, obs[:, 5])
        obs[:, 6] = torch.where(active, course.time, obs[:, 6])
        return obs

    def _postprocess_reward_terms(self, reward_terms):
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        course = self._jump_course()
        if course is None:
            return reward_terms
        # Ordinary height and vertical-velocity penalties conflict with flight.
        # Keep vx/wz tracking, upright, torque/power and harmful-contact terms.
        active = course.active
        for name in (
            "track_height_exp", "track_height_exp_soft", "track_height_exp_tight",
            "track_height_square", "track_height_exp_both_wheels_contact", "lin_vel_z",
        ):
            if name in reward_terms:
                reward_terms[name] *= (~active).float()
        # Fudan jump task permits faster leg motion than normal locomotion.
        for name in ("leg_joint_vel", "leg_joint_acc", "action_smoothness_leg", "action_smoothness_wheel"):
            if name in reward_terms:
                reward_terms[name] *= torch.where(active, 0.1, 1.0)
        _, wheel_pos_b, _, _, _ = self._get_root_quat_inv_and_wheel_pos_b()
        reward_terms.update(course.reward_terms(
            contact_force=self._jump_contact_forces(),
            root_height=self._jump_height(),
            vz=self.robot.data.root_lin_vel_w[:, 2],
            leg_length=torch.linalg.norm(wheel_pos_b, dim=-1),
        ))
        return reward_terms

    def _reset_idx(self, env_ids):
        course = self._jump_course()
        ids = self.robot._ALL_INDICES if env_ids is None else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device
        )
        logs = {}
        if course is not None:
            attempted = course.triggered[ids]
            if torch.any(attempted):
                attempted_ids = ids[attempted]
                count = len(attempted_ids)
                successes = course.succeeded[attempted_ids].sum().item()
                logs = {
                    "Episode/Jump/attempts": float(count),
                    "Episode/Jump/successes": float(successes),
                    "Episode/Jump/success_rate": float(successes / count),
                    "Episode/Jump/airborne_rate": course.was_airborne[attempted_ids].float().mean().item(),
                    "Episode/Jump/peak_root_height_m": course.peak_height[attempted_ids].mean().item(),
                }
        super()._reset_idx(env_ids)
        if course is not None:
            course.reset(ids, self._get_training_iteration())
            self.extras.setdefault("log", {}).update(logs)
