"""八个专项共用同一个 Isaac Lab 场景，在回合边界调整训练分配。"""
import torch

from agent_tasks.manager.mdp.isaaclab.commands import SpecialModeUniformVelocityCommand
from .adaptive_course import AdaptiveCourse, BASE, ROLLING, STAIR_DOWN, STAIR_ROLL, TURN
from .base_review import BaseReview
from .rolling_balls import RollingBallPool, create_collection
from .rough_env import RoughCourseEnv
from .stair_tasks import StairTasks


class AdaptiveVelocityCommand(SpecialModeUniformVelocityCommand):
    def _assign_special_modes(self, non_standing_ids):
        # 冲刺和自旋留给基础复习。转弯由专项分配，不能在其他地形重复抽取。
        course = getattr(self._env, "adaptive_course", None)
        if course is not None:
            non_standing_ids = non_standing_ids[course.group[non_standing_ids] == BASE]
            # 高姿态准备最长可持续 4 秒，期间可能跨过下一次速度指令采样。
            tuck = self._env._tuck_phase[non_standing_ids] != 0
            resetting = self._env.episode_length_buf[non_standing_ids] == 0
            reserved = self._env.base_review.reserved[non_standing_ids]
            non_standing_ids = non_standing_ids[(~tuck | resetting) & ~reserved]
        super()._assign_special_modes(non_standing_ids)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        course = getattr(self._env, "adaptive_course", None)
        if course is None:
            return
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        group = course.group[ids]
        self.is_standing_env[ids] &= group == BASE
        turns = ids[group == TURN]
        if not turns.numel():
            return
        self.is_heading_env[turns] = False
        entry = self.cfg.special_modes[self._mode_names.index("turn_entry")]
        if self._training_iteration < entry.iteration_end:
            batches = (("turn_entry", turns),)
        else:
            fast = torch.rand(len(turns), device=self.device) < 0.5
            batches = (("fast_turn", turns[fast]), ("tight_turn", turns[~fast]))
        for name, subset in batches:
            if not subset.numel():
                continue
            index = self._mode_names.index(name)
            ranges = self.cfg.special_modes[index].ranges
            self.special_mode_id[subset] = index
            for axis, bounds in enumerate((ranges.lin_vel_x, ranges.lin_vel_y, ranges.ang_vel_z)):
                self.vel_command_b[subset, axis] = self._sample_range_spec(
                    self._normalize_range_spec(bounds), len(subset), self.device
                )


class AdaptiveCourseEnv(RoughCourseEnv):
    def _setup_scene(self):
        if not self.cfg.scene.replicate_physics or not self.cfg.scene.filter_collisions:
            raise ValueError("滚动弹丸需要克隆物理场景并启用并行环境碰撞隔离")
        self._balls = create_collection(self.cfg.rolling_ball_cfg, self.cfg.seed)
        self.scene.rigid_object_collections["rolling_balls"] = self._balls
        super()._setup_scene()

    def __init__(self, *args, **kwargs):
        self.adaptive_course = None
        self.base_review = None
        self.stairs = None
        super().__init__(*args, **kwargs)
        self.adaptive_course = AdaptiveCourse(
            self.num_envs, self.device, self.cfg.adaptive_course_cfg, self.cfg.terrain.terrain_generator
        )
        self.base_review = BaseReview(self.num_envs, self.device, self.cfg.high_tuck_course["base_reset_share"])
        self._ball_pool = RollingBallPool(self._balls, self.cfg.rolling_ball_cfg, self.terrain)
        self.stairs = StairTasks(self.adaptive_course.group, self.cfg.terrain.terrain_generator, self.step_dt)
        # 接触传感器与 articulation 的 body 索引不一定相同，按车轮名称对齐两侧。
        self._stair_force_ids = [
            self.contact_sensor.body_names.index(self.robot.body_names[i]) for i in self._wheel_link_idx
        ]
        self._mass_kg = self._get_body_masses_tensor().sum(dim=1).clamp_min(1.)
        self._normal_impulse = torch.zeros(self.num_envs, 2, device=self.device)
        self._impulse_steps = 0
        self._flat_jump_counts = torch.zeros(4, dtype=torch.long, device=self.device)

    def _accumulate_normal_impulse(self):
        if self._impulse_steps:
            history = self.contact_sensor.data.net_forces_w_history
            fz = history[:, :self._impulse_steps, self._stair_force_ids, 2]
            self._normal_impulse.add_(fz.clamp_min(0.).sum(dim=1), alpha=self.cfg.sim.dt)
            self._impulse_steps = 0

    def _pre_physics_step(self, actions):
        super()._pre_physics_step(actions)
        self._normal_impulse.zero_()
        self._impulse_steps = 0

    def _apply_action(self):
        # 250 Hz 接触历史只有 3 帧，50 Hz 控制步含 5 帧。覆盖前先读取，再补齐末尾两帧。
        if self._impulse_steps >= self.cfg.contact_sensor.history_length:
            self._accumulate_normal_impulse()
        super()._apply_action()
        self._impulse_steps += 1

    def _jump_review_mask(self, ids):
        if self.adaptive_course is None:
            return super()._jump_review_mask(ids)
        return self.adaptive_course.group[ids] == BASE

    def _jump_reset_draw(self, ids):
        draw = super()._jump_reset_draw(ids)
        if self.base_review is not None:
            self.base_review.reserve(ids, self._jump_review_mask(ids),
                                     draw < self.cfg.unified_jump_course_cfg["reset_fraction"])
        return draw

    def _get_observations(self):
        obs = super()._get_observations()
        if self.base_review is not None:
            self.extras.setdefault("log", {}).update(self.base_review.observe(self._tuck_phase))
        return obs

    def _jump_reset_logs(self, ids):
        # 此时已抽取新分组，使用上个回合保留的外部跳阶标记来区分平地跳跃。
        if self.adaptive_course is None:
            return super()._jump_reset_logs(ids)
        jump = self._jump_course()
        flat = ~jump.external_target_active[ids]
        completed = flat & jump.selected[ids] & (self.reset_terminated[ids] | self.reset_time_outs[ids])
        self._flat_jump_counts += torch.stack((
            completed.sum(), (completed & jump.triggered[ids]).sum(),
            (completed & jump.was_airborne[ids]).sum(), (completed & jump.succeeded[ids]).sum(),
        ))
        chosen, started, airborne, passed = self._flat_jump_counts.float().unbind()
        logs = super()._jump_reset_logs(ids[flat])
        logs.update({
            "BaseReview/jump_selected": chosen, "BaseReview/jump_triggered": started,
            "BaseReview/jump_airborne": airborne, "BaseReview/jump_succeeded": passed,
            "BaseReview/jump_success_per_selected": passed / chosen.clamp_min(1.),
        })
        return logs

    def _height_review_mask(self, env_ids):
        if self.adaptive_course is None:
            return None
        return ((self.adaptive_course.group[env_ids] == BASE)
                & (self.predefined_reset_ground_command_override_until_time[env_ids] <= 0.))

    def _high_tuck_candidate_mask(self, env_ids):
        review = self._height_review_mask(env_ids)
        if review is None or self.base_review is None:
            return torch.zeros_like(env_ids, dtype=torch.bool)
        return (review & super()._high_tuck_candidate_mask(env_ids)
                & (self.height_command_special_mode_id[env_ids] < 0)
                & (self.command_generator.special_mode_id[env_ids] < 0)
                & self.base_review.reserved[env_ids])

    def _exclude_recovery_reset(self, env_ids):
        ids = self._as_env_ids_tensor(env_ids)
        disabled = ~self._jump_review_mask(ids)
        if self.base_review is not None:
            disabled |= self.base_review.reserved[ids]
        return disabled

    def _get_predefined_reset_air_disabled_mask(self, env_ids=None):
        disabled = super()._get_predefined_reset_air_disabled_mask(env_ids)
        return disabled | self._exclude_recovery_reset(env_ids)

    def _get_predefined_reset_ground_disabled_mask(self, env_ids=None):
        disabled = super()._get_predefined_reset_ground_disabled_mask(env_ids)
        return disabled | self._exclude_recovery_reset(env_ids)

    def _jump_landing_allowed(self):
        return self.stairs.landing_allowed if self.stairs is not None else None

    def _jump_landing_rejected(self):
        return self.stairs.landing_rejected if self.stairs is not None else None

    def _get_dones(self):
        if self.stairs is not None:
            data = self.robot.data
            origins = self.terrain.env_origins
            jump = self._jump_course()
            self._accumulate_normal_impulse()
            wheel_world = data.body_pos_w[:, self._wheel_link_idx]
            wheels = wheel_world - origins[:, None, :]
            forces = self.contact_sensor.data.net_forces_w[:, self._stair_force_ids]
            self.stairs.measure(
                wheels, forces, self._jump_leg_lengths(), self._jump_height(), jump.triggered,
                normal_impulse=self._normal_impulse,
            )
        terminated, timed_out = super()._get_dones()
        # 此处指令仍对应刚执行的动作。奖励函数末尾会重采下一步的指令。
        if self.adaptive_course is not None:
            course = self.adaptive_course
            upright = -data.projected_gravity_b[:, 2]
            tilt_rate = torch.linalg.vector_norm(data.root_ang_vel_b[:, :2], dim=1)
            blocked = terminated | timed_out
            trigger = self.stairs.finish_step(
                speed=data.root_lin_vel_w[:, 0], vz=data.root_lin_vel_w[:, 2],
                upright=upright, tilt_rate=tilt_rate, pitch_rate=data.root_ang_vel_b[:, 1],
                target_speed=self.command[:, 0], mass_kg=self._mass_kg,
                jump_triggered=jump.triggered, jump_landed=jump.succeeded,
                blocked=blocked, reached=course.reached,
            )
            ids = trigger.nonzero(as_tuple=False).flatten()
            if ids.numel():
                # 使用 MJump 的高度和模式信号。保留前进指令，避免外部激活后目标速度变成零。
                self._ensure_jump_velocity_commands()
                self._progressive_jump_velocity_command[ids, :3] = self.command[ids, :3]
                rise = self.stairs.geometry[:, 1]
                jump.activate_external(
                    ids, self._jump_height(), target_root_height=rise + .35,
                    target_wheel_center_height=rise + .10, minimum_peak_height=rise + .25,
                )
            if self.common_step_counter % self.cfg.rolling_ball_cfg["recycle_steps"] == 0:
                self._ball_pool.advance(data.root_pos_w[:, :2], data.root_lin_vel_w[:, 0],
                                        course.rolling_displaced, wheel_xy=wheel_world[:, :, :2],
                                        exposed=course.exposed)
            course.observe(
                self.command, data.root_lin_vel_b[:, 0], data.root_ang_vel_b[:, 2],
                data.projected_gravity_b[:, 1], data.root_pos_w[:, :2] - origins[:, :2],
                wheels[:, :, 1], wheels=wheels, forces=forces, upright=upright,
                vz=data.root_lin_vel_w[:, 2], tilt_rate=tilt_rate, blocked=blocked, dt=self.step_dt,
            )
        return terminated, timed_out

    def _postprocess_reward_terms(self, reward_terms):
        terms = super()._postprocess_reward_terms(reward_terms)
        if self.stairs is None:
            return terms
        # 记录实际参与本控制步的环境份额，与配置里的条件采样概率分开。
        for idx, name, _ in self._height_command_special_mode_entries():
            self._height_response_logs[f"BaseReview/{name}"] = (self.height_command_special_mode_id == idx).float().mean()
        self._height_response_logs["BaseReview/high_tuck"] = (self._tuck_phase != 0).float().mean()
        terms["terrain_stable_pass"] = self.adaptive_course.pass_rate
        jump = self._jump_course()
        return self.stairs.shape_rewards(terms, jump.active | jump.just_succeeded | jump.just_missed)

    def _reset_idx(self, env_ids):
        course = self.adaptive_course
        if course is not None:
            ids = self._as_env_ids_tensor(env_ids)
            cols = course.reset(ids, self.reset_terminated[ids], self.reset_time_outs[ids],
                                self._get_training_iteration(), levels=self.terrain.terrain_levels[ids])
            # V2 在下方的 super 里抽行并按新列写回出生点，然后执行复位和指令采样。
            self.terrain.terrain_types[ids] = cols.to(self.terrain.terrain_types.dtype)
        super()._reset_idx(env_ids)
        if course is not None:
            self.stairs.reset(ids, self.terrain.terrain_levels[ids], self.reset_heading_target[ids])
            # 在平坦起步区前后扰动 30 cm，保留地形原点供判分和边界复位使用。
            group = course.group[ids]
            stair_ids = ids[(group >= STAIR_ROLL) & (group <= STAIR_DOWN)]
            if stair_ids.numel():
                pose = self.robot.data.root_state_w[stair_ids, :7].clone()
                pose[:, 0] += torch.empty_like(pose[:, 0]).uniform_(-.30, .30)
                self.robot.write_root_pose_to_sim(pose, env_ids=stair_ids)
            self._ball_pool.reset(ids, course.group[ids] == ROLLING)
            self.extras.setdefault("log", {}).update(course.logs)
