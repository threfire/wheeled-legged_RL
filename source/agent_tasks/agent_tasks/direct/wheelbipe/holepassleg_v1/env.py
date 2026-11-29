"""Holepass-v1 single-policy locomotion and one-shot jump environment."""

import torch

from .dogleg_env import DoglegEnv
from .jump_course import JumpCourse, JumpCourseCfg
from .platform_course import PlatformCourse, PlatformCourseCfg


class HolepassV1Env(DoglegEnv):
    def _setup_scene(self):
        settings = getattr(self.cfg, "platform_course_cfg", None)
        if settings and settings["reset_fraction"] > 0.0:
            from isaaclab import sim as sim_utils
            from isaaclab.assets import RigidObject, RigidObjectCfg

            platform = PlatformCourseCfg(**settings)
            jump = self.cfg.unified_jump_course_cfg
            jump_fraction = max(jump["reset_fraction"], *(value for _, value in jump["reset_fraction_stages"]), 0.0)
            if platform.reset_fraction + jump_fraction > 1.0:
                raise ValueError("The platform and flat jump reset fractions must sum to at most one")
            platform_asset = RigidObjectCfg(
                prim_path="/World/envs/env_.*/Platform",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)),
                spawn=sim_utils.CuboidCfg(
                    size=(platform.length_m, platform.width_m, platform.height_m),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.20, 0.38, 0.58)),
                ),
            )
            self._platform_asset = RigidObject(platform_asset)
            self.scene.rigid_objects["platform"] = self._platform_asset
            self._platform = PlatformCourse(self.num_envs, self.device, platform)
        super()._setup_scene()

    def _platform_kinematics(self):
        origins = self.terrain.env_origins
        root = self.robot.data.root_pos_w - origins
        wheels = self.robot.data.body_pos_w[:, self._wheel_link_idx] - origins[:, None, :]
        vertical_force = self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx, 2]
        return root, wheels, vertical_force

    def _jump_training_iteration(self) -> int:
        """Read the runner iteration, with a lightweight-test fallback."""
        getter = getattr(self, "_get_training_iteration", None)
        if callable(getter):
            return int(getter())
        return int(getattr(self, "_training_iteration", 0))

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

    def _on_command_updated(self):
        """Apply the platform drive and in-place jump commands."""
        super()._on_command_updated()
        platform = getattr(self, "_platform", None)
        if platform is not None:
            zero = torch.zeros_like(platform.approach_speed)
            drive_command = torch.stack((platform.approach_speed, zero, zero), dim=1)
            self.command[:, :3] = torch.where(platform.selected[:, None], drive_command, self.command[:, :3])
        course = self._jump_course()
        if course is None:
            return
        zero_mask = course.zero_command_active
        if not torch.any(zero_mask):
            return
        self.command[zero_mask, :3] = 0.0
        # Keep the generator in sync because _get_observations clones its
        # command tensor again before invoking this hook on the next frame.
        generator_command = getattr(self.command_generator, "command", None)
        if generator_command is not None:
            generator_command[zero_mask, :3] = 0.0
        velocity_command = getattr(self.command_generator, "vel_command_b", None)
        if velocity_command is not None:
            velocity_command[zero_mask, :3] = 0.0

    def _jump_contact_forces(self):
        return torch.linalg.norm(
            self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx], dim=-1
        )

    def _jump_height(self):
        # This draft is for Flat: origins identify local ground. Rough will
        # need a terrain-height reference before it can use this adapter.
        return self.robot.data.root_pos_w[:, 2] - self.terrain.env_origins[:, 2]

    def _jump_wheel_bottom_clearance(self):
        """Wheel bottom height above local flat ground, in meters."""
        wheel_centers_z = self.robot.data.body_pos_w[:, self._wheel_link_idx, 2]
        ground_z = self.terrain.env_origins[:, 2].unsqueeze(-1)
        return wheel_centers_z - ground_z - 0.06

    def _jump_leg_lengths(self):
        _, wheel_pos_b, _, _, _ = self._get_root_quat_inv_and_wheel_pos_b()
        return torch.linalg.norm(wheel_pos_b, dim=-1)

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        course = self._jump_course()
        if course is None:
            return terminated, timed_out
        step = int(self.common_step_counter)
        if self._unified_jump_last_step == step:
            return terminated, timed_out
        self._unified_jump_last_step = step
        iteration = self._jump_training_iteration()
        course.set_iteration(iteration)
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
            leg_length=self._jump_leg_lengths() if course.cfg.airborne_tuck_max_leg_m is not None else None,
        )
        platform = getattr(self, "_platform", None)
        if platform is not None:
            root, wheels, vertical_force = self._platform_kinematics()
            failed_platform = platform.update(
                dt=self.step_dt, time=self.episode_length_buf.float() * self.step_dt,
                root=root, wheels=wheels, vertical_force=vertical_force,
                upright=-self.robot.data.projected_gravity_b[:, 2],
                vz=self.robot.data.root_lin_vel_w[:, 2],
                tilt_rate=torch.linalg.norm(self.robot.data.root_ang_vel_b[:, :2], dim=-1),
                blocked=terminated | timed_out,
            )
            terminated = terminated | failed_platform | platform.just_succeeded
            if iteration >= platform.cfg.iteration_end:
                timed_out = timed_out | (platform.selected & ~terminated)
        # Failure ends the episode; contact and numerical safety terminations
        # are never suppressed by this jump adapter.
        return terminated | events["fail"], timed_out

    def _get_ctrl_mode_obs_raw(self):
        obs = super()._get_ctrl_mode_obs_raw()
        course = self._jump_course()
        if course is None or obs.shape[-1] < 7:
            return obs
        course.set_iteration(self._jump_training_iteration())
        obs = obs.clone()
        active = course.active
        obs[:, :5] = torch.where(active.unsqueeze(1), torch.zeros_like(obs[:, :5]), obs[:, :5])
        obs[:, 4] = torch.where(active, torch.ones_like(obs[:, 4]), obs[:, 4])
        obs[:, 5] = torch.where(active, course.target_root_height, obs[:, 5])
        obs[:, 6] = torch.where(active, course.time, obs[:, 6])
        platform = getattr(self, "_platform", None)
        if platform is not None:
            flag = platform.jump_flag_active.float()
            zero = torch.zeros_like(flag)
            platform_obs = torch.stack((
                1.0 - flag, zero, zero, zero, flag, flag * course.target_root_height,
                torch.where(platform.jump_flag_active, platform.jump_flag_time, zero),
            ), dim=1)
            obs[:, :7] = torch.where(platform.selected[:, None], platform_obs, obs[:, :7])
        return obs

    def _postprocess_reward_terms(self, reward_terms):
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        course = self._jump_course()
        if course is None:
            return reward_terms
        course.set_iteration(self._jump_training_iteration())
        # Ordinary height and vertical-velocity penalties conflict with flight.
        # Keep vx/wz tracking, upright, torque/power and harmful-contact terms.
        active = course.active | course.just_succeeded | course.just_missed
        platform = getattr(self, "_platform", None)
        if platform is not None:
            active = active | platform.near_platform | platform.just_succeeded
            cfg = platform.cfg
            _, wheels, vertical_force = self._platform_kinematics()
            clearance = (wheels[..., 2] - cfg.wheel_radius_m).amin(dim=1)
            reward_terms["platform_wheel_clearance"] = (clearance / platform.height).clamp(0.0, 1.0) * platform.near_platform
            reward_terms["platform_wheels_on_top"] = (
                platform.wheels_on_top(wheels, vertical_force).float().mean(dim=1) * platform.near_platform
            )
            reward_terms["platform_success"] = platform.just_succeeded.float() / self.step_dt
            if "termination" in reward_terms:
                reward_terms["termination"] = reward_terms["termination"] & ~platform.just_succeeded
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
        reward_terms.update(course.reward_terms(
            contact_force=self._jump_contact_forces(),
            root_height=self._jump_height(),
            vz=self.robot.data.root_lin_vel_w[:, 2],
            leg_length=self._jump_leg_lengths(),
            wheel_bottom_clearance=self._jump_wheel_bottom_clearance(),
            upright_cos=-self.robot.data.projected_gravity_b[:, 2],
            roll_error=self.robot.data.projected_gravity_b[:, 1],
        ))
        return reward_terms

    def _reset_idx(self, env_ids):
        course = self._jump_course()
        ids = self.robot._ALL_INDICES if env_ids is None else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device
        )
        logs = {}
        platform = getattr(self, "_platform", None)
        if platform is not None:
            attempted_platform = platform.selected[ids]
            if torch.any(attempted_platform):
                result = platform.succeeded[ids][attempted_platform].float()
                logs["Episode/Platform/attempts"] = float(result.numel())
                logs["Episode/Platform/successes"] = result.sum().item()
                logs["Episode/Platform/success_rate"] = result.mean().item()
                assigned_flag = platform.send_jump_flag[ids][attempted_platform]
                for name, group in (("with_jump_flag", assigned_flag), ("without_jump_flag", ~assigned_flag)):
                    if torch.any(group):
                        logs[f"Episode/Platform/{name}_success_rate"] = result[group].mean().item()
        if course is not None:
            attempted = course.triggered[ids]
            if torch.any(attempted):
                attempted_ids = ids[attempted]
                count = len(attempted_ids)
                successes = course.succeeded[attempted_ids].sum().item()
                logs.update({
                    "Episode/Jump/attempts": float(count),
                    "Episode/Jump/successes": float(successes),
                    "Episode/Jump/success_rate": float(successes / count),
                    "Episode/Jump/airborne_rate": course.was_airborne[attempted_ids].float().mean().item(),
                    "Episode/Jump/peak_root_height_m": course.peak_height[attempted_ids].mean().item(),
                    "Episode/Jump/airborne_duration_s": course.airborne_duration[attempted_ids].mean().item(),
                    "Episode/Jump/takeoff_contact_duration_s": course.takeoff_contact_duration[attempted_ids].mean().item(),
                })
                if course.cfg.minimum_airborne_s > 0.0:
                    lifted = course.was_airborne[attempted_ids]
                    if torch.any(lifted):
                        airborne_ids = attempted_ids[lifted]
                        flight_metrics = torch.stack((
                            course.airborne_peak_height[airborne_ids],
                            course.first_flight_duration[airborne_ids],
                            course.liftoff_velocity[airborne_ids],
                        )).mean(dim=1).tolist()
                        logs.update(zip((
                            "Episode/Jump/airborne_peak_root_height_m",
                            "Episode/Jump/first_flight_duration_s",
                            "Episode/Jump/liftoff_velocity_mps",
                        ), flight_metrics))
                        if course.cfg.airborne_tuck_max_leg_m is not None:
                            logs["Episode/Jump/airborne_tuck_rate"] = (
                                course.tucked_in_first_flight[airborne_ids].float().mean().item()
                            )
        super()._reset_idx(env_ids)
        if course is not None:
            iteration = self._jump_training_iteration()
            draw = None
            if platform is not None and platform.cfg.iteration_start <= iteration < platform.cfg.iteration_end:
                draw = torch.rand(len(ids), device=self.device)
            course.reset(ids, iteration, draw=draw)
            if platform is not None:
                previous = platform.selected[ids].clone()
                platform.reset(ids, iteration, draw, course.reset_fraction_at(iteration))
                selected = platform.selected[ids]
                changed = ids[previous | selected]
                if changed.numel():
                    platform_cfg = platform.cfg
                    pose = self._platform_asset.data.default_root_state[changed, :7].clone()
                    origins = self.terrain.env_origins[changed]
                    pose[:, :3] += origins
                    pose[:, 0] += platform.front_x[changed] + platform_cfg.length_m / 2.0
                    # Position the same cuboid so its top matches the sampled height.
                    top_z = origins[:, 2] + platform.height[changed]
                    pose[:, 2] = torch.where(platform.selected[changed], top_z - platform_cfg.height_m / 2.0, pose[:, 2])
                    self._platform_asset.write_root_pose_to_sim(pose, env_ids=changed)
                if draw is not None or changed.numel():
                    logs["Episode/Platform/reset_fraction"] = selected.float().mean().item()
            self.extras.setdefault("log", {}).update(logs)
