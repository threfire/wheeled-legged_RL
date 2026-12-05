"""Holepass-v2 jump pretraining followed by two raised-platform stages."""

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject, RigidObjectCfg

from .progressive_pretraining_env_v2 import HolepassV2ProgressivePretrainingEnv
from .stair_course_v2 import StairCourse, StairCourseCfg


class HolepassV2JumpStairEnv(HolepassV2ProgressivePretrainingEnv):
    """Run the one-policy jump course, then approach and clear a platform."""

    def _setup_scene(self):
        settings = getattr(self.cfg, "stair_course_cfg", None)
        if settings and settings.get("reset_fraction", 0.0) > 0.0:
            stair = StairCourseCfg(**dict(settings))
            platform_asset = RigidObjectCfg(
                prim_path="/World/envs/env_.*/JumpStairPlatform",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)),
                spawn=sim_utils.CuboidCfg(
                    size=(stair.length_m, stair.width_m, stair.height_m),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(
                        kinematic_enabled=True, disable_gravity=True
                    ),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=50.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.20, 0.38, 0.58)
                    ),
                ),
            )
            self._stair_asset = RigidObject(platform_asset)
            self.scene.rigid_objects["jump_stair_platform"] = self._stair_asset
            self._stair = StairCourse(self.num_envs, self.device, stair)
        super()._setup_scene()

    def _stair_kinematics(self):
        origins = self.terrain.env_origins
        root = self.robot.data.root_pos_w - origins
        wheels = self.robot.data.body_pos_w[:, self._wheel_link_idx] - origins[:, None, :]
        vertical_force = self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx, 2]
        return root, wheels, vertical_force

    def _get_effective_height_cmd(self):
        height = super()._get_effective_height_cmd()
        stair = getattr(self, "_stair", None)
        if stair is None or not torch.any(stair.jump_flag_active):
            return height
        course = self._jump_course()
        if course is None:
            target = stair.jump_root_peak
        else:
            target = torch.where(
                stair.selected, stair.jump_root_peak, course.target_root_height
            )
        return torch.where(stair.jump_flag_active, target, height)

    def _on_command_updated(self):
        super()._on_command_updated()
        stair = getattr(self, "_stair", None)
        if stair is None or not torch.any(stair.selected):
            return
        zero = torch.zeros_like(stair.approach_speed)
        drive_command = torch.stack((stair.approach_speed, zero, zero), dim=1)
        selected = stair.selected
        self.command[selected, :3] = drive_command[selected]
        generator_command = getattr(self.command_generator, "command", None)
        if generator_command is not None:
            generator_command[selected, :3] = drive_command[selected]
        velocity_command = getattr(self.command_generator, "vel_command_b", None)
        if velocity_command is not None:
            velocity_command[selected, :3] = drive_command[selected]

    def _get_ctrl_mode_obs_raw(self):
        obs = super()._get_ctrl_mode_obs_raw()
        stair = getattr(self, "_stair", None)
        if stair is None or obs.shape[-1] < 7 or not torch.any(stair.selected):
            return obs
        course = self._jump_course()
        if course is None:
            target = stair.jump_root_peak
        else:
            target = torch.where(
                stair.selected, stair.jump_root_peak, course.target_root_height
            )
        flag = stair.jump_flag_active
        zero = torch.zeros_like(flag)
        platform_obs = torch.stack(
            (1.0 - flag.float(), zero, zero, zero, flag.float(), flag.float() * target,
             torch.where(flag, stair.jump_flag_time, zero)), dim=1
        )
        obs = obs.clone()
        obs[stair.selected, :7] = platform_obs[stair.selected]
        return obs

    def _get_dones(self):
        terminated, timed_out = super()._get_dones()
        stair = getattr(self, "_stair", None)
        if stair is None:
            return terminated, timed_out
        root, wheels, vertical_force = self._stair_kinematics()
        failed = stair.update(
            dt=self.step_dt,
            time=self.episode_length_buf.float() * self.step_dt,
            root=root,
            wheels=wheels,
            vertical_force=vertical_force,
            upright=-self.robot.data.projected_gravity_b[:, 2],
            vz=self.robot.data.root_lin_vel_w[:, 2],
            tilt_rate=torch.linalg.norm(self.robot.data.root_ang_vel_b[:, :2], dim=-1),
            blocked=terminated | timed_out,
        )
        # A stair trigger must enter the same two-wheel jump state machine as
        # the standalone jump course. Keep the stair approach velocity; only
        # the jump phase and its dense flight/landing rewards are shared.
        course = self._jump_course()
        if course is not None:
            trigger = stair.jump_flag_active & stair.selected
            trigger &= ~course.active & ~course.succeeded & ~course.failed
            if torch.any(trigger):
                course.activate_external(
                    trigger,
                    self._jump_height(),
                    target_root_height=stair.jump_root_peak,
                    target_wheel_center_height=stair.jump_wheel_center,
                    minimum_peak_height=stair.jump_minimum_peak,
                )
        terminated = terminated | failed | stair.just_succeeded
        return terminated, timed_out

    def _postprocess_reward_terms(self, reward_terms):
        reward_terms = super()._postprocess_reward_terms(reward_terms)
        stair = getattr(self, "_stair", None)
        if stair is None:
            return reward_terms
        root, wheels, vertical_force = self._stair_kinematics()
        on_top = stair.wheels_on_top(wheels, vertical_force).all(dim=1)
        stable = on_top & (-self.robot.data.projected_gravity_b[:, 2] >= 0.94)
        stable &= self.robot.data.root_lin_vel_w[:, 2].abs() <= 0.25
        stable &= torch.linalg.norm(self.robot.data.root_ang_vel_b[:, :2], dim=-1) <= 1.0
        active = stair.near_platform | stair.jump_flag_active | stair.just_succeeded
        for name in (
            "track_height_exp", "track_height_exp_soft", "track_height_exp_tight",
            "track_height_square", "track_height_exp_both_wheels_contact", "lin_vel_z",
        ):
            if name in reward_terms:
                reward_terms[name] *= (~active).float()
        cfg = stair.cfg
        clearance = (wheels[..., 2] - cfg.wheel_radius_m).amin(dim=1)
        reward_terms["stair_wheel_clearance"] = (
            (clearance / cfg.height_m).clamp(0.0, 1.0) * stair.near_platform
        )
        reward_terms["stair_wheels_on_top"] = (
            stair.wheels_on_top(wheels, vertical_force).float().mean(dim=1)
            * stair.near_platform
        )
        reward_terms["stair_landing_stability"] = stable.float() * stair.near_platform
        reward_terms["stair_success"] = stair.just_succeeded.float() / self.step_dt
        return reward_terms

    def _reset_idx(self, env_ids):
        stair = getattr(self, "_stair", None)
        if stair is None:
            return super()._reset_idx(env_ids)
        ids = self.robot._ALL_INDICES if env_ids is None else self._as_env_ids_tensor(env_ids)
        previous = stair.selected[ids].clone()
        previous_result = stair.succeeded[ids][previous].float()
        super()._reset_idx(env_ids)
        iteration = self._jump_iteration()
        draw = torch.rand(ids.numel(), device=self.device)
        stair.reset(ids, iteration, draw=draw, jump_fraction=0.0)
        selected = stair.selected[ids]
        changed = ids[previous | selected]
        if changed.numel() > 0:
            cfg = stair.cfg
            pose = self._stair_asset.data.default_root_state[changed, :7].clone()
            origins = self.terrain.env_origins[changed]
            pose[:, :3] += origins
            pose[:, 0] += stair.front_x[changed] + cfg.length_m / 2.0
            top_z = origins[:, 2] + stair.height[changed]
            pose[:, 2] = torch.where(
                stair.selected[changed], top_z - cfg.height_m / 2.0, pose[:, 2]
            )
            self._stair_asset.write_root_pose_to_sim(pose, env_ids=changed)
        logs = self.extras.setdefault("log", {})
        if previous.any():
            logs["Episode/Stair/attempts"] = float(previous.sum().item())
            logs["Episode/Stair/successes"] = float(previous_result.sum().item())
            logs["Episode/Stair/success_rate"] = float(previous_result.mean().item())
        logs["Episode/Stair/reset_fraction"] = float(selected.float().mean().item())
