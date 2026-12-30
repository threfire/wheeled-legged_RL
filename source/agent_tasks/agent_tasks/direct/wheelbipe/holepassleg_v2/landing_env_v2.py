"""Flat landing pretraining and grounded/airborne high-to-low tuck sequences."""
import torch

from .env import HolepassV2Env


class HolepassV2LandingEnv(HolepassV2Env):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tuck_height = torch.zeros(self.num_envs, device=self.device)
        self._tuck_phase = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._tuck_elapsed = torch.zeros_like(self._tuck_height)
        self._tuck_settled = torch.zeros_like(self._tuck_height)
        self._tuck_lifted = torch.zeros_like(self._tuck_height, dtype=torch.bool)
        self._tuck_relanded = torch.zeros_like(self._tuck_lifted)
        self._tuck_airborne_pose = torch.zeros_like(self._tuck_lifted)
        self._tuck_starts = torch.zeros((), device=self.device)
        self._tuck_liftoffs = torch.zeros_like(self._tuck_starts)
        self._tuck_landings = torch.zeros_like(self._tuck_starts)

    def _high_tuck_candidate_mask(self, env_ids):
        grounded_reset = self.predefined_reset_air_command_limit_mode_id[env_ids] < 0
        jump_course = getattr(self, "_progressive_jump_course", None)
        if jump_course is not None:
            grounded_reset &= ~jump_course.selected[env_ids]
        return grounded_reset

    def _custom_reset_random(self, env_ids):
        super()._custom_reset_random(env_ids)
        self._tuck_phase[env_ids] = 0
        self._tuck_elapsed[env_ids] = 0.0
        self._tuck_settled[env_ids] = 0.0
        self._tuck_lifted[env_ids] = False
        self._tuck_relanded[env_ids] = False
        self._tuck_airborne_pose[env_ids] = False
        cfg = self.cfg.high_tuck_course
        if self._get_reset_training_iteration() < cfg["iteration_start"]:
            return
        selected = env_ids[self._high_tuck_candidate_mask(env_ids) & (
            torch.rand(len(env_ids), device=self.device) < cfg["probability"]
        )]
        if selected.numel() == 0:
            return

        airborne_fraction = float(cfg.get("airborne_fraction", 0.0))
        airborne_mask = torch.rand(len(selected), device=self.device) < airborne_fraction
        airborne_ids = selected[airborne_mask]
        grounded_ids = selected[~airborne_mask]

        self._tuck_phase[grounded_ids] = 1
        self._tuck_height[grounded_ids] = torch.empty(
            len(grounded_ids), device=self.device
        ).uniform_(*cfg["initial_height_range"])
        if airborne_ids.numel() > 0:
            self._reset_high_tuck_airborne_pose(airborne_ids, cfg)

    def _reset_high_tuck_airborne_pose(self, env_ids, cfg):
        """Start the high-tuck task in an elevated, wheel-clear pose."""
        root_height = torch.empty(len(env_ids), device=self.device).uniform_(
            *cfg["airborne_initial_height_range"]
        )
        terrain_origin = self.terrain.env_origins[env_ids]
        root_state = self.robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += terrain_origin
        root_state[:, 2] = terrain_origin[:, 2] + root_height
        self.robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self.robot.write_root_velocity_to_sim(
            torch.zeros_like(root_state[:, 7:13]), env_ids=env_ids
        )

        leg_min, leg_max = self.cfg.leg_length_range
        wheel_radius = 0.06
        clearance = float(cfg["airborne_wheel_clearance_m"])
        safe_leg_max = torch.minimum(
            torch.full_like(root_height, float(leg_max)),
            root_height - wheel_radius - clearance,
        )
        safe_leg_max = torch.clamp(safe_leg_max, min=float(leg_min))
        leg_length = float(leg_min) + torch.rand(
            (len(env_ids), 2), device=self.device
        ) * (safe_leg_max[:, None] - float(leg_min))
        angle_range = cfg.get("airborne_leg_angle_range", (-0.7853981634, 0.7853981634))
        leg_angle = torch.empty_like(leg_length).uniform_(*angle_range)
        joint_positions = (
            self._inverse_kinematics(leg_length, leg_angle)
            .transpose(-2, -1)
            .reshape(len(env_ids), -1)
        )
        self.robot.write_joint_state_to_sim(
            joint_positions,
            torch.zeros_like(joint_positions),
            self.reorder_reset_joint_idx,
            env_ids,
        )
        spring_aux = getattr(self, "_gas_reset_aux", None)
        if spring_aux is not None:
            spring_joint_names = [
                f"{side}_{name}"
                for side in ("left", "right")
                for name in ("gas_spring_rear_mount", "gas_spring_slider")
            ]
            spring_joint_ids, _ = self.robot.find_joints(
                spring_joint_names, preserve_order=True
            )
            spring_positions = spring_aux.reshape(len(env_ids), 4)
            self.robot.write_joint_state_to_sim(
                spring_positions,
                torch.zeros_like(spring_positions),
                spring_joint_ids,
                env_ids,
            )

        self._tuck_phase[env_ids] = 2
        self._tuck_height[env_ids] = float(cfg["low_height_m"])
        self._tuck_lifted[env_ids] = False
        self._tuck_airborne_pose[env_ids] = True
        self._tuck_starts.add_(len(env_ids))

    def _on_command_updated(self):
        super()._on_command_updated()
        self.command[self._tuck_phase != 0, :3] = 0.0

    def _get_effective_height_cmd(self):
        height = super()._get_effective_height_cmd()
        return torch.where(self._tuck_phase != 0, self._tuck_height, height)

    def _wheel_has_contact(self, threshold):
        forces = self.contact_sensor.data.net_forces_w[:, self._desired_contact_link_idx]
        return torch.linalg.vector_norm(forces, dim=-1) > threshold

    def _get_rewards(self):
        low = self._tuck_phase == 2
        if torch.any(low):
            cfg = self.cfg.high_tuck_course
            contact = self._wheel_has_contact(cfg["wheel_contact_force_n"])
            min_wheel_height = self.robot.data.body_pos_w[:, self._wheel_link_idx, 2].amin(dim=1)
            clearance = min_wheel_height - self._get_height_measure_wheel_radius()
            # Trigger before scoring so even a short, physical flight reaches
            # the shared landing state machine in the same control step.
            lifted = low & ~self._tuck_lifted & ~contact.any(dim=1) & (
                clearance >= cfg["lift_clearance_m"]
            )
            self.airborne_force_enter_request |= lifted
            self._tuck_lifted |= lifted
            upright = self.robot.data.projected_gravity_b[:, 2] < -0.97
            landed = low & self._tuck_lifted & ~self._tuck_relanded & contact.all(dim=1) & upright
            self._tuck_relanded |= landed
            self._tuck_liftoffs.add_(lifted.sum())
            self._tuck_landings.add_(landed.sum())
        return super()._get_rewards()

    def _get_observations(self):
        if torch.any(self._tuck_phase != 0):
            cfg = self.cfg.high_tuck_course
            both_on_ground = self._wheel_has_contact(cfg["wheel_contact_force_n"]).all(dim=1)
            high = self._tuck_phase == 1
            low = self._tuck_phase == 2
            upright = self.robot.data.projected_gravity_b[:, 2] < -0.97
            stable = high & both_on_ground & upright & (
                (self._get_observed_height() - self._tuck_height).abs() <= cfg["height_tolerance_m"]
            ) & (
                self.robot.data.root_link_lin_vel_w[:, 2].abs() <= cfg["stable_vertical_speed_mps"]
            )
            self._tuck_elapsed.add_((self._tuck_phase != 0) * self.step_dt)
            self._tuck_settled = torch.where(stable, self._tuck_settled + self.step_dt, 0.0)
            tuck = high & (self._tuck_settled >= cfg["stable_duration_s"])
            expired = (high & ~tuck & (self._tuck_elapsed >= cfg["setup_timeout_s"])) | (
                low & (self._tuck_elapsed >= cfg["hold_low_s"])
            )
            self._tuck_phase[expired] = 0
            self._tuck_phase[tuck] = 2
            self._tuck_height[tuck] = cfg["low_height_m"]
            self._tuck_elapsed[tuck] = 0.0
            self._tuck_starts.add_(tuck.sum())

        observations = super()._get_observations()
        logs = self.extras.setdefault("log", {})
        logs["LandingCourse/air_reset_command_active_fraction"] = (
            self.predefined_reset_air_command_limit_remaining_time > 0.0
        ).float().mean()
        logs["LandingCourse/airborne_active_fraction"] = self.height_reward_airborne_state.float().mean()
        logs["LandingCourse/high_tuck_starts"] = self._tuck_starts.clone()
        logs["LandingCourse/high_tuck_liftoff_rate"] = self._tuck_liftoffs / self._tuck_starts.clamp_min(1.0)
        logs["LandingCourse/high_tuck_recontact_rate"] = self._tuck_landings / self._tuck_liftoffs.clamp_min(1.0)
        active_tuck = self._tuck_phase != 0
        logs["LandingCourse/high_tuck_airborne_pose_fraction"] = (
            (self._tuck_airborne_pose & active_tuck).float().sum()
            / active_tuck.float().sum().clamp_min(1.0)
        )
        return observations
