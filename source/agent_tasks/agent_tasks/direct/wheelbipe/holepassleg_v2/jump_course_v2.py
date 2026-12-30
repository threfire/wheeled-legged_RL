"""Opt-in, one-shot jump curriculum. No Isaac imports or task registration.

Fudan-style reward targets are initial experimental values, not calibrated
Dogleg limits. State transitions observe contacts; they never prescribe actions.
"""

from dataclasses import dataclass, field

import torch


@dataclass
class JumpCourseCfg:
    enabled: bool = False
    iteration_start: int = 2000
    reset_fraction: float = 0.10
    # Absolute fraction of all reset samples reserved for zero-command jumps.
    # The remainder of reset_fraction is a moving jump (for example, 0.20
    # zero-command + 0.10 moving when reset_fraction is 0.30).
    zero_command_fraction: float = 0.0
    # Ordered (iteration, reset probability) overrides, applied at each reset.
    reset_fraction_stages: tuple[tuple[int, float], ...] = ()
    ready_duration_s: float = 0.20
    upright_cos_min: float = 0.94
    contact_force_n: float = 5.0
    ready_max_abs_vz: float = 0.15
    ready_max_tilt_rate: float = 1.0
    takeoff_timeout_s: float = 1.5
    total_timeout_s: float = 4.0
    # Safety line for preparation/PUSH. The hard line is only a last-resort
    # numerical/geometry reset after it is crossed continuously.
    minimum_root_height_m: float = 0.190
    hard_root_height_m: float | None = 0.175
    hard_root_height_duration_s: float = 0.10
    sequence_time_penalty_scale: float = 0.25
    landing_stable_s: float = 0.30
    landing_max_abs_vz: float = 0.25
    landing_upright_cos_min: float = 0.94
    landing_max_tilt_rate: float = 1.0
    # Root reference point above local ground; NOT a 0.65 m rise from takeoff.
    target_root_height_m: float = 0.65
    push_velocity_saturation_mps: float = 3.0
    # Optional fresh-training curriculum for the jump-height target.  Each
    # entry is (new local training iteration, target root height in metres).
    target_root_height_stages: tuple[tuple[int, float], ...] = ()
    target_wheel_center_height_m: float = 0.15
    # Each entry is (new local training iteration, wheel-center height above ground).
    target_wheel_center_height_stages: tuple[tuple[int, float], ...] = ()
    # A positive minimum airtime qualifies the first uninterrupted flight
    # using its own peak and rise above the first contact-free sample.
    minimum_peak_height_m: float = 0.45
    minimum_airborne_s: float = 0.0
    minimum_airborne_rise_m: float = 0.0
    airborne_tuck_max_leg_m: float | None = None
    extended_leg_m: float = 0.31
    tucked_leg_m: float = 0.16
    # Target leg length while the flight command is held at the low 18 cm
    # posture.  The term is opt-in through reward_weights.
    flight_leg_target_m: float = 0.16
    airborne_leg_max_m: float = 0.25
    airborne_wheel_bottom_min_m: float = 0.20
    clearance_reward_sigma_m: float = 0.025
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "jump_flight": 0.15,
        "jump_encourage": 1.0,
        "jump_upward_velocity": 6.0,
        "jump_push_velocity": 0.0,
        "jump_flight_height": 6.0,
        "jump_peak_height_error": -10.0,
        "jump_wheel_center_height_error": -10.0,
        "jump_leg_tuck": 1.7,
        "jump_flight_leg_length_error": 0.0,
        "jump_leg_extension_speed": 0.0,
        "jump_leg_asymmetry": 0.0,
        "jump_roll": 0.0,
        "jump_takeoff_extend": 0.5,
        "jump_takeoff_contact": 0.0,
        "jump_leg_short": 1.5,
        "jump_wheel_clearance": 1.5,
        "jump_low_body_height": -3.0,
        "jump_sequence_time": -0.25,
        "jump_leg_short_safety": -3.0,
        "jump_upright": 4.0,
    })
    # V3 单独启用落地事件，保留平地 MJump 原有的空中奖励。
    landing_event_rewards: bool = False

    def __post_init__(self):
        if not 0.0 <= self.reset_fraction <= 1.0:
            raise ValueError("reset_fraction must be in [0, 1]")
        if not 0.0 <= self.zero_command_fraction <= self.reset_fraction:
            raise ValueError("zero_command_fraction must be in [0, reset_fraction]")
        previous_start = -1
        for start, fraction in self.reset_fraction_stages:
            if start < self.iteration_start or start <= previous_start:
                raise ValueError("reset_fraction_stages must increase from iteration_start")
            if not 0.0 <= fraction <= 1.0:
                raise ValueError("stage reset probability must be in [0, 1]")
            previous_start = start
        previous_height_start = -1
        for start, height in self.target_root_height_stages:
            if start < 0 or start <= previous_height_start:
                raise ValueError("target_root_height_stages must increase from zero")
            if height <= 0.0:
                raise ValueError("target root heights must be positive")
            previous_height_start = start
        previous_wheel_height_start = -1
        for start, height in self.target_wheel_center_height_stages:
            if start < 0 or start <= previous_wheel_height_start:
                raise ValueError("target_wheel_center_height_stages must increase from zero")
            if height <= 0.0:
                raise ValueError("target wheel-center heights must be positive")
            previous_wheel_height_start = start
        if self.takeoff_timeout_s <= 0 or self.total_timeout_s <= self.takeoff_timeout_s:
            raise ValueError("total_timeout_s must exceed a positive takeoff_timeout_s")
        if self.hard_root_height_m is not None and self.hard_root_height_m >= self.minimum_root_height_m:
            raise ValueError("hard_root_height_m must be below minimum_root_height_m")
        if self.hard_root_height_duration_s <= 0:
            raise ValueError("hard_root_height_duration_s must be positive")
        if min(self.ready_duration_s, self.landing_stable_s, self.contact_force_n) <= 0:
            raise ValueError("contact threshold and stability durations must be positive")
        if not 0.0 < self.upright_cos_min <= 1.0 or min(
            self.ready_max_abs_vz, self.ready_max_tilt_rate
        ) <= 0:
            raise ValueError("takeoff posture and velocity limits must be positive")
        if not 0.0 < self.landing_upright_cos_min <= 1.0 or self.landing_max_tilt_rate <= 0:
            raise ValueError("landing posture and tilt-rate limits must be positive")
        if self.push_velocity_saturation_mps <= 0:
            raise ValueError("push_velocity_saturation_mps must be positive")
        if self.airborne_leg_max_m <= 0 or self.airborne_wheel_bottom_min_m < 0:
            raise ValueError("airborne leg/clearance thresholds are invalid")
        if self.clearance_reward_sigma_m <= 0:
            raise ValueError("clearance_reward_sigma_m must be positive")
        if self.minimum_peak_height_m < 0.0:
            raise ValueError("minimum_peak_height_m must be nonnegative")
        if self.minimum_airborne_s < 0.0 or self.minimum_airborne_rise_m < 0.0:
            raise ValueError("minimum airtime and airborne rise must be nonnegative")
        if self.airborne_tuck_max_leg_m is not None:
            if not self.airborne_tuck_max_leg_m > 0.0 or self.minimum_airborne_s <= 0.0:
                raise ValueError("airborne tuck needs a positive leg-length limit and minimum airtime")


class JumpCourse:
    IDLE, PUSH, FLIGHT, LAND = range(4)

    def __init__(self, count: int, device, cfg: JumpCourseCfg):
        self.cfg = cfg
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.pending = torch.zeros(count, dtype=torch.bool, device=device)
        self.selected = torch.zeros_like(self.pending)
        self.zero_command_selected = torch.zeros_like(self.pending)
        self.triggered = torch.zeros_like(self.pending)
        self.succeeded = torch.zeros_like(self.pending)
        self.failed = torch.zeros_like(self.pending)
        self.was_airborne = torch.zeros_like(self.pending)
        self.first_flight_ended = torch.zeros_like(self.pending)
        self.liftoff_tucked = torch.zeros_like(self.pending)
        self.tucked_in_first_flight = torch.zeros_like(self.pending)
        self.just_succeeded = torch.zeros_like(self.pending)
        self.just_missed = torch.zeros_like(self.pending)
        self.previous_contact = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self.airborne = torch.zeros_like(self.pending)
        self.time = torch.zeros(count, device=device)
        self.ready_time = torch.zeros_like(self.time)
        self.landing_time = torch.zeros_like(self.time)
        self.peak_height = torch.zeros_like(self.time)
        self.airborne_peak_height = torch.zeros_like(self.time)
        self.low_height_time = torch.zeros_like(self.time)
        self.airborne_duration = torch.zeros_like(self.time)
        self.first_flight_duration = torch.zeros_like(self.time)
        self.takeoff_contact_duration = torch.zeros_like(self.time)
        self.previous_leg_length = torch.zeros(count, 2, device=device)
        self.leg_extension_speed = torch.zeros_like(self.time)
        self.previous_leg_length_valid = torch.zeros_like(self.pending)
        self.takeoff_height = torch.zeros_like(self.time)
        self.liftoff_velocity = torch.zeros_like(self.time)
        self.peak_upward_velocity = torch.zeros_like(self.time)
        self.tuck_target_active = torch.zeros_like(self.pending)
        self.liftoff_bonus = torch.zeros_like(self.time)
        self.airborne_height_progress = torch.zeros_like(self.time)
        self.reward_step_s = 1.0
        self.target_root_height = torch.full_like(self.time, cfg.target_root_height_m)
        self.minimum_peak_height = torch.full_like(self.time, cfg.minimum_peak_height_m)
        self.external_target_active = torch.zeros_like(self.pending)
        self.target_wheel_center_height = torch.full_like(
            self.time, cfg.target_wheel_center_height_m
        )

    @property
    def active(self):
        return self.phase != self.IDLE

    @property
    def zero_command_active(self):
        """Selected zero-speed jump while waiting or executing."""
        return self.zero_command_selected & (self.pending | self.active)

    def reset_fraction_at(self, iteration: int) -> float:
        if not self.cfg.enabled or iteration < self.cfg.iteration_start:
            return 0.0
        fraction = self.cfg.reset_fraction
        for start, stage_fraction in self.cfg.reset_fraction_stages:
            if iteration < start:
                break
            fraction = stage_fraction
        return fraction

    def target_root_height_at(self, iteration: int) -> float:
        """Return the target for this run's local PPO iteration."""
        target = self.cfg.target_root_height_m
        for start, stage_target in self.cfg.target_root_height_stages:
            if iteration < start:
                break
            target = stage_target
        return target

    def target_wheel_center_height_at(self, iteration: int) -> float:
        """Return the wheel-center target for this run's local PPO iteration."""
        target = self.cfg.target_wheel_center_height_m
        for start, stage_target in self.cfg.target_wheel_center_height_stages:
            if iteration < start:
                break
            target = stage_target
        return target

    def set_iteration(self, iteration: int):
        """Apply the height curriculum to every environment at iteration start."""
        target = self.target_root_height_at(iteration)
        normal = ~self.external_target_active
        self.target_root_height[normal] = target
        self.target_wheel_center_height[normal] = self.target_wheel_center_height_at(iteration)
        self.minimum_peak_height[normal] = self.cfg.minimum_peak_height_m

    def reset(self, ids: torch.Tensor, iteration: int, draw=None):
        for value in (self.pending, self.selected, self.zero_command_selected,
                      self.triggered, self.succeeded,
                      self.failed, self.was_airborne, self.airborne,
                      self.first_flight_ended, self.liftoff_tucked, self.tucked_in_first_flight,
                      self.just_succeeded, self.just_missed, self.tuck_target_active):
            value[ids] = False
        self.external_target_active[ids] = False
        self.previous_contact[ids] = False
        self.previous_leg_length[ids] = 0.0
        self.previous_leg_length_valid[ids] = False
        self.leg_extension_speed[ids] = 0.0
        self.phase[ids] = self.IDLE
        for value in (
            self.time, self.ready_time, self.landing_time, self.peak_height,
            self.low_height_time, self.airborne_duration, self.takeoff_contact_duration,
            self.takeoff_height, self.liftoff_velocity, self.first_flight_duration,
            self.airborne_peak_height, self.liftoff_bonus, self.airborne_height_progress,
            self.peak_upward_velocity,
        ):
            value[ids] = 0.0
        fraction = self.reset_fraction_at(iteration)
        if draw is None:
            draw = torch.rand(len(ids), device=self.phase.device)
        selection = draw < fraction
        self.selected[ids] = selection
        self.zero_command_selected[ids] = selection & (draw < self.cfg.zero_command_fraction)
        self.pending[ids] = self.selected[ids]
        self.target_root_height[ids] = self.target_root_height_at(iteration)
        self.minimum_peak_height[ids] = self.cfg.minimum_peak_height_m
        self.target_wheel_center_height[ids] = self.target_wheel_center_height_at(iteration)

    def activate_external(
        self,
        ids: torch.Tensor,
        root_height: torch.Tensor,
        *,
        target_root_height: torch.Tensor,
        target_wheel_center_height: torch.Tensor,
        minimum_peak_height: torch.Tensor,
    ) -> None:
        """Start an immediate jump requested by another course, such as stairs.

        The stair course owns the approach command and trigger distance. Once it
        raises the trigger, this method enters the same PUSH phase used by the
        ordinary jump curriculum, so all flight and landing rewards remain
        shared. ``zero_command_selected`` stays false to preserve the approach
        velocity during a moving stair jump.
        """
        if ids.numel() == 0:
            return
        self.selected[ids] = True
        self.external_target_active[ids] = True
        self.zero_command_selected[ids] = False
        self.pending[ids] = False
        self.triggered[ids] = True
        self.succeeded[ids] = False
        self.failed[ids] = False
        self.was_airborne[ids] = False
        self.first_flight_ended[ids] = False
        self.liftoff_tucked[ids] = False
        self.tucked_in_first_flight[ids] = False
        self.just_succeeded[ids] = False
        self.just_missed[ids] = False
        self.tuck_target_active[ids] = False
        self.phase[ids] = self.PUSH
        self.time[ids] = 0.0
        self.ready_time[ids] = 0.0
        self.landing_time[ids] = 0.0
        self.peak_height[ids] = root_height[ids]
        self.takeoff_height[ids] = root_height[ids]
        self.airborne_peak_height[ids] = 0.0 if self.cfg.landing_event_rewards else root_height[ids]
        self.low_height_time[ids] = 0.0
        self.airborne_duration[ids] = 0.0
        self.first_flight_duration[ids] = 0.0
        self.takeoff_contact_duration[ids] = 0.0
        self.liftoff_velocity[ids] = 0.0
        self.peak_upward_velocity[ids] = 0.0
        self.liftoff_bonus[ids] = 0.0
        self.airborne_height_progress[ids] = 0.0
        # V3 在双轮支撑时发令，首个无接触帧只记录起飞高度，下一帧确认离地。
        self.previous_contact[ids] = self.cfg.landing_event_rewards
        self.previous_leg_length_valid[ids] = False
        self.leg_extension_speed[ids] = 0.0
        self.target_root_height[ids] = target_root_height[ids]
        self.minimum_peak_height[ids] = minimum_peak_height[ids]
        self.target_wheel_center_height[ids] = target_wheel_center_height[ids]

    def update_tuck_target_at_velocity_peak(
        self,
        upward_velocity: torch.Tensor,
        *,
        minimum_peak_mps: float,
        decline_mps: float,
    ) -> torch.Tensor:
        """Latch the low-height command after upward speed peaks in flight."""
        upward_velocity = torch.clamp(upward_velocity, min=0.0)
        tracking = self.selected & ((self.phase == self.PUSH) | (self.phase == self.FLIGHT))
        self.peak_upward_velocity.copy_(torch.where(
            tracking,
            torch.maximum(self.peak_upward_velocity, upward_velocity),
            self.peak_upward_velocity,
        ))
        peak_passed = (
            self.selected
            & (self.phase == self.FLIGHT)
            & (self.peak_upward_velocity >= float(minimum_peak_mps))
            & (upward_velocity <= self.peak_upward_velocity - float(decline_mps))
        )
        self.tuck_target_active |= peak_passed
        return peak_passed

    def update(self, *, dt: float, contact_force, upright_cos,
               root_height, vz, tilt_rate, blocked, leg_length=None, landing_allowed=None,
               landing_rejected=None) -> dict[str, torch.Tensor]:
        """Once per environment step after physics, before rewards/observations.

        A selected jump waits for a short stable grounded pose, then begins the
        push phase immediately. ``blocked`` reserves other modes and terminal states.
        """
        qualify_flight = self.cfg.minimum_airborne_s > 0.0
        landing_events = qualify_flight or self.cfg.landing_event_rewards
        tuck_limit = self.cfg.airborne_tuck_max_leg_m
        if tuck_limit is not None and leg_length is None:
            raise ValueError("airborne tuck qualification needs both leg lengths")
        self.leg_extension_speed.zero_()
        if leg_length is not None and dt > 0.0:
            push_before_transition = self.phase == self.PUSH
            length_change = (leg_length - self.previous_leg_length).mean(dim=1) / dt
            self.leg_extension_speed = torch.where(
                push_before_transition & self.previous_leg_length_valid,
                length_change,
                self.leg_extension_speed,
            )
            self.previous_leg_length.copy_(leg_length)
            self.previous_leg_length_valid.fill_(True)
        current_contact = contact_force > self.cfg.contact_force_n
        clear_of_ground = ~current_contact.any(dim=1)
        # Filter contact for takeoff readiness and flight/landing transitions.
        contact = current_contact | self.previous_contact
        self.previous_contact.copy_(current_contact)
        both = contact.all(dim=1)
        no_contact = ~contact.any(dim=1)
        ready = current_contact.all(dim=1) & (upright_cos >= self.cfg.upright_cos_min)
        ready &= vz.abs() <= self.cfg.ready_max_abs_vz
        ready &= tilt_rate <= self.cfg.ready_max_tilt_rate
        ready &= ~blocked
        self.ready_time = torch.where(self.pending & ready, self.ready_time + dt, 0.0)
        self.peak_height = torch.where(
            self.pending, torch.maximum(self.peak_height, root_height), self.peak_height
        )
        start = self.pending & (self.ready_time + 1.0e-6 >= self.cfg.ready_duration_s)
        self.pending[start] = False
        self.triggered[start] = True
        self.phase[start] = self.PUSH
        self.time[start] = 0.0
        self.peak_height[start] = root_height[start]
        self.takeoff_height[start] = root_height[start]

        preparation_or_push = self.pending | (self.phase == self.PUSH)
        if self.cfg.hard_root_height_m is None:
            below_hard = torch.zeros_like(preparation_or_push)
        else:
            below_hard = preparation_or_push & (root_height < self.cfg.hard_root_height_m)
        self.low_height_time = torch.where(
            below_hard, self.low_height_time + dt, torch.zeros_like(self.low_height_time)
        )

        self.time += self.active.float() * dt
        self.peak_height = torch.where(self.active, torch.maximum(self.peak_height, root_height), self.peak_height)
        if landing_events:
            # Capture the first raw loss of support. The following sample
            # confirms it so that a one-step contact dropout earns no bonus.
            first_clear = (self.phase == self.PUSH) & clear_of_ground & ~no_contact & ~blocked
            self.takeoff_height = torch.where(first_clear, root_height, self.takeoff_height)
            self.liftoff_velocity = torch.where(first_clear, vz, self.liftoff_velocity)
        lift = (self.phase == self.PUSH) & no_contact & ~blocked
        self.phase[lift] = self.FLIGHT
        self.was_airborne |= lift
        landed = (self.phase == self.FLIGHT) & contact.any(dim=1)
        self.phase[landed] = self.LAND
        # 弹跳回到飞行状态。跳阶在第一段飞行后关闭空中塑形。
        self.phase[(self.phase == self.LAND) & no_contact] = self.FLIGHT
        self.airborne = self.active & no_contact
        self.airborne_duration += self.airborne.float() * dt
        if landing_events:
            self.first_flight_ended |= self.was_airborne & ~clear_of_ground
            first_flight = self.airborne & ~self.first_flight_ended & ~blocked
            self.first_flight_duration += (first_flight.float() + lift.float()) * dt
            if tuck_limit is not None:
                legs_tucked = (leg_length < tuck_limit).all(dim=1)
                self.liftoff_tucked = torch.where(first_clear, legs_tucked, self.liftoff_tucked)
                self.tucked_in_first_flight |= (first_flight & legs_tucked) | (lift & self.liftoff_tucked)
            peak_sample = torch.maximum(root_height, self.takeoff_height)
            next_peak = torch.where(
                first_flight, torch.maximum(self.airborne_peak_height, peak_sample), self.airborne_peak_height
            )
            # Pay for new height up to the target. The sum is independent of
            # how long the robot spends at that height or how often it bounces.
            height_band = 0.15
            height_floor = self.target_root_height - height_band
            old_score = ((self.airborne_peak_height - height_floor) / height_band).clamp(0.0, 1.0)
            new_score = ((next_peak - height_floor) / height_band).clamp(0.0, 1.0)
            self.airborne_height_progress = new_score - old_score
            self.airborne_peak_height = next_peak
            self.liftoff_bonus = (self.liftoff_velocity / 1.6).clamp(0.0, 1.0) * lift.float()
            self.reward_step_s = dt
        pushing_with_contact = (self.phase == self.PUSH) & contact.any(dim=1)
        self.takeoff_contact_duration += pushing_with_contact.float() * dt
        stable = (self.phase == self.LAND) & both & (
            upright_cos >= self.cfg.landing_upright_cos_min
        )
        if landing_events:
            stable &= current_contact.all(dim=1)
        stable &= (vz.abs() <= self.cfg.landing_max_abs_vz)
        stable &= tilt_rate <= self.cfg.landing_max_tilt_rate
        if landing_allowed is not None:
            # 已明确失败且稳定回到下层时按未达标结算，避免挂在 LAND 直到超时。
            stable &= (landing_allowed | landing_rejected
                       if landing_events and landing_rejected is not None else landing_allowed)
        self.landing_time = torch.where(stable, self.landing_time + dt, 0.0)
        tolerance = 1.e-6 if self.cfg.landing_event_rewards else 0.
        settled = self.active & self.was_airborne & (self.landing_time + tolerance >= self.cfg.landing_stable_s)
        hard_height_fail = self.low_height_time >= self.cfg.hard_root_height_duration_s
        fail = self.active & (
            blocked | (self.time >= self.cfg.total_timeout_s)
            | ((self.phase == self.PUSH) & (self.time >= self.cfg.takeoff_timeout_s))
        ) | hard_height_fail
        settled &= ~fail
        if qualify_flight:
            finish = settled & (self.airborne_peak_height >= self.minimum_peak_height)
            finish &= self.first_flight_duration + 1e-6 >= self.cfg.minimum_airborne_s
            finish &= self.airborne_peak_height - self.takeoff_height >= self.cfg.minimum_airborne_rise_m
            if tuck_limit is not None:
                finish &= self.tucked_in_first_flight
        else:
            peak = self.peak_height
            if self.cfg.landing_event_rewards:
                # 跳阶只承认第一次腾空的峰高，不能靠登顶后伸腿或二次弹跳补足。
                peak = torch.where(self.external_target_active, self.airborne_peak_height, peak)
            finish = settled & (peak >= self.minimum_peak_height)
        if landing_events:
            if landing_rejected is not None:
                finish &= ~landing_rejected
            self.just_succeeded = finish
            # A safe landing from an undersized jump misses the bonus and
            # returns to locomotion. Safety and timeout failures still end the episode.
            self.just_missed = settled & ~finish
            self.phase[settled | fail] = self.IDLE
        else:
            self.phase[finish | fail] = self.IDLE
        self.succeeded |= finish
        self.failed |= fail | self.just_missed
        self.airborne &= self.active
        return {"start": start, "finish": finish, "fail": fail}

    def reward_terms(self, *, contact_force, root_height, vz, leg_length,
                     wheel_bottom_clearance, wheel_center_height=None,
                     upright_cos=None, roll_error=None):
        """Unweighted rates; the existing environment applies weights and dt.

        Retains Fudan's reward targets/weights. Its unusual base_air_time
        accumulation is deliberately not copied; encourage uses upward speed.
        """
        shaping = self.active
        flight = self.airborne.float()
        preparation_or_push = (self.pending | (self.phase == self.PUSH)).float()
        up = vz.clamp(min=0.0)
        if self.cfg.landing_event_rewards:
            # 跳阶首次接触后进入稳定阶段，回弹不再获得上行、腾空和收腿奖励。
            stair = self.external_target_active
            shaping = self.active & ~(stair & self.first_flight_ended)
            flight = (self.airborne & shaping).float()
            up = torch.where(stair, 0.5 * up, up)
        contact = (contact_force > self.cfg.contact_force_n).any(dim=1)
        push_contact = ((self.phase == self.PUSH) & contact).float()
        if upright_cos is None:
            upright_cos = torch.ones_like(root_height)
        if roll_error is None:
            roll_error = torch.zeros_like(root_height)
        if wheel_center_height is None:
            wheel_center_height = wheel_bottom_clearance + 0.06
        upright_score = torch.clamp((upright_cos - 0.5) / 0.5, min=0.0, max=1.0)
        tuck_score = torch.exp(-4.0 * (leg_length - self.cfg.tucked_leg_m).abs().sum(dim=1))
        flight_tuck = flight * self.tuck_target_active.float()
        leg_length_difference = leg_length[:, 0] - leg_length[:, 1]
        terms = {
            "jump_flight": flight,
            "jump_encourage": 0.15 * up * shaping.float(),
            "jump_upward_velocity": up * flight,
            "jump_push_velocity": (
                torch.clamp(vz, min=0.0, max=self.cfg.push_velocity_saturation_mps)
                / self.cfg.push_velocity_saturation_mps
                * push_contact
            ),
            "jump_flight_height": torch.exp(-6.0 * (root_height - self.target_root_height).abs()) * flight,
            "jump_peak_height_error": (
                torch.relu(self.target_root_height - self.peak_height) * shaping.float()
            ),
            "jump_wheel_center_height_error": (
                torch.relu(
                    self.target_wheel_center_height[:, None] - wheel_center_height
                ).mean(dim=1)
                * (self.pending | shaping).float()
            ),
            "jump_leg_tuck": tuck_score * flight,
            "jump_flight_leg_length_error": (
                torch.abs(leg_length - self.cfg.flight_leg_target_m).mean(dim=1)
                / max(self.cfg.clearance_reward_sigma_m, 1.0e-6)
                * flight_tuck
            ),
            "jump_leg_extension_speed": self.leg_extension_speed.clamp(min=0.0, max=1.5) / 1.5
            * push_contact,
            "jump_leg_asymmetry": torch.square(leg_length_difference / 0.04).clamp(max=4.0)
            * push_contact,
            "jump_roll": torch.square(roll_error) * self.active.float(),
            "jump_takeoff_extend": torch.exp(-4.0 * (leg_length - self.cfg.extended_leg_m).abs().sum(dim=1)) * push_contact,
            # Penalize lingering on the wheels after the jump flag starts;
            # flight and post-touchdown landing stabilization are not charged.
            "jump_takeoff_contact": (
                push_contact
            ),
            "jump_leg_short": torch.sigmoid(
                (self.cfg.airborne_leg_max_m - leg_length.max(dim=1).values)
                / self.cfg.clearance_reward_sigma_m
            ) * flight,
            "jump_wheel_clearance": torch.sigmoid(
                (wheel_bottom_clearance - self.cfg.airborne_wheel_bottom_min_m)
                / self.cfg.clearance_reward_sigma_m
            ).mean(dim=1) * flight,
            "jump_low_body_height": (
                torch.relu(self.cfg.minimum_root_height_m - root_height)
                / self.cfg.clearance_reward_sigma_m
            ) * preparation_or_push,
            "jump_sequence_time": self.time * self.active.float(),
            "jump_leg_short_safety": torch.relu(
                self.cfg.airborne_leg_max_m - leg_length.min(dim=1).values
            ) / self.cfg.clearance_reward_sigma_m * preparation_or_push,
            "jump_upright": upright_score * shaping.float(),
        }
        if self.cfg.minimum_airborne_s > 0.0:
            first_flight = (self.airborne & ~self.first_flight_ended).float()
            # The environment multiplies all terms by dt, including event bonuses.
            dt = self.reward_step_s
            terms.update({
                "jump_liftoff": self.liftoff_bonus / dt,
                "jump_flight_height": self.airborne_height_progress / dt,
                "jump_leg_tuck": tuck_score * first_flight,
                "jump_wheel_clearance": torch.sigmoid(
                    (wheel_bottom_clearance.amin(dim=1) - self.cfg.airborne_wheel_bottom_min_m)
                    / self.cfg.clearance_reward_sigma_m
                ) * first_flight,
                "jump_sequence_time": (self.active | self.just_succeeded | self.just_missed).float(),
            })
        if self.cfg.landing_event_rewards:
            # 最低轮心越过本级目标高度才算双轮获得足够净空。
            stair_clearance = torch.sigmoid(
                (wheel_center_height.amin(dim=1) - self.target_wheel_center_height)
                / self.cfg.clearance_reward_sigma_m
            )
            terms["jump_wheel_clearance"] = torch.where(
                stair, stair_clearance * flight, terms["jump_wheel_clearance"]
            )
        if self.cfg.minimum_airborne_s > 0.0 or self.cfg.landing_event_rewards:
            # 外部跳阶由地形任务单独结算稳定通过奖，避免与平地落地奖叠加。
            success = self.just_succeeded
            if self.cfg.landing_event_rewards:
                success = success & ~self.external_target_active
            terms["jump_successful_landing"] = success.float() / self.reward_step_s
            terms["jump_missed_landing"] = self.just_missed.float() / self.reward_step_s
        return terms
