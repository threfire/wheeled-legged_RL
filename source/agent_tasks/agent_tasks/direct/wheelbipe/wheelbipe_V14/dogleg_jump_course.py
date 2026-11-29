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
    trigger_delay_s: tuple[float, float] = (2.0, 4.0)
    ready_duration_s: float = 0.20
    upright_cos_min: float = 0.94
    contact_force_n: float = 5.0
    ready_max_abs_vz: float = 0.15
    ready_max_tilt_rate: float = 1.0
    takeoff_timeout_s: float = 1.5
    total_timeout_s: float = 4.0
    landing_stable_s: float = 0.30
    landing_max_abs_vz: float = 0.25
    # Root reference point above local ground; NOT a 0.65 m rise from takeoff.
    target_root_height_m: float = 0.65
    extended_leg_m: float = 0.31
    tucked_leg_m: float = 0.16
    reward_weights: dict[str, float] = field(default_factory=lambda: {
        "jump_flight": 0.15,
        "jump_encourage": 1.0,
        "jump_upward_velocity": 6.0,
        "jump_flight_height": 6.0,
        "jump_leg_tuck": 1.7,
        "jump_takeoff_extend": 0.5,
    })

    def __post_init__(self):
        if not 0.0 <= self.reset_fraction <= 1.0:
            raise ValueError("reset_fraction must be in [0, 1]")
        if not 0.0 <= self.trigger_delay_s[0] <= self.trigger_delay_s[1]:
            raise ValueError("trigger_delay_s must be nonnegative and ordered")
        if self.takeoff_timeout_s <= 0 or self.total_timeout_s <= self.takeoff_timeout_s:
            raise ValueError("total_timeout_s must exceed a positive takeoff_timeout_s")
        if min(self.ready_duration_s, self.landing_stable_s, self.contact_force_n) <= 0:
            raise ValueError("contact threshold and stability durations must be positive")
        if not 0.0 < self.upright_cos_min <= 1.0:
            raise ValueError("upright_cos_min must be in (0, 1]")


class JumpCourse:
    IDLE, PUSH, FLIGHT, LAND = range(4)

    def __init__(self, count: int, device, cfg: JumpCourseCfg):
        self.cfg = cfg
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.pending = torch.zeros(count, dtype=torch.bool, device=device)
        self.selected = torch.zeros_like(self.pending)
        self.triggered = torch.zeros_like(self.pending)
        self.succeeded = torch.zeros_like(self.pending)
        self.failed = torch.zeros_like(self.pending)
        self.was_airborne = torch.zeros_like(self.pending)
        self.previous_contact = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self.airborne = torch.zeros_like(self.pending)
        self.time = torch.zeros(count, device=device)
        self.delay = torch.zeros_like(self.time)
        self.ready_time = torch.zeros_like(self.time)
        self.landing_time = torch.zeros_like(self.time)
        self.peak_height = torch.zeros_like(self.time)

    @property
    def active(self):
        return self.phase != self.IDLE

    def reset(self, ids: torch.Tensor, iteration: int):
        for value in (self.pending, self.selected, self.triggered, self.succeeded,
                      self.failed, self.was_airborne, self.airborne):
            value[ids] = False
        self.previous_contact[ids] = False
        self.phase[ids] = self.IDLE
        for value in (self.time, self.ready_time, self.landing_time, self.peak_height):
            value[ids] = 0.0
        allowed = self.cfg.enabled and iteration >= self.cfg.iteration_start
        selection = torch.rand(len(ids), device=self.phase.device) < self.cfg.reset_fraction
        self.selected[ids] = selection & allowed
        self.pending[ids] = self.selected[ids]
        low, high = self.cfg.trigger_delay_s
        self.delay[ids] = torch.empty(len(ids), device=self.phase.device).uniform_(low, high)

    def update(self, *, dt: float, episode_time, contact_force, upright_cos,
               root_height, vz, tilt_rate, blocked) -> dict[str, torch.Tensor]:
        """Once per environment step after physics, before rewards/observations.

        ``blocked`` denotes recovery/another special task or a terminal state.
        An interrupted jump fails; it is never retriggered in the same episode.
        """
        current_contact = contact_force > self.cfg.contact_force_n
        # Same OR-with-previous-frame contact filter used by Fudan.
        contact = current_contact | self.previous_contact
        self.previous_contact.copy_(current_contact)
        both = contact.all(dim=1)
        no_contact = ~contact.any(dim=1)
        upright = upright_cos >= self.cfg.upright_cos_min
        ready = both & upright & (vz.abs() <= self.cfg.ready_max_abs_vz)
        ready &= tilt_rate <= self.cfg.ready_max_tilt_rate
        ready &= ~blocked & (episode_time >= self.delay)
        self.ready_time = torch.where(self.pending & ready, self.ready_time + dt, 0.0)
        start = self.pending & (self.ready_time >= self.cfg.ready_duration_s)
        self.pending[start] = False
        self.triggered[start] = True
        self.phase[start] = self.PUSH
        self.time[start] = 0.0
        self.peak_height[start] = root_height[start]

        self.time += self.active.float() * dt
        self.peak_height = torch.where(self.active, torch.maximum(self.peak_height, root_height), self.peak_height)
        lift = (self.phase == self.PUSH) & no_contact & ~blocked
        self.phase[lift] = self.FLIGHT
        self.was_airborne |= lift
        landed = (self.phase == self.FLIGHT) & contact.any(dim=1)
        self.phase[landed] = self.LAND
        # A landing bounce must return to airborne shaping rather than stall.
        self.phase[(self.phase == self.LAND) & no_contact] = self.FLIGHT
        self.airborne = self.active & no_contact
        stable = (self.phase == self.LAND) & both & upright
        stable &= (vz.abs() <= self.cfg.landing_max_abs_vz)
        stable &= tilt_rate <= self.cfg.ready_max_tilt_rate
        self.landing_time = torch.where(stable, self.landing_time + dt, 0.0)
        finish = self.active & self.was_airborne & (self.landing_time >= self.cfg.landing_stable_s)
        fail = self.active & (
            blocked | (self.time >= self.cfg.total_timeout_s)
            | ((self.phase == self.PUSH) & (self.time >= self.cfg.takeoff_timeout_s))
        )
        finish &= ~fail
        self.succeeded |= finish
        self.failed |= fail
        self.phase[finish | fail] = self.IDLE
        self.airborne &= self.active
        return {"start": start, "finish": finish, "fail": fail}

    def reward_terms(self, *, contact_force, root_height, vz, leg_length):
        """Unweighted rates; the existing environment applies weights and dt.

        Retains Fudan's reward targets/weights. Its unusual base_air_time
        accumulation is deliberately not copied; encourage uses upward speed.
        """
        flight = self.airborne.float()
        up = vz.clamp(min=0.0)
        push = ((self.phase == self.PUSH) & (contact_force > self.cfg.contact_force_n).any(dim=1)
                & (vz > 0.15)).float()
        return {
            "jump_flight": flight,
            "jump_encourage": 0.15 * up * self.active.float(),
            "jump_upward_velocity": up * flight,
            "jump_flight_height": torch.exp(-6.0 * (root_height - self.cfg.target_root_height_m).abs()) * flight,
            "jump_leg_tuck": torch.exp(-4.0 * (leg_length - self.cfg.tucked_leg_m).abs().sum(dim=1)) * flight,
            "jump_takeoff_extend": torch.exp(-4.0 * (leg_length - self.cfg.extended_leg_m).abs().sum(dim=1)) * push,
        }
