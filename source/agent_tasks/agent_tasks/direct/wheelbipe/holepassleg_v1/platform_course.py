"""Geometry and one-shot success tracking for a raised platform."""

from dataclasses import dataclass

import torch


@dataclass
class PlatformCourseCfg:
    iteration_start: int = 2500
    difficulty_increase_iteration: int = 3500
    iteration_end: int = 6000  # Exclusive.
    reset_fraction: float = 0.20
    initial_height_m: float = 0.15
    height_m: float = 0.20
    spawn_distance_range_m: tuple[float, float] = (1.50, 2.50)
    length_m: float = 1.5
    width_m: float = 1.8
    jump_distance_m: float = 0.60  # Reward shaping starts this far from the platform.
    jump_flag_distance_range_m: tuple[float, float] = (0.50, 0.70)
    jump_flag_fraction: float = 0.50
    jump_flag_duration_s: float = 4.0
    initial_approach_speed_range_mps: tuple[float, float] = (0.80, 1.80)
    approach_speed_range_mps: tuple[float, float] = (0.50, 2.00)
    stable_s: float = 0.20
    timeout_s: float = 6.0
    wheel_radius_m: float = 0.06

    def __post_init__(self):
        if not 0 <= self.iteration_start < self.iteration_end or not 0.0 <= self.reset_fraction <= 1.0:
            raise ValueError("Platform iteration window and reset fraction are out of range")
        if self.difficulty_increase_iteration < 0 or not 0.0 < self.initial_height_m <= self.height_m:
            raise ValueError("Platform difficulty iteration and heights are out of range")
        if not 0.0 <= self.jump_flag_fraction <= 1.0:
            raise ValueError("Platform jump flag fraction must be between zero and one")
        if self.jump_flag_duration_s <= 0.0:
            raise ValueError("Platform jump command duration must be positive")
        if min(self.height_m, self.length_m, self.width_m, self.wheel_radius_m) <= 0.0:
            raise ValueError("Platform dimensions and wheel radius must be positive")
        min_spawn, max_spawn = self.spawn_distance_range_m
        if not 0.0 < self.jump_distance_m < min_spawn <= max_spawn or not 0.0 < self.stable_s < self.timeout_s:
            raise ValueError("The platform must leave room for approaching and settling")
        for min_speed, max_speed in (self.initial_approach_speed_range_mps, self.approach_speed_range_mps):
            if not 0.0 < min_speed <= max_speed:
                raise ValueError("Platform approach speed ranges must be positive and ordered")
        min_distance, max_distance = self.jump_flag_distance_range_m
        if not 0.0 < min_distance <= max_distance < min_spawn:
            raise ValueError("Jump flag distance range must be ordered and between zero and the front edge")


class PlatformCourse:
    def __init__(self, count, device, cfg):
        self.cfg = cfg
        self.selected = torch.zeros(count, dtype=torch.bool, device=device)
        self.near_platform = torch.zeros_like(self.selected)
        self.send_jump_flag = torch.zeros_like(self.selected)
        self.succeeded = torch.zeros_like(self.selected)
        self.just_succeeded = torch.zeros_like(self.selected)
        self.stable_time = torch.zeros(count, device=device)
        self.jump_flag_time = torch.full_like(self.stable_time, -1.0)
        self.jump_flag_distance = torch.zeros_like(self.stable_time)
        self.front_x = torch.zeros_like(self.stable_time)
        self.height = torch.full_like(self.stable_time, cfg.height_m)
        self.approach_speed = torch.zeros_like(self.stable_time)

    @property
    def jump_flag_active(self):
        return (self.jump_flag_time >= 0.0) & (self.jump_flag_time < self.cfg.jump_flag_duration_s)

    def reset(self, ids, iteration, draw=None, jump_fraction=0.0):
        self.selected[ids] = False
        self.send_jump_flag[ids] = False
        self.near_platform[ids] = False
        self.jump_flag_time[ids] = -1.0
        self.succeeded[ids] = False
        self.just_succeeded[ids] = False
        self.stable_time[ids] = 0.0
        if self.cfg.iteration_start <= iteration < self.cfg.iteration_end:
            if draw is None:
                draw = torch.rand_like(self.stable_time[ids])
            selected = (draw >= jump_fraction) & (draw < jump_fraction + self.cfg.reset_fraction)
            flag_boundary = jump_fraction + self.cfg.reset_fraction * self.cfg.jump_flag_fraction
            self.selected[ids] = selected
            self.send_jump_flag[ids] = selected & (draw < flag_boundary)
            self.jump_flag_distance[ids] = torch.empty_like(draw).uniform_(*self.cfg.jump_flag_distance_range_m)
            self.front_x[ids] = torch.empty_like(draw).uniform_(*self.cfg.spawn_distance_range_m)
            if iteration < self.cfg.difficulty_increase_iteration:
                self.height[ids] = self.cfg.initial_height_m
                speed_range = self.cfg.initial_approach_speed_range_mps
            else:
                self.height[ids] = self.cfg.height_m
                speed_range = self.cfg.approach_speed_range_mps
            self.approach_speed[ids] = torch.empty_like(draw).uniform_(*speed_range)

    def wheels_on_top(self, wheels, vertical_force):
        cfg = self.cfg
        margin = cfg.wheel_radius_m + 0.015
        x, y, z = wheels.unbind(dim=-1)
        front_x = self.front_x[:, None]
        inside = (x >= front_x + margin) & (x <= front_x + cfg.length_m - margin)
        inside &= y.abs() <= cfg.width_m / 2.0 - margin
        at_top = (z - cfg.wheel_radius_m - self.height[:, None]).abs() <= 0.035
        return inside & at_top & (vertical_force > 5.0)

    def update(self, *, dt, time, root, wheels, vertical_force, upright, vz, tilt_rate, blocked):
        cfg = self.cfg
        expired = time >= cfg.timeout_s
        active = self.selected & ~self.succeeded & ~blocked & ~expired
        near_edge = root[:, 0] >= self.front_x - cfg.jump_distance_m
        self.near_platform |= active & near_edge
        reached_flag_distance = root[:, 0] >= self.front_x - self.jump_flag_distance
        start_flag = active & reached_flag_distance & self.send_jump_flag & (self.jump_flag_time < 0.0)
        self.jump_flag_time += self.jump_flag_active.float() * dt
        self.jump_flag_time[start_flag] = 0.0
        on_top = self.wheels_on_top(wheels, vertical_force).all(dim=1)
        stable = active & on_top & (upright >= 0.94) & (vz.abs() <= 0.25) & (tilt_rate <= 1.0)
        self.stable_time = torch.where(stable, self.stable_time + dt, 0.0)
        self.just_succeeded = stable & (self.stable_time + 1e-6 >= cfg.stable_s)
        self.succeeded |= self.just_succeeded
        self.near_platform &= active & ~self.succeeded
        return self.selected & ~self.succeeded & expired
