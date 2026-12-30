"""用地形真值评价四类台阶动作，仅供训练和统计，不向策略增加观测量。"""
import torch

from .adaptive_course import NAMES, STAIR_DOWN, STAIR_JUMP, STAIR_RETRACT, STAIR_ROLL


class StairTasks:
    def __init__(self, group, generator, dt):
        self.group, self.dt = group, dt
        if generator.num_rows != 5 or tuple(generator.difficulty_range) != (0., 1.):
            raise ValueError("直台阶评分要求地形使用五行和 [0, 1] 难度范围")
        # 与 symmetric_stairs 共享同一份几何参数，按地形行号而非当前解锁上限取值。
        self.table = torch.zeros(len(NAMES), 5, 4, device=group.device)
        for idx in range(STAIR_ROLL, STAIR_DOWN + 1):
            cfg = generator.sub_terrains[NAMES[idx]]
            lo, hi = cfg.height_range_m
            for row in range(5):
                rise = (lo + (hi - lo) * row / 4) * (-1 if cfg.descending else 1)
                self.table[idx, row] = self.table.new_tensor([cfg.approach_m, rise, cfg.step_count, cfg.tread_m])
        self.geometry = self.table.new_zeros(len(group), 4)
        self.direction = torch.ones_like(group, dtype=torch.float)
        self.prepared = torch.zeros_like(group, dtype=torch.bool)
        self.touched = torch.zeros_like(self.prepared)
        self.crossed = torch.zeros(len(group), 2, dtype=torch.bool, device=group.device)
        self.reference_length = torch.zeros_like(self.direction)
        self.contact_age = torch.zeros_like(self.direction)
        self.air_time = torch.zeros_like(self.direction)
        self.flown = torch.zeros_like(self.prepared)
        self.flight_failed = torch.zeros_like(self.prepared)
        self.previous_gap = torch.zeros_like(self.crossed, dtype=torch.float)
        self.previous_bottom = torch.zeros_like(self.previous_gap)
        self.treads = torch.zeros_like(group)
        self.stable_time = torch.zeros_like(self.direction)
        self.progress = torch.zeros_like(self.direction)
        self.lift = torch.zeros_like(self.direction)
        self.attempt_lifted = torch.zeros_like(self.prepared)
        self.over_lip = torch.zeros_like(self.prepared)
        self.extended = torch.zeros_like(self.prepared)
        self.clearance = torch.zeros_like(self.direction)
        self.previous_vz = torch.zeros_like(self.direction)
        self.down_time = torch.zeros_like(self.direction)
        self.down_impulse = torch.zeros_like(self.direction)
        self.down_air_time = torch.zeros_like(self.direction)
        self.bounced = torch.zeros_like(self.prepared)
        self.near = torch.zeros_like(self.prepared)
        self.landing_allowed = torch.ones_like(self.prepared)
        self.landing_rejected = torch.zeros_like(self.prepared)
        self.rates = {}

    def reset(self, ids, levels, heading):
        self.geometry[ids] = self.table[self.group[ids], levels.long()]
        self.direction[ids] = torch.where(heading.cos() >= 0, 1., -1.)
        for field in (self.prepared, self.touched, self.crossed, self.reference_length,
                      self.contact_age, self.air_time, self.flown, self.flight_failed, self.treads,
                      self.previous_gap, self.previous_bottom, self.attempt_lifted, self.over_lip, self.extended,
                      self.previous_vz, self.down_time, self.down_impulse, self.down_air_time, self.bounced,
                      self.stable_time, self.progress, self.lift, self.clearance, self.near):
            field[ids] = 0
        self.landing_allowed[ids] = True
        self.landing_rejected[ids] = False

    def _gain(self, previous, score):
        # 按新纪录计分。同一位置往复蹲起或顶在立面上不会重复获奖。
        delta = (score - previous).clamp_min(0.)
        previous.add_(delta)
        return delta / self.dt

    def measure(self, wheels, forces, lengths, root_z, jump_triggered, *, normal_impulse=None):
        """轮心坐标相对地块中心，接触力在世界系，二者按相同的车轮顺序传入。"""
        first, rise, count, tread = self.geometry.unbind(1)
        last = first + (count - 1) * tread
        target_z = rise * count
        roll = self.group == STAIR_ROLL
        retract = self.group == STAIR_RETRACT
        jump = self.group == STAIR_JUMP
        down = self.group == STAIR_DOWN
        stairs = (self.group >= STAIR_ROLL) & (self.group <= STAIR_DOWN)
        x = wheels[..., 0] * self.direction[:, None]
        bottom = wheels[..., 2] - .060
        supported = forces[..., 2] > 5.
        leading, trailing = x.amax(1), x.amin(1)
        self.gap = first - leading
        self.grounded = supported.all(1) & (bottom.abs().amax(1) < .025)
        self.prepared |= down & self.grounded & (self.gap > .10)
        self.near = stairs & (self.gap <= .55) & (trailing < last + .40)
        self.progress_rate = self._gain(
            self.progress, ((trailing - first + .55) / (last - first + .85)).clamp(0., 1.) * (stairs & ~retract)
        )

        # 连续滚爬必须逐级上踏面，跳过中间几级不能算滚爬成功。
        next_edge = first + self.treads * tread
        next_top = (self.treads + 1) * rise
        on_tread = ((x > next_edge[:, None] + .025) & (x < next_edge[:, None] + tread[:, None])
                    & ((bottom - next_top[:, None]).abs() < .012) & supported)
        self.new_tread = roll & (self.treads < count) & on_tread.all(1)
        self.treads += self.new_tread.long()

        # 收腿攀爬：先有高姿态接近，再检查立面附近是否存在逆行进方向的轮上反力。
        high = retract & self.grounded & (root_z >= .30) & (lengths.amin(1) >= .22)
        # 退回起步区后允许再试，已经获得的进度、越棱和恢复奖励不重发。
        retry = high & (self.gap > .15) & self.touched & ~self.over_lip
        self.touched &= ~retry
        self.attempt_lifted &= ~retry
        self.contact_age.masked_fill_(retry, 0.)
        approach = high & (self.gap > .08) & (self.gap <= .65) & ~self.touched
        self.approach_rate = self._gain(self.progress, ((.65 - self.gap) / .55).clamp(0., 1.) * approach)
        self.prepared |= approach
        self.reference_length = torch.where(approach, lengths.mean(1), self.reference_length)
        gap = first[:, None] - x
        # 轮半径为 60 mm。仅采纳轮面靠近立面时的反力，过滤远离立面的制动。
        face = ((gap - .060).abs() <= .012) & (bottom < rise[:, None] - .01)
        opposing = forces[..., 0] * self.direction[:, None] < -5.
        first_touch = retract & self.prepared & ~self.touched & (face & opposing).any(1)
        # 碰到立面前已收短的部分不能计为接触后的提轮动作。
        self.reference_length = torch.where(
            first_touch, torch.minimum(self.reference_length, lengths.mean(1)), self.reference_length
        )
        self.touched |= first_touch
        self.contact_age += self.touched.float() * self.dt
        shortening = self.reference_length - lengths.mean(1)
        height = rise.clamp_min(.02)
        lifted = torch.minimum(shortening / (.35 * height), bottom.amin(1) / (.75 * height))
        lifting = (self.touched & (self.contact_age <= .8) & (root_z >= .28)
                   & (self.gap < .15) & (trailing < first + .12))
        self.start_lift = lifting & (self.lift < .15) & (lifted >= .15)
        self.lift_rate = self._gain(self.lift, lifted.clamp(0., 1.) * lifting)
        self.attempt_lifted |= lifting & (lifted >= .999)
        self.new_lip = (retract & ~self.over_lip & self.attempt_lifted
                        & (trailing >= first) & (bottom.amin(1) >= rise - .005))
        self.over_lip |= self.new_lip

        # 跳阶必须在指令后双轮实际腾空，各自越过棱边并在上层获得支撑。
        no_contact = torch.linalg.vector_norm(forces, dim=2).amax(1) <= 5.
        # 与跳跃状态机共用 5 N 接触门槛。即使第一次小跳净高不足也不能拼接下一跳。
        airborne = jump & jump_triggered & no_contact & ~self.flight_failed
        self.air_time = torch.where(airborne, self.air_time + self.dt, 0.)
        flight = self.air_time + 1.e-6 >= .04
        self.flown |= flight
        # 在棱边两侧的连续空中采样间插值，落回下层、擦墙中断、越棱后倒退都不能拼接。
        fraction = (self.previous_gap / (self.previous_gap - gap).clamp_min(1.e-6)).clamp(0., 1.)
        edge_z = torch.lerp(self.previous_bottom, bottom, fraction)
        crossing = (self.previous_gap > 0.) & (gap <= 0.) & (edge_z >= rise[:, None] + .005)
        self.crossed |= crossing & flight[:, None]
        self.previous_gap.copy_(gap)
        self.previous_bottom.copy_(bottom)
        fell_back = (self.crossed & ((gap > 0.) | (bottom < rise[:, None] - .025))).any(1)
        self.flight_failed |= self.flown & ((~airborne & ~self.crossed.all(1)) | fell_back)
        self.crossed &= ~self.flight_failed[:, None]
        self.flown &= ~self.flight_failed
        clear = (bottom.amin(1) / (height + .04)).clamp(0., 1.)
        self.clearance_rate = self._gain(self.clearance, clear * flight * (self.gap.abs() <= .30)
                                         * ~self.flight_failed * (bottom.amin(1) > .015))
        on_target = (x >= last[:, None] + .075) & ((bottom - target_z[:, None]).abs() <= .018) & supported
        both = on_target.all(1)
        self.landing_allowed = ~jump | (self.crossed.all(1) & both)
        self.landing_rejected = jump & self.flight_failed & (self.grounded | both)
        recovered = self.over_lip & (root_z - target_z >= .30) & (lengths.mean(1) >= .22)
        self.new_extension = recovered & both & ~self.extended
        self.extended |= self.new_extension
        self.ready = stairs & both & (trailing >= last + .20) & (~roll | (self.treads == count))
        self.ready &= (~retract | recovered) & (~down | self.prepared) & self.landing_allowed

        # 首轮触地下层时开启短时冲量窗口，包含发生接触的那个控制周期。
        if normal_impulse is None:
            normal_impulse = forces[..., 2].clamp_min(0.) * self.dt
        lower_contact = ((x > first[:, None]) & ((bottom - target_z[:, None]).abs() <= .035)
                         & ((normal_impulse >= .1) | supported)).any(1)
        self.touchdown = down & self.prepared & lower_contact & (self.down_time == 0.)
        self.down_time += ((self.down_time > 0.) | self.touchdown).float() * self.dt
        window = (self.down_time > 0.) & (self.down_time <= .06 + 1.e-6)
        self.down_impulse += normal_impulse.sum(1) * window
        self.impact_end = window & (self.down_time + self.dt > .06 + 1.e-6)
        self.settling = (self.down_time > 0.) & (self.down_time <= .4 + 1.e-6)
        lifted_again = self.settling & no_contact & (bottom.amin(1) > target_z + .015)
        self.down_air_time = torch.where(lifted_again, self.down_air_time + self.dt, 0.)
        self.new_bounce = (self.down_air_time + 1.e-6 >= .04) & ~self.bounced
        self.bounced |= self.new_bounce

    def finish_step(self, *, speed, vz, upright, tilt_rate, jump_triggered, jump_landed, blocked, reached,
                    pitch_rate=None, target_speed=None, mass_kg=16.):
        """在已有跳跃状态机更新后调用。只向跳阶环境发一次训练用外部跳跃请求。"""
        jump = self.group == STAIR_JUMP
        forward = speed * self.direction
        trigger_distance = (.4 * forward + .10).clamp(.45, .70)
        trigger = (jump & ~jump_triggered & ~blocked & self.grounded & (upright >= .94)
                   & (forward > .35) & (self.gap <= trigger_distance) & (self.gap >= .18))
        stable = (self.ready & ~blocked & (upright >= .94) & (vz.abs() <= .30)
                  & (tilt_rate <= 1.2) & (forward > .15))
        self.stable_time = torch.where(stable, self.stable_time + self.dt, 0.)
        success = (self.stable_time + 1.e-6 >= .20) & (~jump | jump_landed) & ~reached
        valid = ~blocked & ~reached
        climb = (self.group == STAIR_ROLL) | (self.group == STAIR_RETRACT)
        down = self.group == STAIR_DOWN
        # 短时冲量按整车质量折算成速度变化量，扣除静载，再限制单次冲击惩罚。
        impact = (self.down_impulse / mass_kg - 9.81 * .06).clamp(0., 3.) / 3.
        arrival = ((-self.previous_vz - .5) / 2.).clamp(0., 1.)
        self.previous_vz.copy_(vz)
        pitch = tilt_rate if pitch_rate is None else pitch_rate.abs()
        recovery = forward - (1. if target_speed is None else target_speed)
        reached |= success
        self.near &= ~reached
        self.rates = {
            "stair_forward_progress": self.progress_rate * valid,
            "stair_tread": (self.new_tread & valid).float() / self.dt,
            "stair_high_approach": self.approach_rate * valid,
            "stair_lift_start": (self.start_lift & valid).float() / self.dt,
            "stair_wheel_lift": self.lift_rate * valid,
            "stair_over_lip": (self.new_lip & valid).float() / self.dt,
            "stair_reextend": (self.new_extension & valid).float() / self.dt,
            "stair_clearance": self.clearance_rate * valid,
            "stair_climb_finish": (success & climb).float() / self.dt,
            "stair_stable_finish": (success & ~climb).float() / self.dt,
            "down_arrival_speed": arrival.square() * self.touchdown / self.dt,
            "down_impulse": impact.square() * self.impact_end / self.dt,
            "down_pitch": (pitch / 3.).clamp_max(1.).square() * self.settling,
            "down_bounce": self.new_bounce.float() / self.dt,
            "down_resume": torch.exp(-(recovery / .35).square()) * (success & down) / self.dt,
        }
        return trigger

    def shape_rewards(self, terms, active_jump):
        # 只软化近阶时的跟踪与正则项。保留硬限位、接触及数值安全检查。
        for scale, names in (
            (.15, ("track_height_exp", "track_height_exp_soft", "track_height_exp_tight",
                   "track_height_square", "track_height_l1", "track_height_exp_both_wheels_contact")),
            (.35, ("flat_pitch_l1", "flat_pitch_tanh", "flat_orientation_y", "flat_orientation_y_v",
                   "flat_orientation_y_exp")),
            (.25, ("joint_torque",)),
            (.15, ("leg_joint_vel", "leg_joint_acc", "action_smoothness_leg", "action_smoothness_wheel")),
            (0., ("lin_vel_z",)),
        ):
            mask = self.near
            if "action_smoothness_leg" in names:
                mask = mask & ~active_jump  # V2 已对跳跃动作放宽平滑惩罚
            multiplier = torch.where(mask, scale, 1.)
            for name in names:
                if name in terms:
                    terms[name] = terms[name] * multiplier
        terms.update(self.rates)
        return terms
