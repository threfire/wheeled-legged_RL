"""V3 按完整回合反馈分配并行环境，记录各档通过率和球场、四象限的通过事件。"""
import torch


BASE, TURN, PELLETS, SPLIT, STAIR_ROLL, STAIR_RETRACT, STAIR_JUMP, STAIR_DOWN, ROLLING = range(9)
NAMES = ("base", "turn", "pellets", "split", "stair_roll", "stair_retract", "stair_jump", "stair_down", "rolling")
SPECIALTIES = len(NAMES) - 1


class AdaptiveCourse:
    def __init__(self, count, device, cfg, generator):
        self.cfg = cfg
        self.next_update = cfg["interval"]
        self.base = cfg["base_share"]
        self.share = torch.full((SPECIALTIES,), (1 - self.base) / SPECIALTIES, device=device)
        self.recent = torch.full_like(self.share, 0.5)
        self.history = self.recent.clone()
        self.totals = torch.zeros(len(NAMES), 6, device=device)
        self.rows = getattr(generator, "num_rows", 5)
        self.by_level = torch.zeros(len(NAMES) * self.rows, 2, device=device)
        self.steps = torch.zeros(count, device=device)
        self.error = torch.zeros_like(self.steps)
        self.reached = torch.zeros(count, dtype=torch.bool, device=device)
        self.exposed = torch.zeros_like(self.reached)
        self.rolling_displaced = torch.zeros_like(self.reached)
        self.stable_time = torch.zeros_like(self.steps)
        self.stable_start = torch.zeros_like(self.steps)
        self.pass_rate = torch.zeros_like(self.steps)
        # 每个并行环境固定一个随机分位点，按目标比例切分。短回合不会挤占长回合的份额。
        self.rank = (torch.randperm(count, device=device) + 0.5) / count
        self.group = torch.zeros(count, dtype=torch.long, device=device)
        self.logs = {}
        keys = ("plane_for_rm_rot", "pellet_17mm", "split_level", *NAMES[STAIR_ROLL:ROLLING], "rolling_17mm")
        tiles = generator.sub_terrains
        if tuple(tiles) != keys or not generator.curriculum:
            raise ValueError("自适应课程地形顺序应为平地、固定球、四象限、滚爬、收腿、跳阶、下阶、滚动球")
        self.pellet_height = getattr(tiles["pellet_17mm"], "diameter_m", .017)
        self.split_approach = getattr(tiles["split_level"], "approach_m", .75)
        self.split_range = getattr(tiles["split_level"], "height_range_m", (.02, .08))
        columns = [round(tiles[k].proportion * generator.num_cols) for k in keys]
        if min(columns) <= 0 or sum(columns) != generator.num_cols:
            raise ValueError("自适应课程地形列数无效")
        # 基础与转弯共享平地，其余每个专项对应一个独立列区间。
        self.starts = torch.tensor([0] + [sum(columns[:i]) for i in range(len(columns))], device=device)
        self.widths = torch.tensor([columns[0], *columns], device=device)

    def observe(self, command, velocity, yaw_rate, gravity_y, xy, wheel_y, *,
                wheels=None, forces=None, upright=None, vz=None, tilt_rate=None, blocked=None, dt=None):
        """在重置前用本步实际执行的指令评分，所有误差归一化至 [0, 1]。"""
        speed_err = ((velocity - command[:, 0]).abs() / command[:, 0].abs().clamp_min(1.)).clamp_max(1.)
        yaw_err = ((yaw_rate - command[:, 2]).abs() / command[:, 2].abs().clamp_min(1.)).clamp_max(1.)
        roll_err = (gravity_y.abs() / 0.30).clamp_max(1.)
        error = 0.30 * speed_err + torch.where(self.group == TURN, 0.30 * yaw_err, 0.15 * roll_err)
        self.error += torch.nan_to_num(error, nan=0.60)
        self.steps += 1
        self.pass_rate.zero_()
        if wheels is None:
            # 仅跟踪误差的离线调用没有轮地接触证据，不能凭行驶距离计为通过。
            return

        fixed, split, rolling = self.group == PELLETS, self.group == SPLIT, self.group == ROLLING
        supported = forces[..., 2] > 5.
        bottom = wheels[..., 2] - .060
        # 静态网格没有单球接触 ID。无障碍区外，受力轮离开平面并抬高到球面是接触代理量。
        loaded_bump = supported & (bottom > .004) & (bottom < self.pellet_height + .006)
        outside_start = wheels[..., :2].square().sum(2) >= .55 ** 2
        self.exposed |= fixed & (loaded_bump & outside_start).any(1)

        # 地形在第一、第三象限抬高，左右轮的先后顺序与机器人朝向无关。
        x = wheels[..., 0]
        beyond = (x > self.split_approach + .06).all(1) | (x < -self.split_approach - .06).all(1)
        straddle = (wheel_y.amin(1) < -.02) & (wheel_y.amax(1) > .02)
        high = x * wheel_y > 0.
        low_z = (bottom * ~high).sum(1)
        dz = (bottom * high).sum(1) - low_z
        split_contact = (beyond & straddle & supported.all(1) & (low_z.abs() <= .015)
                         & (dz >= self.split_range[0] - .008) & (dz <= self.split_range[1] + .008))
        self.exposed |= split & split_contact

        # 滚动球由弹丸池在轮迹附近首次扰动时标记。三项都要求实际续行，禁止停住刷奖励。
        travel = torch.where(fixed, torch.linalg.vector_norm(xy, dim=1), xy[:, 0].abs())
        moving = (command[:, 0] * velocity > 0.) & (velocity.abs() > .20) & (speed_err <= .35)
        stable = (self.exposed & ~self.reached & ~blocked & moving & (upright >= .94)
                  & (vz.abs() <= .30) & (tilt_rate <= 1.2) & supported.all(1)
                  & ((fixed | rolling) | (split & split_contact)))
        self.stable_start = torch.where(stable & (self.stable_time > 0.), self.stable_start, travel)
        self.stable_time = torch.where(stable, self.stable_time + dt, 0.)
        passed = (self.stable_time + 1.e-6 >= .20) & (travel - self.stable_start >= .05)
        self.pass_rate = passed.float() / dt
        self.reached |= passed

    def _update(self):
        counts, errors, failures, reached, exposure, displaced = self.totals[1:].unbind(dim=1)
        # 样本不足时保留整个统计窗口，避免把空桶当作已掌握的任务。
        ready = (counts >= self.cfg["min_episodes"]).all()
        mean = errors / counts.clamp_min(1.)
        self.recent = torch.where(ready, mean, self.recent)
        self.history = torch.where(ready, self.history.lerp(mean, self.cfg["ema_rate"]), self.history)

        def normalize(x):
            x = x.clamp_min(0.01)
            return x / x.sum()

        mix = 0.50 / SPECIALTIES + 0.40 * normalize(self.recent) + 0.10 * normalize(self.history)
        delta = (1 - self.base) * mix - self.share
        # 按统一比例缩放，既限制单次变化，也保持所有概率之和为 1。
        rate = (self.cfg["max_share_change"] / delta.abs().max().clamp_min(1.e-8)).clamp_max(1.)
        self.share = torch.where(ready, self.share + rate * delta, self.share)
        actual = torch.zeros(len(NAMES), device=self.group.device)
        actual.scatter_add_(0, self.group, torch.ones_like(self.steps))
        actual /= self.group.numel()
        self.logs = {"Adaptive/updated": ready.float(), "Adaptive/actual_base": actual[BASE]}
        self.logs["Adaptive/rolling_displaced"] = displaced[ROLLING - 1] / counts[ROLLING - 1].clamp_min(1.)
        samples, hits = self.by_level.view(len(NAMES), self.rows, 2).unbind(2)
        success = hits / samples.clamp_min(1.)
        for i, name in enumerate(NAMES[1:]):
            if i + 1 in (PELLETS, SPLIT, ROLLING):
                self.logs[f"Adaptive/exposed_{name}"] = exposure[i] / counts[i].clamp_min(1.)
            if i + 1 >= PELLETS:
                self.logs[f"Adaptive/success_{name}"] = reached[i] / counts[i].clamp_min(1.)
                for row in range(self.rows):
                    self.logs[f"Adaptive/episodes_{name}_L{row}"] = samples[i + 1, row].clone()
                    self.logs[f"Adaptive/success_{name}_L{row}"] = success[i + 1, row]
            self.logs.update({
                f"Adaptive/target_{name}": self.share[i],
                f"Adaptive/actual_{name}": actual[i + 1],
                f"Adaptive/difficulty_{name}": self.recent[i],
                f"Adaptive/termination_{name}": failures[i] / counts[i].clamp_min(1.),
                f"Adaptive/episodes_{name}": counts[i].clone(),
            })
        self.totals *= (~ready).float()
        self.by_level *= (~ready).float()

    def reset(self, ids, terminated, timed_out, iteration, levels=None):
        # 先按旧分组计分，再给新回合分配地块。初始化、人工复位不计，地块超时不算摔倒。
        old = self.group[ids]
        done = (self.steps[ids] > 0) & (terminated | timed_out)
        stair = (old >= STAIR_ROLL) & (old <= STAIR_DOWN)
        reached = self.reached[ids] & ~terminated
        missed = (old >= PELLETS) & ~reached
        tracking = self.error[ids] / self.steps[ids].clamp_min(1.)
        # 台阶组按速度 20%、横滚 10%、未完成 30%、异常终止 40% 评估。
        difficulty = 0.40 * terminated + torch.where(
            stair, tracking * (2 / 3) + 0.30 * missed, tracking + 0.15 * missed
        )
        values = torch.stack((done.float(), difficulty.clamp_max(1.) * done, (terminated & done).float(),
                              (reached & done).float(), (self.exposed[ids] & done).float(),
                              (self.rolling_displaced[ids] & done).float()), dim=1)
        self.totals.index_add_(0, old, values)
        if levels is not None:
            # 必须在地形重采样之前传入本批结束回合的实际行号。
            self.by_level.index_add_(0, old * self.rows + levels.long(), values[:, [0, 3]])
        self.steps[ids] = 0
        self.error[ids] = 0
        self.reached[ids] = False
        self.exposed[ids] = False
        self.rolling_displaced[ids] = False
        self.stable_time[ids] = 0.
        self.stable_start[ids] = 0.
        self.pass_rate[ids] = 0.
        if iteration >= self.next_update:
            self._update()
            self.next_update = iteration + self.cfg["interval"]

        boundaries = self.base + torch.cat((self.share.new_zeros(1), self.share.cumsum(0)[:-1]))
        group = torch.bucketize(self.rank[ids], boundaries, right=True)
        self.group[ids] = group
        offset = torch.rand(len(ids), device=ids.device) * self.widths[group]
        return self.starts[group] + offset.long()
