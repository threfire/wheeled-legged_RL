"""Holepass-leg v2 hip actuator using measured PD and suspended-joint losses."""

import json
import math
from pathlib import Path

import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass


PARAM_PATH = Path(__file__).with_name("hip_identified_params.json")
HIP_PARAMS = json.loads(PARAM_PATH.read_text(encoding="utf-8"))
JOINT_PARAMS = HIP_PARAMS["joints"]


class IdentifiedHipActuator(IdealPDActuator):
    """PD command plus identified residual inertia and joint friction."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        rows = [JOINT_PARAMS[name] for name in self.joint_names]
        self.ms = cfg.step_ms
        self.fused = cfg.fused
        self.ranges = cfg.plant_ranges
        fields = dict(inertia="added_armature_kg_m2", viscous="viscous_friction_Nm_s_per_rad",
                      coulomb="coulomb_friction_Nm", delay_ms="delay_ms", tau="tau_ms")
        self.nominal = {k: self.computed_effort.new_tensor([row[field] for row in rows])
                        for k, field in fields.items()}
        self.plant = {k: v.expand_as(self.computed_effort).clone() for k, v in self.nominal.items()}
        for key, (lo, hi) in self.ranges.items():
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) or (key != "delay_ms" and lo <= 0):
                raise ValueError(f"无效的髋关节随机化范围 {key}")
        lo, hi = self.ranges.get("delay_ms", (0., 0.))
        if min(row["delay_ms"] for row in rows) + min(lo, 0.) < 0:
            raise ValueError("髋关节纯延迟不能为负")
        max_ms = max(row["delay_ms"] for row in rows) + max(0., hi)
        # 每个环境、每个髋的整数延迟可以不同。第 0 格为本拍指令，另留一格取前一拍。
        shape = self.computed_effort.shape
        self.history = self.computed_effort.new_zeros((*shape, math.floor(max_ms / self.ms) + 2))
        self.taps = self.computed_effort.new_empty((*shape, 2), dtype=torch.long)
        self.frac, self.ratio, self.first, self.second = (torch.empty_like(self.computed_effort) for _ in range(4))
        self._update_response(slice(None))
        self.end = torch.zeros_like(self.computed_effort)
        self.enabled = None
        self._wb_effort_transform = None

    def _update_response(self, ids):
        steps = self.plant["delay_ms"][ids] / self.ms
        whole = steps.floor().long()
        frac = steps - whole
        ratio = self.plant["tau"][ids] / self.ms
        self.taps[ids] = torch.stack((whole, whole + 1), dim=-1)
        self.frac[ids] = frac
        self.ratio[ids] = ratio
        self.first[ids] = -torch.expm1(-frac / ratio)
        self.second[ids] = -torch.expm1(-(1.0 - frac) / ratio)

    def randomize_plant(self, robot, env_ids):
        """每回合从各轴标称值独立抽样，PhysX 只改电机折算惯量。"""
        if not len(env_ids) or not self.ranges:
            return
        for key, bounds in self.ranges.items():
            base = self.nominal[key]
            sample = base.new_empty((len(env_ids), len(self.joint_names))).uniform_(*bounds)
            self.plant[key][env_ids] = base + sample if key == "delay_ms" else base * sample
        robot.write_joint_armature_to_sim(self.plant["inertia"][env_ids],
                                          joint_ids=self.joint_indices, env_ids=env_ids)
        self._update_response(env_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.history[ids] = 0.
        self.end[ids] = 0.

    def compute(self, control_action, joint_pos, joint_vel):
        result = super().compute(control_action, joint_pos, joint_vel)
        command = result.joint_efforts
        if self._wb_effort_transform is not None:
            # 父类返回的指令已限幅。用原始 PD 请求做增益扰动，再限幅并进入 H 模型。
            command = self._clip_effort(self._wb_effort_transform(self.computed_effort))
        if self.fused:
            from .holepass_fused import hip_step
            hip_step(self, command, joint_vel)
            result.joint_efforts = self.applied_effort
            return result
        if self.enabled is not None:
            mask = self.enabled[:, None]
            command = torch.where(mask, command, 0.)
            self.history = torch.where(mask.unsqueeze(-1), self.history, 0.)
            self.end = torch.where(mask, self.end, 0.)
        # 动作张量可能被仿真复用，队列保留本拍快照。
        self.history = torch.cat((command.unsqueeze(-1), self.history[..., :-1]), dim=-1)
        now, prev = self.history.gather(-1, self.taps).unbind(-1)
        start = self.end
        mid = start + self.first * (prev - start)
        self.end = mid + self.second * (now - mid)
        mean = now + self.frac * (prev - now) - self.ratio * (self.end - start)
        self.applied_effort = mean - self.plant["viscous"] * joint_vel - self.plant["coulomb"] * torch.sign(joint_vel)
        result.joint_efforts = self.applied_effort
        return result


@configclass
class IdentifiedHipActuatorCfg(IdealPDActuatorCfg):
    class_type: type = IdentifiedHipActuator
    step_ms: float = 4.
    fused: bool = False
    plant_ranges: dict = {}


def identified_hip_actuator(original):
    """Preserve the configured effort limits while loading test gains and inertia."""
    pd = HIP_PARAMS["pd"]
    armature = {
        name: row["added_armature_kg_m2"]
        for name, row in JOINT_PARAMS.items()
    }
    return IdentifiedHipActuatorCfg(
        joint_names_expr=original.joint_names_expr,
        stiffness=pd["kp_Nm_per_rad"],
        damping=pd["kd_Nm_s_per_rad"],
        effort_limit=original.effort_limit,
        velocity_limit=original.velocity_limit,
        armature=armature,
        friction=0.0,
    )
