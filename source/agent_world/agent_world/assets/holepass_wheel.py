"""holepassleg_v2 轮端模型，支持原速度比例环和台架整定的 PI。"""
import math
import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass

from .holepass_wheel_params import FIT, KT, TOTAL, PI


class WheelDrive(IdealPDActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.ms = cfg.step_ms
        if self.ms not in (1, 2, 4):
            raise ValueError("轮端物理步长仅支持 1、2、4 ms")
        params = self.computed_effort.new_tensor([FIT[n] for n in self.joint_names])
        g, b, friction, self.a, delay = params.T
        self.frac = delay - 3
        self.nominal_inertia = KT * 30 / (math.pi * g)
        self.nominal_viscous = b * self.nominal_inertia
        self.nominal_loss = KT * friction / g
        self.link_inertia = params.new_tensor([cfg.link_inertia[n] for n in self.joint_names])
        self.inertia = self.nominal_inertia.expand_as(self.computed_effort).clone()
        self.viscous = self.nominal_viscous.expand_as(self.computed_effort).clone()
        self.loss = self.nominal_loss.expand_as(self.computed_effort).clone()
        self.memory = [torch.zeros_like(self.computed_effort) for _ in range(5)]
        self.use_pi = cfg.use_pi
        self.fused = cfg.fused and self.use_pi
        self.enabled = None
        self._wb_effort_transform = None
        self.kp, self.ki = params.new_tensor([PI[n] for n in self.joint_names]).T
        self.integral = torch.zeros_like(self.computed_effort)
        self.command = torch.zeros_like(self.computed_effort)

    def reset(self, env_ids=None):
        for x in (*self.memory, self.integral, self.command):
            x[slice(None) if env_ids is None else env_ids] = 0.

    def randomize_plant(self, robot, env_ids, ranges):
        """左右轮独立抽样，预测器和 PhysX 使用同一总惯量，前馈始终使用标称值。"""
        def sample(nominal, key):
            return nominal * nominal.new_empty((len(env_ids), len(self.joint_names))).uniform_(*ranges[key])
        total = sample(self.nominal_inertia, "inertia")
        robot.write_joint_armature_to_sim(total - self.link_inertia, joint_ids=self.joint_indices, env_ids=env_ids)
        self.inertia[env_ids] = total
        self.viscous[env_ids] = sample(self.nominal_viscous, "viscous")
        self.loss[env_ids] = sample(self.nominal_loss, "coulomb")

    def pi_step(self, target, measured, hold, limit):
        """轮端 rpm 坐标。右轮已在仿真轴定义中统一方向，不再反号。"""
        error = target - measured
        z = torch.where(target == 0, 0., self.integral)
        request = hold + self.kp * error + self.ki * z
        counts = request * 819.2
        freeze = (counts.abs() >= limit) & (request * error > 0)
        bound = .45 / self.ki
        self.integral = torch.where(freeze | (target == 0), z,
                                    torch.clamp(z + .001 * error, -bound, bound))
        counts = torch.clamp(counts, -limit, limit)
        # 与 C roundf 一致，半整数远离零。
        amps = counts.sign() * torch.floor(counts.abs() + .5) / 819.2
        return request, amps

    def compute(self, control_action, joint_pos, joint_vel):
        if self.fused and (self._wb_effort_transform is None or (
            getattr(self, "_wb_effort_output_randomizer_installed", False) and not self._wb_effort_noise_enabled
        )):
            # 逐毫秒采样噪声或自定义扰动时仍走下面的参考路径，保持随机数消耗顺序。
            from .holepass_fused import wheel_step
            wheel_step(self, control_action.joint_velocities, joint_vel)
            control_action.joint_positions = control_action.joint_velocities = None
            control_action.joint_efforts = self.applied_effort
            return control_action
        if self.use_pi:
            result = control_action
            velocity_target = control_action.joint_velocities.clamp(-150., 150.)
            target = velocity_target * (30 / math.pi)
            hold = (self.nominal_viscous * velocity_target
                    + self.nominal_loss * (target / 5).clamp(-1, 1)) / KT
            limit = torch.round(self.effort_limit * (819.2 / KT))
            if self.enabled is not None:
                # 卸力独立于目标转速，保留轴承阻力，清掉残留驱动和积分。
                mask = self.enabled[:, None]
                target = torch.where(mask, target, 0.)
                hold = torch.where(mask, hold, 0.)
                limit = torch.where(mask, limit, 0.)
                self.memory = [torch.where(mask, x, 0.) for x in self.memory]
            requested = sent = 0.
        else:
            result = super().compute(control_action, joint_pos, joint_vel)
            cmd = result.joint_efforts
            self.command = cmd / KT
        h0, h1, h2, h3, z = self.memory
        # 每个物理步以真实关节速度校正，步内按空载动力学估计，接触力由物理引擎计算。
        v = joint_vel
        summed = 0.
        for _ in range(self.ms):
            if self.use_pi:
                req, amps = self.pi_step(target, v * (30 / math.pi), hold, limit)
                requested = requested + req
                sent = sent + amps
                cmd = amps * KT
            z = self.a * z + (1-self.a) * torch.lerp(h2, h3, self.frac)
            h3, h2, h1, h0 = h2, h1, h0, cmd
            # z 为滤波电流乘标称 Kt。只扰动电机力矩，保持前馈、电流历史和轴承阻力独立。
            motor_effort = z
            if self._wb_effort_transform is not None:
                motor_effort = self._wb_effort_transform(z)
                if self.use_pi and self.enabled is not None:
                    motor_effort = torch.where(mask, motor_effort, 0.)
            torque = motor_effort - self.viscous * v
            # 摩擦不能单独将静止轮反向加速。
            net = torque - torch.clamp(torque + self.inertia * 1000 * v, -self.loss, self.loss)
            summed = summed + net
            v = v + .001 * net / self.inertia
        self.memory = [h0, h1, h2, h3, z]
        if self.use_pi:
            self.computed_effort = requested * (KT / self.ms)
            if self.enabled is not None:
                self.computed_effort.masked_fill_(~mask, 0.)
            self.command = sent / self.ms
            result.joint_positions = result.joint_velocities = None
        self.applied_effort = result.joint_efforts = summed / self.ms
        return result


@configclass
class WheelDriveCfg(IdealPDActuatorCfg):
    class_type: type = WheelDrive
    step_ms: int = 4
    use_pi: bool = False
    fused: bool = False
    link_inertia: dict = {}


def fitted_wheels(original, model, step_ms, use_pi=False):
    """CAD 主惯量最大轴为轮轴，仅补足折算惯量差额。"""
    bodies = {b["name"]: b for b in model["bodies"]}
    extra = {k: TOTAL[k]-max(bodies[k.replace("_joint", "_link")]["inertia"]) for k in FIT}
    if min(extra.values()) <= 0:
        raise ValueError("轮端惯量与 CAD 不符")
    return WheelDriveCfg(joint_names_expr=original.joint_names_expr, stiffness=original.stiffness,
                         damping=original.damping, effort_limit=min(original.effort_limit, KT*20),
                         velocity_limit=original.velocity_limit, armature=extra,
                         friction=0., step_ms=step_ms, use_pi=use_pi,
                         link_inertia={k: TOTAL[k]-extra[k] for k in FIT})
