"""Windows MuJoCo 轮端。两个策略后端共用同一套执行器。"""
import math
from pathlib import Path
import sys

import mujoco

# 只加载纯数值参数，Windows 端不需要安装 Isaac Lab。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/agent_world/agent_world/assets"))
try:
    from holepass_wheel_params import FIT, KT, TOTAL, PI
finally:
    sys.path.pop(0)


class WheelDrive:
    def __init__(self, model, names, legacy=False):
        self.legacy = legacy
        self.names = names
        self.reset()
        if legacy:
            return
        self.substeps = round(model.opt.timestep * 1000)
        if self.substeps not in (1, 2) or abs(model.opt.timestep - self.substeps * .001) > 1e-9:
            raise ValueError("轮端 PI 要求 1 或 2 ms 物理步")
        for name in names:
            joint = model.joint(name)
            dof = joint.dofadr[0]
            g, b, friction, _, _ = FIT[name]
            # 本车 CAD 最大主惯量轴与轮轴重合。
            extra = TOTAL[name] - max(model.body(joint.bodyid[0]).inertia)
            if extra <= 0:
                raise ValueError(name)
            model.dof_armature[dof] = extra
            model.dof_damping[dof] = b * TOTAL[name]
            model.dof_frictionloss[dof] = KT * friction / g
        mujoco.mj_setConst(model, mujoco.MjData(model))

    def reset(self):
        self.state = [(0., 0., 0., 0., 0., 0.) for _ in self.names]

    def torque(self, index, target, velocity):
        if self.legacy:
            return max(-5., min(5., .2 * (target - velocity)))
        name = self.names[index]
        g, b, friction, pole, delay = FIT[name]
        kp, ki = PI[name]
        r = max(-150., min(150., target)) * 30 / math.pi
        v = velocity * 30 / math.pi
        hold = (b * r + friction * max(-1., min(1., r / 5))) / g
        z, h0, h1, h2, h3, filtered = self.state[index]
        total = 0.
        for _ in range(self.substeps):
            if r == 0:
                z = 0.
            error = r - v
            u = hold + kp * error + ki * z
            if r and not (abs(u) >= 20 and u * error > 0):
                z = max(-.45 / ki, min(.45 / ki, z + .001 * error))
            amps = math.copysign(min(16384, math.floor(abs(u) * 819.2 + .5)), u) / 819.2
            filtered = pole * filtered + (1 - pole) * (h2 + (delay - 3) * (h3 - h2))
            h3, h2, h1, h0 = h2, h1, h0, amps
            total += filtered
            # 仅预测下一毫秒反馈。实际阻力和地面接触由 MuJoCo 求解。
            acc = g * filtered - b * v
            v += .001 * (acc - max(-friction, min(friction, acc + 1000 * v)))
        self.state[index] = z, h0, h1, h2, h3, filtered
        return KT * total / self.substeps
