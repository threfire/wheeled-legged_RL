"""离线核对 V3 动力学并测量每个物理步的耗时。只用 PyTorch 和 Warp，无须启动 Isaac。"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/agent_world"))


class _PD:
    """只替代 Isaac Lab 的父类接口。轮 PI、髋 H、气弹簧均执行仓库原函数。"""

    def __init__(self, cfg, names, shape, device):
        self.joint_names = list(names)
        self.computed_effort = torch.zeros(shape, device=device)
        self.applied_effort = torch.zeros_like(self.computed_effort)
        self.effort_limit = torch.full_like(self.computed_effort, cfg.limit)

    def _clip_effort(self, effort):
        return torch.clamp(effort, -self.effort_limit, self.effort_limit)

    def compute(self, action, q, v):
        self.computed_effort = 120. * (action.joint_positions - q) + 2.5 * (action.joint_velocities - v)
        self.applied_effort = action.joint_efforts = self._clip_effort(self.computed_effort)
        return action


def _load():
    stubs = {
        "isaaclab.actuators": NS(IdealPDActuator=_PD, IdealPDActuatorCfg=object),
        "isaaclab.utils": NS(configclass=lambda cls: cls),
        "agent_world.assets.holepassleg_v2": NS(ASSET_DIR=None),
        "v2.mechanism_env_v2": NS(HolepassV2MechanismEnv=object),
    }
    with patch.dict(sys.modules, stubs):
        from agent_world.assets.holepass_wheel import FIT, WheelDrive
        from agent_world.assets.holepass_hip import JOINT_PARAMS, IdentifiedHipActuator
        path = ROOT / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v2/env.py"
        spec = importlib.util.spec_from_file_location("v2.env", path)
        env = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(env)
    return FIT, WheelDrive, JOINT_PARAMS, IdentifiedHipActuator, env.HolepassV2Env


FIT, WheelDrive, JOINT_PARAMS, Hip, Env = _load()


def _disturb(act):
    act._wb_effort_output_randomizer_installed = True
    act._wb_effort_noise_enabled = False
    act._wb_effort_output_scale = torch.empty_like(act.computed_effort).uniform_(.8, 1.1)
    act._wb_effort_output_bias = torch.empty_like(act.computed_effort).uniform_(-.2, .2)
    act._wb_effort_transform = lambda x: x * act._wb_effort_output_scale + act._wb_effort_output_bias


class Case:
    def __init__(self, n, device, fused, ms=4):
        self.w = WheelDrive(NS(step_ms=ms, limit=4.5, fused=fused, use_pi=True,
                               link_inertia=dict.fromkeys(FIT, 0.)), FIT, (n, 2), device)
        self.h = Hip(NS(step_ms=ms, limit=32., fused=fused, plant_ranges={"delay_ms": (-1., 2.)}),
                     JOINT_PARAMS, (n, 4), device)
        self.s = Env()
        self.s.cfg = NS(spring_settings=dict(fused=fused, mode="linear", spring_offset=.10, linear_length=.08,
                                            linear_down=450., linear_up=650., seal_velocity_mps=.01, damping=False))
        self.s._spring_idx = [7, 2]
        self.s.robot = NS(data=NS(), set_joint_effort_target=self._effort)
        self.s.spring_force = torch.zeros_like(self.w.integral)

    def _effort(self, force, joint_ids):
        self.effort = force

    def step(self, q, v, target, enabled):
        self.w.enabled = self.h.enabled = enabled
        self.w.compute(NS(joint_velocities=target[:, :2]), None, v[:, :2])
        self.h.compute(NS(joint_positions=target[:, 2:6], joint_velocities=target[:, 4:8]), q[:, 2:6], v[:, 2:6])
        self.s.robot.data.joint_pos, self.s.robot.data.joint_vel = q, v
        self.s._apply_spring()

    def outputs(self):
        return dict(command=self.w.command, integral=self.w.integral, delay=torch.stack(self.w.memory),
                    wheel_raw=self.w.computed_effort, wheel=self.w.applied_effort, history=self.h.history,
                    hip_end=self.h.end, hip=self.h.applied_effort, static=self.s.spring_force, spring=self.effort)


def _randomize(ref, opt, disturb=True):
    for a, b in ((ref.w, opt.w), (ref.h, opt.h)):
        if disturb:
            _disturb(a)
            _disturb(b)
            b._wb_effort_output_scale.copy_(a._wb_effort_output_scale)
            b._wb_effort_output_bias.copy_(a._wb_effort_output_bias)
    for key in ("inertia", "viscous", "loss", "effort_limit"):
        x = getattr(ref.w, key)
        x.mul_(torch.empty_like(x).uniform_(.85, 1.1))
        getattr(opt.w, key).copy_(x)
    for key, x in ref.h.plant.items():
        x.mul_(torch.empty_like(x).uniform_(.9, 1.1))
        opt.h.plant[key].copy_(x)
    for case in (ref, opt):
        case.h._update_response(slice(None))
    for key, low, high in (("spring_force_rand", -50., 50.), ("spring_seal_friction", 30., 50.),
                           ("spring_stretch_damping", 40., 60.), ("spring_contract_damping", 30., 70.)):
        data = torch.empty_like(ref.w.integral).uniform_(low, high)
        setattr(ref.s, key, data)
        setattr(opt.s, key, data)


def _inputs(n, device):
    q = torch.empty((n, 8), device=device).uniform_(-.05, .15)
    v = torch.randn_like(q) * 5.
    v[::5] = 0.
    v[::3, 7] *= .001
    target = torch.randn_like(q)
    target[::3, :2] *= 200.
    target[::7, :2] = 0.
    return q, v, target, torch.rand(n, device=device) > .2


def check(device):
    peaks = {}
    for ms in (1, 2, 4):
        ref, opt = [Case(97, device, fused, ms) for fused in (False, True)]
        _randomize(ref, opt, disturb=False)
        for step in range(12):
            if step == 5:
                _randomize(ref, opt)
                for case in (ref, opt):
                    case.s.cfg.spring_settings["damping"] = True
                    case.h.reset(slice(None, None, 3))
                    case.w.reset(slice(None, None, 3))
            values = _inputs(97, device)
            if step == 0:
                values = (*values[:3], None)
            ref.step(*values)
            opt.step(*values)
            expected = ref.outputs()
            for name, actual in opt.outputs().items():
                diff = (actual - expected[name]).abs().amax()
                peaks[name] = torch.maximum(peaks.get(name, diff), diff)
    print(f"{device} 最大绝对误差", {k: f"{v.item():.3g}" for k, v in peaks.items()})
    for name, error in peaks.items():
        tol = 1.3e-4 if name in ("spring", "static") else 2.e-5
        assert error.item() <= tol, (name, error.item(), tol)


def bench(n, device, iters):
    ref, opt = [Case(n, device, fused) for fused in (False, True)]
    _randomize(ref, opt)
    values = _inputs(n, device)
    elapsed = []
    for case in (ref, opt):
        for _ in range(5):
            case.step(*values)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            case.step(*values)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - start) * 1000 / iters)
    print(f"{n:5d} 环境，三条动力学路径每物理步 {elapsed[0]:.3f} → {elapsed[1]:.3f} ms，"
          f"加速 {elapsed[0]/elapsed[1]:.2f} 倍")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--iters", type=int, default=30, help="设为 0 仅做数值验证")
    args = parser.parse_args()
    torch.manual_seed(430)
    torch.set_num_threads(1)
    check("cpu")
    if args.device == "cuda":
        check("cuda")
    if args.iters > 0:
        for n in (2048, 4096, 8192):
            bench(n, args.device, args.iters)


if __name__ == "__main__":
    main()
