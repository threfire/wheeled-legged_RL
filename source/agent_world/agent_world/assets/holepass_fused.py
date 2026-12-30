"""V3 的前向动力学。每个环境、每个关节一个线程，原地更新独立的延迟状态。"""
import math

import torch
import warp as wp

from .holepass_wheel_params import KT


# 不把相邻乘加合并成 FMA，尽量与分步执行的 PyTorch 在电流量化边界保持一致。
wp.init()
wp.set_module_options({"enable_backward": False, "fuse_fp": False})

Float1 = wp.array(dtype=wp.float32)
Float2 = wp.array2d(dtype=wp.float32)
Mask = wp.array(dtype=wp.bool)


def _launch(owner, kernel, reference, args):
    """复用已打包的参数。复位时参数张量原位修改，换张量时重新绑定对应指针。"""
    def wrap(arg):
        return wp.from_torch(arg, requires_grad=False) if isinstance(arg, torch.Tensor) else arg

    if not hasattr(owner, "_hp_launch"):
        owner._hp_launch = wp.launch(kernel, dim=tuple(reference.shape), inputs=[wrap(a) for a in args],
                                     device=wp.device_from_torch(reference.device), record_cmd=True)
    else:
        for index, (old, new) in enumerate(zip(owner._hp_args, args)):
            if old is not new:
                owner._hp_launch.set_param_at_index(index, wrap(new))
    owner._hp_args = args
    stream = wp.stream_from_torch(reference.device) if reference.is_cuda else None
    owner._hp_launch.launch(stream=stream)


_RPM = wp.constant(30.0 / math.pi)
_KT = wp.constant(KT)
_LIMIT = wp.constant(819.2 / KT)


@wp.kernel
def _wheel(
    velocity: Float2, target_velocity: Float2, enabled: Mask, ms: int,
    kp: Float1, ki: Float1, pole: Float1, fraction: Float1, nominal_b: Float1, nominal_loss: Float1,
    inertia: Float2, viscous: Float2, loss: Float2, limit_nm: Float2, scale: Float2, bias: Float2,
    delay0: Float2, delay1: Float2, delay2: Float2, delay3: Float2, filtered: Float2,
    integral: Float2, command: Float2, computed: Float2, applied: Float2,
):
    i, j = wp.tid()
    active = bool(True)
    if enabled:
        active = enabled[i]
    v = velocity[i, j]
    ref = wp.clamp(target_velocity[i, j], -150.0, 150.0)
    target = ref * _RPM
    hold = (nominal_b[j] * ref + nominal_loss[j] * wp.clamp(target / 5.0, -1.0, 1.0)) / _KT
    limit = wp.rint(limit_nm[i, j] * _LIMIT)
    h0 = delay0[i, j]
    h1 = delay1[i, j]
    h2 = delay2[i, j]
    h3 = delay3[i, j]
    z = filtered[i, j]
    if not active:
        target, hold, limit = 0.0, 0.0, 0.0
        h0, h1, h2, h3, z = 0.0, 0.0, 0.0, 0.0, 0.0
    acc = integral[i, j]
    bound = 0.45 / ki[j]
    weight = fraction[j]
    requested, sent, summed = float(0.0), float(0.0), float(0.0)
    for substep in range(ms):
        error = target - v * _RPM
        if target == 0.0:
            acc = 0.0
        req = hold + kp[j] * error + ki[j] * acc
        counts = req * 819.2
        freeze = wp.abs(counts) >= limit and req * error > 0.0
        if target != 0.0 and not freeze:
            acc = wp.clamp(acc + 0.001 * error, -bound, bound)
        counts = wp.clamp(counts, -limit, limit)
        # Isaac Sim 内置的 Warp 1.8 没有 copysign。半格向远离零方向取整。
        amps = wp.sign(counts) * wp.floor(wp.abs(counts) + 0.5) / 819.2
        requested = requested + req
        sent = sent + amps
        # torch.lerp 按更近的端点插值。延迟针对原始电机指令，增益只作用于滤波后的力矩。
        delayed = h2 + weight * (h3 - h2)
        if weight >= 0.5:
            delayed = h3 - (h3 - h2) * (1.0 - weight)
        z = pole[j] * z + (1.0 - pole[j]) * delayed
        # 显式保留旧值。Warp 动态循环结尾依次写回局部变量，不能直接并行赋值。
        h3 = float(h2)
        h2 = float(h1)
        h1 = float(h0)
        h0 = amps * _KT
        motor = z
        if scale:
            motor = z * scale[i, j] + bias[i, j]
        if not active:
            motor = 0.0
        torque = motor - viscous[i, j] * v
        net = torque - wp.clamp(torque + inertia[i, j] * 1000.0 * v, -loss[i, j], loss[i, j])
        summed = summed + net
        v = v + 0.001 * net / inertia[i, j]
    delay0[i, j] = h0
    delay1[i, j] = h1
    delay2[i, j] = h2
    delay3[i, j] = h3
    filtered[i, j] = z
    integral[i, j] = acc
    command[i, j] = sent / float(ms)
    computed[i, j] = requested * (_KT / float(ms)) if active else 0.0
    applied[i, j] = summed / float(ms)


def wheel_step(w, target, velocity):
    scale = bias = None
    if w._wb_effort_transform is not None:
        scale, bias = w._wb_effort_output_scale, w._wb_effort_output_bias
    _launch(w, _wheel, velocity, (
        velocity, target, w.enabled, w.ms, w.kp, w.ki, w.a, w.frac, w.nominal_viscous, w.nominal_loss,
        w.inertia, w.viscous, w.loss, w.effort_limit, scale, bias, *w.memory,
        w.integral, w.command, w.computed_effort, w.applied_effort,
    ))


@wp.kernel
def _hip(
    command: Float2, velocity: Float2, enabled: Mask, history: wp.array3d(dtype=float),
    taps: wp.array3d(dtype=wp.int64), first: Float2, second: Float2, fraction: Float2, ratio: Float2,
    viscous: Float2, coulomb: Float2, end: Float2, applied: Float2,
):
    i, j = wp.tid()
    active = bool(True)
    if enabled:
        active = enabled[i]
    mean = float(0.0)
    if active:
        for k in range(history.shape[2] - 1, 0, -1):
            history[i, j, k] = history[i, j, k - 1]
        history[i, j, 0] = command[i, j]
        now = history[i, j, int(taps[i, j, 0])]
        prev = history[i, j, int(taps[i, j, 1])]
        start = end[i, j]
        mid = start + first[i, j] * (prev - start)
        finish = mid + second[i, j] * (now - mid)
        end[i, j] = finish
        mean = now + fraction[i, j] * (prev - now) - ratio[i, j] * (finish - start)
    else:
        for k in range(history.shape[2]):
            history[i, j, k] = 0.0
        end[i, j] = 0.0
    v = velocity[i, j]
    sign = wp.sign(v) if v != 0.0 else 0.0
    applied[i, j] = mean - viscous[i, j] * v - coulomb[i, j] * sign


def hip_step(h, command, velocity):
    _launch(h, _hip, velocity, (
        command, velocity, h.enabled, h.history, h.taps, h.first, h.second, h.frac, h.ratio,
        h.plant["viscous"], h.plant["coulomb"], h.end, h.applied_effort,
    ))


@wp.kernel
def _spring(
    pos: Float2, velocity: Float2, left: int, right: int, offset: float, length: float,
    down: float, span: float, seal_speed: float, bias: Float2, seal: Float2,
    stretch: Float2, contract: Float2, static_force: Float2, effort: Float2,
):
    i, j = wp.tid()
    axis = left if j == 0 else right
    compression = wp.clamp(offset - pos[i, axis], 0.0, length)
    force = down + span * compression / length + bias[i, j]
    static_force[i, j] = force
    v = velocity[i, axis]
    force = force - seal[i, j] * wp.tanh(v / seal_speed)
    if stretch:
        # Warp 1.8 的条件表达式可能在合并分支时读取未选中分支的空地址。
        damping = wp.where(v >= 0.0, stretch[i, j], contract[i, j])
        force = force - damping * v
    effort[i, j] = force


def spring_step(env, settings):
    if not hasattr(env, "_hp_spring_effort"):
        env._hp_spring_effort = torch.empty_like(env.spring_force)
    stretch = contract = None
    if settings["damping"]:
        stretch, contract = env.spring_stretch_damping, env.spring_contract_damping
    _launch(env, _spring, env.spring_force, (
        env.robot.data.joint_pos, env.robot.data.joint_vel, *env._spring_idx,
        settings["spring_offset"], settings["linear_length"], settings["linear_down"],
        settings["linear_up"] - settings["linear_down"], settings["seal_velocity_mps"],
        env.spring_force_rand, env.spring_seal_friction, stretch, contract, env.spring_force, env._hp_spring_effort,
    ))
    return env._hp_spring_effort
