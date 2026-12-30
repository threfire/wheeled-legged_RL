"""V3 3000 实车接管。每次 step 对应 1 ms 仿真时间，推理周期 20 ms。"""
from pathlib import Path
import ctypes as ct

import numpy as np


MODES = ("OFFLINE", "IDLE", "PREPARE", "RL")  # 与 policy_rc.h 同序
SETTLE_MS = 250
BLEND_MS = 16
PERIOD_MS = 20


def reset_policy_history(policy):
    """单帧 DLL 无复位符号，History 的 C 与 ONNX 后端共用这个接口。"""
    reset = getattr(policy, "policy_reset", None)
    if reset is not None:
        reset()


def build_control(build_dll):
    root = Path(__file__).resolve().parent
    chassis = root.parent / "c/chassis"
    files = {"live_control.c": (root / "live_control.c").read_bytes()}
    for name in ("prepare_release.h", "hip_drive.h", "leg_position.h", "leg_position.c",
                 "wheel_pi.h", "wheel_predict.h", "wheel_drive.h", "policy_rc.h"):
        files[name] = (chassis / "algorithm" / name).read_bytes()
    # 仅用本机内存中的 RC_ctrl_t 与开关定义，不需要 STM32 外设声明。
    files["remote_control.h"] = (chassis / "application/remote_control.h").read_bytes()
    files["main.h"] = b"#define __packed\n"
    files["bsp_rc.h"] = b""
    lib = build_dll("live_control", files)
    ptr, integer = ct.c_void_p, ct.c_int
    lib.live_size.restype = ct.c_size_t
    lib.live_reset.argtypes = [ptr]
    lib.live_reset.restype = None
    lib.live_still.argtypes = [ptr, ptr]
    lib.live_command.argtypes = [ptr, integer, integer, integer, ptr]
    lib.live_command.restype = None
    lib.live_drive.argtypes = [ptr, integer, integer, ct.c_uint, integer, ptr, ptr, ptr]
    return lib


class LiveController:
    def __init__(self, lib, hips, wheels, springs, gyro_adr, site_id, policy, onnx, board_rc):
        self.lib = lib
        self.context = ct.create_string_buffer(lib.live_size())
        self.hips, self.wheels, self.springs = hips, wheels, springs
        self.gyro, self.site = gyro_adr, site_id
        self.policy, self.onnx, self.board_rc = policy, onnx, board_rc
        self.obs = np.zeros(35, np.float32)
        self.action = np.zeros(6, np.float32)
        self.pending = np.zeros(6, np.float32)
        self.fb = np.zeros(10, np.float32)
        self.out = np.zeros(16, np.float32)
        self.in_ptr, self.out_ptr = (x.ctypes.data_as(ct.POINTER(ct.c_float))
                                     for x in (self.obs, self.pending))
        self.reset()

    def reset(self):
        self.lib.live_reset(self.context)
        self.tick = self.due = self.settled = 0
        self.received = self.first = None
        self.mode = self.request = "IDLE"
        self.neutral = False
        self.hips.reset()
        for x in (self.obs, self.action, self.pending, self.out):
            x.fill(0)

    @property
    def hint(self):
        if self.request == "RL" and self.mode != "RL":
            return "上档已拒绝，回 PREPARE 收稳后再上拨"
        if self.mode == "PREPARE":
            if self.settled >= SETTLE_MS:
                return "READY  可以切入 RL"
            if not self.neutral:
                return "请让速度、转向和高度控制回中"
            return f"收稳 {self.settled:3d}/{SETTLE_MS} ms"
        if self.mode == "RL":
            return "六路过渡中" if self.tick - self.first <= BLEND_MS + 1 else "RL 已接管"
        return "先进入 PREPARE"

    def observe(self, data):
        obs = self.obs
        obs.fill(0)
        obs[4:7] = data.sensordata[self.gyro:self.gyro+3] * 0.5
        obs[7:10] = -data.site_xmat[self.site, 6:9]
        obs[10:14] = self.fb[:4]
        obs[16:22] = self.fb[4:] * 0.1
        obs[22:28] = self.action
        obs[28] = 1
        np.clip(obs, -100, 100, out=obs)
        if not np.isfinite(obs).all():
            raise RuntimeError("实车模式观测无效")

    def step(self, data, remote, usb=None, offline=False):
        for i, (q, d) in enumerate(self.hips.joints):
            self.fb[i], self.fb[i+4] = data.qpos[q], data.qvel[d]
        for i, (_, d) in enumerate(self.wheels):
            self.fb[8+i] = data.qvel[d]
        if not np.isfinite(self.fb).all():
            raise RuntimeError("实车模式电机反馈无效")
        previous = self.mode
        still = previous == "PREPARE" and self.lib.live_still(self.context, self.fb.ctypes.data)
        ready = bool(still and self.settled >= SETTLE_MS)
        # HIL 使用 ACT2 中的原始档位和回中标志。包间按上一帧状态保持。
        if self.board_rc:
            if self.tick == self.due:
                self.observe(data)
                usb.entry_active = previous == "RL"
                usb.entry_permit = usb.entry_active or ready
                self.pending[:] = usb.predict(self.obs)
                self.obs[:] = usb.last_observation
                self.request, self.neutral = usb.rc_mode, usb.rc_neutral
                remote.update(state=self.request, vx=float(self.obs[0]), wz=float(self.obs[2]),
                              height=float(self.obs[3]) / 5)
        else:
            self.request = "OFFLINE" if offline else remote["state"]
            self.neutral = bool(remote.get("neutral", False))
        self.mode = self.request
        if self.request == "RL" and previous != "RL":
            if ready and self.neutral:
                reset_policy_history(self.onnx if self.onnx is not None else self.policy)
                self.first = self.tick
                self.due = self.tick
            else:
                self.mode = "PREPARE" if previous == "PREPARE" else "IDLE"
        # 只有真实中档能累加。提前上拨后保持支撑，即使后面收稳也不能自行接管。
        if self.request == "PREPARE" and self.neutral and still:
            self.settled = min(SETTLE_MS, self.settled + 1)
        else:
            self.settled = 0

        if self.mode != "RL":
            self.action.fill(0)
            self.received = self.first = None
            remote.update(vx=0., wz=0.)
        elif self.received is not None and self.tick == self.received + 1:
            # 策略在下一拍生效，历史始终使用未经渐变的网络输出。
            self.action[:] = self.pending

        if self.tick == self.due and (self.board_rc or self.mode == "RL"):
            if self.mode == "RL":
                if not self.board_rc:
                    self.observe(data)
                    self.lib.live_command(self.context, remote["drive_key"], remote["turn_key"],
                                          remote["height_key"], self.obs.ctypes.data)
                    if usb is not None:
                        if previous != "RL":
                            usb.reset_history()
                        self.pending[:] = usb.predict(self.obs)
                        self.obs[:] = usb.last_observation
                    elif self.onnx is not None:
                        self.pending[:] = self.onnx(self.obs)
                    else:
                        self.policy.policy_predict(self.in_ptr, self.out_ptr)
                    remote.update(vx=float(self.obs[0]), wz=float(self.obs[2]), height=float(self.obs[3]) / 5)
                if not np.isfinite(self.pending).all():
                    raise RuntimeError("实车模式策略输出无效")
                self.received = self.tick
            self.due = self.tick + PERIOD_MS

        elapsed = -1 if self.first is None else min(BLEND_MS, self.tick - self.first - 1)
        powered = self.lib.live_drive(self.context, MODES.index(self.mode), MODES.index(previous),
                                      self.tick, elapsed, self.fb.ctypes.data, self.action.ctypes.data,
                                      self.out.ctypes.data)
        if powered < 0:
            raise RuntimeError("实车模式四髋目标无效")
        if powered:
            self.hips.active = True
            for i, (_, d) in enumerate(self.hips.joints):
                data.qfrc_applied[d] = self.hips.axes[i].step(float(self.out[4+i]))
            for i, (_, d) in enumerate(self.wheels):
                data.qfrc_applied[d] = self.out[8+i]
            self.springs.apply(data)
        else:
            self.hips.reset()
            data.qfrc_applied.fill(0)
            self.springs.apply(data, idle=True)
        self.tick += 1
        return "RELEASE" if powered and self.mode == "IDLE" else self.mode
