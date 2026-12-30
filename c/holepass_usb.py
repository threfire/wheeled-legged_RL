"""通过 USB CDC 调用 STM32 量化策略，支持板端 DR16、IMU 和上一帧动作。"""

from __future__ import annotations

import argparse
import math
import statistics
import struct
import time
import zlib


_REQUEST = struct.Struct("<4sI35f")
_RESPONSE = struct.Struct("<4sI6f")
_REQUEST_V2 = struct.Struct("<4sII35f")
_RESPONSE_V2 = struct.Struct("<4sII6f35f")
_CRC = struct.Struct("<I")
_IMU, _HISTORY, _RESET, _RC = 1, 2, 4, 8
_LIVE_ENTRY, _ENTRY_PERMIT, _ENTRY_ACTIVE = 16, 32, 64
_RC_NEUTRAL = 0x01000000
_RC_BLOCKED = 0x02000000
_RC_IDLE = 0x04000000
_RC_PREPARE = 0x08000000
_RC_PAUSED = 0x10000000  # 兼容旧固件的拨杆暂停
_RC_UNAVAILABLE = 0x20000000
_IMU_UNAVAILABLE = 0x80000000


def add_board_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--board-rc", action="store_true",
                        help="DR16 的 S0 下/中/上切换 IDLE/PREPARE/RL，RL 时 S1 下/中/上缩短/保持/伸长，限 180～350 mm")
    parser.add_argument("--board-imu", action="store_true",
                        help="用板载 BMI088 和姿态解算替换 obs[4:10]，仅用于实物传感器响应测试")
    parser.add_argument("--board-history", action="store_true",
                        help="由板端缓存上一帧动作，替换 obs[22:28]")


class ImuUnavailable(RuntimeError):
    """BMI088 尚未就绪或数据过期。"""


class RemotePaused(RuntimeError):
    """当前无有效、已接管的 DR16 指令，不能推进仿真。"""


class UsbPolicy:
    """一次发送一组观测，校验同一序号的动作回包。"""

    def __init__(self, port: str, *, board_imu=False, board_history=False, board_rc=False,
                 live_entry=False):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("当前 Python 环境需要安装 pyserial。") from exc
        if port.lower() == "auto":
            from serial.tools.list_ports import comports

            # 与 USB_DEVICE/App/usbd_desc.c 的 VID/PID 一致，避免误连调试器串口。
            matches = [p.device for p in comports() if (p.vid, p.pid) == (0x0483, 0x5740)]
            if len(matches) != 1:
                raise RuntimeError(f"匹配 0483:5740 的串口为 {matches}。请检查 HIL 固件和 USB 连接，"
                                   "多块板连接时请指定 COM 号。")
            port = matches[0]
            print(f"选用 STM32 USB CDC 端口 {port}")
        self._serial = serial.Serial(port, baudrate=115200, timeout=0.1, write_timeout=0.1)
        self._serial.reset_input_buffer()
        self._sequence = 0
        self._sources = ((_IMU if board_imu else 0) | (_HISTORY if board_history else 0)
                         | (_RC if board_rc else 0) | (_LIVE_ENTRY if board_rc and live_entry else 0))
        # 每帧请求前由仿真端给出许可及是否已接管，探测帧一律不许可。
        self.entry_permit = self.entry_active = False
        self.rc_neutral = self.entry_blocked = False
        self._reset = True
        self.last_observation = None
        self.rc_mode = None

    def __enter__(self):
        if self._sources & (_IMU | _RC):
            if self._sources & _IMU:
                print("正在初始化板载 BMI088，请将控制板按安装方向静置。")
            deadline = time.monotonic() + 5.0
            probe = [0.0] * 35
            probe[3], probe[9], probe[28] = 1.1, -1.0, 1.0
            try:
                while True:
                    try:
                        self.predict(probe)
                        break
                    except RemotePaused:
                        break  # 等待接管时也应允许打开仿真窗口
                    except ImuUnavailable:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.05)
                if self._sources & _IMU:
                    print("板端初始观测 [ω×0.5, 重力投影]", self.last_observation[4:10])
                self.reset_history()
            except BaseException:
                self._serial.close()
                raise
        return self

    def __exit__(self, *_exc) -> None:
        self._serial.close()

    def reset_history(self) -> None:
        self._reset = True
        if not self._sources:
            self._sequence = 0  # OBS1 无标志位，History 固件以序号 0 识别新回合。

    def predict(self, observation) -> tuple[float, ...]:
        sequence = self._sequence
        self._sequence = (sequence + 1) & 0xFFFFFFFF
        if self._sources:
            flags = self._sources | (_RESET if self._reset else 0)
            if self._sources & _LIVE_ENTRY:
                if self.entry_permit:
                    flags |= _ENTRY_PERMIT
                if self.entry_active:
                    flags |= _ENTRY_ACTIVE
                self.rc_neutral = self.entry_blocked = False
                self.rc_mode = None
            body = _REQUEST_V2.pack(b"OBS2", sequence, flags, *observation)
            packet = _RESPONSE_V2
        else:
            body = _REQUEST.pack(b"OBS1", sequence, *observation)
            packet = _RESPONSE
        self._reset = True   # 中途失败后下次不沿用旧动作
        frame = body + _CRC.pack(zlib.crc32(body))
        if self._serial.write(frame) != len(frame):
            raise TimeoutError("USB 观测帧未发送完整。")
        response = self._serial.read(packet.size + _CRC.size)
        if len(response) != packet.size + _CRC.size:
            raise TimeoutError("USB 推理等待超时，请检查串口和板上 policy-usb 固件版本。")
        body = response[:packet.size]
        magic, response_seq, *values = packet.unpack(body)
        if (
            magic != (b"ACT2" if self._sources else b"ACT1")
            or response_seq != sequence
            or _CRC.unpack_from(response, packet.size)[0] != zlib.crc32(body)
            or not all(map(math.isfinite, values))
        ):
            raise RuntimeError(f"USB 动作帧校验失败，请求序号为 {sequence}。")
        if self._sources:
            status, *values = values
            mode = status & (_RC_IDLE | _RC_PREPARE)
            allowed = _IMU_UNAVAILABLE
            if self._sources & _RC:
                allowed |= _RC_IDLE | _RC_PREPARE | _RC_PAUSED | _RC_UNAVAILABLE
                self.rc_mode = None
            if self._sources & _LIVE_ENTRY:
                if not status & _LIVE_ENTRY:
                    raise RuntimeError("当前板端不支持收稳接管握手，请使用本版 policy-usb HIL 固件。")
                allowed |= _RC_NEUTRAL | _RC_BLOCKED
            if (status & ~allowed) != self._sources or mode == (_RC_IDLE | _RC_PREPARE):
                raise RuntimeError(f"板端观测来源或数据异常，状态字 0x{status:08x}")
            if status & _IMU_UNAVAILABLE:
                raise ImuUnavailable("BMI088 未就绪或采样过期，未使用仿真姿态替代。")
            self.last_observation = tuple(values[6:])
            if status & _RC_UNAVAILABLE:
                raise RemotePaused("DR16 无有效帧或已掉线，等待接收机。")
            if status & _RC_PAUSED:
                raise RemotePaused("旧版 HIL 固件仅支持 S1 上档行驶，请更新 policy-usb。")
            if self._sources & _RC:
                self.rc_mode = {0: "RL", _RC_IDLE: "IDLE", _RC_PREPARE: "PREPARE"}[mode]
                if self._sources & _LIVE_ENTRY:
                    self.rc_neutral = bool(status & _RC_NEUTRAL)
                    self.entry_blocked = bool(status & _RC_BLOCKED)
                    blocked = not mode and (not self.entry_permit or
                                            not (self.entry_active or self.rc_neutral))
                    if self.entry_blocked != blocked:
                        raise RuntimeError("板端接管许可与本帧拨杆状态不一致。")
                if mode or self.entry_blocked:
                    # 非策略档仍须接收下一帧拨杆。重新进入 RL 时从零动作历史开始。
                    return (0.0,) * 6
        else:
            self.last_observation = tuple(observation)
        self._reset = False
        return tuple(values[:6])


def main() -> None:
    """用合成观测测试 50 Hz 传输和板端推理的往返延迟。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Windows COM 端口或 auto")
    parser.add_argument("--samples", type=int, default=200)
    add_board_options(parser)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples 至少为 1")

    observation = [0.0] * 35
    observation[3], observation[9], observation[28] = 1.5, -1.0, 1.0
    delays = []
    late = 0
    with UsbPolicy(args.port, board_imu=args.board_imu, board_history=args.board_history,
                   board_rc=args.board_rc) as policy:
        notice = ""
        while True:
            try:
                policy.predict(observation)
                if args.board_rc and policy.rc_mode != "RL":
                    raise RemotePaused("测试策略推理需要将 S0 拨到上档。")
                break
            except RemotePaused as exc:
                if notice != str(exc):
                    notice = str(exc)
                    print(notice)
                time.sleep(0.05)
        deadline = time.perf_counter()
        for _ in range(args.samples):
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            start = time.perf_counter()
            action = policy.predict(observation)
            if args.board_rc and policy.rc_mode != "RL":
                raise RuntimeError("S0 已退出 RL，停止推理计时。")
            done = time.perf_counter()
            deadline += 0.02
            delays.append((done - start) * 1000)
            if done > deadline:
                late += 1
                deadline = done
    p95 = sorted(delays)[math.ceil(0.95 * len(delays)) - 1]
    print(f"USB 往返 {len(delays)} 次，平均 {statistics.mean(delays):.3f} ms，"
          f"P95 {p95:.3f} ms，最大 {max(delays):.3f} ms，20 ms 周期超时 {late} 次。")
    print(f"最后一组策略动作 {action}")
    if args.board_imu or args.board_history or args.board_rc:
        print("板端实际 35 维输入", policy.last_observation)


if __name__ == "__main__":
    main()
