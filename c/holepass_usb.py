"""通过 USB CDC 调用 STM32 上的 HolepassLeg v2 量化策略。"""

from __future__ import annotations

import argparse
import math
import statistics
import struct
import time
import zlib


_REQUEST = struct.Struct("<4sI35f")
_RESPONSE = struct.Struct("<4sI6f")
_CRC = struct.Struct("<I")


class UsbPolicy:
    """一次发送一组观测，校验同一序号的动作回包。"""

    def __init__(self, port: str):
        try:
            import serial
        except ImportError as exc:
            raise RuntimeError("当前 Python 环境需要安装 pyserial。") from exc
        self._serial = serial.Serial(port, baudrate=115200, timeout=0.1, write_timeout=0.1)
        self._serial.reset_input_buffer()
        self._sequence = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self._serial.close()

    def predict(self, observation) -> tuple[float, ...]:
        sequence = self._sequence
        self._sequence = (sequence + 1) & 0xFFFFFFFF
        body = _REQUEST.pack(b"OBS1", sequence, *observation)
        frame = body + _CRC.pack(zlib.crc32(body))
        if self._serial.write(frame) != len(frame):
            raise TimeoutError("USB 观测帧未发送完整。")
        response = self._serial.read(_RESPONSE.size + _CRC.size)
        if len(response) != _RESPONSE.size + _CRC.size:
            raise TimeoutError("USB 推理等待超时，请确认板上运行已启用 HOLEPASS_POLICY_USB 的 HIL 固件。")
        body = response[:_RESPONSE.size]
        magic, response_seq, *action = _RESPONSE.unpack(body)
        if (
            magic != b"ACT1"
            or response_seq != sequence
            or _CRC.unpack_from(response, _RESPONSE.size)[0] != zlib.crc32(body)
            or not all(map(math.isfinite, action))
        ):
            raise RuntimeError(f"USB 动作帧校验失败，请求序号为 {sequence}。")
        return tuple(action)


def main() -> None:
    """用合成观测测试 50 Hz 传输和板端推理的往返延迟。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", help="Windows COM 端口")
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples 至少为 1")

    observation = [0.0] * 35
    observation[3], observation[9], observation[28] = 1.5, -1.0, 1.0
    delays = []
    late = 0
    with UsbPolicy(args.port) as policy:
        policy.predict(observation)
        deadline = time.perf_counter()
        for _ in range(args.samples):
            delay = deadline - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            start = time.perf_counter()
            action = policy.predict(observation)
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


if __name__ == "__main__":
    main()
