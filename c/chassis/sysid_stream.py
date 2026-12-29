"""LOG1 环形日志。默认仅监听，不写电机请求。"""
import argparse
import json
from pathlib import Path
import struct
import time
from typing import NamedTuple

from firmware import MCU, PROBE, ROOT, SLOTS, STREAMS, SWD_HZ, stream_layout, verify_flash


class Header(NamedTuple):
    generation: int
    magic: int
    stride: int
    capacity: int
    run_id: int
    expected: int
    status: int
    published: int
    reserved: int
    generation_end: int


def read_words(target, address, count):
    words = target.read_memory_block32(address, count)
    if len(words) != count:
        raise IOError("SWD 短读")
    return words


class Reader:
    def __init__(self, target, image):
        self.target = target
        self.image = image
        self.state, self.head, self.frames = stream_layout(image)
        self.stride = STREAMS[image][2]

    def header(self):
        for _ in range(5):
            h = Header(*read_words(self.target, self.head, 10))
            if (h.magic, h.stride, h.capacity) != (0x31474F4C, self.stride, SLOTS):
                raise ValueError("LOG1 布局不匹配或目标复位")
            if h.generation_end == h.generation and not h.generation % 2:
                if h.published <= h.reserved <= h.expected:
                    return h
        raise IOError("流头不稳定")

    def snapshot(self):
        size = STREAMS[self.image][1]
        for _ in range(5):
            raw = bytes(self.target.read_memory_block8(self.state, size))
            if len(raw) != size:
                raise IOError("状态短读")
            if self.image == "sysid-wheel":
                if raw[88] != 3 or struct.unpack_from("<H", raw, 54)[0] != 28:
                    raise ValueError("轮端协议不匹配")
                return raw
            seq = struct.unpack_from("<I", raw, 32)[0]
            if not seq % 2 and seq == read_words(self.target, self.state + 32, 1)[0]:
                return raw
        raise IOError("髋部快照不稳定")

    def capture(self, path, start=None, token=None, timeout=30):
        """start 在文件创建后执行一次，返回前必须完成整轮校验。失败保留连续前缀。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(image=self.image, swd_hz=SWD_HZ, stride=self.stride, saved=0, started_unix=time.time(),
                    complete=False, overrun=0, max_backlog=0, format="LOG1")
        before = self.header()
        if start and before.status == 1:
            raise RuntimeError("已有实验在运行")
        if path.exists():
            raise FileExistsError(path)
        with path.with_suffix(".json").open("x", encoding="utf8") as info:
            try:
                with path.open("xb") as out:
                    if start:
                        start()
                    deadline = time.monotonic() + timeout
                    first = None
                    last_us = -1
                    while time.monotonic() < deadline:
                        h = self.header()
                        if first is None:
                            if h.generation == before.generation and (start or before.status != 1):
                                time.sleep(.005)
                                continue
                            if not h.generation or not h.status or not h.expected:
                                raise RuntimeError("实验启动前设备复位")
                            if token is not None and h.run_id != token:
                                raise RuntimeError("启动令牌不匹配")
                            first = h
                            meta.update(generation=h.generation, run_id=h.run_id, expected=h.expected,
                                        initial_state_hex=self.snapshot().hex())
                        check_batch(first, h, h.published, meta)
                        saved = meta["saved"]
                        pending = h.published - saved
                        if pending < 0:
                            raise RuntimeError("发布计数回退")
                        meta.update(status=h.status, published=h.published,
                                    max_backlog=max(meta["max_backlog"], pending))
                        if pending:
                            slot = saved % SLOTS
                            count = min(pending, SLOTS - slot, 64)
                            n = count * self.stride // 4
                            words = read_words(self.target, self.frames + slot * self.stride, n)
                            check_batch(first, self.header(), h.published, meta)
                            data = struct.pack(f"<{n}I", *words)
                            for j in range(count):
                                offset = j * self.stride
                                if self.image == "sysid-wheel":
                                    index = struct.unpack_from("<H", data, offset + 18)[0] - 1
                                else:
                                    index, us = struct.unpack_from("<II", data, offset)
                                    if us <= last_us:
                                        raise ValueError("时间戳未递增")
                                    last_us = us
                                if index != saved + j:
                                    raise ValueError(f"节拍缺失或重复，预期 {saved+j}，实际 {index}")
                            out.write(data)
                            out.flush()
                            meta["saved"] += count
                            if pending > count or h.status != 1:
                                continue
                        elif h.status != 1:
                            state = self.snapshot()
                            check_batch(first, self.header(), h.published, meta)
                            meta["final_state_hex"] = state.hex()
                            if self.image == "sysid-wheel":
                                ok = state[4] == 2 and struct.unpack_from("<I", state, 24)[0] == saved
                            else:
                                ok = (state[98:100] == bytes([2, 1]) and
                                      struct.unpack_from("<I", state, 60)[0] == h.run_id and
                                      struct.unpack_from("<I", state, 72)[0] == saved and
                                      not any(state[80:92]) and
                                      (self.stride == 48 or not any(state[368:376])))
                            if not ok or h.status != 2 or saved != h.expected:
                                raise RuntimeError(f"终态异常 status={h.status}, saved={saved}/{h.expected}")
                            meta["complete"] = True
                            return meta
                        time.sleep(.008)
                    raise TimeoutError("等待启动或采集完成超时")
            except BaseException as exc:
                meta["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                meta["ended_unix"] = time.time()
                json.dump(meta, info, indent=2, ensure_ascii=False)


def check_batch(first, header, published, meta):
    """读前读后都检查，包括生产者已开始覆写、尚未发布的槽。"""
    if header[:6] != first[:6] or header.published < published:
        raise RuntimeError("设备复位、计数回退或轮次变化")
    lost = header.reserved - meta["saved"] - SLOTS
    if lost > 0:
        meta["overrun"] = lost
        raise BufferError(f"未读数据已被覆盖，至少 {lost} 帧")


def start_wheel(reader, cfg):
    """仅接受完整、显式提供的轮端配置。配置校验仍由板端执行。"""
    fields = {"wheel_select": (3, "B"), "amplitude_current": (6, "h"), "max_current": (8, "h"),
              "chip_period_ms": (10, "H"), "ramp_ms": (12, "H"), "duration_ms": (16, "I"),
              "seed": (48, "H"), "invert_sequence": (50, "B"), "profile": (64, "B"),
              "start_mhz": (68, "I"), "end_mhz": (72, "I"), "start_current": (76, "h")}
    if set(cfg) != set(fields):
        raise ValueError(f"轮端配置字段差异 {set(cfg) ^ set(fields)}")
    def idle(raw):
        return (raw[0] == 1 and not any(raw[1:3]) and raw[4] != 1 and raw[58] == 1 and
                max(map(abs, struct.unpack_from("<hh", raw, 36))) <= 10)
    if not idle(reader.snapshot()):
        raise RuntimeError("轮端未就绪")
    request = {pos: struct.pack("<" + fmt, cfg[key]) for key, (pos, fmt) in fields.items()}
    for pos, data in request.items():
        reader.target.write_memory_block8(reader.state + pos, data)
    raw = reader.snapshot()
    if not idle(raw) or any(raw[pos:pos+len(data)] != data for pos, data in request.items()):
        raise RuntimeError("配置回读失败或轮端未就绪")
    reader.target.write_memory_block8(reader.state + 1, [1])


def main():
    from pyocd.core.helpers import ConnectHelper
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", choices=STREAMS)
    parser.add_argument("--out", type=Path, help="新建的 .bin 路径")
    parser.add_argument("--probe", default=PROBE)
    parser.add_argument("--wheel-config", type=Path, help="轮端单轮实验 JSON，须同时指定 --start-wheel")
    parser.add_argument("--start-wheel", action="store_true", help="配置并启动一次轮电机实验")
    parser.add_argument("--passive-ms", type=int, help="启动一次无激励采集，1～4000 ms")
    args = parser.parse_args()
    if args.start_wheel != bool(args.wheel_config) or (args.start_wheel and args.image != "sysid-wheel"):
        parser.error("轮端启动需要 sysid-wheel --wheel-config FILE --start-wheel")
    if args.passive_ms is not None and (args.image != "sysid-passive" or not 1 <= args.passive_ms <= 4000):
        parser.error("被动采集需要 sysid-passive --passive-ms 1..4000")
    path = args.out or ROOT.parents[1] / "work" / time.strftime(args.image + "-%Y%m%d-%H%M%S.bin")
    if path.suffix.lower() != ".bin":
        parser.error("输出文件必须为 .bin")
    with ConnectHelper.session_with_chosen_probe(unique_id=args.probe, target_override=MCU,
            options={"connect_mode": "attach", "frequency": SWD_HZ, "resume_on_disconnect": False}) as session:
        target = session.board.target
        verify_flash(target, args.image)
        reader = Reader(target, args.image)
        start = token = None
        if args.start_wheel:
            cfg = json.loads(args.wheel_config.read_text(encoding="utf-8-sig"))
        elif args.passive_ms:
            raw = reader.snapshot()
            if not raw[97] or raw[98] == 1 or any(raw[:8]):
                raise RuntimeError("被动采集未就绪")
            token = (struct.unpack_from("<I", raw, 64)[0] + 1) & 0xffffffff or 1
            def start():
                target.write_memory_block8(reader.state + 8, struct.pack("<IBBB", args.passive_ms, 0, 2, 2))
                target.write_memory_block8(reader.state, struct.pack("<I", token))
        print(path, flush=True)
        if args.start_wheel:
            # 仅清理本次显式启动的请求。监听其他实验时不写 RAM。
            requested = False
            def launch():
                nonlocal requested
                start_wheel(reader, cfg)
                requested = True
                deadline = time.monotonic() + .2
                while time.monotonic() < deadline:
                    state = reader.snapshot()
                    if not state[1]:
                        if state[4] != 1:
                            raise RuntimeError(f"轮端启动未进入运行态，status={state[4]}")
                        return
                raise TimeoutError("轮端启动未确认")
            try:
                result = reader.capture(path, launch)
            finally:
                if requested:
                    target.write_memory_block8(reader.state + 1, [0])
                    if reader.snapshot()[4] == 1:
                        target.write_memory_block8(reader.state + 2, [1])
                    target.write_memory_block8(reader.state + 6, [0] * 4)
        else:
            result = reader.capture(path, start, token)
        print(f"完整记录 {result['saved']} 帧，最大积压 {result['max_backlog']} 帧")


if __name__ == "__main__":
    main()
