"""悬空测试读取器。默认只读状态，--arm 创建一次采集并允许下档切中档。"""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
import time

from firmware import PROBE, MCU, SWD_HZ, image_path, verify_flash

IMAGE = "prepare-test"
SLOTS = 2048
FRAME = struct.Struct("<8I12f16h")
TAKEOVER = struct.Struct("<8I12f16h3I6f6h")
TAKEOVER_SLOTS = 1024
FIELDS = "seq tick phase fault rc_age flags age_us tx_errors".split()
for name, n in [("q", 4), ("target", 4), ("length", 2), ("angle", 2), ("dq_mrad", 4),
                ("motor_cNm", 4), ("feedback_cNm", 4), ("dl_mm", 2), ("rpm", 2)]:
    FIELDS.extend(f"{name}{i}" for i in range(n))
TAKEOVER_FIELDS = FIELDS + ["state", "decision", "applied_tick"] + [
    f"{name}{i}" for name, size in [("drive", 6), ("rl_cNm", 4), ("rl_counts", 2)] for i in range(size)]


def layout(image=IMAGE):
    from elftools.elf.elffile import ELFFile
    with image_path(image).with_suffix(".elf").open("rb") as stream:
        tab = ELFFile(stream).get_section_by_name(".symtab")
        addresses = []
        items = [("prepare_seq", 4), ("prepare_frames", SLOTS*FRAME.size), ("prepare_request", 4)]
        if image == "takeover-shadow":
            from policy_shadow import CAPTURE_FRAME
            items[1] = ("prepare_frames", TAKEOVER_SLOTS*TAKEOVER.size)
            items += [("policy_shadow_seq", 4), ("policy_shadow_frames", 256*CAPTURE_FRAME.size),
                      ("chassis_timing", 44)]
        if image == "prepare-shadow":
            from policy_shadow import FRAME as ENTRY
            items.append(("prepare_entry", ENTRY.size))
        for name, size in items:
            symbols = tab.get_symbol_by_name(name)
            if not symbols or len(symbols) != 1 or symbols[0]["st_size"] != size:
                raise RuntimeError(f"ELF 布局不匹配 {name}")
            addresses.append(symbols[0]["st_value"])
    return addresses


def describe(row):
    flags = row[5]
    print("seq", row[0], "phase", row[2], "fault", hex(row[3]), "S0", flags & 3,
          "status", hex(flags >> 16), "ready", (flags >> 12) & 1, "timeout", (flags >> 13) & 1,
          "age_us", row[6], "errors", row[7], "length mm", [round(v*1000, 2) for v in row[16:18]],
          "motor cNm", row[24:28], "rpm", row[34:36], flush=True)


def read_entry(board, address, path=None):
    from policy_shadow import FRAME as ENTRY, FIELDS as COLUMNS
    entry = ENTRY.unpack(bytes(board.read_memory_block8(address, ENTRY.size)))
    print("影子首帧 seq applied ready tick", *entry[:4], flush=True)
    if not entry[2]:
        return
    if path is not None:
        with path.open("x", encoding="utf8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerow(entry)
    print("首帧仅计算 Nm / counts", *entry[62:68], flush=True)


def read_decisions(board, addresses, path):
    from policy_shadow import CAPTURE_FRAME, CAPTURE_FIELDS
    seq, base, timing = addresses
    n = board.read32(seq)
    print("decisions", n, "timing", board.read_memory_block32(timing, 11), flush=True)
    if not 1 <= n <= 256:
        raise RuntimeError("未采到完整的影子决策")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CAPTURE_FIELDS)
        i = 1
        while i <= n:
            start = i % 256
            count = min(n-i+1, 256-start, 32)
            raw = board.read_memory_block8(base + start*CAPTURE_FRAME.size, count*CAPTURE_FRAME.size)
            for row in CAPTURE_FRAME.iter_unpack(bytes(raw)):
                if row[0] != i:
                    raise RuntimeError("决策序号不连续")
                writer.writerow(row)
                i += 1


def capture(board, path, shadow=False, takeover=False):
    image = "takeover-shadow" if takeover else ("prepare-shadow" if shadow else IMAGE)
    frame, slots = (TAKEOVER, TAKEOVER_SLOTS) if takeover else (FRAME, SLOTS)
    seq, base, request, *entry = layout(image)
    verify_flash(board, image)
    if board.get_state().name != "RUNNING":
        raise RuntimeError("CPU 未运行")
    print("SHA256", hashlib.sha256(image_path(image).read_bytes()).hexdigest(), flush=True)

    def read(cursor, count):
        address = base + (cursor % slots)*frame.size
        words = board.read_memory_block32(address, count*frame.size//4)
        return frame.iter_unpack(struct.pack(f"<{len(words)}I", *words))

    n = board.read32(seq)
    r = next(read(n, 1))
    describe(r)
    if shadow or takeover:
        print("S1 中档且速度与转向回中", bool(r[5] & 0x4000), flush=True)
        if path is not None:
            output = path.with_name(path.stem + ("-decisions.csv" if takeover else "-entry.csv"))
            if output.exists():
                raise FileExistsError(output)
        elif shadow:
            read_entry(board, entry[0])
        else:
            print("decisions", board.read32(entry[0]))
    if path is None:
        return
    flags = 0x11115ffe if shadow or takeover else 0x11111ffe
    if (r[0] != n or r[2] != 0 or r[3] or r[5] != flags or r[4] > 100 or
            any(r[24:28]) or not all(.35 <= v <= .405 for v in r[16:18]) or board.read32(request)):
        raise RuntimeError("未达到下档悬空静止起始条件")
    with path.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TAKEOVER_FIELDS if takeover else FIELDS)
        board.write32(request, 0x50524550)
        board.flush()
        cursor, start, last, stopped = None, time.monotonic(), None, None
        while time.monotonic() - start < 135:
            end = board.read32(seq)
            if end < n:
                raise RuntimeError("板端重启")
            if cursor is None:
                row = next(read(end, 1))
                if row[2] != last:
                    describe(row)
                    last = row[2]
                if row[2] < 2:
                    time.sleep(.05)
                    continue
                cursor = end - 350
            pending = end - cursor
            if pending < 0 or pending >= slots:
                raise RuntimeError("日志溢出或复位")
            if pending < 48:
                time.sleep(.012)
                continue
            count = min(pending, slots - (cursor + 1) % slots, 128)
            for row in read(cursor + 1, count):
                cursor += 1
                if row[0] != cursor:
                    raise RuntimeError("日志不连续")
                writer.writerow(row)
                if row[2] != last:
                    describe(row)
                    last = row[2]
                if row[2] in (4, 5):
                    if stopped is None:
                        stopped = cursor
                    if cursor - stopped >= 1000:
                        describe(row)
                        if shadow:
                            read_entry(board, entry[0], output)
                        elif takeover and row[2] == 4:
                            stream.flush()
                            read_decisions(board, entry, output)
                        return
            stream.flush()
        raise TimeoutError("等待测试超时")


if __name__ == "__main__":
    from pyocd.core.helpers import ConnectHelper
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--shadow", action="store_true", help="选择 prepare-shadow，附加保存一次接管计算")
    mode.add_argument("--takeover", action="store_true", help="选择 takeover-shadow，附加保存上档连续策略结果")
    parser.add_argument("--arm", type=Path, metavar="CSV", help="在满足起始条件后开放一次中档收腿")
    args = parser.parse_args()
    with ConnectHelper.session_with_chosen_probe(unique_id=PROBE, target_override=MCU,
            options={"connect_mode": "attach", "frequency": SWD_HZ, "resume_on_disconnect": False}) as session:
        capture(session.board.target, args.arm, args.shadow, args.takeover)
