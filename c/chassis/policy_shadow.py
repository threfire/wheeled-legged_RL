"""只读采集 policy-shadow 的 SWD 环形缓冲。无需暂停 CPU 或写入 RAM。"""
import argparse
import csv
import hashlib
from pathlib import Path
import struct
import time

from firmware import MCU, PROBE, SWD_HZ, image_path, verify_flash

IMAGE = "policy-shadow"
SLOTS = 64
# prepare-shadow 单次快照和旧 CSV 仍使用原有 80 列。
FRAME = struct.Struct("<10I6i64f")
FIELDS = ("seq applied ready tick age mode online hip_status imu epoch "
          "s0 s1 ch3 ch0 height_mm vx_mm_s wz").split()
for key, count in (("obs", 35), ("action", 6), ("target", 4), ("nm", 4), ("current", 2),
                   ("q", 4), ("dq", 4), ("wheel", 2), ("integral", 2)):
    FIELDS.extend(f"{key}{i}" for i in range(count))
CAPTURE_FRAME = struct.Struct("<10I6i70f")
CAPTURE_FIELDS = FIELDS + [f"drive{i}" for i in range(6)]


def layout():
    from elftools.elf.elffile import ELFFile
    with image_path(IMAGE).with_suffix(".elf").open("rb") as stream:
        table = ELFFile(stream).get_section_by_name(".symtab")
        def address(name, size):
            symbols = table.get_symbol_by_name(name)
            if not symbols or len(symbols) != 1 or symbols[0]["st_size"] != size:
                raise ValueError(f"镜像布局不匹配 {name}")
            return symbols[0]["st_value"]
        return (address("policy_shadow_seq", 4), address("policy_shadow_frames", SLOTS * CAPTURE_FRAME.size),
                address("chassis_timing", 44))


def capture(path, seconds, stop_on_return):
    from pyocd.core.helpers import ConnectHelper
    seq_addr, base, timing = layout()
    with ConnectHelper.session_with_chosen_probe(unique_id=PROBE, target_override=MCU,
            options={"connect_mode": "attach", "frequency": SWD_HZ, "resume_on_disconnect": False}) as session:
        board = session.board.target
        verify_flash(board, IMAGE)
        if board.get_state().name != "RUNNING":
            raise RuntimeError("目标芯片未运行")
        print("SHA256", hashlib.sha256(image_path(IMAGE).read_bytes()).hexdigest(), flush=True)
        print("timing start", board.read_memory_block32(timing, 11), flush=True)
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(CAPTURE_FIELDS)
            cursor = board.read32(seq_addr)
            start = time.monotonic()
            last = returned = None
            seen_rl = lost = False
            while time.monotonic() - start < seconds:
                end = board.read32(seq_addr)
                if not 0 <= end - cursor < SLOTS:
                    raise RuntimeError(f"缓冲溢出或板卡重启 {cursor} -> {end}")
                while cursor < end:
                    slot = (cursor + 1) % SLOTS
                    count = min(end - cursor, SLOTS - slot, 8)
                    size = CAPTURE_FRAME.size
                    data = bytes(board.read_memory_block8(base + slot * size, count * size))
                    for row in CAPTURE_FRAME.iter_unpack(data):
                        cursor += 1
                        if row[0] != cursor:
                            raise RuntimeError(f"帧序号不连续 {cursor} -> {row[0]}")
                        writer.writerow(row)
                        if row[7]:
                            raise RuntimeError(f"髋状态不为失能 {row[7]:04x}")
                        state = (row[5], row[6], row[8], row[10], row[11])
                        if state != last:
                            print("seq mode online imu S0 S1 height vx", cursor, *state, *row[14:16], flush=True)
                            last = state
                        seen_rl |= row[5] == 3 and bool(row[2])
                        lost |= seen_rl and row[5] == 0 and row[4] > 500
                        if lost and row[5] == 1:
                            if returned is None:
                                returned = row[1]
                        else:
                            returned = None
                stream.flush()
                if stop_on_return and returned is not None and row[1] - returned >= 2000:
                    break
                time.sleep(0.065)
        print("timing end", board.read_memory_block32(timing, 11), flush=True)



def reference(rl):
    """主机用 c/policy.c 重算动作，用实际应用动作时的反馈和上拍积分重算 PD/PI。"""
    import io
    import numpy as np
    import os
    import shutil
    import subprocess
    import tempfile
    root = Path(__file__).resolve().parent
    gcc = shutil.which("gcc") or "C:/msys64/ucrt64/bin/gcc.exe"
    env = dict(os.environ, PATH=str(Path(gcc).parent) + os.pathsep + os.environ["PATH"])
    code = r"""
#include <stdio.h>
#include "policy.h"
#include "hip_drive.h"
#include "wheel_pi.h"
int main(void) {
    float x[54], y[26];
    while (scanf("%f", x) == 1) {
        for (int i=1; i<54; ++i) if (scanf("%f", x+i) != 1) return 2;
        policy_predict(x, y);
        /* First isolate the controller, then propagate host inference rounding. */
        for (int pass=0; pass<2; ++pass) {
            /* On the first blend tick the RL weight is zero in both passes. */
            const float *action = pass && !x[53] ? y : x+35;
            float *result = y+6+10*pass;
            if (!hip_policy_command(action, x+41, x+45, result, result+4)) return 3;
            for (int i=0; i<2; ++i) {
                WheelPI state = { x[51+i] };
                result[8+i] = wheel_pi_command(&state, i, action[4+i], x[49+i]);
            }
        }
        for (int i=0; i<26; ++i) printf("%.9g%c", y[i], i==25 ? '\n' : ' ');
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "replay.exe"
        subprocess.run([gcc, "-O2", "-I", str(root / "algorithm"), "-I", str(root.parent),
                        str(root.parent / "policy.c"), "-x", "c", "-", "-lm", "-o", str(exe)],
                       input=code.encode(), check=True, env=env)
        data = io.BytesIO()
        raw = rl[:, 52:58]
        drive = rl[:, 80:86] if rl.shape[1] == len(CAPTURE_FIELDS) else raw
        held = np.any(drive != raw, axis=1)
        np.savetxt(data, np.c_[rl[:, 17:52], drive, rl[:, 68:80], held], fmt="%.9g")
        out = subprocess.check_output([str(exe)], input=data.getvalue(), env=env)
        return np.loadtxt(io.BytesIO(out), dtype=np.float32, ndmin=2)


def check(path):
    import numpy as np
    x = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if x.shape[1] not in (len(FIELDS), len(CAPTURE_FIELDS)) or not np.isfinite(x).all() or not np.all(np.diff(x[:, 0]) == 1):
        raise ValueError("帧格式、有限性或连续性异常")
    mode = x[:, 5]
    idle = x[mode <= 1]
    rl = x[mode == 3]
    if not len(rl) or np.any(rl[:, 2] != 1) or np.any(x[:, 6] != 63) or np.any(x[:, 7]) or np.any(x[:, 8] != 1):
        raise ValueError("未采到有效 RL 数据，或六电机、四髋失能状态、IMU 异常")
    if np.any(idle[:, 2]) or np.any(idle[:, 15:68]) or np.any(x[mode == 2, 17:58]):
        raise ValueError("IDLE、失联或 PREPARE 存在残留动作")
    release = x[mode == 4]
    if (np.any(release[:, 2] != 1) or np.any(release[:, 15:58]) or np.any(release[:, 66:68])
            or np.any(np.abs(release[:, 62:66]) > 40)):
        raise ValueError("卸力阶段的策略、髋力矩或轮电流异常")
    requested = np.where(mode == 4, 1, mode)
    if np.any(x[mode > 0, 4] > 100) or np.any(requested[mode > 0] != np.choose(
            x[mode > 0, 11].astype(int), [0, 3, 1, 2])):
        raise ValueError("DR16 档位或时效异常")
    obs = rl[:, 17:52]
    starts = np.r_[True, np.diff(rl[:, 9]) != 0]
    if x.shape[1] == len(CAPTURE_FIELDS):
        # 只记录每个决策首次执行的一拍。PREPARE 接管的第一拍保持原目标。
        after_prepare = np.roll(mode, 1)[mode == 3] == 2
        if mode[0] == 3:
            after_prepare[0] = False
        if np.any(after_prepare & ~starts):
            raise ValueError("PREPARE 后未重新开始策略序列")
        np.testing.assert_array_equal(rl[~after_prepare, 80:86], rl[~after_prepare, 52:58])
        np.testing.assert_array_equal(rl[after_prepare, 84:86], 0)
        np.testing.assert_allclose(rl[after_prepare, 80:84] * 0.5, rl[after_prepare, 58:62], atol=1e-6)
    history = np.roll(rl[:, 52:58], 1, axis=0)
    history[starts] = 0
    np.testing.assert_array_equal(obs[:, 22:28], history)
    # 用拍内的原始通道独立重算限幅、反向过零和高度保持。
    height, speed = int(x[0, 14]), 0
    for first, row in zip(starts, rl):
        if first:
            speed = 0
        height = min(350, max(180, height + {1: 2, 2: -2, 3: 0}[row[10]]))
        channel = min(660, max(-660, row[12]))
        goal = 0 if abs(channel) <= 10 else round(channel * 1500 / 660)
        if speed * goal < 0:
            goal = 0
        step = 30 if abs(goal) > abs(speed) else 60
        speed += min(step, max(-step, goal - speed))
        yaw = 0 if abs(row[13]) <= 10 else -3 * min(660, max(-660, row[13])) / 660
        if height != row[14] or speed != row[15] or abs(yaw - row[16]) > 3e-7:
            raise ValueError(f"指令轨迹不一致，序号 {int(row[0])}")
    np.testing.assert_allclose(obs[:, [0, 2, 3]], rl[:, [15, 16, 14]] * [0.001, 1, 0.005], atol=2e-7)
    np.testing.assert_array_equal(obs[:, [1, 14, 15, 29, 30, 31, 32, 33, 34]], 0)
    np.testing.assert_array_equal(obs[:, 28], 1)
    np.testing.assert_allclose(np.linalg.norm(obs[:, 7:10], axis=1), 1, atol=1e-4)
    ref = reference(rl)
    delta = np.abs(ref[:, :16] - rl[:, 52:68])
    combined = np.abs(ref[:, 16:] - rl[:, 58:68])
    print("frames / RL / RL entries", len(x), len(rl), starts.sum())
    print("max abs error by channel (actions, targets, Nm, counts)", delta.max(axis=0))
    print("mean abs action error", delta[:, :6].mean())
    print("max abs error from PC actions (targets, Nm, counts)", combined.max(axis=0))
    print("hip limit hits", (np.abs(rl[:, 62:66]) >= 40).sum(axis=0),
          "wheel limit hits", (np.abs(rl[:, 66:68]) >= 16384).sum(axis=0))
    print("height mm / vx mm/s / wz rad/s", rl[:, 14:17].min(axis=0), rl[:, 14:17].max(axis=0))
    if not np.isfinite(ref).all() or np.any(delta > [0.001]*6 + [1e-6]*4 + [1e-4]*4 + [1]*2):
        raise ValueError("PC 与板端结果差异超出回放容差")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--stop-on-return", action="store_true",
                        help="进入过 RL，失联后重新回到 IDLE 满两秒自动结束")
    parser.add_argument("--check", action="store_true", help="离线回放指定的 CSV，不连接控制板")
    args = parser.parse_args()
    if args.check:
        check(args.csv)
    else:
        capture(args.csv, args.seconds, args.stop_on_return)
