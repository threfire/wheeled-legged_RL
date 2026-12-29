import sys
import argparse
import json
import math
import struct
import time
from pathlib import Path

from pyocd.core.helpers import ConnectHelper


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "c/chassis"))
from firmware import MCU, PROBE, SWD_HZ, verify_flash
from sysid_stream import Reader

OUT = ROOT / "work" / time.strftime("profile12-%Y%m%d-%H%M%S")
parser = argparse.ArgumentParser(description="右腿 Profile 12 无前馈，运行时会使能电机")
parser.add_argument("--once", action="store_true", help="只执行所选序列的第一轮，不自动重试")
parser.add_argument("--series", choices=("fast", "mid", "slow", "slow-swing", "swing-only", "combined"), default="mid")
args = parser.parse_args()
HALF = {"fast": 500, "mid": 850}.get(args.series, 1300)
SWINGS = {"slow-swing": (0, 100, -100), "swing-only": (1000, -1000, 1000),
          "combined": (1000, -1000, 1000)}.get(args.series, (0, 0, 0))
STEP_MM = 0 if args.series == "swing-only" else 279
if args.once:
    SWINGS = SWINGS[:1]
TRIALS = len(SWINGS)


def write8(target, offset, value):
    target.write_memory_block8(STATE + offset, bytes([value & 0xFF]))


def write16(target, offset, value):
    target.write_memory_block8(STATE + offset, struct.pack("<H", value))


def write32(target, offset, value):
    target.write_memory_block8(STATE + offset, struct.pack("<I", value))


def read_state(reader):
    data = reader.snapshot()
    if (struct.unpack_from("<II", data, 36) != (0x33504948, 3) or
            struct.unpack_from("<HHII", data, 48) != (512, 64, 3000, 1000) or
            not (struct.unpack_from("<H", data, 426)[0] & (1 << 12)) or
            struct.unpack_from("<HH", data, 434) != (1571, 40000) or
            data[296:312] != struct.pack("<4f", .115, 0, -math.pi/2, math.pi/2)):
        raise RuntimeError("Expected HIP3 profile 12 with selected-leg guards")
    return {
        "ready": data[97],
        "reject": struct.unpack_from("<I", data, 320)[0],
        "right_length": struct.unpack_from("<f", data, 244)[0],
        "right_angle": struct.unpack_from("<f", data, 252)[0],
        "right_feedback_nm": struct.unpack_from("<2f", data, 200),
        "motor_status": list(data[124:128]),
        "valid_mask": data[103],
        "right_zero": struct.unpack_from("<2f", data, 112),
        "right_direction": struct.unpack_from("<2b", data, 122),
        "status": data[98],
        "ack_token": struct.unpack_from("<I", data, 64)[0],
        "count": struct.unpack_from("<I", data, 72)[0],
        "elapsed_ms": struct.unpack_from("<I", data, 76)[0],
        "fault": struct.unpack_from("<I", data, 88)[0],
        "phase": struct.unpack_from("<I", data, 368)[0],
        "enabled_mask": struct.unpack_from("<I", data, 372)[0],
        "active_kp": struct.unpack_from("<f", data, 356)[0],
        "active_kd": struct.unpack_from("<f", data, 360)[0],
    }


def configure_trial(target, swing):
    # Repeat the earlier profile-12 trajectory with the firmware FF switch disabled.
    write32(target, 8, 3000)
    write8(target, 12, 12)
    write8(target, 13, 1)       # right leg
    write8(target, 14, 2)       # both hip joints
    write8(target, 15, 125)     # profile12 scaling gives Kd=2.5
    write32(target, 20, 1)
    write32(target, 24, 1)
    write16(target, 28, 35000)  # 35 Nm per-axis limit
    write16(target, 30, 48000)  # profile12 scaling gives Kp=120
    options = [40, 80, 1, 0, abs(swing), HALF, int(swing > 0), STEP_MM, 200, 0, 0, 4000, 300, 1571, 40000, 0]
    raw = struct.pack("<16H", *options)
    target.write_memory_block8(STATE + 480, raw)
    if (bytes(target.read_memory_block8(STATE + 480, 32)) != raw or
            bytes(target.read_memory_block8(STATE + 8, 8)) != struct.pack("<I4B", 3000, 12, 1, 2, 125) or
            bytes(target.read_memory_block8(STATE + 28, 4)) != struct.pack("<HH", 35000, 48000)):
        raise RuntimeError("本轮配置读回不一致，未发启动请求")


results = []
OUT.mkdir(exist_ok=False)
print(OUT, flush=True)
with ConnectHelper.session_with_chosen_probe(
    unique_id=PROBE,
    target_override=MCU,
    options={"connect_mode": "attach", "frequency": SWD_HZ, "resume_on_disconnect": False},
) as session:
    target = session.board.target
    verify_flash(target, "sysid-hip")
    reader = Reader(target, "sysid-hip")
    STATE = reader.state
    print("Flash verified", flush=True)

    for trial, swing in enumerate(SWINGS, 1):
        before = read_state(reader)
        if (not before["ready"] or before["phase"] or before["enabled_mask"] or before["fault"]
                or before["valid_mask"] != 15 or any(before["motor_status"])
                or before["right_direction"] != (-1, -1) or not .394 <= before["right_length"] <= .398
                or not -.25 <= before["right_angle"] <= -.13
                or abs(before["right_angle"]) + abs(swing)*.001 > math.pi/2
                or any(abs(v-z)>1e-5 for v,z in zip(before["right_zero"],(-.45583844,2.62501478)))):
            raise RuntimeError(f"preflight failed: {before}")
        token = (before["ack_token"] + 1) & 0xffffffff or 1

        def start():
            configure_trial(target, swing)
            write32(target, 16, token)
            write32(target, 0, token)
            deadline = time.monotonic() + 0.15
            while time.monotonic() < deadline:
                state = read_state(reader)
                if state["ack_token"] != token:
                    continue
                # 拒绝启动时没有新日志。已启动后即使首拍故障也应排空 LOG1。
                if (state["reject"] or not abs(state["active_kp"] - 120) < 1e-4
                        or not abs(state["active_kd"] - 2.5) < 1e-4):
                    raise RuntimeError(f"trial {trial} invalid: {state}")
                return
            raise TimeoutError("No start acknowledgement")

        path = OUT / (f"profile12_noff_real2sim_mid_repeat{trial}.bin" if HALF == 850 else
                      f"profile12_noff_{args.series}_{trial}_swing{swing:+d}_half{HALF}.bin")
        print(f"trial {trial}: step={STEP_MM} mm, swing={swing} mrad, L0={before['right_length']:.5f}, A0={before['right_angle']:.4f}",flush=True)
        result = reader.capture(path, start, token, timeout=10)
        state = read_state(reader)
        if (result["saved"] != 3000 or state["count"] != 3000 or state["ack_token"] != token
                or state["phase"] or state["fault"] or state["enabled_mask"] or any(state["motor_status"])):
            raise RuntimeError(f"trial {trial} invalid final state: {state}")
        results.append({"trial": trial, "token": token, "file":path.name, "swing_mrad":swing,
                        "before":before, **state, "saved": result["saved"]})
        print(f"trial {trial}: saved={result['saved']}, max backlog={result['max_backlog']}, disabled={not state['enabled_mask']}, fault={state['fault']}", flush=True)
        if trial < TRIALS:
            time.sleep(2.0)

OUT.joinpath(f"profile12_noff_real2sim_{args.series}_repeats.json").write_text(
    json.dumps({"effective_pd": {"kp": 120.0, "kd": 2.5},
                "spring_feedforward": False,
                "target_joint_velocity_rad_s": 0,
                "physical_gas_spring": "retained",
                "profile": 12, "leg": "right", "half_ms": HALF,
                "step_mm": STEP_MM, "hold_ms": 200, "torque_limit_Nm": 35,
                "trials": results}, indent=2),
    encoding="utf-8",
)
