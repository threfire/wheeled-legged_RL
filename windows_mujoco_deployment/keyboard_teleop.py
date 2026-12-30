"""Windows key polling adapter for the deployment keyboard_teleop controls."""

from __future__ import annotations

import ctypes
import argparse
import json
import math
from pathlib import Path
import re
import socket
import sys
import time
import uuid

PARAMETER_FILE = Path(__file__).resolve().parent / "config" / "keyboard_teleop_params.yaml"


def load_keyboard_parameters(parameter_path: Path = PARAMETER_FILE) -> dict:
    parameters = {}
    with parameter_path.open("r", encoding="utf-8") as parameter_file:
        for line in parameter_file:
            match = re.fullmatch(r"\s{4}([A-Za-z_][A-Za-z0-9_]*):\s*(.*?)\s*", line.rstrip())
            if not match or not match.group(2) or match.group(2).startswith("#"):
                continue
            raw_value = match.group(2).split("#", 1)[0].strip()
            if raw_value.lower() in ("true", "false"):
                value = raw_value.lower() == "true"
            else:
                try:
                    value = float(raw_value)
                except ValueError:
                    value = raw_value.strip("\"'")
            parameters[match.group(1)] = value
    return parameters


class KeyboardTeleop:
    """Keep the source teleop's control modes and command-rate parameters."""

    def __init__(self, parameters: dict, *, deploy_live: bool = False):
        self.parameters = parameters
        self.deploy_live = deploy_live
        self.drive_key = self.turn_key = self.height_key = 0
        self.neutral = True
        self.control_mode = int(parameters["control_mode"])
        self.use_rate = bool(parameters["use_rate_in_continuous_mode"])
        self.vx_step = float(parameters["lin_vel_x_step"])
        self.wz_step = float(parameters["ang_vel_z_step"])
        self.height_step = float(parameters["height_step"])
        self.max_vx = float(parameters["max_lin_vel_x"])
        self.max_wz = float(parameters["max_ang_vel_z"])
        self.min_height = float(parameters["min_height"])
        self.max_height = float(parameters["max_height"])
        self.default_height = float(parameters["default_height"])
        self.vx_rate = float(parameters["lin_vel_x_rate"])
        self.wz_rate = float(parameters["ang_vel_z_rate"])
        self.vx_decel = float(parameters["lin_vel_x_decel"])
        self.wz_decel = float(parameters["ang_vel_z_decel"])
        self.height_rate = float(parameters.get("height_rate_in_continuous_mode", 0.15))
        self.spin_rate = 12.0
        self.vx = 0.0
        self.wz = 0.0
        self.height = self.default_height
        self.state = "IDLE"
        self.spin = False
        self.spin_wz = 0.0
        self.low_posture = False
        self.exit_requested = False
        self.recovery_pose_requested = False
        self.airborne_pose_requested = False
        self.jump_started_at = 0.0
        self.jump_phase = "idle"
        self.jump_push_height = 0.80
        self.jump_return_height = self.default_height
        self.jump_peak_vz = 0.0
        self.jump_landing_time = 0.0
        self.jump_peak_seen = False
        self.jump_falling_time = 0.0
        self._previous_keys = {key: False for key in "0123rpijkbx wastdg"}
        self._step_key_hold_time = {key: 0.0 for key in "wsadtg"}
        self._step_key_repeat_time = {key: 0.0 for key in "wsadtg"}
        self.sequence = 0
        self.session_id = uuid.uuid4().hex

    @staticmethod
    def _approach(value: float, target: float, delta: float) -> float:
        return min(value + delta, target) if value < target else max(value - delta, target)

    def _state_key(self, key: str) -> None:
        self.jump_phase = "idle"
        if key == "0":
            self.state = "IDLE"
            self.spin = False
            self.vx = self.wz = self.spin_wz = 0.0
        elif key == "1":
            self.state = "RECOVERY"
            self.spin = False
            self.vx = self.wz = self.spin_wz = 0.0
            self.height = 0.30
        elif key == "2":
            self.state = "PREPARE"
            self.spin = False
            self.vx = self.wz = self.spin_wz = 0.0
        elif key == "3":
            self.state = "RL"
            self.low_posture = False
            self.spin = False
            self.vx = self.wz = self.spin_wz = 0.0

    def select_state(self, key: str) -> None:
        self._state_key(key)

    def update(self, keys: dict[str, bool], dt: float, *, sim_time: float,
               base_z: float, base_vz: float, base_vz_slope: float,
               wheel_contact: bool = False) -> None:
        dt = min(max(float(dt), 0.0), 0.05)
        pressed = [key for key in self._previous_keys
                   if keys.get(key, False) and not self._previous_keys[key]]
        for key, was_down in self._previous_keys.items():
            self._previous_keys[key] = bool(keys.get(key, False))

        if self.deploy_live:
            # 请求档位相当于保持拨杆。仿真端拒绝上档时也不能自行切回中档。
            for key in "023":
                if key in pressed:
                    self._state_key(key)
                    break
            if "x" in pressed:
                self.exit_requested = True
            down = self._previous_keys
            self.drive_key = down["w"] - down["s"]
            self.turn_key = down["a"] - down["d"]
            self.height_key = down["t"] - down["g"]
            self.neutral = not any(down[key] for key in "wsadtg")
            return

        if self.control_mode == 0:
            for key in self._step_key_hold_time:
                if not keys.get(key, False):
                    self._step_key_hold_time[key] = 0.0
                    self._step_key_repeat_time[key] = 0.0
                elif key in pressed:
                    self._step_key_hold_time[key] = 0.0
                    self._step_key_repeat_time[key] = 0.0
                else:
                    self._step_key_hold_time[key] += dt
                    if self._step_key_hold_time[key] >= 0.40:
                        self._step_key_repeat_time[key] += dt
                        if self._step_key_repeat_time[key] >= 0.05:
                            pressed.append(key)
                            self._step_key_repeat_time[key] -= 0.05

        for key in pressed:
            if key in "0123":
                self._state_key(key)
            elif key == "r":
                self.height = self.default_height
            elif key == "x":
                self.exit_requested = True
            elif key == "p":
                self.recovery_pose_requested = True
                self.state = "RECOVERY"
                self.vx = self.wz = 0.0
            elif key == "i":
                self.airborne_pose_requested = True
                self.state = "RL"
            elif key == "k":
                self.low_posture = not self.low_posture
                self.state = "LOW_POSTURE" if self.low_posture else "RL"
            elif key == "b":
                self.spin = not self.spin
                if not self.spin:
                    self.spin_wz = 0.0
            elif key in ("j", " "):
                self.state = "JUMP"
                self.jump_started_at = sim_time
                self.jump_phase = "push"
                self.jump_return_height = self.height
                self.jump_peak_vz = 0.0
                self.jump_landing_time = 0.0
                # Match the Ubuntu teleop commands. Space requests JUMP80 and
                # J requests JUMP55, both handled as one-shot jump sequences.
                self.jump_push_height = 0.55 if key == "j" else 0.80
                self.height = self.jump_push_height
                self.vx = self.wz = 0.0

        if self.spin:
            self.vx = 0.0
            self.spin_wz = self._approach(self.spin_wz, self.spin_rate, self.wz_rate * dt)
        elif self.control_mode == 0:
            for key in pressed:
                if key == "w":
                    self.vx = min(self.vx + self.vx_step, self.max_vx)
                elif key == "s":
                    self.vx = max(self.vx - self.vx_step, -self.max_vx)
                elif key == "a":
                    self.wz = min(self.wz + self.wz_step, self.max_wz)
                elif key == "d":
                    self.wz = max(self.wz - self.wz_step, -self.max_wz)
                elif key == "t":
                    self.height = min(self.height + self.height_step, self.max_height)
                elif key == "g":
                    self.height = max(self.height - self.height_step, self.min_height)
        else:
            if self.use_rate:
                if keys.get("w", False) != keys.get("s", False):
                    direction = 1.0 if keys.get("w", False) else -1.0
                    self.vx = min(max(self.vx + direction * self.vx_rate * dt,
                                      -self.max_vx), self.max_vx)
                else:
                    self.vx = self._approach(self.vx, 0.0, self.vx_decel * dt)
                if keys.get("a", False) != keys.get("d", False):
                    direction = 1.0 if keys.get("a", False) else -1.0
                    self.wz = min(max(self.wz + direction * self.wz_rate * dt,
                                      -self.max_wz), self.max_wz)
                else:
                    self.wz = self._approach(self.wz, 0.0, self.wz_decel * dt)
            else:
                self.vx = self.max_vx if keys.get("w", False) else (
                    -self.max_vx if keys.get("s", False) else 0.0)
                self.wz = self.max_wz if keys.get("a", False) else (
                    -self.max_wz if keys.get("d", False) else 0.0)

            if self.height_rate > 0.0:
                if keys.get("t", False) != keys.get("g", False):
                    direction = 1.0 if keys.get("t", False) else -1.0
                    high_tuck_active = (
                        self.state == "HIGH_TUCK" and self.jump_phase in ("raising", "tucking")
                    )
                    if not high_tuck_active:
                        self.height = min(max(self.height + direction * self.height_rate * dt,
                                              self.min_height), self.max_height)
            else:
                for key in pressed:
                    if key == "t":
                        self.height = min(self.height + self.height_step, self.max_height)
                    elif key == "g":
                        self.height = max(self.height - self.height_step, self.min_height)

        if self.state == "HIGH_TUCK":
            if base_vz > 0.05:
                self.jump_peak_seen = True
                self.jump_falling_time = 0.0
            elif self.jump_peak_seen and base_vz_slope < -0.15:
                self.jump_falling_time += dt
            else:
                self.jump_falling_time = 0.0
            if self.jump_falling_time >= 0.06 or sim_time - self.jump_started_at >= 1.5:
                self.jump_phase = "tucking"
                self.height = float(self.parameters.get("high_tuck_final_height", 0.18))
            if sim_time - self.jump_started_at >= 2.0:
                self.state = "RL"
                self.jump_phase = "idle"

        if self.state == "JUMP":
            if self.jump_phase == "push":
                self.jump_peak_vz = max(self.jump_peak_vz, base_vz)
                if self.jump_peak_vz >= 0.50 and base_vz <= self.jump_peak_vz - 0.05:
                    self.jump_phase = "flight"
                    self.height = 0.17
                elif sim_time - self.jump_started_at >= 0.60 and self.jump_peak_vz < 0.50:
                    self.state = "RL"
                    self.jump_phase = "idle"
                    self.height = self.jump_return_height
            elif self.jump_phase == "flight" and wheel_contact:
                self.state = "RL"
                self.jump_phase = "landing"
                self.height = 0.20
                self.jump_landing_time = 0.0
            elif sim_time - self.jump_started_at >= 1.60:
                self.state = "RL"
                self.jump_phase = "idle"
                self.height = self.jump_return_height
        elif self.jump_phase == "landing":
            if wheel_contact and abs(base_vz) <= 0.25:
                self.jump_landing_time += dt
            else:
                self.jump_landing_time = 0.0
            if self.jump_landing_time >= 0.20 or sim_time - self.jump_started_at >= 1.60:
                self.jump_phase = "idle"
                self.height = self.jump_return_height

    def consume_recovery_pose(self) -> bool:
        requested = self.recovery_pose_requested
        self.recovery_pose_requested = False
        return requested

    def consume_airborne_pose(self) -> bool:
        requested = self.airborne_pose_requested
        self.airborne_pose_requested = False
        return requested

    def command_packet(self, sim_time: float) -> dict:
        self.sequence += 1
        if self.deploy_live:
            # 仅传递开关及摇杆，速度和腿长指令由仿真端按策略时钟更新。
            return {
                "sequence": self.sequence, "session": self.session_id,
                "state": self.state, "exit": self.exit_requested,
                "drive_key": self.drive_key, "turn_key": self.turn_key,
                "height_key": self.height_key, "neutral": self.neutral,
            }
        recovery_pose = self.consume_recovery_pose()
        airborne_pose = self.consume_airborne_pose()
        return {
            "sequence": self.sequence,
            "session": self.session_id,
            "state": self.state,
            "vx": self.vx,
            "wz": self.wz,
            "spin": self.spin,
            "spin_wz": self.spin_wz,
            "height": self.height,
            "recovery_pose": recovery_pose,
            "airborne_pose": airborne_pose,
            "jump_elapsed": max(0.0, sim_time - self.jump_started_at),
            "exit": self.exit_requested,
        }


KEYS = {
    "w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44, "t": 0x54, "g": 0x47,
    "0": 0x30, "1": 0x31, "2": 0x32, "3": 0x33, "r": 0x52,
    "p": 0x50, "i": 0x49, "j": 0x4A, "k": 0x4B, "b": 0x42,
    "x": 0x58, " ": 0x20,
}


def read_keys(user32) -> dict[str, bool]:
    return {key: bool(user32.GetAsyncKeyState(code) & 0x8000) for key, code in KEYS.items()}


def enable_windows_ansi_output() -> bool:
    if sys.platform != "win32":
        return True
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [ctypes.c_int]
    kernel32.GetStdHandle.restype = ctypes.c_void_p
    kernel32.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    kernel32.GetConsoleMode.restype = ctypes.c_int
    kernel32.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.SetConsoleMode.restype = ctypes.c_int
    stdout_handle = kernel32.GetStdHandle(-11)
    console_mode = ctypes.c_uint()
    if stdout_handle and kernel32.GetConsoleMode(stdout_handle, ctypes.byref(console_mode)):
        return bool(kernel32.SetConsoleMode(stdout_handle, console_mode.value | 0x0004))
    return False


def format_terminal_status(
    teleop: KeyboardTeleop, *, color: bool = True, display_state: str = "",
    link_connected: bool = False, telemetry: dict | None = None,
) -> str:
    reset = "\033[0m" if color else ""
    red = "\033[31m" if color else ""
    green = "\033[32m" if color else ""
    yellow = "\033[33m" if color else ""
    magenta = "\033[35m" if color else ""
    cyan = "\033[36m" if color else ""
    if teleop.deploy_live:
        reported = (telemetry or {}) if link_connected else {}
        hint = reported.get("entry_hint", "等待仿真反馈")
        actual = reported.get("state", "--")
        commands = "速度、转向和腿长指令待接收"
        if all(key in reported for key in ("vx", "wz", "height")):
            commands = (f"速度 {reported['vx']:+.2f} m/s    转向 {reported['wz']:+.2f} rad/s"
                        f"    腿长 {reported['height'] * 1000:.0f} mm")
        return "\n".join((
            "",
            "  V3 3000  |  MuJoCo 实车逻辑仿真",
            "  按 2 收腿，松开移动和高度键，看到 READY 再按 3",
            "  过早上拨后，重新按 2 收稳再按 3",
            "",
            "  0 卸力    2 PREPARE    3 RL    X 退出",
            "  W/S 前后    A/D 左右    T/G 升降",
            "",
            f"  请求档位 {teleop.state}    实际档位 {cyan}{actual}{reset}",
            f"  接管提示 {green if hint.startswith('READY') else yellow}{hint}{reset}",
            f"  {commands}",
            "",
        ))
    if teleop.control_mode == 0:
        control_mode = f"{green}Step Mode{reset}"
    else:
        rate_mode = "Rate-based" if teleop.use_rate else "Instant"
        control_mode = f"{green}Continuous Mode{reset} ({rate_mode})"
    link_color = green if link_connected else red
    link_text = "CONNECTED" if link_connected else "WAITING FOR MUJOCO"

    shown_state = display_state or teleop.state
    state_keys = {"IDLE": "0", "RECOVERY": "1", "PREPARE": "2", "RL": "3"}
    state_suffix = f" (key {state_keys[shown_state]})" if shown_state in state_keys else ""
    yaw_rate = teleop.spin_wz if teleop.spin else teleop.wz
    lines = [
        "",
        "  -------------------------------------------------------",
        "              Keyboard Teleoperation Control",
        "",
        f"  Control Mode: {control_mode}",
        f"  MuJoCo UDP: {link_color}{link_text}{reset}",
        "  -------------------------------------------------------",
        "  Movement Control          Height Control        Other",
        "",
        "        w                         t",
        "      a s d                     g",
        "        x",
        "",
        "  w/s: lin_vel_x    a/d: yaw rate     t/g: height",
        "  Space: jump   r: reset height   x: exit",
        "  0/1/2/3: state  0=IDLE  1=RECOVERY  2=PREPARE  3=RL",
        "  P: random fall pose + RECOVERY",
        "  I: Isaac-style airborne random pose + normal RL commands (Holepass-v2)",
        "  J: JUMP55 (0.55 m)   Space: JUMP80 (0.80 m)",
        "  K: fixed low-posture mode (no RL; W/S move, A/D turn)",
        "  -------------------------------------------------------",
    ]
    if teleop.height_rate > 0.0:
        lines.append(f"  Hold T/G: height target changes at {teleop.height_rate:.2f} m/s.")
    lines.extend([
        f"{'  lin_vel_x:':<16} {magenta}{teleop.vx:+.2f}{reset}    max: {red}{teleop.max_vx:.2f}{reset}",
        f"{'  ang_vel_z:':<16} {magenta}{yaw_rate:+.2f}{reset}    max: {red}{teleop.max_wz:.2f}{reset}",
        f"{'  height:':<16} {yellow}{teleop.height:.2f}{reset}  range: {cyan}{teleop.min_height:.2f}{reset} - {cyan}{teleop.max_height:.2f}{reset}",
    ])
    if teleop.spin_rate != 0.0:
        lines.append(f"  b: spin {'ON' if teleop.spin else 'OFF'}  ({teleop.spin_rate:.2f} rad/s)")
    lines.append(f"{'  state:':<18} {green}{shown_state}{reset}{state_suffix}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deploy-live", action="store_true", help="V3 实车档位和摇杆仿真")
    parser.add_argument("--params-file", type=Path, default=PARAMETER_FILE)
    parser.add_argument("--height-rate-in-continuous-mode", type=float, default=0.15)
    parser.add_argument("--min-height", type=float, default=0.18)
    parser.add_argument("--max-height", type=float, default=0.42)
    args = parser.parse_args()
    if args.min_height > args.max_height:
        parser.error("--min-height must not exceed --max-height")

    if sys.platform != "win32":
        raise RuntimeError("此键盘输入适配器面向 Windows。")

    parameters = load_keyboard_parameters(args.params_file)
    parameters.update(
        height_rate_in_continuous_mode=args.height_rate_in_continuous_mode,
        min_height=args.min_height,
        max_height=args.max_height,
    )
    parameters["max_ang_vel_z"] = min(float(parameters["max_ang_vel_z"]), math.pi)
    teleop = KeyboardTeleop(parameters, deploy_live=args.deploy_live)
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 37212))
    udp.setblocking(False)
    simulation_address = ("127.0.0.1", 37211)
    sim_time = 0.0
    base_z = 0.205
    base_vz = 0.0
    base_vz_slope = 0.0
    wheel_has_contact = False
    display_state = teleop.state
    telemetry = {}
    last_telemetry_wall = 0.0
    clock = time.perf_counter if args.deploy_live else time.monotonic
    last_wall = clock()
    next_send = last_wall
    last_packet = 0.0
    terminal_ui = sys.stdout.isatty()
    if terminal_ui:
        terminal_ui = enable_windows_ansi_output()
    if not terminal_ui:
        print("Windows keyboard_teleop 已启动。它通过 UDP 连接独立运行的 MuJoCo 终端。")
        if args.deploy_live:
            print("按 2 收腿，松开移动和高度键，看到 READY 再按 3。按 0 卸力，X 退出。")
        else:
            print("先启动仿真终端。按 0/1/2/3 切换状态，W/S、A/D、T/G 控制移动和高度，X 退出。")
    last_text_status = 0.0

    try:
        while True:
            now = clock()
            dt = min(max(now - last_wall, 0.0), 0.05)
            last_wall = now
            while True:
                try:
                    payload, _ = udp.recvfrom(2048)
                except BlockingIOError:
                    break
                except ConnectionResetError:
                    # Windows reports ICMP Port Unreachable as WSAECONNRESET on UDP.
                    # The simulator may be starting or may have just closed, so keep polling.
                    break
                try:
                    telemetry = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                sim_time = float(telemetry.get("sim_time", sim_time))
                base_z = float(telemetry.get("base_z", base_z))
                base_vz = float(telemetry.get("base_vz", base_vz))
                base_vz_slope = float(telemetry.get("base_vz_slope", base_vz_slope))
                wheel_has_contact = bool(telemetry.get("wheel_contact", wheel_has_contact))
                display_state = str(telemetry.get("state", display_state))
                last_telemetry_wall = now
                if telemetry.get("closed", False):
                    print("MuJoCo 终端已关闭。")
                    return

            teleop.update(read_keys(user32), dt, sim_time=sim_time,
                          base_z=base_z, base_vz=base_vz, base_vz_slope=base_vz_slope,
                          wheel_contact=wheel_has_contact)
            if args.deploy_live or now - last_packet >= 0.05:
                packet = teleop.command_packet(sim_time)
                udp.sendto(json.dumps(packet, separators=(",", ":")).encode("utf-8"), simulation_address)
                last_packet = now
                link_connected = now - last_telemetry_wall <= 0.5
                if terminal_ui:
                    sys.stdout.write(
                        "\033[2J\033[H" + format_terminal_status(
                            teleop, display_state=display_state, link_connected=link_connected,
                            telemetry=telemetry,
                        )
                    )
                    sys.stdout.flush()
                elif now - last_text_status >= 0.5:
                    print(format_terminal_status(
                        teleop, color=False, display_state=display_state,
                        link_connected=link_connected, telemetry=telemetry,
                    ))
                    last_text_status = now
            if teleop.exit_requested:
                packet = teleop.command_packet(sim_time)
                udp.sendto(json.dumps(packet, separators=(",", ":")).encode("utf-8"), simulation_address)
                break
            if args.deploy_live:
                next_send += 0.02
                current = clock()
                if next_send <= current:
                    next_send = current + 0.02
                time.sleep(next_send - current)
            else:
                time.sleep(0.02)
    finally:
        udp.close()
        print("\nWindows keyboard_teleop 已退出。")


if __name__ == "__main__":
    main()
