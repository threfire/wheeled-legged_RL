"""Run the Holepass-leg v2 3v3 scene with a C, ONNX, or STM32 policy on Windows."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
import ctypes
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import socket
import shutil
import subprocess
import sys
import tempfile
import time

import mujoco
import mujoco.viewer
import numpy as np
from keyboard_teleop import KeyboardTeleop, load_keyboard_parameters


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "mjcf" / "holepassleg_v2_map.xml"
DEFAULT_ONNX_PATH = (
    ROOT.parent
    / "mujoco_3v3_deployment"
    / "src"
    / "controllers"
    / "template_ros2_controller"
    / "policy"
    / "parallel"
    / "holepassleg-v2-2500-mjump.onnx"
)
POLICY_SOURCE = ROOT / "policy" / "policy.c"
POLICY_HEADER = ROOT / "policy" / "policy.h"
BUILD_DIR = Path(tempfile.gettempdir()) / "holepassleg_v2_windows_policy"
PHYSICS_DT = 0.002
POLICY_DT = 0.02
LEG_NAMES = (
    "left_front1_joint",
    "left_rear1_joint",
    "right_front1_joint",
    "right_rear1_joint",
)
LOW_POSTURE_TARGETS = (2.1148, 0.6590, 2.1148, 0.6590)
WHEEL_NAMES = ("left_wheel_joint", "right_wheel_joint")
SPRING_NAMES = ("left_spring2_joint", "right_spring2_joint")


def build_policy() -> ctypes.CDLL:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    build_source = BUILD_DIR / "policy.c"
    build_header = BUILD_DIR / "policy.h"
    if not build_source.exists() or build_source.read_bytes() != POLICY_SOURCE.read_bytes():
        shutil.copy2(POLICY_SOURCE, build_source)
    if not build_header.exists() or build_header.read_bytes() != POLICY_HEADER.read_bytes():
        shutil.copy2(POLICY_HEADER, build_header)
    source_digest = hashlib.sha256(build_source.read_bytes() + build_header.read_bytes()).hexdigest()[:16]
    policy_library = BUILD_DIR / f"policy_{source_digest}.dll"
    if not policy_library.exists():
        candidates = [
            os.environ.get("CC", ""),
            r"C:\msys64\ucrt64\bin\gcc.exe",
            r"C:\msys64\mingw64\bin\gcc.exe",
            "gcc",
        ]
        compiler = next((item for item in candidates if item and (Path(item).is_file() or item == "gcc")), None)
        if compiler is None:
            raise RuntimeError("找不到 GCC，请安装 MSYS2 UCRT64 并将 C:\\msys64\\ucrt64\\bin 加入 PATH。")
        compiler_environment = os.environ.copy()
        compiler_environment["PATH"] = str(Path(compiler).resolve().parent) + os.pathsep + compiler_environment.get("PATH", "")
        compilation = subprocess.run(
            [compiler, "-O3", "-shared", "-o", str(policy_library), str(build_source), "-lm"],
            capture_output=True,
            text=True,
            env=compiler_environment,
        )
        if compilation.returncode != 0:
            raise RuntimeError(
                f"GCC failed to build the policy DLL (exit={compilation.returncode}).\n"
                f"stdout={compilation.stdout}\nstderr={compilation.stderr}"
            )

    library = ctypes.CDLL(str(policy_library))
    library.policy_predict.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    library.policy_predict.restype = None
    return library


def build_onnx_policy(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX 策略模型不存在: {model_path}")
    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("ONNX 推理需要在 mujoco Conda 环境安装 onnxruntime。") from error

    runtime = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = runtime.get_inputs()
    if len(inputs) != 1:
        raise RuntimeError(f"预期 ONNX 模型只有一个输入，实际为 {len(inputs)} 个。")
    input_name = inputs[0].name

    def predict(observation: np.ndarray) -> np.ndarray:
        result = runtime.run(None, {input_name: np.asarray(observation, dtype=np.float32).reshape(1, 35)})[0]
        action = np.asarray(result, dtype=np.float32).reshape(-1)
        if action.size != 6:
            raise RuntimeError(f"预期 ONNX 策略输出 6 维动作，实际为 {action.size} 维。")
        return action

    return predict


def joint_addresses(model: mujoco.MjModel, names: tuple[str, ...]) -> list[tuple[int, int]]:
    addresses = []
    for name in names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(f"MJCF 缺少关节 {name}")
        addresses.append((int(model.jnt_qposadr[joint_id]), int(model.jnt_dofadr[joint_id])))
    return addresses


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def wheel_contact(model, data) -> bool:
    wheel_ids = {
        model.geom(name).id
        for name in ("left_wheel_link_collision", "right_wheel_link_collision")
    }
    contacted = {
        geom_id
        for index in range(data.ncon)
        for geom_id in (data.contact[index].geom1, data.contact[index].geom2)
        if geom_id in wheel_ids
    }
    return contacted == wheel_ids


class JumpPortMonitor:
    """Record UDP traffic continuously and detailed physics around each jump."""

    JUMP_STATES = {"JUMP", "HIGH_TUCK"}

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate = path
        suffix = 1
        while candidate.exists():
            candidate = path.with_name(f"{path.stem}_{suffix}{path.suffix}")
            suffix += 1
        self.path = candidate
        self.file = candidate.open("x", encoding="utf-8", newline="\n")
        self.pre_samples = deque(maxlen=50)
        self.last_pre_sample_time = float("-inf")
        self.event_id = 0
        self.capturing = False
        self.post_samples = 0
        self.pending_records = 0
        self.last_flush_wall = time.monotonic()
        self._write({
            "type": "monitor_start",
            "wall_time": time.time(),
            "udp_rx_port": 37211,
            "udp_tx_port": 37212,
            "physics_sample_hz_during_jump": round(1.0 / PHYSICS_DT),
            "pre_roll_seconds": 1.0,
            "post_roll_seconds": 1.0,
        }, flush=True)

    def _write(self, record: dict, *, flush: bool = False) -> None:
        self.file.write(json.dumps(record, separators=(",", ":"), allow_nan=True) + "\n")
        self.pending_records += 1
        now = time.monotonic()
        if flush or self.pending_records >= 100 or now - self.last_flush_wall >= 0.5:
            self.file.flush()
            self.pending_records = 0
            self.last_flush_wall = now

    def log_udp(self, direction: str, port: int, wall_time: float, packet: dict) -> None:
        self._write({
            "type": "udp_packet",
            "direction": direction,
            "port": port,
            "wall_time_monotonic": wall_time,
            "packet": packet,
        })

    def log_simulation_reset(
        self, wall_time: float, previous_sim_time: float, sim_time: float
    ) -> None:
        if self.capturing:
            self._write({
                "type": "jump_event_interrupted",
                "event_id": self.event_id,
                "reason": "simulation_reset",
                "wall_time_monotonic": wall_time,
                "sim_time": sim_time,
            }, flush=True)
            self.capturing = False
        self.pre_samples.clear()
        self.last_pre_sample_time = float("-inf")
        self.post_samples = 0
        self._write({
            "type": "simulation_reset",
            "wall_time_monotonic": wall_time,
            "previous_sim_time": previous_sim_time,
            "sim_time": sim_time,
        }, flush=True)

    def should_sample_physics(self, state: str, sim_time: float) -> bool:
        return (self.capturing or state in self.JUMP_STATES or
                sim_time - self.last_pre_sample_time >= 0.02)

    def observe_physics(self, sample: dict) -> None:
        state = str(sample["state"])
        if self.capturing:
            phase = "jump" if state in self.JUMP_STATES else "post"
            self._write({"type": "physics_sample", "event_id": self.event_id,
                         "phase": phase, **sample})
            if state in self.JUMP_STATES:
                self.post_samples = 0
            else:
                self.post_samples += 1
                if self.post_samples >= round(1.0 / PHYSICS_DT):
                    self._write({
                        "type": "jump_event_end",
                        "event_id": self.event_id,
                        "wall_time_monotonic": sample["wall_time_monotonic"],
                        "sim_time": sample["sim_time"],
                        "state": state,
                    }, flush=True)
                    self.capturing = False
                    self.pre_samples.clear()
            return

        if state in self.JUMP_STATES:
            self.event_id += 1
            self._write({
                "type": "jump_event_start",
                "event_id": self.event_id,
                "wall_time_monotonic": sample["wall_time_monotonic"],
                "sim_time": sample["sim_time"],
                "state": state,
            }, flush=True)
            for pre_sample in self.pre_samples:
                self._write({"type": "physics_sample", "event_id": self.event_id,
                             "phase": "pre", **pre_sample})
            self._write({"type": "physics_sample", "event_id": self.event_id,
                         "phase": "jump", **sample}, flush=True)
            self.capturing = True
            self.post_samples = 0
            return

        if sample["sim_time"] - self.last_pre_sample_time >= 0.02:
            self.pre_samples.append(sample)
            self.last_pre_sample_time = sample["sim_time"]

    def close(self) -> None:
        if not self.file.closed:
            if self.capturing:
                self._write({
                    "type": "jump_event_interrupted",
                    "event_id": self.event_id,
                    "wall_time": time.time(),
                }, flush=True)
            self._write({"type": "monitor_stop", "wall_time": time.time()}, flush=True)
            self.file.close()


def check_symmetric_leg_mapping() -> tuple[np.ndarray, np.ndarray]:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    enable_leg_self_collision(model)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("holepassleg_v2_neutral").id)
    mujoco.mj_forward(model, data)
    leg = joint_addresses(model, LEG_NAMES)
    springs = joint_addresses(model, SPRING_NAMES)
    targets = 0.5 * np.array((0.5, -0.5, 0.5, -0.5))
    for _ in range(1000):
        for index, (qpos, dof) in enumerate(leg):
            data.qfrc_applied[dof] = clamp(
                60.0 * (targets[index] - data.qpos[qpos]) - 2.0 * data.qvel[dof], -40.0, 40.0)
        for qpos, dof in springs:
            position = clamp(float(data.qpos[qpos]), -0.0018239155, 0.0675470485)
            ratio = (position + 0.0018239155) / 0.069371
            data.qfrc_applied[dof] = 600.0 - 200.0 * ratio - 50.0 * data.qvel[dof]
        mujoco.mj_step(model, data)
    base_id = model.body("base_link").id
    base_rotation = data.xmat[base_id].reshape(3, 3)
    wheel_offsets = np.array([
        base_rotation.T @ (data.xpos[model.body(f"{side}_wheel_link").id] - data.xpos[base_id])
        for side in ("left", "right")
    ])
    difference = wheel_offsets[0, (0, 2)] - wheel_offsets[1, (0, 2)]
    if np.max(np.abs(difference)) > 0.02:
        raise RuntimeError(
            "Symmetric policy leg commands produced asymmetric wheel positions; check policy joint order"
        )
    return wheel_offsets[:, (0, 2)], difference


class GimbalController:
    """Keep the gimbal level and make the chassis follow its yaw command."""

    def __init__(self, model, data):
        self.model = model
        self.pitch_joint = model.joint("pitch_joint").id
        self.pitch_dof = int(model.jnt_dofadr[self.pitch_joint])
        self.yaw_dof = int(model.jnt_dofadr[model.joint("yaw_joint").id])
        self.body = model.body("pitch_link").id
        self.yaw_body = model.jnt_bodyid[model.joint("yaw_joint").id]
        base_rotation = data.xmat[model.body("base_link").id].reshape(3, 3)
        self.forward_local = data.xmat[self.body].reshape(3, 3).T @ base_rotation[:, 0]
        self.velocity = np.zeros(6)
        self.heading_target = None
        self.previous_yaw_command = 0.0
        self.yaw_stop = None
        self.chassis_yaw_command = 0.0

    def reset(self, data):
        rotation = data.xmat[self.yaw_body].reshape(3, 3)
        self.heading_target = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        self.previous_yaw_command = 0.0
        self.yaw_stop = None
        self.chassis_yaw_command = 0.0

    def elevation(self, data):
        forward = data.xmat[self.body].reshape(3, 3) @ self.forward_local
        return math.atan2(float(forward[2]), math.hypot(float(forward[0]), float(forward[1])))

    def apply(self, data, yaw_command: float = 0.0):
        yaw_command = clamp(float(yaw_command), -math.pi, math.pi)
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                self.body, self.velocity, 0)
        pitch_rate = float(self.velocity[:3] @ data.xaxis[self.pitch_joint])
        torque = -50.0 * self.elevation(data) - 1.5 * pitch_rate + data.qfrc_bias[self.pitch_dof]
        data.qfrc_applied[self.pitch_dof] = clamp(torque, -10.0, 10.0)

        rotation = data.xmat[self.yaw_body].reshape(3, 3)
        heading = math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))
        if self.heading_target is None:
            self.heading_target = heading
        mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY,
                                self.yaw_body, self.velocity, 0)
        heading_projection_sq = float(rotation[0, 0] ** 2 + rotation[1, 0] ** 2)
        heading_rate = (
            float(self.velocity[2]) - float(rotation[2, 0]) *
            float(rotation[0, 0] * self.velocity[0] + rotation[1, 0] * self.velocity[1]) /
            heading_projection_sq
            if heading_projection_sq > 1.0e-6 else float(self.velocity[2])
        )
        if yaw_command != 0.0:
            if self.yaw_stop is not None:
                self.heading_target = heading
                self.yaw_stop = None
        elif self.previous_yaw_command != 0.0:
            duration = max(0.10, 1.5 * abs(heading_rate) / 18.0)
            self.yaw_stop = (float(data.time), heading_rate, duration)
        self.previous_yaw_command = yaw_command

        target_speed = yaw_command
        target_acceleration = 0.0
        if self.yaw_stop is not None:
            stop_time, stop_speed, stop_duration = self.yaw_stop
            progress = clamp((float(data.time) - stop_time) / stop_duration, 0.0, 1.0)
            progress_sq = progress * progress
            target_speed = stop_speed * (1.0 - progress_sq * (3.0 - 2.0 * progress))
            target_acceleration = -6.0 * stop_speed / stop_duration * progress * (1.0 - progress)
            if progress >= 1.0 and abs(heading_rate) <= 0.02:
                self.heading_target = heading
                self.yaw_stop = None
        elif target_speed != 0.0:
            heading_error = math.remainder(self.heading_target - heading, 2.0 * math.pi)
            lead = heading_error + target_speed * float(self.model.opt.timestep)
            self.heading_target = math.remainder(heading + clamp(lead, -0.4, 0.4), 2.0 * math.pi)

        heading_error = (0.0 if self.yaw_stop is not None else
                         math.remainder(self.heading_target - heading, 2.0 * math.pi))
        # Python exposes MuJoCo's packed mass matrix as M. The dof address
        # indexes its diagonal entry, matching the C++ bridge's qM lookup.
        yaw_inertia = float(data.M[self.model.dof_Madr[self.yaw_dof]])
        yaw_torque = (20.0 * heading_error + (target_speed - heading_rate)
                      + yaw_inertia * target_acceleration)
        data.qfrc_applied[self.yaw_dof] = clamp(yaw_torque, -2.0, 2.0)

        # The policy steers the chassis from the requested yaw rate. Add the
        # measured chassis-to-gimbal offset as the reference bridge does.
        relative_yaw = math.remainder(float(data.qpos[self.model.jnt_qposadr[
            self.model.joint("yaw_joint").id]]), 2.0 * math.pi)
        self.chassis_yaw_command = clamp(
            target_speed + 0.08 * target_acceleration + 6.0 * relative_yaw,
            -2.0 * math.pi, 2.0 * math.pi,
        )
        return self.chassis_yaw_command


LEG_COLLISION_BODIES = (
    "left_thigh_link", "left_calf_link", "left_ternary_link", "left_coupler_link",
    "left_upper_link", "left_rocker_link", "left_gas_spring_front_link",
    "left_gas_spring_rear_link", "left_wheel_link",
    "right_thigh_link", "right_calf_link", "right_ternary_link", "right_coupler_link",
    "right_upper_link", "right_rocker_link", "right_gas_spring_front_link",
    "right_gas_spring_rear_link", "right_wheel_link",
)


def enable_leg_self_collision(model) -> int:
    """Enable leg-link contacts and reject models with collision filters."""
    if int(model.nexclude) != 0:
        raise RuntimeError(
            f"MJCF contains {int(model.nexclude)} explicit contact exclusions; "
            "leg self-collision requires an exclusion-free model."
        )
    filter_parent_bit = int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)
    if not (int(model.opt.disableflags) & filter_parent_bit):
        raise RuntimeError(
            "MJCF still filters contacts between parent and child bodies; "
            "disable filterparent to enable connected leg-link contacts."
        )
    body_ids = {model.body(name).id for name in LEG_COLLISION_BODIES}
    changed = 0
    for geom_id in range(model.ngeom):
        if int(model.geom_bodyid[geom_id]) in body_ids:
            # All robot geoms use contype=1, conaffinity=2 in the source MJCF.
            # Add bit 1 at the geom and body levels so broadphase and narrowphase
            # both admit robot-to-robot contacts.
            model.geom_conaffinity[geom_id] |= 1
            changed += 1
    for body_id in body_ids:
        model.body_conaffinity[body_id] |= 1
    if changed == 0:
        raise RuntimeError("MJCF 中没有找到腿部连杆碰撞网格。")
    return changed


def run_headless_smoke() -> None:
    if LEG_NAMES != (
        "left_front1_joint", "left_rear1_joint", "right_front1_joint", "right_rear1_joint"
    ):
        raise RuntimeError("Policy leg observation and action order differs from Holepass-v2 training")
    symmetric_wheels, _ = check_symmetric_leg_mapping()
    source_parameters = load_keyboard_parameters()
    if source_parameters["control_mode"] != 1 or not source_parameters["use_rate_in_continuous_mode"]:
        raise RuntimeError("Keyboard teleop YAML did not load the deployment continuous-control settings")
    continuous = KeyboardTeleop({**source_parameters, "height_rate_in_continuous_mode": 0.15})
    for index in range(10):
        continuous.update({"w": True}, 0.05, sim_time=index * 0.05,
                          base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if abs(continuous.vx - 1.0) > 1.0e-6:
        raise RuntimeError("Deployment keyboard forward acceleration rate was not preserved")
    for index in range(2):
        continuous.update({}, 0.05, sim_time=0.5 + index * 0.05,
                          base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if abs(continuous.vx) > 1.0e-6:
        raise RuntimeError("Deployment keyboard release deceleration was not preserved")
    stepped = KeyboardTeleop({**source_parameters, "control_mode": 0})
    stepped.update({"w": True}, 0.002, sim_time=0.0, base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    stepped.update({"w": True}, 0.002, sim_time=0.002, base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if abs(stepped.vx - float(source_parameters["lin_vel_x_step"])) > 1.0e-6:
        raise RuntimeError("Deployment keyboard step-mode key repeat changed the configured step size")
    for key, expected_state in (("p", "RECOVERY"), ("i", "RL"), ("j", "JUMP"),
                                ("k", "LOW_POSTURE"), (" ", "JUMP")):
        key_test = KeyboardTeleop(source_parameters)
        key_test.update({key: True}, PHYSICS_DT, sim_time=0.0,
                        base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
        if key_test.state != expected_state:
            raise RuntimeError(f"Deployment keyboard key {key!r} no longer selects {expected_state}")
    jump_test = KeyboardTeleop(source_parameters)
    jump_test.update({" ": True}, 0.02, sim_time=0.0,
                     base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if jump_test.height != 0.80:
        raise RuntimeError("Deployment jump push height changed")
    j_jump_test = KeyboardTeleop(source_parameters)
    j_jump_test.update({"j": True}, 0.02, sim_time=0.0,
                       base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if j_jump_test.height != 0.55:
        raise RuntimeError("Deployment J key no longer matches the Ubuntu JUMP55 command")
    j_jump_test.update({}, 0.02, sim_time=0.10,
                       base_z=0.3, base_vz=0.60, base_vz_slope=0.0)
    j_jump_test.update({}, 0.02, sim_time=0.12,
                       base_z=0.3, base_vz=0.50, base_vz_slope=0.0)
    if j_jump_test.state != "JUMP" or j_jump_test.height != 0.17:
        raise RuntimeError("Deployment J jump did not enter the flight phase")
    jump_test.update({}, 0.02, sim_time=0.10,
                     base_z=0.3, base_vz=0.60, base_vz_slope=0.0)
    jump_test.update({}, 0.02, sim_time=0.12,
                     base_z=0.3, base_vz=0.50, base_vz_slope=0.0)
    if jump_test.state != "JUMP" or jump_test.height != 0.17:
        raise RuntimeError("Deployment jump flight phase ended before touchdown")
    jump_test.update({}, 0.02, sim_time=0.20,
                     base_z=0.2, base_vz=0.0, base_vz_slope=0.0, wheel_contact=True)
    if jump_test.state != "RL" or jump_test.height != 0.20:
        raise RuntimeError("Deployment jump landing phase did not begin at wheel contact")
    for index in range(11):
        jump_test.update({}, 0.02, sim_time=0.22 + index * 0.02,
                         base_z=0.2, base_vz=0.0, base_vz_slope=0.0, wheel_contact=True)
    if jump_test.height != jump_test.default_height:
        raise RuntimeError("Deployment jump landing did not restore the previous height")
    pose_test = KeyboardTeleop(source_parameters)
    pose_test.update({"p": True}, PHYSICS_DT, sim_time=0.0,
                     base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if not pose_test.consume_recovery_pose():
        raise RuntimeError("Deployment P key did not request the recovery pose")
    pose_test = KeyboardTeleop(source_parameters)
    pose_test.update({"i": True}, PHYSICS_DT, sim_time=0.0,
                     base_z=0.2, base_vz=0.0, base_vz_slope=0.0)
    if not pose_test.consume_airborne_pose():
        raise RuntimeError("Deployment I key did not request the airborne pose")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.sendto(json.dumps(continuous.command_packet(0.6)).encode("utf-8"), receiver.getsockname())
        received, _ = receiver.recvfrom(2048)
        if json.loads(received.decode("utf-8"))["state"] != continuous.state:
            raise RuntimeError("Separate-terminal keyboard UDP command transport failed")

    library = build_policy()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    enable_leg_self_collision(model)
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    leg = joint_addresses(model, LEG_NAMES)
    wheels = joint_addresses(model, WHEEL_NAMES)
    springs = joint_addresses(model, SPRING_NAMES)
    gimbal = GimbalController(model, data)
    gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    gyro_adr = int(model.sensor_adr[gyro_id])
    base_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "base_link_site")
    keyboard_parameters = load_keyboard_parameters()
    keyboard_parameters.update(height_rate_in_continuous_mode=0.15, min_height=0.17, max_height=0.50)
    teleop = KeyboardTeleop(keyboard_parameters)
    teleop.select_state("3")
    obs = np.zeros(35, dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    action_in = obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    action_out = action.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    next_policy_time = 0.0
    previous_vz = 0.0
    previous_wall = time.monotonic()

    for step in range(5000):
        sim_time = float(data.time)
        keys = {
            "w": 0 <= step < 1000,
            "s": False,
            "a": 2000 <= step < 3000,
            "d": False,
            "t": 3000 <= step < 4000,
            "g": False,
            "3": step == 0,
        }
        vz = float(data.qvel[2])
        teleop.update(keys, PHYSICS_DT, sim_time=sim_time,
                      base_z=float(data.xpos[base_id, 2]), base_vz=vz,
                      base_vz_slope=(vz - previous_vz) / PHYSICS_DT,
                      wheel_contact=wheel_contact(model, data))
        previous_vz = vz

        if sim_time + 1.0e-9 >= next_policy_time:
            obs.fill(0.0)
            obs[0:4] = (teleop.vx, 0.0, gimbal.chassis_yaw_command, teleop.height * 5.0)
            obs[4:7] = data.sensordata[gyro_adr:gyro_adr + 3] * 0.5
            rotation = data.site_xmat[base_site_id].reshape(3, 3)
            obs[7:10] = rotation.T @ np.array([0.0, 0.0, -1.0])
            obs[10:14] = [data.qpos[q] for q, _ in leg]
            obs[16:20] = [data.qvel[d] * 0.1 for _, d in leg]
            obs[20:22] = [data.qvel[d] * 0.1 for _, d in wheels]
            obs[22:28] = action
            obs[28] = 1.0
            np.clip(obs, -100.0, 100.0, out=obs)
            library.policy_predict(action_in, action_out)
            next_policy_time += POLICY_DT

        for index, (qpos, dof) in enumerate(leg):
            data.qfrc_applied[dof] = clamp(
                60.0 * (0.5 * float(action[index]) - data.qpos[qpos]) - 2.0 * data.qvel[dof], -40.0, 40.0)
        for index, (_, dof) in enumerate(wheels):
            target_velocity = 10.0 * float(action[4 + index])
            data.qfrc_applied[dof] = clamp(0.2 * (target_velocity - data.qvel[dof]), -5.0, 5.0)
        for qpos, dof in springs:
            spring_position = clamp(float(data.qpos[qpos]), -0.0018239155, 0.0675470485)
            spring_ratio = (spring_position + 0.0018239155) / 0.069371
            data.qfrc_applied[dof] = 600.0 - 200.0 * spring_ratio - 50.0 * data.qvel[dof]
        gimbal.apply(data, teleop.wz)
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(action).all():
            raise RuntimeError(f"Non-finite MuJoCo state at step {step}")

    if float(data.time) < 9.99 or teleop.height <= teleop.default_height:
        raise RuntimeError("Smoke test did not complete the simulated command sequence")
    print(f"smoke test passed: {data.time:.3f} simulated seconds, 500 Hz physics, 50 Hz policy")
    print(f"final base height: {data.xpos[base_id, 2]:.3f} m, actions: {action.tolist()}")
    print(f"symmetric leg mapping passed: wheel x/z offsets {symmetric_wheels.tolist()}")


def run_viewer_smoke() -> None:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    enable_leg_self_collision(model)
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.opt.geomgroup[3] = 1
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = data.qpos[:3]
            viewer.cam.distance = 7.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -25.0
        until = time.monotonic() + 1.0
        while viewer.is_running() and time.monotonic() < until:
            with viewer.lock():
                for _ in range(10):
                    mujoco.mj_step(model, data)
            viewer.sync()
    print("MuJoCo Windows viewer smoke test passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless-smoke", action="store_true")
    parser.add_argument("--viewer-smoke", action="store_true")
    parser.add_argument("--usb-port", help="使用 STM32 USB CDC 推理，例如 COM24")
    parser.add_argument("--policy-backend", choices=("c", "onnx"), default=None)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--jump-monitor-log", type=Path,
                        help="跳跃与 UDP 诊断日志路径，默认写入 windows_mujoco_deployment/work/")
    parser.add_argument("--no-jump-monitor", action="store_true",
                        help="关闭默认启用的 UDP 与跳跃诊断采样")
    args = parser.parse_args()
    policy_backend = args.policy_backend or ("c" if args.usb_port else "onnx")
    if args.usb_port and (args.headless_smoke or args.viewer_smoke):
        parser.error("--usb-port 用于交互仿真，请单独运行硬件 USB 测试脚本。")
    if args.usb_port and policy_backend != "c":
        parser.error("--usb-port 与 --policy-backend 不能同时指定。")
    if args.no_jump_monitor and args.jump_monitor_log:
        parser.error("--no-jump-monitor 与 --jump-monitor-log 不能同时指定。")
    if sys.platform != "win32":
        raise RuntimeError("此部署入口面向 Windows。")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if args.headless_smoke:
        run_headless_smoke()
        return
    if args.viewer_smoke:
        run_viewer_smoke()
        return

    library = None
    onnx_policy = None
    if not args.usb_port:
        if policy_backend == "onnx":
            onnx_policy = build_onnx_policy(args.onnx_model)
        else:
            library = build_policy()
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    enable_leg_self_collision(model)
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    if neutral_key < 0:
        raise RuntimeError("3v3 MJCF 缺少 holepassleg_v2_neutral 初始姿态。")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()
    gimbal = GimbalController(model, data)

    leg = joint_addresses(model, LEG_NAMES)
    wheels = joint_addresses(model, WHEEL_NAMES)
    wheel_geom_ids = {
        "left": model.geom("left_wheel_link_collision").id,
        "right": model.geom("right_wheel_link_collision").id,
    }
    springs = joint_addresses(model, SPRING_NAMES)
    gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if gyro_id < 0 or base_id < 0:
        raise RuntimeError("MJCF 缺少 base_link 或 gyro 传感器。")
    gyro_adr = int(model.sensor_adr[gyro_id])
    base_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "base_link_site")

    observation = np.zeros(35, dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    action_input = observation.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    action_output = action.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    command_socket.bind(("127.0.0.1", 37211))
    command_socket.setblocking(False)
    telemetry_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    keyboard_address = ("127.0.0.1", 37212)
    remote = {
        "state": "IDLE", "vx": 0.0, "wz": 0.0, "spin": False,
        "spin_wz": 0.0, "height": 0.22, "jump_elapsed": 0.0,
        "recovery_pose": False, "airborne_pose": False, "exit": False,
    }
    last_remote_packet_time = 0.0
    last_remote_sequence = -1
    remote_session = ""
    previous_remote_state = "IDLE"
    previous_action = np.zeros(6, dtype=np.float32)
    desired_leg = np.array([data.qpos[qpos] for qpos, _ in leg], dtype=np.float64)
    next_policy_time = data.time
    next_status_time = time.monotonic()
    last_telemetry_time = 0.0
    last_telemetry_sim_time = float(data.time)
    last_telemetry_base_vz = 0.0
    last_sync_sim_time = data.time
    last_step_sim_time = float(data.time)
    next_sync_wall_time = time.monotonic() + 0.02
    jump_monitor = None
    if not args.no_jump_monitor:
        monitor_path = args.jump_monitor_log or (
            ROOT / "work" / f"jump_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        jump_monitor = JumpPortMonitor(monitor_path)
    reset_ik = np.loadtxt(ROOT / "mjcf" / "holepassleg_v2_reset_ik.csv", delimiter=",")
    reset_ik_lengths = reset_ik[:, 0]
    rng = random.Random()

    if args.usb_port:
        backend = f"STM32 USB ({args.usb_port})"
    elif onnx_policy is not None:
        backend = f"ONNX policy ({args.onnx_model})"
    else:
        backend = "quantized C policy"
    print(f"Holepass-leg v2 3v3 Windows MuJoCo | {backend} | 500 Hz physics | 50 Hz policy")
    print("MuJoCo 仿真端已启动，等待另一个终端的 Windows keyboard_teleop。")
    print("MuJoCo 鼠标控制自由视角。请另开终端运行 run_windows_keyboard.bat。")
    print(f"模型: {MODEL_PATH}")
    if jump_monitor is not None:
        print(f"UDP 与跳跃诊断日志: {jump_monitor.path}")

    def apply_random_recovery_pose() -> None:
        data.qpos[:] = initial_qpos
        data.qvel[:] = initial_qvel
        data.qacc[:] = 0.0
        data.qacc_warmstart[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.xfrc_applied[:] = 0.0
        forward_fall = rng.random() < 0.5
        roll = rng.uniform(-0.15, 0.15)
        pitch = rng.uniform(1.20, 1.90) if forward_fall else rng.uniform(-1.90, -1.20)
        yaw = rng.uniform(-math.pi, math.pi)
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        data.qpos[2] = 0.2054393885
        data.qpos[3:7] = (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
        data.qvel[3:6] = (rng.uniform(-0.05, 0.05), rng.uniform(-0.1, 0.1), 0.0)
        mujoco.mj_forward(model, data)
        print("\n已应用随机倒地姿态，进入恢复策略。")

    def apply_airborne_pose() -> None:
        nonlocal next_policy_time
        data.qpos[:] = initial_qpos
        data.qvel[:] = initial_qvel
        data.qacc[:] = 0.0
        data.qacc_warmstart[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.xfrc_applied[:] = 0.0
        side_names = ("left", "right")
        joint_suffixes = (
            "front1_joint", "rear1_joint", "knee", "thigh_ternary",
            "ternary_coupler", "upper_rocker", "gas_spring_rear_mount", "spring2_joint",
        )
        for side_index, side in enumerate(side_names):
            length = rng.uniform(0.15, 0.35)
            leg_angle = rng.uniform(-0.7853981634, 0.7853981634)
            pose = np.array([
                np.interp(length, reset_ik_lengths, reset_ik[:, 1 + side_index * 8 + joint])
                for joint in range(8)
            ])
            pose[:2] -= leg_angle
            for joint_name, position in zip(joint_suffixes, pose):
                joint_id = mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{joint_name}"
                )
                data.qpos[model.jnt_qposadr[joint_id]] = position
        roll = rng.uniform(-0.1, 0.1)
        pitch = rng.uniform(-0.2, 0.2)
        yaw = rng.uniform(-math.pi, math.pi)
        cr, sr = math.cos(roll / 2), math.sin(roll / 2)
        cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
        cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
        data.qpos[2] = 0.38 + rng.uniform(0.12, 0.42)
        data.qpos[3:7] = (
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
        data.qvel[:3] = (rng.uniform(-2.5, 2.5), rng.uniform(-0.5, 0.5), 0.0)
        data.qvel[3:6] = (rng.uniform(-0.05, 0.05), rng.uniform(-0.1, 0.1), rng.uniform(-0.5, 0.5))
        for joint_name in ("left_front1_joint", "left_rear1_joint", "right_front1_joint", "right_rear1_joint"):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            data.qvel[model.jnt_dofadr[joint_id]] = 0.0
        mujoco.mj_forward(model, data)
        previous_action[:] = 0.0
        desired_leg[:] = [data.qpos[qpos] for qpos, _ in leg]
        next_policy_time = data.time
        print("\n已应用 Holepass-v2 IK 表空中姿态，恢复当前键盘命令并进入 RL。")

    policy_context = nullcontext()
    if args.usb_port:
        sys.path.insert(0, str(ROOT.parent))
        from c.holepass_usb import UsbPolicy

        policy_context = UsbPolicy(args.usb_port)
    with policy_context as usb_policy, mujoco.viewer.launch_passive(
        model, data, show_left_ui=True, show_right_ui=True
    ) as viewer:
        viewer.opt.geomgroup[3] = 1
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = data.qpos[:3]
        viewer.cam.distance = 7.0
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -25.0

        while viewer.is_running():
            wall_now = time.monotonic()
            while True:
                try:
                    payload, _ = command_socket.recvfrom(2048)
                except BlockingIOError:
                    break
                try:
                    incoming = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                incoming_session = str(incoming.get("session", ""))
                sequence = int(incoming.get("sequence", -1))
                if not incoming_session:
                    continue
                if incoming_session != remote_session:
                    remote_session = incoming_session
                    last_remote_sequence = -1
                if sequence <= last_remote_sequence:
                    continue
                last_remote_sequence = sequence
                remote.update(incoming)
                last_remote_packet_time = wall_now
                if jump_monitor is not None:
                    jump_monitor.log_udp("rx", 37211, wall_now, incoming)

            sync_viewer = False
            status_line = ""
            telemetry_state = None
            with viewer.lock():
                if data.time + 1.0e-9 < last_step_sim_time:
                    previous_sim_time = last_step_sim_time
                    mujoco.mj_resetData(model, data)
                    data.qpos[:] = initial_qpos
                    data.qvel[:] = initial_qvel
                    mujoco.mj_forward(model, data)
                    gimbal.reset(data)
                    last_sync_sim_time = float(data.time)
                    last_step_sim_time = float(data.time)
                    next_policy_time = float(data.time)
                    previous_action.fill(0.0)
                    action.fill(0.0)
                    desired_leg[:] = [data.qpos[qpos] for qpos, _ in leg]
                    previous_remote_state = ""
                    last_telemetry_time = wall_now
                    last_telemetry_sim_time = float(data.time)
                    last_telemetry_base_vz = float(data.qvel[2])
                    next_sync_wall_time = wall_now
                    if jump_monitor is not None:
                        jump_monitor.log_simulation_reset(
                            wall_now, previous_sim_time, float(data.time)
                        )

                base_vz = float(data.qvel[2])
                if wall_now - last_remote_packet_time > 0.5:
                    remote["state"] = "IDLE"
                    remote["vx"] = 0.0
                    remote["wz"] = 0.0
                    remote["spin"] = False

                if remote.get("recovery_pose"):
                    apply_random_recovery_pose()
                    remote["recovery_pose"] = False
                if remote.get("airborne_pose"):
                    apply_airborne_pose()
                    remote["airborne_pose"] = False
                    remote["state"] = "RL"
                if remote.get("exit"):
                    break

                state = str(remote["state"])
                if state != previous_remote_state and state in (
                    "RL", "RECOVERY", "JUMP", "HIGH_TUCK"
                ):
                    previous_action[:] = 0.0
                    next_policy_time = data.time
                previous_remote_state = state

                if state in ("RL", "RECOVERY", "JUMP", "HIGH_TUCK") and data.time + 1.0e-9 >= next_policy_time:
                    observation.fill(0.0)
                    if state == "RECOVERY":
                        observation[0:4] = (0.0, 0.0, 0.0, 1.50)
                    else:
                        yaw_rate = remote["spin_wz"] if remote["spin"] else gimbal.chassis_yaw_command
                        observation[0:4] = (remote["vx"], 0.0, yaw_rate, remote["height"] * 5.0)
                    observation[4:7] = data.sensordata[gyro_adr:gyro_adr + 3] * 0.5

                    rotation = data.site_xmat[base_site_id].reshape(3, 3)
                    observation[7:10] = rotation.T @ np.array([0.0, 0.0, -1.0])
                    observation[10:14] = [data.qpos[qpos] for qpos, _ in leg]
                    observation[14:16] = 0.0
                    observation[16:20] = [data.qvel[dof] * 0.1 for _, dof in leg]
                    observation[20:22] = [data.qvel[dof] * 0.1 for _, dof in wheels]
                    observation[22:28] = previous_action
                    if state == "RECOVERY":
                        observation[31] = 1.0
                    elif state in ("JUMP", "HIGH_TUCK"):
                        observation[32] = 1.0
                        observation[33] = remote["height"] * 5.0
                        observation[34] = max(0.0, float(remote["jump_elapsed"]))
                    else:
                        observation[28] = 1.0

                    np.clip(observation[:28], -100.0, 100.0, out=observation[:28])
                    if usb_policy is not None:
                        action[:] = usb_policy.predict(observation)
                    elif onnx_policy is not None:
                        action[:] = onnx_policy(observation)
                    else:
                        library.policy_predict(action_input, action_output)
                    previous_action[:] = action
                    desired_leg[:] = 0.5 * action[:4]
                    next_policy_time += POLICY_DT

                for index, (qpos, dof) in enumerate(leg):
                    if state == "IDLE":
                        desired_leg[index] = data.qpos[qpos]
                    elif state == "PREPARE":
                        error = -data.qpos[qpos]
                        desired_leg[index] += clamp(error, -PHYSICS_DT, PHYSICS_DT)
                    elif state == "LOW_POSTURE":
                        desired_leg[index] = LOW_POSTURE_TARGETS[index]
                    data.qfrc_applied[dof] = clamp(
                        60.0 * (desired_leg[index] - data.qpos[qpos]) - 2.0 * data.qvel[dof], -40.0, 40.0)

                for index, (_, dof) in enumerate(wheels):
                    if state in ("RL", "RECOVERY", "JUMP", "HIGH_TUCK"):
                        target_velocity = 10.0 * float(action[4 + index])
                    elif state == "LOW_POSTURE":
                        target_velocity = remote["vx"] * 10.0
                    else:
                        target_velocity = 0.0
                    data.qfrc_applied[dof] = clamp(0.2 * (target_velocity - data.qvel[dof]), -5.0, 5.0)

                for qpos, dof in springs:
                    position = clamp(float(data.qpos[qpos]), -0.0018239155, 0.0675470485)
                    ratio = (position + 0.0018239155) / (0.0675470485 + 0.0018239155)
                    spring_force = 600.0 + (400.0 - 600.0) * ratio
                    data.qfrc_applied[dof] = spring_force - 50.0 * data.qvel[dof]

                gimbal.apply(data, remote["wz"] if not remote["spin"] else 0.0)

                mujoco.mj_step(model, data)
                last_step_sim_time = float(data.time)
                telemetry_state = (
                    float(data.time), float(data.xpos[base_id, 2]), float(data.qvel[2]),
                    wheel_contact(model, data), state,
                )
                if (jump_monitor is not None and
                        jump_monitor.should_sample_physics(state, float(data.time))):
                    contacted_geoms = {
                        geom_id
                        for contact_index in range(data.ncon)
                        for geom_id in (data.contact[contact_index].geom1,
                                        data.contact[contact_index].geom2)
                    }
                    sample = {
                        "wall_time_monotonic": wall_now,
                        "sim_time": float(data.time),
                        "state": state,
                        "remote_session": remote_session,
                        "remote_sequence": last_remote_sequence,
                        "remote_packet_age_seconds": max(0.0, wall_now - last_remote_packet_time),
                        "command": {
                            "vx": float(remote["vx"]),
                            "wz": float(remote["wz"]),
                            "spin": bool(remote["spin"]),
                            "spin_wz": float(remote["spin_wz"]),
                            "height": float(remote["height"]),
                            "jump_elapsed": float(remote["jump_elapsed"]),
                        },
                        "base_position": data.qpos[:3].tolist(),
                        "base_quaternion": data.qpos[3:7].tolist(),
                        "base_velocity": data.qvel[:6].tolist(),
                        "base_acceleration": data.qacc[:6].tolist(),
                        "base_rotation_matrix": data.xmat[base_id].tolist(),
                        "gyro": data.sensordata[gyro_adr:gyro_adr + 3].tolist(),
                        "policy_observation": observation.tolist(),
                        "policy_action": action.tolist(),
                        "previous_action": previous_action.tolist(),
                        "legs": [
                            {
                                "name": name,
                                "position": float(data.qpos[qpos]),
                                "velocity": float(data.qvel[dof]),
                                "acceleration": float(data.qacc[dof]),
                                "target": float(target),
                                "torque": float(data.qfrc_applied[dof]),
                            }
                            for name, (qpos, dof), target in zip(LEG_NAMES, leg, desired_leg)
                        ],
                        "wheels": [
                            {
                                "name": name,
                                "position": float(data.qpos[qpos]),
                                "velocity": float(data.qvel[dof]),
                                "torque": float(data.qfrc_applied[dof]),
                            }
                            for name, (qpos, dof) in zip(WHEEL_NAMES, wheels)
                        ],
                        "wheel_contact": {
                            name: geom_id in contacted_geoms
                            for name, geom_id in wheel_geom_ids.items()
                        },
                        "contact_count": int(data.ncon),
                        "contacts": [
                            {
                                "body1": mujoco.mj_id2name(
                                    model, mujoco.mjtObj.mjOBJ_BODY,
                                    int(model.geom_bodyid[data.contact[contact_index].geom1]),
                                ),
                                "geom1_id": int(data.contact[contact_index].geom1),
                                "body2": mujoco.mj_id2name(
                                    model, mujoco.mjtObj.mjOBJ_BODY,
                                    int(model.geom_bodyid[data.contact[contact_index].geom2]),
                                ),
                                "geom2_id": int(data.contact[contact_index].geom2),
                                "distance_m": float(data.contact[contact_index].dist),
                            }
                            for contact_index in range(data.ncon)
                        ],
                    }
                    jump_monitor.observe_physics(sample)
                if data.time - last_sync_sim_time >= POLICY_DT - 1.0e-9:
                    sync_viewer = True
                    last_sync_sim_time = data.time

                if wall_now >= next_status_time:
                    status_line = (
                        f"mode={state:10s} t={data.time:7.2f}s z={data.xpos[base_id, 2]:.3f}m "
                        f"vx={remote['vx']:+.2f}m/s "
                        f"wz={(remote['spin_wz'] if remote['spin'] else remote['wz']):+.2f}rad/s "
                        f"height={remote['height']:.2f}m actions={np.array2string(action, precision=2)}"
                    )
                    next_status_time = wall_now + 0.5

            if telemetry_state is not None and wall_now - last_telemetry_time >= 0.02:
                (telemetry_sim_time, telemetry_base_z, telemetry_base_vz,
                 has_wheel_contact, telemetry_controller_state) = telemetry_state
                telemetry_dt = max(telemetry_sim_time - last_telemetry_sim_time, 1.0e-6)
                telemetry_base_vz_slope = (telemetry_base_vz - last_telemetry_base_vz) / telemetry_dt
                telemetry_record = {
                    "sim_time": telemetry_sim_time,
                    "base_z": telemetry_base_z,
                    "base_vz": telemetry_base_vz,
                    "base_vz_slope": telemetry_base_vz_slope,
                    "wheel_contact": has_wheel_contact,
                    "state": telemetry_controller_state,
                }
                telemetry = json.dumps(telemetry_record, separators=(",", ":")).encode("utf-8")
                telemetry_socket.sendto(telemetry, keyboard_address)
                if jump_monitor is not None:
                    jump_monitor.log_udp("tx", 37212, wall_now, telemetry_record)
                last_telemetry_time = wall_now
                last_telemetry_sim_time = telemetry_sim_time
                last_telemetry_base_vz = telemetry_base_vz
            if sync_viewer:
                viewer.sync()
                now = time.monotonic()
                if now < next_sync_wall_time:
                    time.sleep(next_sync_wall_time - now)
                next_sync_wall_time += POLICY_DT
            if status_line:
                print(status_line, end="\r", flush=True)

    try:
        telemetry_socket.sendto(json.dumps({"closed": True}).encode("utf-8"), keyboard_address)
    except OSError:
        pass
    if jump_monitor is not None:
        jump_monitor.close()
    command_socket.close()
    telemetry_socket.close()


if __name__ == "__main__":
    main()
