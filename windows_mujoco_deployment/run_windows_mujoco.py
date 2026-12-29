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
import xml.etree.ElementTree as ET

from mujoco.viewer import launch_passive
from wheel_drive import WheelDrive
import numpy as np
from keyboard_teleop import KeyboardTeleop, load_keyboard_parameters


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from RMUL2027_Arena import runtime as mujoco

ROBOT_DIR = (ROOT.parent / "mujoco_3v3_deployment" / "src" / "resources"
             / "robot_descriptions" / "holepassleg_v2")
MODEL_PATH = ROBOT_DIR / "mjcf" / "holepassleg_v2_map.xml"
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
HIP_PARAMS_PATH = (ROOT.parent / "source" / "agent_world" / "agent_world" / "assets"
                   / "hip_identified_params.json")
HIP_PARAMS = json.loads(HIP_PARAMS_PATH.read_text(encoding="utf-8"))
HIP_KP = float(HIP_PARAMS["pd"]["kp_Nm_per_rad"])
HIP_KD = float(HIP_PARAMS["pd"]["kd_Nm_s_per_rad"])
HIP_JOINT_PARAMS = HIP_PARAMS["joints"]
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


def remove_subtrees(root, prefixes):
    base = root.find(".//body[@name='base_link']")
    joints = list(base.iter("joint"))
    removed = set()
    for body in base.findall("body"):
        if body.get("name").startswith(prefixes):
            removed.update(e.get("name") for e in body.iter() if e.get("name"))
            base.remove(body)
    for group in (root.find("contact"), root.find("equality")):
        for pair in list(group):
            if removed.intersection(pair.attrib.values()):
                group.remove(pair)
    # 首个自由关节占七项，之后是机器人单轴关节和弹丸自由关节。
    skip = {7+i for i, j in enumerate(joints) if j.get("name") in removed}
    for key in root.findall("keyframe/key"):
        key.set("qpos", " ".join(v for i,v in enumerate(key.get("qpos").split()) if i not in skip))
    return base


def strip_armor_and_gimbal(root, armor_mass):
    """装甲已并入底盘惯性，按四面等质量点估算扣除量。"""
    base = remove_subtrees(root, ("yaw_",))
    for geom in base.findall("geom"):
        if "装甲板" in geom.get("name", ""):
            base.remove(geom)
    inertial = base.find("inertial")
    mass = float(inertial.get("mass"))
    center = np.fromstring(inertial.get("pos"), sep=" ")
    xx, yy, zz, xy, xz, yz = np.fromstring(inertial.get("fullinertia"), sep=" ")
    inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    # 取模块和支架之间的近似重心，坐标单位为米。
    points = np.array([[.25, 0, -.01], [-.25, 0, -.01], [0, .25, 0], [0, -.25, 0]])
    new_mass = mass - len(points) * armor_mass
    if not math.isfinite(armor_mass) or armor_mass <= 0 or new_mass <= 0:
        raise ValueError("请检查单面装甲组件质量")
    new_center = (mass * center - armor_mass * points.sum(axis=0)) / new_mass

    def shift(p):
        return np.eye(3) * (p @ p) - np.outer(p, p)

    inertia += mass * shift(center) - new_mass * shift(new_center)
    inertia -= armor_mass * sum(shift(p) for p in points)
    principal = np.linalg.eigvalsh(inertia)
    if principal[0] <= 0 or principal[2] > principal[0] + principal[1]:
        raise ValueError("扣除装甲后的惯量不合理，请检查装甲质量")
    inertial.set("mass", str(new_mass))
    inertial.set("pos", " ".join(map(str, new_center)))
    inertial.set("fullinertia", " ".join(map(str, inertia[[0,1,2,0,0,1], [0,1,2,1,2,2]])))


def simplify_frame(root, mass):
    """保留双腿及四台髋电机，按指定整机质量估算骨架惯性。"""
    base = remove_subtrees(root, ("chassis_roller_", "feeder_", "yaw_"))
    for geom in base.findall("geom"):
        if "8009p" not in geom.get("name", ""):
            base.remove(geom)
    for y in (-.155, .155):
        ET.SubElement(base, "geom", type="box", size=".155 .005 .068",
                      pos=f"0 {y} -.028", rgba=".42 .46 .5 1", contype="1", conaffinity="14")
    for z in (-.09, .034):
        ET.SubElement(base, "geom", type="box", size=".136 .15 .004",
                      pos=f"0 0 {z}", rgba=".12 .14 .16 1", contype="1", conaffinity="14")
    inertial = base.find("inertial")
    m = mass - sum(float(i.get("mass")) for i in base.iter("inertial") if i is not inertial)
    if not math.isfinite(m) or m <= 0:
        raise ValueError("骨架版整机质量必须大于双腿总质量")
    inertial.attrib.clear()
    # 以髋轴平面为质心，按均匀长方体估算。
    x, y, z = .31, .32, .136
    inertial.attrib.update(pos="0 0 -.028", mass=str(m), diaginertia=" ".join(
        str(m*(a*a+b*b)/12) for a,b in ((y,z),(x,z),(x,y))))


def load_scene(no_balls=False, frame_mass=None, armor_mass=None):
    if not no_balls and frame_mass is None and armor_mass is None:
        model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    else:
        # The map generator appends free balls after all robot joints.
        root = ET.parse(MODEL_PATH).getroot()
        world = root.find("worldbody")
        if frame_mass is not None:
            simplify_frame(root, frame_mass)
        elif armor_mass is not None:
            strip_armor_and_gimbal(root, armor_mass)
        balls = [b for b in world.findall("body") if no_balls and b.get("name", "").startswith("rm_ball_")]
        for ball in balls:
            world.remove(ball)
        if balls:
            for key in root.findall("keyframe/key"):
                key.set("qpos", " ".join(key.get("qpos").split()[:-7 * len(balls)]))
        root.find("compiler").set("meshdir", str(MODEL_PATH.parent / "meshes"))
        # 字符串 MJCF 没有源文件目录，场地引用须从原始地图文件解析。
        for include in root.findall("include"):
            include.set("file", (MODEL_PATH.parent / include.get("file")).resolve().as_posix())
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    for name, params in HIP_JOINT_PARAMS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise RuntimeError(f"MuJoCo model is missing identified hip joint {name}")
        dof = int(model.jnt_dofadr[joint_id])
        # The identified value is the residual armature after the CAD link
        # inertia has been accounted for. Replace the MJCF default instead of
        # adding it again, otherwise the motor inertia is double counted.
        model.dof_armature[dof] = float(params["added_armature_kg_m2"])
        model.dof_damping[dof] += float(params["viscous_friction_Nm_s_per_rad"])
        model.dof_frictionloss[dof] += float(params["coulomb_friction_Nm"])
    if frame_mass is not None:
        print(f"Bare frame: {model.body('base_link').subtreemass[0]:.3f} kg")
    elif armor_mass is not None:
        print(f"Chassis only: {model.body('base_link').subtreemass[0]:.3f} kg")
    return model


class HipResponse:
    """H 模型。延迟后的指令在一步中分两段保持，返回整步的平均力矩。"""

    def __init__(self, dt, delay, tau):
        if not (math.isfinite(dt) and dt > 0 and math.isfinite(delay) and delay >= 0
                and math.isfinite(tau) and tau > 0):
            raise ValueError("无效的髋执行器步长、延迟或时间常数")
        steps = math.floor(delay / dt)
        self.fraction = delay / dt - steps
        self.ratio = tau / dt
        self.first = -math.expm1(-self.fraction / self.ratio)
        self.second = -math.expm1(-(1.0 - self.fraction) / self.ratio)
        self.history = deque(maxlen=steps + 2)
        self.reset()

    def reset(self):
        self.history.clear()
        self.history.extend([0.0] * self.history.maxlen)
        self.end = 0.0

    def step(self, command):
        self.history.append(command)
        prev, now = self.history[0], self.history[1]
        start = self.end
        self.end += self.first * (prev - self.end)
        self.end += self.second * (now - self.end)
        # 对 tau * dy/dt + y = u 积分，状态保存终值，施力使用积分均值。
        return now + self.fraction * (prev - now) - self.ratio * (self.end - start)


class HipDrive:
    def __init__(self, model):
        xml = ET.parse(ROBOT_DIR / "xacro" / "ros2control.xacro")
        rows = {node.attrib["joint"]: node.attrib
                for node in xml.findall(".//{http://www.ros.org/wiki/xacro}drive_joint")}
        self.joints = joint_addresses(model, LEG_NAMES)
        self.axes = [HipResponse(model.opt.timestep, float(rows[name]["delay_s"]),
                                 float(rows[name]["tau_s"])) for name in LEG_NAMES]
        self.active = False

    def reset(self):
        if self.active:
            for axis in self.axes:
                axis.reset()
            self.active = False

    def apply(self, data, targets):
        self.active = True
        for i, (qpos, dof) in enumerate(self.joints):
            torque = HIP_KP * (float(targets[i]) - data.qpos[qpos]) - HIP_KD * data.qvel[dof]
            data.qfrc_applied[dof] = self.axes[i].step(clamp(torque, -40.0, 40.0))


def check_symmetric_leg_mapping(no_balls=False, frame_mass=None, armor_mass=None) -> tuple[np.ndarray, np.ndarray]:
    model = load_scene(no_balls, frame_mass, armor_mass)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("holepassleg_v2_neutral").id)
    mujoco.mj_forward(model, data)
    hips = HipDrive(model)
    springs = GasSprings(model)
    targets = 0.5 * np.array((0.5, -0.5, 0.5, -0.5))
    for _ in range(1000):
        hips.apply(data, targets)
        springs.apply(data)
        mujoco.mj_step(model, data)
    base_id = model.body("base_link").id
    base_rotation = data.xmat[base_id].reshape(3, 3)
    # CAD 轮体原点偏离转轴，会随轮子自转。与 IDLE 行程检查统一取轮轴锚点。
    wheel_offsets = np.array([
        base_rotation.T @ (data.joint(name).xanchor - data.xpos[base_id])
        for name in WHEEL_NAMES
    ])
    difference = wheel_offsets[0, (0, 2)] - wheel_offsets[1, (0, 2)]
    if np.max(np.abs(difference)) > 0.02:
        raise RuntimeError(
            "Symmetric policy leg commands produced asymmetric wheel positions; check policy joint order"
        )
    return wheel_offsets[:, (0, 2)], difference


class DirectYaw:
    """无云台时直接使用底盘角速度指令。"""
    chassis_yaw_command = 0.

    def reset(self, data):
        self.chassis_yaw_command = 0.

    def apply(self, data, yaw_command=0.):
        self.chassis_yaw_command = yaw_command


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


class GasSprings:
    """Use the same passive force curve and damping as the ROS deployment."""

    def __init__(self, model):
        self.joints = joint_addresses(model, SPRING_NAMES)
        hardware = ET.parse(ROBOT_DIR / "xacro" / "ros2control.xacro").find(".//hardware")
        params = {node.get("name"): node.text for node in hardware.iter("param")}
        self.low = float(params["gas_spring_q_min"])
        self.high = float(params["gas_spring_q_max"])
        self.force = float(params["gas_spring_force_at_q_min"])
        self.slope = (float(params["gas_spring_force_at_q_max"]) - self.force) / (self.high - self.low)
        self.damping = float(params["gas_spring_manual_viscous_damping"])
        self.friction = float(params["gas_spring_manual_static_friction"])
        self.velocity_epsilon = float(params["gas_spring_manual_velocity_epsilon"])
        if self.friction < 0 or self.velocity_epsilon <= 0:
            raise ValueError("气弹簧密封摩擦须非负，平滑速度须为正")
        for name in SPRING_NAMES:
            joint = model.joint(name)
            if not joint.limited[0] or not np.allclose(joint.range, (self.low, self.high)):
                raise ValueError(f"{name} 的 MJCF 行程与气弹簧配置不一致")

    def apply(self, data):
        for qpos, dof in self.joints:
            position = clamp(float(data.qpos[qpos]), self.low, self.high)
            velocity = data.qvel[dof]
            data.qfrc_applied[dof] = (
                self.force + self.slope * (position - self.low) - self.damping * velocity
                - self.friction * math.tanh(velocity / self.velocity_epsilon)
            )


def apply_idle(data, springs):
    # Release all motors, including wheel velocity feedback and gimbal PD.
    data.qfrc_applied.fill(0.0)
    springs.apply(data)


def check_idle_travel(model, data, springs):
    """Measure actual hip-to-wheel travel in each leg plane after motor release."""
    hips = [data.joint(f"{side}_front1_joint") for side in ("left", "right")]
    wheels = [data.joint(name) for name in WHEEL_NAMES]
    motors = LEG_NAMES + WHEEL_NAMES
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "yaw_joint") >= 0:
        motors += ("pitch_joint", "yaw_joint")
    motor_dofs = [d for _, d in joint_addresses(model, motors)]
    lengths = []
    sliders = []
    start = float(data.time)
    for _ in range(round(5.0 / PHYSICS_DT)):
        apply_idle(data, springs)
        if np.any(data.qfrc_applied[motor_dofs]):
            raise RuntimeError("IDLE 仍有电机力矩")
        mujoco.mj_step(model, data)
        for hip, wheel in zip(hips, wheels):
            delta = wheel.xanchor - hip.xanchor
            lengths.append(np.linalg.norm(delta - hip.xaxis * (delta @ hip.xaxis)))
        sliders.extend(float(data.qpos[q]) for q, _ in springs.joints)
    bounds = np.array([np.min(lengths), np.max(lengths), np.min(sliders), np.max(sliders)])
    print("IDLE 5 s: leg %.3f..%.3f mm, slider %.3f..%.3f mm" % tuple(bounds * 1000))
    if not np.isfinite(bounds).all() or data.time < start + 4.99:
        raise RuntimeError("IDLE 仿真失稳")
    # Allow 1 mm of transient compliance at the MuJoCo soft stops.
    if (bounds[0] < 0.1095 - 0.001 or bounds[1] > 0.397 + 0.001
            or bounds[2] < springs.low - 0.001 or bounds[3] > springs.high + 0.001):
        raise RuntimeError("IDLE 腿长或气弹簧行程越界超过 1 mm")


def run_headless_smoke(policy_backend, onnx_model, no_balls=False, legacy=False, frame_mass=None, armor_mass=None) -> None:
    if LEG_NAMES != (
        "left_front1_joint", "left_rear1_joint", "right_front1_joint", "right_rear1_joint"
    ):
        raise RuntimeError("Policy leg observation and action order differs from Holepass-v2 training")
    symmetric_wheels, _ = check_symmetric_leg_mapping(no_balls, frame_mass, armor_mass)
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

    library = build_policy() if policy_backend == "c" else None
    onnx_policy = build_onnx_policy(onnx_model) if policy_backend == "onnx" else None
    model = load_scene(no_balls, frame_mass, armor_mass)
    model.opt.timestep = PHYSICS_DT
    drive = WheelDrive(model, WHEEL_NAMES, legacy)
    hips = HipDrive(model)
    print("Wheel drive:", "legacy P" if drive.legacy else "identified PI | 1 kHz | 20 A")
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    leg = joint_addresses(model, LEG_NAMES)
    wheels = joint_addresses(model, WHEEL_NAMES)
    springs = GasSprings(model)
    gimbal = DirectYaw() if frame_mass is not None or armor_mass is not None else GimbalController(model, data)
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
    ball_ids = {i for i in range(model.ngeom) if model.geom(i).name.startswith("rm_ball_")}
    wheel_ids = {model.geom(f"{side}_wheel_link_collision").id: side for side in ("left", "right")}
    hits = set()
    peak_drift = 0.0
    initial_y = data.qpos[1]

    min_up = 1.0
    start_x = data.qpos[0]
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
            if onnx_policy is not None:
                action[:] = onnx_policy(obs)
            else:
                library.policy_predict(action_in, action_out)
            next_policy_time += POLICY_DT

        hips.apply(data, 0.5 * action[:4])
        for index, (_, dof) in enumerate(wheels):
            target_velocity = 10.0 * float(action[4 + index])
            data.qfrc_applied[dof] = drive.torque(index, target_velocity, float(data.qvel[dof]))
        springs.apply(data)
        gimbal.apply(data, teleop.wz)
        mujoco.mj_step(model, data)
        min_up = min(min_up, data.site_xmat[base_site_id, 8])
        if step == 999:
            print(f"2 s forward dx: {data.qpos[0]-start_x:.3f} m")
        if step < 1000:
            peak_drift = max(peak_drift, abs(data.qpos[1] - initial_y))
            for contact in data.contact:
                for wheel, ball in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                    if wheel in wheel_ids and ball in ball_ids:
                        hits.add((wheel_ids[wheel], model.geom(ball).name))
        if not np.isfinite(data.qpos).all() or not np.isfinite(action).all():
            raise RuntimeError(f"Non-finite MuJoCo state at step {step}")

    if float(data.time) < 9.99 or teleop.height <= teleop.default_height:
        raise RuntimeError("Smoke test did not complete the simulated command sequence")
    print(f"{policy_backend} smoke test passed: {data.time:.3f} simulated seconds, 500 Hz physics, 50 Hz policy")
    print(f"Peak base tilt: {math.degrees(math.acos(clamp(min_up, -1., 1.))):.2f} deg")
    print(f"final base height: {data.xpos[base_id, 2]:.3f} m, actions: {action.tolist()}")
    print(f"symmetric leg mapping passed: wheel x/z offsets {symmetric_wheels.tolist()}")
    print(f"First 2 s: {len(ball_ids)} balls, peak lateral displacement {peak_drift * 1000:.1f} mm")
    print("Wheel contacts:", sorted(hits))
    print("RL -> IDLE")
    check_idle_travel(model, data, springs)
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    print("Neutral -> IDLE")
    check_idle_travel(model, data, springs)


def set_arena_view(viewer):
    # 从红方后侧看向场内，保留出生点和第一处高地。
    viewer.opt.geomgroup[3] = 1
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = (1.85, -1.45, 0.12)
    viewer.cam.distance = 5.1
    viewer.cam.azimuth = 12.0
    viewer.cam.elevation = -42.0


def run_viewer_smoke(no_balls=False, frame_mass=None, armor_mass=None) -> None:
    model = load_scene(no_balls, frame_mass, armor_mass)
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    springs = GasSprings(model)
    with launch_passive(model, data) as viewer:
        with viewer.lock():
            set_arena_view(viewer)
        until = time.monotonic() + 1.0
        while viewer.is_running() and time.monotonic() < until:
            with viewer.lock():
                for _ in range(10):
                    apply_idle(data, springs)
                    mujoco.mj_step(model, data)
            viewer.sync()
    print("MuJoCo Windows viewer smoke test passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-wheels", action="store_true", help="使用原轮轴和速度 P 环")
    parser.add_argument("--headless-smoke", action="store_true")
    parser.add_argument("--viewer-smoke", action="store_true")
    parser.add_argument("--usb-port", help="使用 STM32 USB CDC 推理，例如 COM24")
    parser.add_argument("--policy-backend", choices=("c", "onnx"), default=None)
    parser.add_argument("--onnx-model", type=Path, default=DEFAULT_ONNX_PATH)
    parser.add_argument("--jump-monitor", action="store_true",
                        help="启用 UDP 与跳跃逐物理步诊断采样，可能降低实时仿真速度")
    parser.add_argument("--jump-monitor-log", type=Path,
                        help="启用诊断采样并指定日志路径，默认写入 windows_mujoco_deployment/work/")
    parser.add_argument("--no-jump-monitor", action="store_true",
                        help="关闭 UDP 与跳跃诊断采样，默认已关闭")
    parser.add_argument("--no-balls", action="store_true", help="移除测试弹丸，运行原始地图作为对照")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--chassis-only", type=float, nargs="?", const=.20, metavar="KG_PER_SIDE",
                          help="保留车体，移除云台和装甲，每面装甲含支架默认估算为 0.20 kg")
    variants.add_argument("--bare-frame", type=float, nargs="?", const=11., metavar="KG",
                        help="无云台简化骨架，参数为含双腿的整机质量，默认 11 kg")
    args = parser.parse_args()
    frame_mass = args.bare_frame
    armor_mass = args.chassis_only
    no_balls = args.no_balls
    policy_backend = args.policy_backend or ("c" if args.usb_port else "onnx")
    if args.usb_port and (args.headless_smoke or args.viewer_smoke):
        parser.error("--usb-port 用于交互仿真，请单独运行硬件 USB 测试脚本。")
    if args.usb_port and policy_backend != "c":
        parser.error("--usb-port 与 --policy-backend 不能同时指定。")
    if args.no_jump_monitor and (args.jump_monitor or args.jump_monitor_log):
        parser.error("--no-jump-monitor 不能与 --jump-monitor 或 --jump-monitor-log 同时指定。")
    if sys.platform != "win32":
        raise RuntimeError("此部署入口面向 Windows。")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    if args.headless_smoke:
        run_headless_smoke(policy_backend, args.onnx_model, no_balls, args.legacy_wheels, frame_mass, armor_mass)
        return
    if args.viewer_smoke:
        run_viewer_smoke(no_balls, frame_mass, armor_mass)
        return

    library = None
    onnx_policy = None
    if not args.usb_port:
        if policy_backend == "onnx":
            onnx_policy = build_onnx_policy(args.onnx_model)
        else:
            library = build_policy()
    model = load_scene(no_balls, frame_mass, armor_mass)
    model.opt.timestep = PHYSICS_DT
    drive = WheelDrive(model, WHEEL_NAMES, args.legacy_wheels)
    hips = HipDrive(model)
    print("Wheel drive:", "legacy P" if drive.legacy else "identified PI | 1 kHz | 20 A")
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    if neutral_key < 0:
        raise RuntimeError("3v3 MJCF 缺少 holepassleg_v2_neutral 初始姿态。")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()
    gimbal = DirectYaw() if frame_mass is not None or armor_mass is not None else GimbalController(model, data)

    leg = joint_addresses(model, LEG_NAMES)
    wheels = joint_addresses(model, WHEEL_NAMES)
    wheel_geom_ids = {
        "left": model.geom("left_wheel_link_collision").id,
        "right": model.geom("right_wheel_link_collision").id,
    }
    springs = GasSprings(model)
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
    if not args.no_jump_monitor and (args.jump_monitor or args.jump_monitor_log is not None):
        monitor_path = args.jump_monitor_log or (
            ROOT / "work" / f"jump_monitor_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        jump_monitor = JumpPortMonitor(monitor_path)
    reset_ik = np.loadtxt(MODEL_PATH.with_name("holepassleg_v2_reset_ik.csv"), delimiter=",")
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
    print(f"场地: RMUL 2027 3V3 | 红方补给区 | 地胶种子 {mujoco.surface(model).ground.seed}")
    if jump_monitor is not None:
        print(f"UDP 与跳跃诊断日志: {jump_monitor.path}")

    def apply_random_recovery_pose() -> None:
        drive.reset()
        hips.reset()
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
        drive.reset()
        hips.reset()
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
        from c.holepass_usb import UsbPolicy

        policy_context = UsbPolicy(args.usb_port)
    with policy_context as usb_policy, launch_passive(
        model, data, show_left_ui=True, show_right_ui=True
    ) as viewer:
        set_arena_view(viewer)

        waiting_for_start = frame_mass is not None or armor_mass is not None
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

            # 骨架无外壳支撑，首次接管前暂停，之后 IDLE 正常卸力。
            if waiting_for_start:
                if remote["state"] == "IDLE" and not remote.get("exit"):
                    viewer.sync()
                    time.sleep(POLICY_DT)
                    continue
                waiting_for_start = False
                next_sync_wall_time = wall_now + POLICY_DT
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
                    drive.reset()
                    hips.reset()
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

                if state == "IDLE":
                    desired_leg[:] = [data.qpos[qpos] for qpos, _ in leg]
                    drive.reset()
                    hips.reset()
                    apply_idle(data, springs)
                else:
                    for index, (qpos, dof) in enumerate(leg):
                        if state == "PREPARE":
                            error = -data.qpos[qpos]
                            desired_leg[index] += clamp(error, -PHYSICS_DT, PHYSICS_DT)
                        elif state == "LOW_POSTURE":
                            desired_leg[index] = LOW_POSTURE_TARGETS[index]
                    hips.apply(data, desired_leg)

                    for index, (_, dof) in enumerate(wheels):
                        if state in ("RL", "RECOVERY", "JUMP", "HIGH_TUCK"):
                            target_velocity = 10.0 * float(action[4 + index])
                        elif state == "LOW_POSTURE":
                            target_velocity = remote["vx"] * 10.0
                        else:
                            target_velocity = 0.0
                        data.qfrc_applied[dof] = drive.torque(index, target_velocity, float(data.qvel[dof]))

                    springs.apply(data)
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
