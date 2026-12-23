"""轮足机器人线性模型预测控制与 MuJoCo 验证入口。"""

from __future__ import annotations

import argparse
import ctypes
import json
import importlib.util
import csv
import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import osqp
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
PHYSICS_DT = 0.002
CONTROL_DT = 0.02
PHYSICS_STEPS_PER_CONTROL = round(CONTROL_DT / PHYSICS_DT)
LEG_NAMES = (
    "left_front1_joint",
    "left_rear1_joint",
    "right_front1_joint",
    "right_rear1_joint",
)
WHEEL_NAMES = ("left_wheel_joint", "right_wheel_joint")
SPRING_NAMES = ("left_spring2_joint", "right_spring2_joint")
STATE_SIZE = 22
INPUT_SIZE = 6


def default_model_path() -> Path:
    candidates = (
        ROOT / "windows_mujoco_deployment" / "mjcf" / "holepassleg_v2_map.xml",
        ROOT
        / "mujoco_3v3_deployment"
        / "src"
        / "resources"
        / "robot_descriptions"
        / "holepassleg_v2"
        / "mjcf"
        / "holepassleg_v2_map.xml",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("工程中找不到 holepassleg_v2_map.xml")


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


class RLNominal:
    """读取现有部署策略，给凸 MPC 提供名义动作。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        legs: list[tuple[int, int]],
        wheels: list[tuple[int, int]],
        height: float = 0.22,
    ):
        deployment = ROOT / "windows_mujoco_deployment"
        module_path = deployment / "run_windows_mujoco.py"
        spec = importlib.util.spec_from_file_location("wheelbipe_windows_policy", module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"无法加载现有部署策略：{module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(deployment))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.remove(str(deployment))
        self.library = module.build_policy()
        self.model = model
        self.legs = legs
        self.wheels = wheels
        self.height = height
        gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "base_link_site")
        if gyro_id < 0 or site_id < 0:
            raise RuntimeError("MJCF 缺少 gyro 传感器或 base_link_site")
        self.gyro_adr = int(model.sensor_adr[gyro_id])
        self.base_site_id = site_id
        self.observation = np.zeros(35, dtype=np.float32)
        self.action = np.zeros(6, dtype=np.float32)

    def predict(self, data: mujoco.MjData, previous_action: np.ndarray) -> np.ndarray:
        obs = self.observation
        obs.fill(0.0)
        obs[:4] = (0.0, 0.0, 0.0, self.height * 5.0)
        obs[4:7] = data.sensordata[self.gyro_adr : self.gyro_adr + 3] * 0.5
        rotation = data.site_xmat[self.base_site_id].reshape(3, 3)
        obs[7:10] = rotation.T @ np.array([0.0, 0.0, -1.0])
        obs[10:14] = [data.qpos[qpos] for qpos, _ in self.legs]
        obs[16:20] = [data.qvel[dof] * 0.1 for _, dof in self.legs]
        obs[20:22] = [data.qvel[dof] * 0.1 for _, dof in self.wheels]
        obs[22:28] = previous_action
        obs[28] = 1.0
        np.clip(obs, -100.0, 100.0, out=obs)
        self.library.policy_predict(
            obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.action.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return self.action.copy()


class LinearNominal:
    """由站立策略局部差分得到的 6×22 线性名义反馈。"""

    def __init__(self, state_map: "StateMap", action_reference: np.ndarray, gain: np.ndarray):
        self.state_map = state_map
        self.action_reference = action_reference.copy()
        self.gain = gain.copy()

    def predict(self, data: mujoco.MjData, previous_action: np.ndarray) -> np.ndarray:
        del previous_action
        action = self.action_reference + self.gain @ self.state_map.read(data)
        return np.clip(action, -2.0, 2.0)


def linearize_policy(
    model: mujoco.MjModel,
    policy: RLNominal,
    state_map: "StateMap",
    qpos_reference: np.ndarray,
    qvel_reference: np.ndarray,
    previous_action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """把量化策略在名义姿态附近线性化，形成可直接部署的反馈矩阵。"""
    reference_data = mujoco.MjData(model)
    reference_data.qpos[:] = qpos_reference
    reference_data.qvel[:] = qvel_reference
    mujoco.mj_forward(model, reference_data)
    action_reference = policy.predict(reference_data, previous_action)
    gain = np.empty((INPUT_SIZE, STATE_SIZE))
    for index in range(STATE_SIZE):
        epsilon = 2.0e-3 if index < 6 or 12 <= index < 16 else 2.0e-2
        actions = []
        for sign in (1.0, -1.0):
            qpos, qvel = qpos_reference.copy(), qvel_reference.copy()
            state_map.perturb(qpos, qvel, index, sign * epsilon)
            sample = mujoco.MjData(model)
            sample.qpos[:] = qpos
            sample.qvel[:] = qvel
            mujoco.mj_forward(model, sample)
            actions.append(policy.predict(sample, previous_action))
        gain[:, index] = (actions[0] - actions[1]) / (2.0 * epsilon)
    return action_reference, gain


class GimbalController:
    """保持云台前向轴水平，力矩计算沿用现有 MuJoCo 部署入口。"""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.enabled = all(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
            for name in ("pitch_joint", "yaw_joint")
        )
        if not self.enabled:
            return
        self.model = model
        self.pitch_joint = model.joint("pitch_joint").id
        self.pitch_dof = int(model.jnt_dofadr[self.pitch_joint])
        self.yaw_dof = int(model.jnt_dofadr[model.joint("yaw_joint").id])
        self.body = model.body("pitch_link").id
        base = model.body("base_link").id
        base_rotation = data.xmat[base].reshape(3, 3)
        self.forward_local = data.xmat[self.body].reshape(3, 3).T @ base_rotation[:, 0]
        self.velocity = np.zeros(6)

    def apply(self, data: mujoco.MjData) -> None:
        if not self.enabled:
            return
        forward = data.xmat[self.body].reshape(3, 3) @ self.forward_local
        elevation = math.atan2(float(forward[2]), math.hypot(float(forward[0]), float(forward[1])))
        mujoco.mj_objectVelocity(
            self.model, data, mujoco.mjtObj.mjOBJ_BODY, self.body, self.velocity, 0
        )
        pitch_rate = float(self.velocity[:3] @ data.xaxis[self.pitch_joint])
        data.qfrc_applied[self.pitch_dof] = clamp(
            -50.0 * elevation - 1.5 * pitch_rate + data.qfrc_bias[self.pitch_dof], -10.0, 10.0
        )
        data.qfrc_applied[self.yaw_dof] = clamp(-0.5 * data.qvel[self.yaw_dof], -2.0, 2.0)


def apply_nominal_forces(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    legs: list[tuple[int, int]],
    wheels: list[tuple[int, int]],
    springs: list[tuple[int, int]],
    gimbal: GimbalController,
    nominal_action: np.ndarray,
    correction: np.ndarray,
) -> None:
    data.qfrc_applied[:] = 0.0
    for index, (qpos, dof) in enumerate(legs):
        target = 0.5 * float(nominal_action[index])
        torque = 60.0 * (target - float(data.qpos[qpos])) - 2.0 * float(data.qvel[dof])
        data.qfrc_applied[dof] = clamp(torque + float(correction[index]), -40.0, 40.0)
    for index, (_, dof) in enumerate(wheels):
        target_velocity = 10.0 * float(nominal_action[4 + index])
        torque = 0.2 * (target_velocity - float(data.qvel[dof])) + float(correction[4 + index])
        data.qfrc_applied[dof] = clamp(torque, -5.0, 5.0)
    for qpos, dof in springs:
        position = clamp(float(data.qpos[qpos]), -0.0018239155, 0.0675470485)
        ratio = (position + 0.0018239155) / 0.069371
        data.qfrc_applied[dof] = 600.0 - 200.0 * ratio - 50.0 * float(data.qvel[dof])
    gimbal.apply(data)


class StateMap:
    """把 MuJoCo 状态映射为基座姿态、速度、四腿角度和轮速。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        qpos_reference: np.ndarray,
        qvel_reference: np.ndarray,
        legs: list[tuple[int, int]],
        wheels: list[tuple[int, int]],
    ):
        self.model = model
        self.qpos_reference = qpos_reference.copy()
        self.qvel_reference = qvel_reference.copy()
        self.leg_qpos = np.array([item[0] for item in legs], dtype=int)
        self.leg_dof = np.array([item[1] for item in legs], dtype=int)
        self.wheel_dof = np.array([item[1] for item in wheels], dtype=int)

    def read(self, data: mujoco.MjData) -> np.ndarray:
        position = np.empty(self.model.nv)
        mujoco.mj_differentiatePos(
            self.model, position, 1.0, self.qpos_reference, data.qpos
        )
        velocity = data.qvel - self.qvel_reference
        return np.concatenate(
            (
                position[:6],
                velocity[:6],
                position[self.leg_dof],
                velocity[self.leg_dof],
                velocity[self.wheel_dof],
            )
        )

    def perturb(self, qpos: np.ndarray, qvel: np.ndarray, index: int, amount: float) -> None:
        generalized_position = np.zeros(self.model.nv)
        if index < 6:
            generalized_position[index] = amount
            mujoco.mj_integratePos(self.model, qpos, generalized_position, 1.0)
        elif index < 12:
            qvel[index - 6] += amount
        elif index < 16:
            generalized_position[self.leg_dof[index - 12]] = amount
            mujoco.mj_integratePos(self.model, qpos, generalized_position, 1.0)
        elif index < 20:
            qvel[self.leg_dof[index - 16]] += amount
        else:
            qvel[self.wheel_dof[index - 20]] += amount


def rollout_state(
    model: mujoco.MjModel,
    state_map: StateMap,
    nominal_qpos: np.ndarray,
    nominal_qvel: np.ndarray,
    input_torque: np.ndarray,
    legs: list[tuple[int, int]],
    wheels: list[tuple[int, int]],
    springs: list[tuple[int, int]],
    gimbal: GimbalController,
    policy: RLNominal | LinearNominal | None,
    previous_action: np.ndarray,
) -> np.ndarray:
    data = mujoco.MjData(model)
    data.qpos[:] = nominal_qpos
    data.qvel[:] = nominal_qvel
    mujoco.mj_forward(model, data)
    nominal_action = (
        policy.predict(data, previous_action) if policy is not None else np.zeros(INPUT_SIZE)
    )
    for _ in range(PHYSICS_STEPS_PER_CONTROL):
        apply_nominal_forces(
            model, data, legs, wheels, springs, gimbal, nominal_action, input_torque
        )
        mujoco.mj_step(model, data)
    return state_map.read(data)


def linearize_model(
    model: mujoco.MjModel,
    state_map: StateMap,
    qpos_reference: np.ndarray,
    qvel_reference: np.ndarray,
    legs: list[tuple[int, int]],
    wheels: list[tuple[int, int]],
    springs: list[tuple[int, int]],
    gimbal: GimbalController,
    policy: RLNominal | LinearNominal | None,
    previous_action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对 20 ms MuJoCo 闭环步进作中心差分，建立局部线性预测模型。"""
    zero_input = np.zeros(INPUT_SIZE)
    drift = rollout_state(
        model,
        state_map,
        qpos_reference,
        qvel_reference,
        zero_input,
        legs,
        wheels,
        springs,
        gimbal,
        policy,
        previous_action,
    )
    A = np.empty((STATE_SIZE, STATE_SIZE))
    position_eps = 2.0e-3
    velocity_eps = 2.0e-2
    for index in range(STATE_SIZE):
        epsilon = position_eps if index < 6 or 12 <= index < 16 else velocity_eps
        plus_qpos, plus_qvel = qpos_reference.copy(), qvel_reference.copy()
        minus_qpos, minus_qvel = qpos_reference.copy(), qvel_reference.copy()
        state_map.perturb(plus_qpos, plus_qvel, index, epsilon)
        state_map.perturb(minus_qpos, minus_qvel, index, -epsilon)
        plus = rollout_state(
            model,
            state_map,
            plus_qpos,
            plus_qvel,
            zero_input,
            legs,
            wheels,
            springs,
            gimbal,
            policy,
            previous_action,
        )
        minus = rollout_state(
            model,
            state_map,
            minus_qpos,
            minus_qvel,
            zero_input,
            legs,
            wheels,
            springs,
            gimbal,
            policy,
            previous_action,
        )
        A[:, index] = (plus - minus) / (2.0 * epsilon)

    B = np.empty((STATE_SIZE, INPUT_SIZE))
    torque_eps = 0.1
    for index in range(INPUT_SIZE):
        plus_u, minus_u = zero_input.copy(), zero_input.copy()
        plus_u[index] = torque_eps
        minus_u[index] = -torque_eps
        plus = rollout_state(
            model,
            state_map,
            qpos_reference,
            qvel_reference,
            plus_u,
            legs,
            wheels,
            springs,
            gimbal,
            policy,
            previous_action,
        )
        minus = rollout_state(
            model,
            state_map,
            qpos_reference,
            qvel_reference,
            minus_u,
            legs,
            wheels,
            springs,
            gimbal,
            policy,
            previous_action,
        )
        B[:, index] = (plus - minus) / (2.0 * torque_eps)
    return A, B, drift


class ConvexMPC:
    """有限时域力矩约束凸二次规划。"""

    def __init__(
        self,
        A: np.ndarray,
        B: np.ndarray,
        drift: np.ndarray,
        horizon: int = 16,
        torque_limits: np.ndarray | None = None,
        pitch_weight: float = 450.0,
        input_weight_scale: float = 1.0,
        hip_torque_limit: float = 10.0,
        leg_position_weight: float = 18.0,
        forward_velocity_weight: float = 120.0,
        forward_position_weight: float = 12.0,
    ):
        self.A = A
        self.B = B
        self.drift = drift
        self.horizon = horizon
        self.torque_limits = (
            np.array([hip_torque_limit] * 4 + [5.0] * 2)
            if torque_limits is None
            else torque_limits
        )
        self.state_weight = np.array(
            [
                4.0, 4.0, 130.0, 6.0, 450.0, 8.0,
                18.0, 18.0, 45.0, 8.0, 90.0, 8.0,
                18.0, 18.0, 18.0, 18.0,
                0.8, 0.8, 0.8, 0.8,
                0.12, 0.12,
            ],
            dtype=float,
        )
        self.state_weight[4] = pitch_weight
        self.state_weight[12:16] = leg_position_weight
        self.state_weight[0] = forward_position_weight
        self.state_weight[6] = forward_velocity_weight
        self.input_weight = input_weight_scale * np.array([0.08] * 4 + [0.18] * 2, dtype=float)
        self.Q = np.diag(self.state_weight)
        self.R = np.diag(self.input_weight)
        self.Su = self._prediction_matrix()
        qbar = sparse.block_diag([self.Q] * (horizon - 1) + [2.0 * self.Q], format="csc")
        rbar = sparse.block_diag([self.R] * horizon, format="csc")
        dense_su = sparse.csc_matrix(self.Su)
        P = (2.0 * (dense_su.T @ qbar @ dense_su + rbar)).tocsc()
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=sparse.triu(P, format="csc"),
            q=np.zeros(INPUT_SIZE * horizon),
            A=sparse.eye(INPUT_SIZE * horizon, format="csc"),
            l=np.tile(-self.torque_limits, horizon),
            u=np.tile(self.torque_limits, horizon),
            verbose=False,
            max_iter=4000,
            eps_abs=2.0e-4,
            eps_rel=2.0e-4,
            polishing=False,
            warm_starting=True,
        )
        self.qbar = qbar
        self.last_solution = np.zeros(INPUT_SIZE * horizon)

    def _prediction_matrix(self) -> np.ndarray:
        rows = self.horizon * STATE_SIZE
        columns = self.horizon * INPUT_SIZE
        prediction = np.zeros((rows, columns))
        current = np.zeros((STATE_SIZE, columns))
        for step in range(self.horizon):
            current = self.A @ current
            current[:, step * INPUT_SIZE : (step + 1) * INPUT_SIZE] += self.B
            prediction[step * STATE_SIZE : (step + 1) * STATE_SIZE] = current
        return prediction

    def solve(self, state: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, str, float]:
        free = state.copy()
        free_trajectory = np.empty(self.horizon * STATE_SIZE)
        for step in range(self.horizon):
            free = self.A @ free + self.drift
            free_trajectory[step * STATE_SIZE : (step + 1) * STATE_SIZE] = free - target
        q = 2.0 * self.Su.T @ (self.qbar @ free_trajectory)
        self.solver.update(q=q)
        self.solver.warm_start(x=self.last_solution)
        result = self.solver.solve()
        status = str(result.info.status)
        if result.x is None or status.lower() not in ("solved", "solved inaccurate"):
            return np.zeros(INPUT_SIZE), status, float(result.info.run_time)
        self.last_solution = result.x.copy()
        return result.x[:INPUT_SIZE].copy(), status, float(result.info.run_time)


def nominal_settle(
    model: mujoco.MjModel,
    settle_seconds: float,
    legs: list[tuple[int, int]],
    wheels: list[tuple[int, int]],
    springs: list[tuple[int, int]],
    gimbal: GimbalController,
    policy: RLNominal | None,
) -> tuple[mujoco.MjData, np.ndarray]:
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    if key < 0:
        raise RuntimeError("MJCF 缺少 holepassleg_v2_neutral 初始姿态")
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    previous_action = np.zeros(INPUT_SIZE)
    for _ in range(round(settle_seconds / CONTROL_DT)):
        nominal_action = (
            policy.predict(data, previous_action) if policy is not None else np.zeros(INPUT_SIZE)
        )
        for _ in range(PHYSICS_STEPS_PER_CONTROL):
            apply_nominal_forces(
                model, data, legs, wheels, springs, gimbal, nominal_action, np.zeros(INPUT_SIZE)
            )
            mujoco.mj_step(model, data)
        previous_action = nominal_action
    return data, previous_action


def state_target(
    model: mujoco.MjModel,
    state_map: StateMap,
    qpos_reference: np.ndarray,
    qvel_reference: np.ndarray,
    target_pitch: float,
) -> np.ndarray:
    target = mujoco.MjData(model)
    target.qpos[:] = qpos_reference
    target.qvel[:] = qvel_reference
    target.qpos[3:7] = (math.cos(target_pitch / 2.0), 0.0, math.sin(target_pitch / 2.0), 0.0)
    mujoco.mj_forward(model, target)
    return state_map.read(target)


def apply_pitch_perturbation(
    model: mujoco.MjModel, data: mujoco.MjData, amount: float
) -> None:
    generalized_position = np.zeros(model.nv)
    generalized_position[4] = amount
    mujoco.mj_integratePos(model, data.qpos, generalized_position, 1.0)
    mujoco.mj_forward(model, data)


def save_log(path: Path, rows: list[dict[str, float | str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=None, help="MuJoCo MJCF 路径")
    parser.add_argument(
        "--baseline",
        choices=("linearized_rl", "rl"),
        default="linearized_rl",
        help="名义输入：RL 站立点的线性反馈或现有 RL 策略",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="闭环仿真时长，单位秒")
    parser.add_argument("--settle", type=float, default=6.0, help="名义站立预热时长，单位秒")
    parser.add_argument("--target-pitch", type=float, default=0.0, help="目标机身俯仰角，单位弧度")
    parser.add_argument("--perturb-pitch", type=float, default=0.08, help="验证时施加的俯仰扰动，单位弧度")
    parser.add_argument("--horizon", type=int, default=16, help="预测时域步数，每步 20 ms")
    parser.add_argument("--pitch-weight", type=float, default=450.0, help="机身俯仰状态权重")
    parser.add_argument("--input-weight-scale", type=float, default=50.0, help="力矩修正代价权重倍率")
    parser.add_argument("--hip-torque-limit", type=float, default=10.0, help="髋关节优化力矩边界")
    parser.add_argument("--leg-position-weight", type=float, default=18.0, help="腿角偏离预热姿态的代价权重")
    parser.add_argument("--forward-velocity-weight", type=float, default=120.0, help="前向速度误差权重")
    parser.add_argument("--forward-position-weight", type=float, default=12.0, help="前向位置误差权重")
    parser.add_argument("--log", type=Path, default=Path(__file__).with_name("validation.csv"))
    parser.add_argument("--verify", action="store_true", help="按站立误差门槛返回验证结果")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 实时查看器")
    args = parser.parse_args()

    if (
        args.duration < CONTROL_DT
        or args.settle <= 0.0
        or args.horizon < 1
        or args.pitch_weight <= 0.0
        or args.input_weight_scale <= 0.0
        or args.hip_torque_limit <= 0.0
        or args.leg_position_weight <= 0.0
        or args.forward_velocity_weight <= 0.0
        or args.forward_position_weight <= 0.0
    ):
        parser.error("仿真时长、预热时长、预测步数和所有代价权重必须为正数")

    model_path = (args.model or default_model_path()).resolve()
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = PHYSICS_DT
    data = mujoco.MjData(model)
    legs = joint_addresses(model, LEG_NAMES)
    wheels = joint_addresses(model, WHEEL_NAMES)
    springs = joint_addresses(model, SPRING_NAMES)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    if key < 0:
        raise RuntimeError("MJCF 缺少 holepassleg_v2_neutral 初始姿态")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    gimbal = GimbalController(model, data)
    rl_policy = RLNominal(model, legs, wheels)

    reference_data, previous_action = nominal_settle(
        model, args.settle, legs, wheels, springs, gimbal, rl_policy
    )
    qpos_reference = reference_data.qpos.copy()
    qvel_reference = reference_data.qvel.copy()
    state_map = StateMap(model, qpos_reference, qvel_reference, legs, wheels)
    started = time.perf_counter()
    action_reference, policy_gain = linearize_policy(
        model, rl_policy, state_map, qpos_reference, qvel_reference, previous_action
    )
    nominal_policy = (
        LinearNominal(state_map, action_reference, policy_gain)
        if args.baseline == "linearized_rl"
        else rl_policy
    )
    A, B, drift = linearize_model(
        model,
        state_map,
        qpos_reference,
        qvel_reference,
        legs,
        wheels,
        springs,
        gimbal,
        nominal_policy,
        previous_action,
    )
    linearization_seconds = time.perf_counter() - started
    mpc = ConvexMPC(
        A,
        B,
        drift,
        horizon=args.horizon,
        pitch_weight=args.pitch_weight,
        input_weight_scale=args.input_weight_scale,
        hip_torque_limit=args.hip_torque_limit,
        leg_position_weight=args.leg_position_weight,
        forward_velocity_weight=args.forward_velocity_weight,
        forward_position_weight=args.forward_position_weight,
    )
    target = state_target(model, state_map, qpos_reference, qvel_reference, args.target_pitch)

    data.qpos[:] = qpos_reference
    data.qvel[:] = qvel_reference
    data.time = reference_data.time
    data.qacc_warmstart[:] = reference_data.qacc_warmstart
    mujoco.mj_forward(model, data)
    apply_pitch_perturbation(model, data, args.perturb_pitch)
    start_pitch = float(state_map.read(data)[4] - target[4])
    rows: list[dict[str, float | str]] = []
    solve_times: list[float] = []
    status = "未开始"
    total_steps = round(args.duration / CONTROL_DT)

    def run_loop(viewer=None) -> None:
        nonlocal status, previous_action
        next_wall_time = time.perf_counter()
        for control_step in range(total_steps):
            state = state_map.read(data)
            nominal_action = nominal_policy.predict(data, previous_action)
            correction, status, solve_time = mpc.solve(state, target)
            solve_times.append(solve_time)
            for _ in range(PHYSICS_STEPS_PER_CONTROL):
                apply_nominal_forces(
                    model, data, legs, wheels, springs, gimbal, nominal_action, correction
                )
                mujoco.mj_step(model, data)
            if args.baseline == "rl":
                previous_action = nominal_action
            measured = state_map.read(data)
            rows.append(
                {
                    "time_s": float(data.time - args.settle),
                    "pitch_error_rad": float(measured[4] - target[4]),
                    "roll_error_rad": float(measured[3] - target[3]),
                    "height_error_m": float(measured[2] - target[2]),
                    "forward_velocity_m_s": float(data.qvel[0]),
                    "forward_velocity_error_m_s": float(measured[6]),
                    "pitch_rate_rad_s": float(measured[10]),
                    "left_front_torque_correction_nm": float(correction[0]),
                    "left_rear_torque_correction_nm": float(correction[1]),
                    "right_front_torque_correction_nm": float(correction[2]),
                    "right_rear_torque_correction_nm": float(correction[3]),
                    "left_wheel_torque_nm": float(correction[4]),
                    "right_wheel_torque_nm": float(correction[5]),
                    "qp_status": status,
                }
            )
            if viewer is not None:
                viewer.sync()
                next_wall_time += CONTROL_DT
                time.sleep(max(0.0, next_wall_time - time.perf_counter()))

    if args.viewer:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            with viewer.lock():
                viewer.opt.geomgroup[3] = 1
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.lookat[:] = data.qpos[:3]
                viewer.cam.distance = 2.5
                viewer.cam.azimuth = 135.0
                viewer.cam.elevation = -18.0
            run_loop(viewer)
    else:
        run_loop()

    save_log(args.log, rows)
    tail = rows[max(0, len(rows) - round(1.0 / CONTROL_DT)) :]
    tail_pitch = np.array([float(row["pitch_error_rad"]) for row in tail])
    tail_rate = np.array([float(row["pitch_rate_rad_s"]) for row in tail])
    tail_height = np.array([float(row["height_error_m"]) for row in tail])
    tail_velocity = np.array([float(row["forward_velocity_error_m_s"]) for row in tail])
    pitch_rms = float(np.sqrt(np.mean(tail_pitch**2)))
    rate_rms = float(np.sqrt(np.mean(tail_rate**2)))
    height_rms = float(np.sqrt(np.mean(tail_height**2)))
    velocity_rms = float(np.sqrt(np.mean(tail_velocity**2)))
    solver_ok = all(str(row["qp_status"]).lower() in ("solved", "solved inaccurate") for row in rows)
    hip_correction_peak = max(
        abs(float(row[f"{side}_{joint}_torque_correction_nm"]))
        for row in rows
        for side, joint in (("left", "front"), ("left", "rear"), ("right", "front"), ("right", "rear"))
    )
    wheel_correction_peak = max(
        abs(float(row[f"{side}_wheel_torque_nm"])) for row in rows for side in ("left", "right")
    )
    limits_ok = hip_correction_peak <= args.hip_torque_limit + 1.0e-3 and wheel_correction_peak <= 5.0 + 1.0e-3
    success = (
        float(np.max(np.abs(tail_pitch))) <= 0.05
        and rate_rms <= 0.15
        and height_rms <= 0.04
        and velocity_rms <= 0.10
        and limits_ok
        and solver_ok
    )
    summary_path = args.log.with_name("validation_summary.json")
    summary = {
        "model": str(model_path),
        "baseline": args.baseline,
        "target_pitch_rad": args.target_pitch,
        "perturb_pitch_rad": args.perturb_pitch,
        "settle_seconds": args.settle,
        "duration_seconds": args.duration,
        "horizon_steps": args.horizon,
        "linearization_seconds": linearization_seconds,
        "tail_pitch_error_peak_rad": float(np.max(np.abs(tail_pitch))),
        "tail_pitch_error_rms_rad": pitch_rms,
        "tail_pitch_rate_rms_rad_s": rate_rms,
        "tail_height_error_rms_m": height_rms,
        "tail_forward_velocity_error_rms_m_s": velocity_rms,
        "peak_hip_torque_correction_nm": hip_correction_peak,
        "peak_wheel_torque_correction_nm": wheel_correction_peak,
        "torque_correction_limits_satisfied": limits_ok,
        "mean_qp_solve_ms": 1000.0 * float(np.mean(solve_times)),
        "all_qp_solves_succeeded": solver_ok,
        "validation_passed": success,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"模型：{model_path}")
    print(f"名义输入：{args.baseline}")
    print(f"线性化：{linearization_seconds:.3f} s，状态维数 {STATE_SIZE}，输入维数 {INPUT_SIZE}")
    print(f"起始俯仰误差：{start_pitch:+.4f} rad，目标绝对俯仰角：{args.target_pitch:+.4f} rad")
    print(f"末秒俯仰误差：均值 {tail_pitch.mean():+.4f} rad，最大绝对值 {np.max(np.abs(tail_pitch)):.4f} rad")
    print(f"末秒俯仰角速度：均方根 {np.sqrt(np.mean(tail_rate**2)):.4f} rad/s")
    print(f"末秒高度误差：均值 {tail_height.mean():+.4f} m，前向速度均方根 {np.sqrt(np.mean(tail_velocity**2)):.4f} m/s")
    print(f"OSQP：{status}，平均求解时间 {1000.0 * np.mean(solve_times):.2f} ms，日志：{args.log.resolve()}")
    print(f"验证：{'通过' if success else '未通过'}，结果：{summary_path.resolve()}")
    if args.verify and not success:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
