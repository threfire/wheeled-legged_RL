"""Compare ONNX and quantized C rollouts on the same MuJoCo asset."""

import ctypes
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

import run_windows_mujoco as windows_deployment
from run_windows_mujoco import (
    LEG_NAMES,
    LOW_POSTURE_TARGETS,
    MODEL_PATH,
    PHYSICS_DT,
    POLICY_DT,
    HipDrive,
    WheelDrive,
    load_scene,
    GasSprings,
    WHEEL_NAMES,
    build_policy,
    GimbalController,
    joint_addresses,
)


ONNX_PATH = (
    Path(__file__).resolve().parents[1]
    / "mujoco_3v3_deployment"
    / "src"
    / "controllers"
    / "template_ros2_controller"
    / "policy"
    / "parallel"
    / "holepassleg-v2-2500-mjump.onnx"
)


def simulate(policy, steps: int = 3000, scenario: str = "stand", use_gimbal: bool = True) -> dict:
    model = load_scene()
    model.opt.timestep = PHYSICS_DT
    drive = WheelDrive(model, WHEEL_NAMES)
    data = mujoco.MjData(model)
    neutral_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, neutral_key)
    mujoco.mj_forward(model, data)

    hips = HipDrive(model)
    leg = hips.joints
    wheels = joint_addresses(model, WHEEL_NAMES)
    springs = GasSprings(model)
    pitch_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "pitch_joint")
    pitch_qpos = int(model.jnt_qposadr[pitch_joint])
    gimbal = GimbalController(model, data)
    gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")
    base_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "base_link_site")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    obs = np.zeros(35, dtype=np.float32)
    action = np.zeros(6, dtype=np.float32)
    last_action = np.zeros(6, dtype=np.float32)
    next_policy_time = 0.0
    max_action_delta = 0.0
    max_abs_action = 0.0
    action_history = []
    observation_history = []
    hip_history = []
    base_history = []
    pitch_history = []
    pitch_elevation_history = []
    pitch_joint_history = []
    jump_phase = "idle"
    jump_start_time = 0.8
    jump_peak_vz = 0.0
    landing_stable_time = 0.0

    for _ in range(steps):
        if data.time + 1.0e-9 >= next_policy_time:
            if scenario == "jump":
                if jump_phase == "idle" and data.time >= jump_start_time:
                    jump_phase = "push"
                if jump_phase == "push":
                    jump_peak_vz = max(jump_peak_vz, float(data.qvel[2]))
                    if jump_peak_vz >= 0.50 and data.qvel[2] <= jump_peak_vz - 0.05:
                        jump_phase = "flight"
                elif jump_phase == "flight" and windows_deployment.wheel_contact(model, data):
                    jump_phase = "landing"
                    landing_stable_time = 0.0
                elif jump_phase == "landing":
                    if windows_deployment.wheel_contact(model, data) and abs(data.qvel[2]) <= 0.25:
                        landing_stable_time += POLICY_DT
                    else:
                        landing_stable_time = 0.0
                    if landing_stable_time >= 0.20:
                        jump_phase = "idle"
            obs.fill(0.0)
            jump_active = jump_phase in ("push", "flight")
            commanded_height = (0.80 if jump_phase == "push" else
                                0.17 if jump_phase == "flight" else
                                0.20 if jump_phase == "landing" else 0.22)
            obs[0:4] = (0.0, 0.0, 0.0, commanded_height * 5.0)
            gyro_adr = int(model.sensor_adr[gyro_id])
            obs[4:7] = data.sensordata[gyro_adr:gyro_adr + 3] * 0.5
            rotation = data.site_xmat[base_site_id].reshape(3, 3)
            obs[7:10] = rotation.T @ np.array([0.0, 0.0, -1.0])
            obs[10:14] = [data.qpos[qpos] for qpos, _ in leg]
            obs[16:20] = [data.qvel[dof] * 0.1 for _, dof in leg]
            obs[20:22] = [data.qvel[dof] * 0.1 for _, dof in wheels]
            obs[22:28] = last_action
            if jump_active:
                obs[32] = 1.0
                obs[33] = commanded_height * 5.0
                obs[34] = max(0.0, data.time - jump_start_time)
            else:
                obs[28] = 1.0
            np.clip(obs[:28], -100.0, 100.0, out=obs[:28])
            action[:] = policy(obs)
            max_action_delta = max(max_action_delta, float(np.max(np.abs(action - last_action))))
            max_abs_action = max(max_abs_action, float(np.max(np.abs(action))))
            last_action[:] = action
            action_history.append(action.copy())
            observation_history.append(obs.copy())
            next_policy_time += POLICY_DT

        hips.apply(data, 0.5 * action[:4])
        for index, (_, dof) in enumerate(wheels):
            target_velocity = 10.0 * float(action[4 + index])
            data.qfrc_applied[dof] = drive.torque(index, target_velocity, float(data.qvel[dof]))
        springs.apply(data)

        if use_gimbal:
            gimbal.apply(data)

        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all():
            raise RuntimeError(f"Non-finite MuJoCo state at t={data.time:.3f}s")
        if int(round(data.time / PHYSICS_DT)) % 10 == 0:
            hip_history.append([data.qpos[qpos] for qpos, _ in leg])
            base_history.append(float(data.xpos[base_id, 2]))
            pitch_history.append(float(data.qpos[pitch_qpos]))
            pitch_joint_history.append(float(data.qpos[int(model.jnt_qposadr[pitch_joint])]))
            pitch_elevation_history.append(gimbal.elevation(data))

    actions = np.asarray(action_history)
    hip = np.asarray(hip_history)
    return {
        "duration_s": float(data.time),
        "max_abs_action": max_abs_action,
        "max_policy_action_step": max_action_delta,
        "hip_peak_to_peak_rad": np.ptp(hip, axis=0).tolist(),
        "hip_max_step_rad": np.max(np.abs(np.diff(hip, axis=0)), axis=0).tolist(),
        "base_height_final_m": float(data.xpos[base_id, 2]),
        "base_height_min_m": min(base_history),
        "pitch_peak_to_peak_rad": float(np.ptp(pitch_history)),
        "pitch_elevation_final_rad": gimbal.elevation(data),
        "pitch_elevation_peak_abs_rad": float(np.max(np.abs(pitch_elevation_history))),
        "pitch_joint_peak_to_peak_rad": float(np.ptp(pitch_joint_history)),
        "leg_joint_order": list(LEG_NAMES),
        "low_posture_targets": list(LOW_POSTURE_TARGETS),
        "actions": actions,
        "observations": np.asarray(observation_history),
        "hips": hip,
    }


def main() -> None:
    runtime = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    input_name = runtime.get_inputs()[0].name

    def run_onnx(observation: np.ndarray) -> np.ndarray:
        return runtime.run(None, {input_name: observation[None, :]})[0][0]

    library = build_policy()
    c_policy = library.policy_predict
    c_policy.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
    c_policy.restype = None

    def run_c(observation: np.ndarray) -> np.ndarray:
        action = np.empty(6, dtype=np.float32)
        c_policy(observation.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                 action.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        return action

    rng = np.random.default_rng(20261212)
    sample_obs = np.zeros((5000, 35), dtype=np.float32)
    sample_obs[:, 0:4] = rng.normal(0.0, 0.5, (5000, 4))
    sample_obs[:, 3] = rng.uniform(0.85, 2.5, 5000)
    sample_obs[:, 4:10] = rng.normal(0.0, 0.4, (5000, 6))
    sample_obs[:, 10:28] = rng.normal(0.0, 0.5, (5000, 18))
    sample_obs[:, 28] = 1.0
    sample_obs[:, 29:35] = np.tile([0, 0, 0, 0, 0, 0], (5000, 1))
    errors = np.asarray([run_c(obs) - run_onnx(obs) for obs in sample_obs])

    float_result = simulate(run_onnx, scenario="stand")
    c_result = simulate(run_c, scenario="stand")
    onnx_jump_result = simulate(run_onnx, scenario="jump")
    c_jump_result = simulate(run_c, scenario="jump")
    onnx_pitch_open_loop = simulate(run_onnx, scenario="stand", use_gimbal=False)
    jump_observations = onnx_jump_result["observations"]
    jump_fixed_errors = np.asarray([
        run_c(obs) - run_onnx(obs) for obs in jump_observations
    ])
    report = {
        "fixed_observation_output_error": {
            "mean_abs": float(np.mean(np.abs(errors))),
            "p99_abs": float(np.percentile(np.abs(errors), 99)),
            "max_abs": float(np.max(np.abs(errors))),
            "by_action_max_abs": np.max(np.abs(errors), axis=0).tolist(),
        },
        "onnx_rollout": {key: value for key, value in float_result.items() if key not in ("actions", "hips", "observations")},
        "quantized_c_rollout": {key: value for key, value in c_result.items() if key not in ("actions", "hips", "observations")},
        "onnx_jump_rollout": {key: value for key, value in onnx_jump_result.items() if key not in ("actions", "hips", "observations")},
        "quantized_c_jump_rollout": {key: value for key, value in c_jump_result.items() if key not in ("actions", "hips", "observations")},
        "onnx_pitch_without_pd": {
            "pitch_joint_peak_to_peak_rad": onnx_pitch_open_loop["pitch_joint_peak_to_peak_rad"],
            "pitch_elevation_final_rad": onnx_pitch_open_loop["pitch_elevation_final_rad"],
        },
        "quantized_error_on_onnx_jump_observations": {
            "mean_abs": float(np.mean(np.abs(jump_fixed_errors))),
            "p99_abs": float(np.percentile(np.abs(jump_fixed_errors), 99)),
            "max_abs": float(np.max(np.abs(jump_fixed_errors))),
            "first_peak_policy_step": int(np.argmax(np.max(np.abs(jump_fixed_errors), axis=1))),
            "max_abs_by_action": np.max(np.abs(jump_fixed_errors), axis=0).tolist(),
        },
        "matched_rollout": {
            "max_action_abs_diff": float(np.max(np.abs(float_result["actions"] - c_result["actions"]))),
            "max_hip_abs_diff_rad": float(np.max(np.abs(float_result["hips"] - c_result["hips"]))),
        },
    }
    import json
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
