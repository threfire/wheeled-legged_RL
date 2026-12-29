"""Compare the three complete profile-12 bench repeats with the deployment MJCF."""
from pathlib import Path
import sys
import struct
import math
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "windows_mujoco_deployment"))
import run_windows_mujoco as deployment

OUT = ROOT / "work"
IK_PATH = ROOT / "mujoco_3v3_deployment/src/resources/robot_descriptions/holepassleg_v2/mjcf/holepassleg_v2_reset_ik.csv"
DT = 0.001
PRE, POST, HALF, HOLD, STEP_MM = 40, 80, 850, 200, 279
KP, KD, LIMIT = 120.0, 2.5, 35.0
ZERO = (-0.45583844, 2.62501478)  # profile-pair front, rear encoder zero offsets


def decoded_position(record: bytes, i: int, zero: float) -> float:
    d = record[8 + 10 * i:18 + 10 * i]
    raw = ((d[1] << 8) | d[2]) * (2 * math.pi / 65535) - math.pi
    return -math.remainder(raw - zero, 2 * math.pi)


def forward_leg(rear: float, front: float) -> tuple[float, float]:
    thigh, calf, ratio = 0.210, 0.248, 0.1134 / 0.135
    hs, ba, tilt, bend0 = 1.523478771427682, 0.575243569429658, 0.033892195622424, 0.527926007157502
    h = 0.5 * math.remainder(rear - front, 2 * math.pi)
    u = ratio * math.sin(hs + h)
    bend = bend0 + h + math.acos(u) - ba
    x, y = calf * math.cos(bend) - thigh, calf * math.sin(bend)
    return math.hypot(x, y), math.remainder(front + tilt + math.atan2(y, x), 2 * math.pi)


def inverse_leg(length: float, phi0: float) -> tuple[float, float]:
    thigh, calf, ratio = 0.210, 0.248, 0.1134 / 0.135
    hs, ba, tilt, bend0 = 1.523478771427682, 0.575243569429658, 0.033892195622424, 0.527926007157502
    l = min(0.397, max(0.115, length))
    bend = math.acos((thigh * thigh + calf * calf - l * l) / (2 * thigh * calf))
    a = bend - bend0 + ba
    h = math.atan2(ratio * math.sin(hs) - math.cos(a), math.sin(a) - ratio * math.cos(hs))
    q = phi0 - tilt - math.atan2(calf * math.sin(bend), calf * math.cos(bend) - thigh)
    return math.remainder(q, 2 * math.pi), math.remainder(q + 2 * h, 2 * math.pi)  # front, rear


def read_run(run):
    path = (OUT / f"profile12_noff_real2sim_mid_repeat{run}.bin" if isinstance(run, int) else Path(run))
    b = path.read_bytes()
    if len(b) != 3000 * 64:
        raise RuntimeError(f"{path.name}: expected 3000 records, got {len(b) // 64}")
    times = np.empty(3000)
    target_log = np.empty(3000)
    front = np.empty(3000)
    rear = np.empty(3000)
    front_v = np.empty(3000)
    rear_v = np.empty(3000)
    front_cmd = np.empty(3000)
    rear_cmd = np.empty(3000)
    for k in range(3000):
        r = b[k * 64:(k + 1) * 64]
        times[k] = struct.unpack_from("<I", r, 4)[0] / 1e6
        target_log[k] = struct.unpack_from("<f", r, 56)[0]
        front[k] = decoded_position(r, 2, ZERO[0])
        rear[k] = decoded_position(r, 3, ZERO[1])
        front_v[k] = -(((r[8 + 20 + 3] << 4) | (r[8 + 20 + 4] >> 4)) * 90 / 4095 - 45)
        rear_v[k] = -(((r[8 + 30 + 3] << 4) | (r[8 + 30 + 4] >> 4)) * 90 / 4095 - 45)
        codes = struct.unpack_from("<4H", r, 48)
        front_cmd[k] = 0.0 if codes[2] >= 4096 else -(codes[2] - 2047.5) * 108 / 4095
        rear_cmd[k] = 0.0 if codes[3] >= 4096 else -(codes[3] - 2047.5) * 108 / 4095
    return times, target_log, front, rear, front_v, rear_v, front_cmd, rear_cmd


def trajectory(n: int, origin_l: float, phi0: float, half_ms: int = HALF):
    origin_l = min(0.397, max(0.115, origin_l))
    if n < PRE:
        return origin_l, phi0, 0.0, 0.0, 0.0
    end = 3000 - POST
    if n >= end:
        blend = (3000 - n) / POST if n < 3000 else 0.0
        return origin_l, phi0, 0.0, 0.0, blend
    t = n - PRE
    cycle = 2 * HALF + HOLD
    if t < half_ms:
        ramp, direction = t, 1.0
    elif t < half_ms + HOLD:
        ramp, direction = half_ms, 0.0
    elif t < 2 * half_ms + HOLD:
        ramp, direction = 2 * half_ms + HOLD - t, -1.0
    else:
        ramp, direction = 0, 0.0
    phase = math.pi * ramp / half_ms
    blend = min(1.0, 0.025 * (n - PRE))
    delta = -STEP_MM / 1000.0
    shape = 0.5 * (1 - math.cos(phase))
    length = origin_l + blend * delta * shape
    # Physical trajectory derivative for diagnostics only. PD uses zero desired speed.
    length_v = blend * direction * delta * math.pi * 0.5 * math.sin(phase) / (half_ms * DT)
    if t < 40:
        length_v += delta * shape * 0.025 / DT
    return length, phi0, length_v, blend, blend


def make_model(viscous_scale=(1.0, 1.0), coulomb_scale=(1.0, 1.0), *, hip_params=None, rigid_base=False):
    root = ET.parse(deployment.MODEL_PATH).getroot()
    for include in root.findall("include"):
        if include.get("file", "").endswith("RMUL2027_Arena/scene.xml"):
            root.remove(include)
    world = root.find("worldbody")
    balls = [body for body in world.findall("body") if body.get("name", "").startswith("rm_ball_")]
    for body in balls:
        world.remove(body)
    # 台架无接触，带显式惯量的刚体无需加载外观网格。
    for parent in [world, *world.iter("body")]:
        for geom in parent.findall("geom[@mesh]"):
            if parent is not world and parent.find("inertial") is None:
                raise ValueError("Missing explicit inertia: " + parent.get("name"))
            parent.remove(geom)
    for mesh in root.findall("asset/mesh"):
        root.find("asset").remove(mesh)
    for key in root.findall("keyframe/key"):
        qpos = key.get("qpos").split()
        if rigid_base:
            qpos = qpos[7:]
        if balls:
            qpos = qpos[:-7 * len(balls)]
        key.set("qpos", " ".join(qpos))
    for geom in root.findall(".//geom"):
        geom.set("contype", "0")
        geom.set("conaffinity", "0")
    root.find("compiler").set("meshdir", str(deployment.MODEL_PATH.parent / "meshes"))
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    if rigid_base:
        base = world.find("body[@name='base_link']")
        base.remove(base.find("freejoint"))
    else:
        ET.SubElement(equality, "weld", name="bench_fixture", body1="base_link", solref="0.002 1")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    model.opt.timestep = DT
    right_names = {"right_front1_joint": 0, "right_rear1_joint": 1}
    for name, p in (deployment.HIP_JOINT_PARAMS if hip_params is None else hip_params).items():
        jid = model.joint(name).id
        dof = model.jnt_dofadr[jid]
        model.dof_armature[dof] = float(p["added_armature_kg_m2"])
        scale_idx = right_names.get(name)
        bscale = viscous_scale[scale_idx] if scale_idx is not None else 1.0
        fscale = coulomb_scale[scale_idx] if scale_idx is not None else 1.0
        model.dof_damping[dof] += float(p["viscous_friction_Nm_s_per_rad"]) * bscale
        model.dof_frictionloss[dof] += float(p["coulomb_friction_Nm"]) * fscale
    return model


def simulate(model, run, replay_logged_torque: bool = False, half_ms: int = HALF):
    time_hw, target_log, front_hw, rear_hw, front_v_hw, rear_v_hw, front_cmd, rear_cmd = read_run(run)
    if not np.all(np.diff(time_hw) > 0) or np.max(abs(time_hw - np.arange(3000)*DT)) > 0.00075:
        raise ValueError("Invalid record times")
    origin_l = float(target_log[PRE])
    phi0 = forward_leg(float(rear_hw[0]), float(front_hw[0]))[1]
    origin_l = min(0.397, max(0.115, origin_l))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, key)
    ik = np.genfromtxt(IK_PATH, delimiter=",", skip_header=1)
    row = int(np.argmin(abs(ik[:, 0] - origin_l)))
    names = ("right_front1_joint", "right_rear1_joint", "right_knee", "right_thigh_ternary",
             "right_ternary_coupler", "right_upper_rocker", "right_gas_spring_rear_mount", "right_spring2_joint")
    front_id, rear_id = model.joint(names[0]).id, model.joint(names[1]).id
    for index, name in enumerate(names):
        jid = model.joint(name).id
        if index == 0:
            q = float(front_hw[0])
        elif index == 1:
            q = float(rear_hw[0])
        else:
            q = float(ik[row, 9 + index])
        data.qpos[model.jnt_qposadr[jid]] = q
    mujoco.mj_forward(model, data)
    front_q, rear_q = model.jnt_qposadr[front_id], model.jnt_qposadr[rear_id]
    front_dof, rear_dof = model.jnt_dofadr[front_id], model.jnt_dofadr[rear_id]
    spring = deployment.GasSprings(model)
    output = np.zeros((3000, 11))
    for n in range(3000):
        length, angle, length_v, blend, torque_blend = trajectory(n, origin_l, phi0, half_ms)
        target_front, target_rear = inverse_leg(length, angle)
        if replay_logged_torque:
            tau_front, tau_rear = float(front_cmd[n]), float(rear_cmd[n])
        elif n < PRE:
            tau_front = tau_rear = 0.0
        else:
            # Profile 12: position PD, zero desired velocity, no spring feedforward.
            raw_front = KP * math.remainder(target_front - data.qpos[front_q], math.tau) - KD * data.qvel[front_dof]
            raw_rear = KP * math.remainder(target_rear - data.qpos[rear_q], math.tau) - KD * data.qvel[rear_dof]
            tau_front = float(np.clip(torque_blend * raw_front, -LIMIT, LIMIT))
            tau_rear = float(np.clip(torque_blend * raw_rear, -LIMIT, LIMIT))
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[front_dof], data.qfrc_applied[rear_dof] = tau_front, tau_rear
        spring.apply(data)
        output[n] = (n * DT, target_front, float(data.qpos[front_q]), target_rear,
                     float(data.qpos[rear_q]), tau_front, tau_rear, length, length_v, data.qvel[front_dof], data.qvel[rear_dof])
        mujoco.mj_step(model, data)
    if half_ms == HALF and not np.allclose(output[PRE:, 7], target_log[PRE:], atol=1e-6, rtol=0):
        raise ValueError("Trajectory differs from logged target")
    return time_hw, target_log, front_hw, rear_hw, front_cmd, rear_cmd, output


def main():
    import argparse
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=OUT)
    OUT = parser.parse_args().run_dir
    model = make_model()
    runs = [simulate(model, r) for r in (1, 2, 3)]
    metric_rows = []
    for r, (time_hw, target_l, front, rear, front_cmd, rear_cmd, sim) in enumerate(runs, 1):
        # Compare over the full active profile, excluding the 40 ms enable ramp and 80 ms shutdown.
        use = slice(PRE, 3000 - POST)
        tf = np.asarray([inverse_leg(float(l), forward_leg(float(rear[0]), float(front[0]))[1])[0] for l in target_l[use]])
        tr = np.asarray([inverse_leg(float(l), forward_leg(float(rear[0]), float(front[0]))[1])[1] for l in target_l[use]])
        sf = sim[use, 2]
        sr = sim[use, 4]
        hwf, hwr = front[use], rear[use]
        metric_rows.append((r, np.sqrt(np.mean((sf - hwf) ** 2)), np.sqrt(np.mean((sr - hwr) ** 2)),
                            np.sqrt(np.mean((tf - hwf) ** 2)), np.sqrt(np.mean((tr - hwr) ** 2)),
                            np.sqrt(np.mean((tf - sf) ** 2)), np.sqrt(np.mean((tr - sr) ** 2)),
                            np.sqrt(np.mean((sim[use, 5] - front_cmd[use]) ** 2)),
                            np.sqrt(np.mean((sim[use, 6] - rear_cmd[use]) ** 2))))

    # Draw target, model response, three repeat traces, and repeat mean per hip.
    from PIL import Image, ImageDraw, ImageFont
    W, H = 1500, 980
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    fp = r"C:\Windows\Fonts\msyh.ttc"
    def font(size): return ImageFont.truetype(fp, size)
    title, label, small = font(29), font(18), font(15)
    left, right = 155, 1450
    colors = {"target": "#1769aa", "sim": "#e67e22", "r1": "#26835b", "r2": "#8864a5", "r3": "#cf4a53", "mean": "#17324d"}
    draw.text((W / 2, 18), "Profile 12 方式 B · 无气弹簧前馈    目标角、MuJoCo 与实机反馈", font=title, fill="#17324d", anchor="mt")
    draw.text((W / 2, 57), "Kp=120，Kd=2.5，限幅 ±35 N·m｜半程 850 ms，279 mm，保持 200 ms｜实机 3 次完整采样", font=label, fill="#536273", anchor="mt")
    panels = [(155, 480, "模型右前髋 / 实机 RR(0x053) (rad)", 1),
              (585, 910, "模型右后髋 / 实机 RF(0x054) (rad)", 3)]
    def xat(sec): return left + (right - left) * sec / 3.0
    for top, bottom, ylabel, target_col in panels:
        all_values = []
        for _, _, _, _, _, _, sim in runs:
            all_values.extend([sim[:, target_col], sim[:, target_col + 1]])
        if target_col == 1:
            all_values += [r[2] for r in runs]
        else:
            all_values += [r[3] for r in runs]
        lo = min(float(np.min(x)) for x in all_values) - 0.08
        hi = max(float(np.max(x)) for x in all_values) + 0.08
        if target_col == 1:
            target_stack = np.stack([r[6][:, 1] for r in runs])
            sim_stack = np.stack([r[6][:, 2] for r in runs])
            hw_stack = np.stack([r[2] for r in runs])
            tarr = np.stack([r[6][:, 0] for r in runs])
        else:
            target_stack = np.stack([r[6][:, 3] for r in runs])
            sim_stack = np.stack([r[6][:, 4] for r in runs])
            hw_stack = np.stack([r[3] for r in runs])
            tarr = np.stack([r[6][:, 0] for r in runs])
        target_mean, sim_mean, hw_mean = target_stack.mean(axis=0), sim_stack.mean(axis=0), hw_stack.mean(axis=0)
        for tick in np.linspace(lo, hi, 5):
            y = bottom - (tick - lo) / (hi - lo) * (bottom - top)
            draw.line((left, y, right, y), fill="#d9e0e7", width=1)
            draw.text((left - 12, y), f"{tick:.2f}", font=small, fill="#536273", anchor="rm")
        for sec in np.arange(0, 3.01, 0.5):
            x = xat(sec)
            draw.line((x, top, x, bottom), fill="#e6eaee", width=1)
            draw.text((x, bottom + 6), f"{sec:.1f}", font=small, fill="#536273", anchor="mt")
        draw.line((left, top, left, bottom), fill="#17324d", width=2)
        draw.line((left, bottom, right, bottom), fill="#17324d", width=2)
        yimg = Image.new("RGBA", (255, 30), (255, 255, 255, 0))
        ImageDraw.Draw(yimg).text((127, 15), ylabel, font=label, fill="#17324d", anchor="mm")
        yimg = yimg.rotate(90, expand=True)
        image.paste(yimg, (16, (top + bottom - yimg.height) // 2), yimg)
        series = [(target_mean, colors["target"], 4), (sim_mean, colors["sim"], 4),
                  (hw_stack[0], colors["r1"], 2), (hw_stack[1], colors["r2"], 2),
                  (hw_stack[2], colors["r3"], 2), (hw_mean, colors["mean"], 3)]
        for values, color, width in series:
            points = [(xat(float(tarr[0, i])), bottom - (float(values[i]) - lo) / (hi - lo) * (bottom - top))
                      for i in range(0, len(values), 3)]
            points.append((xat(float(tarr[0, -1])), bottom - (float(values[-1]) - lo) / (hi - lo) * (bottom - top)))
            draw.line(points, fill=color, width=width, joint="curve")
    legend = [(colors["target"], "目标关节角"), (colors["sim"], "MuJoCo"), (colors["r1"], "实机重复1"),
              (colors["r2"], "实机重复2"), (colors["r3"], "实机重复3"), (colors["mean"], "实机均值")]
    x = 220
    for color, text in legend:
        draw.line((x, 112, x + 34, 112), fill=color, width=4)
        draw.text((x + 42, 112), text, font=small, fill="#17324d", anchor="lm")
        x += 185
    draw.text((W / 2, 968), "时间 (s)", font=label, fill="#17324d", anchor="mm")
    image.save(OUT / "profile12_noff_repeats_joint_angles.png")

    report = OUT / "profile12_noff_repeats_joint_angles_metrics.txt"
    lines = ["Profile 12 | zero desired joint speed | no feedforward | physical springs retained | 40-2919 ms",
             "Trial | sim-vs-real RMSE model-front/RR, model-rear/RF | target-vs-real RMSE (rad) | sim-vs-target RMSE (rad) | sim-vs-command RMSE (Nm)"]
    for row in metric_rows:
        lines.append(f"{row[0]} | {row[1]:.4f}, {row[2]:.4f} | {row[3]:.4f}, {row[4]:.4f} | {row[5]:.4f}, {row[6]:.4f} | {row[7]:.3f}, {row[8]:.3f}")
    lines.append("Segment RMSE sim-vs-real (rad), rows are compression 40-889 ms, hold 890-1089 ms, return 1090-1939 ms.")
    for r, (_, _, front, rear, _, _, sim) in enumerate(runs, 1):
        parts = []
        for name, a, b in (("compression", 40, 890), ("hold", 890, 1090), ("return", 1090, 1940)):
            parts.append(f"{name}={np.sqrt(np.mean((sim[a:b, 2]-front[a:b])**2)):.4f}/{np.sqrt(np.mean((sim[a:b, 4]-rear[a:b])**2)):.4f}")
        lines.append(f"{r} | " + ", ".join(parts))
    for r, (_, _, front, rear, cf, cr, sim) in enumerate(runs, 1):
        vf, vr = read_run(r)[4:6]
        def rms(a): return np.sqrt(np.mean(a[use]**2))
        lines.append(f"{r} | speed RMSE rad/s {rms(sim[:,9]-vf):.4f}/{rms(sim[:,10]-vr):.4f} | peak command Nm real {max(abs(cf)):.3f}/{max(abs(cr)):.3f} sim {max(abs(sim[:,5])):.3f}/{max(abs(sim[:,6])):.3f}")
    report.write_text("\n".join(lines), encoding="utf-8")
    print("repeat | sim-real front/rear RMSE rad | target-real front/rear RMSE rad | sim-target front/rear RMSE rad | sim-real command front/rear RMSE Nm")
    for row in metric_rows:
        print(f"{row[0]} | {row[1]:.4f} {row[2]:.4f} | {row[3]:.4f} {row[4]:.4f} | {row[5]:.4f} {row[6]:.4f} | {row[7]:.3f} {row[8]:.3f}")
    print("saved", report)


if __name__ == "__main__":
    main()
