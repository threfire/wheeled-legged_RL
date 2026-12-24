#!/usr/bin/env python3
"""Create the separately named MuJoCo deployment copy of the trained v2 CAD."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
TRAIN_REPO = REPO.parent
DEFAULT_SOURCE = TRAIN_REPO / "MuJoCo_Export_20261129_ThighMount/dogleg_floating.xml"
DEFAULT_OUT = REPO / "src/resources/robot_descriptions/holepassleg_v2/mjcf/holepassleg_v2.xml"
COLLIDERS_JSON = TRAIN_REPO / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2/colliders.json"
MODEL_JSON = TRAIN_REPO / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2/model.json"
MODEL_DATA_NPZ = TRAIN_REPO / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2/model_data.npz"
JOINT_RENAMES = {
    "left_hip_thigh": "left_front1_joint",
    "left_hip_upper": "left_rear1_joint",
    "right_hip_thigh": "right_front1_joint",
    "right_hip_upper": "right_rear1_joint",
    "left_wheel": "left_wheel_joint",
    "right_wheel": "right_wheel_joint",
    "left_gas_spring_slider": "left_spring2_joint",
    "right_gas_spring_slider": "right_spring2_joint",
}
LEG_LINKS = ("thigh", "calf", "wheel", "ternary", "coupler", "upper", "rocker")
# Calibrated closed pose from HolepassV2HeightResponseEnvCfg.
LEVEL_PITCH_POSE = {
    "pitch_joint": -0.00837895655,
    "pitch_drive_joint": -0.00839133942,
    "pitch_crank_rod_joint": 0.00829086130,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return np.asarray([w, x, y, z])


def write_reset_ik_table(output: Path) -> tuple[Path, dict]:
    """Copy the verified training reset IK table in a small runtime-readable format."""
    with np.load(MODEL_DATA_NPZ) as data:
        coordinates = str(data["joint_coordinates"])
        if coordinates != "both_hips_relative_to_base":
            raise RuntimeError(f"Unexpected reset IK coordinates: {coordinates}")
        lengths = np.asarray(data["lengths"], dtype=np.float64)
        joints = np.asarray(data["joint_pos"], dtype=np.float64)
    if joints.shape != (2, len(lengths), 8):
        raise RuntimeError(f"Unexpected reset IK table shape: {joints.shape}")
    columns = ["length_m"]
    for side in ("left", "right"):
        columns.extend(f"{side}_{name}" for name in (
            "front1", "rear1", "knee", "thigh_ternary", "ternary_coupler",
            "upper_rocker", "gas_spring_rear_mount", "spring2",
        ))
    table = np.column_stack((lengths, joints[0], joints[1]))
    destination = output.parent / "holepassleg_v2_reset_ik.csv"
    np.savetxt(
        destination,
        table,
        delimiter=",",
        fmt="%.17g",
        header=",".join(columns),
        comments="# ",
    )
    if not np.allclose(lengths[[0, -1]], [0.1095, 0.397]):
        raise ValueError("Expected the complete 109.5–397 mm IK range")
    limits = {}
    for name, values in zip(columns[1:], table[:, 1:].T):
        # Common hip rotation swings the leg independently of its length.
        if name.endswith(("_front1", "_rear1")):
            continue
        if name.endswith("_spring2"):
            name += "_joint"
        limits[name] = (float(values.min()), float(values.max()))
    return destination, limits


def reparent_upper_hip(root, model, data, side):
    world = root.find("worldbody")
    base = next(n for n in world.iter("body") if n.get("name") == "base_link")
    old_parent = next(n for n in world.iter("body") if n.get("name") == f"{side}_thigh_link")
    child = next(n for n in old_parent.findall("body") if n.get("name") == f"{side}_upper_link")
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    child_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_upper_link")
    base_R = data.xmat[base_id].reshape(3, 3)
    child_R = data.xmat[child_id].reshape(3, 3)
    rel_pos = base_R.T @ (data.xpos[child_id] - data.xpos[base_id])
    rel_R = base_R.T @ child_R
    child.set("pos", " ".join(f"{v:.17g}" for v in rel_pos))
    child.set("quat", " ".join(f"{v:.17g}" for v in quat_wxyz(rel_R)))
    old_parent.remove(child)
    base.append(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    output = args.output.resolve()
    mesh_source = source.parent / "meshes"
    mesh_out = output.parent / "meshes"
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh_out.mkdir(parents=True, exist_ok=True)

    original = source.read_text(encoding="utf-8")
    training_model = json.loads(MODEL_JSON.read_text()) if MODEL_JSON.exists() else {}
    source_model = mujoco.MjModel.from_xml_path(str(source))
    source_data = mujoco.MjData(source_model)
    mujoco.mj_forward(source_model, source_data)
    root = ET.fromstring(original)
    root.set("model", "holepassleg_v2")
    world = root.find("worldbody")
    base_body = next(node for node in world.iter("body") if node.get("name") == "base_link")
    source_origin = np.asarray(training_model.get("source_origin", [0.0, 0.0, 0.0]))
    base_position = np.asarray([float(v) for v in base_body.get("pos", "0 0 0").split()])
    base_body.append(ET.Element("site", {
        "name": "base_link_site",
        "pos": " ".join(f"{v:.17g}" for v in source_origin - base_position),
        "size": "0.005",
    }))
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    ET.SubElement(sensor, "framequat", {"name": "imu", "objtype": "site", "objname": "base_link_site"})
    ET.SubElement(sensor, "gyro", {"name": "gyro", "site": "base_link_site"})
    ET.SubElement(sensor, "accelerometer", {"name": "accelerometer", "site": "base_link_site"})
    mesh_names = set(re.findall(r'<mesh\b[^>]*\bfile="([^"]+)"', original))
    for name in sorted(mesh_names):
        source_mesh = (mesh_source / name).resolve(strict=True)
        target = mesh_out / name
        if not target.exists() or sha256(target) != sha256(source_mesh):
            shutil.copy2(source_mesh, target)
    reset_ik_table, limits = write_reset_ik_table(output)
    for node in root.iter("joint"):
        name = node.get("name")
        if name in JOINT_RENAMES:
            name = JOINT_RENAMES[name]
            node.set("name", name)
        if name in limits:
            node.set("limited", "true")
            node.set("range", " ".join(f"{v:.17g}" for v in limits[name]))
            if name.endswith("_knee"):
                # Cushion the last 0.04 rad before the slider and linkage stops.
                node.set("margin", "0.04")
                node.set("solreflimit", "0.004 30")
                node.set("solimplimit", "0.9 0.9999 0.05")
            else:
                node.set("solreflimit", "0.004 1")
                node.set("solimplimit", "0.9999 0.9999 0.001")
    for side in ("left", "right"):
        reparent_upper_hip(root, source_model, source_data, side)

    # Match the training USD's wheel/roller cylinders in WORLD coordinates,
    # then transform them into the CAD body's original local frame.
    colliders = json.loads(COLLIDERS_JSON.read_text())
    training_bodies = {b["source_name"]: b for b in training_model["bodies"]}
    for body in root.find("worldbody").iter("body"):
        name = body.get("name")
        if name not in colliders or not isinstance(colliders[name], dict):
            continue
        spec = colliders[name]
        bid = mujoco.mj_name2id(source_model, mujoco.mjtObj.mjOBJ_BODY, name)
        body_R = source_data.xmat[bid].reshape(3, 3)
        center_w = source_origin + np.asarray(training_bodies[name]["position"]) + spec["center"]
        center_local = body_R.T @ (center_w - source_data.xpos[bid])
        axis_local = body_R.T @ np.array([0., 1., 0.])
        for geom in body.findall("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        ET.SubElement(body, "geom", {
            "name": f"{name}_collision", "type": "cylinder",
            "pos": " ".join(f"{v:.17g}" for v in center_local),
            "zaxis": " ".join(f"{v:.17g}" for v in axis_local),
            "size": f"{spec['radius']:.17g} {spec['width']/2:.17g}",
            "rgba": "0.3 0.6 0.9 0.25", "group": "3", "mass": "0",
        })

    # Match Isaac's base frame at the hip reference, instead of the remote CAD
    # assembly origin. All direct children retain their world poses.
    base_shift = source_origin - base_position
    for node in base_body:
        if node.tag in ("body", "geom", "site", "inertial", "joint") and node.get("type") != "free":
            local = np.fromstring(node.get("pos", "0 0 0"), sep=" ") - base_shift
            node.set("pos", " ".join(f"{v:.17g}" for v in local))
    base_body.set("pos", " ".join(f"{v:.17g}" for v in source_origin))

    # Bits 1/2 retain ground contact. Bits 4/8 enable each leg against
    # itself and the chassis, preserving the CAD's adjacent-link exclusions.
    leg_bits = {}
    for side, bit in (("left", 4), ("right", 8)):
        leg_bits.update({f"{side}_{link}_link": bit for link in LEG_LINKS})
        # The convex hulls overlap by 5 mm in valid compressed IK poses.
        ET.SubElement(root.find("contact"), "exclude", {
            "body1": f"{side}_calf_link", "body2": f"{side}_ternary_link",
        })
    for geom in root.find("worldbody").findall("geom"):
        geom.set("contype", "2")
        geom.set("conaffinity", "1")
    for body in root.find("worldbody").iter("body"):
        bit = leg_bits.get(body.get("name"), 0)
        for geom in body.findall("geom"):
            if geom.get("contype") != "0":
                geom.set("contype", str(1 | bit))
                geom.set("conaffinity", str(2 | (12 if body is base_body else bit)))
        for joint in body.findall("joint"):
            name = joint.get("name", "")
            if name in ("left_front1_joint", "left_rear1_joint", "right_front1_joint", "right_rear1_joint"):
                joint.set("armature", "0.0158")
            elif joint.get("type") != "free":
                joint.set("armature", "0" if "wheel" in name else "0.0001")
                # Driven joints and springs get their damping from the bridge.
                joint.set("damping", "0" if name in ("yaw_joint", "pitch_joint", "left_spring2_joint", "right_spring2_joint", "left_wheel_joint", "right_wheel_joint") else "0.01")

    output.write_text(ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n",
                      encoding="utf-8")
    compiled = mujoco.MjModel.from_xml_path(str(output))
    neutral_qpos = compiled.qpos0.copy()
    for joint_name, angle in LEVEL_PITCH_POSE.items():
        neutral_qpos[compiled.joint(joint_name).qposadr] = angle
    qpos = " ".join(f"{v:.17g}" for v in neutral_qpos)
    tree = ET.parse(output)
    root = tree.getroot()
    keyframes = root.find("keyframe")
    if keyframes is None:
        keyframes = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframes, "key", {"name": "holepassleg_v2_neutral", "qpos": qpos})
    tree.write(output, encoding="utf-8", xml_declaration=True)

    model = mujoco.MjModel.from_xml_path(str(output))
    data = mujoco.MjData(model)
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "holepassleg_v2_neutral")
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    mujoco.mj_forward(model, data)
    controlled = (
        "left_front1_joint", "left_rear1_joint", "right_front1_joint", "right_rear1_joint",
        "left_wheel_joint", "right_wheel_joint", "left_spring2_joint", "right_spring2_joint",
    )
    missing = [n for n in controlled if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) < 0]
    if missing:
        raise RuntimeError(f"Missing controlled v2 joints: {missing}")
    for name in ("left_rear1_joint", "right_rear1_joint"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        joint_body = int(model.jnt_bodyid[jid])
        parent = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                   int(model.body_parentid[joint_body]))
        if parent != "base_link":
            raise RuntimeError(f"{name} is parented to {parent}, not base_link")
    errors = []
    for eq_id in range(model.neq):
        if model.eq_type[eq_id] == mujoco.mjtEq.mjEQ_CONNECT:
            a = int(model.eq_obj1id[eq_id])
            b = int(model.eq_obj2id[eq_id])
            errors.append(float(np.linalg.norm(data.site_xpos[a] - data.site_xpos[b])))
    max_error = max(errors, default=0.0)
    if max_error > 1e-5:
        raise RuntimeError(f"Neutral closure residual {max_error*1000:.4f} mm")

    for existing in mesh_out.iterdir():
        if existing.is_file() and existing.name not in mesh_names and not existing.name.startswith("map_3v3_"):
            existing.unlink()

    manifest = {
        "asset": "holepassleg_v2",
        "source_mjcf": str(source), "source_mjcf_sha256": sha256(source),
        "training_model_json_sha256": sha256(MODEL_JSON) if MODEL_JSON.exists() else None,
        "imu_site_source_origin_m": source_origin.tolist(),
        "base_frame": "training hip reference",
        "training_collision_inventory": colliders,
        "robot_self_collision": True,
        "self_collision_scope": "same-leg links and chassis, excluding adjacent links and calf/ternary",
        "deployment_mjcf": str(output.relative_to(REPO) if output.is_relative_to(REPO) else output),
        "deployment_mjcf_sha256": sha256(output),
        "joint_name_mapping": JOINT_RENAMES,
        "rear_hip_motors_parented_to_base_link": True,
        "slider_range_m": limits["left_spring2_joint"],
        "neutral_keyframe": "holepassleg_v2_neutral", "qpos_size": model.nq,
        "closure_count": len(errors), "neutral_max_closure_error_mm": max_error * 1000,
        "mesh_count": len(mesh_names),
        "reset_ik_table": reset_ik_table.name,
        "reset_ik_table_sha256": sha256(reset_ik_table),
    }
    (output.parent / "asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
