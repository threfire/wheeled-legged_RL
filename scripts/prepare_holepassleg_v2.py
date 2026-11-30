#!/usr/bin/env python3
"""Compile the CAD MJCF into a frame-correct intermediate asset and reset IK.

Run with a Python containing mujoco/numpy/scipy, then run
build_holepassleg_v2_usd.py with Isaac Lab. Source XML is never modified.
"""
from pathlib import Path
import hashlib
import json
import math

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "MuJoCo_Export_20261129_ThighMount/dogleg_floating.xml"
OUT = ROOT / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2"
LEG = ("hip_thigh", "hip_upper", "knee", "thigh_ternary", "ternary_coupler", "upper_rocker")
MECHANICAL_LEG_RANGE_M = (.1095, .397)
RESET_LEG_RANGE_M = (.12, .34)
JOINT_MAP = dict(zip(LEG, ("front1_joint", "rear1_joint", "front2_joint", "front3_joint", "front4_joint", "rear2_joint")))
BODY_MAP = dict(zip(("thigh_link", "upper_link", "calf_link", "ternary_link", "coupler_link", "rocker_link"),
                    ("front1_link", "rear1_link", "front2_link", "front3_link", "front4_link", "rear2_link")))


def name_map(name, joints=False):
    for side in ("left", "right"):
        if name.startswith(side + "_"):
            rest = name[len(side) + 1:]
            return side + "_" + ((JOINT_MAP if joints else BODY_MAP).get(rest, "wheel_joint" if joints and rest == "wheel" else rest))
    return {"yaw_joint": "gimbal_yaw_joint", "pitch_joint": "gimbal_pitch_joint",
            "yaw_link": "gimbal_yaw_link", "pitch_link": "gimbal_pitch_link"}.get(name, name)


def quat(matrix):
    return Rotation.from_matrix(matrix).as_quat()[[3, 0, 1, 2]].tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(SOURCE))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    hips = [jid(f"{s}_{j}") for s in ("left", "right") for j in ("hip_thigh", "hip_upper")]
    origin = d.xanchor[hips].mean(axis=0)
    centers = np.zeros((m.nbody, 3))
    centers[1] = origin
    for b in range(2, m.nbody):
        assert m.body_jntnum[b] == 1
        centers[b] = d.xanchor[m.body_jntadr[b]]
    doc = dict(source=str(SOURCE.relative_to(ROOT)), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               source_origin=origin.tolist(), total_mass_kg=float(m.body_mass.sum()), bodies=[], joints=[], closures=[], geoms=[])
    arrays = {}
    for b in range(1, m.nbody):
        doc["bodies"].append(dict(name=name_map(m.body(b).name), source_name=m.body(b).name,
            position=(centers[b]-origin).tolist(), mass=float(m.body_mass[b]),
            com=(d.xipos[b]-centers[b]).tolist(), inertia=m.body_inertia[b].tolist(),
            inertia_quat=quat(d.ximat[b].reshape(3, 3))))
    for j in range(1, m.njnt):  # skip free root
        b = int(m.jnt_bodyid[j]); p = int(m.body_parentid[b])
        # The CAD export puts upper beneath thigh. The real motor stator is
        # attached to the chassis, so both hip drives must act on the chassis.
        source_parent = p
        if m.joint(j).name in ("left_hip_upper", "right_hip_upper"):
            p = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        doc["joints"].append(dict(name=name_map(m.joint(j).name, True), source_name=m.joint(j).name,
            body0=name_map(m.body(p).name), body1=name_map(m.body(b).name),
            source_body0=name_map(m.body(source_parent).name),
            pos0=(d.xanchor[j]-centers[p]).tolist(), pos1=(d.xanchor[j]-centers[b]).tolist(),
            axis=d.xaxis[j].tolist(), slide=bool(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE)))
    for e in range(m.neq):
        a, b = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        ba, bb = int(m.site_bodyid[a]), int(m.site_bodyid[b])
        doc["closures"].append(dict(name=m.equality(e).name, body0=name_map(m.body(ba).name),
            body1=name_map(m.body(bb).name), pos0=(d.site_xpos[a]-centers[ba]).tolist(),
            pos1=(d.site_xpos[b]-centers[bb]).tolist()))
    assert max(np.linalg.norm(d.site_xpos[int(m.eq_obj1id[e])]-d.site_xpos[int(m.eq_obj2id[e])]) for e in range(m.neq)) < 1e-10
    for mesh in range(m.nmesh):
        v, nv = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
        f, nf = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
        arrays[f"v{mesh}"] = m.mesh_vert[v:v+nv].copy()
        arrays[f"f{mesh}"] = m.mesh_face[f:f+nf].copy()
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        if b == 0: continue  # ground belongs to task
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        doc["geoms"].append(dict(body=name_map(m.body(b).name), mesh=int(m.geom_dataid[g]),
            position=(d.geom_xpos[g]-centers[b]).tolist(), quat=quat(d.geom_xmat[g].reshape(3, 3)), rgba=m.geom_rgba[g].tolist()))
    # Solve in source MJCF coordinates first (front absolute, rear relative).
    lengths = np.linspace(*MECHANICAL_LEG_RANGE_M, 576)
    tables, axes, eye0, eye_distance0, max_errors = [], [], [], [], []
    for side in ("left", "right"):
        js = [jid(f"{side}_{n}") for n in LEG]
        rear, slide = jid(f"{side}_gas_spring_rear_mount"), jid(f"{side}_gas_spring_slider")
        slots = [int(m.jnt_qposadr[j]) for j in js + [rear, slide]]
        w = jid(f"{side}_wheel")
        hip = d.xanchor[js[0]].copy()
        eqs = [e for e in range(m.neq) if m.equality(e).name.startswith(side)]
        pairs = [(int(m.eq_obj1id[e]), int(m.eq_obj2id[e])) for e in eqs]
        spring_pairs = [(a,b) for (a,b),e in zip(pairs,eqs) if "gas_spring" in m.equality(e).name]
        eye = np.mean([d.site_xpos[a] for a,b in spring_pairs], axis=0)
        axes.append(d.xaxis[slide].copy())
        eye0.append(float(np.dot(eye-d.xanchor[rear], d.xaxis[slide])))
        eye_distance0.append(float(np.linalg.norm(eye-d.xanchor[rear])))

        def residual(q, length):
            d.qpos[slots] = q
            mujoco.mj_forward(m, d)
            r = [(d.site_xpos[a]-d.site_xpos[b])*1000 for a,b in pairs]
            r.append((d.xanchor[w, [0,2]]-hip[[0,2]]-np.array([0.,-length]))*1000)
            return np.concatenate(r)

        q = np.zeros(8); table=[]
        for length in lengths:
            fit = least_squares(residual,q,args=(length,), max_nfev=100,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            q=fit.x
            error=float(np.max(np.abs(residual(q,length))))
            if error > 1e-4: raise RuntimeError((side,length,error))
            table.append(q.copy());max_errors.append(error)
        tables.append(table)
        d.qpos[:]=m.qpos0
        mujoco.mj_forward(m,d)
    tables=np.array(tables)
    # Validate interpolated resets including full-leg rotations, on held-out targets.
    rng=np.random.default_rng(20261130); interp_error=0.
    for _ in range(500):
        d.qpos[:]=m.qpos0
        for si,side in enumerate(("left","right")):
            length=rng.uniform(*MECHANICAL_LEG_RANGE_M);angle=rng.uniform(-2.0944,2.3562)
            q=np.array([np.interp(length,lengths,tables[si,:,j]) for j in range(8)])
            q[0]-=angle
            js=[jid(f"{side}_{n}") for n in LEG+("gas_spring_rear_mount","gas_spring_slider")]
            d.qpos[m.jnt_qposadr[js]]=q
        mujoco.mj_forward(m,d)
        interp_error=max(interp_error,max(np.linalg.norm(d.site_xpos[int(m.eq_obj1id[e])]-d.site_xpos[int(m.eq_obj2id[e])]) for e in range(m.neq)))
    # Store the runtime coordinates matching the reparented USD: both hip
    # angles are relative to base. The spring/passive joint coordinates stay
    # unchanged. At a nonzero leg angle BOTH hip coordinates rotate together.
    tables[:, :, 1] += tables[:, :, 0]
    arrays["lengths"] = lengths
    arrays["joint_pos"] = tables
    arrays["joint_coordinates"] = np.asarray("both_hips_relative_to_base")
    # Independent FK of the authored tree against source MJCF, including all
    # link frames and spring bodies, catches coordinate/parent mismatches.
    zero_data = mujoco.MjData(m)
    mujoco.mj_forward(m, zero_data)
    frame_offsets = {b: zero_data.xmat[b].reshape(3,3).T @ (centers[b]-zero_data.xpos[b])
                     for b in range(1,m.nbody)}
    fk_error = 0.
    for _ in range(100):
        d.qpos[:] = m.qpos0
        runtime_q = {}
        for si,side in enumerate(("left","right")):
            length=rng.uniform(*MECHANICAL_LEG_RANGE_M);angle=rng.uniform(-math.pi/2,math.pi*.75)
            q=np.array([np.interp(length,lengths,tables[si,:,j]) for j in range(8)])
            q[:2] -= angle
            names=[f"{side}_{name}" for name in LEG+("gas_spring_rear_mount","gas_spring_slider")]
            runtime_q.update({name_map(name,True):value for name,value in zip(names,q)})
            q_source=q.copy();q_source[1]-=q_source[0]
            d.qpos[m.jnt_qposadr[[jid(name) for name in names]]] = q_source
        mujoco.mj_forward(m,d)
        positions={"base_link":np.zeros(3)};rotations={"base_link":np.eye(3)}
        pending=list(doc["joints"])
        while pending:
            remaining=[]
            for joint in pending:
                parent,child=joint["body0"],joint["body1"]
                if parent not in positions:
                    remaining.append(joint);continue
                q=runtime_q.get(joint["name"],0.);axis=np.array(joint["axis"])
                R=np.eye(3) if joint["slide"] else Rotation.from_rotvec(axis*q).as_matrix()
                rotations[child]=rotations[parent]@R
                offset=np.array(joint["pos0"])+(axis*q if joint["slide"] else 0.)
                positions[child]=positions[parent]+rotations[parent]@offset-rotations[child]@np.array(joint["pos1"])
            if len(remaining)==len(pending):raise RuntimeError("Runtime joint tree cannot be resolved")
            pending=remaining
        for b in range(1,m.nbody):
            expected=d.xpos[b]+d.xmat[b].reshape(3,3)@frame_offsets[b]-origin
            fk_error=max(fk_error,float(np.linalg.norm(positions[name_map(m.body(b).name)]-expected)))
    if fk_error>1e-8:raise RuntimeError(f"Chassis hip coordinate conversion changed link positions: {fk_error} m")
    q_compressed = tables[:, 0, -1]
    q_extended = tables[:, -1, -1]
    if not np.allclose(q_compressed, q_compressed[0], atol=1e-9) or not np.allclose(q_extended, q_extended[0], atol=1e-9):
        raise RuntimeError("Left/right spring endpoints differ; configure per-side calibration")
    reset_mask = (lengths >= RESET_LEG_RANGE_M[0]) & (lengths <= RESET_LEG_RANGE_M[1])
    doc["spring"] = dict(axis_world_zero=np.array(axes).tolist(), eye_axial_zero_m=eye0,
        eye_center_distance_zero_m=eye_distance0,
        stroke_m=float(q_extended[0]-q_compressed[0]),
        q_min_m=float(q_compressed[0]), q_max_m=float(q_extended[0]),
        compressed_leg_length_m=MECHANICAL_LEG_RANGE_M[0], extended_leg_length_m=MECHANICAL_LEG_RANGE_M[1],
        compressed_force_N=600., extended_force_N=400.,
        reference="User hardware endpoints: leg 109.5 mm compressed / 397 mm extended; XML IK derives slider endpoints. V14 damping/randomization retained.",
        reset_q_min_m=tables[:,reset_mask,-1].min(axis=1).tolist(), reset_q_max_m=tables[:,reset_mask,-1].max(axis=1).tolist(),
        reset_rear_angle_range_rad=[float(tables[:,:,-2].min()),float(tables[:,:,-2].max())])
    doc["ik"] = dict(length_range_m=list(MECHANICAL_LEG_RANGE_M), reset_length_range_m=list(RESET_LEG_RANGE_M), max_solve_component_error_mm=max(max_errors),
        joint_coordinates="both_hips_relative_to_base", action_reference="xml_zero_125mm",
        target_angle_range_deg=[-200., 200.],
        reparented_fk_samples=100, max_reparented_body_position_error_mm=fk_error*1000,
        heldout_samples=500,max_interpolated_closure_error_mm=interp_error*1000)
    (OUT/"model.json").write_text(json.dumps(doc,indent=2)+"\n")
    np.savez_compressed(OUT/"model_data.npz",**arrays)
    print(json.dumps({k:doc[k] for k in ("total_mass_kg","spring","ik")},indent=2))


if __name__ == "__main__": main()
