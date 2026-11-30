#!/usr/bin/env python3
"""Author the independent gas-slider USD from prepare_holepassleg_v2.py output."""
import json
from pathlib import Path

from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2"


def vec(v): return Gf.Vec3f(*map(float, v))
def quat(q): return Gf.Quatf(float(q[0]), vec(q[1:]))


def main():
    doc = json.loads((OUT/"model.json").read_text())
    arrays = np.load(OUT/"model_data.npz")
    path = OUT/"holepassleg_v2.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, "/holepassleg_v2")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/holepassleg_v2/base_link")
    parent = "/holepassleg_v2/base_link/"
    for b in doc["bodies"]:
        xf = UsdGeom.Xform.Define(stage, parent+b["name"])
        xf.AddTranslateOp().Set(Gf.Vec3d(*b["position"]))
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        mass = UsdPhysics.MassAPI.Apply(xf.GetPrim())
        mass.CreateMassAttr(float(b["mass"]))
        mass.CreateCenterOfMassAttr(vec(b["com"]))
        mass.CreateDiagonalInertiaAttr(vec(b["inertia"]))
        mass.CreatePrincipalAxesAttr(quat(b["inertia_quat"]))
    art = UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(parent+"base_link"))
    physx = PhysxSchema.PhysxArticulationAPI.Apply(art.GetPrim())
    physx.CreateEnabledSelfCollisionsAttr(False)
    physx.CreateSolverPositionIterationCountAttr(12)
    physx.CreateSolverVelocityIterationCountAttr(6)
    # Store shared mesh topology once; body references remain editable for contact sensors.
    lib = "/mesh_library"
    UsdGeom.Scope.Define(stage, lib)
    UsdGeom.Imageable(stage.GetPrimAtPath(lib)).CreateVisibilityAttr("invisible")
    for key in arrays.files:
        if not key.startswith("v") or not key[1:].isdigit(): continue
        i=int(key[1:]);mesh=UsdGeom.Mesh.Define(stage,f"{lib}/mesh{i}")
        vertices=arrays[key];faces=arrays[f"f{i}"]
        mesh.CreatePointsAttr(vertices.tolist())
        mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        mesh.CreateFaceVertexCountsAttr([3]*len(faces))
        mesh.CreateSubdivisionSchemeAttr("none")
    bounds={}; inventory={}
    for i,g in enumerate(doc["geoms"]):
        name=g["body"];p=f"{parent}{name}/geom{i}"
        mesh=UsdGeom.Mesh.Define(stage,p)
        mesh.GetPrim().GetReferences().AddInternalReference(f"{lib}/mesh{g['mesh']}")
        mesh.CreateVisibilityAttr("inherited")
        mesh.AddTranslateOp().Set(Gf.Vec3d(*g["position"]))
        mesh.AddOrientOp().Set(quat(g["quat"]))
        mesh.CreateDisplayColorAttr([vec(g["rgba"][:3])])
        q=quat(g["quat"]);rot=Gf.Matrix3d(Gf.Rotation(Gf.Quatd(q)))
        verts=arrays[f"v{g['mesh']}"] @ np.array(rot) + np.array(g["position"])
        bounds.setdefault(name,[]).append(verts)
        if "wheel_link" not in name and "chassis_roller_" not in name:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            inventory[name]=inventory.get(name,0)+1
    for name, vs in bounds.items():
        if "wheel_link" not in name and "chassis_roller_" not in name: continue
        vertices=np.concatenate(vs);lo=vertices.min(axis=0);hi=vertices.max(axis=0)
        cylinder=UsdGeom.Cylinder.Define(stage,f"{parent}{name}/contact_cylinder")
        cylinder.CreateAxisAttr("Y")
        radius=.06 if "wheel_link" in name else float(max(hi[0]-lo[0],hi[2]-lo[2])/2)
        cylinder.CreateRadiusAttr(radius); cylinder.CreateHeightAttr(float(hi[1]-lo[1]))
        center=(lo+hi)/2
        # The drive-wheel axis must remain on the revolute center in X/Z.
        if "wheel_link" in name: center[[0,2]]=0.
        cylinder.AddTranslateOp().Set(Gf.Vec3d(*center))
        cylinder.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        inventory[name]=dict(radius=radius,width=float(hi[1]-lo[1]),center=center.tolist())
    joints="/holepassleg_v2/joints/"
    UsdGeom.Scope.Define(stage,joints[:-1])
    for j in doc["joints"]:
        cls=UsdPhysics.PrismaticJoint if j["slide"] else UsdPhysics.RevoluteJoint
        joint=cls.Define(stage,joints+j["name"])
        joint.CreateBody0Rel().SetTargets([Sdf.Path(parent+j["body0"])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(parent+j["body1"])])
        joint.CreateAxisAttr("X")
        r=Gf.Rotation(Gf.Vec3d(1,0,0),Gf.Vec3d(*j["axis"])).GetQuat()
        for n in (0,1):
            getattr(joint,f"CreateLocalPos{n}Attr")(vec(j[f"pos{n}"]))
            getattr(joint,f"CreateLocalRot{n}Attr")(Gf.Quatf(r))
        if j["slide"]:
            joint.CreateLowerLimitAttr(doc["spring"]["q_min_m"])
            joint.CreateUpperLimitAttr(doc["spring"]["q_max_m"])
        joint.CreateCollisionEnabledAttr(False)
        PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateArmatureAttr(.0001)
    for j in doc["closures"]:
        joint=UsdPhysics.SphericalJoint.Define(stage,joints+j["name"])
        joint.CreateBody0Rel().SetTargets([Sdf.Path(parent+j["body0"])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(parent+j["body1"])])
        joint.CreateLocalPos0Attr(vec(j["pos0"]));joint.CreateLocalPos1Attr(vec(j["pos1"]))
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateCollisionEnabledAttr(False)
    stage.GetRootLayer().Save()
    (OUT/"colliders.json").write_text(json.dumps(inventory,indent=2)+"\n")
    print(f"USD written: {path}; {len(doc['bodies'])} bodies, {len(doc['joints'])} tree joints, {len(doc['closures'])} closures",flush=True)


try: main()
finally: app.close()
