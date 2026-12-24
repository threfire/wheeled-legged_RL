#!/usr/bin/env python3
"""Create a Rough-only USD layer with box collisions for upper assemblies."""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ASSET_DIR = (
    Path(__file__).resolve().parents[1]
    / "source/agent_world/agent_world/assets/usd_files/holepassleg_v2"
)


def main():
    path = ASSET_DIR / "holepassleg_v2_upper_simple.usda"
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = ["holepassleg_v2.usdc"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/holepassleg_v2"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], False, True)
    for name in ("gimbal_yaw_link", "gimbal_pitch_link", "feeder_link"):
        body = stage.GetPrimAtPath(f"/holepassleg_v2/base_link/{name}")
        bounds = Gf.Range3d()
        colliders = [
            prim for prim in Usd.PrimRange(body)
            if prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        ]
        if not colliders:
            raise RuntimeError(f"No original colliders found on {name}")
        for prim in colliders:
            bounds.UnionWith(cache.ComputeRelativeBound(prim, body).ComputeAlignedRange())
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if bounds.IsEmpty():
            raise RuntimeError(f"Empty collision bounds on {name}")
        box = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("upper_contact_box"))
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(bounds.GetMidpoint())
        box.AddScaleOp().Set(bounds.GetSize())
        box.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(box.GetPrim()).CreateCollisionEnabledAttr(True)
        print(f"{name}: {len(colliders)} convex hulls -> 1 box; size={bounds.GetSize()}")

    # Share geometry below each body, while mass, joints and contact reports
    # remain on the independent rigid bodies (Isaac Lab's instanceable layout).
    flattened = stage.Flatten()
    geometry_path = ASSET_DIR / "holepassleg_v2_upper_geometry.usdc"
    geometry_stage = Usd.Stage.CreateNew(str(geometry_path))
    UsdGeom.Scope.Define(geometry_stage, "/geometry")
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    for body in bodies:
        children = [child for child in body.GetChildren() if child.IsA(UsdGeom.Gprim)]
        if not children:
            continue
        source_path = Sdf.Path(f"/geometry/{body.GetName()}")
        UsdGeom.Xform.Define(geometry_stage, source_path)
        for child in children:
            Sdf.CopySpec(
                flattened, child.GetPath(), geometry_stage.GetRootLayer(),
                source_path.AppendChild(child.GetName()),
            )
            stage.OverridePrim(child.GetPath()).SetActive(False)
        instance = UsdGeom.Xform.Define(stage, body.GetPath().AppendChild("geometry")).GetPrim()
        instance.GetReferences().AddReference(geometry_path.name, source_path)
        instance.SetInstanceable(True)
    geometry_stage.GetRootLayer().Save()
    stage.GetRootLayer().Save()
    print(f"USD written: {path}")


if __name__ == "__main__":
    main()
