"""从 V2 的 CAD 转换结果提取双腿、四个髋电机和裸骨架。"""
import json
from pathlib import Path


def frame_model(source: Path):
    doc = json.loads((source / "model.json").read_text(encoding="utf-8"))
    bodies = [b for b in doc["bodies"] if b["name"].startswith(("left_", "right_"))]
    base = next(b for b in doc["bodies"] if b["name"] == "base_link")
    mass = 10.75 - sum(b["mass"] for b in bodies)
    # 与已用于 MuJoCo 裸车实验的四板骨架共用尺寸和均质包络近似。
    x, y, z = .31, .32, .136
    base.update(mass=mass, com=[0., 0., -.028], inertia_quat=[1., 0., 0., 0.],
                inertia=[mass*(a*a+b*b)/12 for a, b in ((y,z), (x,z), (x,y))])
    doc.update(total_mass_kg=10.75, bodies=[base, *bodies])
    names = {b["name"] for b in doc["bodies"]}
    for key in ("joints", "closures"):
        doc[key] = [j for j in doc[key] if {j["body0"], j["body1"]} <= names]
    # 该版 CAD 中 8009P 的壳体和端盖分别为 mesh 2、3。
    motors = [g for g in doc["geoms"] if g["body"] == "base_link" and g["mesh"] in (2, 3)]
    if (len(names), len(doc["joints"]), len(doc["closures"]), len(motors)) != (19, 18, 12, 8):
        raise ValueError("CAD 结构变化，请核对 V3 髋电机网格和闭链")
    doc["geoms"] = motors + [g for g in doc["geoms"] if g["body"] in names - {"base_link"}]
    doc["plates"] = [
        *[dict(center=[0., side, -.028], size=[.31, .01, .136]) for side in (-.155, .155)],
        *[dict(center=[0., 0., h], size=[.272, .30, .008]) for h in (-.09, .034)],
    ]
    return doc
