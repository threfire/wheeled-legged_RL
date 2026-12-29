#!/usr/bin/env python3
"""组装 Holepass 机器人和 RMUL 2027 场地，共用独立场地包。"""
import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPOSITORY_ROOT / "src/resources/robot_descriptions/holepassleg_v2/mjcf"
ARENA = REPOSITORY_ROOT.parent / "RMUL2027_Arena" / "scene.xml"
SCENE_PATH = ROBOT_DIR / "holepassleg_v2_map.xml"
# 红方补给区地胶高出场地基面 2 mm，弹丸队列保持在补给区内。
SPAWN_XY = (0.6, -1.0)
MAP_FLOOR_TOP = 0.002


# RoboMaster 17 mm fluorescent projectile, TPU 90 +/- 5 Shore A (RMUC 2026 V1.3.0, 4.6.2).
# Offsets in mm from spawn. First left, then right, then both tracks and a cluster.
ENTRY_OFFSETS_MM = (
    (370, 224), (560, -224), (745, 224), (745, -224),
    (900, 214), (924, 237), (963, 222), (995, 250),
    (905, -210), (932, -233), (965, -218), (997, -245),
)


def projectile_offsets_mm():
    yield from ENTRY_OFFSETS_MM
    # Repeatable scatter across both tracks inside the red supply zone.
    # 60 mm spacing and +/-18 mm jitter leave at least 24 mm between centers.
    rng = random.Random(2027)
    for row in range(6):
        for col in range(18):
            yield (1050 + row * 60 + rng.randint(-18, 18),
                   -510 + col * 60 + rng.randint(-18, 18))


def add_projectiles(world, qpos):
    # Append after the robot so all existing joint indices remain unchanged.
    for i, (dx, dy) in enumerate(projectile_offsets_mm(), 1):
        name = f"rm_ball_{i:02d}"
        pos = [f"{SPAWN_XY[0] + dx / 1000:.4f}", f"{SPAWN_XY[1] + dy / 1000:.4f}",
               f"{MAP_FLOOR_TOP + 0.0084:.4f}"]
        body = ET.SubElement(world, "body", name=name, pos=" ".join(pos))
        ET.SubElement(body, "freejoint", name=name + "_free")
        # Bit 16 pairs with balls, 1/2 with robot and terrain. Higher priority
        # confines estimated contact properties to contacts involving a ball.
        ET.SubElement(body, "geom", name=name, type="sphere", size="0.0084",
                      mass="0.0032", rgba="0.72 1 0.04 1", contype="16",
                      conaffinity="19", priority="1", condim="6",
                      friction="0.65 0.0002 0.00008", solref="0.004 1",
                      solimp="0.90 0.99 0.001")
        qpos.extend([*pos, "1", "0", "0", "0"])


def main() -> None:
    holepass_tree = ET.parse(ROBOT_DIR / "holepassleg_v2.xml")
    holepass_root = holepass_tree.getroot()
    if not ARENA.is_file():
        raise FileNotFoundError(ARENA)
    holepass_root.set("model", "holepassleg_v2_map")
    holepass_root.insert(2, ET.Element("statistic", center="6 -4 0.25", extent="12"))
    # 场地由独立 MJCF 管理，保留机器人和弹丸的关节顺序。
    holepass_root.append(ET.Element("include", file=Path(os.path.relpath(ARENA, ROBOT_DIR)).as_posix()))
    holepass_world = holepass_root.find("worldbody")
    holepass_world.remove(holepass_world.find("geom[@name='swdescribe_ground']"))

    root_body = holepass_world.find("body[@name='base_link']")
    if root_body is None:
        raise RuntimeError("Could not locate the free-root base_link body")
    root_position = [float(value) for value in root_body.get("pos", "").split()]
    if len(root_position) != 3:
        raise RuntimeError("base_link body position must have three components")
    root_position[0], root_position[1] = SPAWN_XY
    root_position[2] += MAP_FLOOR_TOP
    root_body.set("pos", " ".join(f"{value:.15g}" for value in root_position))

    key = holepass_root.find("keyframe/key[@name='holepassleg_v2_neutral']")
    if key is None:
        raise RuntimeError("Could not locate the Holepass-v2 neutral keyframe")
    qpos = key.get("qpos", "").split()
    if len(qpos) < 3:
        raise RuntimeError("Neutral keyframe does not contain a free-root position")
    qpos[:3] = [f"{value:.15g}" for value in root_position]
    add_projectiles(holepass_world, qpos)
    key.set("qpos", " ".join(qpos))

    ET.indent(holepass_tree, space="  ")
    holepass_tree.write(SCENE_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {SCENE_PATH}")
    print(f"Arena: {ARENA}")
    print(f"Robot base spawn: ({root_position[0]:.2f}, {root_position[1]:.2f}, {root_position[2]:.3f}) m")


if __name__ == "__main__":
    main()
