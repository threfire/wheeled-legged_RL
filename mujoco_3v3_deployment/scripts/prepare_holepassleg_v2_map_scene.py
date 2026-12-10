#!/usr/bin/env python3
"""Create the Holepass-v2 MuJoCo scene on the 3v3 STL map."""
import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPOSITORY_ROOT / "src/resources/robot_descriptions/holepassleg_v2/mjcf"
DOGLEG_DIR = REPOSITORY_ROOT / "src/resources/robot_descriptions/dogleg/mjcf"
MAP_MESH_DIR = DOGLEG_DIR / "meshes"
SCENE_PATH = ROBOT_DIR / "holepassleg_v2_map.xml"
MAP_CENTER = (6.5, 4.5)
# The visible STL floor's top face is 20 mm above its origin. Keep collision
# floor and robot spawn aligned to that face to avoid visually embedded wheels.
MAP_FLOOR_TOP = 0.02


def main() -> None:
    holepass_tree = ET.parse(ROBOT_DIR / "holepassleg_v2.xml")
    holepass_root = holepass_tree.getroot()
    dogleg_root = ET.parse(DOGLEG_DIR / "dogleg_floating.xml").getroot()

    holepass_root.set("model", "holepassleg_v2_map")
    holepass_root.insert(
        2,
        ET.Element(
            "statistic",
            {"center": "6.5 4.5 0.35", "extent": "13"},
        ),
    )

    holepass_asset = holepass_root.find("asset")
    dogleg_asset = dogleg_root.find("asset")
    holepass_world = holepass_root.find("worldbody")
    dogleg_world = dogleg_root.find("worldbody")
    if holepass_asset is None or dogleg_asset is None or holepass_world is None or dogleg_world is None:
        raise RuntimeError("Expected MuJoCo asset and worldbody elements were not found")

    map_material = dogleg_asset.find("material[@name='map_3v3_material']")
    if map_material is None:
        raise RuntimeError("Dogleg's default 3v3 map material was not found")
    holepass_asset.append(copy.deepcopy(map_material))

    for element in dogleg_asset:
        if element.tag == "mesh" and element.get("name", "").startswith("map_3v3_component_"):
            holepass_asset.append(copy.deepcopy(element))
            mesh_name = element.get("file")
            if mesh_name:
                shutil.copy2(MAP_MESH_DIR / mesh_name, ROBOT_DIR / "meshes" / mesh_name)

    map_geoms = [
        copy.deepcopy(geom)
        for geom in dogleg_world.findall("geom")
        if geom.get("name", "").startswith("map_3v3_")
    ]
    if len(map_geoms) != 14:
        raise RuntimeError(f"Expected 14 3v3 map visual/collision geoms, found {len(map_geoms)}")
    for geom in map_geoms:
        geom.set("material", "map_3v3_material")
        if geom.get("name") == "map_3v3_floor_collision":
            # Keep the floor at z=0, matching the flat scene height reference.
            # Put the collision box in a hidden render group to avoid z-fighting
            # with the STL floor mesh.
            geom.set("pos", f"6.5 4.5 {MAP_FLOOR_TOP - 0.01:.3f}")
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
            geom.set("group", "4")
        elif geom.get("name") != "map_3v3_component_00_geom":
            # Holepass-v2 robot collision geoms use contype=1/conaffinity=2.
            # Pair terrain as 2/1 so the bit masks permit terrain contact.
            geom.set("contype", "2")
            geom.set("conaffinity", "1")
    holepass_world[:0] = map_geoms

    # The flat-scene ground plane remains in the source robot XML. The 3v3 map
    # provides its own ground mesh and collision floor, so remove the redundant
    # plane to prevent overlapping contacts and the visible floating white slab.
    for geom in list(holepass_world.findall("geom")):
        if geom.get("name") == "swdescribe_ground":
            holepass_world.remove(geom)

    root_body = holepass_world.find("body[@name='base_link']")
    if root_body is None:
        raise RuntimeError("Could not locate the free-root base_link body")
    root_position = [float(value) for value in root_body.get("pos", "").split()]
    if len(root_position) != 3:
        raise RuntimeError("base_link body position must have three components")
    root_position[0], root_position[1] = MAP_CENTER
    root_position[2] += MAP_FLOOR_TOP
    root_body.set("pos", " ".join(f"{value:.15g}" for value in root_position))

    key = holepass_root.find("keyframe/key[@name='holepassleg_v2_neutral']")
    if key is None:
        raise RuntimeError("Could not locate the Holepass-v2 neutral keyframe")
    qpos = key.get("qpos", "").split()
    if len(qpos) < 3:
        raise RuntimeError("Neutral keyframe does not contain a free-root position")
    qpos[:3] = [f"{value:.15g}" for value in root_position]
    key.set("qpos", " ".join(qpos))

    ET.indent(holepass_tree, space="  ")
    holepass_tree.write(SCENE_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {SCENE_PATH}")
    print(f"3v3 map center: ({MAP_CENTER[0]:.2f}, {MAP_CENTER[1]:.2f}) m")
    print(f"Robot base spawn: ({root_position[0]:.2f}, {root_position[1]:.2f}, {root_position[2]:.3f}) m")


if __name__ == "__main__":
    main()
