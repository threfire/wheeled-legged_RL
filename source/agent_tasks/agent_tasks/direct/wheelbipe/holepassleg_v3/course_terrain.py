"""V3 地形几何，坐标从地块左下角起算，长度单位为米。"""
import numpy as np
import trimesh


def _box(x0, x1, y0, y1, bottom, top):
    return trimesh.creation.box(
        extents=(x1 - x0, y1 - y0, top - bottom),
        transform=trimesh.transformations.translation_matrix(
            ((x0 + x1) / 2, (y0 + y1) / 2, (bottom + top) / 2)
        ),
    )


def spherical_pellets(difficulty, cfg):
    """整片格点旋转和移相，保持球心间距。静态碰撞网格不模拟弹丸滚动。"""
    length, width = cfg.size
    radius = cfg.diameter_m / 2
    pitch = cfg.spacing_m
    if not 0 < 2 * radius <= pitch:
        raise ValueError("球径必须为正且不能超过球心间距")
    origin = np.array([length / 2, width / 2, 0.0])
    ground = _box(0, length, 0, width, -cfg.ground_thickness, 0)
    n = int(np.ceil(np.hypot(length, width) / (2 * pitch))) + 1
    grid = np.arange(-n, n + 1) * pitch
    xy = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    angle = np.random.uniform(0, np.pi / 2)
    c, s = np.cos(angle), np.sin(angle)
    xy = xy @ np.array([[c, -s], [s, c]]) + np.random.uniform(-pitch / 2, pitch / 2, 2)
    # 难度提高时缩短无障碍起步距离，最小值仍大于轮心的复位偏移。
    clear = 1.65 - 1.05 * difficulty
    inside = (np.abs(xy) <= origin[:2] - radius).all(axis=1)
    xy = xy[inside & (np.linalg.norm(xy, axis=1) >= clear)] + origin[:2]
    if not len(xy):
        raise ValueError("地块过小，无法在起步区外放置弹丸")
    sphere = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    centers = np.column_stack((xy, np.full(len(xy), radius)))
    vertices = sphere.vertices[None, :, :] + centers[:, None, :]
    faces = sphere.faces[None, :, :] + np.arange(len(xy))[:, None, None] * len(sphere.vertices)
    field = trimesh.Trimesh(vertices.reshape(-1, 3), faces.reshape(-1, 3), process=False)
    return [ground, field], origin


def split_level(difficulty, cfg):
    """沿 ±X 驶出中央平地后双轮分居 Y 分界线两侧，前后高侧相反。"""
    length, width = cfg.size
    x, y = length / 2, width / 2
    run = cfg.approach_m
    low, high = cfg.height_range_m
    dz = low + (high - low) * difficulty
    if not 0 < run < x or not 0 < low <= high:
        raise ValueError("四象限起步区或高差无效")
    meshes = [_box(0, length, 0, width, -cfg.ground_thickness, 0)]
    # 每个方向仅给一侧加高，另一侧沿用基面，避免共面重复接触。
    meshes.extend((_box(0, x - run, 0, y, 0, dz), _box(x + run, length, y, width, 0, dz)))
    return meshes, np.array((x, y, 0.0))


def symmetric_stairs(difficulty, cfg):
    """从中央平地沿 ±X 进入等高差直台阶，末级一直铺到地块边缘。"""
    length, width = cfg.size
    x = length / 2
    low, high = cfg.height_range_m
    count, approach, tread = cfg.step_count, cfg.approach_m, cfg.tread_m
    if count < 1 or not 0 < low <= high or cfg.ground_thickness <= 0:
        raise ValueError("台阶级数、高差或地基厚度无效")
    if approach <= 0 or (count > 1 and tread <= 0) or approach + (count - 1) * tread >= x:
        raise ValueError("起步区或踏面宽度无效，末级必须留有落脚空间")

    # Isaac Lab 在每行内随机扰动难度，按行还原评分所用的固定级高。
    row = min(4, max(0, int(difficulty * 5)))
    height = low + (high - low) * row / 4
    rise = -height if cfg.descending else height
    # 各段独占一段 X 区间并填至同一底面，下降时不在零高度保留覆盖层。
    bottom = min(0.0, count * rise) - cfg.ground_thickness
    meshes = [_box(x - approach, x + approach, 0, width, bottom, 0)]
    for i in range(count):
        near = approach + i * tread
        far = approach + (i + 1) * tread if i + 1 < count else x
        top = (i + 1) * rise
        meshes.append(_box(x - far, x - near, 0, width, bottom, top))
        meshes.append(_box(x + near, x + far, 0, width, bottom, top))
    return meshes, np.array((x, width / 2, 0.0))
