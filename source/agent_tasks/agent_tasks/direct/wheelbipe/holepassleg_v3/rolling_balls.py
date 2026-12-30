"""局部弹丸池。两组各三排、每排两球，滚动和碰撞交给 PhysX。"""
import math
import random

import torch


BANK_SIZE = 6
BALL_COUNT = 2 * BANK_SIZE


def create_collection(cfg, seed):
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg, RigidObjectCollection, RigidObjectCollectionCfg

    # 每个槽位生成一套物性，在克隆间共享。重排位置时打乱槽位，不在仿真循环改 CPU 材质。
    rng = random.Random(seed)
    objects = {}
    for i in range(BALL_COUNT):
        name = f"RollingBall_{i:02d}"
        friction = rng.uniform(*cfg["sliding_friction"])
        objects[name] = RigidObjectCfg(
            prim_path=f"/World/envs/env_.*/{name}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(1.5, i * .05, .1)),
            spawn=sim.SphereCfg(
                radius=cfg["diameter_m"] / 2,
                rigid_props=sim.RigidBodyPropertiesCfg(
                    kinematic_enabled=False, disable_gravity=False,
                    angular_damping=rng.uniform(*cfg["angular_damping"]),
                    max_angular_velocity=180000., max_depenetration_velocity=2.,
                ),
                mass_props=sim.MassPropertiesCfg(mass=rng.uniform(*cfg["mass_kg"])),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                # 绝对路径位于克隆子树外，同一槽位的所有环境共用一份物理材质。
                physics_material_path=f"/World/RollingBallMaterials/{name}",
                physics_material=sim.RigidBodyMaterialCfg(
                    static_friction=friction, dynamic_friction=friction, friction_combine_mode="multiply",
                    restitution=rng.uniform(*cfg["restitution"]), restitution_combine_mode="max",
                ),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(.72, 1., .04)),
            ),
        )
    return RigidObjectCollection(RigidObjectCollectionCfg(rigid_objects=objects))


class RollingBallPool:
    def __init__(self, objects, cfg, terrain):
        self.objects, self.cfg, self.terrain = objects, cfg, terrain
        count = len(terrain.env_origins)
        device = terrain.env_origins.device
        self.pitch = cfg["pitch_m"]
        self.radius = .5 * cfg["diameter_m"]
        self.half_size = .5 * min(terrain.cfg.terrain_generator.size)
        self.active = torch.zeros(count, dtype=torch.bool, device=device)
        self.initialized = torch.zeros_like(self.active)
        self.centers = torch.zeros(count, 2, device=device)
        self.spawn_xy = torch.zeros(count, BALL_COUNT, 2, device=device)
        self.displaced = torch.zeros(count, BALL_COUNT, dtype=torch.bool, device=device)
        self.front_distance = torch.zeros(count, device=device)
        self.entered = torch.zeros_like(self.active)
        self.slots = torch.arange(BALL_COUNT, device=device).view(2, BANK_SIZE)
        self.layout = self.pitch * torch.tensor(
            [(x, y) for x in (-1., 0., 1.) for y in (-.5, .5)], device=device
        )

    def _write(self, ids, xy, z, slots=None):
        state = xy.new_zeros((*xy.shape[:2], 13))
        state[..., :2] = xy
        state[..., 2] = z[:, None] + self.radius + .0002
        state[..., 3] = 1.  # wxyz，线速度与角速度均清零
        self.objects.write_object_state_to_sim(state, env_ids=ids, object_ids=slots)

    def _bank(self, x, y):
        # 30 cm 网格横向移相，随机让一列接近左或右轮迹，避免两列总从轮间穿过。
        side = torch.randint(2, x.shape, device=x.device) * 2 - 1
        y = y + side * (self.cfg["track_half_width_m"] - self.pitch / 2)
        y = y + (torch.rand_like(y) * 2 - 1) * self.cfg["lane_jitter_m"]
        order = torch.rand(len(x), BANK_SIZE, device=x.device).argsort(dim=1)
        return self.layout[order] + torch.stack((x, y), dim=1)[:, None, :]

    def _park(self, ids):
        # 未参与组停在最后一列的平面上，分散布置并允许休眠，避免把动态球扔到地下自由落体。
        rows = self.terrain.terrain_origins.shape[0]
        side = math.ceil(math.sqrt(len(self.active) / rows))
        index = ids // rows
        origins = self.terrain.terrain_origins[ids % rows, -1]
        centers = (torch.stack((index // side, index % side), dim=1) - (side - 1) / 2) * (
            (2 * self.half_size - .5) / side
        )
        slots = self.slots.flatten()
        offsets = torch.stack((slots // 4 - 1., slots % 4 - 1.5), dim=1) * .03
        self._write(ids, (origins[:, :2] + centers)[:, None, :] + offsets, origins[:, 2])

    def reset(self, ids, selected):
        park = ids[~selected & (~self.initialized[ids] | self.active[ids])]
        if park.numel():
            self._park(park)
        self.active[ids] = selected
        self.initialized[ids] = True
        ids = ids[selected]
        if not ids.numel():
            return
        origins = self.terrain.env_origins[ids]
        difficulty = self.terrain.terrain_levels[ids].float() / max(1, self.terrain.terrain_origins.shape[0] - 1)
        start = 1.65 - 1.05 * difficulty
        self.front_distance[ids] = start
        self.entered[ids] = False
        self.displaced[ids] = False
        sign = torch.randint(2, start.shape, device=ids.device) * 2 - 1
        offset = sign * (start + self.pitch)
        centers = origins[:, :1] + torch.stack((offset, -offset), dim=1)
        self.centers[ids] = centers
        xy = torch.cat([self._bank(centers[:, i], origins[:, 1]) for i in (0, 1)], dim=1)
        self.spawn_xy[ids] = xy
        self._write(ids, xy, origins[:, 2])

    def advance(self, root_xy, vx, reached, *, wheel_xy=None, exposed=None):
        """第三个参数保留原始弹丸移位统计。轮迹附近的新扰动另计，交由课程判定是否通过。"""
        ids = self.active.nonzero(as_tuple=False).flatten()
        if not ids.numel():
            return
        xy = self.objects.data.object_pos_w[ids, :, :2]
        spawn = self.spawn_xy[ids]
        moved = (xy - spawn).square().sum(dim=2) >= self.cfg["diameter_m"] ** 2
        reached[ids] |= moved.any(1)
        if exposed is not None:
            # 4 个控制步的检查间隔约为 80 ms，允许沿行驶方向最多 24 cm 的采样偏移。
            offset = (spawn[:, :, None, :] - wheel_xy[ids, None, :, :]).abs()
            near_track = ((offset[..., 0] <= .24) & (offset[..., 1] <= .09)).any(2)
            exposed[ids] |= (moved & ~self.displaced[ids] & near_track).any(1)
        self.displaced[ids] |= moved
        # 一组完全落在车后，且没有球仍贴近车身时，才可转移到行进方向的下一段。
        root = root_xy[ids]
        direction = vx[ids].sign()
        origin = self.terrain.env_origins[ids]
        # 首次接近前排前冻结两组弹丸，防止起步来回修正方向改变初始净空。
        self.entered[ids] |= (root[:, 0] - origin[:, 0]).abs() >= self.front_distance[ids] - .24
        clearance = self.cfg["clearance_m"]
        centers = self.centers[ids]
        distances = (xy - root[:, None, :]).square().sum(dim=2)
        for bank in (0, 1):
            slots = self.slots[bank]
            behind = (root[:, 0] - centers[:, bank]) * direction > self.pitch + clearance
            safe = distances[:, slots].amin(dim=1) > clearance**2
            # 另一组的末排后再隔一个球距。若车已越过整组，重新留足起步间隙。
            lead = (centers[:, 1 - bank] - root[:, 0]) * direction
            ahead = torch.maximum(lead + 3 * self.pitch, torch.full_like(lead, clearance + self.pitch))
            x = root[:, 0] + direction * ahead
            inside = ((x - origin[:, 0]).abs() + self.pitch < self.half_size - .05) & (
                (root[:, 1] - origin[:, 1]).abs() < self.half_size - .35
            )
            trailing = (centers[:, bank] - centers[:, 1 - bank]) * direction < 0
            move = self.entered[ids] & behind & safe & inside & (vx[ids].abs() > .15) & trailing
            target = ids[move]
            if not target.numel():
                continue
            new_xy = self._bank(x[move], root[move, 1])
            self.centers[target, bank] = x[move]
            self.spawn_xy[target[:, None], slots] = new_xy
            self.displaced[target[:, None], slots] = False
            self._write(target, new_xy, origin[move, 2], slots)
