"""V3 混合地形的跳跃复习和越界处理。"""
import torch

from ..holepassleg_v2.rough_env_v2 import HolepassV2RoughEnv


class RoughCourseEnv(HolepassV2RoughEnv):
    def _disable_terrain_special_modes(self, env_ids):
        # 清除冲刺或自旋会重采普通指令，包括随机目标航向。恢复本回合的轴向目标。
        affected = super()._disable_terrain_special_modes(env_ids)
        if affected.numel():
            self._sync_heading_command_target_to_reset_heading(affected)
        return affected

    def _jump_review_mask(self, ids):
        # 跳跃高度以出生点为基准，只在平地复习。
        gen = self.cfg.terrain.terrain_generator
        share = gen.sub_terrains["plane_for_rm_rot"].proportion
        return self.terrain.terrain_types[ids] < round(gen.num_cols * share)

    def _jump_reset_draw(self, ids):
        flat = self._jump_review_mask(ids)
        # 挑战地块回合通常较短，按本批实际平地比例折算，保持约 5% 和原地/移动 2:1。
        fraction = self.cfg.unified_jump_course_cfg["reset_fraction"]
        flat_share = flat.float().sum() / max(len(ids), 1)
        draw = torch.rand(len(ids), device=self.device) * flat_share.clamp_min(fraction)
        return torch.where(flat, draw, 1.0)

    def _get_rough_terrain_boundary_time_out(self):
        cfg = self.cfg.rough_terrain_boundary_reset_cfg
        outside = super()._get_rough_terrain_boundary_time_out()
        if not cfg["enabled"]:
            return outside
        # 平地可连续跨列、跨行行驶。其他地块在到达边界前按超时复位，
        # 防止跨入相邻难度、从高台侧边跌落，或驶离训练地形。
        gen = self.cfg.terrain.terrain_generator
        nflat = round(gen.num_cols * gen.sub_terrains["plane_for_rm_rot"].proportion)
        x, y = gen.size
        margin = cfg["margin"]
        pos = self.robot.data.root_pos_w[:, :2]
        flat_end = (nflat - gen.num_cols / 2) * y - margin
        offset = (pos - self.terrain.env_origins[:, :2]).abs()
        left_tile = (offset[:, 0] > x / 2 - margin) | (offset[:, 1] > y / 2 - margin)
        return outside | torch.where(self.terrain.terrain_types < nflat, pos[:, 1] > flat_end, left_tile)
