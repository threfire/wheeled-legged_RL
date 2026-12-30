"""Holepass-v2 rough-terrain locomotion with the shared jump pretraining hook."""

import torch

from .progressive_pretraining_env_v2 import HolepassV2ProgressivePretrainingEnv


class HolepassV2RoughEnv(HolepassV2ProgressivePretrainingEnv):
    """V14-style rough terrain using Holepass-v2 assets and observations."""

    def _height_review_mask(self, env_ids):
        # 默认地形课程关闭车高复习。初始化地形时，落地状态缓冲区尚未建立。
        return None

    def _height_command_candidate_mask(self, env_ids):
        review = self._height_review_mask(env_ids)
        if review is None:
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        return review & super()._height_command_candidate_mask(env_ids)
