"""Holepass-v2 rough-terrain locomotion with the shared jump pretraining hook."""

import torch

from .progressive_pretraining_env_v2 import HolepassV2ProgressivePretrainingEnv


class HolepassV2RoughEnv(HolepassV2ProgressivePretrainingEnv):
    """V14-style rough terrain using Holepass-v2 assets and observations."""

    def _height_command_candidate_mask(self, env_ids):
        # Rough-v2 deliberately disables flat height-step buckets. During
        # terrain startup this hook runs before the inherited landing buffers
        # are created, so return an empty candidate set directly.
        return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
