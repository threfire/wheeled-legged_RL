"""V3-History 的训练与导出共用同一网络，无 Isaac Sim 依赖。"""

import torch
from torch import nn


FRAME_DIM = 35
HISTORY_FRAMES = 4
POLICY_DIM = FRAME_DIM * (1 + HISTORY_FRAMES)
LATENT_DIM = 16


class _SplitFrames(nn.Module):
    # Isaac Lab 的 ONNX 导出器通过 actor[0].in_features 构造示例输入。
    def __init__(self):
        super().__init__()
        self.in_features = POLICY_DIM
        self.frame_dim = FRAME_DIM

    def forward(self, obs: torch.Tensor):
        return obs[..., :self.frame_dim], obs[..., self.frame_dim:]


class HistoryActor(nn.Sequential):
    """输入依次为当前帧、t-4、t-3、t-2、t-1。历史在采样时固定，PPO 可任意打乱样本。"""

    def __init__(self):
        super().__init__()
        self.split = _SplitFrames()
        self.history_encoder = nn.Sequential(
            nn.Linear(HISTORY_FRAMES * FRAME_DIM, 64), nn.ELU(), nn.Linear(64, LATENT_DIM),
        )
        self.mlp = nn.Sequential(
            nn.Linear(FRAME_DIM + LATENT_DIM, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(),
            nn.Linear(64, 6),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        current, history = self.split(obs)
        return self.mlp(torch.cat((current, self.history_encoder(history)), dim=-1))


def load_history_weights(policy, state):
    """单帧迁移只扩展 Actor 第一层，严格校验其余层、Critic 和探索噪声。"""
    if "actor.0.weight" in state:
        weight = state["actor.0.weight"]
        if tuple(weight.shape) != (256, FRAME_DIM):
            raise ValueError(f"V3-History 迁移需要 35 维单帧 Actor，实际首层形状 {tuple(weight.shape)}")
        # 新列为零，首次推理等价于旧策略。保留编码器随机初始化，后续梯度可流入历史分支。
        state = {
            key.replace("actor.", "actor.mlp.", 1) if key.startswith("actor.") else key: value
            for key, value in state.items()
        }
        state["actor.mlp.0.weight"] = nn.functional.pad(weight, (0, LATENT_DIM))
        state.update(policy.actor.history_encoder.state_dict(prefix="actor.history_encoder."))
    policy.load_state_dict(state, strict=True)
