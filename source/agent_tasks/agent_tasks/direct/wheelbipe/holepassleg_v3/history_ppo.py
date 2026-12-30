"""RSL-RL 3.x 的 V3-History 策略。Actor 建好后由标准 PPO 创建优化器和采样存储。"""

from rsl_rl.modules import ActorCritic
from rsl_rl.runners import on_policy_runner

from .history_model import HistoryActor, POLICY_DIM, load_history_weights


class HolepassHistoryActorCritic(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        if self.actor[0].in_features != POLICY_DIM or num_actions != 6 or self.state_dependent_std:
            raise ValueError("V3-History 需要 175 维策略观测、6 维动作和独立探索噪声")
        if self.actor_obs_normalization or self.critic_obs_normalization:
            raise ValueError("V3-History 沿用环境内观测缩放，需要关闭额外的 RSL-RL 归一化")
        self.actor = HistoryActor()
        print(f"V3-History 实际 Actor：{self.actor}")

    def load_finetune_weights(self, state):
        load_history_weights(self, state)


def register_history_policy():
    # 3.x 按类名在 on_policy_runner 模块中解析策略。仅为实验任务注册独立类名。
    on_policy_runner.HolepassHistoryActorCritic = HolepassHistoryActorCritic
    return HolepassHistoryActorCritic.__name__
