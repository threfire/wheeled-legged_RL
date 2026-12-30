"""合成策略帧的 CPU 回归，不启动 Isaac Sim。"""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import torch
from torch import nn


V3 = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v3"
package = ModuleType("_history_test")
package.__path__ = [str(V3)]
with patch.dict(sys.modules, {package.__name__: package}):
    from _history_test.history_model import HistoryActor, load_history_weights
    from _history_test.history_observations import HistoryObservations


class FrameSource:
    device = "cpu"
    num_envs = 2
    num_actions = 6
    common_step_counter = 0
    reads = 0

    def _get_observations(self):
        self.reads += 1
        return {"policy": torch.full((2, 35), float(self.reads)), "critic": torch.randn(2, 78)}

    def _reset_idx(self, ids):
        pass


class Env(HistoryObservations, FrameSource):
    def get_observations(self):
        from tensordict import TensorDict

        return TensorDict(self._get_observations(), batch_size=[self.num_envs])

    def step(self, actions):
        self.common_step_counter += 1
        return self.get_observations(), torch.tensor([1., -1.]), torch.zeros(2, dtype=torch.long), {}


class HistoryTests(unittest.TestCase):
    def test_order_reset_and_repeated_reads(self):
        env = Env()
        first = env._get_observations()
        self.assertIs(first, env._get_observations())
        self.assertEqual(first["critic"].shape, (2, 78))
        for step in range(1, 6):
            env.common_step_counter = step
            if step == 4:
                env._reset_idx(torch.tensor([1]))
            obs = env._get_observations()
        self.assertEqual(env.reads, 6)
        self.assertEqual(obs["policy"][:, ::35].tolist(), [[6, 2, 3, 4, 5], [6, 5, 5, 5, 5]])
        self.assertTrue(torch.all(first["policy"] == 1))

    def test_transfer_and_export(self):
        new = nn.Module()
        new.actor = HistoryActor()
        new.critic = nn.Linear(78, 1)
        new.std = nn.Parameter(torch.ones(6))
        old = deepcopy(new)
        old.actor = old.actor.mlp
        old.actor[0] = nn.Linear(35, 256)
        old.critic.reset_parameters()
        with torch.no_grad():
            old.std.fill_(.45)
        load_history_weights(new, old.state_dict())
        sample = torch.randn(8, 175)
        self.assertEqual(new.actor[0].in_features, sample.shape[1])
        torch.testing.assert_close(torch.jit.script(new.actor)(sample), old.actor(sample[:, :35]))
        torch.testing.assert_close(new.std, old.std)
        torch.testing.assert_close(new.critic.weight, old.critic.weight)
        self.assertEqual(new.actor.mlp[0].weight[:, 35:].count_nonzero(), 0)
        old.critic = nn.Linear(80, 1)
        with self.assertRaises(RuntimeError):
            load_history_weights(new, old.state_dict())

    @unittest.skipUnless(find_spec("rsl_rl"), "需要训练环境的 RSL-RL 3.x")
    def test_ppo_updates_history(self):
        from rsl_rl.runners import OnPolicyRunner
        with patch.dict(sys.modules, {package.__name__: package}):
            from _history_test.history_ppo import register_history_policy

        cfg = {
            "policy": {"class_name": register_history_policy(), "actor_hidden_dims": [256, 128, 64],
                       "critic_hidden_dims": [256, 128, 64]},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 2},
            "num_steps_per_env": 3, "save_interval": 100,
            "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        }
        runner = OnPolicyRunner(Env(), cfg, device="cpu")
        runner.disable_logs = True
        actor = runner.alg.policy.actor
        with torch.no_grad():
            actor.mlp[0].weight[:, 35:].zero_()
        initial = actor.history_encoder[0].weight.detach().clone()
        runner.learn(1)
        self.assertFalse(torch.equal(initial, actor.history_encoder[0].weight))
        self.assertEqual(runner.alg.policy.critic[0].in_features, 78)


if __name__ == "__main__":
    unittest.main()
