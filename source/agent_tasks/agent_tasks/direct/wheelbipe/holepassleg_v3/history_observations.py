"""只扩展 Actor 的输入。环境内部仍用单帧计算观测噪声、传感器延迟和奖励。"""

import torch

from .history_model import FRAME_DIM, HISTORY_FRAMES


class HistoryObservations:
    _history_step = None
    _history_reset = None

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self._history_step is not None:
            if self._history_reset is None:
                self._history_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            self._history_reset[env_ids] = True

    def _get_observations(self):
        # RSL-RL 在构造和开始 learn 时都会读取观测。重复读取不能再次推进噪声、延迟或课程。
        step = self.common_step_counter
        if self._history_step == step and self._history_reset is None:
            return self._history_obs

        obs = super()._get_observations()
        current = obs["policy"]
        if self._history_step is None:
            previous = current.unsqueeze(1).expand(-1, HISTORY_FRAMES, -1)
        else:
            old = self._history_obs["policy"].view(self.num_envs, HISTORY_FRAMES + 1, FRAME_DIM)
            previous = old[:, 1:] if self._history_step == step else torch.cat((old[:, 2:], old[:, :1]), dim=1)
            if self._history_reset is not None:
                previous = torch.where(self._history_reset[:, None, None], current[:, None, :], previous)
        obs["policy"] = torch.cat((current, previous.flatten(1)), dim=-1)
        self._history_obs = obs
        self._history_step = step
        self._history_reset = None
        return obs
