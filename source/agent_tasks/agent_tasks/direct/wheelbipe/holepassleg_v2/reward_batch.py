"""按 [环境, 奖励项] 聚合。课程仍可通过原来的字典读取每项累计值。"""

import torch


class RewardBatch:
    def __init__(self, num_envs, device):
        self.zero = torch.zeros(num_envs, device=device)
        self.names = ()
        self._weights = ()
        self.episode_sums = {}

    def aggregate(self, terms, weights, step_dt, unsafe):
        # 课程可以在运行中调整权重。仅在字典实际变化时向设备拷贝。
        names = tuple(weights)
        values = tuple(weights.values())
        if names != self.names:
            # 首次采样常在 inference_mode 内，外部调用 env.reset() 仍要能清零。
            with torch.inference_mode(False):
                self.sums = self.zero.new_zeros((self.zero.numel(), len(names)))
            columns = dict(zip(names, self.sums.unbind(1)))
            for key in self.episode_sums.keys() & columns.keys():
                columns[key].copy_(self.episode_sums[key])
            self.episode_sums.clear()
            self.episode_sums.update(columns)
            self.names = names
        if values != self._weights:
            self.weight = self.zero.new_tensor(values)
            self._weights = values

        matrix = torch.stack([terms.get(k, self.zero) for k in names], dim=1)
        # 保持原来的 dt、权重、逐项保护、按行保护、求和顺序。
        matrix = (matrix * step_dt).mul_(self.weight)
        matrix.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        matrix.masked_fill_(unsafe[:, None], 0.0)
        self.sums.add_(matrix)
        total = matrix.sum(dim=1).nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        return dict(zip(names, matrix.detach().unbind(1))), total

    def reset(self, env_ids, duration):
        if not self.names:
            return {}
        averages = self.sums[env_ids].mean(dim=0) / duration
        self.sums[env_ids] = 0.0
        return {"Episode/Reward/" + key: value for key, value in zip(self.names, averages.unbind())}
