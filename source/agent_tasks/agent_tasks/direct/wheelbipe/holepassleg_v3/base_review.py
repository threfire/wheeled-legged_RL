"""基础组高姿态收腿的复位配额和准备阶段统计。"""
import torch


class BaseReview:
    def __init__(self, count, device, base_reset_share):
        if not 0. <= base_reset_share <= 1.:
            raise ValueError("基础组收腿复位份额必须在 [0, 1] 内")
        self.share = float(base_reset_share)
        self.reserved = torch.zeros(count, dtype=torch.bool, device=device)
        self.preparing = torch.zeros_like(self.reserved)
        self.base_resets = torch.zeros((), device=device, dtype=torch.long)
        self.assigned = torch.zeros_like(self.base_resets)
        self.started = torch.zeros_like(self.base_resets)
        self.triggered = torch.zeros_like(self.base_resets)
        self.timeouts = torch.zeros_like(self.base_resets)
        self.interruptions = torch.zeros_like(self.base_resets)

    def reserve(self, ids, base, jump):
        """base、jump 与本批 ids 对齐。优先保留平地跳跃，少量复位也能累积配额。"""
        self.interruptions += self.preparing[ids].sum()
        self.preparing[ids] = False
        self.base_resets += base.sum()
        due = (self.base_resets.double() * self.share).floor().long() - self.assigned
        # 随机排序取前 due 个合格环境，批内无人可选时余额自动留给后续复位。
        order = torch.randperm(ids.numel(), device=ids.device)
        eligible = (base & ~jump)[order]
        chosen = eligible & (eligible.long().cumsum(0) <= due)
        self.reserved[ids[order]] = chosen
        self.assigned += chosen.sum()

    def observe(self, phase):
        """在落地状态机更新后记一次阶段切换，区分准备超时和回合中断。"""
        high = phase == 1
        self.started += (self.reserved & high).sum()
        self.triggered += (self.preparing & (phase == 2)).sum()
        self.timeouts += (self.preparing & (phase == 0)).sum()
        self.preparing = (self.preparing | self.reserved) & high
        self.reserved.zero_()
        return {
            "BaseReview/tuck_prepare_share": self.started / self.base_resets.clamp_min(1),
            "BaseReview/tuck_preparations": self.started.float(),
            "BaseReview/tuck_triggers": self.triggered.float(),
            "BaseReview/tuck_timeouts": self.timeouts.float(),
            "BaseReview/tuck_interruptions": self.interruptions.float(),
        }
