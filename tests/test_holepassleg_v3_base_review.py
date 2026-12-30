"""仅使用 CPU 检查基础组复位配额和收腿阶段计数。"""
from pathlib import Path
import runpy
import unittest

import torch


SOURCE = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v3"
BaseReview = runpy.run_path(str(SOURCE / "base_review.py"))["BaseReview"]


class BaseReviewTests(unittest.TestCase):
    def test_quota_counts_base_resets_only_and_respects_jump_priority(self):
        review = BaseReview(300, "cpu", .02)
        ids = torch.arange(300)
        # 每批不足 50 个基础复位，累计 150 个。但都已经选中跳跃，留待下批补足。
        for batch in ids[:150].split(15):
            review.reserve(batch, batch < 150, batch < 150)
        self.assertFalse(review.reserved.any())
        review.reserve(ids[150:], ids[150:] < 200, ids[150:] < 180)
        self.assertEqual(review.reserved.sum().item(), 4)
        self.assertFalse(review.reserved[:180].any())
        self.assertFalse(review.reserved[200:].any())
        phase = review.reserved.long()
        logs = review.observe(phase)
        self.assertAlmostEqual(logs["BaseReview/tuck_prepare_share"].item(), .02)
        self.assertFalse(review.reserved.any())

    def test_transitions_count_once_and_early_reset_is_not_timeout(self):
        review = BaseReview(4, "cpu", 1.)
        ids = torch.arange(4)
        review.reserve(ids, ids < 4, ids == 3)
        review.observe(torch.tensor([1, 1, 1, 0]))
        review.reserve(ids[2:3], torch.tensor([False]), torch.tensor([False]))
        for _ in range(2):
            logs = review.observe(torch.tensor([2, 0, 0, 0]))
        self.assertEqual(logs["BaseReview/tuck_preparations"].item(), 3)
        self.assertEqual(logs["BaseReview/tuck_triggers"].item(), 1)
        self.assertEqual(logs["BaseReview/tuck_timeouts"].item(), 1)
        self.assertEqual(logs["BaseReview/tuck_interruptions"].item(), 1)
