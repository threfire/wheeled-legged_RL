"""不启动仿真，覆盖批量奖励、日志及不同样本数的对照汇总。"""

import csv
from pathlib import Path
import runpy
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
RewardBatch = runpy.run_path(str(
    ROOT / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v2/reward_batch.py"
))["RewardBatch"]
bench = runpy.run_path(str(ROOT / "scripts/rsl_rl/v3_benchmark.py"))


class V3PerformanceTests(unittest.TestCase):
    def test_reward_terms_masks_and_curriculum(self):
        batch = RewardBatch(6, "cpu")
        sums = batch.episode_sums
        terms = {"speed": torch.tensor([1., 2., 3., torch.nan, torch.inf, -torch.inf]),
                 "jump": torch.tensor([True, False, True, False, True, False])}
        weights = {"jump": 0.5, "missing": 3., "speed": -4.}
        unsafe = torch.arange(6) == 2
        expected = torch.zeros(6, 3)
        for mask in (unsafe, torch.zeros_like(unsafe)):
            with torch.inference_mode():
                result, total = batch.aggregate(terms, weights, .02, mask)
            matrix = torch.stack([
                torch.nan_to_num((terms.get(k, torch.zeros(6)) * .02) * w, nan=0., posinf=0., neginf=0.)
                * (~mask).float() for k, w in weights.items()
            ], 1)
            torch.testing.assert_close(torch.stack(list(result.values()), 1), matrix, rtol=0., atol=0.)
            torch.testing.assert_close(total, matrix.sum(1), rtol=0., atol=0.)
            expected += matrix
            weights["speed"] = -2.
        ids = torch.tensor([1, 4])
        log = batch.reset(ids, 2.)
        torch.testing.assert_close(log["Episode/Reward/speed"], expected[ids, 2].mean() / 2)
        expected[ids] = 0.
        torch.testing.assert_close(torch.stack(list(sums.values()), 1), expected)

    def test_compare_excludes_profile_and_unsafe_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for envs in (16, 32):
                with (folder / f"env_{envs}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["envs", "samples", "elapsed_s", "collection_s", "learn_s", "fps",
                                     *bench["QUALITY"], "invalid_samples", "rewards_ms"])
                    for i in range(1, 5):
                        writer.writerow([envs, envs * 24, i, .2, .1, 99 if i == 2 else i,
                                         .2, .3, 5, .01, int(i == 2 and envs == 16), 40 if i == 2 else ""])
            bench["summarize"](folder, warmup=1, window=2)
            with (folder / "summary.csv").open() as stream:
                large, small = csv.DictReader(stream)
            self.assertEqual(float(large["median_fps"]), 3.5)
            self.assertEqual(float(large["first_hit_s"]), 2.)
            self.assertEqual(float(small["first_hit_s"]), 4.)
            self.assertEqual(int(small["samples_per_iteration"]), 384)
