"""合成轮地接触与球阵轨迹，验证通过奖和分档统计，不加载 Isaac Sim。"""
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
import unittest

import torch


V3 = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v3"
course = runpy.run_path(str(V3 / "adaptive_course.py"))
RollingBallPool = runpy.run_path(str(V3 / "rolling_balls.py"))["RollingBallPool"]


def make_course(groups):
    keys = ("plane_for_rm_rot", "pellet_17mm", "split_level", "stair_roll",
            "stair_retract", "stair_jump", "stair_down", "rolling_17mm")
    tiles = {name: NS(proportion=n/20) for name, n in zip(keys, (12, 1, 1, 1, 1, 1, 1, 2))}
    sampler = course["AdaptiveCourse"](
        len(groups), "cpu", dict(interval=50, base_share=.60, min_episodes=1, ema_rate=.20, max_share_change=.02),
        NS(curriculum=True, num_rows=5, num_cols=20, sub_terrains=tiles),
    )
    sampler.group[:] = torch.tensor([course[name] for name in groups])
    return sampler


class PassTests(unittest.TestCase):
    def setUp(self):
        self.c = make_course(("PELLETS", "ROLLING", "SPLIT", "STAIR_ROLL"))
        self.wheels = torch.zeros(4, 2, 3)
        self.wheels[:, :, 1] = torch.tensor([-.22, .22])
        self.wheels[:, :, 2] = .060
        self.forces = torch.zeros_like(self.wheels)
        self.forces[:, :, 2] = 50.
        self.x = 2.

    def advance(self, n=1, speed=1., dx=.02, blocked=False):
        reward = torch.zeros(4)
        for _ in range(n):
            self.x += dx
            self.wheels[:, :, 0] = self.x
            self.c.observe(
                torch.tensor([[1., 0., 0.]] * 4), torch.full((4,), speed), torch.zeros(4), torch.zeros(4),
                self.wheels[:, 0, :2], self.wheels[:, :, 1], wheels=self.wheels, forces=self.forces,
                upright=torch.ones(4), vz=torch.zeros(4), tilt_rate=torch.zeros(4),
                blocked=torch.full((4,), blocked), dt=.02,
            )
            reward += self.c.pass_rate * .02
        return reward

    def test_displacement_and_wrong_quadrant_are_insufficient(self):
        self.c.rolling_displaced[1] = True
        self.wheels[2, 0, 2] += .05  # 正向驶出时抬错侧
        self.advance(12)
        self.assertFalse(self.c.exposed.any())
        self.assertFalse(self.c.reached.any())

    def test_requires_two_wheels_sustained_recovery_and_real_motion(self):
        self.wheels[0, 0, 2] += .014
        self.wheels[2, 1, 2] += .05
        self.c.exposed[1] = True
        self.advance(5)
        self.assertEqual(self.c.exposed.tolist(), [True, True, True, False])
        self.wheels[0, 0, 2] = .060
        self.forces[:, 1, 2] = 0.
        self.advance(12)
        self.forces[:, 1, 2] = 50.
        self.advance(12, dx=0.)
        self.advance(1, speed=-1.)
        self.advance(12, blocked=True)
        self.advance(9)
        self.assertFalse(self.c.reached.any())
        torch.testing.assert_close(self.advance(), torch.tensor([1., 1., 1., 0.]))
        self.assertFalse(self.advance(20).any())
        self.c.reset(torch.tensor([1]), torch.tensor([False]), torch.tensor([True]), 0, levels=torch.tensor([4]))
        self.assertEqual(self.c.exposed.tolist(), [True, False, True, False])
        self.assertEqual(self.c.reached.tolist(), [True, False, True, False])

    def test_success_at_each_level_uses_old_group_and_failed_finishes(self):
        c = make_course(("TURN", "PELLETS", "ROLLING", "SPLIT", "STAIR_ROLL", "STAIR_RETRACT",
                         "STAIR_DOWN", "STAIR_JUMP", "STAIR_JUMP", "STAIR_JUMP"))
        c.steps.fill_(1.)
        c.reached.fill_(True)
        c.rolling_displaced[2] = True
        c.exposed[2] = True
        failed = torch.zeros(10, dtype=torch.bool)
        failed[[2, -1]] = True
        c.reset(torch.arange(10), failed, ~failed, 50, levels=torch.tensor([0, 1, 4, 1, 2, 3, 2, 0, 4, 4]))
        self.assertEqual(c.logs["Adaptive/episodes_stair_jump_L4"].item(), 2.)
        self.assertEqual(c.logs["Adaptive/success_stair_jump_L4"].item(), .5)
        self.assertEqual(c.logs["Adaptive/success_stair_jump_L0"].item(), 1.)
        self.assertEqual(c.logs["Adaptive/episodes_stair_jump_L1"].item(), 0.)
        self.assertEqual(c.logs["Adaptive/rolling_displaced"].item(), 1.)
        self.assertEqual(c.logs["Adaptive/exposed_rolling"].item(), 1.)
        self.assertEqual(c.logs["Adaptive/success_rolling_L4"].item(), 0.)
        self.assertAlmostEqual(c.logs["Adaptive/difficulty_rolling"].item(), .55)
        self.assertFalse(c.by_level.any())

    def test_rolling_requires_new_displacement_near_wheel_track(self):
        class Balls:
            data = NS(object_pos_w=torch.zeros(1, 12, 3))

            def write_object_state_to_sim(self, state, env_ids, object_ids):
                slots = torch.arange(12) if object_ids is None else object_ids
                self.data.object_pos_w[env_ids[:, None], slots] = state[..., :3]

        terrain = NS(env_origins=torch.zeros(1, 3), terrain_origins=torch.zeros(5, 20, 3),
                     terrain_levels=torch.tensor([0]), cfg=NS(terrain_generator=NS(size=(9., 9.))))
        cfg = dict(pitch_m=.30, diameter_m=.017, track_half_width_m=.2237, lane_jitter_m=.012, clearance_m=.55)
        pool = RollingBallPool(Balls(), cfg, terrain)
        pool.reset(torch.tensor([0]), torch.tensor([True]))
        xy, wheels = torch.zeros(1, 2), torch.zeros(1, 2, 2)
        displaced, exposed = torch.tensor([False]), torch.tensor([False])
        balls = pool.objects.data.object_pos_w
        original = balls.clone()
        for velocity in (-1., 1.):
            pool.advance(xy, torch.tensor([velocity]), displaced, wheel_xy=wheels, exposed=exposed)
        torch.testing.assert_close(balls, original)
        balls[0, 0, 0] += .03
        pool.advance(xy, torch.zeros(1), displaced, wheel_xy=wheels, exposed=exposed)
        self.assertTrue(displaced.item())
        wheels[:] = original[:, :2, :2]
        pool.advance(xy, torch.zeros(1), displaced, wheel_xy=wheels, exposed=exposed)
        self.assertFalse(exposed.item())
        balls[0, 1, 0] -= .03
        pool.advance(xy, torch.zeros(1), displaced, wheel_xy=wheels, exposed=exposed)
        self.assertTrue(exposed.item())
