"""用合成轮心轨迹检查四种台阶判分，使用实际的 V2 跳跃状态机。"""
import importlib
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe"
V3 = ROOT / "holepassleg_v3"
package = ModuleType("_stair_test")
package.__path__ = [str(V3)]
with patch.dict(sys.modules, {package.__name__: package}):
    stairs = importlib.import_module("_stair_test.stair_tasks")
    geometry = importlib.import_module("_stair_test.course_terrain")
jumps = runpy.run_path(str(ROOT / "holepassleg_v2/jump_course_v2.py"))


def tile(rise, count=1, down=False):
    return NS(size=(9., 9.), ground_thickness=.05, height_range_m=rise, step_count=count,
              descending=down, approach_m=1., tread_m=.32)


class StairTests(unittest.TestCase):
    def setUp(self):
        self.tiles = dict(stair_roll=tile((.02, .06), 4), stair_retract=tile((.08, .20)),
                          stair_jump=tile((.15, .25)), stair_down=tile((.15, .25), down=True))
        self.gen = NS(num_rows=5, difficulty_range=(0., 1.), sub_terrains=self.tiles)
        self.ids = torch.arange(4)
        self.task = stairs.StairTasks(self.ids + stairs.STAIR_ROLL, self.gen, .02)
        self.heading = torch.tensor([0., torch.pi, 0., torch.pi])
        self.task.reset(self.ids, torch.zeros(4), self.heading)
        self.reached = torch.zeros(4, dtype=torch.bool)
        self.issued = torch.zeros_like(self.reached)
        self.landed = torch.zeros_like(self.reached)

    def sample(self, x, bottom, *, length=.30, face=False, support=True, speed=1., vz=0.,
               impulse=None, pitch_rate=0., blocked=False):
        s = self.task
        wheels = torch.zeros(4, 2, 3)
        wheels[..., 0] = s.direction[:, None] * torch.as_tensor(x)
        wheels[..., 2] = torch.as_tensor(bottom) + .060
        force = torch.zeros_like(wheels)
        force[..., 2] = torch.as_tensor(support).float() * 50.
        if face:
            force[..., 0] = -s.direction[:, None] * 30.
        root_z = wheels[..., 2].mean(dim=1) + length
        impulse = torch.full((4, 2), impulse) if impulse is not None else None
        s.measure(wheels, force, torch.full((4, 2), length), root_z, self.issued, normal_impulse=impulse)
        return s.finish_step(speed=s.direction * speed, vz=torch.full((4,), vz), upright=torch.ones(4),
                             tilt_rate=torch.full((4,), abs(pitch_rate)), pitch_rate=torch.full((4,), pitch_rate),
                             target_speed=torch.ones(4), jump_triggered=self.issued, jump_landed=self.landed,
                             blocked=torch.full_like(self.reached, blocked), reached=self.reached)

    def points(self, key, group):
        return self.task.rates[key][group].item() * self.task.dt

    def test_collision_mesh_matches_scoring_levels(self):
        for level in range(5):
            self.task.reset(self.ids, torch.full((4,), level), self.heading)
            for i, cfg in enumerate(self.tiles.values()):
                meshes, origin = geometry.symmetric_stairs((level + .9) / 5, cfg)
                self.assertEqual(origin[2], 0.)
                self.assertEqual(len(meshes), 1 + 2 * cfg.step_count)
                for j, mesh in enumerate(meshes[1:]):
                    expected = (j // 2 + 1) * self.task.geometry[i, 1].item()
                    self.assertAlmostEqual(mesh.bounds[1, 2], expected)
                self.assertEqual(meshes[1].bounds[1, 0], origin[0] - cfg.approach_m)
                self.assertEqual(meshes[2].bounds[0, 0], origin[0] + cfg.approach_m)

    def test_roll_requires_each_tread_down_requires_support_and_recovery(self):
        for _ in range(12):
            self.sample(2.4, .08)
        self.assertFalse(self.reached.any())
        for i in range(4):
            self.sample(1.10 + i * .32, .02 * (i + 1))
            self.assertAlmostEqual(self.points("stair_tread", 0), 1.)
            self.sample(1.10 + i * .32, .02 * (i + 1))
            self.assertEqual(self.points("stair_tread", 0), 0.)
        for _ in range(10):
            self.sample(2.35, .08)
        self.assertTrue(self.reached[0])
        self.assertAlmostEqual(self.points("stair_climb_finish", 0), 1.)
        self.assertEqual(self.points("stair_stable_finish", 0), 0.)
        for _ in range(10):
            self.sample(1.5, -.15)
        self.assertFalse(self.reached[3])
        self.sample(.3, 0.)
        for _ in range(11):
            self.sample(1.5, -.15, support=[True, False])
        for _ in range(10):
            self.sample(1.5, -.15, vz=-.5)
        self.assertFalse(self.reached[3])
        for _ in range(10):
            self.sample(1.5, -.15)
        self.assertTrue(self.reached[3])
        self.assertEqual(self.task.rates["stair_stable_finish"][3].item(), 50.)
        self.sample(1.55, -.15)
        self.assertEqual(self.task.rates["stair_stable_finish"][3].item(), 0.)

    def test_down_arrival_window_bounce_and_recovery(self):
        self.sample(.6, 0.)
        self.sample(1.05, -.07, vz=-1.5, support=False)
        self.sample(1.11, -.15, impulse=8., pitch_rate=-1.5)
        self.assertAlmostEqual(self.points("down_arrival_speed", 3), .25)
        self.assertGreater(self.points("down_pitch", 3), 0.)
        self.assertEqual(self.points("down_impulse", 3), 0.)
        self.sample(1.13, -.15, impulse=4.)
        self.sample(1.15, -.15, impulse=3.)
        self.assertAlmostEqual(self.points("down_impulse", 3), ((30 / 16 - 9.81 * .06) / 3) ** 2)
        for index in range(2):
            self.sample(1.16, -.15)
            self.sample(1.17, -.12, support=False)
            self.sample(1.18, -.12, support=False)
            self.assertEqual(self.points("down_bounce", 3), 1. if index == 0 else 0.)
        for _ in range(10):
            self.sample(1.45, -.15)
        self.assertAlmostEqual(self.points("down_resume", 3), 1.)
        self.assertEqual(self.points("down_impulse", 3), 0.)
        self.sample(1.5, -.15)
        self.assertEqual(self.points("down_resume", 3), 0.)

    def test_retraction_requires_approach_face_lift_and_reextension(self):
        self.sample(.6, 0.)
        self.assertGreater(self.points("stair_high_approach", 1), 0.)
        self.sample(.91, 0., face=True)
        self.assertFalse(self.task.touched[1])  # 制动时轮面仍在立面外 30 mm
        self.sample(.94, 0., face=True)
        self.assertTrue(self.task.touched[1])
        self.assertEqual(self.points("stair_lift_start", 1), 0.)
        self.sample(.94, 0., length=.18)
        self.assertEqual(self.task.lift_rate[1].item(), 0.)
        self.sample(.98, .08, length=.22, support=False)
        self.assertGreater(self.task.lift_rate[1].item(), 0.)
        self.assertEqual(self.points("stair_lift_start", 1), 1.)
        self.sample(1.06, .08, length=.17)
        self.assertEqual(self.points("stair_over_lip", 1), 1.)
        for _ in range(11):
            self.sample(1.4, .08, length=.17)
        self.assertFalse(self.reached[1])
        self.assertEqual(self.points("stair_over_lip", 1), 0.)
        self.sample(1.45, .08)
        self.assertEqual(self.points("stair_reextend", 1), 1.)
        for _ in range(9):
            self.sample(1.45, .08)
        self.assertTrue(self.reached[1])
        self.assertEqual(self.points("stair_reextend", 1), 0.)
        self.assertEqual(self.points("stair_climb_finish", 1), 1.)
        self.task.reset(self.ids[1:2], torch.tensor([4]), self.heading[1:2])
        self.assertFalse(self.task.touched[1])
        self.assertEqual(self.task.lift[1].item(), 0.)

    def test_shortening_before_contact_is_not_a_lift(self):
        self.sample(.6, 0.)
        self.sample(.94, 0., length=.20, face=True)
        self.sample(.98, .08, length=.20, support=False)
        self.assertEqual(self.task.lift[1].item(), 0.)

    def test_jump_requires_request_flight_and_two_wheels_across_edge(self):
        self.assertEqual(self.sample(.55, 0.).tolist(), [False, False, True, False])
        self.issued[2] = True
        self.assertFalse(self.sample(.56, 0.).any())
        for _ in range(3):
            self.sample(.94, .10, support=False, face=True)
        self.assertFalse(self.task.flown[2])
        for _ in range(3):
            self.sample(.9, .18, support=False)
        self.sample([1.05, .91], .18, support=False)
        self.assertFalse(self.task.landing_allowed[2])
        self.sample([1.17, 1.03], .18, support=False)
        self.assertTrue(self.task.crossed[2].all())
        self.assertFalse(self.task.landing_allowed[2])
        self.landed[2] = True
        for _ in range(10):
            self.sample(1.4, .15)
        self.assertTrue(self.reached[2])
        self.assertFalse(self.reached[1])
        self.assertEqual(self.points("stair_stable_finish", 2), 1.)

    def test_jump_cannot_splice_flights_or_climb_after_landing(self):
        self.sample(.55, 0.)
        self.issued[2] = True
        for _ in range(3):
            self.sample(.91, .18, support=False)
        self.sample([1.02, .95], .18, support=False)
        self.sample(.94, 0.)
        self.assertTrue(self.task.landing_rejected[2])
        self.assertFalse(self.task.crossed[2].any())
        for _ in range(3):
            self.sample(.96, .20, support=False)
        self.sample(1.04, .20, support=False)
        self.landed[2] = True  # 即使上游状态错误，台阶也不能通过
        for _ in range(12):
            self.sample(1.35, .15)
        self.assertFalse(self.task.landing_allowed[2])
        self.assertFalse(self.reached[2])
        self.assertEqual(self.points("stair_stable_finish", 2), 0.)

    def test_low_landing_is_settled_as_a_miss_without_waiting_for_timeout(self):
        cfg = jumps["JumpCourseCfg"](enabled=True, landing_stable_s=.04, landing_event_rewards=True)
        jump = jumps["JumpCourse"](1, "cpu", cfg)
        jump.phase[:] = jump.LAND
        jump.was_airborne[:] = True
        jump.external_target_active[:] = True
        jump.airborne_peak_height[:] = .8
        for _ in range(2):
            jump.update(dt=.02, contact_force=torch.full((1, 2), 50.), upright_cos=torch.ones(1),
                        root_height=torch.full((1,), .4), vz=torch.zeros(1), tilt_rate=torch.zeros(1),
                        blocked=torch.tensor([False]), landing_allowed=torch.tensor([False]),
                        landing_rejected=torch.tensor([True]))
        self.assertFalse(jump.active.item())
        self.assertTrue(jump.just_missed.item())
        self.assertFalse(jump.just_succeeded.item())

    def test_v2_landing_gate_only_affects_selected_environments(self):
        cfg = jumps["JumpCourseCfg"](enabled=True, landing_stable_s=.04, hard_root_height_m=None)
        jump = jumps["JumpCourse"](2, "cpu", cfg)
        jump.phase[:] = jump.LAND
        jump.was_airborne[:] = True
        jump.peak_height[:] = 1.
        for _ in range(3):
            jump.update(dt=.02, contact_force=torch.full((2, 2), 50.), upright_cos=torch.ones(2),
                        root_height=torch.full((2,), .4), vz=torch.zeros(2), tilt_rate=torch.zeros(2),
                        blocked=torch.zeros(2, dtype=torch.bool), landing_allowed=torch.tensor([False, True]))
        self.assertEqual(jump.succeeded.tolist(), [False, True])
        self.assertEqual(jump.landing_time[0].item(), 0.)
