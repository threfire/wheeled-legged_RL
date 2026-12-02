"""CPU checks for the simplified Holepass-v2 jump push reward."""

from pathlib import Path
import runpy
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
JUMP_MODULE = runpy.run_path(str(
    ROOT / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v2/jump_course_v2.py"
))
JumpCourse = JUMP_MODULE["JumpCourse"]
JumpCourseCfg = JUMP_MODULE["JumpCourseCfg"]


class HolepassV2JumpRewardTests(unittest.TestCase):
    def test_takeoff_triggers_immediately_after_stable_ready_period(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg(
            enabled=True,
            iteration_start=0,
            reset_fraction=1.0,
        ))
        course.reset(torch.tensor([0]), iteration=0, draw=torch.tensor([0.0]))

        bad_pose = course.update(
            dt=0.02,
            contact_force=torch.zeros(1, 2),
            upright_cos=torch.tensor([-1.0]),
            root_height=torch.tensor([0.18]),
            vz=torch.tensor([0.5]),
            tilt_rate=torch.tensor([5.0]),
            blocked=torch.tensor([False]),
            leg_length=torch.full((1, 2), 0.18),
        )
        self.assertFalse(bool(bad_pose["start"][0]))

        kwargs = dict(
            dt=0.02,
            contact_force=torch.full((1, 2), 10.0),
            upright_cos=torch.tensor([0.95]),
            root_height=torch.tensor([0.18]),
            vz=torch.tensor([0.0]),
            tilt_rate=torch.tensor([0.0]),
            blocked=torch.tensor([False]),
            leg_length=torch.full((1, 2), 0.18),
        )
        for _ in range(9):
            due = course.update(**kwargs)
            self.assertFalse(bool(due["start"][0]))
        due = course.update(**kwargs)
        self.assertTrue(bool(due["start"][0]))
        self.assertTrue(bool(course.triggered[0]))
        self.assertEqual(int(course.phase[0]), course.PUSH)

    def test_three_jump_height_targets_change_at_course_stages(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg(
            iteration_start=2200,
            target_root_height_m=0.45,
            target_root_height_stages=((2200, 0.45), (2700, 0.55), (3200, 0.65)),
            target_wheel_center_height_m=0.15,
            target_wheel_center_height_stages=((2200, 0.15), (2700, 0.25), (3200, 0.35)),
        ))
        for iteration, expected_root, expected_wheel in (
            (2200, 0.45, 0.15),
            (2700, 0.55, 0.25),
            (3200, 0.65, 0.35),
        ):
            course.set_iteration(iteration)
            self.assertAlmostEqual(float(course.target_root_height[0]), expected_root)
            self.assertAlmostEqual(float(course.target_wheel_center_height[0]), expected_wheel)

    def test_peak_and_wheel_center_errors_follow_active_stage_targets(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg(
            target_root_height_m=0.55,
            target_wheel_center_height_m=0.25,
        ))
        course.phase[0] = course.PUSH
        course.peak_height[0] = 0.45
        terms = course.reward_terms(
            contact_force=torch.full((1, 2), 10.0),
            root_height=torch.tensor([0.45]),
            vz=torch.tensor([0.0]),
            leg_length=torch.full((1, 2), 0.30),
            wheel_bottom_clearance=torch.zeros(1, 2),
            wheel_center_height=torch.full((1, 2), 0.15),
            upright_cos=torch.ones(1),
            roll_error=torch.zeros(1),
        )
        torch.testing.assert_close(terms["jump_peak_height_error"], torch.tensor([0.10]))
        torch.testing.assert_close(
            terms["jump_wheel_center_height_error"], torch.tensor([0.10])
        )

    def test_tuck_command_latches_after_upward_velocity_peak(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg())
        course.selected[0] = True
        course.phase[0] = course.PUSH
        course.update_tuck_target_at_velocity_peak(
            torch.tensor([1.0]), minimum_peak_mps=0.5, decline_mps=0.05
        )
        self.assertFalse(bool(course.tuck_target_active[0]))

        course.phase[0] = course.FLIGHT
        course.update_tuck_target_at_velocity_peak(
            torch.tensor([1.0]), minimum_peak_mps=0.5, decline_mps=0.05
        )
        self.assertFalse(bool(course.tuck_target_active[0]))
        course.update_tuck_target_at_velocity_peak(
            torch.tensor([0.94]), minimum_peak_mps=0.5, decline_mps=0.05
        )
        self.assertTrue(bool(course.tuck_target_active[0]))
        course.update_tuck_target_at_velocity_peak(
            torch.tensor([0.3]), minimum_peak_mps=0.5, decline_mps=0.05
        )
        self.assertTrue(bool(course.tuck_target_active[0]))

    def test_push_reward_grows_linearly_to_three_meters_per_second(self):
        cfg = JumpCourseCfg(push_velocity_saturation_mps=3.0)
        course = JumpCourse(3, "cpu", cfg)
        course.phase.fill_(course.PUSH)
        velocity = torch.tensor([0.0, 1.5, 3.0])
        terms = course.reward_terms(
            contact_force=torch.full((3, 2), 10.0),
            root_height=torch.full((3,), 0.30),
            vz=velocity,
            leg_length=torch.full((3, 2), 0.30),
            wheel_bottom_clearance=torch.zeros(3, 2),
            upright_cos=torch.ones(3),
            roll_error=torch.zeros(3),
        )
        torch.testing.assert_close(
            terms["jump_push_velocity"], torch.tensor([0.0, 0.5, 1.0])
        )


if __name__ == "__main__":
    unittest.main()
