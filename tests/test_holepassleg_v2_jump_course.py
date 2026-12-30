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
    def _step(self, course, heights, grounded, dt=.02):
        root = torch.tensor(heights)
        n = len(heights)
        force = torch.full((n, 2), 60. if grounded else 0.)
        legs = torch.full((n, 2), .2)
        speed = torch.zeros(n) if grounded else torch.full((n,), 2.)
        events = course.update(
            dt=dt, contact_force=force, root_height=root, upright_cos=torch.ones(n),
            vz=speed, tilt_rate=torch.zeros(n), blocked=torch.zeros(n, dtype=torch.bool), leg_length=legs,
        )
        terms = course.reward_terms(
            contact_force=force, root_height=root, vz=speed, leg_length=legs,
            wheel_bottom_clearance=torch.tensor([[.24, .32]]).expand(n, 2),
        )
        return events, terms

    def test_landing_events_are_paid_once_without_switching_airtime_rewards(self):
        for dt in (.01, .02):
            cfg = JumpCourseCfg(enabled=True, iteration_start=0, landing_event_rewards=True,
                                ready_duration_s=dt, landing_stable_s=.20, minimum_peak_height_m=.75)
            course = JumpCourse(2, "cpu", cfg)
            course.reset(torch.arange(2), iteration=0, draw=torch.zeros(2))
            self._step(course, [.35, .35], True, dt)
            self._step(course, [.5, .5], False, dt)
            _, terms = self._step(course, [.8, .6], False, dt)
            self.assertNotIn("jump_liftoff", terms)
            torch.testing.assert_close(terms["jump_upward_velocity"], torch.tensor([2., 2.]))
            for _ in range(round(.2 / dt) - 1):
                _, terms = self._step(course, [.35, .35], True, dt)
                self.assertFalse(terms["jump_successful_landing"].any() or terms["jump_missed_landing"].any())
            events, terms = self._step(course, [.35, .35], True, dt)
            self.assertEqual(events["finish"].tolist(), [True, False])
            self.assertFalse(events["fail"].any())
            self.assertFalse(course.active.any())
            self.assertEqual(course.failed.tolist(), [False, True])
            reward = dt * (2. * terms["jump_successful_landing"] - .75 * terms["jump_missed_landing"])
            torch.testing.assert_close(reward, torch.tensor([2., -.75]))
            _, terms = self._step(course, [.35, .35], True, dt)
            self.assertFalse(terms["jump_successful_landing"].any() or terms["jump_missed_landing"].any())

    def test_stair_first_flight_only_and_no_duplicate_success(self):
        course = JumpCourse(2, "cpu", JumpCourseCfg(landing_event_rewards=True, landing_stable_s=.04))
        course.activate_external(
            torch.arange(2), torch.full((2,), .35), target_root_height=torch.full((2,), .55),
            target_wheel_center_height=torch.full((2,), .30), minimum_peak_height=torch.full((2,), .45),
        )
        # 仅第一辆在首次失去支撑的第一帧达标，第二辆只能在触地后达标。
        self._step(course, [.48, .40], False)
        _, flight = self._step(course, [.42, .42], False)
        torch.testing.assert_close(flight["jump_upward_velocity"], torch.ones(2))
        torch.testing.assert_close(flight["jump_wheel_clearance"], torch.full((2,), .5))
        _, land = self._step(course, [.53, .53], True)
        self._step(course, [.6, .6], False)
        _, bounce = self._step(course, [.7, .7], False)
        for terms in (land, bounce):
            for name in ("jump_peak_height_error", "jump_wheel_center_height_error", "jump_upward_velocity",
                         "jump_encourage", "jump_leg_tuck", "jump_wheel_clearance", "jump_upright"):
                self.assertFalse(terms[name].any(), name)
        self._step(course, [.51, .51], True)
        events, terms = self._step(course, [.51, .51], True)
        self.assertEqual(events["finish"].tolist(), [True, False])
        self.assertFalse(terms["jump_successful_landing"].any())
        torch.testing.assert_close(.02 * terms["jump_missed_landing"], torch.tensor([0., 1.]))

    def test_legacy_default_does_not_opt_in_to_landing_events(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg(landing_stable_s=.02))
        course.phase[:] = course.LAND
        course.was_airborne[:] = True
        _, terms = self._step(course, [.35], True)
        self.assertNotIn("jump_successful_landing", terms)
        self.assertNotIn("jump_missed_landing", terms)
        self.assertEqual(course.phase.item(), course.LAND)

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
