"""CPU behavior tests; run with Isaac's python.sh, without launching Sim."""

import importlib.util
from dataclasses import asdict
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch


VARIANT = os.environ.get("JUMP_TEST_VARIANT", "wheelbipe_V14")
SOURCE = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe" / VARIANT
IS_HOLEPASS = VARIANT in ("holepass_v1", "holepassleg_v1")
course_file = "jump_course.py" if IS_HOLEPASS else "dogleg_jump_course.py"
adapter_file = "env.py" if IS_HOLEPASS else "dogleg_jump_env.py"
spec = importlib.util.spec_from_file_location("dogleg_jump_course_test_module", SOURCE / course_file)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
JumpCourse, JumpCourseCfg = module.JumpCourse, module.JumpCourseCfg


# Load only the new adapter against a small fake base class. This exercises its
# hook contracts without importing agent_tasks (which would register real tasks).
package = ModuleType("dogleg_jump_adapter_test")
package.__path__ = [str(SOURCE)]
sys.modules[package.__name__] = package
sys.modules[package.__name__ + ".dogleg_jump_course"] = module
sys.modules[package.__name__ + ".jump_course"] = module
base_module = ModuleType(package.__name__ + ".dogleg_env")


class FakeDoglegEnv:
    def _on_command_updated(self):
        pass

    def _get_ctrl_mode_obs_raw(self):
        return torch.tensor([[1., 0., 0., 0., 0., 0., 0.]]).repeat(self.num_envs, 1)

    def _postprocess_reward_terms(self, terms):
        return terms

    def _get_dones(self):
        return self.terminal.clone(), self.timeout.clone()


base_module.DoglegEnv = FakeDoglegEnv
sys.modules[base_module.__name__] = base_module
adapter_spec = importlib.util.spec_from_file_location(package.__name__ + ".dogleg_jump_env", SOURCE / adapter_file)
adapter = importlib.util.module_from_spec(adapter_spec)
sys.modules[adapter_spec.name] = adapter
adapter_spec.loader.exec_module(adapter)
EnvClass = adapter.HolepassV1Env if IS_HOLEPASS else adapter.DoglegUnifiedJumpEnv


class JumpCourseTests(unittest.TestCase):
    @unittest.skipUnless(IS_HOLEPASS, "Staged sampling belongs to the Holepass task")
    def test_sampling_stage_boundaries(self):
        course = JumpCourse(4, "cpu", JumpCourseCfg(
            enabled=True, iteration_start=1000, reset_fraction=0.15,
            reset_fraction_stages=((2000, 0.30),),
        ))
        draws = torch.tensor([0.10, 0.20, 0.29, 0.40])
        for iteration, expected in (
            (999, [False, False, False, False]),
            (1000, [True, False, False, False]),
            (1999, [True, False, False, False]),
            (2000, [True, True, True, False]),
            (3000, [True, True, True, False]),
        ):
            with self.subTest(iteration=iteration), patch.object(module.torch, "rand", return_value=draws):
                course.reset(torch.arange(4), iteration)
                self.assertEqual(course.selected.tolist(), expected)

    @unittest.skipUnless(IS_HOLEPASS, "Staged height targets belong to the Holepass task")
    def test_height_target_stage_boundaries(self):
        course = JumpCourse(1, "cpu", JumpCourseCfg(
            enabled=True, target_root_height_m=0.45,
            target_root_height_stages=((1000, 0.50), (2000, 0.55)),
        ))
        for iteration, expected in ((0, 0.45), (999, 0.45), (1000, 0.50),
                                    (1999, 0.50), (2000, 0.55)):
            with self.subTest(iteration=iteration):
                self.assertAlmostEqual(course.target_root_height_at(iteration), expected)

    @unittest.skipUnless(IS_HOLEPASS, "Split jump sampling belongs to the Holepass task")
    def test_zero_and_moving_jump_split(self):
        course = JumpCourse(4, "cpu", JumpCourseCfg(
            enabled=True, iteration_start=0, reset_fraction=0.30,
            zero_command_fraction=0.25,
        ))
        draws = torch.tensor([0.10, 0.24, 0.27, 0.35])
        with patch.object(module.torch, "rand", return_value=draws):
            course.reset(torch.arange(4), 0)
        self.assertEqual(course.selected.tolist(), [True, True, True, False])
        self.assertEqual(course.zero_command_selected.tolist(), [True, True, False, False])

    def make_course(self, count=2, **overrides):
        params = dict(enabled=True, reset_fraction=1.0, iteration_start=10,
                      trigger_delay_s=(0.0, 0.0), ready_duration_s=0.04,
                      landing_stable_s=0.04, takeoff_timeout_s=0.20, total_timeout_s=0.60)
        if IS_HOLEPASS:
            params["minimum_peak_height_m"] = 0.0
        params.update(overrides)
        course = JumpCourse(count, "cpu", JumpCourseCfg(**params))
        course.reset(torch.arange(count), 10)
        return course

    def tick(self, course, **overrides):
        n = len(course.phase)
        values = dict(dt=0.02, episode_time=torch.ones(n), contact_force=torch.full((n, 2), 20.0),
                      upright_cos=torch.ones(n), root_height=torch.full((n,), 0.30),
                      vz=torch.zeros(n), tilt_rate=torch.zeros(n), blocked=torch.zeros(n, dtype=torch.bool))
        values.update(overrides)
        return course.update(**values)

    def test_gate_and_disabled_course(self):
        course = self.make_course()
        course.reset(torch.arange(2), 9)
        for _ in range(4):
            self.tick(course)
        self.assertFalse(course.triggered.any())
        course.cfg.enabled = False
        course.reset(torch.arange(2), 100)
        self.assertFalse(course.pending.any())

    def test_one_shot_takeoff_landing_and_partial_reset(self):
        course = self.make_course()
        self.tick(course)
        events = self.tick(course)
        self.assertTrue(events["start"].all())
        self.assertTrue((course.phase == course.PUSH).all())
        air = torch.zeros(2, 2)
        self.tick(course, contact_force=air)
        # Previous frame still reports contact; filtering prevents false flight.
        self.assertFalse(course.airborne.any())
        self.tick(course, contact_force=air, root_height=torch.full((2,), 0.65))
        self.assertTrue((course.phase == course.FLIGHT).all())
        self.tick(course)
        self.tick(course)
        self.assertTrue(course.succeeded.all())
        self.assertFalse(course.active.any())
        for _ in range(30):
            self.assertFalse(self.tick(course)["start"].any())
        course.reset(torch.tensor([0]), 10)
        self.assertFalse(course.succeeded[0])
        self.assertTrue(course.succeeded[1])
        self.assertTrue(course.pending[0])
        self.assertFalse(course.pending[1])

    def test_wait_for_stability_and_recovery_priority(self):
        course = self.make_course()
        for _ in range(4):
            self.tick(course, upright_cos=torch.zeros(2))
        self.assertFalse(course.active.any())
        for _ in range(3):
            self.tick(course, blocked=torch.ones(2, dtype=torch.bool))
        self.assertFalse(course.active.any())
        self.tick(course)
        self.tick(course)
        events = self.tick(course, blocked=torch.tensor([True, False]))
        self.assertTrue(events["fail"][0])
        self.assertFalse(course.active[0])
        self.assertTrue(course.active[1])

    def test_no_takeoff_timeout_and_no_retrigger(self):
        course = self.make_course()
        for _ in range(20):
            self.tick(course)
        self.assertTrue(course.failed.all())
        self.assertFalse(course.succeeded.any())
        self.assertFalse(course.pending.any())
        self.assertFalse(course.active.any())

    def test_bounce_does_not_count_as_stable_landing(self):
        course = self.make_course(landing_stable_s=0.10)
        self.tick(course)
        self.tick(course)
        for _ in range(2):
            self.tick(course, contact_force=torch.zeros(2, 2))
        self.tick(course)
        for _ in range(2):
            self.tick(course, contact_force=torch.zeros(2, 2))
        self.assertTrue((course.phase == course.FLIGHT).all())
        self.assertFalse(course.succeeded.any())

    def test_reward_gates_and_targets(self):
        course = self.make_course()
        def rewards(length, height):
            params = {}
            if IS_HOLEPASS:
                params["wheel_bottom_clearance"] = torch.full((2, 2), 0.25)
            return course.reward_terms(contact_force=torch.full((2, 2), 20.0),
                                       root_height=torch.full((2,), height), vz=torch.ones(2),
                                       leg_length=torch.full((2, 2), length), **params)
        self.assertTrue(all(torch.equal(x, torch.zeros(2)) for x in rewards(0.31, 0.3).values()))
        self.tick(course)
        self.tick(course)
        self.assertTrue(torch.allclose(rewards(0.31, 0.3)["jump_takeoff_extend"], torch.ones(2)))
        for _ in range(2):
            self.tick(course, contact_force=torch.zeros(2, 2))
        target = rewards(0.16, 0.65)
        lower = rewards(0.30, 0.30)
        self.assertTrue((target["jump_leg_tuck"] > lower["jump_leg_tuck"]).all())
        self.assertTrue((target["jump_flight_height"] > lower["jump_flight_height"]).all())
        self.assertTrue(torch.equal(target["jump_takeoff_extend"], torch.zeros(2)))
        if IS_HOLEPASS:
            self.assertTrue((target["jump_leg_short"] > lower["jump_leg_short"]).all())
            self.assertTrue((target["jump_wheel_clearance"] > 0.5).all())

    @unittest.skipUnless(IS_HOLEPASS, "Refined takeoff shaping belongs to the Holepass task")
    def test_airtime_tuck_and_takeoff_contact_rewards_are_phase_gated(self):
        course = self.make_course()
        lengths = torch.full((2, 2), 0.16)
        forces = torch.full((2, 2), 20.0)

        course.phase[:] = course.PUSH
        push = course.reward_terms(
            contact_force=forces, root_height=torch.full((2,), 0.30),
            vz=torch.full((2,), 1.0), leg_length=lengths,
            wheel_bottom_clearance=torch.zeros_like(lengths), upright_cos=torch.ones(2),
            roll_error=torch.tensor([0.1, 0.3]),
        )
        self.assertTrue(torch.equal(push["jump_takeoff_contact"], torch.ones(2)))
        self.assertTrue(torch.equal(push["jump_flight"], torch.zeros(2)))
        self.assertTrue(torch.allclose(push["jump_push_velocity"], torch.full((2,), 0.5)))
        self.assertTrue(torch.equal(push["jump_leg_asymmetry"], torch.zeros(2)))
        self.assertTrue(torch.allclose(push["jump_roll"], torch.tensor([0.01, 0.09])))

        unequal_lengths = lengths.clone()
        unequal_lengths[1, 1] += 0.04
        asymmetric_push = course.reward_terms(
            contact_force=forces, root_height=torch.full((2,), 0.30),
            vz=torch.ones(2), leg_length=unequal_lengths,
            wheel_bottom_clearance=torch.zeros_like(lengths), upright_cos=torch.ones(2),
        )
        self.assertTrue(torch.allclose(asymmetric_push["jump_leg_asymmetry"], torch.tensor([0.0, 1.0])))

        course.phase[:] = course.FLIGHT
        course.airborne[:] = True
        flight = course.reward_terms(
            contact_force=torch.zeros_like(forces), root_height=torch.full((2,), 0.45),
            vz=torch.full((2,), 1.0), leg_length=lengths,
            wheel_bottom_clearance=torch.full_like(lengths, 0.25), upright_cos=torch.ones(2),
        )
        self.assertTrue(torch.equal(flight["jump_flight"], torch.ones(2)))
        self.assertTrue(torch.equal(flight["jump_takeoff_contact"], torch.zeros(2)))
        self.assertTrue((flight["jump_leg_tuck"] > 0.99).all())
        self.assertTrue((flight["jump_leg_short"] > 0.5).all())
        self.assertTrue((flight["jump_wheel_clearance"] > 0.5).all())

        course.phase[:] = course.LAND
        landed = course.reward_terms(
            contact_force=forces, root_height=torch.full((2,), 0.30),
            vz=torch.zeros(2), leg_length=lengths,
            wheel_bottom_clearance=torch.zeros_like(lengths), upright_cos=torch.ones(2),
        )
        self.assertTrue(torch.equal(landed["jump_takeoff_contact"], torch.zeros(2)))

    @unittest.skipUnless(IS_HOLEPASS, "Takeoff extension-rate shaping belongs to the Holepass task")
    def test_leg_extension_speed_reward_only_pays_for_fast_supported_push(self):
        course = self.make_course(count=1)
        course.phase[0] = course.PUSH
        course.previous_leg_length[0] = torch.tensor([0.20, 0.20])
        course.previous_leg_length_valid[0] = True
        extended_lengths = torch.tensor([[0.22, 0.22]])
        self.tick(course, leg_length=extended_lengths)
        contact = torch.full((1, 2), 20.0)
        rewards = course.reward_terms(
            contact_force=contact,
            root_height=torch.tensor([0.30]),
            vz=torch.zeros(1),
            leg_length=extended_lengths,
            wheel_bottom_clearance=torch.zeros_like(extended_lengths),
        )
        self.assertAlmostEqual(course.leg_extension_speed.item(), 1.0, places=5)
        self.assertAlmostEqual(rewards["jump_leg_extension_speed"].item(), 2.0 / 3.0, places=5)
        self.assertEqual(rewards["jump_takeoff_contact"].item(), 1.0)

        course.phase[0] = course.FLIGHT
        airborne = course.reward_terms(
            contact_force=torch.zeros_like(contact),
            root_height=torch.tensor([0.30]),
            vz=torch.zeros(1),
            leg_length=extended_lengths,
            wheel_bottom_clearance=torch.zeros_like(extended_lengths),
        )
        self.assertEqual(airborne["jump_leg_extension_speed"].item(), 0.0)
        self.assertEqual(airborne["jump_takeoff_contact"].item(), 0.0)

    @unittest.skipUnless(IS_HOLEPASS, "Minimum peak height belongs to the Holepass task")
    def test_minimum_peak_height_blocks_small_hop_success(self):
        course = self.make_course(minimum_peak_height_m=0.45)
        self.tick(course)
        self.tick(course)
        for _ in range(2):
            self.tick(course, contact_force=torch.zeros(2, 2), root_height=torch.full((2,), 0.30))
        for _ in range(20):
            self.tick(course, root_height=torch.full((2,), 0.30))
        self.assertFalse(course.succeeded.any())

    @unittest.skipUnless(IS_HOLEPASS, "Qualified flight belongs to the Holepass task")
    def test_qualified_landing_requires_height_duration_and_rise_in_first_flight(self):
        course = self.make_course(count=4, minimum_peak_height_m=0.45,
                                  minimum_airborne_s=0.08, minimum_airborne_rise_m=0.02)
        for _ in range(2):
            self.tick(course, root_height=torch.full((4,), 0.48))
        air = torch.zeros(4, 2)
        self.tick(course, contact_force=air, root_height=torch.tensor([0.40, 0.40, 0.40, 0.46]))
        self.tick(course, contact_force=air, root_height=torch.tensor([0.43, 0.43, 0.46, 0.47]))
        self.tick(course, contact_force=air, root_height=torch.tensor([0.46, 0.44, 0.46, 0.47]))
        ground_after_three_steps = air.clone()
        ground_after_three_steps[2] = 20.0
        self.tick(course, contact_force=ground_after_three_steps,
                  root_height=torch.tensor([0.46, 0.43, 0.46, 0.47]), vz=torch.full((4,), -0.4))
        # A later bounce cannot extend the qualifying first flight or raise its peak.
        bounce = torch.full_like(air, 20.0)
        bounce[2] = 0.0
        for _ in range(2):
            self.tick(course, contact_force=bounce, root_height=torch.full((4,), 0.50),
                      vz=torch.full((4,), -0.4))
        for _ in range(2):
            events = self.tick(course)
        self.assertEqual(events["finish"].tolist(), [True, False, False, False])
        self.assertEqual(course.just_missed.tolist(), [False, True, True, True])
        self.assertFalse(events["fail"].any())
        self.assertFalse(course.active.any())
        self.assertAlmostEqual(course.airborne_peak_height[2].item(), 0.46, places=5)
        self.assertAlmostEqual(course.first_flight_duration[2].item(), 0.06, places=5)

    @unittest.skipUnless(IS_HOLEPASS, "Airborne tuck qualification belongs to the Holepass task")
    def test_qualified_landing_requires_both_legs_short_in_the_same_flight_step(self):
        count = 7
        course = self.make_course(count=count, minimum_peak_height_m=0.45, minimum_airborne_s=0.08,
                                  minimum_airborne_rise_m=0.02, airborne_tuck_max_leg_m=0.20)
        ground = torch.full((count, 2), 20.0)
        air = torch.zeros_like(ground)
        extended = torch.full_like(ground, 0.25)

        def step(contact, height, legs, speed=0.0):
            return self.tick(course, contact_force=contact, root_height=torch.full((count,), height),
                             vz=torch.full((count,), speed), leg_length=legs)

        for _ in range(2):
            step(ground, 0.39, extended)
        dropout = extended.clone()
        dropout[5] = 0.18
        step(air, 0.39, dropout)
        step(ground, 0.39, extended)

        liftoff = extended.clone()
        liftoff[6] = 0.18
        step(air, 0.39, liftoff)
        first_tuck = extended.clone()
        first_tuck[0] = 0.18
        first_tuck[1, 0] = 0.18
        first_tuck[2] = 0.20
        step(air, 0.42, first_tuck)
        second_tuck = extended.clone()
        second_tuck[1, 1] = 0.18
        step(air, 0.46, second_tuck)
        step(air, 0.46, extended)

        touchdown = extended.clone()
        touchdown[3] = 0.18
        step(ground, 0.42, touchdown, speed=-0.4)
        bounce_contact = ground.clone()
        bounce_contact[4] = 0.0
        bounce_tuck = extended.clone()
        bounce_tuck[4] = 0.18
        for _ in range(2):
            step(bounce_contact, 0.43, bounce_tuck, speed=-0.4)
        for _ in range(2):
            events = step(ground, 0.39, extended)
        self.assertEqual(events["finish"].tolist(), [True, False, False, False, False, False, True])
        self.assertEqual(course.just_missed.tolist(), [False, True, True, True, True, True, False])
        self.assertFalse(events["fail"].any())
        course.reset(torch.tensor([0]), 10)
        self.assertFalse(course.tucked_in_first_flight[0])
        self.assertTrue(course.tucked_in_first_flight[6])

    @unittest.skipUnless(IS_HOLEPASS, "Event rewards belong to the Holepass task")
    def test_liftoff_rewards_first_clear_frame_once_after_confirmation(self):
        course = self.make_course(count=1, target_root_height_m=0.45, minimum_airborne_s=0.08)
        ground = torch.full((1, 2), 20.0)
        air = torch.zeros_like(ground)

        def step(forces, height, vz=0.0):
            h, speed = torch.tensor([height]), torch.tensor([vz])
            self.tick(course, contact_force=forces, root_height=h, vz=speed)
            rates = course.reward_terms(contact_force=forces, root_height=h, vz=speed,
                                        leg_length=torch.full_like(ground, 0.16),
                                        wheel_bottom_clearance=torch.tensor([[0.30, 0.10]]))
            return {name: value.item() * 0.02 for name, value in rates.items()}

        step(ground, 0.45)
        step(ground, 0.45)
        self.assertEqual(step(air, 0.40, 1.6)["jump_liftoff"], 0.0)
        self.assertEqual(step(ground, 0.45)["jump_liftoff"], 0.0)
        self.assertEqual(step(air, 0.39, 1.2)["jump_liftoff"], 0.0)
        launch = step(air, 0.42, 0.1)
        self.assertAlmostEqual(launch["jump_liftoff"], 0.75, places=5)
        self.assertAlmostEqual(launch["jump_flight_height"], 0.8, places=5)
        self.assertLess(launch["jump_wheel_clearance"], 0.001)
        peak = step(air, 0.49)
        self.assertAlmostEqual(peak["jump_flight_height"], 0.2, places=5)
        self.assertEqual(peak["jump_liftoff"], 0.0)
        self.assertEqual(step(air, 0.50)["jump_flight_height"], 0.0)
        self.assertEqual(step(ground, 0.40)["jump_successful_landing"], 0.0)
        self.assertAlmostEqual(step(ground, 0.40)["jump_successful_landing"], 1.0, places=5)
        self.assertEqual(step(ground, 0.40)["jump_successful_landing"], 0.0)


@unittest.skipUnless(IS_HOLEPASS, "The platform curriculum belongs to Holepass")
class PlatformCourseTests(unittest.TestCase):
    def test_start_iteration_and_exclusive_sampling(self):
        ids = torch.arange(5)
        draw = torch.tensor([0.01, 0.21, 0.29, 0.31, 0.51])
        platform = adapter.PlatformCourse(5, "cpu", adapter.PlatformCourseCfg())
        jump = JumpCourse(5, "cpu", JumpCourseCfg(enabled=True, iteration_start=1000, reset_fraction=0.30))
        for iteration, jump_enabled in ((999, False), (1000, True), (2499, True)):
            with self.subTest(iteration=iteration):
                jump.reset(ids, iteration, draw=draw)
                platform.reset(ids, iteration, draw, jump.reset_fraction_at(iteration))
                expected = [True, True, True, False, False] if jump_enabled else [False] * 5
                self.assertEqual(jump.selected.tolist(), expected)
                self.assertFalse(platform.selected.any())
        jump.reset(ids, 2500, draw=draw)
        platform.reset(ids, 2500, draw, jump.reset_fraction_at(2500))
        self.assertEqual(platform.selected.tolist(), [False, False, False, True, False])
        self.assertFalse((platform.selected & jump.selected).any())
        self.assertAlmostEqual(platform.height[3].item(), 0.15)
        platform.reset(ids, 5999, draw, jump.reset_fraction_at(5999))
        self.assertTrue(platform.selected[3])
        platform.reset(ids, 6000, draw, jump.reset_fraction_at(6000))
        self.assertFalse(platform.selected.any())
        self.assertFalse(platform.send_jump_flag.any())

    def test_jump_flag_is_optional_and_times_out_without_retriggering(self):
        cfg = adapter.PlatformCourseCfg(jump_flag_distance_range_m=(0.60, 0.60))
        platform = adapter.PlatformCourse(2, "cpu", cfg)
        platform.reset(torch.arange(2), 2500, torch.tensor([0.35, 0.45]), 0.30)
        self.assertEqual(platform.send_jump_flag.tolist(), [True, False])
        args = dict(dt=1.0, time=torch.ones(2), root=torch.zeros(2, 3), wheels=torch.zeros(2, 2, 3),
                    vertical_force=torch.zeros(2, 2), upright=torch.ones(2), vz=torch.zeros(2),
                    tilt_rate=torch.zeros(2), blocked=torch.zeros(2, dtype=torch.bool))
        platform.update(**args)
        self.assertFalse(platform.jump_flag_active.any())
        args["root"][:, 0] = platform.front_x - 0.59
        platform.update(**args)
        self.assertEqual(platform.jump_flag_active.tolist(), [True, False])
        self.assertEqual(platform.jump_flag_time.tolist(), [0.0, -1.0])
        self.assertTrue(platform.near_platform.all())
        for _ in range(5):
            platform.update(**args)
        self.assertFalse(platform.jump_flag_active.any())
        self.assertEqual(platform.jump_flag_time.tolist(), [4.0, -1.0])

    def test_jump_flag_distance_is_sampled_per_environment_and_kept_until_reset(self):
        count = 32
        platform = adapter.PlatformCourse(count, "cpu", adapter.PlatformCourseCfg())
        platform.reset(torch.arange(count), 2500, torch.full((count,), 0.35), 0.30)
        distances = platform.jump_flag_distance.clone()
        front_x = platform.front_x.clone()
        speeds = platform.approach_speed.clone()
        self.assertTrue(((distances >= 0.50) & (distances <= 0.70)).all())
        self.assertGreater(distances.unique().numel(), 1)
        self.assertTrue(((front_x >= 1.50) & (front_x <= 2.50)).all())
        self.assertGreater(front_x.unique().numel(), 1)
        self.assertTrue(((speeds >= 0.80) & (speeds <= 1.80)).all())
        self.assertGreater(speeds.unique().numel(), 1)

        root = torch.zeros(count, 3)
        trigger_x = front_x - distances
        root[:, 0] = trigger_x - 0.001
        args = dict(dt=0.02, time=torch.ones(count), root=root, wheels=torch.zeros(count, 2, 3),
                    vertical_force=torch.zeros(count, 2), upright=torch.ones(count), vz=torch.zeros(count),
                    tilt_rate=torch.zeros(count), blocked=torch.zeros(count, dtype=torch.bool))
        platform.update(**args)
        self.assertFalse(platform.jump_flag_active.any())
        root[::2, 0] = trigger_x[::2]
        platform.update(**args)
        self.assertTrue(platform.jump_flag_active[::2].all())
        self.assertFalse(platform.jump_flag_active[1::2].any())
        torch.testing.assert_close(platform.jump_flag_distance, distances)
        torch.testing.assert_close(platform.front_x, front_x)
        torch.testing.assert_close(platform.approach_speed, speeds)

    def test_platform_difficulty_changes_only_for_reset_episodes(self):
        cfg = adapter.PlatformCourseCfg(initial_approach_speed_range_mps=(0.80, 0.80),
                                       approach_speed_range_mps=(2.0, 2.0))
        platform = adapter.PlatformCourse(2, "cpu", cfg)
        platform.reset(torch.arange(2), 3499, torch.full((2,), 0.35), 0.30)
        platform.reset(torch.tensor([1]), 3500, torch.tensor([0.35]), 0.30)
        torch.testing.assert_close(platform.height, torch.tensor([0.15, 0.20]))
        torch.testing.assert_close(platform.approach_speed, torch.tensor([0.80, 2.0]))

        wheels = torch.tensor([[[0.2, 0.2, 0.21], [0.2, -0.2, 0.21]]]).repeat(2, 1, 1)
        wheels[:, :, 0] += platform.front_x[:, None]
        forces = torch.full((2, 2), 20.0)
        self.assertEqual(platform.wheels_on_top(wheels, forces).all(dim=1).tolist(), [True, False])
        wheels[:, :, 2] += 0.05
        self.assertEqual(platform.wheels_on_top(wheels, forces).all(dim=1).tolist(), [False, True])

    def test_success_requires_two_supported_wheels_inside_top_and_is_awarded_once(self):
        platform = adapter.PlatformCourse(6, "cpu", adapter.PlatformCourseCfg())
        platform.selected[:] = True
        platform.front_x[:] = 1.0
        wheels = torch.tensor([[[1.20, 0.2, 0.26], [1.20, -0.2, 0.26]]]).repeat(6, 1, 1)
        forces = torch.full((6, 2), 20.0)
        wheels[1, 0, 0] = 1.02  # vertical wall / front edge
        wheels[2, 1, 2] = 0.06  # one wheel on lower ground
        forces[3, 1] = 0.0       # one wheel airborne above the top
        wheels[4, :, 1] = 1.0   # beside the platform
        wheels[5, :, 0] = 2.48  # over the rear edge
        args = dict(dt=0.02, time=torch.ones(6), root=torch.full((6, 3), 1.20),
                    upright=torch.ones(6), vz=torch.zeros(6), tilt_rate=torch.zeros(6),
                    blocked=torch.zeros(6, dtype=torch.bool), wheels=wheels, vertical_force=forces)
        for _ in range(9):
            platform.update(**args)
            self.assertFalse(platform.just_succeeded.any())
        platform.update(**args)
        self.assertEqual(platform.just_succeeded.tolist(), [True, False, False, False, False, False])
        args["time"].fill_(6.0)
        self.assertEqual(platform.update(**args).tolist(), [False, True, True, True, True, True])
        self.assertFalse(platform.just_succeeded.any())


class AdapterTests(unittest.TestCase):
    def make_env(self):
        env = EnvClass()
        env.num_envs, env.device, env.step_dt = 2, "cpu", 0.02
        env.cfg = SimpleNamespace(unified_jump_course_cfg=asdict(JumpCourseCfg(enabled=True)))
        env.terminal = torch.tensor([True, False])
        env.timeout = torch.zeros(2, dtype=torch.bool)
        env.common_step_counter = 1
        env.episode_length_buf = torch.ones(2, dtype=torch.long)
        env.robot = SimpleNamespace(data=SimpleNamespace(
            projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(2, 1),
            root_pos_w=torch.tensor([[0., 0., 0.3]]).repeat(2, 1),
            root_lin_vel_w=torch.zeros(2, 3), root_ang_vel_b=torch.zeros(2, 3),
            body_pos_w=torch.tensor([[[0., 0., 0.31], [0., 0., 0.31]]]).repeat(2, 1, 1),
        ))
        env._wheel_link_idx = torch.tensor([0, 1])
        env.terrain = SimpleNamespace(env_origins=torch.zeros(2, 3))
        env.contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.full((2, 2, 3), 10.0)))
        env._desired_contact_link_idx = [0, 1]
        env.command_generator = SimpleNamespace(special_mode_id=torch.full((2,), -1))
        env.command_generator.command = torch.tensor([[1.0, 0.0, 0.5], [-1.0, 0.0, -0.5]])
        env.command_generator.vel_command_b = env.command_generator.command.clone()
        env.command = env.command_generator.command.clone()
        env._get_root_quat_inv_and_wheel_pos_b = lambda: (
            None, torch.tensor([[[0., 0., -0.2], [0., 0., -0.2]]]).repeat(2, 1, 1), None, None, None
        )
        return env

    @unittest.skipUnless(IS_HOLEPASS, "Zero-command jump sampling belongs to the Holepass task")
    def test_zero_jump_command_override(self):
        env = self.make_env()
        course = env._jump_course()
        course.zero_command_selected[0] = True
        course.pending[0] = True
        env._on_command_updated()
        self.assertTrue(torch.equal(env.command[0], torch.zeros(3)))
        self.assertTrue(torch.equal(env.command_generator.command[0], torch.zeros(3)))
        self.assertTrue(torch.equal(env.command[1], torch.tensor([-1.0, 0.0, -0.5])))

    def test_mode_block_keeps_shape_and_normal_rows(self):
        env = self.make_env()
        course = env._jump_course()
        course.phase[0] = course.FLIGHT
        obs = env._get_ctrl_mode_obs_raw()
        self.assertEqual(tuple(obs.shape), (2, 7))
        self.assertEqual(obs[0, 0].item(), 0.0)
        self.assertEqual(obs[0, 4].item(), 1.0)
        self.assertAlmostEqual(obs[0, 5].item(), 0.65, places=5)
        self.assertEqual(obs[1, 0].item(), 1.0)
        self.assertEqual(obs[1, 4].item(), 0.0)

    @unittest.skipUnless(IS_HOLEPASS, "Platform observations belong to Holepass")
    def test_platform_observations_and_drive_commands_hide_geometry(self):
        env = self.make_env()
        env.cfg.unified_jump_course_cfg["target_root_height_m"] = 0.45
        cfg = adapter.PlatformCourseCfg(height_m=0.20)
        env._platform = adapter.PlatformCourse(2, "cpu", cfg)
        env._platform.selected[:] = True
        env._platform.approach_speed[:] = torch.tensor([0.65, 1.80])
        env._platform.jump_flag_time[0] = 0.15
        expected = torch.tensor([[0., 0., 0., 0., 1., 0.45, 0.15], [1., 0., 0., 0., 0., 0., 0.]])
        torch.testing.assert_close(env._get_ctrl_mode_obs_raw(), expected)
        env._on_command_updated()
        command = env.command.clone()
        env.robot.data.root_pos_w[0, 0] = 1.45
        env._platform.front_x[:] = 1.5
        env._platform.height[:] = 0.25
        torch.testing.assert_close(env._get_ctrl_mode_obs_raw(), expected)
        env._on_command_updated()
        torch.testing.assert_close(env.command, command)
        torch.testing.assert_close(command, torch.tensor([[0.65, 0., 0.], [1.80, 0., 0.]]))

    def test_masks_only_jump_rows_and_keeps_safety_penalties(self):
        env = self.make_env()
        course = env._jump_course()
        course.phase[0] = course.PUSH
        terms = {k: torch.ones(2) for k in (
            "track_height_exp_tight", "lin_vel_z", "track_lin_vel_xy", "track_ang_vel_z",
            "undesired_contact", "joint_torque", "action_smoothness_leg",
        )}
        actual = env._postprocess_reward_terms(terms)
        self.assertTrue(torch.equal(actual["track_height_exp_tight"], torch.tensor([0., 1.])))
        self.assertTrue(torch.allclose(actual["action_smoothness_leg"], torch.tensor([0.1, 1.])))
        for k in ("track_lin_vel_xy", "track_ang_vel_z", "undesired_contact", "joint_torque"):
            self.assertTrue(torch.equal(actual[k], torch.ones(2)))

    def test_terminal_contact_never_suppressed_and_disabled_passthrough(self):
        env = self.make_env()
        course = env._jump_course()
        course.phase[:] = course.PUSH
        terminated, timeout = env._get_dones()
        self.assertTrue(terminated[0])
        self.assertTrue(course.failed[0])
        self.assertFalse(timeout.any())
        env.cfg.unified_jump_course_cfg["enabled"] = False
        expected = FakeDoglegEnv._get_ctrl_mode_obs_raw(env)
        self.assertTrue(torch.equal(env._get_ctrl_mode_obs_raw(), expected))


if __name__ == "__main__":
    unittest.main()
