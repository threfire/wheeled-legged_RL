"""CPU tests of the production height hooks; no Isaac Sim process is launched."""
import ast
import copy
from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from types import ModuleType
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v2"
COURSE_CONFIG = runpy.run_path(str(SOURCE / "height_response_cfg_v2.py"))
CONFIG = COURSE_CONFIG["HEIGHT_RESPONSE_CURRICULUM"]

# Exercise the actual inherited methods without importing the GPU simulation.
tree = ast.parse((SOURCE / "base_env_v2.py").read_text())
names = {
    "_init_special_height_wave_state", "_cfg_value", "_height_command_special_modes_cfg",
    "_get_height_command_profile_cfg", "_height_command_special_mode_entries",
    "_is_height_command_special_mode_active", "_sample_height_command_special_phase",
    "_sample_height_wave_param", "_resample_height_command_special_modes",
    "_apply_height_command_special_modes",
}
methods = [node for cls in tree.body if isinstance(cls, ast.ClassDef)
           for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
assert len(methods) == len(names)
minimal = ast.Module(body=[ast.ClassDef(name="HeightHooks", bases=[], keywords=[],
                                     body=methods, decorator_list=[])], type_ignores=[])
namespace = dict(torch=torch, math=math, Mapping=Mapping, Sequence=Sequence)
exec(compile(ast.fix_missing_locations(minimal), "height_hooks", "exec"), namespace)

branch_tree = ast.parse((SOURCE / "height_response_env_v2.py").read_text())
branch_class = next(node for node in branch_tree.body if isinstance(node, ast.ClassDef))
branch_class.name = "HeightResponseHooks"
branch_class.bases = [ast.Name(id="HeightHooks", ctx=ast.Load())]
exec(compile(ast.fix_missing_locations(ast.Module(body=[branch_class], type_ignores=[])),
             "height_branch", "exec"), namespace)


class Harness(namespace["HeightResponseHooks"]):
    def __init__(self, count=10000, *, reward_best_error=False):
        self.num_envs, self.device, self.step_dt = count, "cpu", 0.02
        self.iteration = 0
        progressive_height_cfg = copy.deepcopy(CONFIG)
        progressive_height_cfg["reward_best_error"] = reward_best_error
        self.cfg = SimpleNamespace(height_command_special_modes_cfg=progressive_height_cfg)
        self.episode_length_buf = torch.full((count,), 150, dtype=torch.long)
        self.command_generator = SimpleNamespace(
            command=torch.zeros(count, 3), special_mode_id=torch.full((count,), -1))
        self.height = torch.full((count,), .25)
        self.target = self.height.clone()
        self.reset_terminated = torch.zeros(count, dtype=torch.bool)
        self.reset_buf = self.reset_terminated.clone()
        self._tuck_phase = torch.zeros(count, dtype=torch.long)
        self.height_reward_airborne_state = torch.zeros(count, dtype=torch.bool)
        self.predefined_reset_air_command_limit_remaining_time = torch.zeros(count)
        self.robot = SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_w=torch.zeros(count, 3),
            root_lin_vel_w=torch.zeros(count, 3),
            projected_gravity_b=torch.tensor([[0., 0., -1.]]).repeat(count, 1),
        ))
        self._init_special_height_wave_state()

    def _as_env_ids_tensor(self, ids):
        return torch.arange(self.num_envs) if ids is None else torch.as_tensor(ids)

    def _get_reset_training_iteration(self):
        return self.iteration

    def _get_observed_height(self):
        return self.height

    def _get_effective_height_cmd(self):
        return self.target

    def score(self, vertical_speed=0.0):
        self._pre_physics_step(None)
        self.robot.data.root_link_lin_vel_w[:, 2] = torch.as_tensor(vertical_speed)
        self.robot.data.root_lin_vel_w[:, 2] = torch.as_tensor(vertical_speed)
        self.height += self.robot.data.root_link_lin_vel_w[:, 2] * self.step_dt
        return self._postprocess_reward_terms({
            "desired_contact": torch.zeros_like(self.height),
            "undesired_contact": torch.zeros_like(self.height),
            "lin_vel_z": self.robot.data.root_link_lin_vel_w[:, 2].square(),
        })


namespace["HeightHooks"]._pre_physics_step = lambda self, actions: None
namespace["HeightHooks"]._postprocess_reward_terms = lambda self, rewards: rewards


class HeightCourseTests(unittest.TestCase):
    def test_flat_and_pretraining_configs_are_isolated(self):
        class FlatCfg:
            def __post_init__(self):
                self.height_command_special_modes_cfg = {"enabled": False, "modes": {}}
                self.rewards = {"track_height_square": -1.0}
                self.commands = SimpleNamespace(special_modes={"dash": SimpleNamespace(iteration_start=2000)})

        class LandingCfg:
            def __init__(self):
                self.rewards = {"track_height_square": -1.0}
                self.commands = SimpleNamespace(special_modes={"dash": SimpleNamespace(iteration_start=2000)})
                self.predefined_reset_air = {"enabled": True, "modes": ({"iteration_start": 0},)}
                self.airborne_state_machine_cfg = {
                    "enabled": True, "reward_scales": {"flat_orientation_y_v": 0.0}
                }
                self.high_tuck_course = {"iteration_start": 1500}
                init_state = SimpleNamespace(
                    joint_pos={"gimbal_pitch_joint": 0.0},
                    replace=lambda **kwargs: SimpleNamespace(**kwargs),
                )
                self.robot_cfg = SimpleNamespace(
                    init_state=init_state, replace=lambda **kwargs: SimpleNamespace(**kwargs)
                )

            def __post_init__(self):
                pass

        cfg_tree = ast.parse((SOURCE / "height_response_env_cfg_v2.py").read_text())
        cls = next(node for node in cfg_tree.body if isinstance(node, ast.ClassDef))
        cls.decorator_list = []
        scope = dict(copy=copy, HolepassV2LandingEnvCfg=LandingCfg, **COURSE_CONFIG)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                     "height_branch_cfg", "exec"), scope)
        flat, height = FlatCfg(), scope["HolepassV2HeightResponseEnvCfg"]()
        flat.__post_init__()
        height.__post_init__()
        self.assertEqual(flat.rewards, {"track_height_square": -1.0})
        self.assertEqual(height.rewards, flat.rewards | COURSE_CONFIG["HEIGHT_RESPONSE_REWARDS"])
        self.assertEqual(flat.commands.special_modes["dash"].iteration_start, 2000)
        self.assertEqual(height.commands.special_modes["dash"].iteration_start, 2000)
        self.assertEqual(height.predefined_reset_air["modes"][0]["iteration_start"], 2500)
        self.assertEqual(height.airborne_state_machine_cfg["iteration_start"], 2500)
        self.assertEqual(height.airborne_state_machine_cfg["reward_scales"]["flat_orientation_y_v"], 0.0)
        self.assertEqual(height.high_tuck_course["iteration_start"], 4000)
        self.assertEqual(height.robot_cfg.init_state.joint_pos["gimbal_pitch_joint"], height.gimbal_pitch_target_pos)
        height.height_command_special_modes_cfg["modes"].clear()
        self.assertEqual(len(CONFIG["modes"]), 2)

    def test_registered_tasks_keep_separate_classes(self):
        gym = ModuleType("gymnasium")
        registrations = {}
        gym.register = lambda **kw: registrations.update({kw["id"]: kw})
        with patch.dict(sys.modules, gymnasium=gym):
            runpy.run_path(str(SOURCE / "__init__.py"), run_name="v2_test_tasks")
        flat = registrations["Robotics-Dogleg-Holepass-v2"]
        pretrain = registrations["Robotics-Dogleg-Holepass-HeightResponse-v2"]
        self.assertTrue(flat["entry_point"].endswith(".env:HolepassV2Env"))
        self.assertTrue(flat["kwargs"]["env_cfg_entry_point"].endswith(".env_cfg:HolepassV2FlatEnvCfg"))
        self.assertNotEqual(flat["entry_point"], pretrain["entry_point"])
        self.assertNotEqual(flat["kwargs"]["env_cfg_entry_point"], pretrain["kwargs"]["env_cfg_entry_point"])

    def test_schedule_and_sampling_fraction(self):
        env = Harness()
        for iteration, easy, fast in ((999, 0., 0.), (1000, .1, 0.),
                                     (1499, .1, 0.), (1500, .1, .2), (6000, .1, .2)):
            env.iteration = iteration
            torch.manual_seed(42)
            env._resample_height_command_special_modes(None)
            assigned = env.height_command_special_mode_id
            self.assertAlmostEqual((assigned == 0).float().mean().item(), easy, delta=.015)
            self.assertAlmostEqual((assigned == 1).float().mean().item(), fast, delta=.015)

    def test_special_modes_fast_commands_and_reset_are_excluded(self):
        env = Harness(6)
        env.iteration = 1000
        env.command_generator.special_mode_id[:2] = torch.tensor([0, 2])  # spin and dash
        env.command_generator.command[2, 0] = -1.1
        env.command_generator.command[3, 2] = 1.1
        env.episode_length_buf[4] = 0
        before = env.command_generator.command.clone()
        with patch.object(torch, "rand", side_effect=lambda n, **kw: torch.zeros(n, **kw)):
            env._resample_height_command_special_modes(None)
            self.assertEqual(env.height_command_special_mode_id.tolist(), [-1, -1, -1, -1, -1, 0])
        self.assertTrue(torch.equal(env.command_generator.command, before))
        # A later speed-mode resample must clear a previous height assignment.
        env.command_generator.special_mode_id[5] = 1
        env._resample_height_command_special_modes([5])
        self.assertEqual(env.height_command_special_mode_id[5].item(), -1)

    def test_target_is_held_then_independently_resampled(self):
        env = Harness(2)
        env.iteration = 2000
        torch.manual_seed(42)
        env.height_command_special_mode_id[0] = 1
        base = torch.tensor([.25, .22])
        first = env._apply_height_command_special_modes(base)
        deadline = int(env._height_step_next_update[0])
        env.episode_length_buf[0] = deadline - 1
        self.assertTrue(torch.equal(env._apply_height_command_special_modes(base), first))
        env.episode_length_buf[0] = deadline
        second = env._apply_height_command_special_modes(base)
        self.assertNotEqual(first[0].item(), second[0].item())
        self.assertEqual(second[1].item(), base[1].item())
        self.assertTrue(torch.equal(env._apply_height_command_special_modes(base), second))
        self.assertTrue(torch.equal(base, torch.tensor([.25, .22])))

    def test_new_heading_acceleration_clears_only_ineligible_steps(self):
        env = Harness(2)
        env.height_command_special_mode_id[:] = torch.tensor([0, 1])
        env.iteration = 2000
        env.command_generator.command[1, 2] = 2.
        env._height_step_target[0] = .28
        env._height_step_next_update[0] = env.episode_length_buf[0] + 1
        base = torch.tensor([.25, .30])
        self.assertTrue(torch.equal(env._apply_height_command_special_modes(base), torch.tensor([.28, .30])))
        self.assertEqual(env.height_command_special_mode_id.tolist(), [0, -1])

    def test_sampled_targets_and_hold_times_stay_in_stage_ranges(self):
        env = Harness()
        env.iteration = 2000
        torch.manual_seed(42)
        env._resample_height_command_special_modes(None)
        targets = env._apply_height_command_special_modes(torch.full_like(env.height, .25))
        for index, lower, upper, hold_min, hold_max in (
            (0, .26, .34, .67, 1.0), (1, .18, .42, .50, .67),
        ):
            assigned = env.height_command_special_mode_id == index
            self.assertGreaterEqual(targets[assigned].min().item(), lower)
            self.assertLessEqual(targets[assigned].max().item(), upper)
            self.assertLess(targets[assigned].min().item(), lower + .01)
            self.assertGreater(targets[assigned].max().item(), upper - .01)
            hold = (env._height_step_next_update[assigned] - env.episode_length_buf[assigned]) * env.step_dt
            self.assertGreaterEqual(hold.min().item(), hold_min - env.step_dt / 2 - 1e-6)
            self.assertLessEqual(hold.max().item(), hold_max + env.step_dt / 2 + 1e-6)

    def test_height_step_velocity_reward_is_dense_and_target_directed(self):
        env = Harness(3)
        env.height_command_special_mode_id[:] = 0
        env.score()
        env.target[:] = .31
        first = env.score(torch.tensor([.4, 0.0, -.2]))
        torch.testing.assert_close(
            first["height_step_directed_vertical_speed"], torch.tensor([.4, 0.0, 0.0])
        )
        second = env.score(torch.tensor([.4, .8, -.2]))
        torch.testing.assert_close(
            second["height_step_directed_vertical_speed"], torch.tensor([.4, .8, 0.0])
        )
        self.assertFalse(second["height_step_early_tracking"].any())

    def test_height_step_velocity_reward_handles_down_steps_and_stops_at_target(self):
        env = Harness(2)
        env.height_command_special_mode_id[:] = 0
        env.score()
        env.target[:] = torch.tensor([.10, .31])
        result = env.score(torch.tensor([-.3, .0]))
        torch.testing.assert_close(
            result["height_step_directed_vertical_speed"], torch.tensor([.3, 0.0])
        )
        env.height[0] = env.target[0]
        result = env.score(torch.tensor([-.3, .4]))
        torch.testing.assert_close(
            result["height_step_directed_vertical_speed"], torch.tensor([0.0, .4])
        )

    def test_best_error_pays_only_new_progress_in_both_directions(self):
        env = Harness(2, reward_best_error=True)
        env.height_command_special_mode_id[:] = 0
        env.target[:] = torch.tensor([.31, .19])
        speeds = torch.tensor([1., -1.])
        for motion, improvement in ((1., .02), (-1., 0.), (1., 0.), (2., .04)):
            terms = env.score(speeds * motion)
            paid = terms["height_step_directed_vertical_speed"] * env.step_dt
            torch.testing.assert_close(paid, torch.full_like(paid, improvement))
        env.target[:] = .25
        env.reset_terminated[0] = True
        env.height_reward_airborne_state[1] = True
        self.assertFalse(env.score(-speeds)["height_step_directed_vertical_speed"].any())

    def test_settled_requires_continuous_hold_and_rearms_only_for_new_target(self):
        env = Harness(1, reward_best_error=True)
        env.height_command_special_mode_id[:] = 1
        env.target[:] = .29

        def bonus(speed=0.):
            return .2 * env.score(speed)["height_step_settled"].item() * env.step_dt

        self.assertEqual(bonus(2.) + bonus() + bonus(), 0.)
        self.assertEqual(bonus(-1.), 0.)
        self.assertEqual(bonus(1.) + sum(bonus() for _ in range(3)), 0.)
        self.assertAlmostEqual(bonus(), .2)
        self.assertEqual(bonus(-1.) + bonus(1.) + sum(bonus() for _ in range(6)), 0.)
        env.target[:] = .25
        self.assertAlmostEqual(bonus(-2.) + sum(bonus() for _ in range(6)), .2)

    def test_landing_and_high_tuck_samples_do_not_enter_height_course(self):
        env = Harness(1)
        env.height_command_special_mode_id[:] = 0
        env.predefined_reset_air_command_limit_remaining_time[:] = 1.0
        env._resample_height_command_special_modes([0])
        self.assertEqual(env.height_command_special_mode_id.item(), -1)
        env.predefined_reset_air_command_limit_remaining_time[:] = 0.0
        env.height_reward_airborne_state[:] = True
        env._resample_height_command_special_modes([0])
        self.assertEqual(env.height_command_special_mode_id.item(), -1)
        env.height_reward_airborne_state[:] = False
        env._tuck_phase[:] = 1
        env._resample_height_command_special_modes([0])
        self.assertEqual(env.height_command_special_mode_id.item(), -1)


if __name__ == "__main__":
    unittest.main()
