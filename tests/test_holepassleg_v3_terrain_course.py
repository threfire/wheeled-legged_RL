"""V3 扩展课程的 CPU 回归测试，不启动 Isaac Sim。"""
import ast
import random
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch


SOURCE = Path(__file__).resolve().parents[1] / "source/agent_tasks/agent_tasks/direct/wheelbipe/holepassleg_v3"
geometry = runpy.run_path(str(SOURCE / "course_terrain.py"))
adaptive = runpy.run_path(str(SOURCE / "adaptive_course.py"))
rolling = runpy.run_path(str(SOURCE / "rolling_balls.py"))


def load_definition(filename, name, **bindings):
    # 与 V2 测试一样，只加载待测定义，隔离 Isaac Sim 场景依赖。
    path = SOURCE / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), bindings)
    return bindings[name]


class TerrainCourseTests(unittest.TestCase):
    def test_ball_materials_are_shared_by_slot_without_changing_draws(self):
        class Body(NS):
            InitialStateCfg = NS

        sim = NS(SphereCfg=NS, RigidBodyPropertiesCfg=NS, MassPropertiesCfg=NS,
                 CollisionPropertiesCfg=NS, RigidBodyMaterialCfg=NS, PreviewSurfaceCfg=NS)
        assets = NS(RigidObjectCfg=Body, RigidObjectCollectionCfg=NS, RigidObjectCollection=lambda cfg: cfg)
        cfg = dict(diameter_m=.017, sliding_friction=(.50, .80), angular_damping=(.5, 2.5),
                   mass_kg=(.0029, .0035), restitution=(.20, .55))
        with patch.dict("sys.modules", {"isaaclab": NS(sim=sim, assets=assets),
                                       "isaaclab.sim": sim, "isaaclab.assets": assets}):
            balls = rolling["create_collection"](cfg, 42).rigid_objects
        self.assertEqual(len(balls), 12)
        rng = random.Random(42)
        for name, ball in balls.items():
            spawn = ball.spawn
            self.assertEqual(spawn.physics_material_path, f"/World/RollingBallMaterials/{name}")
            material = spawn.physics_material
            self.assertEqual(material.static_friction, rng.uniform(*cfg["sliding_friction"]))
            self.assertEqual(material.dynamic_friction, material.static_friction)
            self.assertEqual(spawn.rigid_props.angular_damping, rng.uniform(*cfg["angular_damping"]))
            self.assertEqual(spawn.mass_props.mass, rng.uniform(*cfg["mass_kg"]))
            self.assertEqual(material.restitution, rng.uniform(*cfg["restitution"]))

    def test_turn_gates_and_speed_bounds(self):
        class Mode(NS):
            Ranges = NS

        configure = load_definition("env_cfg.py", "_extension_commands", mdp=NS(SpecialModeEntryCfg=Mode))
        for review, iteration, expected in ((False, 299, .25), (False, 300, .25), (True, 0, .10)):
            modes = {k: Mode(ranges=NS(), iteration_end=-1) for k in ("dash", "spin_low", "spin_mid")}
            configure(NS(special_modes=modes, ranges=NS()), review=review)
            turns = [m for k, m in modes.items() if "turn" in k and m.iteration_start <= iteration
                     and (m.iteration_end < 0 or iteration < m.iteration_end)]
            self.assertAlmostEqual(sum(m.rel_envs for m in turns), expected)
            self.assertEqual(len(turns), 1 if iteration == 299 else 2)
            for mode in turns:
                x, yaw = mode.ranges.lin_vel_x, mode.ranges.ang_vel_z
                self.assertTrue(x[1][1] < 0 < x[0][0] and yaw[1][1] < 0 < yaw[0][0])
                self.assertLessEqual(x[0][1] * yaw[0][1], 5.0)

    def test_pellet_pitch_and_clearance(self):
        cfg = NS(size=(9., 9.), diameter_m=.017, spacing_m=.30, ground_thickness=.05)
        for level, clear in ((0., 1.65), (1., .60)):
            (floor, field), origin = geometry["spherical_pellets"](level, cfg)
            self.assertAlmostEqual(floor.bounds[1, 2], 0.)
            np.testing.assert_allclose(field.bounds[:, 2], [0., .017], atol=1e-9)
            tops = field.vertices[np.isclose(field.vertices[:, 2], .017), :2]
            self.assertGreater(len(tops), 750)
            self.assertGreaterEqual(np.linalg.norm(tops - origin[:2], axis=1).min(), clear - 1e-9)
            distance = np.linalg.norm(tops[::25, None, :] - tops, axis=2)
            np.testing.assert_allclose(np.partition(distance, 1, axis=1)[:, 1], .30)

    def test_both_travel_directions_hit_one_raised_side(self):
        cfg = NS(size=(9., 9.), approach_m=.75, height_range_m=(.02, .08), ground_thickness=.05)
        for level, height in ((0., .02), (1., .08)):
            meshes, origin = geometry["split_level"](level, cfg)

            def sample(x, y):
                point = origin[:2] + (x, y)
                return max(m.bounds[1, 2] for m in meshes
                           if np.all(m.bounds[0, :2] <= point) and np.all(point <= m.bounds[1, :2]))

            for direction in (-1, 1):
                self.assertEqual(sample(.7 * direction, .2), origin[2])
                self.assertEqual(sample(direction, -.2 * direction), 0.)
                self.assertAlmostEqual(sample(direction, .2 * direction), height)

    def test_flat_jump_draw_and_tile_boundaries(self):
        class Base:
            def _get_rough_terrain_boundary_time_out(self):
                return torch.zeros(4, dtype=torch.bool)

        env = load_definition("rough_env.py", "RoughCourseEnv", torch=torch, HolepassV2RoughEnv=Base)()
        gen = NS(size=(9., 9.), num_cols=20, sub_terrains={"plane_for_rm_rot": NS(proportion=.7)})
        env.cfg = NS(terrain=NS(terrain_generator=gen), unified_jump_course_cfg={"reset_fraction": .05},
                     rough_terrain_boundary_reset_cfg={"enabled": True, "margin": .5})
        env.device = "cpu"
        env.terrain = NS(terrain_types=torch.tensor([1, 13, 14, 19]), env_origins=torch.zeros(4, 3))
        with patch.object(torch, "rand", return_value=torch.tensor([.05, .09, 0., 0.])):
            draws = env._jump_reset_draw(torch.arange(4))
        torch.testing.assert_close(draws, torch.tensor([.025, .045, 1., 1.]))
        positions = torch.tensor([[6., 0.], [0., 35.6], [4.1, 0.], [0., -3.9]])
        env.robot = NS(data=NS(root_pos_w=positions))
        self.assertEqual(env._get_rough_terrain_boundary_time_out().tolist(), [False, True, True, False])


class AdaptiveCourseTests(unittest.TestCase):
    def setUp(self):
        names = ("plane_for_rm_rot", "pellet_17mm", "split_level", "stair_roll",
                 "stair_retract", "stair_jump", "stair_down", "rolling_17mm")
        tiles = {k: NS(proportion=width / 20) for k, width in zip(names, (12, 1, 1, 1, 1, 1, 1, 2))}
        cfg = dict(base_share=.60, interval=50, min_episodes=32, ema_rate=.20, max_share_change=.02)
        self.course = adaptive["AdaptiveCourse"](1000, "cpu", cfg, NS(
            sub_terrains=tiles, num_cols=20, curriculum=True))
        self.ids = torch.arange(1000)
        self.no = torch.zeros(1000, dtype=torch.bool)
        self.cols = self.course.reset(self.ids, self.no, self.no, 0)

    def test_column_mapping_and_partial_reset(self):
        c = self.course
        self.assertEqual(torch.bincount(c.group).tolist(), [600] + [50] * 8)
        self.assertTrue((self.cols[c.group <= 1] < 12).all())
        for group in range(2, 8):
            self.assertTrue((self.cols[c.group == group] == 10 + group).all())
        self.assertTrue((self.cols[c.group == 8] >= 18).all())
        previous = c.group.clone()
        partial = self.ids[previous == 4]
        c.steps.fill_(1.)
        c.reset(partial, ~self.no[partial], self.no[partial], 50)
        self.assertEqual(c.logs["Adaptive/updated"].item(), 0.)
        self.assertEqual(c.totals[4, 0].item(), 50.)
        torch.testing.assert_close(c.group, previous)
        self.assertTrue((c.steps[previous != 4] == 1.).all())

    def test_increase_weak_task_keep_rehearsal_and_recover(self):
        c = self.course
        for iteration in range(50, 1001, 50):
            c.steps.fill_(1.)
            c.reached.fill_(True)
            failed = c.group == (4 if iteration <= 350 else 1)
            before = c.share.clone()
            c.reset(self.ids, failed, ~failed, iteration)
            self.assertLessEqual((c.share - before).abs().max().item(), .020001)
            self.assertAlmostEqual(c.share.sum().item(), .4, places=5)
            self.assertTrue((c.share >= .02499).all())
            self.assertEqual((c.group == 0).sum().item(), 600)
            if iteration == 50:
                self.assertAlmostEqual(c.share[3].item(), .07, places=5)
                self.assertEqual(c.recent[0].item(), 0.)
        self.assertGreater(c.share[0].item(), c.share[3].item())

    def test_difficulty_uses_actual_tracking_and_challenge_entry(self):
        c = self.course
        vel = torch.zeros(1000)
        cmd = torch.zeros(1000, 3)
        cmd[:, 2] = 1.
        c.observe(cmd, vel, vel, vel, torch.full((1000, 2), 2.1), torch.ones(1000, 2))
        c.reset(self.ids, self.no, ~self.no, 50)
        # 只有位移、没有轮地证据时，七种地形均未通过。
        torch.testing.assert_close(c.recent, torch.tensor([.30, .15, .15, .30, .30, .30, .30, .15]))
        self.assertEqual(c.logs["Adaptive/rolling_displaced"].item(), 0.)

    def test_stair_success_and_difficulty_use_completed_episodes_by_mode(self):
        c = self.course
        c.steps.fill_(1.)
        c.reached[c.group == adaptive["STAIR_ROLL"]] = True
        c.reached[self.ids[c.group == adaptive["STAIR_RETRACT"]][:25]] = True
        # 下阶后仍然摔倒，即使期间满足落地判据，也不能算作成功。
        failed = c.group == adaptive["STAIR_DOWN"]
        c.reached[failed] = True
        c.reset(self.ids, failed, ~failed, 50)
        for mode, success in (("roll", 1.), ("retract", .5), ("jump", 0.), ("down", 0.)):
            self.assertEqual(c.logs[f"Adaptive/success_stair_{mode}"].item(), success)
        torch.testing.assert_close(c.recent[3:7], torch.tensor([0., .15, .30, .70]))
        self.assertTrue((c.share[3:6] < c.share[4:7]).all())
        self.assertFalse(c.reached.any())

    def test_base_review_eligibility_and_exclusion(self):
        # 使用 V2 的车高和收腿判据，省去 Isaac 场景构建。
        v2 = Path("../holepassleg_v2")
        landing = load_definition(v2 / "landing_env_v2.py", "HolepassV2LandingEnv",
                                  HolepassV2Env=object, torch=torch)
        height = load_definition(v2 / "height_response_env_v2.py", "HolepassV2HeightResponseEnv",
                                 HolepassV2LandingEnv=landing, torch=torch)
        progressive = load_definition(v2 / "progressive_pretraining_env_v2.py",
                                      "HolepassV2ProgressivePretrainingEnv",
                                      HolepassV2HeightResponseEnv=height, torch=torch)
        rough = load_definition(v2 / "rough_env_v2.py", "HolepassV2RoughEnv",
                                HolepassV2ProgressivePretrainingEnv=progressive, torch=torch)
        cls = load_definition("adaptive_env.py", "AdaptiveCourseEnv", RoughCourseEnv=rough, torch=torch, BASE=0)
        env = cls.__new__(cls)
        env.device = "cpu"
        env.adaptive_course = None
        self.assertFalse(env._height_command_candidate_mask(self.ids).any())
        env.adaptive_course = self.course
        env.cfg = NS(height_command_special_modes_cfg={"normal_commands_only": True}, rewards={},
                     high_tuck_course={}, predefined_reset_ground={"start_reset_time": 1.5})
        env.cfg.height_command_special_modes_cfg["modes"] = {"height_step_small": {}, "height_step_fast": {}}
        load_definition("env_cfg.py", "_configure_base_review")(env.cfg)
        for mode in env.cfg.height_command_special_modes_cfg["modes"].values():
            self.assertEqual((mode["iteration_start"], mode["rel_envs"]), (0, .05))
        self.assertEqual(env.cfg.height_command_special_modes_cfg["min_episode_time"], 1.5)
        self.assertTrue(env.cfg.height_command_special_modes_cfg["reward_best_error"])
        self.assertEqual(env.cfg.rewards["height_step_settled"], .2)
        self.assertEqual(env.cfg.high_tuck_course, dict(iteration_start=0, probability=1.,
                                                       base_reset_share=.02, airborne_fraction=0.))

        env._height_command_special_modes_cfg = lambda: env.cfg.height_command_special_modes_cfg
        env.predefined_reset_ground_command_override_until_time = torch.zeros(1000)
        env.predefined_reset_air_command_limit_mode_id = torch.full_like(self.ids, -1)
        env.predefined_reset_air_command_limit_remaining_time = torch.zeros(1000)
        env._progressive_jump_course = NS(selected=self.no.clone())
        env._tuck_phase = torch.zeros_like(self.ids)
        env.height_reward_airborne_state = self.no.clone()
        env.height_command_special_mode_id = torch.full_like(self.ids, -1)
        env.base_review = NS(reserved=self.no.clone())
        env.command_generator = NS(is_standing_env=self.no.clone(), special_mode_id=torch.full_like(self.ids, -1),
                                   command=torch.zeros(1000, 3))
        base = self.ids[self.course.group == 0]
        self.assertTrue(torch.equal(env._height_command_candidate_mask(self.ids), self.course.group == 0))
        self.assertFalse(env._high_tuck_candidate_mask(self.ids).any())
        env.base_review.reserved[base[:7]] = True
        self.assertEqual(env._high_tuck_candidate_mask(self.ids).sum().item(), 7)
        env._progressive_jump_course.selected[base[0]] = True
        env.predefined_reset_ground_command_override_until_time[base[1]] = 1.5
        env.predefined_reset_air_command_limit_mode_id[base[2]] = 0
        env.predefined_reset_air_command_limit_remaining_time[base[2]] = 3.
        env.command_generator.is_standing_env[base[3]] = True
        env.command_generator.special_mode_id[base[4]] = 1
        env._tuck_phase[base[5]] = 1
        env.height_command_special_mode_id[base[6]] = 0
        self.assertFalse(env._height_command_candidate_mask(base[:6]).any())
        self.assertFalse(env._high_tuck_candidate_mask(base[[0, 1, 2, 4, 6]]).any())
        self.assertTrue(env._high_tuck_candidate_mask(base[3:4]).item())  # 允许零速准备

    def test_turn_assignment_is_exclusive(self):
        class Generator:
            def _resample_command(self, ids):
                self.is_standing_env[ids] = True
                self.special_mode_id[ids] = -1

            def _assign_special_modes(self, ids):
                self.regular_ids = ids

        generator = load_definition("adaptive_env.py", "AdaptiveVelocityCommand", torch=torch,
                                    SpecialModeUniformVelocityCommand=Generator, BASE=0, TURN=1)()
        generator.device = "cpu"
        generator._env = NS(adaptive_course=self.course, base_review=NS(reserved=self.no.clone()),
                            _tuck_phase=torch.zeros_like(self.ids),
                            episode_length_buf=torch.full_like(self.ids, 125))
        tucking = self.ids[self.course.group == 0][0]
        reserved = self.ids[self.course.group == 0][1]
        generator._env.base_review.reserved[reserved] = True
        generator._env._tuck_phase[tucking] = 1
        generator._mode_names = ("turn_entry", "fast_turn", "tight_turn")
        generator.is_standing_env = self.no.clone()
        generator.is_heading_env = ~self.no
        generator.special_mode_id = torch.zeros_like(self.ids)
        generator.vel_command_b = torch.zeros(1000, 3)
        generator.cfg = NS(special_modes=[NS(iteration_end=300, ranges=NS(
            lin_vel_x=2., lin_vel_y=0., ang_vel_z=1.))] * 3)
        generator._normalize_range_spec = lambda v: v
        generator._sample_range_spec = lambda v, n, device: v
        generator._assign_special_modes(self.ids)
        self.assertTrue((self.course.group[generator.regular_ids] == 0).all())
        self.assertNotIn(tucking, generator.regular_ids)
        self.assertNotIn(reserved, generator.regular_ids)
        turn = self.course.group == 1
        for iteration in (299, 300):
            generator._training_iteration = iteration
            generator._resample_command(self.ids)
            self.assertTrue((generator.special_mode_id[~turn] == -1).all())
            self.assertTrue(((generator.special_mode_id[turn] == 0) == (iteration == 299)).all())
            self.assertFalse(generator.is_standing_env[turn].any())
            self.assertFalse(generator.is_heading_env[turn].any())


class RollingBallTests(unittest.TestCase):
    def setUp(self):
        class Objects:
            data = NS(object_pos_w=torch.zeros(3, 12, 3))

            def write_object_state_to_sim(self, state, env_ids, object_ids=None):
                slots = torch.arange(12) if object_ids is None else object_ids
                self.data.object_pos_w[env_ids[:, None], slots] = state[..., :3]
                self.last_state = state

        terrain = NS(env_origins=torch.zeros(3, 3), terrain_origins=torch.zeros(5, 20, 3),
                     terrain_levels=torch.tensor([4, 0, 2]), cfg=NS(terrain_generator=NS(size=(9., 9.))))
        terrain.terrain_origins[:, -1, 1] = 85.5
        cfg = dict(pitch_m=.30, diameter_m=.017, track_half_width_m=.2237,
                   lane_jitter_m=.012, clearance_m=.55)
        self.pool = rolling["RollingBallPool"](Objects(), cfg, terrain)
        self.pool.reset(torch.arange(3), torch.tensor([True, True, False]))
        self.positions = self.pool.objects.data.object_pos_w

    def test_start_clearance_pitch_and_parking(self):
        pos = self.positions
        torch.testing.assert_close(pos[:2, :, 0].abs().amin(1), torch.tensor([.6, 1.65]))
        self.assertAlmostEqual(torch.pdist(pos[0, :, :2]).min().item(), .30, places=5)
        self.assertTrue((pos[2, :, 1] > 80.).all())
        original = pos[1:].clone()
        self.pool.reset(torch.tensor([0]), torch.tensor([False]))
        self.assertTrue((pos[0, :, 1] > 80.).all())
        torch.testing.assert_close(pos[1:], original)
        self.assertFalse(self.pool.objects.last_state[..., 7:].any())
        self.assertTrue((self.pool.objects.last_state[..., 3] == 1).all())

    def test_recycling_does_not_move_a_ball_near_the_robot(self):
        pool = self.pool
        xy = torch.zeros(3, 2)
        xy[0, 0] = .4
        vx = torch.tensor([1., 0., 0.])
        reached = torch.zeros(3, dtype=torch.bool)
        slot = self.positions[0, :, 0].argmin()
        self.positions[0, slot, 0] = .4
        initial = self.positions.clone()
        pool.advance(xy, vx, reached)
        self.assertEqual(reached.tolist(), [True, False, False])
        torch.testing.assert_close(self.positions, initial)
        self.positions[0, slot, 0] = -1.
        pool.advance(xy, vx, reached)
        self.assertTrue((self.positions[0, :, 0] > 0.).all())
        torch.testing.assert_close(self.positions[1:], initial[1:])
        pool.advance(xy, -vx, reached)
        self.assertTrue((self.positions[0, :, 0] < 0.).any())
