#!/usr/bin/env python3
"""Evaluate a saved v2 policy's support posture and verify roller contact rules.

Runs inference only. By default, policy evaluation temporarily restores the
pre-fix contact lists so an old policy can be diagnosed without early resets.
CPU is suitable for a small batch alongside an existing GPU training process.
"""
import argparse
import csv
import faulthandler
import hashlib
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--duration', type=float, default=10.0)
parser.add_argument('--warmup', type=float, default=2.0)
parser.add_argument('--repeats', type=int, default=2)
parser.add_argument('--fixed-only', action='store_true', help='Skip the production-command rollout.')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.repeats < 1 or args.duration <= args.warmup or args.warmup < 0:
    parser.error('Require repeats >= 1 and duration > warmup >= 0')
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
torch.set_num_threads(2)
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa: F401
import agent_tasks  # noqa: F401
from agent_tasks.direct.wheelbipe.holepassleg_v2.ppo_cfg_v2 import HolepassV2PPORunnerCfg


def main():
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenarios = [(h, v) for _ in range(args.repeats) for v in (0.0, 0.7)
                 for h in (0.18, 0.24, 0.30, 0.36, 0.42)]
    cfg = parse_env_cfg('Robotics-Dogleg-Holepass-v2', device=args.device, num_envs=len(scenarios))
    cfg.seed = 42
    env = gym.make('Robotics-Dogleg-Holepass-v2', cfg=cfg)
    e = env.unwrapped
    wrapped = RslRlVecEnvWrapper(env)
    runner_cfg = HolepassV2PPORunnerCfg()
    runner_cfg.device = args.device
    runner = OnPolicyRunner(wrapped, runner_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(checkpoint), load_optimizer=False, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    roller_names = list(cfg.chassis_roller_body_names)
    sensor_names = e.contact_sensor.body_names
    roller_sensor = [sensor_names.index(n) for n in roller_names]
    roller_bodies = [e.robot.body_names.index(n) for n in roller_names]
    wheel_sensor = [sensor_names.index(f'{s}_wheel_link') for s in ('left', 'right')]
    new_bad = e._undesired_contact_link_idx.copy()
    new_reset = e._reset_contact_link_idx.copy()
    old_bad = [i for i in new_bad if i not in roller_sensor]
    old_reset = [i for i in new_reset if i not in roller_sensor]
    assert len(roller_sensor) == 8
    assert set(roller_sensor).issubset(new_bad) and set(roller_sensor).issubset(new_reset)
    report = {
        'checkpoint': str(checkpoint), 'checkpoint_iteration': int(runner.current_learning_iteration),
        'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'device': args.device, 'num_envs': e.num_envs, 'physics_hz': 1 / e.physics_dt,
        'policy_hz': 1 / e.step_dt, 'domain_randomization': 'production events retained; seed 42',
        'roller_names': roller_names, 'new_penalty_sensor_names': [sensor_names[i] for i in new_bad],
        'new_reset_sensor_names': [sensor_names[i] for i in new_reset],
        'evaluation_contact_rules': 'pre-fix lists, to inspect the saved policy without new resets',
        'warmup_s': args.warmup, 'duration_s': args.duration, 'rollouts': {},
    }
    desired_h = torch.tensor([h for h, _ in scenarios], device=e.device)
    desired_v = torch.tensor([v for _, v in scenarios], device=e.device)
    original_update = e._on_command_updated
    original_obs = e._get_observations

    def force_commands():
        e.command_generator.vel_command_b[:, 0] = desired_v
        e.command_generator.vel_command_b[:, 1:] = 0
        e.command[:, 0] = desired_v
        e.command[:, 1:] = 0
        e.height_cmd[:] = desired_h

    def fixed_update():
        original_update()
        force_commands()

    def fixed_obs():
        force_commands()
        return original_obs()

    def rollout(name, fixed, stochastic):
        print(f'{name}: resetting', flush=True)
        e._undesired_contact_link_idx = old_bad
        e._reset_contact_link_idx = old_reset
        e._on_command_updated = fixed_update if fixed else original_update
        e._get_observations = fixed_obs if fixed else original_obs
        obs, _ = wrapped.reset()
        print(f'{name}: reset complete', flush=True)
        if fixed:
            force_commands()
            obs = wrapped.get_observations()
        samples = []
        steps = round(args.duration / e.step_dt)
        warmup = round(args.warmup / e.step_dt)
        resets = torch.zeros(e.num_envs, dtype=torch.long, device=e.device)
        # Match stochastic training actions in the production-command rollout;
        # fixed targets use deterministic inference, as in policy deployment.
        act = runner.alg.policy.act if stochastic else policy
        with torch.inference_mode():
            for step in range(steps):
                actions = act(obs)
                obs, _, dones, _ = wrapped.step(actions)
                resets += dones.long()
                if step < warmup:
                    continue
                forces = e.contact_sensor.data.net_forces_w
                roller_fz = forces[:, roller_sensor, 2].clamp_min(0)
                wheel_fz = forces[:, wheel_sensor, 2].clamp_min(0)
                all_fz = forces[:, :, 2].clamp_min(0).sum(-1)
                roller_support = roller_fz.sum(-1)
                _, wheel_pos, _, _, _ = e._get_root_quat_inv_and_wheel_pos_b()
                lengths = torch.linalg.vector_norm(wheel_pos, dim=-1)
                height = e._get_observed_height()
                target = e._get_height_reward_target_height()
                torque = e.robot.data.applied_torque[:, e._legs_act_idx]
                q_error = (e.leg_actions - e.robot.data.joint_pos[:, e._legs_act_idx]).abs()
                row = torch.stack((height, target, lengths.mean(-1), roller_support,
                    wheel_fz.sum(-1), all_fz, (roller_fz > 1).any(-1).float(),
                    (roller_fz > 3).any(-1).float(),
                    roller_support / all_fz.clamp_min(1),
                    e.robot.data.root_lin_vel_b[:, 0], torque.abs().max(-1).values,
                    q_error.mean(-1), e.robot.data.body_pos_w[:, roller_bodies, 2].min(-1).values,
                    e.command[:, 0], e.command[:, 2],
                    (e._last_reward_terms['undesired_contact'] < 0).float()), dim=-1)
                samples.append(row.cpu().numpy())
                if (step + 1) % 100 == 0:
                    print(f'{name}: {step + 1}/{steps} control steps', flush=True)
        a = np.stack(samples)
        rows = []
        columns = ['height_m', 'target_height_m', 'leg_length_m', 'roller_upward_force_N',
                   'wheel_upward_force_N', 'all_upward_force_N', 'roller_contact_1N',
                   'roller_contact_3N', 'roller_support_fraction', 'vx_mps',
                   'max_leg_torque_Nm', 'mean_joint_target_error_rad', 'min_roller_center_z_m',
                   'command_vx', 'command_wz', 'old_undesired_contact_penalty_active']
        for i, (height, speed) in enumerate(scenarios):
            row = {'env': i, 'requested_height_m': height if fixed else None,
                   'requested_vx_mps': speed if fixed else None,
                   'resets': int(resets[i].item())}
            row.update({key: float(a[:, i, j].mean()) for j, key in enumerate(columns)})
            row['height_rms_error_m'] = float(np.sqrt(np.mean((a[:, i, 0] - a[:, i, 1]) ** 2)))
            rows.append(row)
        with (output / f'{name}.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(output / f'{name}_samples.npz', samples=a, columns=columns)
        result = {'fixed_commands': fixed, 'stochastic_actions': stochastic, 'per_environment': rows,
                  'overall': {key: float(a[:, :, j].mean()) for j, key in enumerate(columns)}}
        report['rollouts'][name] = result
        (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(name + '=' + json.dumps(result['overall']), flush=True)

    rollout('fixed_height_deterministic', fixed=True, stochastic=False)
    if not args.fixed_only:
        rollout('production_commands_stochastic', fixed=False, stochastic=True)

    # Test each roller independently with injected measured contact forces.
    # No policy update or physical geometry change: exercise the real reward
    # and termination paths with all other contact forces zeroed.
    e._on_command_updated = original_update
    e._get_observations = original_obs
    e._undesired_contact_link_idx = new_bad
    e._reset_contact_link_idx = new_reset
    print('Contact verification: resetting', flush=True)
    wrapped.reset()
    print('Contact verification: reset complete', flush=True)
    root = e.robot.data.root_state_w.clone()
    root[:, 3:7] = torch.tensor([1., 0., 0., 0.], device=e.device)
    root[:, 7:] = 0
    e.robot.write_root_state_to_sim(root)
    e.sim.forward()
    e.scene.update(1e-5)
    e._terminate_on_obs_outlier = False
    net = e.contact_sensor.data.net_forces_w
    history = e.contact_sensor.data.net_forces_w_history
    net.zero_()
    history.zero_()
    for i, contact_id in enumerate(roller_sensor):
        net[i, contact_id, 2] = 4.0
        history[i, :, contact_id, 2] = 4.0
    expected = torch.zeros(e.num_envs, dtype=torch.bool, device=e.device)
    expected[:8] = True
    e._get_rewards()
    penalty = e._last_reward_terms['undesired_contact'].clone()
    assert torch.equal(penalty < 0, expected), penalty
    e._clear_termination_duration_buffers(e.robot._ALL_INDICES)
    for step in range(cfg.termination_duration_steps):
        terminated, _ = e._get_dones()
        if step < cfg.termination_duration_steps - 1:
            assert not terminated.any(), (step, terminated)
    assert torch.equal(terminated, expected), terminated
    e._undesired_contact_link_idx = old_bad
    e._reset_contact_link_idx = old_reset
    e._clear_termination_duration_buffers(e.robot._ALL_INDICES)
    e._get_rewards()
    assert not (e._last_reward_terms['undesired_contact'] < 0).any()
    for _ in range(cfg.termination_duration_steps):
        terminated, _ = e._get_dones()
    assert not terminated.any(), terminated
    report['contact_rule_verification'] = {
        'each_of_eight_rollers_tested_in_isolation': True,
        'test_force_N': 4.0, 'penalty_force_threshold_N': cfg.undesired_contact_force_threshold,
        'penalty_per_control_step': penalty[:8].tolist(),
        'termination_force_threshold_N': 1.0,
        'termination_persistence_steps': cfg.termination_duration_steps,
        'termination_persistence_s': cfg.termination_duration_steps * e.step_dt,
        'unrelated_environments_penalized_or_terminated': False,
        'same_roller_forces_ignored_by_legacy_lists': True,
        'test_method': 'inject sensor forces, invoke actual reward and done methods; no solver step',
    }
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('ROLLER_CONTACT_VERIFIED=' + json.dumps(report['contact_rule_verification']), flush=True)
    env.close()


try:
    faulthandler.dump_traceback_later(60, repeat=True)
    # Keep resets in inference mode too: rollout caches contain inference
    # tensors that the environment updates in-place during subsequent resets.
    with torch.inference_mode():
        main()
except BaseException:
    traceback.print_exc()
    raise
finally:
    faulthandler.cancel_dump_traceback_later()
    app.close()
