#!/usr/bin/env python3
"""Exercise the real gas-slider task, reset FK, forces and ground contacts."""
import argparse
import json
import math
from pathlib import Path

from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reset-samples", type=int, default=50)
parser.add_argument("--steps", type=int, default=250)
parser.add_argument("--hold-window", action="store_true")
parser.add_argument("--training-resets", action="store_true", help="Also verify production reset events and randomized physics.")
parser.add_argument("--physics-hz", type=int, default=None, help="Override physics frequency for this test only.")
parser.add_argument("--policy-hz", type=int, default=None, help="Override policy frequency; must divide physics frequency.")
parser.add_argument("--report", type=Path, default=None, help="Write a separate report instead of verification.json.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, euler_xyz_from_quat
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_tasks
import agent_tasks
from agent_world.assets.holepassleg_v2 import ASSET_DIR, MODEL


def main():
    cfg = parse_env_cfg("Robotics-Dogleg-Holepass-v2", device=args.device, num_envs=1)
    if args.physics_hz is not None or args.policy_hz is not None:
        physics_hz = args.physics_hz or round(1 / cfg.sim.dt)
        policy_hz = args.policy_hz or round(1 / (cfg.sim.dt * cfg.decimation))
        if physics_hz <= 0 or policy_hz <= 0 or physics_hz % policy_hz:
            raise ValueError("Positive physics frequency must be an integer multiple of policy frequency")
        cfg.sim.dt = 1. / physics_hz
        cfg.decimation = physics_hz // policy_hz
        cfg.sim.render_interval = cfg.decimation
        # Read contacts at every physics step, including the final test step.
        cfg.contact_sensor.update_period = cfg.sim.dt
    # Test the full random reset path, with repeatable unrandomized physics.
    if not args.training_resets:
        cfg.events = None
    cfg.seed = 20261130
    cfg.viewer.eye = (1.8, 1.8, 1.2)
    cfg.viewer.lookat = (0., 0., .2)
    env = gym.make("Robotics-Dogleg-Holepass-v2", cfg=cfg)
    e=env.unwrapped;r=e.robot
    assert not cfg.leg_target_limits_relative_to_default
    assert torch.count_nonzero(r.data.default_joint_pos[:,e._legs_act_idx]) == 0
    assert torch.count_nonzero(e._decode_leg_policy_actions(torch.zeros((1,4),device=e.device))) == 0
    wheel = r.actuators["wheel"]
    hips = r.actuators["legs_act"]
    assert math.isclose(wheel.ms, cfg.sim.dt * 1000.)
    assert math.isclose(hips.ms, cfg.sim.dt * 1000.)
    hip_connections = {}
    for side in ('left','right'):
        joint = e.sim.stage.GetPrimAtPath(f'/World/envs/env_0/Robot/joints/{side}_rear1_joint')
        targets = joint.GetRelationship('physics:body0').GetTargets()
        assert len(targets)==1 and str(targets[0]).endswith('/base_link/base_link')
        hip_connections[side] = str(targets[0])
    indices={name:i for i,name in enumerate(r.body_names)}
    closures=MODEL["closures"]

    def closure_errors():
        errors=[]
        for c in closures:
            points=[]
            for n in (0,1):
                b=indices[c[f"body{n}"]]
                p=torch.tensor(c[f"pos{n}"],device=e.device).expand(1,3)
                points.append(r.data.body_link_pos_w[:,b]+quat_apply(r.data.body_link_quat_w[:,b],p))
            errors.append(float(torch.linalg.vector_norm(points[0]-points[1],dim=-1).max()))
        return errors

    def closure_error():
        return max(closure_errors())

    reset_errors=[];reset_q=[];reset_lengths=[];reset_rpy=[];reset_leg_vel=[];reset_wheel_vel=[];reset_gimbal=[]
    for _ in range(args.reset_samples):
        env.reset()
        e.sim.forward();e.scene.update(1e-5)
        for key, actual in hips.plant.items():
            nominal = hips.nominal[key]
            additive = key == "delay_ms"
            default = (0., 0.) if additive else (1., 1.)
            low, high = cfg.hip_plant_ranges.get(key, default) if cfg.events is not None else default
            change = actual - nominal if additive else actual / nominal
            assert torch.all((low - 1e-6 <= change) & (change <= high + 1e-6)), key
        torch.testing.assert_close(r.data.joint_armature[:, hips.joint_indices], hips.plant["inertia"])
        torch.testing.assert_close(hips.taps[..., 0] + hips.frac, hips.plant["delay_ms"] / hips.ms)
        torch.testing.assert_close(hips.ratio, hips.plant["tau"] / hips.ms)
        for key, actual, nominal in (
            ("inertia", wheel.inertia, wheel.nominal_inertia),
            ("coulomb", wheel.loss, wheel.nominal_loss),
            ("viscous", wheel.viscous, wheel.nominal_viscous),
        ):
            low, high = cfg.wheel_plant_ranges[key] if cfg.events is not None else (1., 1.)
            ratio = actual / nominal
            assert torch.all((low - 1e-6 <= ratio) & (ratio <= high + 1e-6)), key
        torch.testing.assert_close(r.data.joint_armature[:, wheel.joint_indices] + wheel.link_inertia,
                                   wheel.inertia, atol=1e-7, rtol=1e-5)
        reset_errors.append(closure_error())
        reset_q.append(r.data.joint_pos[0,e._spring_idx].tolist())
        for side in ('left', 'right'):
            offset = r.data.body_pos_w[:,indices[f'{side}_wheel_link']]-r.data.root_pos_w
            local = quat_apply_inverse(r.data.root_quat_w, offset)
            reset_lengths.append(float(torch.linalg.vector_norm(local[:,[0,2]])))
        rpy = torch.stack(euler_xyz_from_quat(r.data.root_quat_w),dim=-1)
        reset_rpy.append(torch.atan2(torch.sin(rpy),torch.cos(rpy))[0].tolist())
        reset_leg_vel.extend(r.data.joint_vel[0,e._legs_act_idx].tolist())
        reset_wheel_vel.extend(r.data.joint_vel[0,e._wheel_idx].tolist())
        reset_gimbal.extend(e._gimbal_yaw_velocity_target[0].tolist())
    assert min(reset_lengths)>=cfg.leg_length_range[0]-1e-5 and max(reset_lengths)<=cfg.leg_length_range[1]+1e-5
    assert max(abs(v) for v in reset_leg_vel)>.1
    assert max(abs(v) for v in reset_wheel_vel)>5.
    assert min(reset_gimbal)<-.1 and max(reset_gimbal)>.1
    assert not e._is_gimbal_heading_control_enabled()
    if args.training_resets:
        assert max(abs(v[0]) for v in reset_rpy)>.01 and max(abs(v[1]) for v in reset_rpy)>.01
        assert max(abs(v[2]) for v in reset_rpy)>.1
    # Return to a consistent neutral pose with root initially just above wheels.
    cfg.use_leg_random_start=False
    env.reset()
    root=r.data.default_root_state.clone()
    root[:,2]=.32
    r.write_root_state_to_sim(root)
    r.write_joint_state_to_sim(r.data.default_joint_pos, r.data.default_joint_vel)
    e.sim.forward();e.scene.update(1e-5)
    neutral_error=closure_error()
    neutral_leg_vectors = [(r.data.body_pos_w[0, indices[f"{side}_wheel_link"]]-r.data.root_pos_w[0]).tolist()
                           for side in ("left","right")]
    assert all(abs(v[0])<1e-5 and abs(v[2]+.125)<1e-5 for v in neutral_leg_vectors)
    # Verify the actual CAD-derived endpoints in USD, including the auxiliary
    # spring hinge/slider coordinates required to close each leg.
    endpoint_checks = []
    aux_names = [f"{side}_{name}" for side in ("left", "right")
                 for name in ("gas_spring_rear_mount", "gas_spring_slider")]
    aux_ids, _ = r.find_joints(aux_names, preserve_order=True)
    for leg_length in (MODEL['spring']['compressed_leg_length_m'], .11, .125, .25, .34,
                       MODEL['spring']['extended_leg_length_m']):
        for angle in (0., -math.pi/2, math.pi*.75):
            targets = torch.full((1,2),leg_length,device=e.device)
            angles = torch.full((1,2),angle,device=e.device)
            q = e._inverse_kinematics(targets, angles).transpose(-2,-1).reshape(1,12)
            drive_q = e._inverse_kinematics(targets, angles)[:,:,:2]
            assert torch.all(drive_q >= cfg.lower_joint_limit) and torch.all(drive_q <= cfg.upper_joint_limit)
            r.write_joint_state_to_sim(q,torch.zeros_like(q),e.reorder_reset_joint_idx)
            aux = e._gas_reset_aux.reshape(1,4)
            r.write_joint_state_to_sim(aux,torch.zeros_like(aux),aux_ids)
            e.sim.forward();e.scene.update(1e-5)
            error = closure_error()
            expected = torch.tensor([leg_length*math.sin(angle),
                                     -leg_length*math.cos(angle)],device=e.device)
            wheel_errors = []
            for side in ('left','right'):
                relative = r.data.body_pos_w[0,indices[f'{side}_wheel_link']]-r.data.root_pos_w[0]
                wheel_errors.append(float(torch.linalg.vector_norm(relative[[0,2]]-expected)))
            e.spring_force_rand.zero_();e._apply_spring()
            endpoint_checks.append(dict(leg_length_m=leg_length,leg_angle_rad=angle,
                slider_m=r.data.joint_pos[0,e._spring_idx].tolist(),force_N=e.spring_force[0].tolist(),
                closure_mm=error*1000,wheel_target_error_mm=max(wheel_errors)*1000))
            assert error<.0001 and max(wheel_errors)<.0001
    # Hold all coordinates at XML zero to compare USD geometry/axis conventions.
    r.write_joint_state_to_sim(torch.zeros_like(r.data.joint_pos),torch.zeros_like(r.data.joint_vel))
    e.sim.forward();e.scene.update(1e-5)
    zero_error=closure_error()
    derivative=[];eye_distance_zero=[]
    for side in ("left","right"):
        front=indices[f"{side}_gas_spring_front_link"]
        rear=indices[f"{side}_gas_spring_rear_link"]
        c=next(c for c in closures if c["name"]==f"{side}_gas_spring_front_mount_minus")
        cp=next(c for c in closures if c["name"]==f"{side}_gas_spring_front_mount_plus")
        # The eye midpoint is fixed in the front body. Rear body origin is its hinge.
        local=(torch.tensor(c['pos0'],device=e.device)+torch.tensor(cp['pos0'],device=e.device))/2
        def length():
            point=r.data.body_pos_w[:,front]+quat_apply(r.data.body_quat_w[:,front],local.expand(1,3))
            return float(torch.linalg.vector_norm(point-r.data.body_pos_w[:,rear],dim=-1)[0])
        before=length()
        eye_distance_zero.append(before)
        slide_id,_=r.find_joints(f"{side}_gas_spring_slider")
        r.write_joint_state_to_sim(torch.tensor([[.001]],device=e.device),torch.zeros((1,1),device=e.device),slide_id)
        e.sim.forward();e.scene.update(1e-5)
        derivative.append((length()-before)/.001)
        r.write_joint_state_to_sim(torch.zeros((1,1),device=e.device),torch.zeros((1,1),device=e.device),slide_id)
        e.sim.forward();e.scene.update(1e-5)
    # Check force law on both sides independently of randomized episode force bias.
    e.spring_force_rand.zero_()
    forces={}
    lower = MODEL['spring']['q_min_m']; upper = MODEL['spring']['q_max_m']
    middle = (lower+upper)/2
    force_test_q = (lower-.001,lower,0.,middle,upper,upper+.001)
    for mode in ("constant","linear"):
        cfg.spring_settings["mode"]=mode
        forces[mode]={}
        for q in force_test_q:
            r.write_joint_state_to_sim(torch.full((1,2),q,device=e.device),torch.zeros((1,2),device=e.device),e._spring_idx)
            e._apply_spring()
            forces[mode][str(q)]=e.spring_force[0].tolist()
    damping_efforts={}
    cfg.spring_settings["mode"]="constant"
    for velocity in (-.1,0.,.1):
        r.write_joint_state_to_sim(torch.zeros((1,2),device=e.device),torch.full((1,2),velocity,device=e.device),e._spring_idx)
        e._apply_spring(); e.scene.write_data_to_sim()
        damping_efforts[str(velocity)]=r.data.applied_torque[0,e._spring_idx].tolist()
    damping = r.actuators['spring'].damping[0].tolist()
    assert all(399.99 <= value <= 600.01 for value in damping)
    if cfg.events is None:
        assert all(abs(value-500.) < .01 for value in damping)
    seals = e.spring_seal_friction[0].tolist()
    settings = cfg.spring_settings
    assert all(abs(f-settings["seal_friction_N"]) <= settings["seal_friction_half_range_N"] for f in seals)
    for velocity in (-.1, 0., .1):
        for actual, b, seal in zip(damping_efforts[str(velocity)], damping, seals):
            expected = 240. - b*velocity - seal*math.tanh(velocity/settings["seal_velocity_mps"])
            assert abs(actual-expected) < .01
    cfg.spring_settings["mode"]="linear"
    for q,expected_force in ((lower-.001,650.),(lower,650.),(middle,550.),(upper,450.),(upper+.001,450.)):
        assert all(abs(x-expected_force)<.01 for x in forces["linear"][str(q)])
    # 同一条曲线平移，两侧分别取偏置上下界。
    e.spring_force_rand[:] = e.spring_force_rand.new_tensor(settings["random_force"])
    for q,expected in ((upper,[400.,500.]),(middle,[500.,600.]),(lower,[600.,700.])):
        r.write_joint_state_to_sim(torch.full((1,2),q,device=e.device),torch.zeros((1,2),device=e.device),e._spring_idx)
        e._apply_spring()
        torch.testing.assert_close(e.spring_force[0],e.spring_force.new_tensor(expected),atol=.01,rtol=0.)
    e.spring_force_rand.zero_()
    hard_limits = r.root_physx_view.get_dof_limits()[0,e._spring_idx].tolist()
    assert all(abs(low-lower)<1e-6 and abs(high-upper)<1e-6 for low,high in hard_limits)
    env.reset()
    # Hold a 250 mm working stance for the contact/dynamic test. This is a test
    # command only; the production action/observation reference stays XML zero.
    hold_q = r.data.default_joint_pos.clone()
    hold_ik = e._inverse_kinematics(torch.full((1,2),.25,device=e.device),torch.zeros((1,2),device=e.device))
    hold_q[:,e.reorder_reset_joint_idx] = hold_ik.transpose(-2,-1).reshape(1,12)
    hold_q[:,aux_ids] = e._gas_reset_aux.reshape(1,4)
    r.write_root_state_to_sim(root)
    r.write_joint_state_to_sim(hold_q,r.data.default_joint_vel)
    e.sim.forward();e.scene.update(1e-5)
    # Actual physics with a neutral joint hold, not a learned balance controller.
    # Do not reset early if the untrained chassis tips: measure mechanical health.
    max_dynamic_error=0.;contact_peak=torch.zeros(2,device=e.device)
    closure_history=[]
    contact_steps=torch.zeros(2,device=e.device)
    wheel_contact_ids=[e.contact_sensor.body_names.index(f"{s}_wheel_link") for s in ("left","right")]
    q_min=torch.full((2,),float('inf'),device=e.device);q_max=-q_min
    for step in range(args.steps):
        # A constant command is refreshed at the configured policy cadence;
        # PD and passive spring forces still update every physics step.
        if step % cfg.decimation == 0:
            r.set_joint_position_target(hold_q[:,e._legs_act_idx],joint_ids=e._legs_act_idx)
            r.set_joint_velocity_target(torch.zeros((1,2),device=e.device),joint_ids=e._wheel_idx)
        e._apply_spring()
        e.scene.write_data_to_sim()
        e.sim.step(render=not args.headless)
        e.scene.update(e.physics_dt)
        errors=closure_errors()
        closure_history.append(errors)
        max_dynamic_error=max(max_dynamic_error,max(errors))
        force=torch.linalg.vector_norm(e.contact_sensor.data.net_forces_w[0,wheel_contact_ids],dim=-1)
        contact_peak=torch.maximum(contact_peak,force)
        contact_steps+=(force>1).float()
        q=r.data.joint_pos[0,e._spring_idx]
        q_min=torch.minimum(q_min,q);q_max=torch.maximum(q_max,q)
        assert torch.isfinite(r.data.joint_pos).all() and torch.isfinite(r.data.root_state_w).all()
    # Smoke-test environment observations/rewards/actions and automatic resets.
    env.reset();obs=None
    for _ in range(30):
        obs,reward,terminated,truncated,info=env.step(torch.zeros((1,6),device=e.device))
        assert torch.isfinite(reward).all()
        assert all(torch.isfinite(v).all() for v in obs.values())
    history=np.asarray(closure_history)*1000.
    peak_step,peak_joint=np.unravel_index(np.argmax(history),history.shape)
    late=history[min(int(.5/e.physics_dt),len(history)-1):]
    peak_summary=dict(joint=closures[peak_joint]['name'],time_s=(int(peak_step)+1)*e.physics_dt,
                      distance_mm=float(history[peak_step,peak_joint]))
    by_joint={c['name']:dict(max_mm=float(history[:,i].max()),mean_mm=float(history[:,i].mean()),
        p95_mm=float(np.percentile(history[:,i],95)),peak_time_s=(int(history[:,i].argmax())+1)*e.physics_dt,
        after_0_5s_max_mm=float(late[:,i].max()),after_0_5s_mean_mm=float(late[:,i].mean()),
        final_mm=float(history[-1,i])) for i,c in enumerate(closures)}
    leg_mask=[i for i,c in enumerate(closures) if not c['name'].startswith('pitch_')]
    report=dict(task="Robotics-Dogleg-Holepass-v2",body_count=len(r.body_names),joint_count=len(r.joint_names),
        closure_count=len(closures),action_shape=list(env.action_space.shape),obs_shapes={k:list(v.shape) for k,v in obs.items()},
        rear_hip_parent_bodies=hip_connections,action_reference='xml_zero_125mm',
        absolute_command_limits_deg=[math.degrees(cfg.lower_joint_limit),math.degrees(cfg.upper_joint_limit)],
        reset_samples=args.reset_samples,max_reset_closure_mm=max(reset_errors)*1000,
        neutral_closure_mm=neutral_error*1000,xml_zero_closure_mm=zero_error*1000,
        reset_slider_range_m=[min(min(q) for q in reset_q),max(max(q) for q in reset_q)],
        training_reset_events=args.training_resets,reset_leg_length_range_m=[min(reset_lengths),max(reset_lengths)],
        reset_rpy_abs_max_rad=[max(abs(v[i]) for v in reset_rpy) for i in range(3)],
        reset_leg_velocity_range_rad_s=[min(reset_leg_vel),max(reset_leg_vel)],
        reset_wheel_velocity_range_rad_s=[min(reset_wheel_vel),max(reset_wheel_vel)],
        reset_gimbal_yaw_target_range_rad_s=[min(reset_gimbal),max(reset_gimbal)],
        d_eye_distance_d_slider=derivative,eye_center_distance_zero_m=eye_distance_zero,
        neutral_hip_to_wheel_vectors_m=neutral_leg_vectors,forces_N=forces,
        mechanical_endpoint_checks=endpoint_checks,slider_hard_limits_m=hard_limits,
        constant_mode_total_effort_with_damping_N=damping_efforts,
        seal_friction_N=seals,
        physics_steps=args.steps,max_dynamic_closure_mm=max_dynamic_error*1000,
        physics_dt_s=e.physics_dt,physics_hz=1./e.physics_dt,policy_hz=1./e.step_dt,
        decimation=cfg.decimation,dynamic_duration_s=args.steps*e.physics_dt,
        dynamic_command='constant_250mm_hold_no_trained_policy',
        position_iterations=cfg.robot_cfg.spawn.articulation_props.solver_position_iteration_count,
        velocity_iterations=cfg.robot_cfg.spawn.articulation_props.solver_velocity_iteration_count,
        dynamic_closure_peak=peak_summary,dynamic_closure_by_joint=by_joint,
        max_leg_and_spring_closure_mm=float(history[:,leg_mask].max()),
        after_0_5s_max_closure_mm=float(late.max()),
        dynamic_hold_leg_length_m=.25,
        total_mass_kg=float(r.root_physx_view.get_masses().sum()),
        wheel_contact_peak_N=contact_peak.tolist(),wheel_contact_steps=contact_steps.tolist(),
        dynamic_slider_min_m=q_min.tolist(),dynamic_slider_max_m=q_max.tolist())
    report_path = args.report or ASSET_DIR/"verification.json"
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print("HOLEPASSLEG_V2_VERIFICATION="+json.dumps(report),flush=True)
    assert max(reset_errors)<.0001, "Reset closure residual exceeds 0.1 mm"
    assert env.action_space.shape == (1,6) and obs['policy'].shape == (1,35)
    assert all(x>.99 for x in derivative), "Wrong slider axis or eye offset"
    assert (contact_steps>0).all(), "Missing drive-wheel ground contact"
    assert max_dynamic_error<.005, "Dynamic closure residual exceeds 5 mm"
    if args.hold_window and not args.headless:
        env.reset()
        r.write_root_state_to_sim(root)
        r.write_joint_state_to_sim(r.data.default_joint_pos,r.data.default_joint_vel)
        e.sim.forward();e.scene.update(1e-5)
        print("Verification complete. Neutral motor hold continues; close the window to exit.",flush=True)
        while app.is_running():
            r.set_joint_position_target(r.data.default_joint_pos[:,e._legs_act_idx],joint_ids=e._legs_act_idx)
            r.set_joint_velocity_target(torch.zeros((1,2),device=e.device),joint_ids=e._wheel_idx)
            e._apply_spring()
            e.scene.write_data_to_sim()
            e.sim.step(render=True)
            e.scene.update(e.physics_dt)
    env.close()


try: main()
finally: app.close()
