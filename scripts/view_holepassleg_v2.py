#!/usr/bin/env python3
"""One-environment manual USD Drive control, with real passive gas springs.

Edit a leg joint's Drive/angular Target Position (degrees) in Isaac's Property
panel. This viewer forwards that value instead of overwriting it with neutral.
Training continues to use the original explicit IdealPD actuators.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--fixed-base", action="store_true", help="Suspend the chassis for joint inspection.")
parser.add_argument("--self-test", action="store_true", help="Edit a USD target programmatically and verify motion.")
parser.add_argument("--steps", type=int, default=0, help="Exit after this many physics steps; 0 keeps the window open.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from pxr import Usd, UsdPhysics
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import quat_apply
import isaaclab_tasks  # noqa: F401
import agent_tasks  # noqa: F401
from agent_world.assets.holepassleg_v2 import ASSET_DIR, MODEL, NEUTRAL

DRIVE_NAMES = [f"{side}_{joint}" for side in ("left", "right")
               for joint in ("front1_joint", "rear1_joint")]


class ManualDrives:
    """Read USD panel edits and synchronize native PhysX drive targets/gains."""

    def __init__(self, env):
        self.env = env
        self.robot = env.robot
        self.ids, _ = self.robot.find_joints(DRIVE_NAMES, preserve_order=True)
        stage = env.sim.stage
        self.drives = [UsdPhysics.DriveAPI(stage.GetPrimAtPath(
            f"/World/envs/env_0/Robot/joints/{name}"), "angular") for name in DRIVE_NAMES]
        assert all(self.drives), "Manual native drives missing from spawned stage"
        self.previous = None

    def sync(self):
        rows = [tuple(float(attr.Get()) for attr in (
            d.GetTargetPositionAttr(), d.GetTargetVelocityAttr(),
            d.GetStiffnessAttr(), d.GetDampingAttr(), d.GetMaxForceAttr())) for d in self.drives]
        if not all(math.isfinite(x) for row in rows for x in row):
            raise ValueError("Manual drive values must be finite")
        values = torch.tensor(rows, dtype=torch.float32, device=self.env.device)
        self.robot.set_joint_position_target(torch.deg2rad(values[:, 0]).unsqueeze(0), joint_ids=self.ids)
        self.robot.set_joint_velocity_target(torch.deg2rad(values[:, 1]).unsqueeze(0), joint_ids=self.ids)
        if self.previous is None or [r[2:] for r in rows] != [r[2:] for r in self.previous]:
            self.robot.write_joint_stiffness_to_sim(values[:, 2].clamp(min=0).unsqueeze(0), joint_ids=self.ids)
            self.robot.write_joint_damping_to_sim(values[:, 3].clamp(min=0).unsqueeze(0), joint_ids=self.ids)
            self.robot.write_joint_effort_limit_to_sim(values[:, 4].clamp(min=0).unsqueeze(0), joint_ids=self.ids)
            # Keep the implicit actuator's torque estimate in sync too.
            actuator = self.robot.actuators['legs_act']
            for column, name in ((2, 'stiffness'), (3, 'damping'), (4, 'effort_limit')):
                tensor = getattr(actuator, name)
                for row, joint_id in enumerate(self.ids):
                    local = (actuator.joint_indices == joint_id).nonzero().item()
                    tensor[:, local] = values[row, column].clamp(min=0)
        if rows != self.previous:
            print("[ManualDrive] " + "; ".join(
                f"{name}: target={row[0]:.2f} deg, Kp={row[2]:.1f}, Kd={row[3]:.1f}, max={row[4]:.1f} Nm"
                for name, row in zip(DRIVE_NAMES, rows)), flush=True)
            self.previous = rows


def main():
    # Author drives BEFORE PhysX loads the stage. This temporary overlay only
    # affects this viewer; the production USD/training gains remain unchanged.
    with tempfile.TemporaryDirectory(prefix="holepassleg_v2_manual_") as directory:
        path = Path(directory) / "manual.usda"
        stage = Usd.Stage.CreateNew(str(path))
        stage.GetRootLayer().subLayerPaths = [str(ASSET_DIR / "holepassleg_v2.usdc")]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/holepassleg_v2"))
        for name in DRIVE_NAMES:
            drive = UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath(f"/holepassleg_v2/joints/{name}"), "angular")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(60.)
            drive.CreateDampingAttr(2.)
            drive.CreateMaxForceAttr(40.)
            drive.CreateTargetPositionAttr(math.degrees(NEUTRAL[name]))
            drive.CreateTargetVelocityAttr(0.)
        stage.GetRootLayer().Save()

        cfg = parse_env_cfg("Robotics-Dogleg-Holepass-v2", device=args.device, num_envs=1)
        cfg.events = None
        cfg.seed = 20261130
        cfg.use_leg_random_start = False
        cfg.use_joint_vel_random_start = False
        cfg.robot_cfg.spawn.usd_path = str(path)
        cfg.robot_cfg.spawn.articulation_props.fix_root_link = args.fixed_base or args.self_test
        cfg.robot_cfg.init_state.pos = (0., 0., .65 if (args.fixed_base or args.self_test) else .32)
        cfg.robot_cfg.actuators["legs_act"] = ImplicitActuatorCfg(
            joint_names_expr=[".*_front1_joint", ".*_rear1_joint"],
            stiffness=60., damping=2., effort_limit_sim=40., velocity_limit_sim=17., armature=.0158)
        cfg.viewer.eye = (1.8, 1.8, 1.3)
        cfg.viewer.lookat = (0., 0., .3)
        env = gym.make("Robotics-Dogleg-Holepass-v2", cfg=cfg)
        e = env.unwrapped
        robot = e.robot
        env.reset()
        e.spring_force_rand.zero_()
        e.sim.forward(); e.scene.update(1e-5)
        controls = ManualDrives(e)
        for side in ('left','right'):
            joint=e.sim.stage.GetPrimAtPath(f'/World/envs/env_0/Robot/joints/{side}_rear1_joint')
            assert str(joint.GetRelationship('physics:body0').GetTargets()[0]).endswith('/base_link/base_link')
        print("[ManualDrive] Select Robot/joints/left_front1_joint (or rear1/right side). "
              "Edit Drive > Angular > Target Position in degrees. Kp=60, Kd=2, Max Force=40 Nm. "
              "Changing stiffness/damping alone does not change the target angle. Passive gas springs remain active.", flush=True)

        baseline = None
        before_target = None
        max_motion = 0.
        rear_baseline = None
        rear_max_motion = 0.
        max_closure = 0.
        bodies = {name: i for i, name in enumerate(robot.body_names)}
        step = 0
        max_steps = args.steps or (550 if args.self_test else 0)
        while app.is_running() and (max_steps == 0 or step < max_steps):
            if not e.sim.is_playing():
                e.sim.render()
                continue
            if args.self_test and step == 100:
                baseline = robot.data.joint_pos[0, controls.ids[0]].item()
                before_target = controls.drives[0].GetTargetPositionAttr().Get()
                controls.drives[0].GetTargetPositionAttr().Set(before_target + 25.)
                controls.drives[0].GetStiffnessAttr().Set(65.)
                controls.drives[0].GetDampingAttr().Set(2.5)
            if args.self_test and step == 300:
                rear_baseline = robot.data.joint_pos[0,controls.ids[1]].item()
                controls.drives[1].GetTargetPositionAttr().Set(25.)
            controls.sync()
            e._apply_spring()
            e.scene.write_data_to_sim()
            e.sim.step(render=not args.headless)
            e.scene.update(e.physics_dt)
            assert torch.isfinite(robot.data.joint_pos).all()
            if args.self_test and baseline is not None:
                max_motion = max(max_motion, abs(robot.data.joint_pos[0,controls.ids[0]].item()-baseline))
                if rear_baseline is not None:
                    rear_max_motion=max(rear_max_motion,abs(robot.data.joint_pos[0,controls.ids[1]].item()-rear_baseline))
                for c in MODEL['closures']:
                    points=[]
                    for n in (0,1):
                        index=bodies[c[f'body{n}']]
                        local=torch.tensor(c[f'pos{n}'],device=e.device).expand(1,3)
                        points.append(robot.data.body_pos_w[:,index]+quat_apply(robot.data.body_quat_w[:,index],local))
                    max_closure=max(max_closure,float(torch.linalg.vector_norm(points[0]-points[1])))
            step += 1
        if args.self_test:
            limits = robot.root_physx_view.get_dof_stiffnesses()[0,controls.ids].tolist()
            report = dict(edited_joint=DRIVE_NAMES[0],target_before_deg=before_target,
                          target_after_deg=controls.drives[0].GetTargetPositionAttr().Get(),
                          max_motion_deg=math.degrees(max_motion),max_closure_mm=max_closure*1000,
                          rear_hip_motion_deg=math.degrees(rear_max_motion),rear_hip_parent='base_link',
                          native_stiffness=limits,steps=step,device=args.device)
            print("MANUAL_DRIVE_VERIFICATION="+json.dumps(report),flush=True)
            assert max_motion > math.radians(3), "USD target edit did not move the driven joint"
            assert rear_max_motion > math.radians(3), "Second chassis hip drive failed to move"
            assert abs(limits[0]-65.)<1e-4, "USD stiffness edit not forwarded"
            assert max_closure < .005, "Closed chain opened while moving the joint"
            (ASSET_DIR / 'manual_verification.json').write_text(json.dumps(report,indent=2)+'\n')
        env.close()


try:
    main()
finally:
    app.close()
