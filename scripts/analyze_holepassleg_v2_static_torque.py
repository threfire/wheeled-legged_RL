#!/usr/bin/env python3
"""Static hip torques from constrained virtual work on the current v2 CAD.

Requires mujoco/numpy/scipy, but does not run a training or simulation process.
Uses exact source-MJCF closure IK and the corrected chassis-mounted hip FK.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, root_scalar
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'source/agent_world/agent_world/assets/usd_files/holepassleg_v2'
LEG = ('hip_thigh', 'hip_upper', 'knee', 'thigh_ternary', 'ternary_coupler', 'upper_rocker',
       'gas_spring_rear_mount', 'gas_spring_slider')
RUNTIME = ('front1_joint', 'rear1_joint', 'front2_joint', 'front3_joint', 'front4_joint', 'rear2_joint',
           'gas_spring_rear_mount', 'gas_spring_slider')


class Mechanism:
    def __init__(self):
        self.doc = json.loads((ASSET / 'model.json').read_text())
        self.table = np.load(ASSET / 'model_data.npz')
        self.model = mujoco.MjModel.from_xml_path(str(ROOT / self.doc['source']))
        self.mass = sum(b['mass'] for b in self.doc['bodies'])

    def coordinates(self, length, angle, side):
        m=self.model;d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        ids=[m.joint(f'{side}_{name}').id for name in LEG]
        slots=m.jnt_qposadr[ids];hip=d.xanchor[ids[0]].copy();wheel=m.joint(side+'_wheel').id
        pairs=[(int(m.eq_obj1id[e]),int(m.eq_obj2id[e])) for e in range(m.neq)
               if m.equality(e).name.startswith(side)]
        si=('left','right').index(side)
        seed=np.array([np.interp(length,self.table['lengths'],self.table['joint_pos'][si,:,j]) for j in range(8)])
        seed[1]-=seed[0]
        def residual(q):
            d.qpos[slots]=q;mujoco.mj_forward(m,d)
            return np.concatenate([(d.site_xpos[a]-d.site_xpos[b])*1000 for a,b in pairs]+
                                  [(d.xanchor[wheel,[0,2]]-hip[[0,2]]-[0,-length])*1000])
        fit=least_squares(residual,seed,max_nfev=100,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        if np.max(np.abs(residual(fit.x)))>1e-5:raise RuntimeError('Exact closure IK failed')
        q=fit.x.copy();q[1]+=q[0];q[:2]-=angle
        return q

    def state(self, x):
        q={}
        for si,side in enumerate(('left','right')):
            qs=self.coordinates(x[2*si],x[2*si+1],side)
            q.update({f'{side}_{name}':value for name,value in zip(RUNTIME,qs)})
        positions={'base_link':np.zeros(3)};rotations={'base_link':np.eye(3)}
        pending=self.doc['joints'].copy()
        while pending:
            remaining=[]
            for j in pending:
                parent,child=j['body0'],j['body1']
                if parent not in positions:remaining.append(j);continue
                axis=np.array(j['axis']);value=q.get(j['name'],0.)
                rotation=np.eye(3) if j['slide'] else Rotation.from_rotvec(axis*value).as_matrix()
                rotations[child]=rotations[parent]@rotation
                offset=np.array(j['pos0'])+(axis*value if j['slide'] else 0.)
                positions[child]=positions[parent]+rotations[parent]@offset-rotations[child]@np.array(j['pos1'])
            if len(remaining)==len(pending):raise RuntimeError('Unresolved joint tree')
            pending=remaining
        com=sum(b['mass']*(positions[b['name']]+rotations[b['name']]@np.array(b['com']))
                for b in self.doc['bodies'])/self.mass
        wheel=np.array([positions[side+'_wheel_link'] for side in ('left','right')])
        active=np.array([q[side+'_'+joint] for side in ('left','right') for joint in RUNTIME[:2]])
        spring=np.array([q[side+'_gas_spring_slider'] for side in ('left','right')])
        # Contact lies at cylinder center in Y, at the wheel bottom in Z.
        contacts=wheel.copy();contacts[:,1]+=[.023,-.023];contacts[:,2]-=.06
        closure=max(np.linalg.norm(positions[c['body0']]+rotations[c['body0']]@np.array(c['pos0'])
                                   -positions[c['body1']]-rotations[c['body1']]@np.array(c['pos1']))
                    for c in self.doc['closures'])
        return dict(q=active,spring=spring,com=com,wheel=wheel,contacts=contacts,closure=closure)

    def derivatives(self,x,epsilon):
        columns=[]
        for i in range(4):
            delta=np.zeros(4);delta[i]=epsilon
            a=self.state(x+delta);b=self.state(x-delta)
            columns.append({k:(a[k]-b[k])/(2*epsilon) for k in ('q','spring','com','wheel')})
        return {k:np.stack([column[k] for column in columns],axis=-1) for k in columns[0]}

    def solve(self,length,angle,epsilon=1e-5):
        x=np.array([length,angle,length,angle]);s=self.state(x);j=self.derivatives(x,epsilon)
        springs=self.doc['spring']
        fraction=np.clip((springs['q_max_m']-s['spring'])/springs['stroke_m'],0,1)
        force=springs['extended_force_N']+(springs['compressed_force_N']-springs['extended_force_N'])*fraction
        g=9.81;weight=self.mass*g
        y=s['contacts'][:,1]
        normal=np.array([weight*(s['com'][1]-y[1])/(y[0]-y[1]),0.])
        normal[1]=weight-normal[0]
        grad_gravity=self.mass*g*j['com'][2]
        spring_generalized=j['spring'].T@force
        contact_generalized=j['wheel'][:,2,:].T@normal
        A=j['q'].T
        tau_spring=np.linalg.solve(A,-spring_generalized)
        tau_gravity_contact=np.linalg.solve(A,grad_gravity-contact_generalized)
        tau=tau_spring+tau_gravity_contact
        bias_effect=np.linalg.solve(A,-j['spring'].T*50)
        error=np.max(np.abs(A@tau+spring_generalized+contact_generalized-grad_gravity))
        # In the exact balanced variant, both contact X values coincide with COM X.
        pitch_residual=weight*(s['com'][0]-s['contacts'][:,0].mean())
        report=dict(leg_length_m=length,leg_angle_deg=float(np.rad2deg(angle)),
            base_height_m=float(length*np.cos(angle)+.06),mass_kg=self.mass,weight_N=weight,
            wheel_normal_forces_N=normal.tolist(),spring_force_N=force.tolist(),
            slider_m=s['spring'].tolist(),hip_angles_deg=np.rad2deg(s['q']).tolist(),
            motor_names=[side+'_'+name for side in ('left','right') for name in RUNTIME[:2]],
            spring_only_holding_torque_Nm=tau_spring.tolist(),
            gravity_and_ground_torque_Nm=tau_gravity_contact.tolist(),
            total_static_holding_torque_Nm=tau.tolist(),
            per_side_force_bias_50N_torque_delta_Nm=bias_effect.tolist(),
            equivalent_spring_extension_force_N=(force*np.array([j['spring'][0,0],j['spring'][1,2]])).tolist(),
            hip_dq_dlength_rad_per_m=[j['q'][:2,0].tolist(),j['q'][2:,2].tolist()],
            slider_dq_dlength=[float(j['spring'][0,0]),float(j['spring'][1,2])],
            geometric_closure_max_mm=s['closure']*1000,
            com_in_base_m=s['com'].tolist(),unbalanced_pitch_moment_Nm=float(pitch_residual),
            virtual_work_residual_N=float(error),finite_difference_epsilon=epsilon)
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leg-length',type=float,default=.13)
    parser.add_argument('--output',type=Path,default=ASSET/'static_torque_130mm.json')
    args=parser.parse_args();mechanism=Mechanism()
    straight=mechanism.solve(args.leg_length,0.)
    def balance(angle):
        state=mechanism.state(np.array([args.leg_length,angle,args.leg_length,angle]))
        return state['com'][0]-state['contacts'][:,0].mean()
    angle=root_scalar(balance,bracket=(-.5,.5),xtol=1e-12).root
    balanced=mechanism.solve(args.leg_length,angle)
    refined=mechanism.solve(args.leg_length,angle,epsilon=2e-6)
    difference=float(np.max(np.abs(np.array(balanced['total_static_holding_torque_Nm'])-
                                   np.array(refined['total_static_holding_torque_Nm']))))
    if difference>1e-3:raise RuntimeError(f'Finite difference convergence failed: {difference}')
    spring=mechanism.doc['spring']
    report=dict(method='Constrained virtual work; exact source closure IK; corrected chassis hip coordinates',
        assumptions=['Quasi-static; nominal CAD masses; gimbal at XML zero; no acceleration or joint friction',
                     'Both drive wheels support all weight, no guide/chassis ground contact',
                     f"{spring['extended_force_N']:g}-{spring['compressed_force_N']:g} N nominal spring curve; zero spring speed and zero random force bias",
                     'Motor torque reported at output joint, not before gearbox'],
        upright_legs=straight,static_balanced_pose=balanced,
        derivative_convergence_max_torque_delta_Nm=difference)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
