"""Reward configuration owned by the Holepass-leg v2 task.

The values in this file are a snapshot of the V14 flat reward configuration
used when v2 was created.  Keeping the snapshot here is intentional: changing
the V14 task later must not silently change a v2 experiment.  The calculation functions are copied into rewards_v2.py; the keys below
select and weight those functions.
"""

from collections import OrderedDict


# V14 flat reward weights, copied without changing their values or order.
HOLEPASS_V2_REWARD_WEIGHTS = OrderedDict(
    termination=-200.0,
    leg_joint_acc=-5e-7,
    leg_joint_vel=-5.0e-3,
    leg_joint_pair_pos_diff=-0.0,
    joint_torque=-1e-4,
    wheel_acc=-1e-8,
    wheel_vel=-1e-5,
    wheel_power=-1e-4,
    wheel_air_spin=0.0,
    lin_vel_z=-0.5,
    ang_vel_xy=-0.05,
    action_smoothness_leg=-0.05,
    action_rate=-0.01,
    action_smoothness_wheel=-0.01,
    flat_orientation_y=-0.0,
    flat_orientation_y_v=-2.0,
    flat_orientation_y_exp=1.0,
    flat_orientation_x=-0.0,
    flat_orientation_x_v=-2.0,
    flat_orientation_x_exp=1.0,
    track_lin_vel_xy=1.0,
    track_lin_vel_xy_tight=0.0,
    track_lin_vel_xy_square=-1.0,
    track_ang_vel_z=1.0,
    track_ang_vel_z_square=-1.0,
    stand_still_lin_vel=-1.0,
    stand_still=-0.0,
    track_height_exp=0.0,
    track_height_exp_soft=0.0,
    track_height_exp_tight=1.0,
    track_height_square=-1.0,
    track_height_exp_both_wheels_contact=0.0,
    no_fork=-1.0,
    no_fork_square=-1.0,
    no_fork_exp=-0.0,
    no_fork_z_exp=-0.0,
    undesired_contact=-2.0,
)


# Complete reward-shape parameter snapshot from the active locomotion bases,
# including V14 overrides. Edit sigmas, tolerances and reward gates here for v2.
HOLEPASS_V2_REWARD_PARAMS = {
    'lin_vel_err_constraint': 1.0,
    'lin_vel_xy_sigma': 0.5,
    'lin_vel_xy_soft_sigma': 1.5,
    'lin_vel_xy_tight_sigma': 0.1,
    'lin_vel_xy_torlarance_gap': 0.5,
    'lin_vel_xy_square_sigma': 0.25,
    'high_speed_pen_sigma': 1.0,
    'ang_vel_err_constraint': 0.8,
    'ang_vel_z_sigma': 0.25,
    'amg_vel_z_soft_sigma': 1.0,
    'ang_vel_z_torlarance_gap': 1.0,
    'ang_vel_z_square_sigma': 0.5,
    'high_angVel_pen_sigma': 1.0,
    'height_err_constraint': 0.15,
    'height_sigma': 0.025,
    'height_soft_sigma': 0.1,
    'height_tight_sigma': 0.001,
    'height_square_sigma': 10.0,
    'height_l1_sigma': 2.0,
    'height_tanh_sigma': 0.02,
    'height_torlarance_gap': 0.02,
    'base_height_bound': 0.2,
    'pen_base_too_low_sigma': 5.0,
    'wheel_motor_z_axis_align_ref_y_offset': 0.20855,
    'wheel_motor_z_axis_align_tolerance': 0.0,
    'wheel_motor_z_axis_align_sigma': 0.01,
    'wheel_motor_z_axis_align_tight_sigma': 0.001,
    'lin_vel_z_sigma': 0.25,
    'orientation_x_bias': 2.0,
    'orientation_x_sigma': 3.0,
    'orientation_x_A': 2.0,
    'orientation_y_bias': 2.0,
    'orientation_y_sigma': 3.0,
    'orientation_y_A': 2.0,
    'orientation_x_square_sigma': 4.0,
    'orientation_y_square_sigma': 2.0,
    'orientation_y_exp_sigma': 0.02,
    'orientation_x_exp_sigma': 0.01,
    'flat_pitch_l1_sigma': 1.0,
    'flat_roll_l1_sigma': 1.0,
    'flat_pitch_tanh_sigma': 0.1,
    'flat_roll_tanh_sigma': 0.05,
    'foot_bound_square_sigma': 2.0,
    'foot_bound_exp_pen_sigma': 0.2,
    'foot_bound_exp_sigma': 0.02,
    'foot_bound_ssquare_sigma': 8.0,
    'no_fork_square_sigma': 5.0,
    'no_fork_exp_sigma': 0.0001,
    'no_fork_z_square_sigma': 2.0,
    'no_fork_z_exp_sigma': 0.0001,
    'l_leg_ang_exp_sigma': 0.1,
    'r_leg_ang_exp_sigma': 0.1,
    'vel_upright_gate_enabled': False,
    'vel_upright_gate_sigma': 0.1,
    'vel_height_gate_enabled': False,
    'vel_height_gate_tracker_sigma': 0.02,
    'height_upright_gate_enabled': False,
    'height_upright_gate_sigma': 0.1,
    'stand_still_deadzone_enabled': True,
    'stand_still_deadzone_threshold': 0.1,
    'foot_bound_dist': 0.12,
    'undesired_contact_force_threshold': 3.0,
    'desired_contact_force_threshold': 5.0,
    'vel_orientation_y_gate_enabled': False,
    'vel_orientation_y_gate_full_deg': 5.0,
    'vel_orientation_y_gate_zero_deg': 20.0,
    'vel_height_gate_mode': 'linear_band',
    'vel_height_gate_full_error': 0.05,
    'vel_height_gate_zero_error': 0.1,
}


def apply_holepass_v2_rewards(cfg) -> None:
    """Install the v2-owned reward snapshot on an environment config."""

    # Copy both containers so an experiment cannot mutate this module-level
    # snapshot through Isaac Lab's config object.
    cfg.rewards = OrderedDict(HOLEPASS_V2_REWARD_WEIGHTS)
    for name, value in HOLEPASS_V2_REWARD_PARAMS.items():
        setattr(cfg, name, value)

