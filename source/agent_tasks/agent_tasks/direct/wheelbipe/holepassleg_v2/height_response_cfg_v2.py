"""Height-step curriculum owned by v2; heights use the chassis hip reference."""

# Fractions apply to eligible normal/standing command samples, not all envs.
# Draw a fresh absolute height from the stage's range at each step change.
HEIGHT_RESPONSE_CURRICULUM = {
    "enabled": True,
    "min_episode_time": 2.0,
    "normal_commands_only": True,
    "max_abs_lin_vel_x": 1.0,
    "max_abs_ang_vel_z": 1.0,
    "modes": {
        "height_step_small": {
            "rel_envs": 0.10,
            "iteration_start": 1000,
            "iteration_end": -1,
            "height_step": {
                "height_range": (0.26, 0.34),
                "hold_time_range_s": (0.67, 1.0),
            },
        },
        "height_step_fast": {
            "rel_envs": 0.20,
            "iteration_start": 1500,
            "iteration_end": -1,
            "height_step": {
                "height_range": (0.18, 0.42),
                "hold_time_range_s": (0.50, 0.67),
            },
        },
    },
}

HEIGHT_RESPONSE_REWARDS = {
    "height_step_early_tracking": 1.5,
}
