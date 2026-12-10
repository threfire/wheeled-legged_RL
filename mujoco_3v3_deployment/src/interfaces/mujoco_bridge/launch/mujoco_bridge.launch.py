#!/usr/bin/env python3
# Copyright (c) 2025 SCUTRobotLab
#
# Use of this source code is governed by an MIT-style
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Start the WheelBipe MuJoCo ros2_control hardware adapter."""

import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import Command, FindExecutable, LaunchConfiguration
from launch_ros.actions import Node


def _parse_bool(value, name):
    normalized = str(value).strip().lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise RuntimeError(
        f"{name} must be one of true/false, yes/no, on/off, or 1/0; got {value!r}"
    )


def _parse_duration(value):
    try:
        duration = float(value)
    except ValueError as error:
        raise RuntimeError(f"run_duration must be a number; got {value!r}") from error
    if not math.isfinite(duration) or duration < 0.0:
        raise RuntimeError(
            f"run_duration must be finite and greater than or equal to 0; got {value!r}"
        )
    return duration


def launch_setup(context, *args, **kwargs):
    del args, kwargs

    prefix = LaunchConfiguration("prefix").perform(context)
    robot_variant = LaunchConfiguration("robot_variant").perform(context).strip().lower()
    terrain = LaunchConfiguration("terrain").perform(context).strip().lower()
    render = _parse_bool(LaunchConfiguration("render").perform(context), "render")
    classic_viewer = _parse_bool(
        LaunchConfiguration("classic_viewer").perform(context), "classic_viewer"
    )
    run_duration = _parse_duration(LaunchConfiguration("run_duration").perform(context))

    descriptions_share = get_package_share_directory("robot_descriptions")
    if robot_variant == "v14":
        robot_xacro = os.path.join(
            descriptions_share, "wheelbipe_V14", "xacro", "robot_sim.xacro"
        )
        mujoco_model = os.path.join(
            descriptions_share, "wheelbipeV14_2", "mjcf", "scene.xml"
        )
    elif robot_variant == "dogleg":
        robot_xacro = os.path.join(
            descriptions_share, "dogleg", "xacro", "robot_sim.xacro"
        )
        if terrain == "rough":
            mujoco_model = os.path.join(
                descriptions_share, "dogleg", "mjcf", "scene_dogleg_rough.xml"
            )
        elif terrain == "flat":
            mujoco_model = os.path.join(
                descriptions_share, "dogleg", "mjcf", "dogleg_floating.xml"
            )
        else:
            raise RuntimeError(f"terrain must be 'flat' or 'rough'; got {terrain!r}")
    elif robot_variant == "holepassleg_v2":
        if terrain not in ("flat", "map"):
            raise RuntimeError("holepassleg_v2 terrain must be 'flat' or 'map'")
        robot_xacro = os.path.join(
            descriptions_share, robot_variant, "xacro", "robot_sim.xacro"
        )
        model_filename = (
            "holepassleg_v2_map.xml" if terrain == "map" else "holepassleg_v2.xml"
        )
        mujoco_model = os.path.join(
            descriptions_share, robot_variant, "mjcf", model_filename
        )
    elif robot_variant == "xiaochuan":
        if terrain != "flat":
            raise RuntimeError("xiaochuan provides a flat MJCF scene")
        robot_xacro = os.path.join(
            descriptions_share, robot_variant, "xacro", "robot_sim.xacro"
        )
        mujoco_model = os.path.join(
            descriptions_share, robot_variant, "mjcf", f"{robot_variant}.xml"
        )
    else:
        raise RuntimeError(
            f"robot_variant must be 'v14', 'dogleg', 'holepassleg_v2', or 'xiaochuan'; got {robot_variant!r}"
        )
    controller_config = LaunchConfiguration("controller_config").perform(context)

    for required_path in (robot_xacro, mujoco_model, controller_config):
        if not os.path.isfile(required_path):
            raise RuntimeError(f"Required bringup file is missing: {required_path}")

    robot_description = {
        "robot_description": Command([FindExecutable(name="xacro"), " ", robot_xacro])
    }
    model_parameters = {}
    if robot_variant == "xiaochuan":
        model_parameters = {
            "startup_controller": "template_ros2_controller",
            "left_wheel_contact_geom": "left_foot_wheel_cylinder_collision",
            "right_wheel_contact_geom": "right_foot_wheel_cylinder_collision",
        }
    simulation = Node(
        package="mujoco_ros2_control",
        executable="mujoco_ros2_control",
        namespace=prefix,
        output="screen",
        parameters=[
            robot_description,
            controller_config,
            {
                "mujoco_model_path": mujoco_model,
                "use_sim_time": True,
                "publish_imu": True,
                "imu_topic": "imu/data",
                "imu_frame_id": "imu",
                "render": render,
                "classic_viewer": classic_viewer,
                "headless_real_time": True,
                "run_duration": run_duration,
                "gimbal_yaw_follow_enabled": robot_variant == "holepassleg_v2",
                **model_parameters,
                # The terrain preview is used by the Dogleg rough controller.
                # V14/flat scenes remain unchanged because this is false there.
                "publish_terrain_stepup_scan": robot_variant == "dogleg" and terrain == "rough",
            },
        ],
    )
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        namespace=prefix,
        output="both",
        parameters=[
            robot_description,
            {"frame_prefix": f"{prefix}/", "use_sim_time": True},
        ],
    )
    shutdown_on_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=simulation,
            on_exit=[
                EmitEvent(
                    event=Shutdown(
                        reason="MuJoCo exited; stopping the remaining launch processes."
                    )
                )
            ],
        )
    )

    return [simulation, robot_state_publisher, shutdown_on_exit]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "prefix",
                default_value="wheelbipe_V14",
                description="ROS namespace used by the robot and controller manager.",
            ),
            DeclareLaunchArgument(
                "robot_variant",
                default_value="v14",
                description="MuJoCo/URDF resource set: v14 or dogleg.",
            ),
            DeclareLaunchArgument(
                "terrain",
                default_value="flat",
                description="MuJoCo terrain: flat, Dogleg rough, or Holepass-v2 map.",
            ),
            DeclareLaunchArgument(
                "classic_viewer",
                default_value="false",
                description="Use the native MuJoCo viewer with left/right control panels.",
            ),
            DeclareLaunchArgument(
                "controller_config",
                description="Absolute path to the ros2_control controller-manager YAML.",
            ),
            DeclareLaunchArgument(
                "render",
                default_value="true",
                description="Create the interactive MuJoCo viewer.",
            ),
            DeclareLaunchArgument(
                "run_duration",
                default_value="0.0",
                description="Simulation seconds before automatic shutdown; 0 runs indefinitely.",
            ),
            OpaqueFunction(function=launch_setup),
        ]
    )
