// Copyright (c) 2025 Sangtaek Lee
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "mujoco_ros2_control/mujoco_ros2_control.hpp"

#include <algorithm>
#include <cmath>

#include "hardware_interface/component_parser.hpp"
#include "hardware_interface/resource_manager.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/version.h"
#include "lifecycle_msgs/msg/state.hpp"

namespace mujoco_ros2_control {
namespace {
constexpr const char* kBootstrapRobotDescription =
    "<robot name=\"mujoco_ros2_control\">"
    "<link name=\"mujoco_control_bootstrap_link\"/>"
    "<ros2_control name=\"MujocoControlBootstrap\" type=\"system\">"
    "<hardware><plugin>mock_components/GenericSystem</plugin></hardware>"
    "</ros2_control>"
    "</robot>";
}  // namespace

MujocoRos2Control::MujocoRos2Control(rclcpp::Node::SharedPtr& node, mjModel* mujoco_model,
                                     mjData* mujoco_data)
    : node_(node),
      mj_model_(mujoco_model),
      mj_data_(mujoco_data),
      logger_(rclcpp::get_logger(node_->get_name() + std::string(".mujoco_ros2_control"))),
      control_period_(rclcpp::Duration(1, 0)),
      last_update_sim_time_ros_(0, 0, RCL_ROS_TIME) {}

MujocoRos2Control::~MujocoRos2Control() {
  stop_cm_thread_.store(true);
  if (cm_executor_) {
    cm_executor_->cancel();
  }

  if (cm_thread_.joinable()) {
    cm_thread_.join();
  }

  if (cm_executor_ && controller_manager_) {
    try {
      cm_executor_->remove_node(controller_manager_);
    } catch (const std::exception&) {
      // The controller manager can already be detached during ROS shutdown.
    }
  }
}

std::string MujocoRos2Control::get_robot_description() {
  // Getting robot description from parameter first. If not set trying from topic
  std::string robot_description;

  auto node = std::make_shared<rclcpp::Node>(
      "robot_description_node",
      rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  if (node->has_parameter("robot_description")) {
    robot_description = node->get_parameter("robot_description").as_string();
    return robot_description;
  }

  RCLCPP_WARN(
      logger_,
      "Failed to get robot_description from parameter. Will listen on the ~/robot_description "
      "topic...");

  auto robot_description_sub = node->create_subscription<std_msgs::msg::String>(
      "robot_description", rclcpp::QoS(1).transient_local(),
      [&](const std_msgs::msg::String::SharedPtr msg) {
        if (!msg->data.empty() && robot_description.empty()) robot_description = msg->data;
      });

  while (robot_description.empty() && rclcpp::ok()) {
    rclcpp::spin_some(node);
    RCLCPP_INFO(node->get_logger(), "Waiting for robot description message");
    rclcpp::sleep_for(std::chrono::milliseconds(500));
  }

  return robot_description;
}

bool MujocoRos2Control::init() {
  initialized_ = false;
  clock_publisher_ = node_->create_publisher<rosgraph_msgs::msg::Clock>("/clock", 10);

  std::string urdf_string = this->get_robot_description();
  if (urdf_string.empty()) {
    RCLCPP_ERROR(logger_, "robot_description is empty; cannot initialize ros2_control");
    return false;
  }

  // setup actuators and mechanism control node.
  std::vector<hardware_interface::HardwareInfo> control_hardware_info;
  try {
    control_hardware_info = hardware_interface::parse_control_resources_from_urdf(urdf_string);
  } catch (const std::runtime_error& ex) {
    RCLCPP_ERROR_STREAM(logger_, "Error parsing URDF : " << ex.what());
    return false;
  }
  if (control_hardware_info.empty()) {
    RCLCPP_ERROR(logger_, "robot_description contains no ros2_control hardware components");
    return false;
  }

  try {
    robot_hw_sim_loader_.reset(new pluginlib::ClassLoader<MujocoSystemInterface>(
        "mujoco_ros2_control", "mujoco_ros2_control::MujocoSystemInterface"));
  } catch (pluginlib::LibraryLoadException& ex) {
    RCLCPP_ERROR_STREAM(logger_, "Failed to create hardware interface loader:  " << ex.what());
    return false;
  }

  cm_executor_ = std::make_shared<rclcpp::executors::MultiThreadedExecutor>();
#if HARDWARE_INTERFACE_VERSION_MAJOR >= 4
  hardware_interface::ResourceManagerParams rm_params;
  rm_params.robot_description = kBootstrapRobotDescription;
  rm_params.clock = node_->get_clock();
  rm_params.logger = logger_;
  rm_params.node_namespace = node_->get_namespace();
  rm_params.executor = cm_executor_;
  auto resource_manager = std::make_unique<hardware_interface::ResourceManager>(rm_params, true);
#else
  auto resource_manager =
      std::make_unique<hardware_interface::ResourceManager>(kBootstrapRobotDescription, true);
#endif

  for (const auto& hardware : control_hardware_info) {
#if HARDWARE_INTERFACE_VERSION_MAJOR >= 4
    std::string robot_hw_sim_type_str_ = hardware.hardware_plugin_name;
#else
    std::string robot_hw_sim_type_str_ = hardware.hardware_class_type;
#endif
    std::unique_ptr<MujocoSystemInterface> mujoco_system;
    try {
      mujoco_system = std::unique_ptr<MujocoSystemInterface>(
          robot_hw_sim_loader_->createUnmanagedInstance(robot_hw_sim_type_str_));
    } catch (pluginlib::PluginlibException& ex) {
      RCLCPP_ERROR_STREAM(logger_, "The plugin failed to load. Error: " << ex.what());
      return false;
    }

    urdf::Model urdf_model;
    if (!urdf_model.initString(urdf_string)) {
      RCLCPP_ERROR(logger_, "Failed to parse robot_description as a URDF model");
      return false;
    }
    if (!mujoco_system->init_sim(mj_model_, mj_data_, urdf_model, hardware)) {
      RCLCPP_FATAL(logger_, "Could not initialize robot simulation interface");
      return false;
    }

    resource_manager->import_component(std::move(mujoco_system), hardware);

    rclcpp_lifecycle::State state(lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE,
                                  hardware_interface::lifecycle_state_names::ACTIVE);
    resource_manager->set_component_state(hardware.name, state);
  }

  // Create the controller manager
  RCLCPP_INFO(logger_, "Loading controller_manager");
  auto cm_options = controller_manager::get_cm_node_options();
  // ResourceManager already owns the parsed description, so isolate the
  // controller manager's compatibility subscription from the public topic.
  cm_options.arguments(
      {"--ros-args", "-r", "robot_description:=mujoco_control_robot_description_internal"});
  controller_manager_ = std::make_shared<controller_manager::ControllerManager>(
      std::move(resource_manager), cm_executor_, "controller_manager", node_->get_namespace(),
      cm_options);
  cm_executor_->add_node(controller_manager_);

  if (!controller_manager_->has_parameter("update_rate")) {
    RCLCPP_ERROR_STREAM(logger_, "controller manager doesn't have an update_rate parameter");
    return false;
  }

  auto update_rate = controller_manager_->get_parameter("update_rate").as_int();
  if (update_rate <= 0) {
    RCLCPP_ERROR_STREAM(logger_,
                        "controller manager update_rate must be positive, got " << update_rate);
    return false;
  }
  control_period_ = rclcpp::Duration(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / static_cast<double>(update_rate))));

  // Force setting of use_sime_time parameter
  controller_manager_->set_parameter(
      rclcpp::Parameter("use_sim_time", rclcpp::ParameterValue(true)));

  stop_cm_thread_.store(false);
  auto spin = [this]() {
    while (rclcpp::ok() && !stop_cm_thread_.load()) {
      cm_executor_->spin_once();
    }
  };
  cm_thread_ = std::thread(spin);

  // 与 launch / controllers yaml 叠加以免 ParameterAlreadyDeclaredException
  if (!node_->has_parameter("publish_imu")) {
    node_->declare_parameter<bool>("publish_imu", true);
  }
  if (!node_->has_parameter("imu_topic")) {
    node_->declare_parameter<std::string>("imu_topic", "imu");
  }
  if (!node_->has_parameter("imu_frame_id")) {
    node_->declare_parameter<std::string>("imu_frame_id", "imu");
  }
  publish_imu_ = node_->get_parameter("publish_imu").as_bool();
  imu_frame_id_ = node_->get_parameter("imu_frame_id").as_string();
  const std::string imu_topic = node_->get_parameter("imu_topic").as_string();
  // 与 MJCF 中 <framequat name="imu"/>、<gyro name="gyro"/>、<accelerometer name="accelerometer"/>
  // 一致
  const int iq = mj_name2id(mj_model_, mjOBJ_SENSOR, "imu");
  const int ig = mj_name2id(mj_model_, mjOBJ_SENSOR, "gyro");
  const int ia = mj_name2id(mj_model_, mjOBJ_SENSOR, "accelerometer");
  if (publish_imu_) {
    if (iq < 0 || ig < 0 || ia < 0) {
      RCLCPP_WARN(logger_,
                  "publish_imu enabled but MJCF sensors imu/gyro/accelerometer not all found "
                  "(quat=%d gyro=%d accel=%d). IMU topic will not be published.",
                  iq, ig, ia);
      publish_imu_ = false;
    } else {
      imu_quat_sensor_adr_ = mj_model_->sensor_adr[iq];
      gyro_sensor_adr_ = mj_model_->sensor_adr[ig];
      accel_sensor_adr_ = mj_model_->sensor_adr[ia];
      imu_publisher_ =
          node_->create_publisher<sensor_msgs::msg::Imu>(imu_topic, rclcpp::SensorDataQoS());
      RCLCPP_INFO(logger_, "Publishing sensor_msgs/Imu on '%s' (frame_id=%s)", imu_topic.c_str(),
                  imu_frame_id_.c_str());
    }
  }

  if (!node_->has_parameter("publish_base_state")) {
    node_->declare_parameter<bool>("publish_base_state", true);
  }
  if (!node_->has_parameter("base_state_topic")) {
    node_->declare_parameter<std::string>("base_state_topic", "mujoco_base_state");
  }
  if (!node_->has_parameter("body_linear_velocity_topic")) {
    node_->declare_parameter<std::string>("body_linear_velocity_topic",
                                          "mujoco_body_linear_velocity");
  }
  if (!node_->has_parameter("body_angular_velocity_topic")) {
    node_->declare_parameter<std::string>("body_angular_velocity_topic",
                                          "mujoco_body_angular_velocity");
  }
  publish_base_state_ = node_->get_parameter("publish_base_state").as_bool();
  if (publish_base_state_) {
    base_body_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "base_link");
    if (base_body_id_ < 0) {
      RCLCPP_WARN(logger_, "publish_base_state enabled but MuJoCo body 'base_link' was not found.");
      publish_base_state_ = false;
    } else {
      const std::string base_state_topic = node_->get_parameter("base_state_topic").as_string();
      base_state_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
          base_state_topic, rclcpp::SensorDataQoS());
      RCLCPP_INFO(logger_,
                  "Publishing [base_z, base_vz, wheel_center_z, wheel_bottom_z] on '%s'",
                  base_state_topic.c_str());
      base_velocity_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
          "mujoco_base_velocity", rclcpp::SensorDataQoS());
      body_linear_velocity_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
          node_->get_parameter("body_linear_velocity_topic").as_string(),
          rclcpp::SensorDataQoS());
      body_angular_velocity_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
          node_->get_parameter("body_angular_velocity_topic").as_string(),
          rclcpp::SensorDataQoS());
      RCLCPP_INFO(
          logger_,
          "Publishing independent body-frame velocity observations on '%s' and '%s'",
          node_->get_parameter("body_linear_velocity_topic").as_string().c_str(),
          node_->get_parameter("body_angular_velocity_topic").as_string().c_str());
      gimbal_joint_ids_ = {{mj_name2id(mj_model_, mjOBJ_JOINT, "yaw_joint"),
                            mj_name2id(mj_model_, mjOBJ_JOINT, "pitch_joint")}};
      if (gimbal_joint_ids_[0] >= 0 && gimbal_joint_ids_[1] >= 0) {
        gimbal_state_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
            "mujoco_gimbal_state", rclcpp::SensorDataQoS());
      }
    }
  }

  if (!node_->has_parameter("publish_wheel_contact_force")) {
    node_->declare_parameter<bool>("publish_wheel_contact_force", true);
  }
  if (!node_->has_parameter("wheel_contact_force_topic")) {
    node_->declare_parameter<std::string>("wheel_contact_force_topic",
                                          "wheel_ground_contact_force");
  }
  if (!node_->has_parameter("left_wheel_contact_geom")) {
    node_->declare_parameter<std::string>("left_wheel_contact_geom", "left_wheel_link_collision");
  }
  if (!node_->has_parameter("right_wheel_contact_geom")) {
    node_->declare_parameter<std::string>("right_wheel_contact_geom", "right_wheel_link_collision");
  }
  publish_wheel_contact_force_ = node_->get_parameter("publish_wheel_contact_force").as_bool();
  if (publish_wheel_contact_force_) {
    const std::array<std::string, 2> wheel_geom_names{
        {node_->get_parameter("left_wheel_contact_geom").as_string(),
         node_->get_parameter("right_wheel_contact_geom").as_string()}};
    for (size_t i = 0; i < wheel_geom_names.size(); ++i) {
      wheel_geom_ids_[i] = mj_name2id(mj_model_, mjOBJ_GEOM, wheel_geom_names[i].c_str());
    }
    if (wheel_geom_ids_[0] < 0 || wheel_geom_ids_[1] < 0) {
      RCLCPP_WARN(logger_,
                  "Wheel contact force publishing enabled but wheel collision geoms were not found "
                  "(left='%s' id=%d, right='%s' id=%d). Topic will not be published.",
                  wheel_geom_names[0].c_str(), wheel_geom_ids_[0], wheel_geom_names[1].c_str(),
                  wheel_geom_ids_[1]);
      publish_wheel_contact_force_ = false;
    } else {
      const std::string topic = node_->get_parameter("wheel_contact_force_topic").as_string();
      wheel_contact_force_publisher_ =
          node_->create_publisher<std_msgs::msg::Float64MultiArray>(topic, rclcpp::SensorDataQoS());
      RCLCPP_INFO(logger_,
                  "Publishing wheel-ground contact force magnitudes [left, right] in N on '%s'",
                  topic.c_str());
    }
  }

  if (!node_->has_parameter("publish_terrain_stepup_scan")) {
    node_->declare_parameter<bool>("publish_terrain_stepup_scan", false);
  }
  publish_terrain_stepup_scan_ = node_->get_parameter("publish_terrain_stepup_scan").as_bool();
  if (publish_terrain_stepup_scan_) {
    const std::array<std::string, 2> wheel_geom_names{
        {"left_wheel_link_collision", "right_wheel_link_collision"}};
    for (size_t i = 0; i < wheel_geom_names.size(); ++i) {
      const int geom_id = mj_name2id(mj_model_, mjOBJ_GEOM, wheel_geom_names[i].c_str());
      if (geom_id >= 0) {
        terrain_wheel_body_ids_[i] = mj_model_->geom_bodyid[geom_id];
      }
    }
    terrain_body_exclude_id_ = mj_name2id(mj_model_, mjOBJ_BODY, "base_link");
    if (terrain_wheel_body_ids_[0] < 0 || terrain_wheel_body_ids_[1] < 0) {
      RCLCPP_WARN(logger_,
                  "Terrain StepUp scan requested but wheel collision geoms were not found; "
                  "scan publisher disabled.");
      publish_terrain_stepup_scan_ = false;
    } else {
      terrain_stepup_scan_publisher_ = node_->create_publisher<std_msgs::msg::Float64MultiArray>(
          "terrain_stepup_scan", rclcpp::SensorDataQoS());
      RCLCPP_INFO(logger_,
                  "Publishing Isaac-compatible terrain StepUp scan on 'terrain_stepup_scan' "
                  "(forward offset=0.50 m, minimum step=0.12 m, no upper cutoff, hold=2.0 s).");
    }
  }

  if (node_->has_parameter("startup_controller")) {
    startup_controller_ = node_->get_parameter("startup_controller").as_string();
  }
  if (!startup_controller_.empty()) {
    controller_activity_subscription_ =
        node_->create_subscription<controller_manager_msgs::msg::ControllerManagerActivity>(
            "controller_manager/activity", rclcpp::QoS(1).transient_local(),
            [this](const controller_manager_msgs::msg::ControllerManagerActivity& activity) {
              if (startup_controller_.empty()) {
                return;
              }
              const bool ready = std::any_of(
                  activity.controllers.begin(), activity.controllers.end(), [this](const auto& entry) {
                    return entry.name == startup_controller_ &&
                           entry.state.id == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE;
                  });
              if (ready) {
                RCLCPP_INFO(logger_, "Starting MuJoCo physics with controller '%s' active",
                            startup_controller_.c_str());
                startup_controller_.clear();
              }
            });
  }
  if (!configure_gimbal_yaw_follow()) {
    return false;
  }
  initialized_ = true;
  return true;
}

bool MujocoRos2Control::configure_gimbal_yaw_follow() {
  if (!node_->has_parameter("gimbal_yaw_follow_enabled") ||
      !node_->get_parameter("gimbal_yaw_follow_enabled").as_bool()) {
    return true;
  }
  follow_yaw_joint_id_ = mj_name2id(mj_model_, mjOBJ_JOINT, "yaw_joint");
  if (follow_yaw_joint_id_ < 0 || mj_model_->jnt_type[follow_yaw_joint_id_] != mjJNT_HINGE) {
    RCLCPP_ERROR(logger_, "Gimbal yaw follow requires the MuJoCo yaw_joint hinge");
    return false;
  }
  const auto qos = rclcpp::QoS(1).best_effort();
  auto accept_motion = [this](const geometry_msgs::msg::Twist& command, MotionMode mode) {
    if (!std::isfinite(command.linear.x) || !std::isfinite(command.angular.z)) {
      return;
    }
    if (motion_mode_ != mode) {
      if (motion_mode_ == MotionMode::Spin) {
        spin_gimbal_yaw_received_at_ = {};
      }
      wait_for_yaw_after_spin_ = motion_mode_ == MotionMode::Spin && mode == MotionMode::GimbalFollow;
      // Keep the same world heading when the keyboard exits spin.
      if (!wait_for_yaw_after_spin_) {
        gimbal_heading_initialized_ = false;
        gimbal_yaw_stop_.reset();
        previous_gimbal_yaw_command_ = 0.0;
      }
    }
    motion_command_ = command;
    motion_mode_ = mode;
    motion_command_received_at_ = std::chrono::steady_clock::now();
  };
  chassis_motion_subscriber_ = node_->create_subscription<geometry_msgs::msg::Twist>(
      "motion_command", qos,
      [accept_motion](const geometry_msgs::msg::Twist& command) {
        accept_motion(command, MotionMode::Direct);
      });
  gimbal_motion_subscriber_ = node_->create_subscription<geometry_msgs::msg::Twist>(
      "gimbal_motion_command", qos,
      [accept_motion](const geometry_msgs::msg::Twist& command) {
        accept_motion(command, MotionMode::GimbalFollow);
      });
  spin_motion_subscriber_ = node_->create_subscription<geometry_msgs::msg::Twist>(
      "spin_motion_command", qos,
      [accept_motion](const geometry_msgs::msg::Twist& command) {
        accept_motion(command, MotionMode::Spin);
      });
  spin_gimbal_yaw_subscriber_ = node_->create_subscription<std_msgs::msg::Float64>(
      "spin_gimbal_yaw_rate", qos,
      [this](const std_msgs::msg::Float64& command) {
        if (std::isfinite(command.data)) {
          spin_gimbal_yaw_rate_ = command.data;
          spin_gimbal_yaw_received_at_ = std::chrono::steady_clock::now();
        }
      });
  chassis_motion_publisher_ = node_->create_publisher<geometry_msgs::msg::Twist>(
      "mujoco_chassis_motion_command", qos);
  return true;
}

void MujocoRos2Control::update_gimbal_yaw_follow(bool publish_command) {
  if (!chassis_motion_publisher_ ||
      motion_command_received_at_ == std::chrono::steady_clock::time_point{}) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  constexpr auto kCommandTimeout = std::chrono::milliseconds(500);
  if (now - motion_command_received_at_ > kCommandTimeout) {
    chassis_motion_publisher_->publish(geometry_msgs::msg::Twist{});
    motion_command_received_at_ = {};
    gimbal_heading_initialized_ = false;
    gimbal_yaw_stop_.reset();
    previous_gimbal_yaw_command_ = 0.0;
    return;
  }

  auto command = motion_command_;
  constexpr double kYawRateLimit = 3.141592653589793;
  constexpr double kFullTurn = 2.0 * kYawRateLimit;
  constexpr double kChassisHeadingGain = 6.0;
  constexpr double kGimbalHeadingGain = 20.0;
  constexpr double kGimbalYawRateGain = 1.0;
  constexpr double kGimbalYawTorqueLimit = 2.0;
  const int yaw_dof = mj_model_->jnt_dofadr[follow_yaw_joint_id_];
  const int yaw_qpos = mj_model_->jnt_qposadr[follow_yaw_joint_id_];
  const double relative_yaw = std::remainder(mj_data_->qpos[yaw_qpos], kFullTurn);
  if (motion_mode_ != MotionMode::Direct) {
    const int yaw_body = mj_model_->jnt_bodyid[follow_yaw_joint_id_];
    const auto* rotation = mj_data_->xmat + 9 * yaw_body;
    const double heading = std::atan2(rotation[3], rotation[0]);
    if (!gimbal_heading_initialized_) {
      gimbal_heading_target_ = heading;
      gimbal_heading_initialized_ = true;
    }
    const bool spin = motion_mode_ == MotionMode::Spin;
    const bool fresh_spin_yaw = now - spin_gimbal_yaw_received_at_ <= kCommandTimeout;
    const double requested_yaw_rate =
        spin ? (fresh_spin_yaw ? spin_gimbal_yaw_rate_ : 0.0) : command.angular.z;
    const double yaw_command = std::clamp(requested_yaw_rate, -kYawRateLimit, kYawRateLimit);
    mjtNum velocity[6];
    mj_objectVelocity(mj_model_, mj_data_, mjOBJ_BODY, yaw_body, velocity, 0);
    const double heading_projection_sq = rotation[0] * rotation[0] + rotation[3] * rotation[3];
    // Differentiate atan2 using the world angular velocity and the gimbal's forward axis.
    const double heading_rate = heading_projection_sq > 1e-6
        ? velocity[2] - rotation[6] *
            (rotation[0] * velocity[0] + rotation[3] * velocity[1]) / heading_projection_sq
        : velocity[2];

    if (yaw_command != 0.0) {
      if (gimbal_yaw_stop_) {
        gimbal_heading_target_ = heading;
        gimbal_yaw_stop_.reset();
      }
    } else if (previous_gimbal_yaw_command_ != 0.0) {
      constexpr double kMaximumDeceleration = 18.0;
      const double duration = std::max(0.10, 1.5 * std::abs(heading_rate) / kMaximumDeceleration);
      gimbal_yaw_stop_ = GimbalYawStop{mj_data_->time, heading_rate, duration};
    }
    previous_gimbal_yaw_command_ = yaw_command;

    double target_speed = yaw_command;
    double target_acceleration = 0.0;
    if (gimbal_yaw_stop_) {
      const auto& stop = *gimbal_yaw_stop_;
      const double progress = std::clamp((mj_data_->time - stop.time) / stop.duration, 0.0, 1.0);
      const double progress_sq = progress * progress;
      // Brake in velocity control, then capture the actual world heading.
      target_speed = stop.speed * (1.0 - progress_sq * (3.0 - 2.0 * progress));
      target_acceleration = -6.0 * stop.speed / stop.duration * progress * (1.0 - progress);
      constexpr double kStoppedHeadingRate = 0.02;
      if (progress >= 1.0 && std::abs(heading_rate) <= kStoppedHeadingRate) {
        gimbal_heading_target_ = heading;
        gimbal_yaw_stop_.reset();
      }
    } else if (target_speed != 0.0) {
      const double heading_error = std::remainder(gimbal_heading_target_ - heading, kFullTurn);
      const double lead = heading_error + target_speed * mj_model_->opt.timestep;
      gimbal_heading_target_ = std::remainder(heading + std::clamp(lead, -0.4, 0.4), kFullTurn);
    }
    if (yaw_command != 0.0) {
      wait_for_yaw_after_spin_ = false;
    }

    const double heading_error = gimbal_yaw_stop_ ? 0.0 :
        std::remainder(gimbal_heading_target_ - heading, kFullTurn);
    const double yaw_inertia = mj_data_->qM[mj_model_->dof_Madr[yaw_dof]];
    const double yaw_torque = kGimbalHeadingGain * heading_error +
        kGimbalYawRateGain * (target_speed - heading_rate) + yaw_inertia * target_acceleration;
    mj_data_->qfrc_applied[yaw_dof] =
        std::clamp(yaw_torque, -kGimbalYawTorqueLimit, kGimbalYawTorqueLimit);
    if (!spin) {
      constexpr double kChassisResponseTime = 0.08;
      const double chassis_yaw_command =
          target_speed + kChassisResponseTime * target_acceleration + kChassisHeadingGain * relative_yaw;
      // Resume following only after a new yaw input, so exiting spin gives zero chassis yaw.
      command.angular.z = wait_for_yaw_after_spin_ ? 0.0 :
          std::clamp(chassis_yaw_command, -kFullTurn, kFullTurn);
    }
  } else {
    // Keep the gimbal centered for generic direct chassis commands.
    mj_data_->qfrc_applied[yaw_dof] =
        std::clamp(-8.0 * relative_yaw - 0.5 * mj_data_->qvel[yaw_dof], -2.0, 2.0);
  }
  if (publish_command) {
    chassis_motion_publisher_->publish(command);
  }
}

void MujocoRos2Control::update() {
  if (!initialized_ || !controller_manager_ || !mj_model_ || !mj_data_) {
    RCLCPP_ERROR_THROTTLE(logger_, *node_->get_clock(), 1000,
                          "MuJoCo ros2_control update requested before successful initialization");
    return;
  }
  // Get the simulation time and period
  const rclcpp::Time sim_time_ros(std::llround(mj_data_->time * 1e9), RCL_ROS_TIME);
  rclcpp::Duration sim_period = sim_time_ros - last_update_sim_time_ros_;

  publish_sim_time(sim_time_ros);

  mj_step1(mj_model_, mj_data_);

  if (sim_period >= control_period_) {
    publish_terrain_stepup_scan_if_enabled();
    controller_manager_->read(sim_time_ros, sim_period);
    controller_manager_->update(sim_time_ros, sim_period);
    last_update_sim_time_ros_ = sim_time_ros;
    publish_imu_if_enabled(sim_time_ros);
    publish_base_state_if_enabled();
  }

  // use same time as for read and update call - this is how it is done in ros2_control_node
  controller_manager_->write(sim_time_ros, sim_period);
  update_gimbal_yaw_follow(sim_period >= control_period_);

  if (!startup_controller_.empty()) {
    // Controller activation requires update cycles. Advance their clock
    // while holding the initial pose until the controller can issue commands.
    mj_data_->time += mj_model_->opt.timestep;
    physics_start_time_ = mj_data_->time;
    return;
  }
  mj_step2(mj_model_, mj_data_);

  if (sim_period >= control_period_) {
    publish_wheel_contact_force_if_enabled();
  }
}

bool MujocoRos2Control::terrain_ray_height(double x, double y, double& height) const {
  if (!mj_model_ || !mj_data_) {
    return false;
  }
  mjtNum origin[3] = {x, y, 5.0};
  mjtNum direction[3] = {0.0, 0.0, -1.0};
  // Terrain geoms are assigned group 3 in the Dogleg MuJoCo scenes. This
  // prevents the downward ray from hitting the robot's wheel/leg geoms first.
  mjtByte geomgroup[mjNGROUP] = {0, 0, 0, 1, 0, 0};
  int geom_id = -1;
  const mjtNum distance = mj_ray(
      mj_model_, mj_data_, origin, direction, geomgroup, 1, terrain_body_exclude_id_, &geom_id,
      nullptr);
  if (distance < 0.0 || !std::isfinite(distance) || geom_id < 0) {
    return false;
  }
  height = static_cast<double>(origin[2] - distance);
  return std::isfinite(height);
}

void MujocoRos2Control::publish_terrain_stepup_scan_if_enabled() {
  if (!publish_terrain_stepup_scan_ || !terrain_stepup_scan_publisher_ || !mj_model_ || !mj_data_) {
    return;
  }
  const int base_body_id = terrain_body_exclude_id_;
  if (base_body_id < 0) {
    return;
  }

  const mjtNum* base_rotation = mj_data_->xmat + 9 * base_body_id;
  const double forward_x = static_cast<double>(base_rotation[0]);
  const double forward_y = static_cast<double>(base_rotation[3]);
  const double forward_norm = std::hypot(forward_x, forward_y);
  if (!std::isfinite(forward_norm) || forward_norm < 1.0e-9) {
    return;
  }
  const double dir_x = forward_x / forward_norm;
  const double dir_y = forward_y / forward_norm;

  std::array<double, 2> current_z{{NAN, NAN}};
  std::array<double, 2> forward_z{{NAN, NAN}};
  std::array<double, 2> backward_z{{NAN, NAN}};
  std::array<double, 2> delta_forward{{0.0, 0.0}};
  std::array<double, 2> delta_backward{{0.0, 0.0}};
  std::array<double, 2> current_valid{{0.0, 0.0}};
  std::array<double, 2> forward_valid{{0.0, 0.0}};
  std::array<double, 2> backward_valid{{0.0, 0.0}};

  constexpr double kForwardOffset = 0.50;
  for (size_t wheel = 0; wheel < 2; ++wheel) {
    const int body_id = terrain_wheel_body_ids_[wheel];
    const mjtNum* wheel_position = mj_data_->xpos + 3 * body_id;
    const double wheel_x = static_cast<double>(wheel_position[0]);
    const double wheel_y = static_cast<double>(wheel_position[1]);
    current_valid[wheel] = terrain_ray_height(wheel_x, wheel_y, current_z[wheel]) ? 1.0 : 0.0;
    forward_valid[wheel] = terrain_ray_height(
                               wheel_x + kForwardOffset * dir_x,
                               wheel_y + kForwardOffset * dir_y,
                               forward_z[wheel])
                               ? 1.0
                               : 0.0;
    backward_valid[wheel] = terrain_ray_height(
                                wheel_x - kForwardOffset * dir_x,
                                wheel_y - kForwardOffset * dir_y,
                                backward_z[wheel])
                                ? 1.0
                                : 0.0;
    if (forward_valid[wheel] > 0.5 && terrain_prev_forward_valid_[wheel]) {
      delta_forward[wheel] = forward_z[wheel] - terrain_prev_forward_z_[wheel];
    }
    if (backward_valid[wheel] > 0.5 && terrain_prev_backward_valid_[wheel]) {
      delta_backward[wheel] = backward_z[wheel] - terrain_prev_backward_z_[wheel];
    }
    terrain_prev_forward_z_[wheel] = forward_z[wheel];
    terrain_prev_backward_z_[wheel] = backward_z[wheel];
    terrain_prev_forward_valid_[wheel] = forward_valid[wheel] > 0.5;
    terrain_prev_backward_valid_[wheel] = backward_valid[wheel] > 0.5;
  }

  std_msgs::msg::Float64MultiArray msg;
  // [current_l,current_r, forward_l,forward_r, backward_l,backward_r,
  //  delta_forward_l,delta_forward_r, delta_backward_l,delta_backward_r,
  //  forward_valid_l,forward_valid_r,backward_valid_l,backward_valid_r]
  msg.data = {current_z[0],       current_z[1],       forward_z[0],
              forward_z[1],       backward_z[0],      backward_z[1],
              delta_forward[0],  delta_forward[1],   delta_backward[0],
              delta_backward[1],  forward_valid[0],   forward_valid[1],
              backward_valid[0],  backward_valid[1]};
  terrain_stepup_scan_publisher_->publish(msg);
}

void MujocoRos2Control::reset_sim_time() {
  if (!initialized_ || !mj_data_) {
    return;
  }
  physics_start_time_ = mj_data_->time;
  gimbal_heading_initialized_ = false;
  gimbal_yaw_stop_.reset();
  previous_gimbal_yaw_command_ = 0.0;
  last_update_sim_time_ros_ = rclcpp::Time(std::llround(mj_data_->time * 1e9), RCL_ROS_TIME);
  terrain_prev_forward_valid_ = {{false, false}};
  terrain_prev_backward_valid_ = {{false, false}};
  publish_sim_time(last_update_sim_time_ros_);
}

double MujocoRos2Control::elapsed_simulation_time() const {
  return mj_data_->time - physics_start_time_;
}

void MujocoRos2Control::publish_sim_time(rclcpp::Time sim_time) {
  rosgraph_msgs::msg::Clock sim_time_msg;
  sim_time_msg.clock = sim_time;
  clock_publisher_->publish(sim_time_msg);
}

void MujocoRos2Control::publish_imu_if_enabled(const rclcpp::Time& sim_time) {
  if (!publish_imu_ || !imu_publisher_ || imu_quat_sensor_adr_ < 0) {
    return;
  }
  const mjtNum* s = mj_data_->sensordata;
  const int iq = imu_quat_sensor_adr_;
  const int ig = gyro_sensor_adr_;
  const int ia = accel_sensor_adr_;

  sensor_msgs::msg::Imu msg;
  msg.header.stamp = sim_time;
  msg.header.frame_id = imu_frame_id_;
  // framequat: [w,x,y,z]
  msg.orientation.w = s[iq];
  msg.orientation.x = s[iq + 1];
  msg.orientation.y = s[iq + 2];
  msg.orientation.z = s[iq + 3];
  msg.angular_velocity.x = s[ig];
  msg.angular_velocity.y = s[ig + 1];
  msg.angular_velocity.z = s[ig + 2];
  msg.linear_acceleration.x = s[ia];
  msg.linear_acceleration.y = s[ia + 1];
  msg.linear_acceleration.z = s[ia + 2];

  msg.orientation_covariance[0] = -1.0;
  msg.angular_velocity_covariance[0] = -1.0;
  msg.linear_acceleration_covariance[0] = -1.0;

  imu_publisher_->publish(msg);
}

void MujocoRos2Control::publish_base_state_if_enabled() {
  if (!publish_base_state_ || !base_state_publisher_ || base_body_id_ < 0) {
    return;
  }

  mjtNum velocity[6];
  mj_objectVelocity(mj_model_, mj_data_, mjOBJ_BODY, base_body_id_, velocity, 0);

  std_msgs::msg::Float64MultiArray msg;
  msg.data = {mj_data_->xpos[3 * base_body_id_ + 2],
              // mj_objectVelocity returns rotational components first, then linear components.
              velocity[5]};
  for (const int geom_id : wheel_geom_ids_) {
    if (geom_id < 0) {
      msg.data.insert(msg.data.end(), {NAN, NAN});
      continue;
    }
    const double wheel_center_z = mj_data_->geom_xpos[3 * geom_id + 2];
    const double wheel_radius = mj_model_->geom_size[3 * geom_id];
    msg.data.push_back(wheel_center_z);
    msg.data.push_back(wheel_center_z - wheel_radius);
  }
  base_state_publisher_->publish(msg);

  // mjOBJ_BODY with local=1 uses the inertial principal-axis frame (ximat),
  // which is not the CAD/body frame used by the policy and IMU sites.
  mj_objectVelocity(mj_model_, mj_data_, mjOBJ_BODY, base_body_id_, velocity, 0);
  mjtNum body_angular[3], body_linear[3];
  const mjtNum* body_rotation = mj_data_->xmat + 9 * base_body_id_;
  mju_mulMatTVec(body_angular, body_rotation, velocity, 3, 3);
  mju_mulMatTVec(body_linear, body_rotation, velocity + 3, 3, 3);
  std_msgs::msg::Float64MultiArray velocity_msg;
  // Debug only, never a policy input: body-frame [vx, vy, vz, wx, wy, wz].
  velocity_msg.data = {body_linear[0], body_linear[1], body_linear[2],
                       body_angular[0], body_angular[1], body_angular[2]};
  base_velocity_publisher_->publish(velocity_msg);
  if (body_linear_velocity_publisher_) {
    std_msgs::msg::Float64MultiArray linear_msg;
    linear_msg.data = {body_linear[0], body_linear[1], body_linear[2]};
    body_linear_velocity_publisher_->publish(linear_msg);
  }
  if (body_angular_velocity_publisher_) {
    std_msgs::msg::Float64MultiArray angular_msg;
    angular_msg.data = {body_angular[0], body_angular[1], body_angular[2]};
    body_angular_velocity_publisher_->publish(angular_msg);
  }
  if (gimbal_state_publisher_) {
    std_msgs::msg::Float64MultiArray gimbal_msg;
    // [yaw angle, pitch angle, yaw speed, pitch speed], SI units.
    gimbal_msg.data = {mj_data_->qpos[mj_model_->jnt_qposadr[gimbal_joint_ids_[0]]],
                       mj_data_->qpos[mj_model_->jnt_qposadr[gimbal_joint_ids_[1]]],
                       mj_data_->qvel[mj_model_->jnt_dofadr[gimbal_joint_ids_[0]]],
                       mj_data_->qvel[mj_model_->jnt_dofadr[gimbal_joint_ids_[1]]]};
    gimbal_state_publisher_->publish(gimbal_msg);
  }
}

double MujocoRos2Control::wheel_ground_contact_force_magnitude(int wheel_geom_id) const {
  mjtNum total_force_world[3] = {0.0, 0.0, 0.0};
  for (int contact_index = 0; contact_index < mj_data_->ncon; ++contact_index) {
    const mjContact& contact = mj_data_->contact[contact_index];
    const bool wheel_is_geom1 = contact.geom1 == wheel_geom_id;
    const bool wheel_is_geom2 = contact.geom2 == wheel_geom_id;
    if (!wheel_is_geom1 && !wheel_is_geom2) {
      continue;
    }

    const int other_geom_id = wheel_is_geom1 ? contact.geom2 : contact.geom1;
    if (other_geom_id < 0 || mj_model_->geom_bodyid[other_geom_id] != 0) {
      // Static floor and terrain geoms belong to MuJoCo's world body (body 0).
      // Exclude contacts with other robot bodies.
      continue;
    }

    mjtNum contact_wrench[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    mj_contactForce(mj_model_, mj_data_, contact_index, contact_wrench);

    mjtNum force_world[3];
    // mj_contactForce returns force in the contact frame. contact.frame stores
    // the contact axes as rows, so its transpose maps contact-frame vectors to world.
    mju_mulMatTVec3(force_world, contact.frame, contact_wrench);
    const mjtNum sign = wheel_is_geom1 ? 1.0 : -1.0;
    for (int axis = 0; axis < 3; ++axis) {
      total_force_world[axis] += sign * force_world[axis];
    }
  }

  return mju_norm3(total_force_world);
}

void MujocoRos2Control::publish_wheel_contact_force_if_enabled() {
  if (!publish_wheel_contact_force_ || !wheel_contact_force_publisher_) {
    return;
  }

  std_msgs::msg::Float64MultiArray msg;
  msg.layout.dim.resize(1);
  msg.layout.dim[0].label = "left_wheel,right_wheel [N]";
  msg.layout.dim[0].size = 2;
  msg.layout.dim[0].stride = 2;
  msg.data = {wheel_ground_contact_force_magnitude(wheel_geom_ids_[0]),
              wheel_ground_contact_force_magnitude(wheel_geom_ids_[1])};
  wheel_contact_force_publisher_->publish(msg);
}

}  // namespace mujoco_ros2_control
