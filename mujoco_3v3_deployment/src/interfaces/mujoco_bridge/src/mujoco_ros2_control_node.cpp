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

#include <atomic>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include "mujoco/mujoco.h"
#include "glfw_adapter.h"
#include "simulate.h"
#include "mujoco_ros2_control/mujoco_rendering.hpp"
#include "mujoco_ros2_control/mujoco_ros2_control.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/int32.hpp"

// MuJoCo data structures
mjModel* mujoco_model = nullptr;
mjData* mujoco_data = nullptr;

// main function
int main(int argc, const char** argv) {
  rclcpp::init(argc, argv);
  std::shared_ptr<rclcpp::Node> node = rclcpp::Node::make_shared(
      "mujoco_ros2_control_node",
      rclcpp::NodeOptions().automatically_declare_parameters_from_overrides(true));

  RCLCPP_INFO_STREAM(node->get_logger(), "Initializing mujoco_ros2_control node...");
  auto model_path = node->get_parameter("mujoco_model_path").as_string();
  RCLCPP_INFO_STREAM(node->get_logger(), "Loading MuJoCo model from: " << model_path);
  bool render = true;
  bool classic_viewer_enabled = false;
  bool headless_real_time = true;
  double run_duration = 0.0;
  if (!node->has_parameter("render")) {
    node->declare_parameter<bool>("render", true);
  }
  if (!node->has_parameter("run_duration")) {
    node->declare_parameter<double>("run_duration", 0.0);
  }
  if (!node->has_parameter("headless_real_time")) {
    node->declare_parameter<bool>("headless_real_time", true);
  }
  if (!node->has_parameter("classic_viewer")) {
    node->declare_parameter<bool>("classic_viewer", false);
  }
  render = node->get_parameter("render").as_bool();
  classic_viewer_enabled = node->get_parameter("classic_viewer").as_bool();
  headless_real_time = node->get_parameter("headless_real_time").as_bool();
  run_duration = node->get_parameter("run_duration").as_double();
  if (classic_viewer_enabled && !render) {
    RCLCPP_FATAL(node->get_logger(), "classic_viewer requires render=true");
    rclcpp::shutdown();
    return 2;
  }

  // load and compile model
  char error[1000] = "Could not load binary model";
  if (std::strlen(model_path.c_str()) > 4 &&
      !std::strcmp(model_path.c_str() + std::strlen(model_path.c_str()) - 4, ".mjb")) {
    mujoco_model = mj_loadModel(model_path.c_str(), 0);
  } else {
    mujoco_model = mj_loadXML(model_path.c_str(), 0, error, 1000);
  }
  if (!mujoco_model) {
    RCLCPP_FATAL(node->get_logger(), "Failed to load MuJoCo model: %s", error);
    rclcpp::shutdown();
    return 1;
  }

  RCLCPP_INFO_STREAM(node->get_logger(), "Mujoco model has been successfully loaded !");
  // make data
  mujoco_data = mj_makeData(mujoco_model);
  if (!mujoco_data) {
    RCLCPP_FATAL(node->get_logger(), "Failed to allocate MuJoCo simulation data");
    mj_deleteModel(mujoco_model);
    mujoco_model = nullptr;
    rclcpp::shutdown();
    return 1;
  }
  const int base_body_id = mj_name2id(mujoco_model, mjOBJ_BODY, "base_link");

  // initialize mujoco control
  auto mujoco_control =
      std::make_unique<mujoco_ros2_control::MujocoRos2Control>(node, mujoco_model, mujoco_data);

  bool control_initialized = false;
  try {
    control_initialized = mujoco_control->init();
  } catch (const std::exception& exception) {
    RCLCPP_FATAL(node->get_logger(), "MuJoCo ros2_control initialization threw an exception: %s",
                 exception.what());
  }
  if (!control_initialized) {
    RCLCPP_FATAL(node->get_logger(), "MuJoCo ros2_control initialization failed");
    mujoco_control.reset();
    mj_deleteData(mujoco_data);
    mj_deleteModel(mujoco_model);
    mujoco_data = nullptr;
    mujoco_model = nullptr;
    rclcpp::shutdown();
    return 1;
  }
  RCLCPP_INFO_STREAM(node->get_logger(),
                     "Mujoco ros2 controller has been successfully initialized !");

  // init() applies model-specific keyframes AND the URDF initial joint values.
  // Restore this same pose on Reset, not XML qpos0 (a different Dogleg leg pose).
  const std::vector<mjtNum> initial_qpos(mujoco_data->qpos,
                                       mujoco_data->qpos + mujoco_model->nq);
  const std::vector<mjtNum> initial_qvel(mujoco_data->qvel,
                                       mujoco_data->qvel + mujoco_model->nv);

  auto rendering = mujoco_ros2_control::MujocoRendering::get_instance();
  std::unique_ptr<mujoco::Simulate> classic_viewer;
  if (render && classic_viewer_enabled) {
    mjvCamera camera;
    mjvOption options;
    mjvPerturb perturb;
    mjv_defaultCamera(&camera);
    mjv_defaultOption(&options);
    mjv_defaultPerturb(&perturb);
    classic_viewer = std::make_unique<mujoco::Simulate>(
        std::make_unique<mujoco::GlfwAdapter>(), &camera, &options, &perturb,
        /* is_passive = */ true);
    RCLCPP_INFO_STREAM(node->get_logger(),
                       "Using the native MuJoCo viewer with left/right control panels");
  } else if (render) {
    // Initialize the interactive MuJoCo viewer.
    if (!glfwInit()) {
      mju_error("Could not initialize GLFW");
    }
    rendering->init(mujoco_model, mujoco_data);
    RCLCPP_INFO_STREAM(node->get_logger(), "Mujoco rendering has been successfully initialized !");
  } else {
    RCLCPP_INFO_STREAM(node->get_logger(), "Mujoco rendering disabled (headless mode)");
  }

  auto update_classic_telemetry = [&]() {
    if (!classic_viewer || base_body_id < 0 ||
        classic_viewer->newtextrequest.load() != 0) {
      return;
    }

    mjtNum body_velocity[6]{};
    mj_objectVelocity(
        mujoco_model, mujoco_data, mjOBJ_BODY, base_body_id, body_velocity, 1);
    const double base_height = mujoco_data->xpos[3 * base_body_id + 2];
    char telemetry[256];
    std::snprintf(
        telemetry, sizeof(telemetry),
        "z %.3f m\nv_b [%.2f, %.2f, %.2f] m/s\nw_b [%.2f, %.2f, %.2f] rad/s",
        base_height, body_velocity[3], body_velocity[4], body_velocity[5],
        body_velocity[0], body_velocity[1], body_velocity[2]);

    const mujoco::MutexLock lock(classic_viewer->mtx);
    if (classic_viewer->newtextrequest.load() != 0) {
      return;
    }
    classic_viewer->user_texts_new_.clear();
    classic_viewer->user_texts_new_.emplace_back(
        mjFONT_NORMAL, mjGRID_TOPRIGHT, "base_link telemetry", telemetry);
    classic_viewer->newtextrequest.store(1);
  };

  auto update_classic_follow_camera = [&]() {
    if (!classic_viewer || base_body_id < 0) {
      return;
    }
    const mjtNum* base_pos = mujoco_data->xpos + 3 * base_body_id;
    const mjtNum* base_rot = mujoco_data->xmat + 9 * base_body_id;
    const double yaw = std::atan2(base_rot[3], base_rot[0]);
    constexpr double kRadToDeg = 180.0 / M_PI;
    const mujoco::MutexLock lock(classic_viewer->mtx);
    // Native viewer camera: fixed over-the-shoulder position behind the base.
    classic_viewer->cam.type = mjCAMERA_FREE;
    classic_viewer->cam.distance = 1.55;
    classic_viewer->cam.azimuth = yaw * kRadToDeg + 10.0;
    classic_viewer->cam.elevation = -15.0;
    classic_viewer->cam.lookat[0] = base_pos[0];
    classic_viewer->cam.lookat[1] = base_pos[1];
    classic_viewer->cam.lookat[2] = base_pos[2] + 0.12;
  };

  // Run the main loop, targeting real-time simulation and 60 fps rendering.
  auto next_headless_step = std::chrono::steady_clock::now();
  auto reset_simulation = [&]() {
    mj_resetData(mujoco_model, mujoco_data);
    std::copy(initial_qpos.begin(), initial_qpos.end(), mujoco_data->qpos);
    std::copy(initial_qvel.begin(), initial_qvel.end(), mujoco_data->qvel);
    mj_forward(mujoco_model, mujoco_data);
    mujoco_control->reset_sim_time();
    next_headless_step = std::chrono::steady_clock::now();
    RCLCPP_INFO_STREAM(node->get_logger(), "MuJoCo simulation reset to the initialized startup pose");
  };
  std::atomic_bool reset_requested{false};
  auto reset_qos = rclcpp::QoS(rclcpp::KeepLast(1));
  reset_qos.best_effort();
  reset_qos.durability_volatile();
  auto reset_subscriber = node->create_subscription<std_msgs::msg::Empty>(
      "reload_robot", reset_qos, [&](const std_msgs::msg::Empty::SharedPtr) {
        reset_requested.store(true);
        RCLCPP_INFO_STREAM(node->get_logger(), "MuJoCo reset requested from ROS topic");
      });
  (void)reset_subscriber;
  auto jump_state_publisher = node->create_publisher<std_msgs::msg::Int32>(
      "state_command", rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
  bool restore_rl_after_airborne_reset = false;
  auto restore_classic_viewer_reset = [&]() {
    reset_simulation();
    std_msgs::msg::Int32 rl;
    rl.data = 3;
    jump_state_publisher->publish(rl);
    RCLCPP_INFO(node->get_logger(),
                "Native MuJoCo reset restored the initialized robot pose and requested RL mode");
  };

  // Keyboard recovery testing requests a forward/backward fallen pose. The
  // separate airborne reset below follows the Holepass-v2 training ranges.
  // Both requests are handled in this simulation thread so qpos changes
  // cannot race MuJoCo stepping.
  std::atomic_bool random_pose_requested{false};
  auto random_pose_qos = rclcpp::QoS(rclcpp::KeepLast(1));
  random_pose_qos.best_effort();
  random_pose_qos.durability_volatile();
  auto random_pose_subscriber = node->create_subscription<std_msgs::msg::Empty>(
      "random_pose", random_pose_qos, [&](const std_msgs::msg::Empty::SharedPtr) {
        random_pose_requested.store(true);
        RCLCPP_INFO_STREAM(node->get_logger(), "Random recovery pose requested from ROS topic");
      });
  (void)random_pose_subscriber;

  std::atomic_bool airborne_pose_requested{false};
  auto airborne_pose_subscriber = node->create_subscription<std_msgs::msg::Empty>(
      "airborne_pose", random_pose_qos, [&](const std_msgs::msg::Empty::SharedPtr) {
        airborne_pose_requested.store(true);
        RCLCPP_INFO_STREAM(node->get_logger(), "Isaac-style airborne pose requested from ROS topic");
      });
  (void)airborne_pose_subscriber;

  std::mt19937 random_engine(std::random_device{}());
  const auto uniform = [&](double lower, double upper) {
    return std::uniform_real_distribution<double>(lower, upper)(random_engine);
  };
  auto randomize_recovery_pose = [&]() {
    // Keep simulation time monotonic. Resetting mjData here would make the
    // controller interpret the pose request as a full simulation reset and
    // immediately leave RECOVERY.
    std::copy(initial_qpos.begin(), initial_qpos.end(), mujoco_data->qpos);
    std::copy(initial_qvel.begin(), initial_qvel.end(), mujoco_data->qvel);
    std::fill(mujoco_data->qacc, mujoco_data->qacc + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->qacc_warmstart, mujoco_data->qacc_warmstart + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->ctrl, mujoco_data->ctrl + mujoco_model->nu, 0.0);
    std::fill(mujoco_data->qfrc_applied, mujoco_data->qfrc_applied + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->xfrc_applied, mujoco_data->xfrc_applied + 6 * mujoco_model->nbody, 0.0);

    if (mujoco_model->nq >= 7) {
      const bool forward_fall = uniform(0.0, 1.0) < 0.5;
      const double roll = uniform(-0.15, 0.15);
      const double pitch = forward_fall ? uniform(1.20, 1.90) : uniform(-1.90, -1.20);
      const double yaw = uniform(-3.14159265358979323846, 3.14159265358979323846);
      const double half_roll = 0.5 * roll;
      const double half_pitch = 0.5 * pitch;
      const double half_yaw = 0.5 * yaw;
      const double cr = std::cos(half_roll);
      const double sr = std::sin(half_roll);
      const double cp = std::cos(half_pitch);
      const double sp = std::sin(half_pitch);
      const double cy = std::cos(half_yaw);
      const double sy = std::sin(half_yaw);

      // MuJoCo free-joint quaternion order is [w, x, y, z].
      mujoco_data->qpos[2] = initial_qpos[2] + uniform(-0.24, -0.18);
      mujoco_data->qpos[3] = cr * cp * cy + sr * sp * sy;
      mujoco_data->qpos[4] = sr * cp * cy - cr * sp * sy;
      mujoco_data->qpos[5] = cr * sp * cy + sr * cp * sy;
      mujoco_data->qpos[6] = cr * cp * sy - sr * sp * cy;
    }
    mj_forward(mujoco_model, mujoco_data);
    RCLCPP_INFO_STREAM(node->get_logger(),
                       "Applied random recovery pose (pitch randomized, root_z="
                           << mujoco_data->qpos[2] << ")");
  };

  const auto reset_ik_path = [&]() {
    const std::string xml_path = model_path;
    constexpr char suffix[] = "holepassleg_v2.xml";
    if (xml_path.size() >= sizeof(suffix) - 1 &&
        xml_path.compare(xml_path.size() - (sizeof(suffix) - 1), sizeof(suffix) - 1, suffix) == 0) {
      return xml_path.substr(0, xml_path.size() - (sizeof(suffix) - 1)) +
             "holepassleg_v2_reset_ik.csv";
    }
    return std::string{};
  };
  std::vector<double> reset_ik_lengths;
  std::vector<std::array<double, 16>> reset_ik_joints;
  const std::string reset_ik_file = reset_ik_path();
  if (reset_ik_file.empty()) {
    RCLCPP_WARN(node->get_logger(), "Airborne pose sampler is available only for the Holepass-v2 MuJoCo asset");
  } else {
    std::ifstream ik_stream(reset_ik_file);
    std::string line;
    if (!ik_stream) {
      RCLCPP_WARN(node->get_logger(), "Holepass-v2 reset IK table not found: %s", reset_ik_file.c_str());
    } else {
      std::getline(ik_stream, line);  // CSV header
      while (std::getline(ik_stream, line)) {
        if (line.empty() || line.front() == '#') continue;
        std::stringstream row(line);
        std::string value;
        std::vector<double> values;
        while (std::getline(row, value, ',')) values.push_back(std::stod(value));
        if (values.size() != 17) {
          throw std::runtime_error("Holepass-v2 reset IK CSV row must contain 17 numeric columns");
        }
        reset_ik_lengths.push_back(values[0]);
        std::array<double, 16> joints{};
        std::copy(values.begin() + 1, values.end(), joints.begin());
        reset_ik_joints.push_back(joints);
      }
      if (reset_ik_lengths.size() < 2) {
        throw std::runtime_error("Holepass-v2 reset IK table has fewer than two rows");
      }
      RCLCPP_INFO(node->get_logger(), "Loaded Holepass-v2 reset IK table with %zu rows",
                  reset_ik_lengths.size());
    }
  }
  const auto apply_airborne_pose = [&]() {
    if (reset_ik_lengths.size() < 2 || mujoco_model->nq < 7) {
      RCLCPP_WARN(node->get_logger(), "Airborne reset skipped because its v2 IK table or free root is unavailable");
      return;
    }

    std::copy(initial_qpos.begin(), initial_qpos.end(), mujoco_data->qpos);
    std::copy(initial_qvel.begin(), initial_qvel.end(), mujoco_data->qvel);
    std::fill(mujoco_data->qacc, mujoco_data->qacc + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->qacc_warmstart, mujoco_data->qacc_warmstart + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->ctrl, mujoco_data->ctrl + mujoco_model->nu, 0.0);
    std::fill(mujoco_data->qfrc_applied, mujoco_data->qfrc_applied + mujoco_model->nv, 0.0);
    std::fill(mujoco_data->xfrc_applied, mujoco_data->xfrc_applied + 6 * mujoco_model->nbody, 0.0);

    const auto sample = [&](double low, double high) { return uniform(low, high); };
    const auto joint_qpos = [&](const char* name) {
      const int id = mj_name2id(mujoco_model, mjOBJ_JOINT, name);
      if (id < 0) throw std::runtime_error(std::string("Missing airborne reset joint: ") + name);
      return mujoco_model->jnt_qposadr[id];
    };
    const auto joint_qvel = [&](const char* name) {
      const int id = mj_name2id(mujoco_model, mjOBJ_JOINT, name);
      if (id < 0) throw std::runtime_error(std::string("Missing airborne reset joint: ") + name);
      return mujoco_model->jnt_dofadr[id];
    };
    const auto interpolate = [&](double leg_length, int column) {
      auto upper = std::lower_bound(reset_ik_lengths.begin(), reset_ik_lengths.end(), leg_length);
      if (upper == reset_ik_lengths.begin()) return reset_ik_joints.front()[column];
      if (upper == reset_ik_lengths.end()) return reset_ik_joints.back()[column];
      const size_t hi = static_cast<size_t>(upper - reset_ik_lengths.begin());
      const size_t lo = hi - 1;
      const double alpha = (leg_length - reset_ik_lengths[lo]) /
                           (reset_ik_lengths[hi] - reset_ik_lengths[lo]);
      return reset_ik_joints[lo][column] * (1.0 - alpha) + reset_ik_joints[hi][column] * alpha;
    };

    std::array<double, 2> leg_lengths{};
    std::array<double, 2> leg_angles{};
    std::array<const char*, 2> sides{{"left", "right"}};
    for (size_t side = 0; side < sides.size(); ++side) {
      leg_lengths[side] = sample(0.15, 0.35);
      leg_angles[side] = sample(-0.7853981633974483, 0.7853981633974483);
      const std::array<const char*, 8> joint_suffixes{{
          "front1_joint", "rear1_joint", "knee", "thigh_ternary", "ternary_coupler",
          "upper_rocker", "gas_spring_rear_mount", "spring2_joint"}};
      for (size_t joint = 0; joint < joint_suffixes.size(); ++joint) {
        std::string name = std::string(sides[side]) + "_" + joint_suffixes[joint];
        double value = interpolate(leg_lengths[side], static_cast<int>(side * 8 + joint));
        if (joint < 2) value -= leg_angles[side];
        mujoco_data->qpos[joint_qpos(name.c_str())] = value;
      }
    }

    const double roll = sample(-0.1, 0.1);
    const double pitch = sample(-0.2, 0.2);
    const double yaw = sample(-3.14159265358979323846, 3.14159265358979323846);
    const double cr = std::cos(0.5 * roll), sr = std::sin(0.5 * roll);
    const double cp = std::cos(0.5 * pitch), sp = std::sin(0.5 * pitch);
    const double cy = std::cos(0.5 * yaw), sy = std::sin(0.5 * yaw);
    mujoco_data->qpos[0] = initial_qpos[0];
    mujoco_data->qpos[1] = initial_qpos[1];
    // Isaac's v2 default base z is 0.38 m and its reset pose_range adds
    // 0.12..0.42 m. Preserve that training-world base-height convention.
    mujoco_data->qpos[2] = 0.38 + sample(0.12, 0.42);
    mujoco_data->qpos[3] = cr * cp * cy + sr * sp * sy;
    mujoco_data->qpos[4] = sr * cp * cy - cr * sp * sy;
    mujoco_data->qpos[5] = cr * sp * cy + sr * cp * sy;
    mujoco_data->qpos[6] = cr * cp * sy - sr * sp * cy;

    const double vx = sample(-2.5, 2.5);
    const double vy = sample(-0.5, 0.5);
    const double yaw_rate = sample(-0.5, 0.5);
    const double yaw_cos = std::cos(yaw), yaw_sin = std::sin(yaw);
    mujoco_data->qvel[0] = vx * yaw_cos - vy * yaw_sin;
    mujoco_data->qvel[1] = vx * yaw_sin + vy * yaw_cos;
    mujoco_data->qvel[2] = 0.0;
    mujoco_data->qvel[3] = sample(-0.05, 0.05);
    mujoco_data->qvel[4] = sample(-0.1, 0.1);
    mujoco_data->qvel[5] = yaw_rate;
    for (const char* side : sides) {
      for (const char* joint : {"front1_joint", "rear1_joint"}) {
        const std::string name = std::string(side) + "_" + joint;
        mujoco_data->qvel[joint_qvel(name.c_str())] = 0.0;
      }
    }

    mj_forward(mujoco_model, mujoco_data);
    RCLCPP_INFO(node->get_logger(),
                "Applied Isaac-style airborne reset: height=%.3f m, legs=(%.3f, %.3f) m, "
                "rpy=(%.1f, %.1f, %.1f) deg, base velocity=(%.2f, %.2f, 0.00) m/s, yaw rate=%.2f rad/s",
                mujoco_data->qpos[2], leg_lengths[0], leg_lengths[1],
                roll * 180.0 / M_PI, pitch * 180.0 / M_PI, yaw * 180.0 / M_PI,
                vx, vy, yaw_rate);
    RCLCPP_INFO(node->get_logger(),
                "Airborne reset keeps the keyboard's current RL velocity and height targets");
    std_msgs::msg::Int32 idle;
    idle.data = 0;
    jump_state_publisher->publish(idle);
    restore_rl_after_airborne_reset = true;
  };

  auto simulation_loop = [&]() {
    mjtNum last_classic_viewer_time = mujoco_data->time;
    if (classic_viewer) {
      classic_viewer->Load(mujoco_model, mujoco_data, model_path.c_str());
      {
        const mujoco::MutexLock lock(classic_viewer->mtx);
        // The 3v3 STL map is assigned to geom group 3, which the native
        // MuJoCo viewer hides by default. Keep that course visible.
        classic_viewer->opt.geomgroup[3] = 1;
      }
      update_classic_telemetry();
      update_classic_follow_camera();
      RCLCPP_INFO(node->get_logger(),
                  "Native MuJoCo viewer enabled geom group 3 for the 3v3 STL map");
    }
    while (rclcpp::ok() &&
           (classic_viewer
                ? classic_viewer->exitrequest.load() == 0
                : (!render || !rendering->is_close_flag_raised())) &&
           (run_duration <= 0.0 || mujoco_control->elapsed_simulation_time() < run_duration)) {
      rclcpp::spin_some(node);

      if (reset_requested.exchange(false) ||
          (render && !classic_viewer && rendering->consume_reset_request())) {
        reset_simulation();
      }
      if (render && !classic_viewer && rendering->consume_jump_request()) {
        std_msgs::msg::Int32 message;
        message.data = 4;
        jump_state_publisher->publish(message);
        RCLCPP_INFO_STREAM(node->get_logger(), "MuJoCo Space key requested JUMP control mode");
      }
      if (random_pose_requested.exchange(false)) {
        randomize_recovery_pose();
      }
      if (airborne_pose_requested.exchange(false)) {
        apply_airborne_pose();
      }

      if (!render) {
        mujoco_control->update();
        if (restore_rl_after_airborne_reset) {
          std_msgs::msg::Int32 rl;
          rl.data = 3;
          jump_state_publisher->publish(rl);
          restore_rl_after_airborne_reset = false;
          RCLCPP_INFO_STREAM(node->get_logger(),
                             "Airborne reset complete; resuming normal RL command tracking");
        }
        if (headless_real_time) {
          next_headless_step += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
              std::chrono::duration<double>(mujoco_model->opt.timestep));
          std::this_thread::sleep_until(next_headless_step);
        }
        continue;
      }

      if (classic_viewer) {
        bool simulation_running = false;
        {
          const mujoco::MutexLock lock(classic_viewer->mtx);
          simulation_running = classic_viewer->run != 0;
        }
        if (simulation_running) {
          const mjtNum simstart = mujoco_data->time;
          const auto frame_wall_start = std::chrono::steady_clock::now();
          while (mujoco_data->time - simstart < 1.0 / 60.0) {
            mujoco_control->update();
            if (restore_rl_after_airborne_reset) {
              std_msgs::msg::Int32 rl;
              rl.data = 3;
              jump_state_publisher->publish(rl);
              restore_rl_after_airborne_reset = false;
              RCLCPP_INFO_STREAM(node->get_logger(),
                                 "Airborne reset complete; resuming normal RL command tracking");
            }
          }
          update_classic_follow_camera();
          classic_viewer->Sync();
          if (mujoco_data->time + 1.0e-9 < last_classic_viewer_time) {
            restore_classic_viewer_reset();
            classic_viewer->Sync();
          }
          last_classic_viewer_time = mujoco_data->time;
          update_classic_telemetry();
          if (headless_real_time) {
            const auto frame_duration =
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(mujoco_data->time - simstart));
            std::this_thread::sleep_until(frame_wall_start + frame_duration);
          }
        } else {
          update_classic_follow_camera();
          classic_viewer->Sync();
          if (mujoco_data->time + 1.0e-9 < last_classic_viewer_time) {
            restore_classic_viewer_reset();
            classic_viewer->Sync();
          }
          last_classic_viewer_time = mujoco_data->time;
          update_classic_telemetry();
          std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        continue;
      }

      if (rendering->is_paused()) {
        rendering->update();
        if (headless_real_time) {
          std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }
        continue;
      }

      // advance interactive simulation for 1/60 sec
      const mjtNum simstart = mujoco_data->time;
      const auto frame_wall_start = std::chrono::steady_clock::now();
      while (mujoco_data->time - simstart < 1.0 / 60.0) {
        mujoco_control->update();
        if (restore_rl_after_airborne_reset) {
          std_msgs::msg::Int32 rl;
          rl.data = 3;
          jump_state_publisher->publish(rl);
          restore_rl_after_airborne_reset = false;
          RCLCPP_INFO_STREAM(node->get_logger(),
                             "Airborne reset complete; resuming normal RL command tracking");
        }
      }
      rendering->update();

      if (headless_real_time) {
        const auto frame_sim_duration = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(mujoco_data->time - simstart));
        std::this_thread::sleep_until(frame_wall_start + frame_sim_duration);
      }
    }
    if (classic_viewer) {
      classic_viewer->exitrequest.store(1);
    }
  };

  if (classic_viewer) {
    std::thread simulation_thread(simulation_loop);
    classic_viewer->RenderLoop();
    simulation_thread.join();
  } else {
    simulation_loop();
  }

  if (render && !classic_viewer) {
    rendering->close();
  }

  // free MuJoCo model and data
  mujoco_control.reset();
  mj_deleteData(mujoco_data);
  mj_deleteModel(mujoco_model);

  return 0;
}
