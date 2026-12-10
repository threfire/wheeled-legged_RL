// Copyright (c) 2025 SCUTRobotLab
//
// Use of this source code is governed by an MIT-style
// license that can be found in the LICENSE file or at
// https://opensource.org/licenses/MIT.

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/qos.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/int32.hpp>

#include <X11/Xlib.h>
#include <X11/keysym.h>

// ANSI color codes
#define RESET "\033[0m"
#define RED "\033[31m"
#define GREEN "\033[32m"
#define YELLOW "\033[33m"
#define BLUE "\033[34m"
#define MAGENTA "\033[35m"
#define CYAN "\033[36m"

class KeyboardTeleopNode : public rclcpp::Node {
 public:
  KeyboardTeleopNode() : Node("keyboard_teleop_node") {
    // Declare parameters
    this->declare_parameter<int>("control_mode", 0);  // 0: step mode, 1: continuous mode
    this->declare_parameter<double>("lin_vel_x_step", 0.5);
    this->declare_parameter<double>("ang_vel_z_step", 1.0);
    this->declare_parameter<double>("height_step", 0.01);
    this->declare_parameter<std::string>("prefix", "wheelbipe_V14");
    std::string prefix = this->get_parameter("prefix").as_string();
    const bool holepass_v2 = prefix == "holepassleg_v2" || prefix == "/holepassleg_v2";
    this->declare_parameter<bool>("enable_high_tuck_sequence", holepass_v2);
    this->declare_parameter<bool>("high_tuck_start_direct", holepass_v2);
    this->declare_parameter<double>("high_tuck_lower_height", 0.16);
    this->declare_parameter<double>("high_tuck_raise_height", 0.60);
    this->declare_parameter<double>("high_tuck_final_height", 0.18);
    this->declare_parameter<double>("height_rate_in_continuous_mode",
                                    holepass_v2 ? 0.15 : 0.0);
    this->declare_parameter<double>("max_lin_vel_x", 3.0);
    this->declare_parameter<double>("max_ang_vel_z", 6.283185307179586);
    this->declare_parameter<double>("min_height", 0.20);
    this->declare_parameter<double>("max_height", 0.40);
    this->declare_parameter<double>("default_height", 0.22);
    this->declare_parameter<double>("lin_vel_x_rate", 2.0);  // m/s per second for mode 1
    this->declare_parameter<double>("ang_vel_z_rate", 6.0);  // rad/s per second for mode 1
    this->declare_parameter<double>("lin_vel_x_decel", 10.0);
    this->declare_parameter<double>("ang_vel_z_decel", 15.0);
    this->declare_parameter<bool>("use_rate_in_continuous_mode",
                                  false);  // For mode 1: true=use rate, false=instant max speed
    this->declare_parameter<double>("spin_ang_vel_z", holepass_v2 ? 12.0 : 0.0);
    this->declare_parameter<bool>("gimbal_yaw_follow", holepass_v2);
    this->declare_parameter<std::string>("motion_command_topic", "motion_command");
    this->declare_parameter<std::string>("height_command_topic", "height_command");
    this->declare_parameter<std::string>("state_command_topic", "state_command");
    this->declare_parameter<std::string>("random_pose_topic", "random_pose");
    this->declare_parameter<std::string>("airborne_pose_topic", "airborne_pose");
    this->declare_parameter<std::string>("current_state_topic", "current_state");
    this->declare_parameter<std::string>("base_state_topic", "mujoco_base_state");

    // Get parameters
    control_mode_ = this->get_parameter("control_mode").as_int();
    lin_vel_x_step_ = this->get_parameter("lin_vel_x_step").as_double();
    ang_vel_z_step_ = this->get_parameter("ang_vel_z_step").as_double();
    height_step_ = this->get_parameter("height_step").as_double();
    height_rate_in_continuous_mode_ =
        this->get_parameter("height_rate_in_continuous_mode").as_double();
    if (!std::isfinite(height_rate_in_continuous_mode_) ||
        height_rate_in_continuous_mode_ < 0.0) {
      throw std::invalid_argument("height_rate_in_continuous_mode must be finite and nonnegative");
    }
    max_lin_vel_x_ = this->get_parameter("max_lin_vel_x").as_double();
    max_ang_vel_z_ = this->get_parameter("max_ang_vel_z").as_double();
    enable_high_tuck_sequence_ = this->get_parameter("enable_high_tuck_sequence").as_bool();
    high_tuck_start_direct_ = this->get_parameter("high_tuck_start_direct").as_bool();
    high_tuck_lower_height_ = this->get_parameter("high_tuck_lower_height").as_double();
    high_tuck_raise_height_ = this->get_parameter("high_tuck_raise_height").as_double();
    high_tuck_final_height_ = this->get_parameter("high_tuck_final_height").as_double();
    const bool gimbal_yaw_follow = this->get_parameter("gimbal_yaw_follow").as_bool();
    if (gimbal_yaw_follow) {
      constexpr double kMaxGimbalYawRate = 3.141592653589793;
      max_ang_vel_z_ = std::min(max_ang_vel_z_, kMaxGimbalYawRate);
    }
    spin_ang_vel_z_ = this->get_parameter("spin_ang_vel_z").as_double();
    if (!std::isfinite(spin_ang_vel_z_)) {
      throw std::invalid_argument("spin_ang_vel_z must be finite");
    }
    min_height_ = this->get_parameter("min_height").as_double();
    max_height_ = this->get_parameter("max_height").as_double();
    default_height_ = this->get_parameter("default_height").as_double();
    lin_vel_x_rate_ = this->get_parameter("lin_vel_x_rate").as_double();
    ang_vel_z_rate_ = this->get_parameter("ang_vel_z_rate").as_double();
    lin_vel_x_decel_ = this->get_parameter("lin_vel_x_decel").as_double();
    ang_vel_z_decel_ = this->get_parameter("ang_vel_z_decel").as_double();
    use_rate_in_continuous_mode_ = this->get_parameter("use_rate_in_continuous_mode").as_bool();
    std::string motion_topic = this->get_parameter("motion_command_topic").as_string();
    std::string gimbal_motion_topic = "gimbal_motion_command";
    std::string spin_motion_topic = "spin_motion_command";
    std::string spin_gimbal_yaw_topic = "spin_gimbal_yaw_rate";
    std::string height_topic = this->get_parameter("height_command_topic").as_string();
    std::string state_topic = this->get_parameter("state_command_topic").as_string();
    std::string random_pose_topic = this->get_parameter("random_pose_topic").as_string();
    std::string airborne_pose_topic = this->get_parameter("airborne_pose_topic").as_string();
    std::string current_state_topic = this->get_parameter("current_state_topic").as_string();
    std::string base_state_topic = this->get_parameter("base_state_topic").as_string();

    // Validate control mode
    if (control_mode_ != 0 && control_mode_ != 1) {
      RCLCPP_WARN(this->get_logger(), "Invalid control_mode %d, using default mode 0",
                  control_mode_);
      control_mode_ = 0;
    }

    RCLCPP_INFO(this->get_logger(), "Control mode: %d (%s)", control_mode_,
                control_mode_ == 0 ? "Step mode" : "Continuous mode");
    if (control_mode_ == 1) {
      RCLCPP_INFO(this->get_logger(), "Continuous mode subtype: %s",
                  use_rate_in_continuous_mode_ ? "Rate-based (gradual change)"
                                               : "Instant (max speed on press)");
    }
    if (control_mode_ == 1 || spin_ang_vel_z_ != 0.0) {
      // A terminal only reports repeated characters, not releases. On the
      // remote desktop query physical key state, scoped to this terminal's
      // original focus window, without creating or changing any UI.
      x_display_ = XOpenDisplay(nullptr);
      if (x_display_) {
        int revert_to;
        XGetInputFocus(x_display_, &keyboard_focus_, &revert_to);
        RCLCPP_INFO(this->get_logger(), "X11 key tracking enabled for this terminal");
      } else {
        RCLCPP_WARN(this->get_logger(),
                    "No X11 display; using terminal key repeat timeouts");
      }
    }

    // Add namespace prefix to topic names if specified
    if (!prefix.empty()) {
      // Ensure prefix starts with '/' and doesn't end with '/'
      if (prefix[0] != '/') {
        prefix = "/" + prefix;
      }
      // Remove trailing '/' if present
      if (prefix.back() == '/') {
        prefix.pop_back();
      }
      motion_topic = prefix + "/" + motion_topic;
      gimbal_motion_topic = prefix + "/" + gimbal_motion_topic;
      spin_motion_topic = prefix + "/" + spin_motion_topic;
      spin_gimbal_yaw_topic = prefix + "/" + spin_gimbal_yaw_topic;
      height_topic = prefix + "/" + height_topic;
      state_topic = prefix + "/" + state_topic;
      random_pose_topic = prefix + "/" + random_pose_topic;
      airborne_pose_topic = prefix + "/" + airborne_pose_topic;
      current_state_topic = prefix + "/" + current_state_topic;
      base_state_topic = prefix + "/" + base_state_topic;
      RCLCPP_INFO(this->get_logger(),
                  "Using namespace prefix: '%s'. Publishing: '%s', '%s', '%s', '%s'; subscribing: '%s'",
                  prefix.c_str(), motion_topic.c_str(), height_topic.c_str(), state_topic.c_str(),
                  random_pose_topic.c_str(), current_state_topic.c_str());
    }

    // Command topics are live commands, not latched state. Avoid SystemDefaultsQoS
    // because some DDS profiles make it transient_local on one machine but not another.
    auto command_qos = rclcpp::QoS(rclcpp::KeepLast(1));
    command_qos.best_effort();
    command_qos.durability_volatile();

    // Create publishers (same QoS so controller's best_effort subscribers match)
    motion_cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>(motion_topic, command_qos);
    if (gimbal_yaw_follow) {
      gimbal_motion_cmd_pub_ =
          this->create_publisher<geometry_msgs::msg::Twist>(gimbal_motion_topic, command_qos);
      spin_motion_cmd_pub_ =
          this->create_publisher<geometry_msgs::msg::Twist>(spin_motion_topic, command_qos);
      spin_gimbal_yaw_pub_ =
          this->create_publisher<std_msgs::msg::Float64>(spin_gimbal_yaw_topic, command_qos);
    }
    height_cmd_pub_ = this->create_publisher<std_msgs::msg::Float64>(height_topic, command_qos);
    state_cmd_pub_ = this->create_publisher<std_msgs::msg::Int32>(state_topic, command_qos);
    random_pose_pub_ = this->create_publisher<std_msgs::msg::Empty>(random_pose_topic, command_qos);
    if (holepass_v2) {
      airborne_pose_pub_ = this->create_publisher<std_msgs::msg::Empty>(airborne_pose_topic, command_qos);
    }

    // 订阅控制器发布的当前状态（用于终端显示）
    current_state_sub_ = this->create_subscription<std_msgs::msg::Int32>(
        current_state_topic, command_qos,
        std::bind(&KeyboardTeleopNode::currentStateCallback, this, std::placeholders::_1));
    if (enable_high_tuck_sequence_) {
      base_state_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
          base_state_topic, rclcpp::SensorDataQoS(),
          std::bind(&KeyboardTeleopNode::baseStateCallback, this, std::placeholders::_1));
    }

    RCLCPP_INFO(this->get_logger(), "Publishing to: '%s', '%s', '%s'. Subscribing to: '%s'",
                motion_cmd_pub_->get_topic_name(), height_cmd_pub_->get_topic_name(),
                state_cmd_pub_->get_topic_name(), current_state_sub_->get_topic_name());

    // Initialize command values
    current_lin_vel_x_ = 0.0;
    current_ang_vel_z_ = 0.0;
    current_height_ = default_height_;
    display_state_id_ = -1;  // 未发送过状态指令时显示 —

    running_ = true;

    // Start command publishing timer
    publish_timer_ = this->create_wall_timer(std::chrono::milliseconds(50),  // 20 Hz
                                             std::bind(&KeyboardTeleopNode::publishCommands, this));

    // Start command update timer for continuous mode
    if (control_mode_ == 1 || spin_ang_vel_z_ != 0.0) {
      update_timer_ =
          this->create_wall_timer(std::chrono::milliseconds(20),  // 50 Hz for smooth updates
                                  std::bind(&KeyboardTeleopNode::updateCommands, this));
      last_update_time_ = std::chrono::steady_clock::now();
    }

    RCLCPP_INFO(this->get_logger(), "Keyboard teleop node started");
    printStatus();
    keyboard_thread_ = std::thread(&KeyboardTeleopNode::keyboardInputLoop, this);
  }

  ~KeyboardTeleopNode() {
    running_ = false;
    if (keyboard_thread_.joinable()) {
      keyboard_thread_.join();
    }
    // Restore terminal settings
    restoreTerminal();
    if (x_display_) {
      XCloseDisplay(x_display_);
    }
  }

 private:
  void printStatus() {
    const int clear_result = std::system("clear");
    (void)clear_result;

    std::cout << R"(
  -------------------------------------------------------
              Keyboard Teleoperation Control

  Control Mode: )";

    // Print control mode with color
    if (control_mode_ == 0) {
      std::cout << GREEN << "Step Mode" << RESET;
    } else {
      std::cout << GREEN << "Continuous Mode" << RESET;
      if (use_rate_in_continuous_mode_) {
        std::cout << " (Rate-based)";
      } else {
        std::cout << " (Instant)";
      }
    }

    std::cout << R"(
  -------------------------------------------------------
  Movement Control          Height Control        Other

        w                         t
      a s d                     g
        x

  w/s: lin_vel_x    a/d: yaw rate     t/g: height
  Space: jump   r: reset height   x: exit
  0/1/2/3: state  0=IDLE  1=RECOVERY  2=PREPARE  3=RL
  P: random fall pose + RECOVERY
  I: Isaac-style airborne random pose + normal RL commands (Holepass-v2)
  J: jump (same as Space)
  K: fixed low-posture mode (no RL; W/S move, A/D turn)
  -------------------------------------------------------
  )";

    std::cout << "  J: jump (same as Space); K: fixed low posture (no RL)" << std::endl;

    std::cout << std::fixed << std::setprecision(2);
    if (gimbal_motion_cmd_pub_) {
      std::cout << "  A/D: gimbal yaw rate. The chassis follows the gimbal." << std::endl;
    }
  if (height_rate_in_continuous_mode_ > 0.0) {
    std::cout << "  Hold T/G: height target changes at " << height_rate_in_continuous_mode_
              << " m/s." << std::endl;
  }

    // Print current command values with colors (matching the style of the reference code)
    // Each value and its max/range on the same line
    std::cout << std::setw(18 - 2) << "  lin_vel_x:" << std::setw(8) << MAGENTA
              << current_lin_vel_x_ << RESET << "    max:" << std::setw(8) << RED << max_lin_vel_x_
              << RESET << std::endl;

    std::cout << std::setw(18) << "  ang_vel_z:" << std::setw(8) << MAGENTA << current_ang_vel_z_
              << RESET << "    max:" << std::setw(8) << RED << max_ang_vel_z_ << RESET << std::endl;

    std::cout << std::setw(18) << "  height:" << std::setw(8) << YELLOW << current_height_ << RESET
              << "  range:" << std::setw(8) << CYAN << min_height_ << RESET << " - " << CYAN
              << max_height_ << RESET << std::endl;
    if (spin_ang_vel_z_ != 0.0) {
      std::cout << "  b: spin " << (spin_active_ ? "ON" : "OFF") << "  ("
                << spin_ang_vel_z_ << " rad/s)" << std::endl;
    }

    // 状态机显示（来自控制器 current_state 话题）
    const char* state_names[] = {"IDLE", "RECOVERY", "PREPARE", "RL", "JUMP80", "HOLEPASS", "JUMP55"};
    std::cout << std::setw(18) << "  state:" << std::setw(8);
    if (display_state_id_ >= 0 && display_state_id_ <= 6) {
      std::cout << GREEN << state_names[display_state_id_] << RESET;
    } else {
      std::cout << CYAN << "—" << RESET;
    }
    std::cout << "  (0/1/2/3)" << std::endl;

    std::cout << std::endl;
    std::cout.flush();
  }

  void keyboardInputLoop() {
    // Check if stdin is a terminal
    if (!isatty(STDIN_FILENO)) {
      RCLCPP_ERROR(this->get_logger(),
                   "stdin is not a terminal! Please run this node in a terminal.");
      return;
    }

    // Save terminal settings
    struct termios old_termios;
    if (tcgetattr(STDIN_FILENO, &old_termios) != 0) {
      RCLCPP_ERROR(this->get_logger(), "Failed to get terminal attributes: %s", strerror(errno));
      return;
    }
    old_termios_ = old_termios;
    old_termios_set_ = true;

    // Set terminal to raw mode
    struct termios new_termios = old_termios;
    new_termios.c_lflag &= ~(ICANON | ECHO);
    new_termios.c_cc[VMIN] = 0;
    new_termios.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSANOW, &new_termios) != 0) {
      RCLCPP_ERROR(this->get_logger(), "Failed to set terminal to raw mode: %s", strerror(errno));
      return;
    }

    // Set stdin to non-blocking
    int flags = fcntl(STDIN_FILENO, F_GETFL);
    if (flags == -1) {
      RCLCPP_ERROR(this->get_logger(), "Failed to get file flags: %s", strerror(errno));
      restoreTerminal();
      return;
    }
    if (fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK) == -1) {
      RCLCPP_ERROR(this->get_logger(), "Failed to set non-blocking mode: %s", strerror(errno));
      restoreTerminal();
      return;
    }

    RCLCPP_INFO(this->get_logger(), "Keyboard input loop started. Waiting for input...");

    char buffer[1];  // Buffer to read multiple characters at once
    while (rclcpp::ok() && running_) {
      // Read all available characters in the buffer to handle simultaneous key presses
      // Use a larger buffer to read multiple characters in one call
      ssize_t bytes_read = read(STDIN_FILENO, buffer, sizeof(buffer));

      if (bytes_read > 0) {
        // Process all characters read in this batch
        for (ssize_t i = 0; i < bytes_read; ++i) {
          processKeyInput(buffer[i]);
        }
      } else if (bytes_read < 0) {
        // Check if it's just EAGAIN/EWOULDBLOCK (expected for non-blocking I/O)
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
          RCLCPP_WARN(this->get_logger(), "Error reading from stdin: %s", strerror(errno));
        }
      }
      // No sleep or very short sleep for maximum responsiveness
      // The non-blocking read will return immediately if no data is available
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Restore terminal settings
    restoreTerminal();
  }

  void processKeyInput(char c) {
    std::lock_guard<std::mutex> lock(cmd_mutex_);

    if ((c == 'b' || c == 'B') && spin_ang_vel_z_ != 0.0) {
      if (x_display_) {
        // A terminal press is buffered even if it falls between timer ticks.
        // Use X11 to rearm on release and ignore auto-repeat while held.
        if (!spin_key_down_) {
          toggleSpin();
          spin_key_down_ = true;
        }
      } else {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_spin_key_ >= std::chrono::milliseconds(700)) {
          toggleSpin();
        }
        last_spin_key_ = now;
      }
      return;
    }
    if (c == 'j' || c == 'J') {
      const auto now = std::chrono::steady_clock::now();
      if (high_tuck_key_armed_) {
        low_posture_active_ = false;
        publishStateCommand(6);
        high_tuck_key_armed_ = false;
        high_tuck_key_down_ = true;
      }
      last_high_tuck_key_ = now;
      return;
    }
    if (c == 'k' || c == 'K') {
      low_posture_active_ = !low_posture_active_;
      publishStateCommand(low_posture_active_ ? 5 : 3);
      RCLCPP_INFO(this->get_logger(), "Low posture mode: %s",
                  low_posture_active_ ? "ON (fixed posture, no RL)" : "OFF (RL)");
      return;
    }
    const bool high_tuck_height_controlled =
        high_tuck_phase_ == HighTuckPhase::Lowering ||
        high_tuck_phase_ == HighTuckPhase::Raising;
    if (high_tuck_height_controlled && std::strchr("tTgG", c)) {
      return;
    }
    if (spin_active_ && c != '\0' && std::strchr("wWsSaAdD ", c)) {
      if (spin_gimbal_yaw_pub_) {
        if (c == 'a' || c == 'A') {
          pressed_keys_['a'] = std::chrono::steady_clock::now();
        } else if (c == 'd' || c == 'D') {
          pressed_keys_['d'] = std::chrono::steady_clock::now();
        }
      }
      return;
    }

    if (control_mode_ == 0) {
      // Mode 0: step mode.
      switch (c) {
        // Forward/Backward
        case 'w':
        case 'W':
          current_lin_vel_x_ = std::min(current_lin_vel_x_ + lin_vel_x_step_, max_lin_vel_x_);
          break;
        case 's':
        case 'S':
          current_lin_vel_x_ = std::max(current_lin_vel_x_ - lin_vel_x_step_, -max_lin_vel_x_);
          break;

        // Angular velocity (turn left/right)
        case 'a':
        case 'A':
          current_ang_vel_z_ = std::min(current_ang_vel_z_ + ang_vel_z_step_, max_ang_vel_z_);
          break;
        case 'd':
        case 'D':
          current_ang_vel_z_ = std::max(current_ang_vel_z_ - ang_vel_z_step_, -max_ang_vel_z_);
          break;

        // Height control
        case 't':
        case 'T':
          current_height_ = std::min(current_height_ + height_step_, max_height_);
          break;
        case 'g':
        case 'G':
          current_height_ = std::max(current_height_ - height_step_, min_height_);
          break;

        // Stop all motion
        case ' ':
          current_lin_vel_x_ = 0.0;
          current_ang_vel_z_ = 0.0;
          publishStateCommand(4);
          break;
        // Reset height
        case 'r':
        case 'R':
          current_height_ = default_height_;
          break;

        // State machine: 0=IDLE, 1=RECOVERY, 2=PREPARE, 3=RL
        case '0':
          publishStateCommand(0);
          break;
        case '1':
          publishStateCommand(1);
          break;
        case '2':
          publishStateCommand(2);
          break;
        case '3':
          low_posture_active_ = false;
          publishStateCommand(3);
          break;

        // Put MuJoCo into a training-like forward/backward fall and enter recovery.
        case 'p':
        case 'P':
          publishRandomRecoveryPose();
          break;

        case 'i':
        case 'I':
          publishAirbornePose();
          break;

        // Exit
        case 'x':
        case 'X':
          RCLCPP_INFO(this->get_logger(), "Exiting...");
          running_ = false;
          rclcpp::shutdown();
          break;
      }
    } else {
      // Mode 1: Continuous mode (update key state)
      auto now = std::chrono::steady_clock::now();

      // Update the timestamp for the pressed key
      // This allows multiple keys to be pressed simultaneously
      switch (c) {
        // Forward/Backward
        case 'w':
        case 'W':
          pressed_keys_['w'] = now;
          // Don't remove other keys - allow simultaneous presses
          break;
        case 's':
        case 'S':
          pressed_keys_['s'] = now;
          // Don't remove other keys - allow simultaneous presses
          break;

        // Angular velocity (turn left/right)
        case 'a':
        case 'A':
          pressed_keys_['a'] = now;
          // Don't remove other keys - allow simultaneous presses
          break;
        case 'd':
        case 'D':
          pressed_keys_['d'] = now;
          // Don't remove other keys - allow simultaneous presses
          break;

        // Height control (always uses step mode, regardless of control_mode)
        case 't':
        case 'T':
          if (height_rate_in_continuous_mode_ > 0.0) {
            pressed_keys_['t'] = now;
          } else {
            current_height_ = std::min(current_height_ + height_step_, max_height_);
          }
          break;
        case 'g':
        case 'G':
          if (height_rate_in_continuous_mode_ > 0.0) {
            pressed_keys_['g'] = now;
          } else {
            current_height_ = std::max(current_height_ - height_step_, min_height_);
          }
          break;

        // Stop all motion
        case ' ':
          current_lin_vel_x_ = 0.0;
          current_ang_vel_z_ = 0.0;
          pressed_keys_.clear();
          publishStateCommand(4);
          break;

        // Reset height
        case 'r':
        case 'R':
          current_height_ = default_height_;
          break;

        // State machine: 0=IDLE, 1=RECOVERY, 2=PREPARE, 3=RL
        case '0':
          publishStateCommand(0);
          break;
        case '1':
          publishStateCommand(1);
          break;
        case '2':
          publishStateCommand(2);
          break;
        case '3':
          publishStateCommand(3);
          break;

        // Put MuJoCo into a training-like forward/backward fall and enter recovery.
        case 'p':
        case 'P':
          publishRandomRecoveryPose();
          break;

        case 'i':
        case 'I':
          publishAirbornePose();
          break;

        // Exit
        case 'x':
        case 'X':
          RCLCPP_INFO(this->get_logger(), "Exiting...");
          running_ = false;
          rclcpp::shutdown();
          break;
      }
    }
  }

  void currentStateCallback(const std_msgs::msg::Int32::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    display_state_id_ = msg->data;
    if (display_state_id_ != 3 && spin_active_) {
      toggleSpin();
    }
  }

  void baseStateCallback(const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
    if (!msg || msg->data.size() < 2 || !std::isfinite(msg->data[0]) ||
        !std::isfinite(msg->data[1])) {
      return;
    }
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(cmd_mutex_);
    const double height = msg->data[0];
    const double vertical_speed = msg->data[1];
    if (base_state_received_) {
      const double dt = std::chrono::duration<double>(now - base_state_time_).count();
      if (dt > 1.0e-5 && dt < 0.1) {
        const double raw_slope = (vertical_speed - base_vertical_speed_) / dt;
        constexpr double kSlopeFilterTimeConstant = 0.04;
        const double alpha = dt / (kSlopeFilterTimeConstant + dt);
        base_vertical_speed_slope_ += alpha * (raw_slope - base_vertical_speed_slope_);
      }
    }
    base_height_ = height;
    base_vertical_speed_ = vertical_speed;
    base_state_time_ = now;
    base_state_received_ = true;
  }

  void startHighTuckSequence(const std::chrono::steady_clock::time_point& now) {
    if (high_tuck_phase_ != HighTuckPhase::Idle &&
        high_tuck_phase_ != HighTuckPhase::Complete) {
      RCLCPP_INFO(this->get_logger(), "High-tuck sequence is already running");
      return;
    }
    if (!base_state_received_ || now - base_state_time_ > std::chrono::milliseconds(100)) {
      RCLCPP_WARN(this->get_logger(),
                  "High-tuck sequence not started: MuJoCo base height/velocity telemetry is unavailable");
      return;
    }
    high_tuck_phase_ = high_tuck_start_direct_ ? HighTuckPhase::Raising : HighTuckPhase::Lowering;
    high_tuck_phase_started_ = now;
    high_tuck_height_samples_ = 0;
    high_tuck_rising_seen_ = false;
    high_tuck_negative_slope_ticks_ = 0;
    base_vertical_speed_slope_ = 0.0;
    if (high_tuck_start_direct_) {
      current_height_ = high_tuck_raise_height_;
      RCLCPP_INFO(this->get_logger(),
                  "High-tuck sequence started: target %.3f m immediately; tuck at upward-speed peak",
                  high_tuck_raise_height_);
    } else {
      current_height_ = high_tuck_lower_height_;
      RCLCPP_INFO(this->get_logger(),
                  "High-tuck sequence started: target %.3f m, wait for measured height 0.18±0.005 m",
                  high_tuck_lower_height_);
    }
  }

  void updateHighTuckSequence(const std::chrono::steady_clock::time_point& now) {
    if (high_tuck_phase_ == HighTuckPhase::Idle ||
        high_tuck_phase_ == HighTuckPhase::Complete) {
      return;
    }
    if (!base_state_received_ || now - base_state_time_ > std::chrono::milliseconds(100)) {
      high_tuck_phase_ = HighTuckPhase::Complete;
      high_tuck_height_samples_ = 0;
      RCLCPP_WARN(this->get_logger(),
                  "High-tuck sequence aborted: MuJoCo base state telemetry became stale");
      return;
    }

    const double phase_elapsed = std::chrono::duration<double>(now - high_tuck_phase_started_).count();
    if (high_tuck_phase_ == HighTuckPhase::Lowering) {
      current_height_ = high_tuck_lower_height_;
      if (std::abs(base_height_ - 0.18) <= 0.005) {
        ++high_tuck_height_samples_;
      } else {
        high_tuck_height_samples_ = 0;
      }
      if (high_tuck_height_samples_ >= 3) {
        high_tuck_phase_ = HighTuckPhase::Raising;
        high_tuck_phase_started_ = now;
        high_tuck_height_samples_ = 0;
        high_tuck_rising_seen_ = false;
        high_tuck_negative_slope_ticks_ = 0;
        base_vertical_speed_slope_ = 0.0;
        current_height_ = high_tuck_raise_height_;
        RCLCPP_INFO(this->get_logger(),
                    "Measured base height reached 0.18±0.005 m for 3 updates; raising target set to %.3f m",
                    high_tuck_raise_height_);
      } else if (phase_elapsed > 5.0) {
        high_tuck_phase_ = HighTuckPhase::Complete;
        RCLCPP_WARN(this->get_logger(),
                    "High-tuck sequence stopped: measured base height did not reach 0.18±0.005 m within 5 s");
      }
      return;
    }

    current_height_ = high_tuck_raise_height_;
    if (base_vertical_speed_slope_ > 0.15 && base_vertical_speed_ > 0.05) {
      high_tuck_rising_seen_ = true;
      high_tuck_negative_slope_ticks_ = 0;
    } else if (high_tuck_rising_seen_ && base_vertical_speed_slope_ < -0.15 &&
               base_vertical_speed_ > 0.10) {
      ++high_tuck_negative_slope_ticks_;
    } else if (base_vertical_speed_slope_ >= 0.0) {
      high_tuck_negative_slope_ticks_ = 0;
    }

    if (high_tuck_negative_slope_ticks_ >= 3) {
      high_tuck_phase_ = HighTuckPhase::Complete;
      current_height_ = high_tuck_final_height_;
      RCLCPP_INFO(this->get_logger(),
                  "Peak upward speed detected (vertical-speed slope turned negative); tuck target set to %.3f m",
                  high_tuck_final_height_);
    } else if (phase_elapsed > 5.0) {
      high_tuck_phase_ = HighTuckPhase::Complete;
      current_height_ = high_tuck_final_height_;
      RCLCPP_WARN(this->get_logger(),
                  "High-tuck sequence timed out before detecting the upward-speed peak; target set to %.3f m",
                  high_tuck_final_height_);
    }
  }

  void toggleSpin() {
    if (!spin_active_ && display_state_id_ != 3) {
      return;
    }
    spin_active_ = !spin_active_;
    current_lin_vel_x_ = current_ang_vel_z_ = 0.0;
    current_spin_ang_vel_z_ = 0.0;
    pressed_keys_.clear();
  }

  void publishStateCommand(int32_t state_id) {
    if (state_id != 3 && spin_active_) {
      toggleSpin();
    }
    if (state_cmd_pub_) {
      std_msgs::msg::Int32 msg;
      msg.data = state_id;
      state_cmd_pub_->publish(msg);
      const char* names[] = {"IDLE", "RECOVERY", "PREPARE", "RL", "JUMP80", "HOLEPASS", "JUMP55"};
      RCLCPP_INFO(this->get_logger(), "State command: %d (%s)", state_id,
                  (state_id >= 0 && state_id <= 6) ? names[state_id] : "?");
    }
  }

  void publishRandomRecoveryPose() {
    if (random_pose_pub_) {
      random_pose_pub_->publish(std_msgs::msg::Empty{});
      RCLCPP_INFO(this->get_logger(),
                  "Random recovery pose requested; entering RECOVERY state");
    }
    publishStateCommand(1);
  }

  void publishAirbornePose() {
    if (!airborne_pose_pub_) {
      return;
    }
    airborne_pose_pub_->publish(std_msgs::msg::Empty{});
    RCLCPP_INFO(this->get_logger(),
                "Isaac-style airborne pose requested; MuJoCo will re-enter normal RL mode");
  }

  void updateCommands() {
    std::lock_guard<std::mutex> lock(cmd_mutex_);

    auto now = std::chrono::steady_clock::now();
    auto dt = std::min(0.1, std::chrono::duration<double>(now - last_update_time_).count());
    last_update_time_ = now;

    // Key timeout: if a key hasn't been updated in 500ms, consider it released
    // Increased timeout to handle key repeat delays better
    auto timeout_threshold = now - std::chrono::milliseconds(500);
    if (!x_display_ && !high_tuck_key_armed_ &&
        now - last_high_tuck_key_ > std::chrono::milliseconds(500)) {
      high_tuck_key_armed_ = true;
    }

    if (x_display_) {
      Window focus;
      int revert_to;
      XGetInputFocus(x_display_, &focus, &revert_to);
      if (focus != keyboard_focus_) {
        spin_key_down_ = true;
        space_key_down_ = false;
        pressed_keys_.clear();
        if (!spin_active_) {
          if (control_mode_ == 1) {
            current_lin_vel_x_ = current_ang_vel_z_ = 0.0;
            pressed_keys_.clear();
          }
          return;
        }
      } else {
        char keymap[32];
        XQueryKeymap(x_display_, keymap);
        const auto down = [&](KeySym symbol) {
          const KeyCode code = XKeysymToKeycode(x_display_, symbol);
          return code != 0 &&
                 (static_cast<unsigned char>(keymap[code / 8]) & (1u << (code % 8)));
        };
        if (spin_key_down_ && !down(XK_b)) {
          spin_key_down_ = false;
        }
        if (high_tuck_key_down_ && !down(XK_j)) {
          high_tuck_key_down_ = false;
          high_tuck_key_armed_ = true;
        }
        if (low_posture_key_down_ && !down(XK_k)) {
          low_posture_key_down_ = false;
        }
        if (!spin_active_ && down(XK_k) && !low_posture_key_down_) {
          low_posture_active_ = !low_posture_active_;
          publishStateCommand(low_posture_active_ ? 5 : 3);
          low_posture_key_down_ = true;
          return;
        }
        if (!spin_active_ && down(XK_j) && high_tuck_key_armed_) {
          current_lin_vel_x_ = current_ang_vel_z_ = 0.0;
          pressed_keys_.clear();
          low_posture_active_ = false;
          publishStateCommand(6);
          high_tuck_key_armed_ = false;
          high_tuck_key_down_ = true;
          return;
        }
        const bool space_pressed = down(XK_space);
        if (!space_pressed) {
          space_key_down_ = false;
        }
        if (!spin_active_ && space_pressed) {
          current_lin_vel_x_ = current_ang_vel_z_ = 0.0;
          pressed_keys_.clear();
          if (!space_key_down_) {
            publishStateCommand(4);
            space_key_down_ = true;
          }
          return;
        }
        if ((!spin_active_ && control_mode_ == 1) || (spin_active_ && spin_gimbal_yaw_pub_)) {
          std::vector<char> tracked_keys{'w', 's', 'a', 'd'};
          if (height_rate_in_continuous_mode_ > 0.0) {
            tracked_keys.insert(tracked_keys.end(), {'t', 'g'});
          }
          for (char key : tracked_keys) {
            if (down(static_cast<KeySym>(key))) {
              pressed_keys_[key] = now;
            } else {
              pressed_keys_.erase(key);
            }
          }
        }
      }
    }

    if (spin_active_) {
      current_lin_vel_x_ = 0.0;
      const double max_change = std::max(0.0, ang_vel_z_rate_) * dt;
      current_spin_ang_vel_z_ +=
          std::clamp(spin_ang_vel_z_ - current_spin_ang_vel_z_, -max_change, max_change);
      if (!spin_gimbal_yaw_pub_) {
        return;
      }
    }
    if (!spin_active_ && control_mode_ != 1) {
      return;
    }

    if (use_rate_in_continuous_mode_) {
      // Mode 1a: Rate-based (gradual change)
      // Update lin_vel_x
      bool w_active =
          pressed_keys_.find('w') != pressed_keys_.end() && pressed_keys_['w'] > timeout_threshold;
      bool s_active =
          pressed_keys_.find('s') != pressed_keys_.end() && pressed_keys_['s'] > timeout_threshold;

      if (spin_active_) {
        current_lin_vel_x_ = 0.0;
      } else if (w_active && !s_active) {
        current_lin_vel_x_ = std::min(current_lin_vel_x_ + lin_vel_x_rate_ * dt, max_lin_vel_x_);
      } else if (s_active && !w_active) {
        current_lin_vel_x_ = std::max(current_lin_vel_x_ - lin_vel_x_rate_ * dt, -max_lin_vel_x_);
      } else {
        // Decay to zero - key is either not pressed or has timed out
        if (current_lin_vel_x_ > 0) {
          current_lin_vel_x_ = std::max(0.0, current_lin_vel_x_ - lin_vel_x_decel_ * dt);
        } else if (current_lin_vel_x_ < 0) {
          current_lin_vel_x_ = std::min(0.0, current_lin_vel_x_ + lin_vel_x_decel_ * dt);
        }
      }

      // Update ang_vel_z
      bool a_active =
          pressed_keys_.find('a') != pressed_keys_.end() && pressed_keys_['a'] > timeout_threshold;
      bool d_active =
          pressed_keys_.find('d') != pressed_keys_.end() && pressed_keys_['d'] > timeout_threshold;

      if (a_active && !d_active) {
        current_ang_vel_z_ = std::min(current_ang_vel_z_ + ang_vel_z_rate_ * dt, max_ang_vel_z_);
      } else if (d_active && !a_active) {
        current_ang_vel_z_ = std::max(current_ang_vel_z_ - ang_vel_z_rate_ * dt, -max_ang_vel_z_);
      } else if (gimbal_motion_cmd_pub_) {
        // The simulator plans the gimbal stop from its measured speed.
        current_ang_vel_z_ = 0.0;
      } else {
        // Decay to zero
        if (current_ang_vel_z_ > 0) {
          current_ang_vel_z_ = std::max(0.0, current_ang_vel_z_ - ang_vel_z_decel_ * dt);
        } else if (current_ang_vel_z_ < 0) {
          current_ang_vel_z_ = std::min(0.0, current_ang_vel_z_ + ang_vel_z_decel_ * dt);
        }
      }
    } else {
      // Mode 1b: Instant max speed (no rate)
      // Update lin_vel_x
      bool w_active =
          pressed_keys_.find('w') != pressed_keys_.end() && pressed_keys_['w'] > timeout_threshold;
      bool s_active =
          pressed_keys_.find('s') != pressed_keys_.end() && pressed_keys_['s'] > timeout_threshold;

      if (spin_active_) {
        current_lin_vel_x_ = 0.0;
      } else if (w_active) {
        current_lin_vel_x_ = max_lin_vel_x_;
      } else if (s_active) {
        current_lin_vel_x_ = -max_lin_vel_x_;
      } else {
        current_lin_vel_x_ = 0.0;
      }

      // Update ang_vel_z
      bool a_active =
          pressed_keys_.find('a') != pressed_keys_.end() && pressed_keys_['a'] > timeout_threshold;
      bool d_active =
          pressed_keys_.find('d') != pressed_keys_.end() && pressed_keys_['d'] > timeout_threshold;

      if (a_active) {
        current_ang_vel_z_ = max_ang_vel_z_;
      } else if (d_active) {
        current_ang_vel_z_ = -max_ang_vel_z_;
      } else {
        current_ang_vel_z_ = 0.0;
      }
    }

    updateHighTuckSequence(now);
    const bool high_tuck_active = high_tuck_phase_ == HighTuckPhase::Lowering ||
                                  high_tuck_phase_ == HighTuckPhase::Raising;
    if (height_rate_in_continuous_mode_ > 0.0 && !high_tuck_active) {
      const bool t_active = pressed_keys_.find('t') != pressed_keys_.end() &&
                            pressed_keys_['t'] > timeout_threshold;
      const bool g_active = pressed_keys_.find('g') != pressed_keys_.end() &&
                            pressed_keys_['g'] > timeout_threshold;
      if (t_active && !g_active) {
        current_height_ = std::min(
            current_height_ + height_rate_in_continuous_mode_ * dt, max_height_);
      } else if (g_active && !t_active) {
        current_height_ = std::max(
            current_height_ - height_rate_in_continuous_mode_ * dt, min_height_);
      }
    }
  }

  void publishCommands() {
    std::lock_guard<std::mutex> lock(cmd_mutex_);

    // Publish motion command
    auto twist_msg = geometry_msgs::msg::Twist();
    twist_msg.linear.x = current_lin_vel_x_;
    twist_msg.angular.z = spin_active_ ? current_spin_ang_vel_z_ : current_ang_vel_z_;
    if (gimbal_motion_cmd_pub_) {
      if (spin_active_) {
        spin_motion_cmd_pub_->publish(twist_msg);
        std_msgs::msg::Float64 yaw_command;
        yaw_command.data = current_ang_vel_z_;
        spin_gimbal_yaw_pub_->publish(yaw_command);
      } else {
        gimbal_motion_cmd_pub_->publish(twist_msg);
      }
    } else {
      motion_cmd_pub_->publish(twist_msg);
    }

    // Publish height command
    auto height_msg = std_msgs::msg::Float64();
    height_msg.data = current_height_;
    height_cmd_pub_->publish(height_msg);

    // Update display with current command values
    printStatus();
  }

  void restoreTerminal() {
    if (old_termios_set_) {
      tcsetattr(STDIN_FILENO, TCSANOW, &old_termios_);
      int flags = fcntl(STDIN_FILENO, F_GETFL);
      fcntl(STDIN_FILENO, F_SETFL, flags & ~O_NONBLOCK);
    }
  }

  // Publishers
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr motion_cmd_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr gimbal_motion_cmd_pub_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr spin_motion_cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr spin_gimbal_yaw_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr height_cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr state_cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr random_pose_pub_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr airborne_pose_pub_;
  // Subscriber for current state display
  rclcpp::Subscription<std_msgs::msg::Int32>::SharedPtr current_state_sub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr base_state_sub_;

  // Timer
  rclcpp::TimerBase::SharedPtr publish_timer_;
  rclcpp::TimerBase::SharedPtr update_timer_;

  // Command values
  double current_lin_vel_x_;
  double current_ang_vel_z_;
  double current_spin_ang_vel_z_{0.0};
  double current_height_;
  int32_t display_state_id_;  // 当前状态显示：-1 未收到，0 IDLE，1 RECOVERY，2 PREPARE，3 RL

  enum class HighTuckPhase { Idle, Lowering, Raising, Tucking, Complete };
  HighTuckPhase high_tuck_phase_{HighTuckPhase::Idle};
  std::chrono::steady_clock::time_point high_tuck_phase_started_{};
  std::chrono::steady_clock::time_point last_high_tuck_key_{};
  double base_height_{0.0};
  double base_vertical_speed_{0.0};
  double base_vertical_speed_slope_{0.0};
  std::chrono::steady_clock::time_point base_state_time_{};
  int high_tuck_height_samples_{0};
  int high_tuck_negative_slope_ticks_{0};
  bool base_state_received_{false};
  bool high_tuck_rising_seen_{false};
  bool high_tuck_key_armed_{true};
  bool high_tuck_key_down_{false};
  bool low_posture_key_down_{false};
  bool low_posture_active_{false};
  bool space_key_down_{false};

  // Parameters
  int control_mode_;  // 0: step mode, 1: continuous mode
  double lin_vel_x_step_;
  double ang_vel_z_step_;
  double height_step_;
  double height_rate_in_continuous_mode_;
  bool enable_high_tuck_sequence_{false};
  bool high_tuck_start_direct_{false};
  double high_tuck_lower_height_{0.16};
  double high_tuck_raise_height_{0.60};
  double high_tuck_final_height_{0.18};
  double max_lin_vel_x_;
  double max_ang_vel_z_;
  double spin_ang_vel_z_;
  double min_height_;
  double max_height_;
  double default_height_;
  double lin_vel_x_rate_;             // For continuous mode (m/s per second)
  double ang_vel_z_rate_;             // For continuous mode (rad/s per second)
  double lin_vel_x_decel_;
  double ang_vel_z_decel_;
  Display* x_display_{nullptr};
  Window keyboard_focus_{0};
  bool use_rate_in_continuous_mode_;  // For mode 1: true=use rate, false=instant max speed

  // Continuous mode state
  std::map<char, std::chrono::steady_clock::time_point> pressed_keys_;
  std::chrono::steady_clock::time_point last_update_time_;
  std::chrono::steady_clock::time_point last_spin_key_{};
  bool spin_key_down_{false};
  bool spin_active_{false};

  // Threading
  std::thread keyboard_thread_;
  std::atomic<bool> running_;
  std::mutex cmd_mutex_;

  // Terminal settings
  struct termios old_termios_;
  std::atomic<bool> old_termios_set_{false};
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<KeyboardTeleopNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
