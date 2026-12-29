#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace mujoco_ros2_control {

// Holepass-v2 仿真轮端。速度环和电流响应按 1 ms 积分，动力学阻力由 MuJoCo 施加。
struct WheelSpeedDrive {
  bool enabled{false};
  double gain{}, decay{}, friction{}, pole{}, fraction{}, kp{}, ki{};
  double integral{}, filtered{};
  std::array<double, 4> history{};
  static constexpr double kt = .3 * (268. / 17.) / (3591. / 187.);
  static constexpr double to_rpm = 30. / 3.141592653589793;

  void reset() {
    history.fill(0.);
    integral = filtered = 0.;
  }

  double step(double target, double velocity, double dt) {
    const int count = static_cast<int>(std::round(dt * 1000.));
    if (count < 1 || std::abs(dt - count * .001) > 1.e-9) {
      throw std::invalid_argument("Wheel PI needs an integer number of milliseconds");
    }
    const double r = std::clamp(target, -150., 150.) * to_rpm;
    const double hold = (decay * r + friction * std::clamp(r / 5., -1., 1.)) / gain;
    double v = velocity * to_rpm, sum = 0.;
    for (int i = 0; i < count; ++i) {
      if (r == 0.) integral = 0.;
      const double error = r - v;
      const double request = hold + kp * error + ki * integral;
      if (r != 0. && !(std::abs(request) >= 20. && request * error > 0.)) {
        integral = std::clamp(integral + .001 * error, -.45 / ki, .45 / ki);
      }
      const double amps = std::round(std::clamp(request, -20., 20.) * 819.2) / 819.2;
      const double delayed = history[2] + fraction * (history[3] - history[2]);
      filtered = pole * filtered + (1. - pole) * delayed;
      history = {amps, history[0], history[1], history[2]};
      sum += filtered;
      const double acc = gain * filtered - decay * v;
      v += .001 * (acc - std::clamp(acc + 1000. * v, -friction, friction));
    }
    return kt * sum / count;
  }
};
}  // namespace mujoco_ros2_control
