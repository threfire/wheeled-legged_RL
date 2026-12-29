#pragma once

#include <cmath>
#include <cstddef>
#include <deque>

namespace mujoco_ros2_control {

// H 模型。每拍保留末端状态，MuJoCo 施加的是整拍力矩均值。
class DelayedFirstOrder {
 public:
  void reset() {
    history_.clear();
    end_ = 0.0;
  }

  double step(double command, double dt, double delay, double tau) {
    if (history_.empty() || dt != dt_) {
      dt_ = dt;
      const auto whole = static_cast<std::size_t>(std::floor(delay / dt));
      fraction_ = delay / dt - whole;
      ratio_ = tau / dt;
      first_ = -std::expm1(-fraction_ / ratio_);
      second_ = -std::expm1(-(1.0 - fraction_) / ratio_);
      history_.assign(whole + 2, 0.0);
      end_ = 0.0;
    }
    history_.pop_front();
    history_.push_back(command);
    const double prev = history_[0], now = history_[1], start = end_;
    end_ += first_ * (prev - end_);
    end_ += second_ * (now - end_);
    return now + fraction_ * (prev - now) - ratio_ * (end_ - start);
  }

 private:
  std::deque<double> history_;
  double dt_{0.0}, fraction_{0.0}, ratio_{0.0}, first_{0.0}, second_{0.0}, end_{0.0};
};

}  // namespace mujoco_ros2_control
