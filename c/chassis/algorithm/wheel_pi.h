#ifndef HOLEPASS_WHEEL_PI_H
#define HOLEPASS_WHEEL_PI_H

#include "wheel_predict.h"

typedef struct { float integral; } WheelPI;

/* 策略速度环，1 ms 一次。仅在接口处转换原始电机方向，内部使用轮端 rpm。
 * 实机已有电流环和机械阻力，不能再叠加仿真的电流延迟或摩擦。 */
static inline int16_t wheel_pi_command(WheelPI *state, uint8_t right, float action, float raw_rad_s)
{
    if (!isfinite(action) || !isfinite(raw_rad_s)) {
        state->integral = 0.0f;
        return 0;
    }
    const WheelFit *p = wheel_fit(right);
    const float direction = right ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR;
    const float kp = right ? 0.15f : 0.16f;
    const float ki = right ? 2.25f : 2.4f;
    const float rpm = 30.0f / 3.14159265f;
    const float target = fminf(150.0f, fmaxf(-150.0f, 10.0f * action)) * rpm;
    const float error = target - direction * raw_rad_s * rpm;
    const float sign = fminf(1.0f, fmaxf(-1.0f, target / 5.0f));
    const float hold = (p->decay * target + p->friction * sign) / p->gain;
    if (target == 0.0f) state->integral = 0.0f;
    const float current = hold + kp * error + ki * state->integral;
    if (target != 0.0f && !(fabsf(current) >= 20.0f && current * error > 0.0f)) {
        const float bound = 0.45f / ki;
        state->integral = fminf(bound, fmaxf(-bound, state->integral + 0.001f * error));
    }
    return (int16_t)roundf(direction * WHEEL_COUNTS_PER_A * fminf(20.0f, fmaxf(-20.0f, current)));
}

#endif
