/**
 * @file hip_mech_drive.h
 * @brief 悬空、未装气弹簧时的单髋往返激励，供固件和离线回放共用。
 * @note 输入为机身系 rad、rad/s，输出为目标电机的机身系力矩 N·m。
 */
#ifndef HIP_MECH_DRIVE_H
#define HIP_MECH_DRIVE_H

#include <math.h>

/** @brief 半余弦收腿后反向，交替长短行程。调用方负责授权、时序与保护。 */
static inline float hip_mech_drive(unsigned axis, unsigned n, unsigned span, unsigned half,
                                   float stroke, float origin, float angle, float speed,
                                   float kp, float kd, float limit, float *target)
{
    /* CAN 01、02、03、04。悬空重力矩近似值，摩擦前馈用于换向，左前暂用估计值。 */
    static const float gravity[4] = {1.30f, -0.87f, 1.55f, -0.81f};
    static const float friction[4] = {1.55f, 1.65f, 1.85f, 1.35f};
    unsigned segment = n / half;
    float high = (segment & 2U) ? 0.80f : 1.0f;
    float start = (segment & 1U) ? high : (segment ? 0.22f : 0.0f);
    float end = (segment & 1U) ? 0.22f : high;
    float phase = 3.14159265f * (n % half) / half;
    float delta = stroke * (end - start);
    *target = origin + stroke * start + 0.5f * delta * (1.0f - cosf(phase));
    float velocity = 1570.79633f * delta * sinf(phase) / half;
    float feed = gravity[axis] + friction[axis] * velocity / (0.10f + fabsf(velocity));
    /* 右后驱动力矩反馈增益约 0.878，补偿后仍受用户授权幅值约束。 */
    float torque = feed + kp * (*target - angle) + kd * (velocity - speed);
    if (axis == 2U) torque /= 0.878f;
    /* 首尾 40 ms 渐入渐出，收尾段由上层直接给零。 */
    float ramp = fminf(1.0f, 0.025f * fminf((float)n, (float)(span - 1U - n)));
    return ramp * fmaxf(-limit, fminf(limit, torque));
}
#endif
