#ifndef HOLEPASS_HIP_DRIVE_H
#define HOLEPASS_HIP_DRIVE_H

#include <math.h>
#include <stdint.h>

/* V3 3000 轮训练配置。四髋默认位置均为零，位置命令允许 ±200°。 */
#define HIP_RL_ACTION_SCALE_RAD 0.5f
#define HIP_RL_TARGET_LIMIT_RAD 3.490658504f
#define HIP_RL_KP 120.0f
#define HIP_RL_KD 2.5f
#define HIP_RL_TORQUE_LIMIT_NM 40.0f

/* Profile 12 和 RL 共用零目标速度的 PD，误差与反馈均在机身坐标系。 */
static inline float hip_zero_speed_pd(float error_rad, float speed_rad_s, float kp, float kd)
{
    return kp * error_rad - kd * speed_rad_s;
}

/* 顺序为左后、左前、右后、右前。仅在力矩送到电机时转换右侧符号。
 * 返回 0 时调用者必须丢弃整组输出并撤销策略。 */
static inline uint8_t hip_policy_command(const float action[4], const float position[4],
                                         const float speed[4], float target[4], float motor_nm[4])
{
    for (unsigned i = 0; i < 4; ++i)
    {
        if (!isfinite(action[i]) || !isfinite(position[i]) || !isfinite(speed[i]))
            return 0;
        target[i] = fminf(HIP_RL_TARGET_LIMIT_RAD,
                          fmaxf(-HIP_RL_TARGET_LIMIT_RAD, HIP_RL_ACTION_SCALE_RAD * action[i]));
        /* 与训练和 MuJoCo 一致，有限行程关节按位置差控制，不折回另一方向。 */
        float tau = hip_zero_speed_pd(target[i] - position[i], speed[i], HIP_RL_KP, HIP_RL_KD);
        if (!isfinite(tau)) return 0;
        tau = fminf(HIP_RL_TORQUE_LIMIT_NM, fmaxf(-HIP_RL_TORQUE_LIMIT_NM, tau));
        motor_nm[i] = i < 2 ? tau : -tau;
    }
    return 1;
}

#endif
