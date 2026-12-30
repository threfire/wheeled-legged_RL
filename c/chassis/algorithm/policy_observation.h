#ifndef HOLEPASSLEG_V2_POLICY_OBSERVATION_H
#define HOLEPASSLEG_V2_POLICY_OBSERVATION_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define POLICY_OBSERVATION_COUNT 35U

/**
 * @brief Holepass-leg v2 策略观测，字段按训练输入语义分组。
 *
 * 通过 g_policy_observation 可在调试器中直接查看当前输入。
 * pack/unpack 负责与策略规定的 35 维顺序互转。
 */
typedef struct
{
    float command_vx;                    /* 0 */
    float command_vy;                    /* 1 */
    float command_wz;                    /* 2 */
    float command_leg_length;            /* 3 */
    float body_angular_velocity[3];      /* 4..6 */
    float projected_gravity[3];          /* 7..9 */
    float leg_position[6];               /* 10..15 */
    float motor_velocity[6];              /* 16..21 */
    float previous_action[6];             /* 22..27 */
    float gait_phase[5];                 /* 28..32 */
    float body_height_command;           /* 33 */
    float reserved;                      /* 34 */
} policy_observation_t;

extern volatile policy_observation_t g_policy_observation;

/* 输出 obs[4:10]。本次安装下 EKF 轴与机身一致，四元数按 w,x,y,z 排列。 */
uint8_t policy_imu_from_ekf(const float gyro[3], const float q[4], float imu[6]);

void policy_observation_pack(const volatile policy_observation_t *source,
                             float packed[POLICY_OBSERVATION_COUNT]);
void policy_observation_unpack(volatile policy_observation_t *destination,
                               const float packed[POLICY_OBSERVATION_COUNT]);

#ifdef __cplusplus
}
#endif

#endif
