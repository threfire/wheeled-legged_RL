#include "policy_observation.h"
#include <math.h>

volatile policy_observation_t g_policy_observation;

uint8_t policy_imu_from_ekf(const float gyro[3], const float q[4], float imu[6])
{
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    const float norm2 = w*w + x*x + y*y + z*z;
    if (!isfinite(norm2) || norm2 < 1.0e-6f ||
        !isfinite(gyro[0]) || !isfinite(gyro[1]) || !isfinite(gyro[2]))
        return 0U;

    /* X 前、Y 左、Z 上。直接计算 R(q)^T * (0, 0, -1)，消除 EKF 近似归一化误差。 */
    const float scale = 2.0f / norm2;
    for (unsigned i = 0; i < 3; ++i)
        imu[i] = 0.5f * gyro[i];
    imu[3] =  scale * (w*y - x*z);
    imu[4] = -scale * (w*x + y*z);
    imu[5] =  scale * (x*x + y*y) - 1.0f;
    return 1U;
}

void policy_observation_pack(const volatile policy_observation_t *source,
                             float packed[POLICY_OBSERVATION_COUNT])
{
    uint32_t index = 0U;

    packed[index++] = source->command_vx;
    packed[index++] = source->command_vy;
    packed[index++] = source->command_wz;
    packed[index++] = source->command_leg_length;
    for (uint32_t i = 0U; i < 3U; ++i)
    {
        packed[index++] = source->body_angular_velocity[i];
    }
    for (uint32_t i = 0U; i < 3U; ++i)
    {
        packed[index++] = source->projected_gravity[i];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        packed[index++] = source->leg_position[i];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        packed[index++] = source->motor_velocity[i];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        packed[index++] = source->previous_action[i];
    }
    for (uint32_t i = 0U; i < 5U; ++i)
    {
        packed[index++] = source->gait_phase[i];
    }
    packed[index++] = source->body_height_command;
    packed[index] = source->reserved;
}

void policy_observation_unpack(volatile policy_observation_t *destination,
                               const float packed[POLICY_OBSERVATION_COUNT])
{
    uint32_t index = 0U;

    destination->command_vx = packed[index++];
    destination->command_vy = packed[index++];
    destination->command_wz = packed[index++];
    destination->command_leg_length = packed[index++];
    for (uint32_t i = 0U; i < 3U; ++i)
    {
        destination->body_angular_velocity[i] = packed[index++];
    }
    for (uint32_t i = 0U; i < 3U; ++i)
    {
        destination->projected_gravity[i] = packed[index++];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        destination->leg_position[i] = packed[index++];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        destination->motor_velocity[i] = packed[index++];
    }
    for (uint32_t i = 0U; i < 6U; ++i)
    {
        destination->previous_action[i] = packed[index++];
    }
    for (uint32_t i = 0U; i < 5U; ++i)
    {
        destination->gait_phase[i] = packed[index++];
    }
    destination->body_height_command = packed[index++];
    destination->reserved = packed[index];
}
