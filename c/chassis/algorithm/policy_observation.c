#include "policy_observation.h"

volatile policy_observation_t g_policy_observation;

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
