#include "wheel_prbs_id.h"

#include <stddef.h>

volatile wheel_prbs_id_state_t wheel_prbs_id = {
    .compiled_enabled = HOLEPASS_WHEEL_PRBS_ID,
    .start_request = 0U,
    .stop_request = 0U,
    .wheel_select = WHEEL_PRBS_LEFT,
    .status = WHEEL_PRBS_IDLE,
    .amplitude_current = 0,
    .max_current = 0,
    .chip_period_ms = 20U,
    .ramp_ms = 500U,
    .duration_ms = 30000U,
};

static volatile uint8_t active;
static uint8_t sequence_bit;
static uint16_t sequence_timer;
static uint16_t lfsr = 0x7FFFU;
static int16_t left_command;
static int16_t right_command;
static uint8_t active_wheel;
static int16_t active_amplitude_current;
static int16_t active_max_current;
static uint16_t active_chip_period_ms;
static uint16_t active_ramp_ms;
static uint32_t active_duration_ms;

static void stop_with_status(wheel_prbs_status_t status)
{
    active = 0U;
    left_command = 0;
    right_command = 0;
    wheel_prbs_id.commanded_current = 0;
    wheel_prbs_id.status = (uint8_t)status;
}

static uint8_t config_valid(void)
{
    return (uint8_t)(wheel_prbs_id.wheel_select <= WHEEL_PRBS_RIGHT &&
                     wheel_prbs_id.amplitude_current > 0 &&
                     wheel_prbs_id.max_current > 0 &&
                     wheel_prbs_id.max_current <= 16384 &&
                     wheel_prbs_id.amplitude_current <= wheel_prbs_id.max_current &&
                     wheel_prbs_id.chip_period_ms >= 2U &&
                     wheel_prbs_id.duration_ms > (uint32_t)wheel_prbs_id.ramp_ms * 2UL);
}

static void sequence_advance(void)
{
    uint16_t feedback = (uint16_t)(((lfsr >> 14) ^ (lfsr >> 13)) & 1U);
    lfsr = (uint16_t)(((lfsr << 1) | feedback) & 0x7FFFU);
    if (lfsr == 0U)
    {
        lfsr = 0x7FFFU;
    }
    sequence_bit = (uint8_t)(lfsr & 1U);
}

void wheel_prbs_id_init(void)
{
    active = 0U;
    left_command = 0;
    right_command = 0;
    sequence_bit = 0U;
    sequence_timer = 0U;
    lfsr = 0x7FFFU;
    active_wheel = WHEEL_PRBS_LEFT;
    active_amplitude_current = 0;
    active_max_current = 0;
    active_chip_period_ms = 0U;
    active_ramp_ms = 0U;
    active_duration_ms = 0U;
    wheel_prbs_id.start_request = 0U;
    wheel_prbs_id.compiled_enabled = HOLEPASS_WHEEL_PRBS_ID;
    wheel_prbs_id.stop_request = 0U;
    wheel_prbs_id.status = WHEEL_PRBS_IDLE;
    wheel_prbs_id.elapsed_ms = 0U;
    wheel_prbs_id.sample_count = 0U;
    wheel_prbs_id.commanded_current = 0;
}

void wheel_prbs_id_update(const wheel_prbs_feedback_t *left,
                          const wheel_prbs_feedback_t *right,
                          uint8_t motor_feedback_ok)
{
    int32_t magnitude;
    int32_t scale_num = 1000;
    int32_t scale_den = 1000;

    if (left == NULL || right == NULL)
    {
        motor_feedback_ok = 0U;
    }
    if (left != NULL)
    {
        wheel_prbs_id.left_feedback_current = left->given_current;
        wheel_prbs_id.left_speed_rpm = left->speed_rpm;
        wheel_prbs_id.left_angle_rad = left->angle_rad;
    }
    if (right != NULL)
    {
        wheel_prbs_id.right_feedback_current = right->given_current;
        wheel_prbs_id.right_speed_rpm = right->speed_rpm;
        wheel_prbs_id.right_angle_rad = right->angle_rad;
    }

#if !HOLEPASS_WHEEL_PRBS_ID
    (void)motor_feedback_ok;
    stop_with_status(WHEEL_PRBS_IDLE);
    wheel_prbs_id.start_request = 0U;
    wheel_prbs_id.stop_request = 0U;
    return;
#else
    if (wheel_prbs_id.stop_request != 0U)
    {
        wheel_prbs_id.stop_request = 0U;
        wheel_prbs_id.start_request = 0U;
        stop_with_status(WHEEL_PRBS_STOPPED);
    }
    if (active != 0U)
    {
        wheel_prbs_id.start_request = 0U;
    }
    if (active == 0U && wheel_prbs_id.start_request != 0U)
    {
        wheel_prbs_id.start_request = 0U;
        if (motor_feedback_ok == 0U)
        {
            stop_with_status(WHEEL_PRBS_FAULT);
            return;
        }
        if (config_valid() == 0U)
        {
            stop_with_status(WHEEL_PRBS_BAD_CONFIG);
            return;
        }
        active = 1U;
        active_wheel = wheel_prbs_id.wheel_select;
        active_amplitude_current = wheel_prbs_id.amplitude_current;
        active_max_current = wheel_prbs_id.max_current;
        active_chip_period_ms = wheel_prbs_id.chip_period_ms;
        active_ramp_ms = wheel_prbs_id.ramp_ms;
        active_duration_ms = wheel_prbs_id.duration_ms;
        sequence_bit = 0U;
        sequence_timer = 0U;
        lfsr = 0x7FFFU;
        wheel_prbs_id.elapsed_ms = 0U;
        wheel_prbs_id.sample_count = 0U;
        wheel_prbs_id.status = WHEEL_PRBS_RUNNING;
    }
    if (active == 0U)
    {
        left_command = 0;
        right_command = 0;
        wheel_prbs_id.commanded_current = 0;
        return;
    }
    if (motor_feedback_ok == 0U)
    {
        stop_with_status(WHEEL_PRBS_FAULT);
        return;
    }

    wheel_prbs_id.elapsed_ms++;
    wheel_prbs_id.sample_count++;
    sequence_timer++;
    if (sequence_timer >= active_chip_period_ms)
    {
        sequence_timer = 0U;
        sequence_advance();
    }
    wheel_prbs_id.prbs_sign = sequence_bit != 0U ? 1 : -1;

    if (active_ramp_ms > 0U && wheel_prbs_id.elapsed_ms < active_ramp_ms)
    {
        scale_num = (int32_t)wheel_prbs_id.elapsed_ms;
        scale_den = (int32_t)active_ramp_ms;
    }
    else if (active_ramp_ms > 0U &&
             wheel_prbs_id.elapsed_ms > active_duration_ms - active_ramp_ms)
    {
        scale_num = (int32_t)(active_duration_ms - wheel_prbs_id.elapsed_ms);
        scale_den = (int32_t)active_ramp_ms;
    }
    magnitude = ((int32_t)active_amplitude_current * scale_num) / scale_den;
    if (magnitude > active_max_current)
    {
        magnitude = active_max_current;
    }
    wheel_prbs_id.commanded_current = (int16_t)(wheel_prbs_id.prbs_sign * magnitude);
    left_command = active_wheel == WHEEL_PRBS_LEFT ? wheel_prbs_id.commanded_current : 0;
    right_command = active_wheel == WHEEL_PRBS_RIGHT ? wheel_prbs_id.commanded_current : 0;

    if (wheel_prbs_id.elapsed_ms >= active_duration_ms)
    {
        stop_with_status(WHEEL_PRBS_COMPLETE);
    }
#endif
}

uint8_t wheel_prbs_id_is_active(void)
{
    return active;
}

int16_t wheel_prbs_id_left_command(void)
{
    return left_command;
}

int16_t wheel_prbs_id_right_command(void)
{
    return right_command;
}
