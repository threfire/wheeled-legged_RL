#ifndef WHEEL_PRBS_ID_H
#define WHEEL_PRBS_ID_H

#include <stdint.h>

#ifndef HOLEPASS_WHEEL_PRBS_ID
#define HOLEPASS_WHEEL_PRBS_ID 0
#endif

typedef enum
{
    WHEEL_PRBS_IDLE = 0,
    WHEEL_PRBS_RUNNING = 1,
    WHEEL_PRBS_COMPLETE = 2,
    WHEEL_PRBS_STOPPED = 3,
    WHEEL_PRBS_FAULT = 4,
    WHEEL_PRBS_BAD_CONFIG = 5
} wheel_prbs_status_t;

typedef enum
{
    WHEEL_PRBS_LEFT = 0,
    WHEEL_PRBS_RIGHT = 1
} wheel_prbs_select_t;

/* Hardware-independent feedback snapshot. Map any motor driver into this type. */
typedef struct
{
    int16_t given_current;
    int16_t speed_rpm;
    float angle_rad;
} wheel_prbs_feedback_t;

/* ChipView-visible control and telemetry. Current uses the CAN motor command
 * units. Speed is rpm and angle is the accumulated feedback angle in radians. */
typedef struct
{
    volatile uint8_t compiled_enabled;
    volatile uint8_t start_request;
    volatile uint8_t stop_request;
    volatile uint8_t wheel_select;
    volatile uint8_t status;
    volatile int16_t amplitude_current;
    volatile int16_t max_current;
    volatile uint16_t chip_period_ms;
    volatile uint16_t ramp_ms;
    volatile uint32_t duration_ms;
    volatile uint32_t elapsed_ms;
    volatile uint32_t sample_count;
    volatile int16_t prbs_sign;
    volatile int16_t commanded_current;
    volatile int16_t left_feedback_current;
    volatile int16_t right_feedback_current;
    volatile int16_t left_speed_rpm;
    volatile int16_t right_speed_rpm;
    volatile float left_angle_rad;
    volatile float right_angle_rad;
} wheel_prbs_id_state_t;

extern volatile wheel_prbs_id_state_t wheel_prbs_id;

void wheel_prbs_id_init(void);
void wheel_prbs_id_update(const wheel_prbs_feedback_t *left_measure,
                          const wheel_prbs_feedback_t *right_measure,
                          uint8_t motor_feedback_ok);
uint8_t wheel_prbs_id_is_active(void);
int16_t wheel_prbs_id_left_command(void);
int16_t wheel_prbs_id_right_command(void);
#endif
