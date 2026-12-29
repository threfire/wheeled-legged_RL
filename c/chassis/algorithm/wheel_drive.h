#ifndef WHEEL_DRIVE_H
#define WHEEL_DRIVE_H

#include <math.h>
#include <stdint.h>

#define WHEEL_RATIO (268.0f / 17.0f)
#define WHEEL_STOCK_RATIO (3591.0f / 187.0f)
#define WHEEL_COUNTS_PER_A (16384.0f / 20.0f)
/* Nominal output torque, assuming unchanged gearbox efficiency. */
#define WHEEL_NM_PER_A (0.3f * WHEEL_RATIO / WHEEL_STOCK_RATIO)
#define WHEEL_COUNTS_PER_NM (WHEEL_COUNTS_PER_A / WHEEL_NM_PER_A)
/* 车体前进对应原始电机转速左负右正，指令与反馈使用同一符号。 */
#define WHEEL_LEFT_DIR (-1.0f)
#define WHEEL_RIGHT_DIR 1.0f

static inline int16_t wheel_current_command(float torque_nm)
{
    if (!isfinite(torque_nm)) return 0;
    float counts = torque_nm * WHEEL_COUNTS_PER_NM;
    if (counts >= 16384.0f) return 16384;
    if (counts <= -16384.0f) return -16384;
    return (int16_t)roundf(counts);
}

/* 仅供历史 WHEEL_ID_POLICY 对照组复现原比例环。 */
static inline int16_t wheel_legacy_p_command(float action, float raw_rad_s, float direction)
{
    float torque = 0.2f * (10.0f * action - direction * raw_rad_s);
    /* C620 full scale is below the policy's 5 Nm limit. */
    return wheel_current_command(direction * torque);
}

#endif
