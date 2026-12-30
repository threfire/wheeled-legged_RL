#ifndef HOLEPASS_POLICY_RC_H
#define HOLEPASS_POLICY_RC_H

#include "remote_control.h"
#include <math.h>
#include <stdlib.h>

/* DR16 保留物理通道编号。实车、HIL 和收腿测试共用同一映射。 */
#define POLICY_MODE_SW       0  /* S0 下 IDLE、中 PREPARE、上 RL */
#define POLICY_HEIGHT_SW     1  /* S1 下缩短、中保持、上伸长 */
#define RC_HEIGHT_MIN_MM     180
#define RC_HEIGHT_START_MM   220
#define RC_HEIGHT_MAX_MM     350
#define RC_HEIGHT_STEP_MM      2  /* 50 Hz 策略周期，每秒 100 mm */
#define RC_VX_MAX_MM_S      1500
#define RC_VX_ACCEL_STEP      30  /* 每个 20 ms 策略周期增加 30 mm/s，即 1.5 m/s² */
#define RC_VX_BRAKE_STEP      60  /* 每个周期减小 60 mm/s，即 3.0 m/s² */

typedef enum { POLICY_OFFLINE, POLICY_IDLE, POLICY_PREPARE, POLICY_RL } PolicyMode;
typedef struct {
    int height_mm;
    int vx_mm_s;
    float wz;
    PolicyMode mode;
} PolicyRc;

#define POLICY_RC_INIT { RC_HEIGHT_START_MM, 0, 0.0f, POLICY_OFFLINE }

static inline float policy_stick(int16_t value)
{
    if (value >= -RC_DEADBAND && value <= RC_DEADBAND) return 0.0f;
    if (value >= 660) return 1.0f;
    if (value <= -660) return -1.0f;
    return (float)value / 660.0f;
}

static inline uint8_t policy_rc_neutral(const RC_ctrl_t *rc)
{
    return switch_is_mid(rc->rc.s[POLICY_HEIGHT_SW]) &&
           policy_stick(rc->rc.ch[RC_LEFT_Y]) == 0.0f &&
           policy_stick(rc->rc.ch[RC_RIGHT_X]) == 0.0f;
}

static inline int update_rc_vx(int current, int16_t channel)
{
    int target = (int)roundf(RC_VX_MAX_MM_S * policy_stick(channel));
    /* 换向先减到零，再沿相反方向加速。单位为 mm/s。 */
    if (current * target < 0) target = 0;
    int step = abs(target) > abs(current) ? RC_VX_ACCEL_STEP : RC_VX_BRAKE_STEP;
    if (target > current + step) return current + step;
    if (target < current - step) return current - step;
    return target;
}

/* HIL 每个新序号推进一次。底盘每 20 ms 推进一次，切档和失联即时生效。 */
static inline void policy_rc_step(PolicyRc *cmd, const RC_ctrl_t *rc, uint8_t valid, uint8_t advance)
{
    cmd->mode = !valid ? POLICY_OFFLINE :
                switch_is_up(rc->rc.s[POLICY_MODE_SW]) ? POLICY_RL :
                switch_is_mid(rc->rc.s[POLICY_MODE_SW]) ? POLICY_PREPARE : POLICY_IDLE;
    if (cmd->mode != POLICY_RL) {
        cmd->vx_mm_s = 0;
        cmd->wz = 0.0f;
        return;
    }
    cmd->wz = -3.0f * policy_stick(rc->rc.ch[RC_RIGHT_X]);
    if (!advance) return;
    cmd->vx_mm_s = update_rc_vx(cmd->vx_mm_s, rc->rc.ch[RC_LEFT_Y]);
    if (switch_is_up(rc->rc.s[POLICY_HEIGHT_SW])) cmd->height_mm += RC_HEIGHT_STEP_MM;
    if (switch_is_down(rc->rc.s[POLICY_HEIGHT_SW])) cmd->height_mm -= RC_HEIGHT_STEP_MM;
    if (cmd->height_mm > RC_HEIGHT_MAX_MM) cmd->height_mm = RC_HEIGHT_MAX_MM;
    if (cmd->height_mm < RC_HEIGHT_MIN_MM) cmd->height_mm = RC_HEIGHT_MIN_MM;
}

#endif
