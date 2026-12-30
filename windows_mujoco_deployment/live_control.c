/* Windows 仿真适配层。使用底盘原始控制函数，不链接 HAL、CAN 或 RTOS。 */
#include "prepare_release.h"
#include "wheel_pi.h"
#include "policy_rc.h"

typedef struct {
    float prepare[6];
    PrepareRelease release;
    WheelPI pi[2];
    WheelPrediction wheel[2];
    PolicyRc rc;
} Live;

size_t live_size(void) { return sizeof(Live); }
void live_reset(Live *s) { *s = (Live){.rc = POLICY_RC_INIT}; }

/* 反馈顺序为四髋角、四髋角速度、左右轮端角速度，全部为机身坐标。 */
int live_still(const Live *s, const float fb[10])
{
    for (unsigned i = 0; i < 4; ++i)
        if (s->prepare[i] != 0.0f || !(fabsf(fb[4+i]) <= 0.2f)) return 0;
    for (unsigned i = 8; i < 10; ++i) {
        float rpm = roundf(fb[i] * (30.0f / 3.14159265f) * WHEEL_RATIO);
        if (!(fabsf(rpm) <= 5.0f)) return 0;
    }
    return 1;
}

/* 键盘模拟 DR16 两根摇杆和 S1。仅在 50 Hz 决策时推进一次。 */
void live_command(Live *s, int drive, int turn, int height, float obs[35])
{
    RC_ctrl_t rc = {0};
    rc.rc.s[POLICY_MODE_SW] = RC_SW_UP;
    rc.rc.s[POLICY_HEIGHT_SW] = height > 0 ? RC_SW_UP : height < 0 ? RC_SW_DOWN : RC_SW_MID;
    rc.rc.ch[RC_LEFT_Y] = drive * 660;
    rc.rc.ch[RC_RIGHT_X] = -turn * 660;
    policy_rc_step(&s->rc, &rc, 1, 1);
    obs[0] = (float)s->rc.vx_mm_s / 1000.0f;
    obs[2] = s->rc.wz;
    obs[3] = (float)s->rc.height_mm * 0.005f;
}

/* 每毫秒调用。out 为四髋目标、四髋力矩、双轮力矩、实际送入 PD/PI 的六维动作。
 * elapsed 从收到首帧开始计时，等待推理时传 -1。 */
int live_drive(Live *s, int mode, int previous, unsigned tick, int elapsed,
               const float fb[10], const float action[6], float out[16])
{
    const float *q = fb, *dq = fb + 4;
    float *target = out, *nm = out + 4, *drive = out + 10;
    for (unsigned i = 0; i < 16; ++i) out[i] = 0.0f;
    if (mode != POLICY_RL) s->rc.vx_mm_s = 0;
    if (mode != POLICY_IDLE) s->release.active = 0;
    if (mode == POLICY_IDLE || mode == POLICY_OFFLINE) {
        s->pi[0] = s->pi[1] = (WheelPI){0};
        s->wheel[0] = s->wheel[1] = (WheelPrediction){0};
        if (mode == POLICY_OFFLINE) s->release.active = 0;
        if (mode != POLICY_IDLE || (previous != POLICY_PREPARE && !s->release.active)) return 0;
        float length[2], phi;
        for (unsigned i = 0; i < 2; ++i)
            JointToLeg(q[2*i+1], q[2*i], &length[i], &phi);
        if (!prepare_release_step(&s->release, tick, previous == POLICY_PREPARE, 1,
                                  s->prepare, length, q, dq, target, nm)) return 0;
    } else {
        if (mode == POLICY_PREPARE)
            prepare_move_step(s->prepare, q, previous != POLICY_PREPARE);
        float w = elapsed <= 0 ? 0.0f : elapsed >= 16 ? 1.0f : release_curve(elapsed / 16.0f);
        for (unsigned i = 0; i < 6; ++i)
            drive[i] = w == 1.0f ? action[i] : s->prepare[i] + w * (action[i] - s->prepare[i]);
        if (!hip_policy_command(drive, q, dq, target, nm)) return -1;
        for (unsigned i = 0; i < 2; ++i) {
            float sign = i ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR;
            int16_t counts = wheel_pi_command(&s->pi[i], i, drive[4+i], sign * fb[8+i]);
            /* 仅取辨识模型的延迟电流。轮速、惯性和接触由 MuJoCo 求解。 */
            wheel_predict_step(&s->wheel[i], i, counts);
            out[8+i] = sign * s->wheel[i].current * WHEEL_NM_PER_A;
        }
    }
    /* 右髋 CAN 符号转回模型坐标。 */
    nm[2] = -nm[2];
    nm[3] = -nm[3];
    return 1;
}
