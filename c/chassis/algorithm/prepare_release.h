#ifndef HOLEPASS_PREPARE_RELEASE_H
#define HOLEPASS_PREPARE_RELEASE_H

#include "hip_drive.h"
#include "leg_position.h"

/* 仅用于 PREPARE 正常拨回 IDLE。时间单位 ms，长度单位 m。
 * 保留气弹簧造成的静差余量，不把 397 mm 机械行程末端作为 PD 目标。 */
#define RELEASE_EXTEND_MS 1800U
#define RELEASE_FADE_MS    500U
#define RELEASE_TARGET_M   0.380f
#define RELEASE_NEAR_M     0.385f

typedef struct {
    float start[2], delta[2];  /* 后髋 phi4、前髋 phi1，机身系 rad */
    float progress;
    uint32_t last_ms, fade_ms;
    uint8_t fading;
} ReleaseLeg;

typedef struct {
    ReleaseLeg leg[2];
    uint32_t begin_ms;
    uint8_t active;
} PrepareRelease;

/* 共用 PREPARE 的 1 kHz 关节目标，首次从反馈进入，以 1 rad/s 收至零位。 */
static inline void prepare_move_step(float prepare[4], const float q[4], uint8_t first)
{
    for (unsigned i = 0; i < 4; ++i) {
        float angle = first ? q[i] : prepare[i] * HIP_RL_ACTION_SCALE_RAD;
        angle -= fminf(0.001f, fmaxf(-0.001f, angle));
        prepare[i] = angle / HIP_RL_ACTION_SCALE_RAD;
    }
}

/* 三次曲线两端速度为零。 */
static inline float release_curve(float t)
{
    return t * t * (3.0f - 2.0f * t);
}

/* 从最后一拍 PREPARE 目标接续，保留支撑力矩和原腿摆角。 */
static inline void release_leg_init(ReleaseLeg *leg, const float *prepare)
{
    float length, phi, end[2];
    leg->start[0] = HIP_RL_ACTION_SCALE_RAD * prepare[0];
    leg->start[1] = HIP_RL_ACTION_SCALE_RAD * prepare[1];
    JointToLeg(leg->start[1], leg->start[0], &length, &phi);
    if (length >= RELEASE_TARGET_M) return;
    LegToJoint(RELEASE_TARGET_M, phi, &end[1], &end[0]);
    for (unsigned i = 0; i < 2; ++i)
        leg->delta[i] = remainderf(end[i] - leg->start[i], 6.283185307f);
}

static inline float release_leg_step(ReleaseLeg *leg, uint32_t elapsed,
                                     float measured_length, const float *q, float *action)
{
    if (!leg->fading) {
        float span = leg->delta[1] - leg->delta[0];
        if (measured_length >= RELEASE_NEAR_M || elapsed >= RELEASE_EXTEND_MS || span <= 0.0f) {
            leg->fading = 1U;
            leg->fade_ms = elapsed;
        } else {
            /* 在伸腿支路上 phi1 - phi4 随腿长增大。受阻时目标不超前顶腿。 */
            float available = ((q[1] - q[0]) - (leg->start[1] - leg->start[0])) / span;
            float desired = release_curve((float)elapsed / RELEASE_EXTEND_MS);
            /* 解除阻挡时也限制在原曲线最大斜率内，不追补之前落下的行程。 */
            float limit = leg->progress + 1.5f * (elapsed - leg->last_ms) / RELEASE_EXTEND_MS;
            leg->progress = fmaxf(leg->progress, fminf(limit, fminf(desired, available)));
            leg->last_ms = elapsed;
        }
    }
    for (unsigned i = 0; i < 2; ++i)
        action[i] = (leg->start[i] + leg->progress * leg->delta[i]) / HIP_RL_ACTION_SCALE_RAD;
    if (!leg->fading) return 1.0f;
    uint32_t t = elapsed - leg->fade_ms;
    return t >= RELEASE_FADE_MS ? 0.0f : 1.0f - release_curve((float)t / RELEASE_FADE_MS);
}

/* allow 必须逐拍包含有效下档和反馈许可。取消后即使恢复下档也不续跑。
 * 返回 0 时调用方走零力矩或其他模式，不得沿用上一拍的释放指令。 */
static inline uint8_t prepare_release_step(PrepareRelease *s, uint32_t now, uint8_t from_prepare,
                                          uint8_t allow, const float prepare[4], const float length[2],
                                          const float q[4], const float dq[4],
                                          float target[4], float motor_nm[4])
{
    if (!allow || !isfinite(length[0]) || !isfinite(length[1])) {
        s->active = 0U;
        return 0U;
    }
    if (from_prepare) {
        *s = (PrepareRelease){.begin_ms = now, .active = 1U};
        for (unsigned i = 0; i < 2; ++i)
            release_leg_init(&s->leg[i], &prepare[2*i]);
    }
    if (!s->active) return 0U;
    uint32_t elapsed = now - s->begin_ms;
    float action[4], gain[2];
    for (unsigned i = 0; i < 2; ++i)
        gain[i] = release_leg_step(&s->leg[i], elapsed, length[i], &q[2*i], &action[2*i]);
    if (elapsed >= RELEASE_EXTEND_MS + RELEASE_FADE_MS ||
        (gain[0] <= 0.0f && gain[1] <= 0.0f) ||
        !hip_policy_command(action, q, dq, target, motor_nm)) {
        s->active = 0U;
        return 0U;
    }
    for (unsigned i = 0; i < 4; ++i) motor_nm[i] *= gain[i/2];
    return 1U;
}

#endif
