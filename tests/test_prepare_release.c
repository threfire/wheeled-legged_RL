/* 主机验证。与 c/chassis/algorithm/leg_position.c 一同编译。 */
#include "prepare_release.h"
#include <assert.h>
#include <stdio.h>

static PrepareRelease state;
static float prepare[4], q[4], dq[4], target[4], motor[4];

static void pose(unsigned side, float length)
{
    LegToJoint(length, LEG_DOWN_RAD, &q[2*side+1], &q[2*side]);
}

static int step(uint32_t time, int edge, int allowed)
{
    float length[2], phi;
    for (unsigned i = 0; i < 2; ++i)
        JointToLeg(q[2*i+1], q[2*i], &length[i], &phi);
    return prepare_release_step(&state, time, edge, allowed, prepare, length, q, dq, target, motor);
}

int main(void)
{
    pose(0, 0.147f);
    pose(1, 0.147f);
    assert(!step(0, 0, 1));  /* 上电下档 */
    assert(!step(1, 1, 0));  /* 收腿结束时已失联 */
    assert(!step(2, 0, 1));  /* 恢复下档不能自行启动 */
    float ref[4], ref_tau[4];
    assert(hip_policy_command(prepare, q, dq, ref, ref_tau));
    uint32_t start = UINT32_MAX - 800U;
    assert(step(start, 1, 1));
    for (unsigned i = 0; i < 4; ++i)
        assert(target[i] == ref[i] && motor[i] == ref_tau[i]);

    /* 左侧正常伸展，右侧受阻。测试计时器回绕和两侧独立卸力。 */
    float previous = 0;
    for (unsigned t = 1; t < RELEASE_EXTEND_MS + RELEASE_FADE_MS; ++t) {
        pose(0, fminf(0.390f, 0.147f + 0.00018f * t));
        if (t == 1200) pose(1, 0.300f);
        assert(step(start + t, 0, 1));
        assert(state.leg[1].progress >= previous);
        assert(state.leg[1].progress - previous <= 1.501f / RELEASE_EXTEND_MS);
        previous = state.leg[1].progress;
        for (unsigned i = 0; i < 4; ++i)
            assert(fabsf(motor[i]) <= HIP_RL_TORQUE_LIMIT_NM);
        if (t == 1500) assert(state.leg[0].fading && !state.leg[1].fading);
        if (t == 1900) assert(motor[0] == 0 && motor[1] == 0 && state.leg[1].fading);
    }
    assert(!step(start + RELEASE_EXTEND_MS + RELEASE_FADE_MS, 0, 1));
    assert(!step(start + 3000, 0, 1));

    /* 接近限位时只退坡。恒定反馈下，力矩幅值连续减小。 */
    pose(0, 0.396f);
    pose(1, 0.396f);
    for (unsigned i = 0; i < 4; ++i) prepare[i] = q[i] / HIP_RL_ACTION_SCALE_RAD;
    dq[0] = 0.5f;
    assert(step(0, 1, 1) && state.leg[0].fading && state.leg[1].fading);
    float first = motor[0];
    assert(first < 0 && step(RELEASE_FADE_MS / 2, 0, 1));
    assert(fabsf(motor[0] - first * 0.5f) < 1e-5f);
    assert(!step(RELEASE_FADE_MS, 0, 1));
    assert(step(1000, 1, 1));
    assert(!step(1001, 0, 0) && !state.active);
    assert(!step(1002, 0, 1));
    assert(step(1003, 1, 1));
    dq[1] = NAN;
    assert(!step(1004, 0, 1) && !state.active);
    puts("PREPARE release OK");
    return 0;
}
