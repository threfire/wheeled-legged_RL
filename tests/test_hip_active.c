/**
 * @file test_hip_active.c
 * @brief 以模拟 CAN 和真实运动学回放 HIP3。
 * @note 在主机运行，不访问硬件。
 */
#include <assert.h>
#include <stdio.h>
#include <math.h>
#include "hip_sysid.h"
#include "leg_position.h"
#include "wheel_prbs_id.c"

static uint32_t tick, cycles = 0xff000000U, token;
static unsigned enabled, confirm = 15, bad = 9, frozen, no_ack, skip;
static uint16_t codes[4];
static unsigned feedback_code[4] = {2048,2048,2048,2048}, stale_axis = 4;
static float q[4], speed;
static unsigned amplitude = 400;
static const float zero[] = {HIP_LR_ZERO_RAD,HIP_LF_ZERO_RAD,HIP_RR_ZERO_RAD,HIP_RF_ZERO_RAD};

uint8_t hip_tx_confirmed(void) { return confirm; }
uint8_t hip_tx_send(unsigned i, uint16_t code)
{
    codes[i] = code;
    if (bad == i) return 0;
    if (code == HIP_ENABLE && !no_ack) enabled |= 1U << i;
    if (code == HIP_DISABLE && !no_ack) enabled &= ~(1U << i);
    return 1;
}

static void step(void)
{
    HipRx rx[4];
    tick += 1 + skip;
    cycles += 550000U * (1 + skip);
    if (!frozen) hip_sysid.heartbeat++;
    for (unsigned i = 0; i < 4; ++i)
    {
        float raw = remainderf(zero[i] + (i < 2 ? q[i] : -q[i]), 6.2831853f);
        unsigned p = lroundf((raw + 3.14159f) * 65535 / 6.28318f);
        unsigned v = lroundf((speed + 45) * 4095 / 90);
        unsigned t = feedback_code[i];
        uint8_t d[] = {((enabled >> i & 1) << 4) + i + 1,p>>8,p,v>>4,(v<<4)|(t>>8),t};
        hip_rx_store(i,d,cycles-(i == stale_axis ? 3300000U : 55000U));
    }
    hip_rx_copy(rx);
    hip_id_tick(rx,cycles,550,tick,1,0);
    assert(!(hip_sysid.snapshot_seq & 1));
}

static void steps(unsigned count) { while (count--) step(); }

static void run(unsigned a, unsigned mode, unsigned duration, unsigned auth)
{
    hip_sysid.profile = mode;
    hip_sysid.duration_ms = duration;
    hip_sysid.leg_select = a / 2;
    hip_sysid.joint_select = mode == 11 || mode == 12 ? 2 : a % 2;
    hip_sysid.amplitude = amplitude;
    hip_sysid.kp = mode == 4 || mode >= 10 ? 8000 : 0;
    hip_sysid.kd = mode == 4 || mode >= 10 ? 30 : 0;
    hip_sysid.proof = hip_sysid.probe[a];
    if (mode >= 10 && !hip_sysid.proof) hip_sysid.proof=hip_direction_proof(a);
    if (mode == 11)
    {
        uint32_t other = hip_sysid.probe[a+1];
        if (!other) other=hip_direction_proof(a+1);
        hip_sysid.proof ^= other * 0x9E3779B9U;
    }
    hip_sysid.start_request = ++token;
    hip_sysid.arm = auth ? token ^ 0xA517C39DU : 0;
    step();
    assert(hip_sysid.start_ack == token && !hip_sysid.arm);
}

static void test_profile12(void)
{
    HipSample sample;
    for (unsigned i=0; i<16; ++i) hip_sysid.options[i]=0;
    hip_sysid.options[0] = hip_sysid.options[1] = 100;
    hip_sysid.options[2] = 1;
    hip_sysid.options[4] = 100;
    hip_sysid.options[5] = 1100;
    hip_sysid.options[6] = 1;
    hip_sysid.options[7] = 40;
    hip_sysid.options[8] = 600;
    hip_sysid.options[12] = 100;
    hip_sysid.options[13] = 200;
    amplitude = 20000;
    run(0,12,3000,1);
    assert(!hip_sysid.reject && enabled == 3 && hip_sysid.active_profile == 12);
    steps(500);
    /* 快照约每 10 ms 发布，使用同一拍的目标和力矩。 */
    unsigned index = hip_sysid.sample_count - 1U;
    assert(index >= 490 && index <= 500);
    memcpy(&sample,(const void *)&sysid_frames[SYSID_SLOT(index)],sizeof(sample));
    assert(sample.sample_index == index);
    assert(sample.target < .25f && sample.target > .20f);
    assert(isfinite(hip_sysid.torque_cmd[0]) && isfinite(hip_sysid.torque_cmd[1]));
    assert(fabsf(hip_sysid.torque_cmd[0]) <= 20.001f && fabsf(hip_sysid.torque_cmd[1]) <= 20.001f);
    {
        unsigned t = index - hip_sysid.options[0];
        float phase = 3.14159265f * t / 1100.0f;
        float shape = 0.5f * (1.0f - cosf(phase));
        float target_angle = 0.1f * shape;
        float target_rear, target_front;
        LegToJoint(sample.target, LEG_DOWN_RAD + target_angle + hip_sysid.leg_angle[0], &target_rear, &target_front);
        assert(fabsf(hip_sysid.active_kp - 20.0f) < 1e-4f);
        assert(fabsf(hip_sysid.active_kd - 0.6f) < 1e-4f);
        float expected_front = 20.0f * remainderf(target_front - hip_sysid.joint_angle[0], 6.2831853f)
                             - 0.6f * hip_sysid.joint_velocity[0];
        float expected_rear = 20.0f * remainderf(target_rear - hip_sysid.joint_angle[1], 6.2831853f)
                            - 0.6f * hip_sysid.joint_velocity[1];
        assert(fabsf(hip_sysid.torque_cmd[0] - expected_front) < 0.002f);
        assert(fabsf(hip_sysid.torque_cmd[1] - expected_rear) < 0.002f);
    }
    steps(2503);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE && hip_sysid.sample_count == 3000);
    for (unsigned i=0; i<16; ++i) hip_sysid.options[i]=0;
    amplitude = 400;
}

static void test_slow_swing(void)
{
    hip_sysid.options[0]=40; hip_sysid.options[1]=80; hip_sysid.options[2]=1;
    hip_sysid.options[5]=1300; hip_sysid.options[8]=200;
    run(2,12,3000,1);
    assert(hip_sysid.reject && !enabled);
    hip_sysid.options[4]=1001;
    run(2,12,3000,1);
    assert(hip_sysid.reject && !enabled);
    hip_sysid.options[4]=1000;
    hip_sysid.options[5]=850;
    run(2,12,3000,1);
    assert(hip_sysid.reject && !enabled);
    hip_sysid.options[5]=1300;
    amplitude = 35000;
    for (unsigned i=0; i<2; ++i) {
        hip_sysid.options[6]=i;
        run(2,12,3000,1);
        assert(!hip_sysid.reject && enabled == 12);
        steps(1400);
        HipSample s;
        memcpy(&s,(const void *)&sysid_frames[SYSID_SLOT(1399)],sizeof(s));
        assert(fabsf(s.target-.25f)<.0001f);
        assert((i?1:-1)*hip_sysid.torque_cmd[2]>19 && (i?1:-1)*hip_sysid.torque_cmd[3]>19);
        steps(1604);
        assert(!enabled && hip_sysid.status==HIP_COMPLETE);
    }
    for (unsigned i=0; i<16; ++i) hip_sysid.options[i]=0;
    amplitude=400;
}

static void test_leg_guards(void)
{
    const float right_angle = (float)LEG_DOWN_RAD;
    assert(!hip_leg_faults(.115f, right_angle, 40, -40));
    assert(!hip_leg_faults(.415f, -right_angle, -40, 40));
    assert(hip_leg_faults(.11499f, 0, 0, 0) == (1U << HIP_LENGTH));
    for (int sign=-1; sign<=1; sign+=2) {
        assert(hip_leg_faults(.25f, sign*1.571f, 0, 0) == (1U << HIP_ANGLE));
        assert(hip_leg_faults(.25f, 0, sign*40.01f, 0) == (1U << HIP_TORQUE));
        assert(hip_leg_faults(.25f, 0, 0, sign*40.01f) == (1U << HIP_TORQUE));
    }
    for (unsigned first=0; first<4; first+=2) {
        unsigned other = 2-first;
        /* 单轴扫描时，同腿未激励轴超限也必须拒绝。 */
        feedback_code[first] = 4095;
        run(first+1,6,300,1);
        assert(hip_sysid.reject == (1U << HIP_TORQUE) && !enabled);
        feedback_code[first] = 2048;
        feedback_code[other] = 0;
        LegToJoint(.25f, LEG_DOWN_RAD+1.60f, &q[other+1], &q[other]);
        run(first,6,300,1);
        assert(!hip_sysid.reject && enabled == (1U<<first));
        assert(hip_sysid.leg_angle[other/2] > right_angle);
        hip_sysid.leg_select = other/2;
        steps(50);
        feedback_code[first+1] = first ? 0 : 4095;
        no_ack = 1;
        step();
        assert(codes[first] == HIP_DISABLE && hip_sysid.torque_cmd[first] == 0);
        assert(hip_sysid.phase && sysid_stream.status == HIP_RUNNING);
        assert(sysid_stream.published == 51);
        no_ack = 0;
        steps(5);
        assert(!enabled && !hip_sysid.phase && hip_sysid.status == HIP_TORQUE);
        assert(hip_sysid.fault_code == (1U << HIP_TORQUE));
        assert(sysid_stream.status == HIP_TORQUE && sysid_stream.published == 51);
        feedback_code[first+1] = feedback_code[other] = 2048;
        LegToJoint(.25f, LEG_DOWN_RAD, &q[other+1], &q[other]);
    }
    hip_sysid.options[0]=40; hip_sysid.options[1]=80; hip_sysid.options[2]=1;
    hip_sysid.options[5]=850; hip_sysid.options[7]=40; hip_sysid.options[8]=200;
    hip_sysid.options[13]=1571; hip_sysid.options[14]=40000;
    for (unsigned i=0; i<4; ++i) {
        stale_axis = i;
        run(2,12,3000,1);
        assert((hip_sysid.reject & (1U << HIP_STALE)) && !enabled);
    }
    stale_axis = 4;
    run(2,12,3000,1);
    steps(100);
    LegToJoint(.25f, LEG_DOWN_RAD-1.60f, &q[3], &q[2]);
    step();
    assert(codes[2] == HIP_DISABLE && codes[3] == HIP_DISABLE);
    steps(4);
    assert(!enabled && !hip_sysid.phase && hip_sysid.status == HIP_ANGLE);
}

int main(int argc, char **argv)
{
    wheel_prbs_id_init();
    for (unsigned i = 0; i < 4; i += 2)
        LegToJoint(.25f, LEG_DOWN_RAD, &q[i+1], &q[i]);
    steps(12);
    assert(hip_sysid.ready && !enabled);
    if (argc == 2 && !strcmp(argv[1], "--profile12"))
    {
        test_profile12();
        test_slow_swing();
        test_leg_guards();
        puts("HIP3 profile 12 PASS");
        return 0;
    }
    run(0,2,120,0);
    assert(hip_sysid.reject && !enabled);
    run(0,3,260,1);
    assert(hip_sysid.reject && !enabled);
    run(0,2,121,1);
    assert(hip_sysid.reject && !enabled);
    run(0,0,3000,0);
    steps(3000);
    assert(hip_sysid.sample_count == 3000 && hip_sysid.status == HIP_COMPLETE && !enabled);
    for (unsigned a = 0; a < 4; ++a)
    {
        run(a,2,120,1);
        assert(enabled == (1U << a) && codes[a] == HIP_ENABLE);
        hip_sysid.amplitude = 65000;
        steps(40);
        unsigned positive = codes[a];
        assert(a < 2 ? positive == 2062 : positive == 2033);
        for (unsigned i = 0; i < 4; ++i) if (i != a) assert(codes[i] == 2047);
        steps(30);
        assert(codes[a] + positive == 4095);
        steps(53);
        assert(!enabled && hip_sysid.status == HIP_COMPLETE && hip_sysid.probe[a] == token);
        HipSample row;
        memcpy(&row,(const void *)&sysid_frames[SYSID_SLOT(40)],64);
        assert(row.code[a] == positive && row.queued == 15 && row.confirmed == 15);
        assert(row.timestamp_us == 40000 && row.axis == a);
    }
    assert(hip_sysid.limits[31] == 3000 && hip_sysid.limits[21] == 40000);
    memset((void *)hip_sysid.probe,0,sizeof(hip_sysid.probe));
    hip_sysid.options[0] = hip_sysid.options[1] = 100;
    hip_sysid.options[5] = 1100;
    hip_sysid.options[7] = 850;
    hip_sysid.options[8] = 600;
    hip_sysid.options[12] = 1500;
    hip_sysid.options[15] = 180;
    run(0,10,2999,1);
    assert(hip_sysid.reject && !enabled);
    speed = .14f;
    run(0,10,3000,1);
    assert(!hip_sysid.reject && enabled == 1);
    speed = 0;
    steps(1200);
    HipSample sample;
    memcpy(&sample,(const void *)&sysid_frames[SYSID_SLOT(1200)],64);
    assert(fabsf(sample.target - q[0] - .85f) < .001f && codes[0] > 2047);
    steps(1803);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    hip_sysid.options[3] = 300;
    hip_sysid.options[4] = 630;
    hip_sysid.options[8] = 300;
    for (unsigned base=0; base<=2; base+=2)
    {
        run(base,11,3000,1);
        assert(!hip_sysid.reject && enabled == (3U << base));
        steps(300);
        assert(codes[base+1] == 2047 && codes[base] != 2047);
        steps(900);
        assert((codes[base] > 2047) == (base == 0));
        assert((codes[base+1] > 2047) == (base != 0));
        steps(1803);
        assert(!enabled && hip_sysid.status == HIP_COMPLETE && hip_sysid.sample_count == 3000);
    }
    hip_sysid.options[12] = 850;
    run(0,11,3000,1);
    assert(hip_sysid.reject && !enabled);
    test_profile12();
    run(0,2,140,1);
    for (unsigned n = 1; n < 140; ++n)
    {
        step();
        assert(codes[0] == (n < 40 || n >= 120 ? 2047 : n < 80 ? 2062 : 2033));
    }
    steps(4);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    amplitude = 1501;
    run(0,2,260,1);
    assert(hip_sysid.reject && !enabled);
    amplitude = 800;
    run(0,2,462,1);
    assert(hip_sysid.reject && !enabled);
    run(0,2,260,1);
    assert(enabled == 1 && codes[0] == HIP_ENABLE);
    for (unsigned n = 1; n < 260; ++n)
    {
        step();
        assert(codes[0] == (n < 40 || n >= 240 ? 2047 : n < 140 ? 2077 : 2018));
        assert(codes[1] == 2047 && codes[2] == 2047 && codes[3] == 2047);
    }
    steps(4);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE && hip_sysid.sample_count == 260);
    /* 四项保护只允许收紧；写入请求不能放宽已锁存的本轮保护。 */
    const unsigned hard[] = {HIP_ID_MAX_SPEED_MRAD_S, HIP_ID_MAX_TRAVEL_MRAD, 350, 2500};
    for (unsigned i = 0; i < 4; ++i)
    {
        hip_sysid.options[11+i] = hard[i] + 1;
        run(0,2,360,1);
        assert(hip_sysid.reject && !enabled);
        hip_sysid.options[11+i] = 0;
    }
    hip_sysid.options[11] = 500;
    run(0,2,360,1);
    steps(42);
    hip_sysid.options[11] = 0;
    speed = 0.75f;
    step();
    assert(enabled && hip_sysid.status == HIP_RUNNING);
    speed = 0;
    steps(317);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    amplitude = 1200;
    hip_sysid.options[2] = 1;
    hip_sysid.options[3] = 17;
    hip_sysid.options[4] = 150;
    run(0,2,327,1);
    hip_sysid.options[2] = 0;
    steps(40);
    assert(codes[0] < 2047);
    steps(100);
    assert(codes[0] == 2047);
    steps(17);
    assert(codes[0] > 2047);
    steps(173);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    hip_sysid.options[3] = hip_sysid.options[4] = 0;
    hip_sysid.options[5] = 25;
    run(0,3,161,1);
    assert(hip_sysid.reject && !enabled);
    run(0,3,160,1);
    steps(40);
    unsigned initial = codes[0];
    steps(25);
    assert(initial + codes[0] == 4095);
    steps(98);
    hip_sysid.options[5] = 0;
    for (unsigned m = 4; m <= 6; ++m)
    {
        hip_sysid.options[7] = m == 4 ? 20 : 0;
        hip_sysid.options[8] = m == 4 ? 50 : 0;
        run(0,m,160,1);
        steps(50);
        assert(enabled && codes[0] > 2047);
        steps(113);
        assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    }
    amplitude = 400;
    run(0,3,1060,1);
    steps(40);
    unsigned first = codes[0];
    steps(10);
    assert(first + codes[0] == 4095);
    steps(1013);
    assert(hip_sysid.status == HIP_COMPLETE && !enabled);
    run(2,4,360,1);
    steps(40);
    assert(codes[2] < 2047);
    speed = -1.5f;
    step();
    assert(codes[2] > 2047);
    speed = 0;
    hip_sysid.stop_request = ++token;
    step();
    assert(enabled && hip_sysid.status == HIP_RUNNING && !hip_sysid.stop_request);
    steps(318);
    assert(!enabled && hip_sysid.status == HIP_COMPLETE);
    run(1,2,120,1);
    steps(45);
    confirm = 13;
    step();
    assert(!enabled && hip_sysid.status == HIP_TX);
    confirm = 15;
    steps(4);
    run(1,2,120,1);
    steps(40);
    bad = 3;
    step();
    assert(hip_sysid.status == HIP_TX && codes[1] == HIP_DISABLE);
    bad = 9;
    steps(4);
    run(1,2,120,1);
    frozen = 1;
    steps(105);
    assert(!enabled && hip_sysid.status == HIP_LOCK);
    frozen = 0;
    steps(4);
    run(1,2,120,1);
    skip = 1;
    step();
    assert(!enabled && hip_sysid.status == HIP_TIMING);
    skip = 0;
    steps(4);
    run(1,2,120,1);
    q[1] += HIP_ID_MAX_TRAVEL_MRAD*.001f + .01f;
    step();
    assert(!enabled && hip_sysid.status == HIP_JOINT);
    q[1] -= HIP_ID_MAX_TRAVEL_MRAD*.001f + .01f;
    steps(4);
    no_ack = 1;
    run(1,2,120,1);
    steps(24);
    assert(!enabled && hip_sysid.status == HIP_MOTOR);
    no_ack = 0;
    run(1,2,120,1);
    steps(2);
    no_ack = 1;
    q[1] += HIP_ID_MAX_TRAVEL_MRAD*.001f + .01f;
    step();
    steps(22);
    assert(enabled && hip_sysid.status == HIP_MOTOR && hip_sysid.phase == 3);
    q[1] -= HIP_ID_MAX_TRAVEL_MRAD*.001f + .01f;
    no_ack = 0;
    steps(5);
    assert(!enabled && hip_sysid.phase == 0);
    LegToJoint(.25f, LEG_DOWN_RAD + .36, &q[1], &q[0]);
    run(0,2,120,1);
    assert((hip_sysid.reject & (1U << HIP_ANGLE)) && !enabled);
    /* 回放自然悬垂姿态和短腿标定姿态，仅使用模拟电机。 */
    assert(hip_sysid.min_leg_length == 0 && hip_sysid.max_leg_length == 0);
    q[0] = -1.0772586f;
    q[1] = 0.83919525f;
    q[2] = -1.1309435f;
    q[3] = 0.96143627f;
    for (unsigned a = 0; a < 4; ++a)
    {
        run(a,2,120,1);
        assert(!hip_sysid.reject && hip_sysid.leg_length[a/2] > .36f);
        steps(123);
        assert(hip_sysid.status == HIP_COMPLETE && !enabled);
    }
    q[0] = q[1] = 0;
    run(0,2,120,1);
    assert(!hip_sysid.reject && hip_sysid.leg_length[0] < .16f);
    steps(123);
    assert(hip_sysid.status == HIP_COMPLETE && !enabled);
    LegToJoint(.25f, LEG_DOWN_RAD, &q[1], &q[0]);
    run(0,2,120,1);
    steps(41);
    speed = HIP_ID_MAX_SPEED_MRAD_S*.001f + .5f;
    step();
    assert(hip_sysid.status == HIP_SPEED && !enabled);
    puts("HIP3 PASS");
}
