/** @file test_hip_sysid.c
 *  @brief 主机回放真实固件的被动采集状态机和共享日志。
 *  @note 可选输出一个状态块和完整日志，供 ChipView 离线验收。
 */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "hip_sysid.h"
#include "wheel_prbs_id.c"

static HipSample captured[HIP_ID_CAPACITY];
static uint32_t tick = 1000, cycles = 0xffff0000U, errors;
static uint8_t ok = 1, refresh = 1, motor = 0;
static float speed;
static const float fixture[4] = {-2.28331542f, 0.80472851f, -0.45583844f, 2.62501478f};
static const float swing[4] = {2.81120396f, 1.08487558f, 1.51152039f, 2.49471998f};
static const float *angle = fixture;

static void step(unsigned delta)
{
    HipRx rx[4];
    tick += delta;
    cycles += delta * 550000U;
    for (unsigned i = 0; refresh && i < 4; ++i)
    {
        unsigned p = lroundf((angle[i]+3.14159f)*65535/6.28318f);
        unsigned v = lroundf((speed+45)*4095/90);
        uint8_t data[] = {motor+i+1, p>>8, p, v>>4, (v<<4)|8, 0};
        hip_rx_store(i, data, cycles - 55000);
    }
    hip_rx_copy(rx);
    hip_id_tick(rx, cycles, 550, tick, ok, errors);
    assert(!(hip_sysid.snapshot_seq & 1));
    for (unsigned i = 0; i < 4; ++i) assert(hip_sysid.torque_cmd[i] == 0);
}

static void start(unsigned token)
{
    hip_sysid.start_request = token;
    step(1);
    assert(hip_sysid.start_ack == token && !hip_sysid.start_request);
}

int main(int argc, char **argv)
{
    wheel_prbs_id_init();
    step(1);
    assert(hip_sysid.ready && hip_sysid.valid_mask == 15);
    for (unsigned i = 0; i < 2; ++i)
    {
        assert(fabs(hip_sysid.leg_length[i] - .125) < .00001);
        assert(fabs(hip_sysid.leg_angle[i]) < .0001);
    }
    angle = swing;
    step(10);
    assert(fabs(hip_sysid.leg_length[0] - .321794) < .0001);
    assert(fabs(hip_sysid.leg_angle[1] + .929682) < .001);
    hip_sysid.duration_ms = 4001;
    start(1);
    assert(hip_sysid.status == HIP_CONFIG && !hip_sysid.log_valid);
    hip_sysid.duration_ms = 4000;
    hip_sysid.profile = 1;
    wheel_prbs_id.start_request = 1;
    start(2);
    assert(!hip_sysid.run_id && wheel_prbs_id.status == WHEEL_PRBS_INTERLOCK);
    start(3);
    assert(hip_sysid.run_id == 3 && hip_sysid.status == HIP_RUNNING);
    for (unsigned i = 0; i < HIP_ID_CAPACITY; ++i) {
        captured[i] = sysid_frames[SYSID_SLOT(i)];
        assert(captured[i].sample_index == i);
        step(1);
    }
    assert(hip_sysid.status == HIP_COMPLETE && hip_sysid.sample_count == 4000);
    assert(hip_sysid.log_valid && hip_sysid.elapsed_ms == 4000);
    HipSample last;
    memcpy(&last, &captured[3999], 48);
    assert(last.timestamp_us == 3999000 && last.sample_index == 3999);
    assert(last.motor[3].age_us == 100 && last.motor[3].data[0] == 0x04);
    if (argc > 1)
    {
        FILE *f = fopen(argv[1], "wb");
        assert(f && fwrite((const void *)&hip_sysid, 320, 1, f) == 1);
        assert(fwrite(captured, 48, 4000, f) == 4000);
        fclose(f);
    }
    start(3);
    assert(hip_sysid.status == HIP_COMPLETE && hip_sysid.sample_count == 4000);
    hip_sysid.stop_request = 4;
    step(1);
    assert(hip_sysid.status == HIP_COMPLETE && !hip_sysid.stop_request && !hip_sysid.stop_ack);
    hip_sysid.duration_ms = 5;
    start(6);
    step(3);
    hip_sysid.stop_request = 7;
    step(1);
    assert(hip_sysid.status == HIP_RUNNING && hip_sysid.dropped_samples == 2);
    assert(hip_sysid.sample_count == 3 && !hip_sysid.stop_request && !hip_sysid.stop_ack);
    step(1);
    assert(hip_sysid.status == HIP_COMPLETE);
    hip_sysid.duration_ms = 4000;
    start(8);
    refresh = 0;
    for (int i = 0; i < 6; ++i) step(1);
    assert(hip_sysid.status == HIP_STALE);
    refresh = 1;
    hip_sysid.duration_ms = 1;
    start(9);
    speed = 10;
    step(1);
    assert(hip_sysid.status == HIP_COMPLETE);
    speed = 0;
    start(10);
    ok = 0;
    step(1);
    assert(hip_sysid.status == HIP_LOCK);
    ok = 1;
    start(11);
    ++errors;
    step(1);
    assert(hip_sysid.status == HIP_TX);
    start(12);
    step(6);
    assert(hip_sysid.status == HIP_TIMING);
    start(13);
    motor = 0x80;
    step(1);
    assert(hip_sysid.status == HIP_MOTOR);
    motor = 0x10;
    start(14);
    assert(hip_sysid.status == HIP_RUNNING && hip_sysid.valid_mask == 15);
    hip_sysid.stop_request = 15;
    step(1);
    assert(hip_sysid.status == HIP_COMPLETE && !hip_sysid.stop_request);
    puts("HipSysId PASS");
}
