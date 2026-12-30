#include <assert.h>
#include <stdlib.h>
#include "wheel_drive.h"
#include "wheel_pi.h"
#include "wheel_prbs_id.h"

static wheel_prbs_feedback_t l, r;
static void tick(void)
{
    l.feedback_seq++;
    r.feedback_seq++;
    wheel_prbs_id_update(&l, &r, 1, 550000, 550000);
}

static void start(void)
{
    l.speed_rpm = r.speed_rpm = 0;
    l.temperature = r.temperature = 25;
    wheel_prbs_id.start_request = 1;
    tick();
}

static void stopped(int reason)
{
    assert(!wheel_prbs_id_is_active() && wheel_prbs_id.status == reason);
    assert(!wheel_prbs_id_left_command() && !wheel_prbs_id_right_command());
    assert(!wheel_prbs_id.commanded_current);
}

int main(void)
{
    assert(fabsf(WHEEL_COUNTS_PER_NM - 3326.2632f) < .01f);
    assert(wheel_current_command(5) == 16384 && wheel_current_command(-5) == -16384);
    assert(!wheel_current_command(NAN));
    assert(wheel_legacy_p_command(1, 0, WHEEL_LEFT_DIR) == -6653);
    assert(wheel_legacy_p_command(1, 0, WHEEL_RIGHT_DIR) == 6653);
    WheelPI pi[2] = {0};
    assert(wheel_pi_command(&pi[0], 0, 1, 0) < 0);
    assert(wheel_pi_command(&pi[1], 1, 1, 0) > 0);
    for (int side=0; side<2; side++) {
        float before = pi[side].integral;
        assert(abs(wheel_pi_command(&pi[side], side, 100, 0)) == 16384);
        assert(pi[side].integral == before);
        assert(!wheel_pi_command(&pi[side], side, NAN, 0) && pi[side].integral == 0);
    }
    for (int w = -50; w <= 50; w++)
    {
        assert(w * wheel_pi_command(&pi[1], 1, 0, w) <= 0);
        assert(w * wheel_pi_command(&pi[0], 0, 0, w) <= 0);
    }
    wheel_prbs_id_init();
    wheel_prbs_id.duration_ms = 336;
    wheel_prbs_id.ramp_ms = 32;
    wheel_prbs_id.chip_period_ms = 8;
    wheel_prbs_id.max_current = wheel_prbs_id.amplitude_current = 8193;
    start(); stopped(WHEEL_PRBS_BAD_CONFIG);
    wheel_prbs_id.max_current = wheel_prbs_id.amplitude_current = 8192;
    for (int side = 0; side < 2; side++)
    {
        wheel_prbs_id.wheel_select = side;
        start();
        int sum = 0, peak = 0;
        for (int i = 0; i < 336; i++)
        {
            int cmd = wheel_prbs_id.commanded_current;
            assert((side ? wheel_prbs_id_left_command() : wheel_prbs_id_right_command()) == 0);
            assert(abs(cmd) <= 8192 && (i < 256 || cmd == 0));
            if (abs(cmd) > peak) peak = abs(cmd);
            sum += cmd;
            if (i % 16 == 15) assert(sum == 0);
            tick();
        }
        assert(peak == 8192 && wheel_prbs_id.sample_count == 336);
        stopped(WHEEL_PRBS_COMPLETE);
    }
    start(); r.speed_rpm = 6306; tick(); assert(wheel_prbs_id_is_active());
    r.speed_rpm = -6622; tick(); stopped(WHEEL_PRBS_OVERSPEED);
    start(); l.temperature = 50; tick(); stopped(WHEEL_PRBS_HOT);
    start(); l.speed_rpm = 51; tick(); stopped(WHEEL_PRBS_INTERLOCK);
    start(); wheel_prbs_id_update(NULL, &r, 1, 550000, 550000); stopped(WHEEL_PRBS_FAULT);
    start(); wheel_prbs_id_update(&l, &r, 1, 900000, 550000); stopped(WHEEL_PRBS_TIMING);
    start(); for (int i=0; i<4; i++) wheel_prbs_id_update(&l, &r, 1, 550000, 550000);
    stopped(WHEEL_PRBS_STALE);
    start(); wheel_prbs_id.sample_count = 10000; tick(); stopped(WHEEL_PRBS_LOG_ERROR);
    start(); wheel_prbs_id.stop_request = 1; tick(); stopped(WHEEL_PRBS_STOPPED);
    for (int profile = 1; profile <= 3; profile++)
    {
        wheel_prbs_id.profile = profile;
        wheel_prbs_id.duration_ms = profile == 2 ? 4080 : 3000;
        wheel_prbs_id.ramp_ms = 160;
        wheel_prbs_id.chip_period_ms = 40;
        wheel_prbs_id.amplitude_current = wheel_prbs_id.max_current =
            profile == 1 ? 2458 : profile == 2 ? 3277 : 2567;
        start();
        int peak = 0, sum = 0;
        for (unsigned i = 0; i < wheel_prbs_id.duration_ms; i++)
        {
            int cmd = wheel_prbs_id.commanded_current;
            sum += cmd;
            if (abs(cmd) > peak) peak = abs(cmd);
            if (profile == 1 && i == 100) r.speed_rpm = 5100;
            if (profile == 1 && i > 100) { assert(!cmd); r.speed_rpm = 0; }
            if (profile == 3 && i >= 1000) assert(!cmd);
            tick();
        }
        assert(peak == wheel_prbs_id.max_current);
        if (profile == 2) assert(sum == 0);
        stopped(WHEEL_PRBS_COMPLETE);
    }
    /* 宽域模式，直接运行与板端相同的 1 kHz 状态机。 */
    l.previous_tx = r.previous_tx = 1;
    int16_t ref[10000];
    for (int mode = 4; mode <= 7; mode++)
    {
        wheel_prbs_id.profile = mode;
        wheel_prbs_id.seed = 93;
        wheel_prbs_id.chip_period_ms = 8;
        wheel_prbs_id.ramp_ms = (mode == 4 || mode == 6) ? 250 : 0;
        wheel_prbs_id.start_mhz = 200;
        wheel_prbs_id.end_mhz = 150000;
        wheel_prbs_id.start_current = 300;
        int limit = mode == 7 ? 410 : 1638;
        int drive = mode == 5 ? 8128 : mode == 4 ? 9000 : 8000;
        wheel_prbs_id.duration_ms = drive + 1000;
        wheel_prbs_id.amplitude_current = wheel_prbs_id.max_current = limit + 1;
        start(); stopped(WHEEL_PRBS_BAD_CONFIG);
        wheel_prbs_id.amplitude_current = wheel_prbs_id.max_current = limit;
        for (int side = 0; side < 2; side++)
        {
            wheel_prbs_id.wheel_select = wheel_prbs_id.invert_sequence = side;
            start();
            assert(wheel_prbs_id.drive_ms == (unsigned)drive);
            assert(wheel_prbs_id.period_ms == (mode==4 ? 0 : mode==5 ? 2032 : mode==6 ? 1000 : 4000));
            int peak=0, sum=0, ones=0;
            double phi=0;
            for (int i=0; i<drive+1000; i++)
            {
                int cmd=wheel_prbs_id.commanded_current;
                assert(! (side ? wheel_prbs_id_left_command() : wheel_prbs_id_right_command()));
                if (side) assert(cmd == -ref[i]); else ref[i]=cmd;
                assert(abs(cmd)<=limit && (i<drive || !cmd));
                if (abs(cmd)>peak) peak=abs(cmd);
                sum+=cmd;
                if (mode==4 && i<drive)
                {
                    double f=.2*pow(750.,(double)i/(drive-1));
                    assert(fabs(wheel_prbs_id.frequency_mhz-1000*f)<.51);
                    double amp=300+(limit-300)*(f-.2)/149.8;
                    double env=fmin(1.,fmin(i,drive-1-i)/250.);
                    assert(fabs(cmd-(side?-1:1)*amp*env*sin(phi))<.51);
                    phi+=3.141592653589793*f*(1+pow(750.,1./(drive-1)))/1000.;
                }
                if (mode==5 && i<drive)
                {
                    if (i<1016 && i%8==0 && cmd>0) ones++;
                    assert(abs(cmd)==limit);
                    if(i>=1016) assert(cmd==-ref[i-1016]*(side?-1:1));
                }
                if (mode==6 && i>=1250 && i<7750) assert(cmd==ref[i-1000]*(side?-1:1));
                if (mode==7 && i==1000) assert(cmd==(side?-limit:limit));
                tick();
            }
            assert(peak>limit/2);
            if (mode==5) assert(ones==(side?63:64));
            if (mode==5 || mode==7) assert(sum==0);
            stopped(WHEEL_PRBS_COMPLETE);
        }
        start(); l.previous_tx=2; tick(); stopped(WHEEL_PRBS_TX_ERROR); l.previous_tx=1;
        start(); wheel_prbs_id.stop_request=1; tick(); stopped(WHEEL_PRBS_STOPPED);
        wheel_prbs_id.duration_ms=10001; start(); stopped(WHEEL_PRBS_BAD_CONFIG);
    }
    wheel_prbs_id.profile=4;
    wheel_prbs_id.duration_ms=9000;
    wheel_prbs_id.ramp_ms=200;
    wheel_prbs_id.start_mhz=wheel_prbs_id.end_mhz=5000;
    wheel_prbs_id.start_current=410;
    start(); assert(wheel_prbs_id_is_active());
    wheel_prbs_id.end_mhz=150001;
    tick(); assert(wheel_prbs_id.frequency_mhz==5000);
    r.temperature=50; tick(); stopped(WHEEL_PRBS_HOT);
    start(); stopped(WHEEL_PRBS_BAD_CONFIG);
    wheel_prbs_id.profile=5; wheel_prbs_id.ramp_ms=0;
    wheel_prbs_id.duration_ms=9128; wheel_prbs_id.seed=128;
    start(); stopped(WHEEL_PRBS_BAD_CONFIG);
    wheel_prbs_id.seed=93; wheel_prbs_id.duration_ms=9127;
    start(); stopped(WHEEL_PRBS_BAD_CONFIG);
    return 0;
}
