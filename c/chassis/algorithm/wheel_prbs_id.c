#include "wheel_prbs_id.h"
#include "hip_sysid.h"
#include "sysid_stream.h"

#include <stddef.h>
#include "wheel_drive.h"
#include "wheel_predict.h"
#include "wheel_bench.h"
#include <string.h>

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
    .duration_ms = 8000U,
    .seed = 0x3D40U,
    .record_size = 28U,
    .protocol_version = 3U,
};

#define PRBS_MAX_MS 10000U
#define PRBS_WARN_RPM ((int32_t)(400.0f * WHEEL_RATIO))
#define PRBS_STOP_RPM ((int32_t)(420.0f * WHEEL_RATIO))
#define PRBS_MAX_COUNTS 8192
#define PRBS_COAST_MS 80U
#define PRBS_STOP_TEMP 50U

#if HOLEPASS_HIP_SYSID
typedef HipSample StreamFrame;
#elif HOLEPASS_WHEEL_PRBS_ID
/* 前 20 字节保留原主日志，诊断、轮速预测和补齐字段同拍发布。 */
typedef struct {
    uint32_t period_cycles;
    float angle_rad;
    int16_t command, current, rpm, other_rpm;
    int8_t sign;
    uint8_t temperature;
    uint16_t tick;
    uint32_t diagnostic;
    int16_t prediction;
    uint16_t padding;
} StreamFrame;
_Static_assert(sizeof(StreamFrame) == 28 && offsetof(StreamFrame, diagnostic) == 20, "wheel LOG1");
#endif

#if HOLEPASS_WHEEL_PRBS_ID || HOLEPASS_HIP_SYSID
volatile SysidStream sysid_stream = {
    .magic = SYSID_MAGIC, .stride = sizeof(StreamFrame), .capacity = SYSID_SLOTS
};
volatile StreamFrame sysid_frames[SYSID_SLOTS] __attribute__((aligned(32)));

static void write_frame(uint32_t index, const StreamFrame *frame)
{
    stream_reserve(index);
    sysid_frames[SYSID_SLOT(index)] = *frame;
    stream_publish(index);
}
#endif

#if HOLEPASS_HIP_SYSID
void hip_log_write(uint32_t index, const HipSample *sample)
{
    if (sample && index < HIP_ID_CAPACITY) write_frame(index, sample);
}
#endif
#if HOLEPASS_WHEEL_PRBS_ID
static WheelPrediction prediction;
static WheelBench bench; /**< 每次独立试验重置 */
static const int16_t replay[500] = {
#include "wheel_replay.inc"
};
static uint8_t profile, coast;
static uint32_t sweep_start, sweep_end, drive_ms;
static int16_t sweep_current;
static double sweep_phase, sweep_hz, sweep_ratio;
static uint16_t period_ms;
static const uint8_t tone_hz[WHEEL_ID_TONES] = {3,5,9,13,19,27,37,49,63,81,99,121,147};
static const uint16_t tone_phase[WHEEL_ID_TONES] = {811,573,543,359,777,223,639,152,44,68,242,648,33};
#endif
static uint8_t invert;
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
#if HOLEPASS_WHEEL_PRBS_ID
    if (active && profile >= WHEEL_ID_PI && status != WHEEL_PRBS_COMPLETE)
    {
        uint32_t n = wheel_prbs_id.sample_count;
        if (n < PRBS_MAX_MS)
        {
            uint8_t r = active_wheel == WHEEL_PRBS_RIGHT;
            StreamFrame frame = {
                wheel_prbs_id.last_period_cycles, 0, 0,
                r ? wheel_prbs_id.right_feedback_current : wheel_prbs_id.left_feedback_current,
                r ? wheel_prbs_id.right_speed_rpm : wheel_prbs_id.left_speed_rpm,
                r ? wheel_prbs_id.left_speed_rpm : wheel_prbs_id.right_speed_rpm,
                (int8_t)(status << 1), r ? wheel_prbs_id.right_temp : wheel_prbs_id.left_temp,
                (uint16_t)(n + 1U), 0, 0, 0
            };
            write_frame(n, &frame);
            wheel_prbs_id.sample_count = n + 1U;
        }
    }
    bench = (WheelBench){0};
    prediction = (WheelPrediction){0};
#endif
    active = 0U;
    wheel_prbs_id.frequency_mhz = 0U;
    left_command = 0;
    right_command = 0;
    wheel_prbs_id.commanded_current = 0;
    wheel_prbs_id.status = (uint8_t)status;
#if HOLEPASS_WHEEL_PRBS_ID
    if (sysid_stream.status == WHEEL_PRBS_RUNNING) stream_finish(status);
#endif
}

#if HOLEPASS_WHEEL_PRBS_ID
/* 启动时锁存全部参数。宽域模式预留 1 s 零指令尾段，禁止截断周期。 */
static uint8_t wide_config(void)
{
    if (active_duration_ms > PRBS_MAX_MS || active_duration_ms <= WHEEL_ID_TAIL_MS)
        return 0;
    drive_ms = active_duration_ms - WHEEL_ID_TAIL_MS;
    if (profile == WHEEL_ID_FORWARD)
        return drive_ms == 2200U && !active_ramp_ms && !invert && active_max_current == 819;
    if (profile == WHEEL_ID_FAST_PI || profile == WHEEL_ID_FAST_LQI)
        return drive_ms == 5100U && !active_ramp_ms && active_max_current == 4915;
    if (profile >= WHEEL_ID_POLICY && profile <= WHEEL_ID_LQI_KF)
    {
        return drive_ms == (profile >= WHEEL_ID_PI ? 5100U : 3700U) && !active_ramp_ms &&
               (active_max_current == 1638 || active_max_current == 4915 ||
                active_max_current == PRBS_MAX_COUNTS);
    }
    if (profile == WHEEL_ID_PRBS7)
    {
        if (active_chip_period_ms < 2U || active_chip_period_ms > 32U ||
            active_ramp_ms || lfsr > 127U) return 0;
        period_ms = 254U * active_chip_period_ms;
        return drive_ms % period_ms == 0U && active_max_current <= WHEEL_ID_MAX_COUNTS &&
               (uint32_t)active_max_current * active_chip_period_ms <= 13120U;
    }
    if (profile == WHEEL_ID_TRIANGLE)
    {
        period_ms = 4000U;
        return !active_ramp_ms && active_max_current <= WHEEL_ID_LOW_COUNTS &&
               drive_ms % period_ms == 0U;
    }
    if (active_ramp_ms < 100U || active_ramp_ms > 500U || drive_ms < 2000U)
        return 0;
    if (profile == WHEEL_ID_MULTISINE)
    {
        period_ms = 1000U;
        return drive_ms >= 4000U && drive_ms % period_ms == 0U &&
               active_max_current <= WHEEL_ID_MAX_COUNTS;
    }
    if (profile != WHEEL_ID_CHIRP || sweep_start < 200U || sweep_end > 150000U ||
        sweep_start > sweep_end || sweep_current <= 0 || sweep_current > active_max_current ||
        (sweep_start == sweep_end && sweep_current != active_max_current)) return 0;
    /* 低频限制起点和终点，幅值随频率线性插值。 */
    if (active_max_current > WHEEL_ID_MAX_COUNTS ||
        (sweep_start < 1000U && sweep_current > WHEEL_ID_LOW_COUNTS) ||
        (sweep_end < 1000U && active_max_current > WHEEL_ID_LOW_COUNTS)) return 0;
    sweep_phase = 0.0;
    sweep_hz = sweep_start * 0.001;
    sweep_ratio = exp(log((double)sweep_end / sweep_start) / (drive_ms - 1U));
    return 1;
}

static int16_t wide_command(uint32_t i)
{
    if (i >= drive_ms)
    {
        wheel_prbs_id.frequency_mhz = 0U;
        return 0;
    }
    int32_t sign = invert ? -1 : 1;
    if (profile == WHEEL_ID_PRBS7)
    {
        uint32_t chip = (i % period_ms) / active_chip_period_ms;
        int32_t value = ((lfsr & 1U) ^ (chip >= 127U)) ? 1 : -1;
        if ((i + 1U) % active_chip_period_ms == 0U)
        {
            uint16_t bit = ((lfsr >> 6) ^ (lfsr >> 5)) & 1U;
            lfsr = ((lfsr << 1) | bit) & 127U;
        }
        return (int16_t)(sign * value * active_amplitude_current);
    }
    if (profile == WHEEL_ID_TRIANGLE)
    {
        int32_t t = (int32_t)(i % period_ms);
        int32_t slope = t < 1000 ? t : (t < 3000 ? 2000 - t : t - 4000);
        return (int16_t)(sign * slope * active_amplitude_current / 1000);
    }
    float cmd = 0.0f;
    if (profile == WHEEL_ID_CHIRP)
    {
        /* 相位按相邻频率的梯形积分推进，限幅前保留小数计数。 */
        double k = sweep_end == sweep_start ? 0.0 :
                   (sweep_hz * 1000.0 - sweep_start) / (sweep_end - sweep_start);
        float amp = sweep_current + (float)k * (active_amplitude_current - sweep_current);
        wheel_prbs_id.frequency_mhz = (uint32_t)(sweep_hz * 1000.0 + 0.5);
        cmd = amp * sinf((float)sweep_phase);
        sweep_phase += 0.003141592653589793 * sweep_hz * (1.0 + sweep_ratio);
        if (sweep_phase >= 6.283185307179586) sweep_phase -= 6.283185307179586;
        sweep_hz *= sweep_ratio;
    }
    else
    {
        /* 固定相位下 1000 点峰值约 5.82623，保留少量量化余量。 */
        for (unsigned j = 0; j < WHEEL_ID_TONES; j++)
        {
            uint32_t phase = (i * tone_hz[j] + tone_phase[j]) % 1000U;
            cmd += sinf(0.00628318530718f * (float)phase);
        }
        cmd *= active_amplitude_current / 5.827f;
    }
    uint32_t edge = drive_ms - 1U - i;
    if (i < edge) edge = i;
    if (edge < active_ramp_ms) cmd *= (float)edge / active_ramp_ms;
    return (int16_t)(sign * lroundf(cmd));
}

/** @brief 高速单方向分级，20 ms 保持，依次到达 180、255、300 rpm。 */
static float fast_target(uint32_t i)
{
    uint32_t n = i / 20U;
    if (n < 5U) return 0.0f;
    if (n < 35U) return 6.0f * (n - 5U);
    if (n < 65U) return 180.0f;
    if (n < 85U) return 180.0f + 3.75f * (n - 65U);
    if (n < 115U) return 255.0f;
    if (n < 130U) return 255.0f + 3.0f * (n - 115U);
    if (n < 160U) return 300.0f;
    if (n < 210U) return 270.0f + 30.0f * cosf(0.2513274123f * (n - 160U));
    if (n < 245U) return (245U - n) * (300.0f / 35.0f);
    return 0.0f;
}

/** @brief 台架单轮速度对照。每 20 ms 更新目标，每 1 ms 计算电流。 */
static int16_t speed_test_command(uint32_t i, int16_t raw_rpm)
{
    if (i >= drive_ms)
    {
        bench = (WheelBench){0};
        return 0;
    }
    float peak = active_max_current == 1638 ? 20.0f : 100.0f;
    float target = 0.0f;
    if (i >= 100U && i < 500U) target = peak;
    if (i >= 500U && i < 900U) target = -peak;
    if (i >= 1300U && i < 3300U)
        target = 0.6f * peak * sinf(0.2513274123f * ((i - 1300U) / 20U));
    if (profile >= WHEEL_ID_PI && i >= 3700U && i < 4700U)
        target = 5.0f * sinf(0.2513274123f * ((i - 3700U) / 20U));
    if (profile == WHEEL_ID_FORWARD)
    {
        /* 缓升到 20 rpm，保持后撤流滑停。 */
        target = i < 100U ? 0.0f : fminf(20.0f, (i - 100U) / 10.0f);
    }
    else if (profile >= WHEEL_ID_FAST_PI) target = fast_target(i);
    if (invert) target = -target;
    float dir = active_wheel == WHEEL_PRBS_RIGHT ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR;
    float measured = raw_rpm / WHEEL_RATIO;
    if (profile >= WHEEL_ID_PI)
        return bench_command(&bench, &prediction, profile, active_wheel, target, measured, active_max_current);
    if (profile == WHEEL_ID_POLICY)
        return wheel_legacy_p_command(target * (3.14159265f / 300.0f),
                                    measured * (3.14159265f / 30.0f), dir);
    return wheel_model_command(&prediction, active_wheel == WHEEL_PRBS_RIGHT, dir * target, measured);
}

static int16_t experiment_command(uint32_t i, int32_t rpm)
{
    int32_t sign = invert ? -1 : 1;
    if (profile >= WHEEL_ID_CHIRP) return wide_command(i);
    if (profile == 1U)
    {
        if (rpm >= (int32_t)(320.0f * WHEEL_RATIO)) coast = 1U;
        if (coast || i >= 500U) return 0;
        int32_t ramp = i < 40U ? (int32_t)i : 40;
        return (int16_t)(sign * active_amplitude_current * ramp / 40);
    }
    if (profile == 3U) return i < 1000U ? (int16_t)(sign * replay[i / 2U]) : 0;
    return 0;
}

static uint32_t last_seq[2];
static uint8_t stale_ticks[2];
static uint8_t feedback_fresh(unsigned side, uint32_t seq)
{
    if (seq != last_seq[side])
        stale_ticks[side] = 0;
    else if (stale_ticks[side] < 4U)
        stale_ticks[side]++;
    last_seq[side] = seq;
    return seq != 0U && stale_ticks[side] < 4U;
}

static uint8_t config_valid(void)
{
    if (profile)
    {
        if (active_wheel > 1U || invert > 1U || active_amplitude_current <= 0 ||
            active_amplitude_current != active_max_current || !lfsr || lfsr > 0x7FFFU)
            return 0;
        if (profile >= WHEEL_ID_CHIRP) return wide_config();
        if (profile == 1U) return active_max_current <= 2458 && active_duration_ms == 3000U;
        if (profile == 3U) return active_max_current == 2567 && active_duration_ms == 3000U;
        return profile == 2U && active_max_current <= 3277 && active_chip_period_ms >= 4U &&
               active_chip_period_ms <= 40U && active_ramp_ms == 160U &&
               active_duration_ms == 4080U && 4000U % (2U * active_chip_period_ms) == 0U;
    }
    /* Above the original small-signal range use bounded, balanced pulse pairs. */
    if (active_max_current > 500 &&
        (active_chip_period_ms < 2U || active_chip_period_ms > 8U ||
         active_duration_ms > 592U || active_duration_ms <= PRBS_COAST_MS ||
         active_ramp_ms < 16U ||
         active_duration_ms - PRBS_COAST_MS <= 2U * active_ramp_ms ||
         (active_duration_ms - PRBS_COAST_MS) % (2U * active_chip_period_ms) != 0U))
        return 0U;
    return (uint8_t)(active_wheel <= WHEEL_PRBS_RIGHT &&
                     active_amplitude_current > 0 &&
                     active_max_current > 0 &&
                     active_max_current <= PRBS_MAX_COUNTS &&
                     lfsr != 0U && lfsr <= 0x7FFFU &&
                     invert <= 1U &&
                     active_duration_ms <= PRBS_MAX_MS &&
                     active_amplitude_current <= active_max_current &&
                     active_chip_period_ms >= 2U &&
                     active_duration_ms > (uint32_t)active_ramp_ms * 2UL);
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

#endif

void wheel_prbs_id_init(void)
{
#if HOLEPASS_WHEEL_PRBS_ID
    bench = (WheelBench){0};
    prediction = (WheelPrediction){0};
#endif
    active = 0U;
    wheel_prbs_id.frequency_mhz = 0U;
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
                          uint8_t motor_feedback_ok, uint32_t period_cycles, uint32_t cycles_per_ms)
{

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
    (void)period_cycles;
    (void)cycles_per_ms;
    stop_with_status(WHEEL_PRBS_IDLE);
    wheel_prbs_id.start_request = 0U;
    wheel_prbs_id.stop_request = 0U;
    return;
#else
    int32_t magnitude;
    int32_t scale_num = 1000;
    int32_t scale_den = 1000;
    uint8_t fresh_left = feedback_fresh(0, left ? left->feedback_seq : 0U);
    uint8_t fresh_right = feedback_fresh(1, right ? right->feedback_seq : 0U);
    wheel_prbs_id.ready = motor_feedback_ok && fresh_left && fresh_right;
    wheel_prbs_id.left_temp = left ? left->temperature : 0U;
    wheel_prbs_id.right_temp = right ? right->temperature : 0U;
    if (wheel_prbs_id.stop_request != 0U)
    {
        wheel_prbs_id.stop_request = 0U;
        wheel_prbs_id.start_request = 0U;
        stop_with_status(WHEEL_PRBS_STOPPED);
        return;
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
        profile = wheel_prbs_id.profile;
        sweep_start = wheel_prbs_id.start_mhz;
        sweep_end = wheel_prbs_id.end_mhz;
        sweep_current = wheel_prbs_id.start_current;
        period_ms = 0U;
        drive_ms = 0U;
        wheel_prbs_id.period_ms = 0U;
        wheel_prbs_id.drive_ms = 0U;
        coast = 0U;
        active_wheel = wheel_prbs_id.wheel_select;
        active_amplitude_current = wheel_prbs_id.amplitude_current;
        active_max_current = wheel_prbs_id.max_current;
        active_chip_period_ms = wheel_prbs_id.chip_period_ms;
        active_ramp_ms = wheel_prbs_id.ramp_ms;
        active_duration_ms = wheel_prbs_id.duration_ms;
        invert = wheel_prbs_id.invert_sequence;
        lfsr = wheel_prbs_id.seed;
        if (config_valid() == 0U)
        {
            stop_with_status(WHEEL_PRBS_BAD_CONFIG);
            return;
        }
        if (left->speed_rpm < -10 || left->speed_rpm > 10 ||
            right->speed_rpm < -10 || right->speed_rpm > 10)
        {
            stop_with_status(WHEEL_PRBS_INTERLOCK);
            return;
        }
        wheel_prbs_id.period_ms = period_ms;
        wheel_prbs_id.drive_ms = drive_ms;
        active = 1U;
        sequence_bit = (uint8_t)(lfsr & 1U);
        sequence_timer = 0U;
        wheel_prbs_id.peak_rpm = 0U;
        wheel_prbs_id.speed_warning = 0U;
        wheel_prbs_id.elapsed_ms = 0U;
        wheel_prbs_id.sample_count = 0U;
        bench = (WheelBench){0};
        prediction = (WheelPrediction){0};
        wheel_prbs_id.status = WHEEL_PRBS_RUNNING;
        stream_begin(0, active_duration_ms);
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

    wheel_prbs_id.last_period_cycles = period_cycles;
    if (!fresh_left || !fresh_right || !isfinite(left->angle_rad) || !isfinite(right->angle_rad))
    {
        stop_with_status(WHEEL_PRBS_STALE);
        return;
    }
    if (!cycles_per_ms || period_cycles < cycles_per_ms / 2U ||
        period_cycles > cycles_per_ms + cycles_per_ms / 2U)
    {
        stop_with_status(WHEEL_PRBS_TIMING);
        return;
    }
    const wheel_prbs_feedback_t *selected = active_wheel == WHEEL_PRBS_LEFT ? left : right;
    const wheel_prbs_feedback_t *other = active_wheel == WHEEL_PRBS_LEFT ? right : left;
    int32_t rpm = selected->speed_rpm;
    if (rpm < 0) rpm = -rpm;
    if (rpm > wheel_prbs_id.peak_rpm) wheel_prbs_id.peak_rpm = (uint16_t)rpm;
    if (rpm >= PRBS_WARN_RPM) wheel_prbs_id.speed_warning = 1U;
    if (rpm >= PRBS_STOP_RPM)
    {
        stop_with_status(WHEEL_PRBS_OVERSPEED);
        return;
    }
    if (left->temperature >= PRBS_STOP_TEMP || right->temperature >= PRBS_STOP_TEMP)
    {
        stop_with_status(WHEEL_PRBS_HOT);
        return;
    }
    uint32_t i = wheel_prbs_id.sample_count;
    if (i >= PRBS_MAX_MS || i >= active_duration_ms || i != wheel_prbs_id.elapsed_ms)
    {
        stop_with_status(WHEEL_PRBS_LOG_ERROR);
        return;
    }
    if (profile >= WHEEL_ID_CHIRP && (left->previous_tx != 1U || right->previous_tx != 1U))
    {
        stop_with_status(WHEEL_PRBS_TX_ERROR);
        return;
    }
    if (other->speed_rpm < -50 || other->speed_rpm > 50)
    {
        stop_with_status(WHEEL_PRBS_INTERLOCK);
        return;
    }
    /* 高速模式只接受独立的 6 A 配置。持续核对带符号原始轮速，偏差过大即撤流。 */
    uint8_t fast = profile == WHEEL_ID_FAST_PI || profile == WHEEL_ID_FAST_LQI;
    if (profile >= WHEEL_ID_POLICY && rpm >= (int32_t)((fast ? 320.0f : 160.0f) * WHEEL_RATIO))
    {
        stop_with_status(WHEEL_PRBS_OVERSPEED);
        return;
    }
    if (profile == WHEEL_ID_FORWARD &&
        (rpm >= (int32_t)(35.0f * WHEEL_RATIO) ||
         selected->speed_rpm * (active_wheel ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR) < -5.0f * WHEEL_RATIO))
    {
        stop_with_status(WHEEL_PRBS_INTERLOCK);
        return;
    }
    if (fast)
    {
        float forward = selected->speed_rpm * (active_wheel ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR) / WHEEL_RATIO;
        float tolerance = (i >= 1200U && i < 1300U) || (i >= 2200U && i < 2300U) ||
                          (i >= 3100U && i < 3200U) ? 15.0f : 45.0f;
        if (fabsf((invert ? -forward : forward) - fast_target(i)) > tolerance)
        {
            stop_with_status(WHEEL_PRBS_INTERLOCK);
            return;
        }
    }
    wheel_prbs_id.elapsed_ms++;
    uint32_t diagnostic = ((selected->feedback_seq & 255U) << 24) |
                        ((uint32_t)selected->previous_tx << 16) | selected->age_us;
    if (profile == 1U || profile == 3U || profile >= WHEEL_ID_CHIRP)
    {
        int16_t cmd = profile >= WHEEL_ID_POLICY ? speed_test_command(i, selected->speed_rpm)
                                                 : experiment_command(i, rpm);
        wheel_prbs_id.prbs_sign = (cmd > 0) - (cmd < 0);
        scale_num = cmd < 0 ? -cmd : cmd;
        scale_den = active_amplitude_current;
    }
    else if (profile == 2U || active_max_current > 500)
    {
        uint32_t pair_ms = 2U * active_chip_period_ms;
        uint32_t drive_ms = active_duration_ms - PRBS_COAST_MS;
        uint32_t offset = i % pair_ms;
        if (i && !offset && i < drive_ms) sequence_advance();
        wheel_prbs_id.prbs_sign = (sequence_bit ^ invert ^ (offset >= active_chip_period_ms)) ? 1 : -1;
        /* Hold the same envelope on both halves, then record free decay. */
        uint32_t start = i - offset;
        uint32_t edge = start + pair_ms;
        if (start >= drive_ms) edge = 0U;
        else if (drive_ms - start < edge) edge = drive_ms - start;
        scale_den = active_ramp_ms;
        scale_num = edge < active_ramp_ms ? (int32_t)edge : scale_den;
    }
    else
    {
        sequence_timer++;
        if (sequence_timer >= active_chip_period_ms)
        {
            sequence_timer = 0U;
            sequence_advance();
        }
        wheel_prbs_id.prbs_sign = (sequence_bit ^ invert) != 0U ? 1 : -1;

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
        wheel_prbs_id.commanded_current = 0;
    StreamFrame frame = {
        period_cycles, selected->angle_rad, wheel_prbs_id.commanded_current,
        selected->given_current, selected->speed_rpm, other->speed_rpm,
        (int8_t)wheel_prbs_id.prbs_sign, selected->temperature, (uint16_t)(i + 1U), diagnostic, 0, 0
    };
    /* 反馈在本拍发送前采集，先记录预测，再推进一个控制周期。 */
    float scaled = prediction.rpm * 64.0f;
    frame.prediction = (int16_t)fminf(32767.0f, fmaxf(-32768.0f, roundf(scaled)));
    wheel_predict_step(&prediction, active_wheel == WHEEL_PRBS_RIGHT, wheel_prbs_id.commanded_current);
    if (profile >= WHEEL_ID_PI)
    {
        /* 仅 10～12 模式复用原日志空间。故障拍在退出前另外记录。 */
        uint32_t bits;
        memcpy(&bits, &bench.integral, sizeof(bits));
        if (profile >= WHEEL_ID_PI_LPF)
        {
            /* 低半字为积分 × 100000，高半字为滤波轮速 × 128，均有符号。 */
            float speed = fminf(255.0f, fmaxf(-255.0f, bench.speed));
            /* 高速模式高半字改为 1/64 rpm，覆盖 300 rpm 平台。 */
            if (fast) speed = 0.5f * bench.speed;
            bits = (uint16_t)lroundf(bench.integral * 100000.0f) |
                   ((uint32_t)(uint16_t)lroundf(speed * 128.0f) << 16);
        }
        frame.diagnostic = bits;
        frame.prediction = (int16_t)roundf(bench.target * 64.0f);
        frame.angle_rad = bench.request;
        frame.sign = (int8_t)bench.saturated;
    }
    write_frame(i, &frame);
    wheel_prbs_id.sample_count = i + 1U;
    if (wheel_prbs_id.elapsed_ms >= active_duration_ms)
        stop_with_status(WHEEL_PRBS_COMPLETE);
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
