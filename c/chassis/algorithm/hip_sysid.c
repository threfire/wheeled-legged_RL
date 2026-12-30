/**
 * @file hip_sysid.c
 * @brief 髋关节辨识，单一底盘任务负责命令、采样和快照发布。
 * @note HIP3 支持单轴及同腿双轴激励，控制板按真实时间独立结束采集。
 */
#include "hip_sysid.h"
#if HOLEPASS_HIP_SYSID
#include "sysid_stream.h"
#include "leg_position.h"
#include "leg_speed.h"
#include <math.h>
#include <string.h>
#include "hip_mech_drive.h"
#include "hip_drive.h"

volatile HipSysId hip_sysid __attribute__((aligned(32))) = {
    .duration_ms = 2000, .leg_select = 2, .joint_select = 2
};

/* 被动手动测试的采集范围，不作为机械行程或主动控制限幅。 */
static HipSysId state = {
    .magic = HIP_ID_MAGIC, .version = HIP_ID_VERSION, .capabilities = HIP_ID_CAPS,
    .state_size = sizeof(HipSysId), .record_size = sizeof(HipSample),
    .capacity = HIP_ID_CAPACITY, .sample_period_us = HIP_ID_PERIOD_US,
    .compiled_enabled = 1, .model_id = 2, .stale_us = 5000,
    .zero_offset = {HIP_LR_ZERO_RAD, HIP_LF_ZERO_RAD, HIP_RR_ZERO_RAD, HIP_RF_ZERO_RAD},
    .direction = {1, 1, -1, -1}, .max_joint_velocity = 8.0f,
#if !HOLEPASS_HIP_ACTIVE
    .min_leg_length = 0.095f, .max_leg_length = 0.415f,
    .min_leg_angle = -1.75f, .max_leg_angle = 1.75f
#else
    .min_leg_length = 0.115f, .max_leg_length = 0.0f,
    .min_leg_angle = -(float)LEG_DOWN_RAD, .max_leg_angle = (float)LEG_DOWN_RAD,
    /* limits[21] 为已验证固件的模式位图，当前 0..12 内开放 6、10、11、12。 */
    .limits = {50, 1500, 40, 20, 10, 200, 500, 5,
               250,
               40, 500, 2, 100, 65535, 200,
               HIP_ID_MAX_SPEED_MRAD_S, HIP_ID_MAX_TRAVEL_MRAD, 1570, 5500, 40, 2940,
               0x9C40U, 35000, 5000, 450, 1571, 40000, 100, 220, 250, 500, 3000},
#endif
};
static volatile HipRx received[4];
static uint32_t start_cycles, start_tick, last_tick, last_us, last_tx, publish_tick;
static uint32_t last_change[4];

void hip_rx_store(unsigned i, const uint8_t *data, uint32_t cycles)
{
    if (i >= 4 || !data) return;
    for (unsigned j = 0; j < 6; ++j) received[i].data[j] = data[j];
    received[i].cycles = cycles;
    received[i].seq++;
}

void hip_rx_copy(HipRx out[4])
{
    if (!out) return;
    for (unsigned i = 0; i < 4; ++i) out[i] = received[i];
}

static void publish(uint32_t ticks)
{
    /* 不覆盖探针独占的前 32 字节。序号之外的字段在本地组装好再发布。 */
    hip_sysid.snapshot_seq++;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    volatile uint8_t *dst = (volatile uint8_t *)&hip_sysid;
    const uint8_t *src = (const uint8_t *)&state;
    unsigned end = sizeof(state);
#if HOLEPASS_HIP_ACTIVE
    end = offsetof(HipSysId, options);
#endif
    for (unsigned i = offsetof(HipSysId, magic); i < end; ++i) dst[i] = src[i];
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    hip_sysid.snapshot_seq++;
    publish_tick = ticks;
}

static uint32_t feedback(const HipRx rx[4], uint32_t now, uint32_t scale, uint32_t ticks)
{
    uint32_t faults = 0;
    state.valid_mask = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        const uint8_t *d = rx[i].data;
        if (state.feedback_seq[i] != rx[i].seq) last_change[i] = ticks;
        state.feedback_seq[i] = rx[i].seq;
        /* 防止 DWT 回绕后把长时间未更新的帧重新判为新鲜。 */
        uint32_t age = (rx[i].seq && ticks - last_change[i] < 65U)
                       ? (now - rx[i].cycles) / scale : UINT32_MAX;
        state.feedback_age_us[i] = age;
        state.motor_status[i] = d[0] >> 4;
        if (age > state.stale_us) faults |= 1U << HIP_STALE;
        else if (state.motor_status[i] > 1U) faults |= 1U << HIP_MOTOR;
        else state.valid_mask |= 1U << i;

        /* 协议 v1 原始 MIT 数据，位置 16 位，速度和力矩各 12 位。 */
        float p = ((d[1] << 8) | d[2]) * 6.28318f / 65535.0f - 3.14159f;
        float v = ((d[3] << 4) | (d[4] >> 4)) * 90.0f / 4095.0f - 45.0f;
        float t = (((d[4] & 15) << 8) | d[5]) * 108.0f / 4095.0f - 54.0f;
        state.raw_angle[i] = p;
        state.joint_angle[i] = state.direction[i] * remainderf(p - state.zero_offset[i], 6.28318530718f);
        state.joint_velocity[i] = state.direction[i] * v;
        state.torque_feedback[i] = state.direction[i] * t;
    }
    for (unsigned j = 0; j < 2; ++j)
    {
        unsigned f = 2*j, r = f+1; /* model front1/rear1 = motor back/ahead */
        if (((state.valid_mask >> f) & 3U) != 3U)
        {
            /* 无效通道由 valid_mask 标识，避免向 JSON 接口传非有限数。 */
            state.leg_length[j] = state.leg_angle[j] = 0.0f;
            state.leg_velocity[j] = state.leg_angular_velocity[j] = 0.0f;
            state.wheel_x[j] = state.wheel_z[j] = 0.0f;
            continue;
        }
        double l, p, dl, dp;
        leg_position(state.joint_angle[r], state.joint_angle[f], &l, &p);
        leg_speed(state.joint_velocity[r], state.joint_velocity[f],
                  state.joint_angle[r], state.joint_angle[f], &dl, &dp);
        state.leg_length[j] = (float)l;
        state.leg_angle[j] = (float)leg_body_angle(p);
        state.leg_velocity[j] = (float)dl;
        state.leg_angular_velocity[j] = (float)dp;
        state.wheel_x[j] = (float)(l * cos(p));
        state.wheel_z[j] = (float)(-l * sin(p));
        if (!isfinite(l) || !isfinite(state.leg_angle[j])) faults |= 1U << HIP_MOTOR;
    }
    return faults;
}

#if defined(HOLEPASS_PREPARE_TEST)
const HipSysId *prepare_feedback(const HipRx rx[4], uint32_t cycles, uint32_t scale,
                                 uint32_t tick, uint32_t *faults)
{
    *faults = feedback(rx, cycles, scale, tick);
    return &state;
}
#endif

static void fail(uint32_t faults)
{
    state.fault_code = faults;
    for (unsigned i = HIP_MOTOR; i <= HIP_ANGLE; ++i)
        if (faults & (1U << i)) { state.status = i; break; }
}

#if HOLEPASS_HIP_ACTIVE
/** @brief 本周期的 CAN 请求与结果。 */
static HipSample command;
#endif

static void record(const HipRx rx[4], uint32_t index, uint32_t us)
{
    HipSample sample = {.sample_index = index, .timestamp_us = us};
    for (unsigned i = 0; i < 4; ++i)
    {
        memcpy(sample.motor[i].data, rx[i].data, 6);
        sample.motor[i].seq = (uint16_t)rx[i].seq;
        uint32_t age = state.feedback_age_us[i];
        sample.motor[i].age_us = age < UINT16_MAX ? (uint16_t)age : UINT16_MAX;
    }
#if HOLEPASS_HIP_ACTIVE
    memcpy(sample.code, command.code, sizeof(sample.code));
    sample.queued = command.queued;
    sample.confirmed = command.confirmed;
    sample.phase = command.phase;
    sample.axis = command.axis;
    sample.target = command.target;
#endif
    hip_log_write(state.sample_count, &sample);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    state.sample_count++;
}

#if !HOLEPASS_HIP_ACTIVE
void hip_id_tick(const HipRx rx[4], uint32_t cycles, uint32_t cycles_us,
                 uint32_t ticks, uint8_t interlock_ok, uint32_t tx_errors)
{
    if (!rx || !cycles_us) return;
    uint32_t start = hip_sysid.start_request;
    uint8_t previous = state.status;
    uint32_t faults = feedback(rx, cycles, cycles_us, ticks);
    (void)interlock_ok;
    if (tx_errors != last_tx) faults |= 1U << HIP_TX;
    last_tx = tx_errors;
    /* 被动专用固件没有轮端激励入口，冲突请求必须明确拒绝。 */
    if (start && previous != HIP_RUNNING && start != state.start_ack)
    {
        uint32_t duration = hip_sysid.duration_ms;
        uint8_t mode = hip_sysid.profile, leg = hip_sysid.leg_select, joint = hip_sysid.joint_select;
        if (!duration || duration > HIP_ID_CAPACITY || mode > 1 || leg > 2 || joint > 2)
            faults |= 1U << HIP_CONFIG;
        if (!faults)
        {
            state.log_valid = 0;
            state.ready = 0;
            publish(ticks);
            stream_begin(start, duration);
            state.run_id = start;
            state.active_duration_ms = duration;
            state.active_profile = mode;
            state.active_leg = leg;
            state.active_joint = joint;
            state.sample_count = state.elapsed_ms = state.fault_code = 0;
            state.missed_ticks = state.dropped_samples = 0;
            state.status = HIP_RUNNING;
            state.log_valid = 1;
            start_cycles = cycles;
            start_tick = last_tick = ticks;
            last_us = 0;
        }
        else if (!state.log_valid) fail(faults);
    }
    if (start) state.start_ack = start;
    if (state.status == HIP_RUNNING)
    {
        uint32_t us = (cycles - start_cycles) / cycles_us;
        uint32_t index = ticks - start_tick;
        state.elapsed_ms = us / 1000U;
        if (state.sample_count)
        {
            uint32_t step = ticks - last_tick;
            if (!step || us <= last_us || us - last_us > 5000U || step > 5U)
                faults |= 1U << HIP_TIMING;
            if (step > 1U)
            {
                state.missed_ticks += step - 1U;
                uint32_t end = index < state.active_duration_ms ? index : state.active_duration_ms;
                if (end > last_tick - start_tick + 1U)
                    state.dropped_samples += end - (last_tick - start_tick + 1U);
            }
        }
        last_tick = ticks;
        last_us = us;
        if (faults) fail(faults);
        else if (us >= state.active_duration_ms * 1000U)
            state.status = HIP_COMPLETE;
        else if (index < state.active_duration_ms)
        {
            if (state.sample_count >= HIP_ID_CAPACITY) fail(1U << HIP_LOG);
            else record(rx, index, us);
        }
    }
    state.ready = !faults && state.status != HIP_RUNNING;
    if (start || previous != state.status || ticks - publish_tick >= 10U || !hip_sysid.snapshot_seq)
        publish(ticks);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (sysid_stream.status == HIP_RUNNING && state.status != HIP_RUNNING)
        stream_finish(state.fault_code && state.status == HIP_COMPLETE ? HIP_LOG : state.status);
    if (start) hip_sysid.start_request = 0;
    if (hip_sysid.stop_request) hip_sysid.stop_request = 0;
}
#else
/** @brief 主动试验各阶段。结束后持续检查失能回报。 */
enum { OFF, ARMING, DRIVE, DISARM };
static uint32_t heartbeat, beat_tick, off_seq[4], off_tick;
/* 仅在本轮显式选择前摆核验时生效，保留普通辨识参数和协议布局。 */
#define FORWARD_CHECK 0x46574431U  /* FWD1 */
static uint8_t forward_check;
static uint8_t axis, active_axes, sent_before, outcome;
static uint16_t sequence, sequence2;
static float leg_origin_length, leg_origin_angle;
enum { PRE_MS, POST_MS, REVERSE, GAP_MS, POSITIVE_MS, HALF_MS, SEED, STEP_MRAD, HOLD_MS, START_HZ, END_HZ, SPEED_MRAD_S, TRAVEL_MRAD, SWING_MRAD, FEEDBACK_MNM, START_SPEED };
enum { MIN_AMP, MAX_AMP, MIN_PRE, MIN_POST, MIN_PULSE, MAX_PULSE, MAX_GAP, MIN_HALF, MAX_HALF, MAX_STEP, MAX_HOLD, MIN_HZ, MAX_HZ, MAX_KP, MAX_KD, MAX_SPEED, MAX_TRAVEL, MAX_SWING, MAX_FEEDBACK, MIN_TRAIN, MAX_TRAIN, PROFILES,
       MECH_AMP, MECH_SPEED, MECH_TRAVEL, MECH_SWING, MECH_FEEDBACK, MECH_MIN_STEP, MECH_MAX_STEP,
       MECH_MIN_HALF, MECH_MAX_HALF, SCAN_TRAVEL };

static int pair_mode(unsigned mode) { return mode == 8 || mode == 9 || mode == 11 || mode == 12; }
static int pd_mode(unsigned mode) { return mode == 4 || mode == 7 || mode == 10 || mode == 11 || mode == 12; }
/* profile 12 的请求字段保持 HIP3 布局。请求 kp=48000、kd=125 时，
 * 有效增益为 Kp=120 N·m/rad、Kd=2.5 N·m·s/rad。 */
#define HIP12_KP_SCALE 2.5f
#define HIP12_KD_SCALE 2.0f
#define HIP12_SPRING_FF_ENABLE 0

/** @brief 模式 10/11 才使用宽行程，原力矩波形保持原有上限。 */
static unsigned bound(unsigned mode, unsigned slot)
{
    if (mode == 6 && slot == MAX_AMP) return HIP_ID_SWEEP_MAX_AMP_MNM;
    if (mode >= 7)
    {
        if (slot == MAX_AMP) return state.limits[MECH_AMP];
        if (mode >= 10 && slot == MAX_TRAVEL) return state.limits[SCAN_TRAVEL];
        if (slot >= MAX_SPEED && slot <= MAX_FEEDBACK)
            return state.limits[MECH_SPEED + slot - MAX_SPEED];
    }
    return state.limits[slot];
}

/** @brief 只校验本次请求的副本。原始零值代表协议默认值。 */
static unsigned option(const uint16_t *o, unsigned key, unsigned fallback)
{
    return o[key] ? o[key] : fallback;
}

static int valid_wave(const uint16_t *o, unsigned mode, unsigned duration)
{
    const uint16_t *l = state.limits;
    unsigned pre = option(o, PRE_MS, 40), post = option(o, POST_MS, 20);
    if (pre < l[MIN_PRE] || post < l[MIN_POST] || duration <= pre + post ||
        o[REVERSE] > 1 || o[START_SPEED] > 300U || o[SPEED_MRAD_S] > bound(mode, MAX_SPEED) ||
        o[TRAVEL_MRAD] > bound(mode, MAX_TRAVEL) || o[SWING_MRAD] > bound(mode, MAX_SWING) ||
        o[FEEDBACK_MNM] > bound(mode, MAX_FEEDBACK)) return 0;
    unsigned span = duration - pre - post;
    if (mode == 10 || mode == 11)
    {
        unsigned half = o[HALF_MS], step = o[STEP_MRAD];
        unsigned second = o[POSITIVE_MS], peak = step > second ? step : second;
        unsigned period = 2U * half + o[HOLD_MS];
        /* 双轴复用 positive_ms 为前轴行程，gap_ms 为前轴延时，seed=1 同向。 */
        return post >= 60 && !o[START_HZ] && !o[END_HZ] &&
               (mode == 10 ? !(second || o[GAP_MS] || o[SEED]) : (second >= 50 && o[SEED] <= 1)) &&
               half >= 150 && step >= 50 && span > o[GAP_MS] && !((span - o[GAP_MS]) % period) &&
               peak < option(o, TRAVEL_MRAD, l[SCAN_TRAVEL]) &&
               1571U * peak <= option(o, SPEED_MRAD_S, l[MECH_SPEED]) * half;
    }
    if (mode == 12)
    {
        unsigned half = o[HALF_MS], length_mm = o[STEP_MRAD];
        unsigned angle_mrad = o[POSITIVE_MS], period = 2U * half + o[HOLD_MS];
        /* 可固定腿长做纯摆。新增的大摆幅仅支持慢速半程。 */
        return post >= 60 && !o[GAP_MS] && !o[START_HZ] && !o[END_HZ] &&
               o[SEED] <= 1 && half >= 150 && (length_mm || angle_mrad) && length_mm <= 300 &&
               angle_mrad <= 1000 && (angle_mrad <= 900 || half >= 1300) && span >= period;
    }
    if (mode == 7)
    {
        unsigned half = o[HALF_MS], step = o[STEP_MRAD];
        return !o[REVERSE] && !o[GAP_MS] && !o[POSITIVE_MS] && !o[SEED] &&
               !o[HOLD_MS] && !o[START_HZ] && !o[END_HZ] && post >= 60 &&
               step >= l[MECH_MIN_STEP] && step <= l[MECH_MAX_STEP] &&
               step < option(o, TRAVEL_MRAD, l[MECH_TRAVEL]) &&
               half >= l[MECH_MIN_HALF] && half <= l[MECH_MAX_HALF] && !(span % (2 * half));
    }
    if ((mode != 2 && (o[GAP_MS] || o[POSITIVE_MS])) ||
        (mode != 3 && mode != 8 && (o[HALF_MS] || o[SEED])) ||
        (mode != 4 && (o[STEP_MRAD] || o[HOLD_MS])) ||
        (mode != 6 && mode != 9 && (o[START_HZ] || o[END_HZ]))) return 0;
    if (mode == 2)
    {
        if (o[GAP_MS] > l[MAX_GAP] || span <= o[GAP_MS]) return 0;
        span -= o[GAP_MS];
        if (!o[POSITIVE_MS] && span % 2) return 0;
        unsigned pos = option(o, POSITIVE_MS, span / 2);
        return pos >= l[MIN_PULSE] && pos <= l[MAX_PULSE] &&
               span >= pos + l[MIN_PULSE] && span <= pos + l[MAX_PULSE];
    }
    if (mode == 5) return span >= l[MIN_PULSE] && span <= l[MAX_PULSE];
    if (span < l[MIN_TRAIN] || span > l[MAX_TRAIN]) return 0;
    if (mode == 3 || mode == 8)
    {
        unsigned half = option(o, HALF_MS, 10);
        return half >= l[MIN_HALF] && half <= l[MAX_HALF] && !(span % (2 * half));
    }
    if (mode == 4)
    {
        unsigned hold = option(o, HOLD_MS, 150);
        return option(o, STEP_MRAD, 40) <= l[MAX_STEP] && hold <= l[MAX_HOLD] && hold < span;
    }
    unsigned f0 = option(o, START_HZ, 5), f1 = option(o, END_HZ, 50);
    return (mode == 6 || mode == 9) && f0 >= l[MIN_HZ] && f0 <= l[MAX_HZ] &&
           f1 >= l[MIN_HZ] && f1 <= l[MAX_HZ];
}


uint32_t hip_leg_faults(float length, float angle, float front_nm, float rear_nm)
{
    uint32_t faults = 0;
    if (fabsf(front_nm) > 40.0f || fabsf(rear_nm) > 40.0f) faults |= 1U << HIP_TORQUE;
    if (length < state.min_leg_length) faults |= 1U << HIP_LENGTH;
    if (fabsf(angle) > state.max_leg_angle) faults |= 1U << HIP_ANGLE;
    return faults;
}

/** 单轴激励也检查同腿两轴。运行中仅使用启动时锁存的轴号。 */
static uint32_t guard(unsigned a, unsigned axes, unsigned phase)
{
    uint32_t faults = 0;
    unsigned leg = a / 2U, first = leg * 2U;
    for (unsigned i = 0; i < 4; ++i)
    {
        if (!(state.valid_mask & (1U << i))) faults |= 1U << HIP_STALE;
    }
    if (((state.valid_mask >> first) & 3U) == 3U)
        faults |= hip_leg_faults(state.leg_length[leg], state.leg_angle[leg],
                                state.torque_feedback[first], state.torque_feedback[first+1U]);
    if (phase == DRIVE && (state.enabled_mask & axes) != axes) faults |= 1U << HIP_MOTOR;
    return faults;
}

/* 闭环扫描。后轴默认正向，前轴默认负向，两者均相对本轮起点。 */
static float scan_delta(unsigned i, const uint16_t *o)
{
    float sign = o[REVERSE] ? -0.001f : 0.001f;
    if (i & 1U) return (o[SEED] ? sign : -sign) * option(o, POSITIVE_MS, o[STEP_MRAD]);
    return sign * o[STEP_MRAD];
}

static void leg_length_jacobian_numeric(float rear, float front, double *d_rear, double *d_front)
{
    const double h = 1.0e-4;
    double rear_p, rear_m, front_p, front_m, dummy;
    leg_position(rear + h, front, &rear_p, &dummy);
    leg_position(rear - h, front, &rear_m, &dummy);
    leg_position(rear, front + h, &front_p, &dummy);
    leg_position(rear, front - h, &front_m, &dummy);
    if (d_rear) *d_rear = (rear_p - rear_m) / (2.0 * h);
    if (d_front) *d_front = (front_p - front_m) / (2.0 * h);
}

static void spring_feedforward(float length_m, float length_velocity_mps,
                               float *tau_front, float *tau_rear)
{
    float l = fmaxf(0.115f, fminf(0.397f, length_m));
    /* profile12 多速度数据的腿空间等效力回归，单位 N、N/m、N·s/m。
     * 补偿力随腿长变化，速度项按目标腿长速度抵消气弹簧阻尼。 */
    float fleg = 193.25f - 284.43f * (0.397f - l) - 42.47f * length_velocity_mps;
    double d_rear, d_front;
    leg_length_jacobian_numeric(state.joint_angle[axis + 1U], state.joint_angle[axis],
                                &d_rear, &d_front);
    /* 气弹簧推动腿伸长，前馈取反以抵消该静态推力。 */
    if (tau_front) *tau_front = (float)(-fleg * d_front);
    if (tau_rear) *tau_rear = (float)(-fleg * d_rear);
}

static float scan_drive(unsigned i, unsigned n, float *target)
{
    const uint16_t *o = state.active_options;
    unsigned pre = option(o, PRE_MS, 40), end = state.active_duration_ms - o[POST_MS];
    if (n < pre || n >= end) return 0;
    unsigned half = o[HALF_MS], period = 2U * half + o[HOLD_MS];
    unsigned delay = i == axis ? 0 : o[GAP_MS];
    unsigned t = (n < pre + delay || n >= end - o[GAP_MS] + delay) ? 0 : (n - pre - delay) % period;
    int direction = t < half ? 1 : (t < half + o[HOLD_MS] ? 0 : -1);
    float phase = 3.14159265f * (direction > 0 ? t : direction ? period - t : half) / half;
    float delta = scan_delta(i, o);
    *target = state.origin[i] + 0.5f * delta * (1.0f - cosf(phase));
    float v = direction * 1570.79633f * delta * sinf(phase) / half;
    float tau = state.active_kp * (*target - state.joint_angle[i]) +
                state.active_kd * (v - state.joint_velocity[i]);
    float ramp = fminf(1.0f, 0.025f * fminf(n - pre, end - 1U - n));
    return ramp * fmaxf(-state.max_torque, fminf(state.max_torque, tau));
}

/** @brief 腿空间轨迹经闭链逆解转换为关节目标，再由双轴关节 PD 跟踪。
 * step_mrad 表示腿长行程 mm，positive_ms 表示腿角行程 mrad。
 * reverse=1 表示压缩，seed=1 表示腿角增加。kp/kd 为 Nm/rad 和 Nm·s/rad。
 */
static void leg_ik_joint_pd_drive(unsigned n, float *target_length)
{
    const uint16_t *o = state.active_options;
    unsigned pre = option(o, PRE_MS, 40), post = option(o, POST_MS, 20);
    unsigned end = state.active_duration_ms - post;
    unsigned leg = axis / 2U;
    *target_length = leg_origin_length;
    state.torque_cmd[axis] = state.torque_cmd[axis + 1U] = 0.0f;
    if (n < pre) return;

    unsigned half = o[HALF_MS], hold = o[HOLD_MS], t = n - pre;
    unsigned cycle = 2U * half + hold;
    float delta_l = (o[REVERSE] ? -1.0f : 1.0f) * o[STEP_MRAD] * 0.001f;
    float delta_a = (o[SEED] ? 1.0f : -1.0f) * o[POSITIVE_MS] * 0.001f;
    /* 轨迹只执行一次完整的压缩-保持-回程。回到起点后保持起点，
     * 禁止 unsigned 的 cycle-t 在 t>cycle 时下溢。 */
    float blend, target_angle, target_vl;
    if (n >= end)
    {
        /* 收尾阶段保持最长腿长目标，仅将 PD+前馈在 post_ms 内退坡到零。 */
        blend = (n < state.active_duration_ms) ?
                (float)(state.active_duration_ms - n) / (float)post : 0.0f;
        target_angle = leg_origin_angle;
        target_vl = 0.0f;
        *target_length = leg_origin_length;
    }
    else
    {
        unsigned ramp_ms = t < half ? t : (t < half + hold ? half : (t < cycle ? cycle - t : 0U));
        float phase = 3.14159265f * (float)ramp_ms / (float)half;
        float shape = 0.5f * (1.0f - cosf(phase));
        float direction = t < half ? 1.0f : (t < half + hold ? 0.0f : -1.0f);
        /* 轨迹末端不再提前把 blend 压到零，连续退坡由 post 阶段负责。 */
        blend = fminf(1.0f, 0.025f * (float)(n - pre));
        *target_length = leg_origin_length + blend * delta_l * shape;
        target_angle = leg_origin_angle + blend * delta_a * shape;
        target_vl = blend * direction * delta_l * 1.57079633f * sinf(phase) / (float)half;
    }

    float target_rear, target_front;
    LegToJoint(*target_length, target_angle + (float)LEG_DOWN_RAD, &target_rear, &target_front);
    float tau_ff_front = 0.0f, tau_ff_rear = 0.0f;
    if (HIP12_SPRING_FF_ENABLE)
        spring_feedforward(*target_length, target_vl, &tau_ff_front, &tau_ff_rear);
    /* 与策略部署一致，关节目标速度为零，阻尼项仅使用实测角速度。 */
    float tau_front = hip_zero_speed_pd(remainderf(target_front - state.joint_angle[axis], 6.2831853f),
                                        state.joint_velocity[axis], state.active_kp, state.active_kd);
    float tau_rear = hip_zero_speed_pd(remainderf(target_rear - state.joint_angle[axis + 1U], 6.2831853f),
                                       state.joint_velocity[axis + 1U], state.active_kp, state.active_kd);
    tau_front += tau_ff_front;
    tau_rear += tau_ff_rear;
    state.torque_cmd[axis] = blend * tau_front;
    state.torque_cmd[axis + 1U] = blend * tau_rear;
    state.torque_cmd[axis] = fmaxf(-state.max_torque, fminf(state.max_torque, state.torque_cmd[axis]));
    state.torque_cmd[axis + 1U] = fmaxf(-state.max_torque, fminf(state.max_torque, state.torque_cmd[axis + 1U]));
}

/** @brief 同腿双轴独立力矩输入，PRBS 用不同种子，扫频用正交相位。 */
static float drive_pair(uint32_t n, unsigned joint)
{
    const uint16_t *o = state.active_options;
    unsigned pre = option(o, PRE_MS, 40), post = option(o, POST_MS, 20);
    if (n < pre || n + post >= state.active_duration_ms) return 0.0f;
    n -= pre;
    unsigned span = state.active_duration_ms - pre - post;
    if (state.active_profile == 8)
    {
        unsigned half = option(o, HALF_MS, 10);
        uint16_t *seq = joint ? &sequence2 : &sequence;
        if (n && !(n % (2U * half))) *seq = (uint16_t)((*seq >> 1) ^ ((*seq & 1U) ? 0xB400U : 0U));
        unsigned bit = ((*seq & 1U) ^ ((n / half) & 1U));
        return bit ? state.max_torque : -state.max_torque;
    }
    float f0 = option(o, START_HZ, 5), f1 = option(o, END_HZ, 50);
    float phase = 0.006283185307f * n * (f0 + 0.5f * (f1 - f0) * n / span);
    return state.max_torque * (joint ? cosf(phase) : sinf(phase));
}

/** @brief 单轴方向脉冲、成对伪随机激励、位置小阶跃。时间从启动起算。 */
static float drive(uint32_t n)
{
    float limit = state.max_torque;
    const uint16_t *o = state.active_options;
    unsigned pre = option(o, PRE_MS, 40), post = option(o, POST_MS, 20);
    if (n < pre || n + post >= state.active_duration_ms) return 0;
    n -= pre;
    unsigned span = state.active_duration_ms - pre - post;
    float first = o[REVERSE] ? -limit : limit;
    if (state.active_profile == 2)
    {
        unsigned len = span - o[GAP_MS];
        unsigned pos = option(o, POSITIVE_MS, len / 2);
        unsigned width = o[REVERSE] ? len - pos : pos;
        return n < width ? first : n < width + o[GAP_MS] ? 0 : -first;
    }
    if (state.active_profile == 3)
    {
        unsigned half = option(o, HALF_MS, 10);
        if (!(n % (2 * half))) sequence = (sequence >> 1) ^ ((sequence & 1) ? 0xb400U : 0U);
        return ((sequence & 1) ^ ((n / half) & 1)) ? first : -first;
    }
    if (state.active_profile == 7)
    {
        return hip_mech_drive(axis, n, span, o[HALF_MS], state.step_rad, state.origin[axis],
                              state.joint_angle[axis], state.joint_velocity[axis], state.active_kp,
                              state.active_kd, limit, &command.target);
    }
    if (state.active_profile == 5) return first;
    if (state.active_profile == 6)
    {
        float f0 = option(o, START_HZ, 5), f1 = option(o, END_HZ, 50);
        return first * sinf(0.006283185307f * n * (f0 + 0.5f * (f1 - f0) * n / span));
    }
    command.target = state.origin[axis] + (n < option(o, HOLD_MS, 150) ? state.step_rad : 0);
    float tau = state.active_kp * (command.target - state.joint_angle[axis])
                - state.active_kd * state.joint_velocity[axis];
    return fmaxf(-limit, fminf(limit, tau));
}

/** @brief 先提交非目标轴，任一激励轴失败后两轴都进入失能。 */
static uint32_t dispatch(uint16_t special)
{
    uint32_t fault = 0;
    for (unsigned j = 1; j <= 4; ++j)
    {
        unsigned i = (axis + j) % 4;
        uint8_t selected = (active_axes & (1U << i)) != 0;
        uint16_t code = 2047;
        if (selected && special) code = special;
        else if (selected && !fault && state.torque_cmd[i] != 0)
        {
            /* 以中点对称量化，向零取整，避免实际编码超过授权幅值。 */
            float command_torque = state.torque_cmd[i];
            unsigned offset = (unsigned)(fabsf(command_torque) * (4095.0f / 108.0f) + 0.5f);
            if (offset) code = command_torque * state.direction[i] > 0 ? 2047 + offset : 2048 - offset;
        }
        if ((fault && selected) || ((state.phase == OFF || state.phase == DISARM) && (state.enabled_mask & (1U << i))))
            code = HIP_DISABLE;
        command.code[i] = code;
        if (hip_tx_send(i, code)) command.queued |= 1U << i;
        else fault = 1U << HIP_TX;
    }
    sent_before = 1;
    return fault;
}

/** @brief 启动时一次性锁存配置，运行中只处理停止和心跳。 */
uint32_t hip_direction_proof(unsigned a)
{
    if (a >= 4) return 0;
    uint8_t bytes[10];
    uint32_t zero_bits;
    memcpy(&zero_bits,(const void *)&state.zero_offset[a],sizeof(zero_bits));
    memcpy(bytes,&state.model_id,4);
    bytes[4]=(uint8_t)(a+1U);
    bytes[5]=(uint8_t)state.direction[a];
    memcpy(bytes+6,&zero_bits,4);
    uint32_t hash=2166136261U;
    for(unsigned i=0;i<sizeof(bytes);++i) hash=(hash^bytes[i])*16777619U;
    return hash ? hash : 1U;
}

static uint32_t begin_run(uint32_t token, uint32_t cycles, uint32_t ticks, uint32_t faults)
{
    uint32_t duration = hip_sysid.duration_ms;
    unsigned mode = hip_sysid.profile, leg = hip_sysid.leg_select, joint = hip_sysid.joint_select;
    unsigned a = 2 * leg + (joint == 2 ? 0U : joint);
    unsigned amp = hip_sysid.amplitude, kp = hip_sysid.kp, kd = hip_sysid.kd;
    uint8_t check = hip_sysid.proof == FORWARD_CHECK;
    if (check && (mode != 12 || hip_sysid.arm != token || !hip_sysid.heartbeat ||
                  hip_sysid.stop_request || state.enabled_mask || state.fault_code))
        return faults | (1U << HIP_LOCK);
    uint16_t o[16] = {0};
    const uint16_t *l = state.limits;
    if (mode > 12 || !(l[PROFILES] & (1U << mode)) || leg > 2 || joint > 2 || !duration || duration > HIP_ID_CAPACITY)
        return faults | (1U << HIP_CONFIG);
    if (mode >= 2)
    {
        uint8_t paired = pair_mode(mode);
        if (leg > 1 || (paired ? joint != 2 : joint > 1)) return faults | (1U << HIP_CONFIG);
        for (unsigned i = 0; i < 16; ++i) o[i] = hip_sysid.options[i];
        uint8_t axes = paired ? (uint8_t)(3U << a) : (uint8_t)(1U << a);
        if ((command.confirmed & axes) != axes) faults |= 1U << HIP_TX;
        /* profile 12 的腿长闭环参数由本轮配置直接控制，避免旧的通用
         * 激励校验再次把架空腿长测试挡在启动前。35 N·m/轴限幅仍在
         * begin_run 和驱动函数中保留。 */
        if (amp < l[MIN_AMP] || amp > bound(mode, MAX_AMP) || !valid_wave(o, mode, duration) ||
            (pd_mode(mode) && (!kp || kp > l[MAX_KP] || !kd || kd > l[MAX_KD])) ||
            (!pd_mode(mode) && (kp || kd))) faults |= 1U << HIP_CONFIG;
        if (mode == 12)
        {
            float origin_length = fmaxf(0.115f, fminf(0.397f, state.leg_length[leg]));
            float target_length = origin_length + (o[REVERSE] ? -1.0f : 1.0f) * o[STEP_MRAD] * 0.001f;
            float target_angle = state.leg_angle[leg] + (o[SEED] ? 1.0f : -1.0f) * o[POSITIVE_MS] * 0.001f;
            if (check)
            {
                /* 从实测角到机身系 -45°，禁止伸缩、反向或阶跃。 */
                if (o[STEP_MRAD] || o[SEED] || o[HALF_MS] < 1250 || o[POST_MS] < 80 ||
                    amp > 8000 || kp > 48000 || kd > 125 ||
                    fabsf(target_angle + 0.78539816f) > 0.005f ||
                    state.leg_length[leg] < 0.125f)
                    faults |= 1U << HIP_CONFIG;
                for (unsigned i = 0; i < 4; ++i)
                    if (fabsf(state.joint_velocity[i]) > 0.2f) faults |= 1U << HIP_SPEED;
            }
            if (!(target_length >= 0.115f && target_length <= 0.397f && fabsf(target_angle) <= (float)LEG_DOWN_RAD))
                faults |= 1U << HIP_CONFIG;
        }
        faults |= guard(a, axes, OFF);
    }
    if (faults) return faults;
    forward_check = check;
    beat_tick = ticks;
    state.heartbeat_age = 0;
    state.log_valid = state.ready = 0;
    publish(ticks);
    stream_begin(token, duration);
    state.run_id = token;
    state.active_duration_ms = duration;
    state.active_profile = mode;
    state.active_leg = leg;
    state.active_joint = joint;
    state.sample_count = state.elapsed_ms = state.fault_code = 0;
    state.missed_ticks = state.dropped_samples = 0;
    state.status = HIP_RUNNING;
    state.log_valid = 1;
    start_cycles = cycles;
    start_tick = last_tick = ticks;
    last_us = 0;
    axis = mode >= 2 ? a : 0;
    active_axes = pair_mode(mode) ? (uint8_t)(3U << axis) : (uint8_t)(1U << axis);
    state.phase = mode >= 2 ? ARMING : OFF;
    state.max_torque = mode >= 2 ? amp * 0.001f : 0;
    state.active_kp = pd_mode(mode) ? kp * 0.001f * (mode == 12 ? HIP12_KP_SCALE : 1.0f) : 0;
    state.active_kd = pd_mode(mode) ? kd * 0.01f * (mode == 12 ? HIP12_KD_SCALE : 1.0f) : 0;
    memcpy(state.active_options, o, sizeof(o));
    state.step_rad = mode == 4 ? option(o, STEP_MRAD, 40) * (o[REVERSE] ? -0.001f : 0.001f) : 0;
    if (mode == 7) state.step_rad = (a & 1U ? -0.001f : 0.001f) * o[STEP_MRAD];
    if (mode >= 10) state.step_rad = scan_delta(a, o);
    state.active_proof = 0;
    if (mode == 2) state.probe[axis] = 0;
    memcpy(state.origin, state.joint_angle, sizeof(state.origin));
    if (mode == 12)
    {
        /* 日志目标和逆解目标都使用工作空间内的起始腿长。 */
        leg_origin_length = fmaxf(0.115f, fminf(0.397f, state.leg_length[leg]));
        leg_origin_angle = state.leg_angle[leg];
    }
    sequence = option(o, SEED, 0x3d40);
    sequence2 = (uint16_t)(sequence ^ 0x5A5AU);
    if (!sequence2) sequence2 = 0x1D0FU;
    return 0;
}

/** @brief 完成、停止及故障均进入同一失能流程。 */
static void shutdown_run(uint8_t result, uint32_t ticks)
{
    outcome = result;
    state.phase = DISARM;
    for (unsigned i = 0; i < 4; ++i) off_seq[i] = state.feedback_seq[i];
    off_tick = ticks;
}

void hip_id_tick(const HipRx rx[4], uint32_t cycles, uint32_t cycles_us,
                 uint32_t ticks, uint8_t interlock_ok, uint32_t tx_errors)
{
    if (!rx || !cycles_us) return;
    uint32_t start = hip_sysid.start_request;
    uint32_t previous_phase = state.phase;
    uint8_t previous_status = state.status;
    uint32_t beat = hip_sysid.heartbeat;
    if (beat != heartbeat) beat_tick = ticks;
    heartbeat = beat;
    uint32_t faults = feedback(rx, cycles, cycles_us, ticks);
    state.enabled_mask = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        if (state.motor_status[i] == 1) state.enabled_mask |= 1U << i;
        if ((rx[i].data[0] & 15U) != i + 1)
        {
            faults |= 1U << HIP_MOTOR;
            state.probe[i] = 0;
        }
        state.torque_cmd[i] = 0;
    }
    command = (HipSample){.confirmed = hip_tx_confirmed()};
    if (start && hip_sysid.proof == FORWARD_CHECK && !interlock_ok)
        faults |= 1U << HIP_LOCK;
    if (tx_errors != last_tx || (sent_before && command.confirmed != 15)) faults |= 1U << HIP_TX;
    last_tx = tx_errors;
    if (start && start != state.start_ack)
    {
        state.reject = (state.status == HIP_RUNNING || state.phase != OFF)
                       ? 1U << HIP_CONFIG : begin_run(start, cycles, ticks, faults);
        state.start_ack = start;
    }
    if (start) hip_sysid.arm = 0;
    uint32_t us = (cycles - start_cycles) / cycles_us;
    uint32_t n = ticks - start_tick;
    uint16_t special = 0;
    uint8_t log = 0;
    if (state.status == HIP_RUNNING && state.phase != DISARM)
    {
        state.elapsed_ms = us / 1000U;
        if (state.sample_count)
        {
            uint32_t step = ticks - last_tick;
            if (step > 1) state.missed_ticks += step - 1;
            state.dropped_samples = state.missed_ticks;
            if (step != 1 || n >= HIP_ID_CAPACITY + 1U || us <= last_us || us - last_us > 1500 || us - last_us < 500 ||
                us > n * 1000U + 750U || us + 750U < n * 1000U) faults |= 1U << HIP_TIMING;
        }
        last_tick = ticks;
        last_us = us;
        if (state.phase)
        {
            faults |= guard(axis, active_axes, state.phase);
            if (forward_check)
            {
                state.heartbeat_age = ticks - beat_tick;
                if (!interlock_ok || hip_sysid.stop_request || state.heartbeat_age > 100U ||
                    (state.enabled_mask & ~active_axes)) faults |= 1U << HIP_LOCK;
                unsigned leg = axis / 2U;
                float angle = state.leg_angle[leg];
                if (angle < -0.88f || angle > leg_origin_angle + 0.06f) faults |= 1U << HIP_ANGLE;
                /* 397 mm 只限制逆解目标。自然伸长时反馈会受气弹簧和装配公差影响。 */
                if (leg_origin_length - state.leg_length[leg] > 0.008f)
                    faults |= 1U << HIP_LENGTH;
                for (unsigned i = axis; i <= axis + 1U; ++i)
                {
                    if (fabsf(state.joint_velocity[i]) > 2.5f) faults |= 1U << HIP_SPEED;
                    if (fabsf(state.torque_feedback[i]) > 10.0f) faults |= 1U << HIP_TORQUE;
                }
            }
            if (state.phase == ARMING)
            {
                if ((state.enabled_mask & active_axes) == active_axes) state.phase = DRIVE;
                else if (n >= 20) faults |= 1U << HIP_MOTOR;
                else if (!n) special = HIP_ENABLE;
            }
        }
        if (faults || n >= state.active_duration_ms)
        {
            uint8_t result = HIP_COMPLETE;
            if (state.phase) shutdown_run(result, ticks);
            else state.status = result;
            special = 0;
            state.fault_code |= faults;
        }
        else
        {
            log = 1;
            command.axis = state.phase ? axis : 255;
            command.target = state.origin[axis];
            if (state.phase == DRIVE)
            {
                if (state.active_profile == 12)
                    leg_ik_joint_pd_drive(n, &command.target);
                else if (state.active_profile >= 10)
                {
                    state.torque_cmd[axis] = scan_drive(axis, n, &command.target);
                    if (state.active_profile == 11)
                    {
                        float front_target;
                        state.torque_cmd[axis+1] = scan_drive(axis+1, n, &front_target);
                    }
                }
                else
                if (state.active_profile == 8 || state.active_profile == 9)
                {
                    state.torque_cmd[axis] = drive_pair(n, 0);
                    state.torque_cmd[axis + 1U] = drive_pair(n, 1);
                }
                else state.torque_cmd[axis] = drive(n);
            }
        }
    }
    if (state.phase == DISARM)
    {
        if (ticks - off_tick < 2)
            for (unsigned i = 0; i < 4; ++i) off_seq[i] = state.feedback_seq[i];
        state.fault_code |= faults;
        if (ticks - off_tick > 20) state.fault_code |= 1U << HIP_MOTOR;
        uint8_t disarmed = !(state.enabled_mask & active_axes) && (command.confirmed & active_axes) == active_axes;
        for (unsigned i = 0; i < 4; ++i)
            if ((active_axes & (1U << i)) &&
                (state.feedback_seq[i] == off_seq[i] || !(state.valid_mask & (1U << i)) || state.motor_status[i]))
                disarmed = 0;
        if (ticks - off_tick >= 3 && disarmed)
        {
            state.phase = OFF;
            state.status = outcome;
            if (!state.fault_code && outcome == HIP_COMPLETE && state.active_profile == 2)
                state.probe[axis] = state.run_id;
        }
        else special = HIP_DISABLE;
    }
    command.phase = state.phase;
    uint32_t tx_fault = dispatch(special);
    if (log) record(rx, n, us);
    if (tx_fault && (log || state.phase == DISARM))
    {
        state.fault_code |= tx_fault;
        if (state.phase == DRIVE || state.phase == ARMING) shutdown_run(HIP_STOPPED, ticks);
        state.torque_cmd[axis] = 0;
        if (pair_mode(state.active_profile)) state.torque_cmd[axis+1] = 0;
    }
    if (state.fault_code) fail(state.fault_code);
    state.ready = !faults && !tx_fault && state.phase == OFF && state.status != HIP_RUNNING;
    if (start || previous_phase != state.phase || previous_status != state.status ||
        ticks - publish_tick >= 10 || !hip_sysid.snapshot_seq)
        publish(ticks);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (sysid_stream.status == HIP_RUNNING && state.status != HIP_RUNNING && state.phase == OFF)
        stream_finish(state.fault_code && state.status == HIP_COMPLETE ? HIP_LOG : state.status);
    if (start && hip_sysid.start_request == start) hip_sysid.start_request = 0;
    if (hip_sysid.stop_request) hip_sysid.stop_request = 0;
}
#endif
#endif
