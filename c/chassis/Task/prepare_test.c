/* 悬空收腿单次测试。四髋由本任务独占，复用 HIP3 收发和正式版 PREPARE/退档。 */
#include "FreeRTOS.h"
#include "task.h"
#include "CAN_receive.h"
#include "hip_sysid.h"
#include "prepare_release.h"
#include "policy_rc.h"
#include "INS_task.h"
#include "detect_task.h"
#include <string.h>

#if !HOLEPASS_PREPARE_TEST || !HOLEPASS_HIP_ACTIVE || defined(HOLEPASS_POLICY_SHADOW)
#error "Only for isolated prepare-test"
#endif
_Static_assert(configTICK_RATE_HZ == 1000, "1 ms samples");
enum { WAIT_DOWN, WAIT_MID, RETRACT, RELEASE, FINISHED, ABORTED };
enum { REQUEST = 0x50524550U, STOP = 0x53544f50U, MAX_HOLD_MS = 6000U };
extern const HipSysId *prepare_feedback(const HipRx *, uint32_t, uint32_t, uint32_t, uint32_t *);
extern uint8_t prepare_tx(unsigned, float, uint8_t);

#if HOLEPASS_TAKEOVER_SHADOW
#include "takeover_shadow.h"
#define PREPARE_SLOTS 1024U
#else
#define PREPARE_SLOTS 2048U
#endif
typedef struct {
    uint32_t seq, tick, phase, faults, rc_age, flags, age_us, tx_errors;
    float q[4], target[4], length[2], angle[2];
    int16_t dq_mrad[4], motor_cNm[4], feedback_cNm[4], dl_mm[2], rpm[2];
#if HOLEPASS_TAKEOVER_SHADOW
    TakeoverTrace shadow;
#endif
} PrepareFrame;
#if HOLEPASS_TAKEOVER_SHADOW
_Static_assert(sizeof(PrepareFrame) == 160, "takeover trace ABI");
#else
_Static_assert(sizeof(PrepareFrame) == 112, "prepare trace ABI");
#endif
volatile PrepareFrame prepare_frames[PREPARE_SLOTS];
volatile uint32_t prepare_seq, prepare_request;

#if HOLEPASS_ENTRY_SHADOW
#include "policy.h"
#include "policy_observation.h"
#include "wheel_pi.h"

/* 与 policy_shadow.py 的 CSV 列对齐。mode/s0 记录实际中档，seq 为取观测的帧号。
 * 只允许一次推理。和 PREPARE 发送路径不共享 action、力矩或轮端积分。 */
typedef struct {
    uint32_t seq, applied, ready, tick, age, mode, online, status, imu, epoch;
    int32_t s0, s1, ch3, ch0, height_mm, vx_mm_s;
    float wz, obs[35], action[6], target[4], nm[4], current[2], q[4], dq[4], wheel[2], integral[2];
} EntryFrame;
_Static_assert(sizeof(EntryFrame) == 320U, "entry trace ABI");
static EntryFrame entry;
volatile EntryFrame prepare_entry;
static StaticTask_t entry_tcb;
static StackType_t entry_stack[1024];
static TaskHandle_t entry_handle;
static volatile uint32_t prediction_done;

static void entry_worker(void *unused)
{
    (void)unused;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
#ifdef V3_HISTORY_FRAMES
        policy_reset();  /* 收稳检查只评估每轮独立的接管首帧。 */
#endif
        policy_predict(entry.obs, entry.action);
        __DMB();
        prediction_done = 1;
    }
}

/* 仅在原有四髋命令发送后采样。预测结束后在下一控制拍另取六轴反馈。 */
static void entry_observe(const PrepareFrame *f, const HipSysId *fb, const float imu[6],
                          const RC_ctrl_t *rc, uint8_t stable)
{
    static unsigned hold;
    const float rpm_to_rad = 3.14159265f / 30.0f / WHEEL_RATIO;
    if (!entry.seq) {
        for (unsigned i = 0; i < 4; ++i) if (f->target[i] != 0.0f) stable = 0;
        hold = stable ? hold + 1U : 0U;
        if (hold < 250U) return;
        entry.seq = f->seq;
        entry.tick = f->tick;
        entry.age = f->rc_age;
        entry.mode = POLICY_PREPARE;
        entry.online = ((f->flags >> 4) & 15U) << 2 | ((f->flags & 4U) ? 3U : 0U);
        entry.status = f->flags >> 16;
        entry.imu = (f->flags >> 3) & 1U;
        entry.epoch = 1;
        entry.s0 = rc->rc.s[0];
        entry.s1 = rc->rc.s[1];
        entry.ch3 = rc->rc.ch[RC_LEFT_Y];
        entry.ch0 = rc->rc.ch[RC_RIGHT_X];
        entry.height_mm = RC_HEIGHT_START_MM;
        /* S1 中、摇杆在死区。首次动作历史、轮角、速度指令和跳跃目标均为零。 */
        policy_observation_t obs = {0};
        obs.command_leg_length = entry.height_mm * 0.005f;
        memcpy(obs.body_angular_velocity, imu, 3 * sizeof(float));
        memcpy(obs.projected_gravity, imu + 3, 3 * sizeof(float));
        for (unsigned i = 0; i < 4; ++i) {
            obs.leg_position[i] = f->q[i];
            obs.motor_velocity[i] = fb->joint_velocity[i] * 0.1f;
        }
        obs.motor_velocity[4] = WHEEL_LEFT_DIR * f->rpm[0] * rpm_to_rad * 0.1f;
        obs.motor_velocity[5] = WHEEL_RIGHT_DIR * f->rpm[1] * rpm_to_rad * 0.1f;
        obs.gait_phase[0] = 1.0f;
        policy_observation_pack(&obs, entry.obs);
        for (unsigned i = 0; i < 35; ++i) if (!isfinite(entry.obs[i])) return;
        __DMB();
        xTaskNotifyGive(entry_handle);
    } else if (!entry.applied && prediction_done) {
        __DMB();
        entry.applied = f->tick;
        if (!stable || f->tick - entry.tick >= 40U) return;
        for (unsigned i = 0; i < 6; ++i) if (!isfinite(entry.action[i])) return;
        for (unsigned i = 0; i < 4; ++i) {
            entry.q[i] = f->q[i];
            entry.dq[i] = fb->joint_velocity[i];
        }
        if (!hip_policy_command(entry.action, entry.q, entry.dq, entry.target, entry.nm)) return;
        for (unsigned i = 0; i < 2; ++i) {
            WheelPI pi = {0};
            entry.wheel[i] = f->rpm[i] * rpm_to_rad;
            entry.current[i] = wheel_pi_command(&pi, i, entry.action[i+4], entry.wheel[i]);
        }
        prepare_entry = entry;
        __DMB();
        prepare_entry.ready = 1;
    }
}
#endif

void prepare_test_run(void)
{
    static PrepareRelease release;
    static float action[4];
    const motor_measure_t *w[2] = {get_wheel_left_measure_point(), get_wheel_right_measure_point()};
    uint32_t phase = WAIT_DOWN, since = 0, latched = 0, stable = 0, last_enable = 0;
    uint32_t last_tick = 0, last_errors = 0, mid = 0, timed_out = 0;
    const uint32_t scale = SystemCoreClock / 1000000U;
#if HOLEPASS_TAKEOVER_SHADOW
    unsigned settled = 0;
    uint8_t upper_seen = 0;
#endif
#if HOLEPASS_ENTRY_SHADOW
    entry_handle = xTaskCreateStatic(entry_worker, "entry", 1024U, NULL,
                                    uxTaskPriorityGet(NULL) - 1U, entry_stack, &entry_tcb);
    configASSERT(entry_handle != NULL);
#endif
    TickType_t wake = xTaskGetTickCount();
    for (;;) {
        PrepareFrame f = {0};
        float imu[6], nm[4] = {0};
        RC_ctrl_t rc;
        uint8_t valid = dr16_read(&rc, &f.rc_age);
        uint8_t imu_ok = INS_read_policy_imu(imu);
        unsigned mode_sw = valid ? rc.rc.s[POLICY_MODE_SW] : 0;
        uint32_t extra_flags = 0;
#if HOLEPASS_ENTRY_SHADOW || HOLEPASS_TAKEOVER_SHADOW
        uint8_t neutral = valid && policy_rc_neutral(&rc);
        extra_flags = (uint32_t)neutral << 14;
#endif
        HipRx rx[4];
        uint32_t mask = __get_PRIMASK();
        __disable_irq();
        hip_rx_copy(rx);
        f.rpm[0] = w[0]->speed_rpm;
        f.rpm[1] = w[1]->speed_rpm;
        uint32_t cycles = DWT->CYCCNT;
        __set_PRIMASK(mask);
        uint32_t now = f.tick = xTaskGetTickCount();
        uint32_t faults, status = 0;
        const HipSysId *fb = prepare_feedback(rx, cycles, scale, now, &faults);
        hip_tx_poll();
        uint32_t tx = hip_tx_confirmed();
        f.tx_errors = hip_tx_errors();
        uint8_t wheels = !toe_is_error(CHASSIS_MOTOR1_TOE) && !toe_is_error(CHASSIS_MOTOR2_TOE);
        if (!wheels || !valid || !imu_ok || toe_is_error(DBUS_TOE) ||
            !(DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk)) faults |= 1U << HIP_LOCK;
        if (now - last_tick > 2U) faults |= 1U << HIP_TIMING;
        if (tx != 15 || last_errors != f.tx_errors) faults |= 1U << HIP_TX;
        last_tick = now;
        last_errors = f.tx_errors;
        uint8_t still = 1;
        for (unsigned i = 0; i < 4; ++i) {
            status |= (uint32_t)fb->motor_status[i] << (4*i);
            if (fb->feedback_age_us[i] > f.age_us) f.age_us = fb->feedback_age_us[i];
            f.q[i] = fb->joint_angle[i];
            float dq = fb->joint_velocity[i];
            if (fabsf(dq) > 0.2f) still = 0;
            if (fabsf(dq) > 4.0f) faults |= 1U << HIP_SPEED;
            f.dq_mrad[i] = (int16_t)roundf(fmaxf(-32.f, fminf(32.f, dq))*1000.f);
            f.feedback_cNm[i] = (int16_t)roundf(fb->torque_feedback[i]*100.f);
        }
        for (unsigned i = 0; i < 2; ++i) {
            f.length[i] = fb->leg_length[i];
            f.angle[i] = fb->leg_angle[i];
            f.dl_mm[i] = (int16_t)roundf(fb->leg_velocity[i]*1000.f);
            faults |= hip_leg_faults(f.length[i], f.angle[i], fb->torque_feedback[2*i],
                                     fb->torque_feedback[2*i+1]);
            if (f.rpm[i] < -5 || f.rpm[i] > 5) still = 0;
        }
        uint8_t enable = 0;
        /* 保留上电自动使能，但仅在有效下档、四髋静止时执行。运动中不重试。 */
        if (phase == WAIT_DOWN && switch_is_down(mode_sw) && !faults && still &&
            status != 0x1111U && now - last_enable >= 100U) {
            last_enable = now;
            enable = 1;
        }
        if (status != 0x1111U) faults |= 1U << HIP_MOTOR;
        uint32_t request = prepare_request;
        if (request) prepare_request = 0;
#if HOLEPASS_TAKEOVER_SHADOW
        if (request == STOP || (phase < RETRACT && switch_is_up(mode_sw))) faults |= 1U << HIP_STOPPED;
#else
        if (request == STOP || switch_is_up(mode_sw)) faults |= 1U << HIP_STOPPED;
#endif
        if (phase == WAIT_DOWN) {
            stable = !faults && still && switch_is_down(mode_sw) ? stable + 1U : 0U;
            if (stable >= 500U && request == REQUEST) {
                phase = WAIT_MID;
                since = now;
            }
        }
        if (phase == WAIT_MID) {
            if (now - since >= 120000U || !still) faults |= 1U << HIP_LOCK;
#if HOLEPASS_ENTRY_SHADOW || HOLEPASS_TAKEOVER_SHADOW
            if (!neutral) faults |= 1U << HIP_LOCK;
#endif
            mid = !faults && switch_is_mid(mode_sw) ? mid + 1U : 0U;
            if (mid >= 50U) {
                phase = RETRACT;
                since = now;
            }
        }
        if (phase == RETRACT && !faults) {
            timed_out = now - since >= MAX_HOLD_MS;
            uint8_t retreat = switch_is_down(mode_sw) || timed_out;
#if HOLEPASS_TAKEOVER_SHADOW
            /* 仅允许一次上拨。提前拨上、摇杆偏移或退出上档均走正常卸力。 */
            if (!neutral || (switch_is_up(mode_sw) && settled < 250U) ||
                (upper_seen && !switch_is_up(mode_sw))) retreat = 1;
            if (switch_is_up(mode_sw)) upper_seen = 1;
#endif
            if (retreat) {
                phase = RELEASE;
                since = now;
            } else {
                prepare_move_step(action, f.q, now == since);
                if (!hip_policy_command(action, f.q, fb->joint_velocity, f.target, nm))
                    faults |= 1U << HIP_JOINT;
            }
        }
        if (phase == RELEASE && !faults) {
            if (!prepare_release_step(&release, now, now == since, 1, action, f.length, f.q,
                                      fb->joint_velocity, f.target, nm)) {
                phase = FINISHED;
                memset(nm, 0, sizeof(nm));
            }
        }
        if (phase >= WAIT_MID && phase <= RELEASE && faults) {
            latched = faults;
            phase = ABORTED;
            memset(nm, 0, sizeof(nm));
        }
        /* 等待电源时不向断电总线灌帧。四髋正常时保持零力矩轮询。 */
        if (wheels || phase != WAIT_DOWN) {
            for (unsigned i = 0; i < 4; ++i) {
                if (!prepare_tx(i, nm[i], enable) && phase >= WAIT_MID && phase <= RELEASE) {
                    latched |= 1U << HIP_TX;
                    phase = ABORTED;
                    memset(nm, 0, sizeof(nm));
                }
            }
        }
        for (unsigned i = 0; i < 4; ++i) f.motor_cNm[i] = (int16_t)roundf(nm[i]*100.f);
        f.phase = phase;
        f.faults = latched ? latched : faults;
        f.flags = mode_sw | (wheels << 2) | (imu_ok << 3) | (fb->valid_mask << 4) |
                  (tx << 8) | ((stable >= 500U) << 12) | (timed_out << 13) | extra_flags | (status << 16);
        f.seq = prepare_seq + 1U;
#if HOLEPASS_ENTRY_SHADOW
        if (phase == RETRACT)
            entry_observe(&f, fb, imu, &rc, still && neutral && !faults);
#endif
#if HOLEPASS_TAKEOVER_SHADOW
        /* 实际四髋帧已经发送，影子循环只能写本拍记录的 shadow 字段。 */
        if (phase == RETRACT) {
            if (!upper_seen) {
                uint8_t at_zero = still;
                for (unsigned i=0; i<4; ++i) if (f.target[i] != 0.0f) at_zero = 0;
                settled = at_zero ? settled + 1U : 0U;
            }
            if (settled >= 250U) f.flags |= 0x8000U;
            takeover_observe(&f.shadow, now, &rc, f.rc_age, imu, fb, f.rpm);
        } else if (phase == RELEASE || phase == ABORTED) {
            takeover_cancel();
        }
#endif
        prepare_frames[f.seq & (PREPARE_SLOTS - 1U)] = f;
        __DMB();
        prepare_seq = f.seq;
        wake = xTaskGetTickCount();
        vTaskDelayUntil(&wake, 1U);
    }
}
