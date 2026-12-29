#ifndef WHEEL_PRBS_ID_H
#define WHEEL_PRBS_ID_H

#include <stdint.h>

#ifndef HOLEPASS_WHEEL_PRBS_ID
#define HOLEPASS_WHEEL_PRBS_ID 0
#endif

typedef enum
{
    WHEEL_PRBS_IDLE = 0,
    WHEEL_PRBS_RUNNING = 1,
    WHEEL_PRBS_COMPLETE = 2,
    WHEEL_PRBS_STOPPED = 3,
    WHEEL_PRBS_FAULT = 4,
    WHEEL_PRBS_BAD_CONFIG = 5,
    WHEEL_PRBS_OVERSPEED = 6,
    WHEEL_PRBS_HOT = 7,
    WHEEL_PRBS_INTERLOCK = 8,
    WHEEL_PRBS_TIMING = 9,
    WHEEL_PRBS_STALE = 10,
    WHEEL_PRBS_LOG_ERROR = 11,
    WHEEL_PRBS_TX_ERROR = 12
} wheel_prbs_status_t;

typedef enum
{
    WHEEL_PRBS_LEFT = 0,
    WHEEL_PRBS_RIGHT = 1
} wheel_prbs_select_t;

/** 宽域辨识模式。0～3 保留旧采集脚本的编号。 */
typedef enum
{
    WHEEL_ID_CHIRP = 4,      /**< 对数扫频或单频正弦 */
    WHEEL_ID_PRBS7 = 5,      /**< 127 位序列和逐位反码 */
    WHEEL_ID_MULTISINE = 6,  /**< 13 个固定随机相位的奇数频点 */
    WHEEL_ID_TRIANGLE = 7,   /**< 双向缓慢电流斜坡 */
    WHEEL_ID_POLICY = 8,     /**< 原策略轮速比例环 */
    WHEEL_ID_MODEL = 9,      /**< 辨识模型轮速闭环 */
    WHEEL_ID_PI = 10,        /**< 台架 PI */
    WHEEL_ID_LQI = 11,       /**< 台架 LQI */
    WHEEL_ID_BUDGET = 12,    /**< 台架 LQI，按 PI 电流预算选权重 */
    WHEEL_ID_PI_LPF = 13,    /**< 固定 PI，100 Hz 低通 */
    WHEEL_ID_PI_KF = 14,     /**< 固定 PI，二状态稳态 KF */
    WHEEL_ID_PI_AKF = 15,    /**< 固定 PI，增广扰动 KF */
    WHEEL_ID_LQI_KF = 16,    /**< 主 LQI 与普通 KF */
    WHEEL_ID_FAST_PI = 17,   /**< 6 A 高速斜坡 PI 与普通 KF */
    WHEEL_ID_FAST_LQI = 18,  /**< 6 A 高速斜坡 LQI 与普通 KF */
    WHEEL_ID_FORWARD = 19   /**< 单轮前进方向核验，20 rpm */
} WheelIdProfile;

#define WHEEL_ID_TAIL_MS 1000U   /**< 新模式末尾零指令记录时长，ms */
#define WHEEL_ID_TONES 13U      /**< 多正弦频点数 */
#define WHEEL_ID_MAX_COUNTS 1638 /**< 常规长时指令峰值，约 2 A */
#define WHEEL_ID_LOW_COUNTS 410  /**< 亚赫兹和慢斜坡峰值，约 0.5 A */

/* Hardware-independent feedback snapshot. Map any motor driver into this type. */
typedef struct
{
    int16_t given_current;
    int16_t speed_rpm;
    float angle_rad;
    uint8_t temperature;
    uint32_t feedback_seq;
    uint16_t age_us;
    uint8_t previous_tx;
} wheel_prbs_feedback_t;

/* ChipView-visible control and telemetry. Current uses the CAN motor command
 * units. Speed is rpm and angle is the accumulated feedback angle in radians. */
typedef struct
{
    volatile uint8_t compiled_enabled;
    volatile uint8_t start_request;
    volatile uint8_t stop_request;
    volatile uint8_t wheel_select;
    volatile uint8_t status;
    volatile int16_t amplitude_current;
    volatile int16_t max_current;
    volatile uint16_t chip_period_ms;
    volatile uint16_t ramp_ms;
    volatile uint32_t duration_ms;
    volatile uint32_t elapsed_ms;
    volatile uint32_t sample_count;
    volatile int16_t prbs_sign;
    volatile int16_t commanded_current;
    volatile int16_t left_feedback_current;
    volatile int16_t right_feedback_current;
    volatile int16_t left_speed_rpm;
    volatile int16_t right_speed_rpm;
    volatile float left_angle_rad;
    volatile float right_angle_rad;
    volatile uint16_t seed;
    volatile uint8_t invert_sequence;
    volatile uint8_t speed_warning;
    volatile uint16_t peak_rpm;
    volatile uint16_t record_size;
    volatile uint8_t left_temp, right_temp, ready;
    volatile uint32_t last_period_cycles;
    /* 0 legacy, 1 spin/coast, 2 long pairs, 3 policy replay */
    volatile uint8_t profile;
    volatile uint32_t start_mhz;       /**< 扫频起点，毫赫兹 */
    volatile uint32_t end_mhz;         /**< 扫频终点，毫赫兹 */
    volatile int16_t start_current;    /**< 扫频起始幅值，CAN 计数 */
    volatile uint16_t period_ms;       /**< 周期信号的实际周期，ms；扫频为零 */
    volatile uint32_t drive_ms;        /**< 有效激励时长，ms，不含撤流段 */
    volatile uint32_t frequency_mhz;    /**< 扫频当前频率，毫赫兹 */
    volatile uint8_t protocol_version;  /**< 采集接口版本 */
} wheel_prbs_id_state_t;

extern volatile wheel_prbs_id_state_t wheel_prbs_id;

void wheel_prbs_id_init(void);
void wheel_prbs_id_update(const wheel_prbs_feedback_t *left_measure,
                          const wheel_prbs_feedback_t *right_measure,
                          uint8_t motor_feedback_ok, uint32_t period_cycles, uint32_t cycles_per_ms);
uint8_t wheel_prbs_id_is_active(void);
int16_t wheel_prbs_id_left_command(void);
int16_t wheel_prbs_id_right_command(void);
#endif
