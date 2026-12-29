/**
 * @file hip_sysid.h
 * @brief ChipView 髋关节辨识协议 v1/v3。
 * @note 小端，自然对齐。仅声明协议，不启动采集或驱动电机。
 */
#ifndef HIP_SYSID_H
#define HIP_SYSID_H
#include <stddef.h>
#include <stdint.h>
#ifndef HOLEPASS_HIP_SYSID
#define HOLEPASS_HIP_SYSID 0
#endif
#if HOLEPASS_HIP_SYSID && (HOLEPASS_WHEEL_PRBS_ID || HOLEPASS_POLICY_BENCH || HOLEPASS_POLICY_USB)
#error "Hip and wheel/policy images must be isolated"
#endif

#ifndef HOLEPASS_HIP_ACTIVE
#define HOLEPASS_HIP_ACTIVE 0
#endif
#if HOLEPASS_HIP_ACTIVE
#if !HOLEPASS_HIP_SYSID
#error "Active hip requires isolated firmware"
#endif
#define HIP_ID_MAGIC 0x33504948U /**< HIP3 */
#define HIP_ID_VERSION 3U /**< 主动版 */
#define HIP_ID_CAPS 0x1FFFU /**< 位 8～12 参数化实验 */
#define HIP_ID_CAPACITY 3000U /**< 每轮实验最多 3000 拍，环形缓冲容量独立 */
#define HIP_ID_SWEEP_MAX_AMP_MNM 4500U /**< 单轴力矩扫频硬上限 mNm */
#define HIP_ID_MAX_SPEED_MRAD_S 4000U /**< 宽范围版关节速度上限 mrad/s */
#define HIP_ID_MAX_TRAVEL_MRAD 350U /**< 宽范围版相对起点位移上限 mrad */
#define HIP_ENABLE 0xFFFCU /**< 日志使能标记 */
#define HIP_DISABLE 0xFFFDU /**< 日志失能标记 */
#else
#define HIP_ID_MAGIC 0x31504948U /**< 小端 HIP1 */
#define HIP_ID_VERSION 1U /**< 不兼容变更必须升级 */
#define HIP_ID_CAPS 0x0FU /**< 被动、运动学、日志、实时 */
#define HIP_ID_CAPACITY 4000U /**< 每轮最大记录数 */
#endif
#define HIP_ID_PERIOD_US 1000U /**< 标称采样周期 */

/** @brief 状态区前 32 字节为请求区，其他字段仅由固件发布。 */
typedef struct
{
    uint32_t start_request; /**< 0 启动令牌，0 表示无请求 */
    uint32_t stop_request; /**< 4 停止令牌，0 表示无请求 */
    uint32_t duration_ms; /**< 8 采集时长，见模式约束 */
    uint8_t profile; /**< 12 0 被动采集，1 运动学验证，2 方向，3 单轴PRBS，4 PD，5 阶跃，6 单轴扫频，7 机械辨识，8 双轴PRBS，9 双轴正交扫频，10 单轴闭环扫描，11 双轴闭环扫描，12 虚拟腿长/腿角闭环 */
    uint8_t leg_select; /**< 13 0 左，1 右，2 双腿；主动实验单选一条腿 */
    uint8_t joint_select; /**< 14 单轴模式0后1前；模式8/9/11/12填2以同时激励同腿双轴 */
#if HOLEPASS_HIP_ACTIVE
    uint8_t kd; /**< 15 微分增益，0.01 Nm·s/rad */
    uint32_t arm; /**< 16 单次授权 */
    uint32_t heartbeat; /**< 20 在线计数 */
    uint32_t proof; /**< 24 同轴方向确认轮次 */
    uint16_t amplitude; /**< 28 限幅 mNm */
    uint16_t kp; /**< 30 比例增益 mNm/rad */
#else
    uint8_t reserved0[17];
#endif /**< 15 保留，禁止写入 */
    uint32_t snapshot_seq; /**< 32 发布序号，奇数更新中，偶数稳定 */
    uint32_t magic; /**< 36 小端 HIP1 或 HIP3 */
    uint32_t version; /**< 40 协议版本 */
    uint32_t capabilities; /**< 44 位 0 被动，位 1 运动学，位 2 高速日志，位 3 实时反馈 */
    uint16_t state_size; /**< 48 v1 为 320，v3 为 512 */
    uint16_t record_size; /**< 50 v1 为 48，v3 为 64 */
    uint32_t capacity; /**< 52 编译容量 */
    uint32_t sample_period_us; /**< 56 标称周期 1000 us */
    uint32_t run_id; /**< 60 最近接受的启动令牌 */
    uint32_t start_ack; /**< 64 最近处理的启动令牌，包括拒绝 */
    uint32_t stop_ack; /**< 68 最近处理的停止令牌 */
    uint32_t sample_count; /**< 72 本轮已完整发布的日志条数 */
    uint32_t elapsed_ms; /**< 76 本轮实际经过时间 ms */
    uint32_t dropped_samples; /**< 80 未记录的控制采样点数 */
    uint32_t missed_ticks; /**< 84 错过的调度节拍数 */
    uint32_t fault_code; /**< 88 故障锁存位图 */
    uint32_t active_duration_ms; /**< 92 接受启动时锁存的时长 */
    uint8_t compiled_enabled; /**< 96 编译启用标志 */
    uint8_t ready; /**< 97 当前可启动标志 */
    uint8_t status; /**< 98 实验状态码 */
    uint8_t log_valid; /**< 99 当前日志归髋端所有且可读取 */
    uint8_t active_profile; /**< 100 本轮模式 */
    uint8_t active_leg; /**< 101 本轮腿选择 */
    uint8_t active_joint; /**< 102 本轮关节选择 */
    uint8_t valid_mask; /**< 103 低四位对应四路有效反馈 */
    float zero_offset[4]; /**< 104 原始编码器零偏 rad */
    int8_t direction[4]; /**< 120 各轴方向，只允许 +1 或 -1 */
    uint8_t motor_status[4]; /**< 124 电机状态，0 失能、1 使能均允许被动采集，其余无效 */
    float raw_angle[4]; /**< 128 未校正的电机角 rad */
    float joint_angle[4]; /**< 144 机身系髋角 rad */
    float joint_velocity[4]; /**< 160 机身系髋角速度 rad/s */
    float torque_cmd[4]; /**< 176 机身系力矩目标 Nm，第一版恒零 */
    float torque_feedback[4]; /**< 192 机身系电机反馈力矩 Nm */
    uint32_t feedback_age_us[4]; /**< 208 最近一帧反馈年龄 us */
    uint32_t feedback_seq[4]; /**< 224 各电机累计接收帧序号 */
    float leg_length[2]; /**< 240 腿长 m */
    float leg_angle[2]; /**< 248 绕机身 +Y 的摆角 rad */
    float leg_velocity[2]; /**< 256 腿长速度 m/s */
    float leg_angular_velocity[2]; /**< 264 摆角速度 rad/s */
    float wheel_x[2]; /**< 272 轮轴相对髋轴前向坐标 m */
    float wheel_z[2]; /**< 280 轮轴相对髋轴向上坐标 m */
    float max_torque; /**< 288 指令力矩绝对上限 Nm，第一版为零 */
    float max_joint_velocity; /**< 292 角速度绝对上限 rad/s */
    float min_leg_length; /**< 296 腿长下界 m，双零表示无固定范围 */
    float max_leg_length; /**< 300 腿长上界 m，0 表示无上限 */
    float min_leg_angle; /**< 304 采集摆角下界 rad */
    float max_leg_angle; /**< 308 采集摆角上界 rad */
    uint32_t stale_us; /**< 312 反馈过期阈值 us */
    uint32_t model_id; /**< 316 几何版本，Holepassleg-v2 当前几何为 2 */
#if HOLEPASS_HIP_ACTIVE
    uint32_t reject; /**< 320 最近一次启动拒绝位图 */
    uint32_t probe[4]; /**< 324 四轴最近成功的方向测试轮次 */
    float origin[4]; /**< 340 启动位置 rad */
    float active_kp, active_kd, step_rad; /**< 356 SI 制增益和阶跃 */
    uint32_t phase; /**< 368 空闲、等待使能、运行、待失能 */
    uint32_t enabled_mask; /**< 372 反馈使能位 */
    uint32_t active_proof; /**< 376 锁存的方向确认轮次 */
    uint32_t heartbeat_age; /**< 380 心跳年龄 ms */
    uint16_t limits[32]; /**< 384 固件发布的参数边界 */
    uint16_t active_options[16]; /**< 448 锁存选项，零表示默认 */
    uint16_t options[16]; /**< 480 上位机请求，不由快照覆盖 */
#endif
} HipSysId;

/** @brief 同一帧的原始达妙反馈与接收信息。 */
typedef struct
{
    uint8_t data[6]; /**< CAN 数据字节 0～5，保留原顺序 */
    uint16_t age_us; /**< 反馈年龄，65535 表示过期或未知 */
    uint16_t seq; /**< 接收帧序号低 16 位 */
} HipMotorSample;

/** @brief 每个采样点按左后、左前、右后、右前排列。 */
typedef struct
{
    uint32_t sample_index; /**< 从 0 开始的标称节拍索引 */
    uint32_t timestamp_us; /**< 相对首个采样点的真实时间 */
    HipMotorSample motor[4]; /**< 同一控制周期的四路反馈 */
#if HOLEPASS_HIP_ACTIVE
    uint16_t code[4]; /**< 48 四个 MIT 原始指令或特殊标记 */
    float target; /**< 56 目标关节角 rad，profile 12 时为目标腿长 m */
    uint8_t queued, confirmed, phase, axis; /**< 60 本拍入队、上拍发送、阶段、轴号 */
#endif
} HipSample;

#if HOLEPASS_HIP_ACTIVE
_Static_assert(sizeof(HipSysId) == 512 && offsetof(HipSysId, options) == 480 && offsetof(HipSysId, active_options) == 448, "HIP3 state");
_Static_assert(sizeof(HipSample) == 64 && offsetof(HipSample, code) == 48, "HIP3 sample");
/** @brief 在轮帧复用槽前收取上拍结果。 */
void hip_tx_poll(void);
/** @brief 基于轴号和标定生成可复核方向确认指纹。 */
uint32_t hip_direction_proof(unsigned axis);
/** @brief 返回上拍硬件发送成功位图。 */
uint8_t hip_tx_confirmed(void);
/** @brief 提交一个关节的MIT力矩或模式命令，返回是否成功入队。 */
uint8_t hip_tx_send(unsigned axis, uint16_t code);
#else
_Static_assert(sizeof(float) == 4 && sizeof(HipSysId) == 320, "HipSysId ABI");
_Static_assert(offsetof(HipSysId, snapshot_seq) == 32 && offsetof(HipSysId, zero_offset) == 104, "HipSysId offsets");
_Static_assert(sizeof(HipMotorSample) == 10 && sizeof(HipSample) == 48, "HipSample ABI");

#endif
/** @brief 固件实现时提供该全局符号。日志使用 sysid_stream 和 sysid_frames。 */
extern volatile HipSysId hip_sysid;

#if HOLEPASS_HIP_SYSID
/** @brief v1 状态编号同时作为故障位号。 */
typedef enum
{
    HIP_IDLE, HIP_RUNNING, HIP_COMPLETE, HIP_STOPPED,
    HIP_MOTOR, HIP_CONFIG, HIP_SPEED, HIP_TORQUE,
    HIP_LOCK, HIP_TIMING, HIP_STALE, HIP_LOG,
    HIP_TX, HIP_JOINT, HIP_LENGTH, HIP_ANGLE
} HipStatus;

#if HOLEPASS_HIP_ACTIVE
/** 受测腿有效反馈的故障位，单位依次为 m、rad、N·m、N·m。 */
uint32_t hip_leg_faults(float length, float angle, float front_nm, float rear_nm);
#endif

/** @brief 单路接收快照，时间来源为 DWT 周期计数。 */
typedef struct
{
    uint32_t cycles, seq; /**< 接收时刻和帧序号 */
    uint8_t data[6]; /**< 原始数据 */
} HipRx;

/** @brief 记录已通过总线与长度检查的反馈，仅由 CAN 中断写入。 */
void hip_rx_store(unsigned index, const uint8_t *data, uint32_t cycles);
/** @brief 在短临界区内复制四路接收快照。 */
void hip_rx_copy(HipRx out[4]);
/** @brief 读取两路 CAN 的累计发送异常计数。 */
uint32_t hip_tx_errors(void);
/** @brief 将一条已完成的采样发布到环形缓冲区。 */
void hip_log_write(uint32_t index, const HipSample *sample);
/** @brief 每个控制周期执行一次，处理命令和采样。 */
void hip_id_tick(const HipRx rx[4], uint32_t cycles, uint32_t cycles_us,
                 uint32_t ticks, uint8_t interlock_ok, uint32_t tx_errors);
#endif
#endif
