/**
 * @file leg_position.h
 * @brief Holepassleg-v2 髋关节与轮轴之间的运动学映射。
 * @note 单位为 m 和 rad，关节顺序为模型 rear1 (phi1，前电机)、front1 (phi4，后电机)。
 */
#ifndef LEG_POSITION_H
#define LEG_POSITION_H
#include <stddef.h>
/** @brief 125 mm 正下方标定板实测均值，按 Joint_motor[0..3] 排列，单位 rad。 */
#define HIP_LR_ZERO_RAD (-2.28331542f) /**< 左后电机，反馈 0x051 */
#define HIP_LF_ZERO_RAD (0.80472851f)  /**< 左前电机，反馈 0x052 */
#define HIP_RR_ZERO_RAD (-0.45583844f) /**< 右后电机，反馈 0x053 */
#define HIP_RF_ZERO_RAD (2.62501478f)  /**< 右前电机，反馈 0x054 */
#define LEG_DOWN_RAD (1.5707963267948966) /**< 机身正下方极角，单位 rad。 */
#ifdef __cplusplus
extern "C" {
#endif
/** @brief 将几何极角转换为机身系绕 +Y 的腿摆角，前摆为负，范围 [-π, π]。 */
static inline double leg_body_angle(double phi0)
{
    double angle = phi0 - LEG_DOWN_RAD;
    return angle < -2.0 * LEG_DOWN_RAD ? angle + 4.0 * LEG_DOWN_RAD : angle;
}

/** @brief 与旧仿真双向转换腿摆角、摆角速度或共轭摆矩。髋关节量及腿长不转换。 */
static inline double leg_sim_swing(double value)
{
    return -value;
}

/** @brief 根据机身系髋角求腿长和从车头向下量的极角。 */
void leg_position(double rear, double front, double *length, double *phi0);
/** @brief 求腿长及极角对phi1的偏导，phi4 偏导分别为 -dl 和 1-dp。 */
void leg_jacobian(double rear, double front, double *dl, double *dp);
/** @brief 单精度正解接口。 */
void JointToLeg(float rear, float front, float *length, float *phi0);
/** @brief 将训练行程内的腿长和极角转换为phi1、phi4。 */
void LegToJoint(float length, float phi0, float *rear, float *front);
#ifdef __cplusplus
}
#endif
#endif
