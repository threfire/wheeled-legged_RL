/**
 * @file wheel_predict.h
 * @brief 台架空载轮端转速预测，周期 1 ms，仅用于辨识记录。
 */
#ifndef HOLEPASS_WHEEL_PREDICT_H
#define HOLEPASS_WHEEL_PREDICT_H

#include "wheel_drive.h"

/** @brief 单轮空载参数，取自 20261225 宽域辨识。 */
typedef struct
{
    float gain;     /**< 电流增益，rpm/(A·s) */
    float decay;    /**< 黏性衰减率，1/s */
    float friction; /**< 库仑摩擦减速度，rpm/s */
    float pole;     /**< 一阶离散极点 */
    float fraction; /**< 3 ms 之外的延迟，ms */
} WheelFit;

/** @brief 每组从静止开始，历史指令按由近到远排列。 */
typedef struct
{
    float history[4]; /**< 前四拍电流指令，A */
    float current;    /**< 滤波后电流，A */
    float rpm;        /**< 轮端预测转速，rpm */
    uint8_t filled;   /**< 已收到的历史指令数，最多四拍 */
} WheelPrediction;

/** @brief 获取左右轮共用的辨识参数表，0 左轮，1 右轮。 */
static inline const WheelFit *wheel_fit(uint8_t right)
{
    static const WheelFit fit[2] = {
        {472.0597624f, 0.8813456f, 102.577031f, 0.81811520f, 0.02497048f},
        {482.6851858f, 0.5327026f, 117.307504f, 0.78694128f, 0.67551129f}
    };
    return &fit[right];
}

/** @brief 按原始 CAN 坐标和本拍电流计数递推下一拍空载预测。 */
static inline void wheel_predict_step(WheelPrediction *state, uint8_t right, int16_t counts)
{
    const WheelFit *p = wheel_fit(right);
    float *h = state->history;
    float delayed = h[2] + p->fraction * (h[3] - h[2]);
    /* 与离线插值一致，延迟后的采样时刻早于起点时输入为零。 */
    if (state->filled < 4U)
    {
        state->filled++;
        delayed = 0.0f;
    }
    h[3] = h[2];
    h[2] = h[1];
    h[1] = h[0];
    h[0] = counts / WHEEL_COUNTS_PER_A;
    state->current += (1.0f - p->pole) * (delayed - state->current);
    float speed = state->rpm + 0.001f * (p->gain * state->current - p->decay * state->rpm);
    float loss = 0.001f * p->friction;
    state->rpm = speed > loss ? speed - loss : (speed < -loss ? speed + loss : 0.0f);
}

/**
 * @brief 台架速度闭环。目标和实测均为电机原始方向的轮端 rpm。
 * @return 限幅前电流请求，单位 CAN 计数，最终限幅由试验模块执行。
 */
static inline int16_t wheel_model_command(const WheelPrediction *state, uint8_t right,
                                          float target, float measured)
{
    const WheelFit *p = wheel_fit(right);
    const float *h = state->history;
    /* 过去指令在延迟线和一阶滤波中剩余的离散冲量，单位 A·ms。 */
    float tail = p->pole / (1.0f - p->pole);
    float pending = h[0] + h[1] + h[2] + p->fraction * h[3] + tail * state->current;
    /* 从实测转速出发，扣除维持目标匀速所需的冲量，零速附近平滑摩擦项。 */
    float sign = fminf(1.0f, fmaxf(-1.0f, target / 10.0f));
    float hold = (p->decay * target + p->friction * sign) / p->gain;
    float future = measured + 0.001f * p->gain * (pending - (3.0f + p->fraction + tail) * hold);
    float amps = hold + 100.0f * (target - future) / p->gain;
    return wheel_current_command(amps * WHEEL_NM_PER_A);
}
#endif
