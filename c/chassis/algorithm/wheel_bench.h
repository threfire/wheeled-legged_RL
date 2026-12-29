/**
 * @file wheel_bench.h
 * @brief 台架单轮 PI 与离散 LQI，周期 1 ms。
 * @note 仅用于独立台架模式，状态按原始 CAN 方向定义。
 */
#ifndef HOLEPASS_WHEEL_BENCH_H
#define HOLEPASS_WHEEL_BENCH_H

#include "wheel_predict.h"
#include "wheel_prbs_id.h"

/** @brief 本拍计算记录，积分以 rpm·s 计，电流以 A 计。 */
typedef struct
{
    float speed;    /**< 滤波轮速，原始 CAN 方向 rpm */
    float current;  /**< 执行器估计电流 A */
    float load;     /**< 等效扰动加速度 rpm/s */
    float integral; /**< 下一拍积分 */
    float request;  /**< 限幅前电流 */
    float target;   /**< 正前方为正，轮端 rpm */
    uint8_t saturated; /**< 触及硬限幅 */
} WheelBench;

/**
 * @brief 利用本拍反馈和已下发的历史电流估计轮速，保持原始 CAN 方向。
 * @note 1 ms 周期，模型使用稳态 Kalman 增益，库仑摩擦单独做零速截断。
 */
static inline float bench_speed(WheelBench *s, const WheelPrediction *last,
                                uint8_t mode, uint8_t right, float measured)
{
    if (mode == WHEEL_ID_PI_LPF)
    {
        s->speed += 0.466511909f * (measured - s->speed);
        return s->speed;
    }
    /* 速度、电流、扰动的校正增益，先普通 KF，后增广 KF。 */
    static const float gain[2][2][3] = {
        {{0.129584277f, 0.002987447f, 0}, {0.147728442f, 0.002900268f, 0}},
        {{0.153122099f, 0.002580937f, 4.02032451f}, {0.171757110f, 0.002544349f, 4.67674891f}}
    };
    const float *k = gain[mode == WHEEL_ID_PI_AKF][right];
    const WheelFit *p = wheel_fit(right);
    const float *h = last->history;
    float delayed = h[2] + p->fraction * (h[3] - h[2]);
    s->current += (1.0f - p->pole) * (delayed - s->current);
    float v = s->speed + 0.001f * (p->gain * s->current - p->decay * s->speed + s->load);
    float loss = 0.001f * p->friction;
    v = v > loss ? v - loss : (v < -loss ? v + loss : 0.0f);
    float residual = measured - v;
    s->speed = v + k[0] * residual;
    s->current += k[1] * residual;
    s->load = 0.998f * s->load + k[2] * residual;
    return s->speed;
}

/** @brief 参数顺序为速度、低通、前三拍电流、负积分增益。 */
static inline const float *bench_gain(uint8_t mode, uint8_t right)
{
    static const float gain[3][2][6] = {
        {{0.16f,0,0,0,0,-2.4f}, {0.15f,0,0,0,0,-2.25f}},
        {{0.523867788f,0.861567394f,0.179482734f,0.191252472f,0.00478297533f,-6.87181996f},
         {0.472866742f,0.703308052f,0.173330553f,0.184016411f,0.128627901f,-6.13402703f}},
        {{0.312525172f,0.544504365f,0.115584130f,0.120922250f,0.00302280584f,-5.63906882f},
         {0.284069939f,0.437398197f,0.110633358f,0.115434448f,0.0799956888f,-5.03039894f}}
    };
    if (mode == WHEEL_ID_LQI_KF || mode == WHEEL_ID_FAST_LQI) return gain[1][right];
    return gain[mode >= WHEEL_ID_PI_LPF ? 0 : mode - WHEEL_ID_PI][right];
}

/**
 * @brief 计算单轮电流，返回限幅取整后的 CAN 计数。
 * @note 传入本拍编码器轮端 rpm 与上拍末预测器。调用后由外层用最终发送值推进预测器。
 */
static inline int16_t bench_command(WheelBench *s, const WheelPrediction *last,
                                    uint8_t mode, uint8_t right, float target,
                                    float measured, int16_t limit)
{
    const WheelFit *p = wheel_fit(right);
    const float *k = bench_gain(mode, right);
    const float *h = last->history;
    s->target = target;
    float r = target * (right ? WHEEL_RIGHT_DIR : WHEEL_LEFT_DIR);
    if (mode >= WHEEL_ID_PI_LPF)
        measured = bench_speed(s, last, mode, right, measured);
    float error = r - measured;
    /* last->current 为 n-1 拍。与拟合脚本相同，用 n-3、n-4 拍插值到 n。 */
    float delayed = h[2] + p->fraction * (h[3] - h[2]);
    float filtered = last->current + (1.0f - p->pole) * (delayed - last->current);
    /* 新 LQI 用同一个普通 KF 的速度和电流后验，历史仍取最终发送值。 */
    if (mode == WHEEL_ID_LQI_KF || mode == WHEEL_ID_FAST_LQI) filtered = s->current;
    float hold = (p->decay * r + p->friction * fminf(1.0f, fmaxf(-1.0f, r / 5.0f))) / p->gain;
    if (r == 0.0f) s->integral = 0.0f;
    float u = hold + k[0] * error - k[1] * (filtered - hold) - k[5] * s->integral;
    for (unsigned j = 0; j < 3; ++j) u -= k[2+j] * (h[j] - hold);
    s->request = u;
    float counts = u * WHEEL_COUNTS_PER_A;
    s->saturated = fabsf(counts) >= limit;
    /* 饱和同向冻结，反向可退饱和。限制积分贡献至 ±0.45 A。 */
    if (r != 0.0f && !(s->saturated && u * error > 0.0f))
    {
        float bound = -0.45f / k[5];
        s->integral = fminf(bound, fmaxf(-bound, s->integral + 0.001f * error));
    }
    return (int16_t)roundf(fminf(limit, fmaxf(-limit, counts)));
}
#endif
