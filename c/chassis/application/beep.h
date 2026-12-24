/**
 ******************************************************************************
 * @file    beep.h
 * @brief   蜂鸣器提示音接口。
 * @note    音效按 1 ms 周期非阻塞推进，PWM 输出由 TIM12_CH2 完成。
 ******************************************************************************
 */
#ifndef CHASSIS_BEEP_H
#define CHASSIS_BEEP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 蜂鸣器提示音类型。
 */
typedef enum
{
    BEEP_POWER_ON = 0,  /**< 开机提示音。 */
    BEEP_SHORT_PRESS,   /**< 短按提示音。 */
    BEEP_DOUBLE_PRESS,  /**< 连按提示音。 */
    BEEP_ERROR,         /**< 错误提示音。 */
    BEEP_SUCCESS        /**< 成功提示音。 */
} beep_type_e;

/**
 * @brief 初始化蜂鸣器播放状态。
 */
void beep_init(void);

/**
 * @brief 播放指定提示音，正在播放时会从头切换。
 * @param type 提示音类型。
 */
void beep_play(beep_type_e type);

/**
 * @brief 停止蜂鸣器并关闭 PWM 输出。
 */
void beep_stop(void);

/**
 * @brief 查询当前播放状态。
 * @return 正在播放返回 1，空闲返回 0。
 */
uint8_t beep_is_playing(void);

/**
 * @brief 推进提示音序列。
 * @note 需要每 1 ms 调用一次。
 */
void beep_task(void);

#ifdef __cplusplus
}
#endif

#endif /* CHASSIS_BEEP_H */
