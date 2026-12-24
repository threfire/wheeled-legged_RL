/**
 ******************************************************************************
 * @file    beep.c
 * @brief   蜂鸣器提示音序列和 PWM 控制。
 * @note    音符频率沿用旧工程，按 1 ms 调用周期推进。
 ******************************************************************************
 */
#include "beep.h"
#include "tim.h"

/**
 * @brief 蜂鸣器单个音符。
 */
typedef struct
{
    uint16_t frequency_hz; /**< 音符频率，单位 Hz，0 表示静音。 */
    uint16_t duration_ms;  /**< 音符持续时间，单位 ms。 */
} beep_note_t;

/**
 * @brief 蜂鸣器播放状态。
 */
typedef struct
{
    beep_type_e type;       /**< 当前提示音类型。 */
    uint16_t step;          /**< 当前音符索引。 */
    uint16_t elapsed_ms;    /**< 当前音符已播放时间，单位 ms。 */
    uint8_t is_playing;     /**< 播放标志。 */
} beep_state_t;

/**
 * @brief 开机提示音。
 */
static const beep_note_t power_on_melody[] =
{
    {4000U, 100U}, {1000U, 100U}, {2000U, 100U},
    {3000U, 200U}, {1000U, 50U},  {4000U, 100U}
};

/**
 * @brief 短按提示音。
 */
static const beep_note_t short_press_melody[] =
{
    {4000U, 100U}, {0U, 50U}
};

/**
 * @brief 连按提示音。
 */
static const beep_note_t double_press_melody[] =
{
    {2000U, 300U}, {0U, 100U}, {4000U, 200U},
    {0U, 100U}, {4000U, 400U}
};

/**
 * @brief 错误提示音。
 */
static const beep_note_t error_melody[] =
{
    {4000U, 100U}, {3000U, 100U}, {2000U, 100U}, {1000U, 200U}
};

/**
 * @brief 成功提示音。
 */
static const beep_note_t success_melody[] =
{
    {4000U, 100U}, {0U, 50U}, {4000U, 100U},
    {5000U, 150U}, {4000U, 200U}
};

/**
 * @brief 蜂鸣器当前播放状态。
 */
static beep_state_t beep_state;

/**
 * @brief 根据提示音类型返回音符数组。
 * @param type 提示音类型。
 * @param note_count 输出音符数量。
 * @return 音符数组，类型无效时返回 NULL。
 */
static const beep_note_t *beep_get_melody(beep_type_e type, uint16_t *note_count)
{
    if (note_count == NULL)
    {
        return NULL;
    }

    switch (type)
    {
        case BEEP_POWER_ON:
            *note_count = (uint16_t)(sizeof(power_on_melody) / sizeof(power_on_melody[0]));
            return power_on_melody;
        case BEEP_SHORT_PRESS:
            *note_count = (uint16_t)(sizeof(short_press_melody) / sizeof(short_press_melody[0]));
            return short_press_melody;
        case BEEP_DOUBLE_PRESS:
            *note_count = (uint16_t)(sizeof(double_press_melody) / sizeof(double_press_melody[0]));
            return double_press_melody;
        case BEEP_ERROR:
            *note_count = (uint16_t)(sizeof(error_melody) / sizeof(error_melody[0]));
            return error_melody;
        case BEEP_SUCCESS:
            *note_count = (uint16_t)(sizeof(success_melody) / sizeof(success_melody[0]));
            return success_melody;
        default:
            *note_count = 0U;
            return NULL;
    }
}

/**
 * @brief 设置 TIM12_CH2 蜂鸣器频率。
 * @param frequency_hz 输出频率，单位 Hz，0 表示停止输出。
 */
static void beep_set_frequency(uint16_t frequency_hz)
{
    uint32_t period;

    if (frequency_hz == 0U)
    {
        HAL_TIM_PWM_Stop(&htim12, TIM_CHANNEL_2);
        return;
    }

    /* TIM12 计数时钟为 1 MHz，ARR 由音符频率换算。 */
    period = 1000000U / frequency_hz;
    __HAL_TIM_SET_AUTORELOAD(&htim12, period - 1U);
    __HAL_TIM_SET_COMPARE(&htim12, TIM_CHANNEL_2, period / 2U);
    HAL_TIM_PWM_Start(&htim12, TIM_CHANNEL_2);
}

/**
 * @brief 初始化蜂鸣器播放状态。
 */
void beep_init(void)
{
    beep_state.type = BEEP_POWER_ON;
    beep_state.step = 0U;
    beep_state.elapsed_ms = 0U;
    beep_state.is_playing = 0U;
    beep_set_frequency(0U);
}

/**
 * @brief 播放指定提示音，正在播放时会从头切换。
 * @param type 提示音类型。
 */
void beep_play(beep_type_e type)
{
    uint16_t note_count;

    if (beep_get_melody(type, &note_count) == NULL || note_count == 0U)
    {
        return;
    }

    beep_state.type = type;
    beep_state.step = 0U;
    beep_state.elapsed_ms = 0U;
    beep_state.is_playing = 1U;
}

/**
 * @brief 停止蜂鸣器并关闭 PWM 输出。
 */
void beep_stop(void)
{
    beep_set_frequency(0U);
    beep_state.is_playing = 0U;
    beep_state.step = 0U;
    beep_state.elapsed_ms = 0U;
}

/**
 * @brief 查询当前播放状态。
 * @return 正在播放返回 1，空闲返回 0。
 */
uint8_t beep_is_playing(void)
{
    return beep_state.is_playing;
}

/**
 * @brief 推进提示音序列。
 * @note 需要每 1 ms 调用一次。
 */
void beep_task(void)
{
    const beep_note_t *melody;
    uint16_t note_count;
    const beep_note_t *note;

    if (beep_state.is_playing == 0U)
    {
        return;
    }

    melody = beep_get_melody(beep_state.type, &note_count);
    if (melody == NULL || beep_state.step >= note_count)
    {
        beep_stop();
        return;
    }

    note = &melody[beep_state.step];
    if (beep_state.elapsed_ms == 0U)
    {
        beep_set_frequency(note->frequency_hz);
    }

    beep_state.elapsed_ms++;
    if (beep_state.elapsed_ms >= note->duration_ms)
    {
        beep_state.step++;
        beep_state.elapsed_ms = 0U;
        if (beep_state.step >= note_count)
        {
            beep_stop();
        }
    }
}
