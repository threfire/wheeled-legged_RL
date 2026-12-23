/**
 * @file policy_bench.c
 * @brief 使用 Cortex-M7 DWT 测量量化策略的单次推理耗时。
 * @note 仅测速固件启用，策略输出只存 RAM。
 */
#include "policy_bench.h"

#if defined(HOLEPASS_POLICY_BENCH)
#include "policy.h"
#include "stm32h7xx.h"

#define POLICY_BENCH_SAMPLES 128U /**< 正式计时次数。 */
#define POLICY_BENCH_WARMUP 16U   /**< 不计入统计的预热次数。 */
#define POLICY_BENCH_CASES 4U     /**< 循环使用的合成观测数。 */

/** @brief 使用 uint32_t 和 float 保持 SWD 读回可直接按 32 位解析。 */
typedef struct
{
    uint32_t status;    /**< 1 测试中，2 完成，3 DWT 计数不可用。 */
    uint32_t core_hz;   /**< 测量时的 CPU 主频，单位 Hz。 */
    uint32_t scb_ccr;   /**< 保留位 17 和 16，用于判断 I/D Cache 是否开启。 */
    uint32_t samples;   /**< 已纳入统计的次数。 */
    uint32_t min_cycles;/**< 最小周期数。 */
    uint32_t p95_cycles;/**< 按最邻近秩计算的 P95 周期数。 */
    uint32_t max_cycles;/**< 最大周期数。 */
    float median_cycles;/**< 中位周期数。 */
    float mean_cycles;  /**< 平均周期数。 */
    float mean_us;      /**< 平均推理耗时，单位微秒。 */
    float action[POLICY_BENCH_CASES][6]; /**< 每组观测的最后一次输出，只用于回读核对。 */
} PolicyBenchResult;

/** @brief 测速结果，通过 SWD 读取，status 最后发布。 */
volatile PolicyBenchResult policy_bench_result;

/** @brief 已缩放的合成观测，依次覆盖零输入、站立、行驶、跳跃标志。 */
static const float bench_observation[POLICY_BENCH_CASES][35] = {
    {0.0f},
    {[3] = 1.5f, [9] = -1.0f, [10] = -0.4f, [11] = 0.7f,
     [13] = -0.4f, [14] = 0.7f, [28] = 1.0f},
    {[0] = 1.0f, [2] = 0.35f, [3] = 1.4f, [6] = 0.15f, [9] = -1.0f,
     [10] = -0.35f, [11] = 0.55f, [13] = -0.45f, [14] = 0.65f,
     [20] = 1.25f, [21] = 1.50f, [26] = 0.35f, [27] = 0.50f, [28] = 1.0f},
    {[3] = 4.0f, [4] = -0.08f, [8] = 0.10f, [9] = -0.99f,
     [10] = -0.70f, [11] = 0.60f, [13] = -0.65f, [14] = 0.50f,
     [16] = 0.30f, [17] = -0.20f, [18] = 0.20f, [19] = -0.15f,
     [32] = 1.0f, [33] = 4.0f, [34] = 0.15f},
};

/** @brief 插入排序只在全部推理计时结束后运行。 */
static void sort_cycles(uint32_t *cycles, uint32_t count)
{
    for (uint32_t i = 1U; i < count; ++i)
    {
        uint32_t value = cycles[i];
        uint32_t j = i;
        while (j > 0U && cycles[j - 1U] > value)
        {
            cycles[j] = cycles[j - 1U];
            --j;
        }
        cycles[j] = value;
    }
}

void policy_bench_run(void)
{
    static uint32_t cycles[POLICY_BENCH_SAMPLES];
    uint64_t total_cycles = 0U;
    float action[6];
    uint32_t primask = __get_PRIMASK();
    uint32_t cycle_start;

    /* 使用 HAL 按板上 24 MHz HSE 算出的主频，保留时钟初始化的结果。 */
    policy_bench_result.status = 1U;
    policy_bench_result.core_hz = SystemCoreClock;
    policy_bench_result.scb_ccr = SCB->CCR;

    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->LAR = 0xC5ACCE55U; /* 解锁 Cortex-M7 DWT 寄存器。 */
    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    __DSB();
    __ISB();
    cycle_start = DWT->CYCCNT;
    __NOP();
    __NOP();
    if ((DWT->CTRL & DWT_CTRL_NOCYCCNT_Msk) != 0U || DWT->CYCCNT == cycle_start)
    {
        policy_bench_result.status = 3U;
        return;
    }

    /* 测纯推理耗时，排除 HAL tick 抢占，保持工程原有缓存配置。 */
    __disable_irq();
    for (uint32_t i = 0U; i < POLICY_BENCH_WARMUP; ++i)
    {
        policy_predict(bench_observation[i % POLICY_BENCH_CASES], action);
    }
    for (uint32_t i = 0U; i < POLICY_BENCH_SAMPLES; ++i)
    {
        uint32_t input = i % POLICY_BENCH_CASES;
        uint32_t start = DWT->CYCCNT;
        policy_predict(bench_observation[input], action);
        cycles[i] = DWT->CYCCNT - start;
        total_cycles += cycles[i];
        for (uint32_t j = 0U; j < 6U; ++j)
        {
            policy_bench_result.action[input][j] = action[j];
        }
    }
    __set_PRIMASK(primask);

    sort_cycles(cycles, POLICY_BENCH_SAMPLES);
    policy_bench_result.samples = POLICY_BENCH_SAMPLES;
    policy_bench_result.min_cycles = cycles[0];
    policy_bench_result.p95_cycles = cycles[(95U * POLICY_BENCH_SAMPLES + 99U) / 100U - 1U];
    policy_bench_result.max_cycles = cycles[POLICY_BENCH_SAMPLES - 1U];
    policy_bench_result.median_cycles = 0.5f * ((float)cycles[POLICY_BENCH_SAMPLES / 2U - 1U]
                                               + (float)cycles[POLICY_BENCH_SAMPLES / 2U]);
    policy_bench_result.mean_cycles = (float)total_cycles / (float)POLICY_BENCH_SAMPLES;
    policy_bench_result.mean_us = policy_bench_result.mean_cycles * 1000000.0f / (float)policy_bench_result.core_hz;
    __DMB();
    policy_bench_result.status = 2U;
}
#endif

