/**
 * @file policy_bench.h
 * @brief HolepassLeg v2 策略的板载推理测速入口。
 */
#ifndef CHASSIS_POLICY_BENCH_H
#define CHASSIS_POLICY_BENCH_H

/** @brief 使用固定观测测量推理耗时，将结果保存在调试器可读的 RAM 中。 */
void policy_bench_run(void);

#endif
