#ifndef HOLEPASSLEG_V2_POLICY_H
#define HOLEPASSLEG_V2_POLICY_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief 执行 Holepass-leg v2 的量化策略推理。
 * @param observation 已按训练环境顺序、裁剪和缩放后的 35 维策略观测。
 * @param action 输出的 6 维策略动作。
 */
void policy_predict(const float observation[35], float action[6]);

#ifdef __cplusplus
}
#endif

#endif
