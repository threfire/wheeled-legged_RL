/**
 * @file policy_usb.h
 * @brief HolepassLeg v2 USB 硬件在环推理接口。
 */
#ifndef HOLEPASSLEG_V2_POLICY_USB_H
#define HOLEPASSLEG_V2_POLICY_USB_H

#include <stdint.h>

/** @brief 启动 USB 推理服务，持续处理观测，返回动作。 */
void policy_usb_run(void);

/** @brief 在 CDC 建立或关闭时丢弃当前接收数据。 */
void policy_usb_reset(void);

/**
 * @brief 将 USB 中断收到的数据写入接收缓冲。
 * @param data 接收数据。
 * @param length 接收字节数。
 */
void policy_usb_receive(const uint8_t *data, uint32_t length);

#endif
