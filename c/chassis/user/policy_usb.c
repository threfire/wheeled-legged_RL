/**
 * @file policy_usb.c
 * @brief STM32 USB CDC 硬件在环推理服务。
 * @note 接收回调只缓存字节。校验和推理由主循环完成。
 */
#if defined(HOLEPASS_POLICY_USB)

#include "policy_usb.h"
#include "main.h"
#include "policy.h"
#include "policy_observation.h"
#include "usb_device.h"
#include "usbd_cdc_if.h"

#include <math.h>
#include <string.h>

#define RX_CAPACITY 256U                 /**< 接收环形缓冲大小，必须是 2 的幂。 */
#define RX_MASK (RX_CAPACITY - 1U)        /**< 接收索引掩码。 */
#define POLICY_ACTIONS 6U                 /**< 策略动作维数。 */
#define FRAME_HEADER 8U                   /**< 4 字节帧标识和 4 字节序号。 */
#define FRAME_CRC 4U                      /**< 帧末 CRC-32 字节数。 */
#define REQUEST_LEN (FRAME_HEADER + POLICY_OBSERVATION_COUNT * 4U + FRAME_CRC) /**< 观测帧字节数。 */
#define RESPONSE_LEN (FRAME_HEADER + POLICY_ACTIONS * 4U + FRAME_CRC)     /**< 动作帧字节数。 */

static uint8_t rx_bytes[RX_CAPACITY];     /**< 单生产者、单消费者缓冲。 */
static volatile uint16_t rx_write;       /**< 由 USB 回调更新的写位置。 */
static volatile uint16_t rx_read;        /**< 由主循环更新的读位置。 */
static volatile uint32_t rx_session;     /**< USB 重新配置时更新，避免回发旧会话的动作。 */
static uint8_t tx_bytes[RESPONSE_LEN];   /**< 发送完成前保持内容不变。 */

extern USBD_HandleTypeDef hUsbDeviceHS;  /**< CubeMX 生成的 USB CDC 设备句柄。 */

/** @brief 计算与上位机 zlib.crc32 一致的 CRC-32。 */
static uint32_t frame_crc32(const uint8_t *data, uint16_t length)
{
    uint32_t crc = UINT32_MAX;

    for (uint16_t i = 0; i < length; ++i)
    {
        crc ^= data[i];
        for (uint8_t bit = 0; bit < 8U; ++bit)
        {
            crc = (crc >> 1) ^ ((crc & 1U) != 0U ? 0xEDB88320U : 0U);
        }
    }
    return ~crc;
}

void policy_usb_reset(void)
{
    rx_read = rx_write;
    ++rx_session;
}

void policy_usb_receive(const uint8_t *data, uint32_t length)
{
    if (data == NULL)
    {
        return;
    }

    while (length-- > 0U)
    {
        uint16_t next = (uint16_t)((rx_write + 1U) & RX_MASK);
        if (next == rx_read)
        {
            /* 主机按一问一答发送。缓冲满时丢弃本次剩余字节，帧校验负责重同步。 */
            break;
        }
        rx_bytes[rx_write] = *data++;
        rx_write = next;
    }
}

/** @brief 查看是否有完整候选帧，保留尾部可能跨包的帧标识。 */
static uint8_t peek_request(uint8_t frame[REQUEST_LEN], uint32_t *session)
{
    static const uint8_t magic[4] = {'O', 'B', 'S', '1'}; /**< 观测帧标识。 */
    uint32_t primask = __get_PRIMASK();
    uint8_t ready = 0U;

    /* 同时保护读位置和会话号，避免 USB 复位打断取帧。 */
    __disable_irq();
    while (((rx_write - rx_read) & RX_MASK) >= sizeof(magic))
    {
        uint16_t read = rx_read;
        uint16_t i = 0U;
        while (i < sizeof(magic) && rx_bytes[(read + i) & RX_MASK] == magic[i])
        {
            ++i;
        }
        if (i == sizeof(magic))
        {
            if (((rx_write - read) & RX_MASK) >= REQUEST_LEN)
            {
                for (i = 0U; i < REQUEST_LEN; ++i)
                {
                    frame[i] = rx_bytes[(read + i) & RX_MASK];
                }
                *session = rx_session;
                ready = 1U;
            }
            break;
        }
        rx_read = (uint16_t)((read + 1U) & RX_MASK);
    }
    __set_PRIMASK(primask);
    return ready;
}

/** @brief 消费有效帧，或在 CRC 失败时跳过一个字节后继续寻找帧头。 */
static uint8_t consume_request(uint32_t session, uint16_t length)
{
    uint32_t primask = __get_PRIMASK();
    uint8_t current;

    __disable_irq();
    current = (uint8_t)(rx_session == session);
    if (current != 0U)
    {
        rx_read = (uint16_t)((rx_read + length) & RX_MASK);
    }
    __set_PRIMASK(primask);
    return current;
}

/** @brief 保持发送缓冲有效，直到 CDC 完成上一帧发送或断开。 */
static void send_action(const uint8_t seq[4], const float action[POLICY_ACTIONS], uint32_t session)
{
    while (1)
    {
        uint32_t primask = __get_PRIMASK();
        uint8_t result = USBD_BUSY;

        __disable_irq();
        USBD_CDC_HandleTypeDef *cdc = (USBD_CDC_HandleTypeDef *)hUsbDeviceHS.pClassData;
        if (rx_session != session || hUsbDeviceHS.dev_state != USBD_STATE_CONFIGURED || cdc == NULL)
        {
            __set_PRIMASK(primask);
            return;
        }
        if (cdc->TxState == 0U)
        {
            memcpy(tx_bytes, "ACT1", 4U);
            memcpy(tx_bytes + 4U, seq, 4U);
            memcpy(tx_bytes + FRAME_HEADER, action, POLICY_ACTIONS * 4U);
            uint32_t crc = frame_crc32(tx_bytes, RESPONSE_LEN - FRAME_CRC);
            memcpy(tx_bytes + RESPONSE_LEN - FRAME_CRC, &crc, FRAME_CRC);
            result = CDC_Transmit_HS(tx_bytes, RESPONSE_LEN);
        }
        __set_PRIMASK(primask);
        if (result != USBD_BUSY)
        {
            return;
        }
    }
}

void policy_usb_run(void)
{
    uint8_t request[REQUEST_LEN];
    float received_observation[POLICY_OBSERVATION_COUNT];
    float observation[POLICY_OBSERVATION_COUNT];
    float action[POLICY_ACTIONS];

    MX_USB_DEVICE_Init();
    while (1)
    {
        uint32_t session;
        uint32_t crc;
        if (peek_request(request, &session) == 0U)
        {
            continue;
        }
        memcpy(&crc, request + REQUEST_LEN - FRAME_CRC, FRAME_CRC);
        if (crc != frame_crc32(request, REQUEST_LEN - FRAME_CRC))
        {
            (void)consume_request(session, 1U);
            continue;
        }
        if (consume_request(session, REQUEST_LEN) == 0U)
        {
            continue;
        }
        /* STM32 和上位机帧格式均为小端 IEEE 754 float32。 */
        memcpy(received_observation, request + FRAME_HEADER, sizeof(received_observation));
        uint8_t i = 0U;
        while (i < POLICY_OBSERVATION_COUNT && isfinite(received_observation[i]))
        {
            ++i;
        }
        if (i == POLICY_OBSERVATION_COUNT)
        {
            policy_observation_unpack(&g_policy_observation, received_observation);
            policy_observation_pack(&g_policy_observation, observation);
            policy_predict(observation, action);
            send_action(request + 4U, action, session);
        }
    }
}
#endif
