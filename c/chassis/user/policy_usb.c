/**
 * @file policy_usb.c
 * @brief STM32 USB CDC 硬件在环推理服务。
 * @note 接收回调只缓存字节，USB 任务负责推理。按需启动 INS，不启动电机控制。
 */
#if defined(HOLEPASS_POLICY_USB)

#include "policy_usb.h"
#include "main.h"
#include "policy.h"
#include "policy_observation.h"
#include "usb_device.h"
#include "usbd_cdc_if.h"
#include "FreeRTOS.h"
#include "task.h"
#include "INS_task.h"
#include "spi.h"
#include "usart.h"
#include "policy_rc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define RX_CAPACITY 256U                 /**< 接收环形缓冲大小，必须是 2 的幂。 */
#define RX_MASK (RX_CAPACITY - 1U)        /**< 接收索引掩码。 */
#define POLICY_ACTIONS 6U                 /**< 策略动作维数。 */
#define FRAME_HEADER 8U                   /**< 4 字节帧标识和 4 字节序号。 */
#define FRAME_CRC 4U                      /**< 帧末 CRC-32 字节数。 */
#define REQUEST_LEN (FRAME_HEADER + POLICY_OBSERVATION_COUNT * 4U + FRAME_CRC) /**< 观测帧字节数。 */
#define RESPONSE_LEN (FRAME_HEADER + POLICY_ACTIONS * 4U + FRAME_CRC)     /**< 动作帧字节数。 */
#define REQUEST_V2_LEN (REQUEST_LEN + 4U)  /* OBS2 在序号后增加来源标志。 */
#define RESPONSE_V2_LEN (RESPONSE_LEN + 4U + POLICY_OBSERVATION_COUNT * 4U)
#define BOARD_IMU      1U
#define BOARD_HISTORY  2U
#define RESET_HISTORY  4U
#define BOARD_RC       8U
/* OBS2 可选接管扩展。PC 依据仿真反馈计时，板端核对本帧的真实拨杆。 */
#define LIVE_ENTRY     16U
#define ENTRY_PERMIT   32U
#define ENTRY_ACTIVE   64U
#define RC_NEUTRAL     0x01000000U
#define RC_BLOCKED     0x02000000U
#define RC_IDLE        0x04000000U
#define RC_PREPARE     0x08000000U
#define RC_UNAVAILABLE 0x20000000U
#define IMU_UNAVAILABLE 0x80000000U
#define INVALID_INPUT   0x40000000U

static uint8_t rx_bytes[RX_CAPACITY];     /**< 单生产者、单消费者缓冲。 */
static volatile uint16_t rx_write;       /**< 由 USB 回调更新的写位置。 */
static volatile uint16_t rx_read;        /**< 由主循环更新的读位置。 */
static volatile uint32_t rx_session;     /**< USB 重新配置时更新，避免回发旧会话的动作。 */
static uint8_t tx_bytes[RESPONSE_V2_LEN]; /**< 发送完成前保持内容不变。 */
static TaskHandle_t usb_task;
static TaskHandle_t imu_task;

extern USBD_HandleTypeDef hUsbDeviceHS;  /**< CubeMX 生成的 USB CDC 设备句柄。 */

static uint32_t read_rc(float *obs, uint32_t session, uint32_t seq, uint32_t flags)
{
    static uint8_t started;
    static PolicyRc cmd = POLICY_RC_INIT;
    static uint32_t rc_session, rc_seq;
    if (!started)
    {
        /* 仅启用接收机 5V 和 UART5。保留双缓冲 DBUS 接收，不启用关节输出。 */
        __HAL_RCC_GPIOC_CLK_ENABLE();
        __HAL_RCC_DMA1_CLK_ENABLE();
        GPIO_InitTypeDef supply = {0};
        supply.Pin = Power_5V_Pin;
        supply.Mode = GPIO_MODE_OUTPUT_PP;
        HAL_GPIO_WritePin(Power_5V_GPIO_Port, Power_5V_Pin, GPIO_PIN_SET);
        HAL_GPIO_Init(Power_5V_GPIO_Port, &supply);
        MX_UART5_Init();
        remote_control_init();
        started = 1U;
    }

    /* 启动探测帧序号为 0。切档和失联清速度，不重置腿长。 */
    if (session != rc_session || seq == 0U)
    {
        cmd = (PolicyRc)POLICY_RC_INIT;
        rc_session = session;
        rc_seq = seq;
    }

    RC_ctrl_t rc;
    uint8_t ready = dr16_read(&rc, NULL);
    uint32_t status = 0U;
    if (ready && (flags & LIVE_ENTRY))
    {
        if (policy_rc_neutral(&rc))
            status |= RC_NEUTRAL;
        if (switch_is_up(rc.rc.s[POLICY_MODE_SW]) && (!(flags & ENTRY_PERMIT) ||
            (!(flags & ENTRY_ACTIVE) && !(status & RC_NEUTRAL))))
            status |= RC_BLOCKED;
    }
    if (flags & RESET_HISTORY) cmd.vx_mm_s = 0;
    policy_rc_step(&cmd, &rc, ready, seq != rc_seq && !(status & RC_BLOCKED));
    if (status & RC_BLOCKED)
    {
        /* 报告真实上档，保持原高度，不累积速度或动作历史。 */
        cmd.vx_mm_s = 0;
        cmd.wz = 0.0f;
        memset(obs + 22, 0, POLICY_ACTIONS * sizeof(float));
    }
    obs[0] = (float)cmd.vx_mm_s / 1000.0f;
    if (!ready) return RC_UNAVAILABLE;
    rc_seq = seq;
    obs[1] = 0.0f;
    obs[2] = cmd.wz;
    obs[3] = (float)cmd.height_mm * 0.005f;
    memset(obs + 28, 0, 7U * sizeof(float));
    if (cmd.mode == POLICY_IDLE) return status | RC_IDLE;
    if (cmd.mode == POLICY_PREPARE) return status | RC_PREPARE;
    if (status & RC_BLOCKED) return status;
    obs[28] = 1.0f;
    return status;
}

static void run_imu(void *arg)
{
    /* 只配置 BMI088 片选和 SPI2。整板 MX_GPIO_Init 会打开关节电源开关。 */
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_DMA1_CLK_ENABLE();
    __HAL_RCC_DMA2_CLK_ENABLE();
    HAL_SYSCFG_AnalogSwitchConfig(SYSCFG_SWITCH_PC3, SYSCFG_SWITCH_PC3_CLOSE);
    GPIO_InitTypeDef cs = {0};
    cs.Pin = ACC_CS_Pin | GYRO_CS_Pin;
    cs.Mode = GPIO_MODE_OUTPUT_PP;
    cs.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    HAL_GPIO_WritePin(GPIOC, cs.Pin, GPIO_PIN_SET);
    HAL_GPIO_Init(GPIOC, &cs);
    MX_SPI2_Init();
    INS_task(arg);
}

static uint8_t read_imu(float *obs)
{
    if (imu_task == NULL)
    {
        if (xTaskCreate(run_imu, "hil-ins", 1024U, NULL, 3U, &imu_task) != pdPASS)
            return 0U;
    }
    return INS_read_policy_imu(&obs[4]);
}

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
    BaseType_t wake = pdFALSE;
    vTaskNotifyGiveFromISR(usb_task, &wake);
    portYIELD_FROM_ISR(wake);
}

/** @brief 查看是否有完整候选帧，保留尾部可能跨包的帧标识。 */
static uint16_t peek_request(uint8_t frame[REQUEST_V2_LEN], uint32_t *session)
{
    static const uint8_t magic[3] = {'O', 'B', 'S'};
    uint32_t primask = __get_PRIMASK();
    uint16_t ready = 0U;

    /* 同时保护读位置和会话号，避免 USB 复位打断取帧。 */
    __disable_irq();
    while (((rx_write - rx_read) & RX_MASK) >= 4U)
    {
        uint16_t read = rx_read;
        uint16_t i = 0U;
        while (i < sizeof(magic) && rx_bytes[(read + i) & RX_MASK] == magic[i])
        {
            ++i;
        }
        uint8_t version = rx_bytes[(read + 3U) & RX_MASK];
        if (i == sizeof(magic) && (version == '1' || version == '2'))
        {
            uint16_t length = version == '1' ? REQUEST_LEN : REQUEST_V2_LEN;
            if (((rx_write - read) & RX_MASK) >= length)
            {
                for (i = 0U; i < length; ++i)
                {
                    frame[i] = rx_bytes[(read + i) & RX_MASK];
                }
                *session = rx_session;
                ready = length;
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

/** 前一帧还在发送时，不在原地覆盖 CDC 缓冲。 */
static uint8_t send_response(const uint8_t *response, uint16_t length, uint32_t session)
{
    uint32_t start = HAL_GetTick();
    do
    {
        uint32_t primask = __get_PRIMASK();
        __disable_irq();
        USBD_CDC_HandleTypeDef *cdc = (USBD_CDC_HandleTypeDef *)hUsbDeviceHS.pClassData;
        if (rx_session != session || hUsbDeviceHS.dev_state != USBD_STATE_CONFIGURED || cdc == NULL)
        {
            __set_PRIMASK(primask);
            return 0U;
        }
        if (cdc->TxState == 0U)
        {
            memcpy(tx_bytes, response, length);
            uint8_t result = CDC_Transmit_HS(tx_bytes, length);
            __set_PRIMASK(primask);
            return result == USBD_OK;
        }
        __set_PRIMASK(primask);
        vTaskDelay(1);
    } while (HAL_GetTick() - start < 20U);
    return 0U;
}

static void process_request(const uint8_t *request, uint32_t session)
{
    static uint32_t last_session, last_seq, last_sources;
    static uint8_t have_history;
    static float previous_action[POLICY_ACTIONS];
    const uint8_t extended = request[3] == '2';
    uint32_t seq, flags = 0U;
    memcpy(&seq, request + 4U, sizeof(seq));
    if (extended) memcpy(&flags, request + FRAME_HEADER, sizeof(flags));
    const uint32_t sources = flags & (BOARD_HISTORY | BOARD_IMU | BOARD_RC | LIVE_ENTRY);
    uint32_t status = sources;
    float obs[POLICY_OBSERVATION_COUNT], action[POLICY_ACTIONS] = {0};
    memcpy(obs, request + FRAME_HEADER + (extended ? 4U : 0U), sizeof(obs));

    if ((flags & ~(BOARD_HISTORY | BOARD_IMU | BOARD_RC | RESET_HISTORY | LIVE_ENTRY |
                   ENTRY_PERMIT | ENTRY_ACTIVE)) ||
        ((flags & LIVE_ENTRY) && !(flags & BOARD_RC)) ||
        ((flags & (ENTRY_PERMIT | ENTRY_ACTIVE)) && !(flags & LIVE_ENTRY)))
        status |= INVALID_INPUT;
    if (extended)
    {
        /* V3 的轮角观测固定屏蔽，轮速仍来自仿真。 */
        obs[14] = obs[15] = 0.0f;
        if (sources & BOARD_RC) status |= read_rc(obs, session, seq, flags);
        if ((sources & BOARD_IMU) && !read_imu(obs))
            status |= IMU_UNAVAILABLE;
        if (sources & BOARD_HISTORY)
        {
            if (have_history && !(flags & RESET_HISTORY) && !(status & RC_BLOCKED) && session == last_session &&
                seq == last_seq + 1U && sources == last_sources)
                memcpy(obs + 22, previous_action, sizeof(previous_action));
            else
                memset(obs + 22, 0, sizeof(previous_action));
        }
    }
#ifdef V3_HISTORY_FRAMES
    /* 观测序列缓存与 BOARD_HISTORY（仅回填上一拍动作）独立。 */
    if (!have_history || (flags & RESET_HISTORY) || session != last_session ||
        seq == 0U || seq != last_seq + 1U || sources != last_sources)
        policy_reset();
#endif
    have_history = 0U;
    for (unsigned i = 0; i < POLICY_OBSERVATION_COUNT; ++i)
    {
        if (!isfinite(obs[i])) status |= INVALID_INPUT;
        if (extended && i < 28U)
        {
            if (obs[i] > 100.0f) obs[i] = 100.0f;
            if (obs[i] < -100.0f) obs[i] = -100.0f;
        }
    }
    /* 回中标志只报告采样值，不能阻止通过门槛的首帧推理。 */
    if ((status & ~RC_NEUTRAL) == sources)
    {
        policy_observation_unpack(&g_policy_observation, obs);
        policy_predict(obs, action);
        for (unsigned i = 0; i < POLICY_ACTIONS; ++i)
            if (!isfinite(action[i])) status |= INVALID_INPUT;
    }
    if (!extended && status != 0U) return;

    uint8_t response[RESPONSE_V2_LEN];
    uint16_t length = extended ? RESPONSE_V2_LEN : RESPONSE_LEN;
    memcpy(response, extended ? "ACT2" : "ACT1", 4U);
    memcpy(response + 4U, &seq, sizeof(seq));
    if (extended)
    {
        memcpy(response + FRAME_HEADER, &status, sizeof(status));
        memcpy(response + FRAME_HEADER + 4U + sizeof(action), obs, sizeof(obs));
    }
    memcpy(response + FRAME_HEADER + (extended ? 4U : 0U), action, sizeof(action));
    uint32_t crc = frame_crc32(response, length - FRAME_CRC);
    memcpy(response + length - FRAME_CRC, &crc, FRAME_CRC);
    if (send_response(response, length, session) && (status & ~RC_NEUTRAL) == sources)
    {
        if (sources & BOARD_HISTORY)
            memcpy(previous_action, action, sizeof(previous_action));
        last_session = session;
        last_seq = seq;
        last_sources = sources;
        have_history = 1U;
    }
}

static void run_usb(void *arg)
{
    (void)arg;
    uint8_t request[REQUEST_V2_LEN];
    MX_USB_DEVICE_Init();
    for (;;)
    {
        uint32_t session, crc;
        uint16_t length = peek_request(request, &session);
        if (length == 0U)
        {
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            continue;
        }
        memcpy(&crc, request + length - FRAME_CRC, sizeof(crc));
        if (crc != frame_crc32(request, length - FRAME_CRC))
        {
            (void)consume_request(session, 1U);
            continue;
        }
        if (consume_request(session, length))
            process_request(request, session);
    }
}

void policy_usb_run(void)
{
    /* 仅创建 HIL 服务，不能调用会创建底盘和发送任务的 MX_FREERTOS_Init。 */
    if (xTaskCreate(run_usb, "hil-usb", 1280U, NULL, 2U, &usb_task) == pdPASS)
        vTaskStartScheduler();
    Error_Handler();
    for (;;) {}
}
#endif
