#include "BMI088Middleware.h"
#include "bsp_delay.h"
#include "Freertos.h"
#include "task.h"
#include "main.h"
static uint8_t spi_error;

uint8_t BMI088_take_spi_error(void)
{
    uint8_t error = spi_error;
    spi_error = 0U;
    return error;
}

extern SPI_HandleTypeDef hspi2;


void BMI088_GPIO_init(void)
{

}

void BMI088_com_init(void)
{


}

void BMI088_delay_ms(uint16_t ms)
{
    vTaskDelay(ms);
}

void BMI088_delay_us(uint16_t us)
{
#if defined(HOLEPASS_POLICY_USB)
    /* 仅初始化调用。让 USB 任务继续应答，避免等待调试器可能关闭的 DWT。 */
    vTaskDelay(1U + pdMS_TO_TICKS(((uint32_t)us + 999U) / 1000U));
#else
    delay_us(us);
#endif
}
void BMI088_ACCEL_NS_L(void)
{
    HAL_GPIO_WritePin(ACC_CS_GPIO_Port, ACC_CS_Pin, GPIO_PIN_RESET);
}
void BMI088_ACCEL_NS_H(void)
{
    HAL_GPIO_WritePin(ACC_CS_GPIO_Port, ACC_CS_Pin, GPIO_PIN_SET);
}

void BMI088_GYRO_NS_L(void)
{
    HAL_GPIO_WritePin(GYRO_CS_GPIO_Port, GYRO_CS_Pin, GPIO_PIN_RESET);
}
void BMI088_GYRO_NS_H(void)
{
    HAL_GPIO_WritePin(GYRO_CS_GPIO_Port, GYRO_CS_Pin, GPIO_PIN_SET);
}
uint8_t BMI088_read_write_byte(uint8_t txdata)
{
    uint8_t rx_data;
    if (HAL_SPI_TransmitReceive(&hspi2, &txdata, &rx_data, 1, 2) != HAL_OK)
    {
        spi_error = 1U;
        return 0;
    }
    return rx_data;
}
