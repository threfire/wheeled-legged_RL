#include "CAN_receive.h"
#include "wheel_drive.h"
#include "hip_drive.h"
#include "hip_sysid.h"
#include "FreeRTOS.h"
#include "task.h"
#include "main.h"
#include "detect_task.h"
#include <string.h>

#include "chassis_task.h"
extern chassis_move_t chassis_move;//µ◊≈Ã‘À∂Ø ˝æ›

extern FDCAN_HandleTypeDef hfdcan1;
extern FDCAN_HandleTypeDef hfdcan2;
extern FDCAN_HandleTypeDef hfdcan3;
typedef struct
{
    uint32_t queued;
    uint32_t enqueue_failed;
    uint32_t wheel_failed;
    uint32_t wheel_cancelled;
    uint32_t wheel_unconfirmed;
    uint32_t samples;
    uint32_t dar;
    uint32_t ir_seen;
    uint32_t error_total;
    uint32_t lec[7];
    uint32_t last_error_ecr;
    uint32_t last_error_psr;
    uint32_t last_error_tick;
    uint32_t fifo_full_ticks;
    uint32_t wheel_pending;
    uint32_t wheel_sent;
    uint32_t cancel_streak;
    uint32_t max_cancel_streak;
    uint32_t first_cancel_tick;
    uint32_t last_cancel_tick;
    uint32_t joint_cancelled;
    uint32_t joint_sent;
} can_tx_stats_t;

/* Index 0..2 corresponds to FDCAN1..3. Only called from task context. */
volatile can_tx_stats_t can_tx_stats[3];
static uint32_t wheel_tx_mask[2];
static uint32_t joint_mask[2];

#if HOLEPASS_HIP_SYSID
uint32_t hip_tx_errors(void)
{
    uint32_t total = 0;
    for (unsigned i = 0; i < 2; ++i)
        total += can_tx_stats[i].enqueue_failed + can_tx_stats[i].joint_cancelled +
                 can_tx_stats[i].wheel_cancelled + can_tx_stats[i].wheel_unconfirmed;
    return total;
}
#endif

/* ÊØèË∑ØÂè™Âú®ËΩÆÊØÇ‰ªªÂä°‰∏≠ËØªÂèñ‰∏ÄÊ¨°ÔºåECR.CEL Âíå PSR.LEC ÂÖ∑ÊúâËØªÂêéÊ∏ÖÈô§ËØ≠‰πâ„ÄÇ */
static void can_sample_diag(FDCAN_GlobalTypeDef *bus, volatile can_tx_stats_t *stats)
{
    uint32_t ecr = bus->ECR;
    uint32_t psr = bus->PSR;
    uint32_t ir = bus->IR;
    uint32_t lec = psr & FDCAN_PSR_LEC;
    stats->samples++;
    stats->dar = (bus->CCCR & FDCAN_CCCR_DAR) != 0U;
    stats->ir_seen |= ir;
    stats->error_total += (ecr & FDCAN_ECR_CEL) >> FDCAN_ECR_CEL_Pos;
    if (lec > 0U && lec < 7U) stats->lec[lec]++;
    if (ecr || (lec > 0U && lec < 7U) || (psr & (FDCAN_PSR_BO | FDCAN_PSR_EP | FDCAN_PSR_EW)))
    {
        stats->last_error_ecr = ecr;
        stats->last_error_psr = psr;
        stats->last_error_tick = stats->samples;
    }
    if (!(bus->TXFQS & FDCAN_TXFQS_TFFL)) stats->fifo_full_ticks++;
}

static uint32_t can_send_frame(FDCAN_HandleTypeDef *bus, uint32_t id,
                           const uint8_t data[8], uint32_t *wheel_mask)
{
#if defined(HOLEPASS_POLICY_SHADOW)
    /* Disabled hip feedback polls only. No enable, clear-fault, wheel or gimbal frames. */
    if (id < 1U || id > 4U || bus != (id <= 2U ? &hfdcan2 : &hfdcan1) ||
        data[0] || data[1] || data[2] || data[3] || data[4] || data[5] ||
        data[6] != 0x07U || data[7] != 0xffU) return 0U;
#endif
#if defined(HOLEPASS_PREPARE_TEST)
    /* No wheel or gimbal frames in this target. */
    if (id < 1U || id > 4U || bus != (id < 3U ? &hfdcan2 : &hfdcan1)) return 0U;
#endif
    FDCAN_TxHeaderTypeDef header = {
        .Identifier = id,
        .IdType = FDCAN_STANDARD_ID,
        .TxFrameType = FDCAN_DATA_FRAME,
        .DataLength = FDCAN_DLC_BYTES_8,
        .ErrorStateIndicator = FDCAN_ESI_ACTIVE,
        .BitRateSwitch = FDCAN_BRS_OFF,
        .FDFormat = FDCAN_CLASSIC_CAN,
        .TxEventFifoControl = FDCAN_NO_TX_EVENTS,
        .MessageMarker = 0U
    };
    volatile can_tx_stats_t *stats = &can_tx_stats[bus == &hfdcan1 ? 0 : bus == &hfdcan2 ? 1 : 2];

    uint32_t slot = 0;
    /* Keep FIFO reservation, copy and slot capture indivisible across tasks. */
    taskENTER_CRITICAL();
    /* ÂÖ•ÈòüÂ§çÁî®ÊßΩ‰ΩçÂâçÂõûÊî∂Â∑≤ÂÆåÊàêÁöÑÂÖ≥ËäÇÂ∏ßÔºåÈÅøÂÖçÊääËΩÆÊØÇÂ∏ßËÆ°ÂÖ•ÂÖ≥ËäÇ„ÄÇ */
    unsigned port = bus == &hfdcan1 ? 0U : 1U;
    if (bus != &hfdcan3 && joint_mask[port])
    {
        uint32_t sent = bus->Instance->TXBTO & joint_mask[port];
        uint32_t cancelled = bus->Instance->TXBCF & joint_mask[port] & ~sent;
        stats->joint_sent += __builtin_popcount(sent);
        stats->joint_cancelled += __builtin_popcount(cancelled);
        joint_mask[port] &= ~(sent | cancelled);
    }
    if (HAL_FDCAN_AddMessageToTxFifoQ(bus, &header, data) == HAL_OK)
    {
        slot = HAL_FDCAN_GetLatestTxFifoQRequestBuffer(bus);
        if (bus != &hfdcan3)
        {
            joint_mask[port] &= ~slot;
            if (id >= 1U && id <= 4U) joint_mask[port] |= slot;
        }
        if (wheel_mask) *wheel_mask = slot;
        stats->queued++;
    }
    else
    {
        stats->enqueue_failed++;
        if (wheel_mask)
        {
            *wheel_mask = 0U;
            stats->wheel_failed++;
        }
    }
    taskEXIT_CRITICAL();
    return slot;
}

#if HOLEPASS_HIP_ACTIVE
/** @brief Â∫ïÁõò‰ªªÂä°Áã¨Âç†ÔºåËΩÆÁ´ØÂ§çÁî® FIFO ÂâçÊ†∏ÂØπÂâç‰∏ÄÊãçÁöÑÁ°¨‰ª∂ÂÆåÊàê‰Ωç„ÄÇ */
static uint32_t hip_slot[4];
static uint8_t hip_sent;

void hip_tx_poll(void)
{
    hip_sent = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        FDCAN_GlobalTypeDef *bus = i < 2 ? hfdcan2.Instance : hfdcan1.Instance;
        uint32_t slot = hip_slot[i];
        if (slot && (bus->TXBTO & slot)) hip_sent |= 1U << i;
        else if (slot && (bus->TXBRP & slot)) bus->TXBCR = slot;
        hip_slot[i] = 0;
    }
}

uint8_t hip_tx_confirmed(void)
{
    return hip_sent;
}

uint8_t hip_tx_send(unsigned i, uint16_t code)
{
    if (i >= 4) return 0;
    uint8_t data[8] = {0};
    if (code == HIP_ENABLE || code == HIP_DISABLE) memset(data, 0xff, 7);
    else if (code <= 4095U) data[6] = code >> 8;
    else return 0;
    data[7] = (uint8_t)code;
    FDCAN_HandleTypeDef *bus = i < 2 ? &hfdcan2 : &hfdcan1;
    hip_slot[i] = can_send_frame(bus, i + 1U, data, NULL);
    return hip_slot[i] != 0;
}
#endif

motor_measure_t motor_chassis[2];
Joint_Motor_t Joint_motor[4];
TwoBoardControlGimbal_t TwoBoardControlGimbal;
SuperCap_t SuperCap;
static void Calc_Motor_Angle(motor_measure_t *motor);
static float DM_J8009_uint_to_float(int x,float x_min,float x_max,int bits);

// halø‚CANªÿµ˜∫Ø ˝,Ω” ’µÁª˙ ˝æ›
void HAL_FDCAN_RxFifo0Callback(FDCAN_HandleTypeDef *hfdcan, uint32_t RxFifo0ITs)
{
	FDCAN_RxHeaderTypeDef rx_header;
	uint8_t rx_data[8];

    if (HAL_FDCAN_GetRxMessage(hfdcan, FDCAN_RX_FIFO0, &rx_header, rx_data) != HAL_OK) return;
#if HOLEPASS_HIP_SYSID
    if (rx_header.Identifier >= 0x051U && rx_header.Identifier <= 0x054U)
    {
        unsigned index = rx_header.Identifier - 0x051U;
        if (hfdcan != (index < 2 ? &hfdcan2 : &hfdcan1) ||
            rx_header.IdType != FDCAN_STANDARD_ID || rx_header.RxFrameType != FDCAN_DATA_FRAME ||
            rx_header.DataLength != FDCAN_DLC_BYTES_8) return;
        hip_rx_store(index, rx_data, DWT->CYCCNT);
    }
#endif
	switch (rx_header.Identifier)
	{
		case 0x201: //◊Û¬÷
		{
			motor_chassis[0].last_ecd=motor_chassis[0].ecd;
			motor_chassis[0].temperate=rx_data[6];
			motor_chassis[0].ecd=(rx_data[0]<<8|rx_data[1]);
			motor_chassis[0].speed_rpm=(rx_data[2]<<8|rx_data[3]);
			motor_chassis[0].given_current=(rx_data[4]<<8|rx_data[5]);
			motor_chassis[0].Torque=(float)(motor_chassis[0].given_current) / WHEEL_COUNTS_PER_NM;
			motor_chassis[0].speed_rads=motor_chassis[0].speed_rpm * (3.14159265f / 30.0f / WHEEL_RATIO);
			Calc_Motor_Angle(&motor_chassis[0]);
            motor_chassis[0].feedback_cycles = DWT->CYCCNT;
            motor_chassis[0].feedback_seq++;
			motor_chassis[0].last_angle=motor_chassis[0].angle;
			detect_hook(CHASSIS_MOTOR1_TOE);
			break;
		}
		case 0x202: //”“¬÷
		{
			motor_chassis[1].last_ecd=motor_chassis[1].ecd;
			motor_chassis[1].temperate=rx_data[6];
			motor_chassis[1].ecd=(rx_data[0]<<8|rx_data[1]);
			motor_chassis[1].speed_rpm=(rx_data[2]<<8|rx_data[3]);
			motor_chassis[1].given_current=(rx_data[4]<<8|rx_data[5]);
			motor_chassis[1].Torque=(float)(motor_chassis[1].given_current) / WHEEL_COUNTS_PER_NM;
			motor_chassis[1].speed_rads=motor_chassis[1].speed_rpm * (3.14159265f / 30.0f / WHEEL_RATIO);
			Calc_Motor_Angle(&motor_chassis[1]);
            motor_chassis[1].feedback_cycles = DWT->CYCCNT;
            motor_chassis[1].feedback_seq++;
			motor_chassis[1].last_angle=motor_chassis[1].angle;
			detect_hook(CHASSIS_MOTOR2_TOE);
			break;
		}
		case 0x051:
		{
			uint16_t Position_int=(int16_t)((uint16_t)rx_data[1]<<8|rx_data[2]);
			uint16_t Speed_int=(int16_t)((uint16_t)rx_data[3]<<4|rx_data[4]>>4);
			uint16_t Torque_int=(int16_t)((uint16_t)(rx_data[4] & 0x0F)<<8|rx_data[5]);
			
			Joint_motor[0].Status=(rx_data[0]>>4) & 0x0F;
			Joint_motor[0].Position=DM_J8009_uint_to_float(Position_int,DM_J8009_PMIN,DM_J8009_PMAX,16);
			Joint_motor[0].Speed=DM_J8009_uint_to_float(Speed_int,DM_J8009_VMIN,DM_J8009_VMAX,12);
			Joint_motor[0].Torque=DM_J8009_uint_to_float(Torque_int,DM_J8009_TMIN,DM_J8009_TMAX,12);
			detect_hook(CHASSIS_MOTOR3_TOE);
			break;
		}
		case 0x052:
		{
			uint16_t Position_int=(int16_t)((uint16_t)rx_data[1]<<8|rx_data[2]);
			uint16_t Speed_int=(int16_t)((uint16_t)rx_data[3]<<4|rx_data[4]>>4);
			uint16_t Torque_int=(int16_t)((uint16_t)(rx_data[4] & 0x0F)<<8|rx_data[5]);
			
			Joint_motor[1].Status=(rx_data[0]>>4) & 0x0F;
			Joint_motor[1].Position=DM_J8009_uint_to_float(Position_int,DM_J8009_PMIN,DM_J8009_PMAX,16);
			Joint_motor[1].Speed=DM_J8009_uint_to_float(Speed_int,DM_J8009_VMIN,DM_J8009_VMAX,12);
			Joint_motor[1].Torque=DM_J8009_uint_to_float(Torque_int,DM_J8009_TMIN,DM_J8009_TMAX,12);
			detect_hook(CHASSIS_MOTOR4_TOE);
			break;
		}
		case 0x053:
		{
			uint16_t Position_int=(int16_t)((uint16_t)rx_data[1]<<8|rx_data[2]);
			uint16_t Speed_int=(int16_t)((uint16_t)rx_data[3]<<4|rx_data[4]>>4);
			uint16_t Torque_int=(int16_t)((uint16_t)(rx_data[4] & 0x0F)<<8|rx_data[5]);
			
			Joint_motor[2].Status=(rx_data[0]>>4) & 0x0F;
			Joint_motor[2].Position=DM_J8009_uint_to_float(Position_int,DM_J8009_PMIN,DM_J8009_PMAX,16);
			Joint_motor[2].Speed=DM_J8009_uint_to_float(Speed_int,DM_J8009_VMIN,DM_J8009_VMAX,12);
			Joint_motor[2].Torque=DM_J8009_uint_to_float(Torque_int,DM_J8009_TMIN,DM_J8009_TMAX,12);
			detect_hook(CHASSIS_MOTOR5_TOE);
			break;
		}
		case 0x054:
		{
			uint16_t Position_int=(int16_t)((uint16_t)rx_data[1]<<8|rx_data[2]);
			uint16_t Speed_int=(int16_t)((uint16_t)rx_data[3]<<4|rx_data[4]>>4);
			uint16_t Torque_int=(int16_t)((uint16_t)(rx_data[4] & 0x0F)<<8|rx_data[5]);
			
			Joint_motor[3].Status=(rx_data[0]>>4) & 0x0F;
			Joint_motor[3].Position=DM_J8009_uint_to_float(Position_int,DM_J8009_PMIN,DM_J8009_PMAX,16);
			Joint_motor[3].Speed=DM_J8009_uint_to_float(Speed_int,DM_J8009_VMIN,DM_J8009_VMAX,12);
			Joint_motor[3].Torque=DM_J8009_uint_to_float(Torque_int,DM_J8009_TMIN,DM_J8009_TMAX,12);
			detect_hook(CHASSIS_MOTOR6_TOE);
			break;
		}
		case 0x081: //¿¥◊‘‘∆Ã®∞Âµƒœ˚œ¢øÿ÷∆µ◊≈Ã
		{
			TwoBoardControlGimbal.vx_set=(((int8_t)rx_data[0])*0.1f);//8Œª∑∂Œß «-128~127£¨À˘“‘Ω´£® µº ÷µ*10£©◊˜Œ™–≠“È£¨ µœ÷’˝∏∫÷µ∫Õ±£¡Ù“ªŒªæ´∂»
			TwoBoardControlGimbal.vy_set=(((int8_t)rx_data[1])*0.1f);
			TwoBoardControlGimbal.roll_set=((int8_t)(rx_data[2])*0.01f);
			TwoBoardControlGimbal.legL_mode=rx_data[3];
			TwoBoardControlGimbal.mode=rx_data[4];
			TwoBoardControlGimbal.relative_angle_yaw=(int32_t)((rx_data[5]<<24)|(rx_data[6]<<16)|(rx_data[7]<<8))*0.000001f;//Ω´£® µº ÷µ*1000000£©◊˜Œ™–≠“È£¨ µœ÷’˝∏∫÷µ∫Õ±£¡Ù6Œªæ´∂»
			detect_hook(DBUS_TOE);
			break;
		}
		case 0x082: //¿¥◊‘‘∆Ã®∞Âµƒœ˚œ¢øÿ÷∆µ◊≈Ã
		{
			TwoBoardControlGimbal.chassis_power_limit=rx_data[0]>>8|rx_data[1];
			TwoBoardControlGimbal.buffer_energy_chassis=rx_data[2]>>8|rx_data[3];
			TwoBoardControlGimbal.LeftLengthSet=(((int8_t)rx_data[4])*0.01f);
			TwoBoardControlGimbal.LeftPhi0Set=(((int8_t)rx_data[5])*0.1f);
			TwoBoardControlGimbal.RightLengthSet=(((int8_t)rx_data[6])*0.01f);
			TwoBoardControlGimbal.RightPhi0Set=(((int8_t)rx_data[7])*0.1f);
			detect_hook(DBUS_TOE);
			break;
		}
		case 0x551: //≥¨º∂µÁ»›øÿ÷∆∞Âœ˚œ¢
		{
			SuperCap.errorCode=rx_data[0];
			uint8_t power_bytes[4] = {rx_data[1], rx_data[2], rx_data[3], rx_data[4]};
      memcpy(&SuperCap.chassisPower, power_bytes, 4);//–Ë“™µ˜”√<string.h>
			SuperCap.chassisPowerLimit = (uint16_t)rx_data[5] | ((uint16_t)rx_data[6] << 8);
			SuperCap.capEnergy=rx_data[7];
			break;
		}
		
		default:
		{
			break;
		}
	}
}

//µ◊≈Ã∏¯‘∆Ã®∑¢œ˚œ¢
void chassisToGimbal(void)
{
  uint8_t data[8] = {0};
  data[0] = (int8_t)(chassis_move.Left_Leg.leg_phi0*10);
  data[1] = (int8_t)(chassis_move.Left_Leg.leg_L*100);
  data[2] = (int8_t)(chassis_move.Right_Leg.leg_phi0*10);
  data[3] = (int8_t)(chassis_move.Right_Leg.leg_L*100);
  data[4] = chassis_move.chassis_state;
  can_send_frame(&hfdcan3, 0x031, data, NULL);
}

// ˝æ›œﬁ∑˘
float Data_Clipping(float Data,float Data_Min,float Data_Max)
{
	if(Data>Data_Max)return Data_Max;
	else if(Data<Data_Min)return Data_Min;
	return Data;
}

//∏˘æ›DM_J8009Õ®–≈–≠“È£¨Ω´’˚–Õuint◊™ªª≥…∏°µ„ ˝float
static float DM_J8009_uint_to_float(int x,float x_min,float x_max,int bits)
{
	float span=x_max-x_min;
	float offset=x_min;
	return (float)(((float)x)*span/((float)(1<<bits)-1)+offset);
}

//∏˘æ›DM_J8009Õ®–≈–≠“È£¨Ω´∏°µ„ ˝float◊™ªª≥…’˚–Õuint
uint16_t DM_J8009_float_to_uint(float x,float x_min,float x_max,int bits)
{
	float span=x_max-x_min;
	float offset=x_min;
	return (uint16_t)((x-offset)/span*((float)((1<<bits)-1)));
}

/* 12 ‰Ωç MIT ÂäõÁü©Á†ÅÊåâ ¬±54 N¬∑m Ëß£Èáä„ÄÇÊà™Êñ≠Ë¥üÁ´Ø‰ºöË∂äËøá -40ÔºåÂèñÂØπÁß∞ÁöÑÂÜÖ‰æßÁ†Å„ÄÇ */
static uint16_t joint_torque_code(float torque)
{
    if (!isfinite(torque)) torque = 0.0f;
    const uint16_t max_code = DM_J8009_float_to_uint(HIP_RL_TORQUE_LIMIT_NM,
                                                      DM_J8009_TMIN, DM_J8009_TMAX, 12);
    const uint16_t min_code = 4095U - max_code;
    torque = Data_Clipping(torque, -HIP_RL_TORQUE_LIMIT_NM, HIP_RL_TORQUE_LIMIT_NM);
    uint16_t code = DM_J8009_float_to_uint(torque, DM_J8009_TMIN, DM_J8009_TMAX, 12);
    return code < min_code ? min_code : code;
}

#if defined(HOLEPASS_PREPARE_TEST)
uint8_t prepare_tx(unsigned i, float motor_nm, uint8_t enable)
{
    return hip_tx_send(i, enable ? HIP_ENABLE : joint_torque_code(motor_nm));
}
#endif

//∑¢ÀÕπÿΩ⁄µÁª˙≈§æÿ
extern void CAN_cmd_joint1(float Tor) 
{
  uint8_t data[8] = {0};
  uint16_t Torque=joint_torque_code(Tor);
	
  data[6] = Torque >> 8;
  data[7] = Torque & 0x00FF;
  can_send_frame(&hfdcan2, 0x01, data, NULL);
}

//∑¢ÀÕπÿΩ⁄µÁª˙≈§æÿ
extern void CAN_cmd_joint2(float Tor) 
{
  uint8_t data[8] = {0};
  uint16_t Torque=joint_torque_code(Tor);
	
  data[6] = Torque >> 8;
  data[7] = Torque;
  can_send_frame(&hfdcan2, 0x02, data, NULL);
}

//∑¢ÀÕπÿΩ⁄µÁª˙≈§æÿ
extern void CAN_cmd_joint3(float Tor) 
{
  uint8_t data[8] = {0};
  uint16_t Torque=joint_torque_code(Tor);

  data[6] = Torque >> 8;
  data[7] = Torque;
  can_send_frame(&hfdcan1, 0x03, data, NULL);
}

//∑¢ÀÕπÿΩ⁄µÁª˙≈§æÿ
extern void CAN_cmd_joint4(float Tor) 
{
  uint8_t data[8] = {0};
  uint16_t Torque=joint_torque_code(Tor);
	
  data[6] = Torque >> 8;
  data[7] = Torque;
  can_send_frame(&hfdcan1, 0x04, data, NULL);
}

/* Previous wheel slot, sampled before this tick enqueues the next frame. */
uint8_t wheel_previous_tx(unsigned side)
{
    FDCAN_GlobalTypeDef *bus = side ? hfdcan1.Instance : hfdcan2.Instance;
    uint32_t mask = wheel_tx_mask[side];
    volatile can_tx_stats_t *stats = &can_tx_stats[side ? 0 : 1];
    can_sample_diag(bus, stats);
    if (!mask || (bus->TXBTO & mask))
    {
        stats->cancel_streak = 0;
        if (mask) stats->wheel_sent++;
        return mask ? 1U : 0U;
    }
    if (bus->TXBCF & mask)
    {
        if (!stats->wheel_cancelled) stats->first_cancel_tick = stats->samples;
        stats->last_cancel_tick = stats->samples;
        stats->wheel_cancelled++;
        if (++stats->cancel_streak > stats->max_cancel_streak)
            stats->max_cancel_streak = stats->cancel_streak;
        return 2;
    }
    stats->cancel_streak = 0;
    if (bus->TXBRP & mask) stats->wheel_pending++;
    stats->wheel_unconfirmed++;
    return 3;
}

extern void CAN_cmd_wheel_right(int16_t current)
{
  uint8_t data[8] = {0};
  data[2] = (uint16_t)current >> 8;
  data[3] = current;
  can_send_frame(&hfdcan1, 0x200, data, &wheel_tx_mask[1]);
}

extern void CAN_cmd_wheel_left(int16_t current)
{
  uint8_t data[8] = {0};
  data[0] = (uint16_t)current >> 8;
  data[1] = current;
  can_send_frame(&hfdcan2, 0x200, data, &wheel_tx_mask[0]);
}

//ªÒ»°¬÷Ï±µÁª˙÷∏’Î
const motor_measure_t *get_wheel_left_measure_point(void)
{
  return &motor_chassis[0];
}

//ªÒ»°¬÷Ï±µÁª˙÷∏’Î
const motor_measure_t *get_wheel_right_measure_point(void)
{
  return &motor_chassis[1];
}
//ªÒ»°πÿΩ⁄µÁª˙÷∏’Î
const Joint_Motor_t *get_joint_right_ahead_measure_point(void)
{
  return &Joint_motor[3];
}
//ªÒ»°πÿΩ⁄µÁª˙÷∏’Î
const Joint_Motor_t *get_joint_right_back_measure_point(void)
{
  return &Joint_motor[2];
}
//ªÒ»°πÿΩ⁄µÁª˙÷∏’Î
const Joint_Motor_t *get_joint_left_back_measure_point(void)
{
  return &Joint_motor[0];
}
//ªÒ»°πÿΩ⁄µÁª˙÷∏’Î
const Joint_Motor_t *get_joint_left_ahead_measure_point(void)
{
  return &Joint_motor[1];
}

//º∆À„¬÷Ï±µÁª˙–˝◊™µƒΩ«∂»
void Calc_Motor_Angle(motor_measure_t *motor)
{

	if (motor->ecd - motor->last_ecd > 4095.5)
	{
		motor->round--;
	}
	else if (motor->ecd - motor->last_ecd < -4095.5)
	{
		motor->round++;
	}	

	motor->angle = (float)(motor->round * ANGLE_T + motor->ecd)/ANGLE_T*3.1415926f*2 / WHEEL_RATIO;
}

//πÿΩ⁄µÁª˙1≥ı ºªØ
static void CAN_cmd_joint1_Init(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFC;
  can_send_frame(&hfdcan2, 0x01, data, NULL);
}

static void CAN_cmd_joint1_enable(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFB;
  can_send_frame(&hfdcan2, 0x01, data, NULL);
}

//πÿΩ⁄µÁª˙2≥ı ºªØ
static void CAN_cmd_joint2_Init(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFC;
  can_send_frame(&hfdcan2, 0x02, data, NULL);
}

static void CAN_cmd_joint2_enable(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFB;
  can_send_frame(&hfdcan2, 0x02, data, NULL);
}

//πÿΩ⁄µÁª˙3≥ı ºªØ
static void CAN_cmd_joint3_Init(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFC;
  can_send_frame(&hfdcan1, 0x03, data, NULL);
}

static void CAN_cmd_joint3_enable(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFB;
  can_send_frame(&hfdcan1, 0x03, data, NULL);
}

//πÿΩ⁄µÁª˙4≥ı ºªØ
static void CAN_cmd_joint4_Init(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFC;
  can_send_frame(&hfdcan1, 0x04, data, NULL);
}

static void CAN_cmd_joint4_enable(void) 
{
  uint8_t data[8] = {0};
  data[0] = 0xFF;
  data[1] = 0xFF;
  data[2] = 0xFF;
  data[3] = 0xFF;
  data[4] = 0xFF;
  data[5] = 0xFF;
  data[6] = 0xFF;
  data[7] = 0xFB;
  can_send_frame(&hfdcan1, 0x04, data, NULL);
}

//πÿΩ⁄µÁª˙≥ı ºªØ
void Joint_motor_Init(void)
{
	//µÁª˙ πƒ‹∆Ù∂Ø
	if(Joint_motor[0].Status==0x00||Joint_motor[1].Status==0x00||Joint_motor[2].Status==0x00||Joint_motor[3].Status==0x00)
	{
	CAN_cmd_joint1_Init();
	CAN_cmd_joint3_Init();
	HAL_Delay(20);//µÁª˙ «ªÿª∑ Ωµƒ£¨“ª∑¢“ª ’£¨À˘“‘–Ë“™“ªµ„µ„—” ±
	CAN_cmd_joint2_Init();
	CAN_cmd_joint4_Init();
	}
	//µÁª˙CANTimeout ± πƒ‹∆Ù∂Ø
	else if(Joint_motor[0].Status==0x0D||Joint_motor[1].Status==0x0D||Joint_motor[2].Status==0x0D||Joint_motor[3].Status==0x0D)
	{
	CAN_cmd_joint1_enable();
	CAN_cmd_joint3_enable();
	HAL_Delay(20);
	CAN_cmd_joint2_enable();
	CAN_cmd_joint4_enable();
	}
	else
	{
	CAN_cmd_joint1(0);
	CAN_cmd_joint3(0);
	HAL_Delay(20);
	CAN_cmd_joint2(0);
	CAN_cmd_joint4(0);
	}
}
