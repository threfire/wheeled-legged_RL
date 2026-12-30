#include "chassis_task.h"
#include "policy_rc.h"
#include "user_lib.h"
#include "detect_task.h"
#include "Freertos.h"
#include "task.h"
#include "CAN_receive.h"
#include "chassis_behaviour.h"
#include "leg_position.h"
#include "math.h"
#include <string.h>
#include "leg_speed.h"
#include "leg_force.h"
#include "policy.h"
#include "policy_observation.h"
#include "wheel_prbs_id.h"
#include "hip_sysid.h"
#include "hip_drive.h"
#include "prepare_release.h"
#include "wheel_pi.h"
#include "BMI088driver.h"
#include "INS_task.h"
#include "arm_math.h"
#include "kalman_filter.h"

#include "KNN.h"
#include "ClimbKNN.h"

chassis_move_t chassis_move;//底盘运动数据
extern TwoBoardControlGimbal_t TwoBoardControlGimbal;

static void chassis_init(void);
static void chassis_feedback_update(void);
static void chassis_set_mode(void);
static void chassis_set_contorl(void);
#if HOLEPASS_TAKEOVER_SHADOW
#include "takeover_shadow.h"
#if !DEBUG
#error "takeover-shadow requires DEBUG"
#endif
static float shadow_drive[6];
#else
static void chassis_control_loop(void);
#endif
static void chassis_Fn_calc(void);

KalmanFilter_t BodyMotionEstimation;
//状态向量x=[v a],量测向量z=[v a]
float MotionEstimation_P[4]={	1.0f,		0.0f,			//[1 0
								0.0f,		1.0f,		};	//	0 1]
float MotionEstimation_F[4]={	1.0f,		0.001f,			//[1 t
								0.0f,		1.0f,		};	//	0 1]
float MotionEstimation_H[4]={	1.0f,		0.0f,
								0.0f,		1.0f,		};	//不变
float MotionEstimation_Q[4]={	0.1f,		0.0f,			//[速度过程噪声       0	
								0.0f,		0.1f,		};	//       0       加速度过程噪声]Q_a要大，相信加速度从而实现滤掉打滑
float MotionEstimation_R[4]={	100.0f,		0.00f,			 //[速度测量噪声       0	
								0.0f,		1000000000000.0f,	};   //       0       加速度测量噪声]

//腿长平均值算LQR
float Leg_L;
//设置控制量
float x_set;
float dx_set;
								
//roll轴补偿力								
float stab_roll_F=0;
float Forward_F_Right;
float Forward_F_Left;								
static void chassis_speed_calc(void);
static void chassis_stay_STANDING(void);
static void chassis_stay_PID_CONTROL_LEG_AND_WHEEL(void);
static void chassis_stay_FAILING(void);
static void chassis_stay_ZERO_FORCE(void);
static void chassis_jump_set(void);
static void chassis_get_F(void);
static void chassis_stay_CLIMB_THE_STAIRS(void);
static void Chassis_Power_Control(void);
//旋转离心力补偿
float FnForFa=0;
float LeftFnForFa=0;
float RightFnForFa=0;
//跳跃补偿力							
float JumpThetaToMid=0;
//气弹簧力
float LeftSpringForceForV=0;
float LeftSpringForceForTp=0;
float RightSpringForceForV=0;
float RightSpringForceForTp=0;

#define GasSpringTempAngle 0.2443f
float LeftGasSpringLegToAngle=0;
float LeftGasSpringL=0; 
float LeftGasSpringForceForV=0; 

float RightGasSpringLegToAngle=0;
float RightGasSpringL=0; 
float RightGasSpringForceForV=0; 

float last_rightTp=0;
float last_leftTp=0;

//一点补偿让身体平衡
float pitchToBadyBalance=0.10;//0.12后退则补偿为正，前进补偿给负

float liftoff_detected=0;
float confidence=0;

float OutPowerWheelDx;
float OutPowerJointDx;
#if defined(HOLEPASS_RL_LIVE)
#if DEBUG || defined(HOLEPASS_POLICY_SHADOW) || defined(HOLEPASS_PREPARE_TEST) || \
    HOLEPASS_HIP_SYSID || HOLEPASS_HIP_ACTIVE || HOLEPASS_WHEEL_PRBS_ID || \
    defined(HOLEPASS_POLICY_USB) || defined(HOLEPASS_POLICY_BENCH) || HOLEPASS_TAKEOVER_SHADOW
#error "deploy-live requires the standalone production controller and DEBUG=0"
#endif
#endif

#define POLICY_PERIOD_TICKS pdMS_TO_TICKS(20U)
#define POLICY_TIMEOUT_TICKS (2U * POLICY_PERIOD_TICKS)

#if defined(HOLEPASS_POLICY_SHADOW) && (HOLEPASS_HIP_SYSID || HOLEPASS_WHEEL_PRBS_ID || defined(HOLEPASS_POLICY_USB))
#error "policy-shadow requires the standalone real observation path"
#endif
#if HOLEPASS_TAKEOVER_SHADOW
#define SHADOW_SLOTS 256U
#else
#define SHADOW_SLOTS 64U
#endif
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
/* Kept with the network request, including across worker preemption. */
typedef struct {
    uint32_t tick, rc_age, mode, online, hip_status, imu_valid, epoch;
    int32_t s0, s1, ch3, ch0, height_mm, vx_mm_s;
    float wz;
} ShadowSample;
typedef struct {
    uint32_t seq, applied, ready;
    ShadowSample sample;
    float observation[35], action[6], target[4], motor_nm[4], current[2];
    float q[4], dq[4], wheel[2], integral[2];
    float drive[6];  /* Actual controller input, separate from the network history. */
} ShadowFrame;
_Static_assert(sizeof(ShadowFrame) == 344U, "shadow telemetry layout");
volatile ShadowFrame policy_shadow_frames[SHADOW_SLOTS];
volatile uint32_t policy_shadow_seq;
static ShadowSample shadow_sample;
#endif

typedef struct
{
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
    ShadowSample sample;
#endif
    float observation[POLICY_OBSERVATION_COUNT];
    TickType_t tick;
    uint32_t epoch;
} PolicyInput;

typedef struct
{
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
    ShadowSample sample;
    float observation[POLICY_OBSERVATION_COUNT];
#endif
    float action[6];
    TickType_t tick;
    uint32_t epoch;
} PolicyOutput;

static StaticTask_t policy_tcb;
static StackType_t policy_stack[1024];
static TaskHandle_t policy_handle;
static PolicyInput policy_input;
static PolicyOutput policy_output[2];
static volatile uint8_t published_index;
static volatile uint32_t policy_epoch = 1U;
static uint8_t policy_enabled;
static WheelPI wheel_pi[2];
static TickType_t next_policy_tick;
static volatile TickType_t applied_tick;
static float last_action[6];

/* A fresh PREPARE can carry its PD targets across the first inference.
 * One missed decision deadline aborts entry. Normal RL retains its 40 ms freshness check. */
#define ENTRY_BLEND_MS 16U
_Static_assert(ENTRY_BLEND_MS < POLICY_PERIOD_TICKS, "entry ramp must fit a decision period");
static enum { ENTRY_NONE, ENTRY_WAIT, ENTRY_BLEND, ENTRY_BLOCKED } entry_phase;
static TickType_t entry_tick;
static volatile uint32_t rejected_epoch;

/* DWT elapsed cycles include interrupts and preemption. */
volatile struct
{
    uint32_t loops, period_cycles, max_period_cycles, missed_ticks;
    uint32_t predictions, predict_cycles, max_predict_cycles;
    uint32_t invalid_actions, invalid_observations, timeouts, ready;
} chassis_timing;

static void policy_worker(void *arg)
{
    (void)arg;
#ifdef V3_HISTORY_FRAMES
    uint32_t history_epoch = 0U;
#endif
    for (;;)
    {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        PolicyInput input;
        taskENTER_CRITICAL();
        input = policy_input;
        taskEXIT_CRITICAL();
        if (input.epoch != policy_epoch)
            continue;

        uint8_t slot = published_index ^ 1U;
        PolicyOutput *result = &policy_output[slot];
#ifdef V3_HISTORY_FRAMES
        /* Reset in the inference worker so disabling cannot race an active prediction. */
        if (input.epoch != history_epoch) {
            policy_reset();
            history_epoch = input.epoch;
        }
#endif
        uint32_t start = DWT->CYCCNT;
        policy_predict(input.observation, result->action);
        uint32_t cycles = DWT->CYCCNT - start;
        chassis_timing.predict_cycles = cycles;
        if (cycles > chassis_timing.max_predict_cycles)
            chassis_timing.max_predict_cycles = cycles;
        chassis_timing.predictions++;
        uint8_t valid = 1U;
        for (unsigned i = 0; i < 6; ++i)
            if (!isfinite(result->action[i]))
                valid = 0U;
        if (!valid)
        {
            chassis_timing.invalid_actions++;
            rejected_epoch = input.epoch;
            continue;
        }
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
        result->sample = input.sample;
        memcpy(result->observation, input.observation, sizeof(result->observation));
#endif
        result->tick = input.tick;
        result->epoch = input.epoch;
        taskENTER_CRITICAL();
        if (policy_epoch == input.epoch)
        {
            __DMB();
            published_index = slot;
        }
        taskEXIT_CRITICAL();
    }
}

uint8_t chassis_action_fresh(void)
{
    return chassis_timing.ready &&
           (xTaskGetTickCount() - applied_tick < POLICY_TIMEOUT_TICKS);
}

/* Reject the entire six-axis output before enqueue, including faults that
 * appear after control calculation. A dispatch fault cannot self-clear in RL. */
static volatile uint8_t tx_blocked;
uint8_t chassis_output_allowed(void)
{
    if (chassis_move.chassis_mode != CHASSIS_POLICY_CONTROL ||
        tx_blocked || !chassis_timing.ready) return 0U;
    RC_ctrl_t rc;
    uint32_t age;
    float imu[6];
    uint8_t ok = chassis_action_fresh() && !toe_is_error(DBUS_TOE) &&
                 dr16_read(&rc, &age) && INS_read_policy_imu(imu) &&
                 chassis_move.Joint_Left_Back.chassis_motor_measure->Status == 1U &&
                 chassis_move.Joint_Left_Ahead.chassis_motor_measure->Status == 1U &&
                 chassis_move.Joint_Right_Back.chassis_motor_measure->Status == 1U &&
                 chassis_move.Joint_Right_Ahead.chassis_motor_measure->Status == 1U;
    for (unsigned i = 0; ok && i < 6U; ++i)
        if (toe_is_error(CHASSIS_MOTOR1_TOE + i)) ok = 0U;
    if (!ok) tx_blocked = 1U;
    return ok;
}

static void policy_disable(void)
{
    if (entry_phase == ENTRY_WAIT || entry_phase == ENTRY_BLEND)
        entry_phase = ENTRY_BLOCKED;
    if (policy_enabled)
    {
        policy_enabled = 0U;
        policy_epoch++;
        memset(last_action, 0, sizeof(last_action));
    }
    chassis_timing.ready = 0U;
    chassis_stay_ZERO_FORCE();
}

/* Share the exact wheel channels with the isolated direction test. */
static void policy_update_wheel_observation(void)
{
    g_policy_observation.leg_position[4] = 0.0f;
    g_policy_observation.leg_position[5] = 0.0f;
    g_policy_observation.motor_velocity[4] = WHEEL_LEFT_DIR * chassis_move.Wheel_Left.chassis_motor_measure->speed_rads * 0.1f;
    g_policy_observation.motor_velocity[5] = WHEEL_RIGHT_DIR * chassis_move.Wheel_Right.chassis_motor_measure->speed_rads * 0.1f;
}

void chassis_task(void const *pvParameters)
{
  //空闲一段时间
  vTaskDelay(CHASSIS_TASK_INIT_TIME);
  //底盘初始化
#if defined(HOLEPASS_PREPARE_TEST)
#if HOLEPASS_TAKEOVER_SHADOW
  policy_handle = xTaskCreateStatic(policy_worker, "policy", 1024U, NULL,
                                    uxTaskPriorityGet(NULL) - 1U, policy_stack, &policy_tcb);
  configASSERT(policy_handle != NULL);
#endif
  extern void prepare_test_run(void);
  prepare_test_run();
#else
  chassis_init();
#if HOLEPASS_HIP_SYSID
  _Static_assert(configTICK_RATE_HZ == 1000 && CHASSIS_CONTROL_TIME_MS == 1, "HipSysId tick");
  chassis_move.chassis_mode = CHASSIS_ZERO_FORCE;
  TickType_t wake = xTaskGetTickCount();
  const uint32_t cycles_us = SystemCoreClock / 1000000U;
  for (;;)
  {
      HipRx rx[4];
      uint32_t mask = __get_PRIMASK();
      __disable_irq();
      hip_rx_copy(rx);
      uint32_t cycles = DWT->CYCCNT;
      __set_PRIMASK(mask);
      TickType_t tick = xTaskGetTickCount();
      chassis_timing.loops++;
#if HOLEPASS_HIP_ACTIVE
      hip_tx_poll();
#endif
      wheel_previous_tx(0);
      wheel_previous_tx(1);
      CAN_cmd_wheel_left(0);
      CAN_cmd_wheel_right(0);
      uint8_t ok = toe_is_error(DBUS_TOE) && chassis_move.chassis_mode == CHASSIS_ZERO_FORCE &&
                   (DWT->CTRL & DWT_CTRL_CYCCNTENA_Msk);
      for (unsigned id = CHASSIS_MOTOR1_TOE; id <= CHASSIS_MOTOR6_TOE; ++id)
          if (toe_is_error(id)) ok = 0;
      hip_id_tick(rx, cycles, cycles_us, tick, ok, hip_tx_errors());
      TickType_t now = xTaskGetTickCount();
      chassis_timing.missed_ticks += now - wake;
      wake = now;
      vTaskDelayUntil(&wake, CHASSIS_CONTROL_TIME_MS);
  }
#else
  policy_handle = xTaskCreateStatic(policy_worker, "policy", 1024U, NULL,
                                    uxTaskPriorityGet(NULL) - 1U, policy_stack, &policy_tcb);
  configASSERT(policy_handle != NULL);
  //判断底盘电机是否都在线
#if !defined(HOLEPASS_POLICY_SHADOW)
   while (toe_is_error(CHASSIS_MOTOR1_TOE) || toe_is_error(CHASSIS_MOTOR2_TOE) || toe_is_error(CHASSIS_MOTOR3_TOE) || toe_is_error(CHASSIS_MOTOR4_TOE) || toe_is_error(CHASSIS_MOTOR5_TOE) || toe_is_error(CHASSIS_MOTOR6_TOE))
   {
    vTaskDelay(CHASSIS_CONTROL_TIME_MS);
   }
#endif
   
  TickType_t wake = xTaskGetTickCount();
  uint32_t previous = DWT->CYCCNT;
  while (1)
  {
    uint32_t now_cycles = DWT->CYCCNT;
    if (chassis_timing.loops != 0U)
    {
        uint32_t period = now_cycles - previous;
        chassis_timing.period_cycles = period;
        if (period > chassis_timing.max_period_cycles)
            chassis_timing.max_period_cycles = period;
    }
    previous = now_cycles;
    chassis_timing.loops++;
    //设置底盘控制模式
#if HOLEPASS_WHEEL_PRBS_ID
    chassis_set_mode();
    //底盘数据更新
    chassis_feedback_update();
    //底盘控制量设置
    chassis_set_contorl();
    //底盘控制
		uint8_t was_active = wheel_prbs_id_is_active();
		wheel_prbs_feedback_t wheel_id_left_feedback;
		wheel_prbs_feedback_t wheel_id_right_feedback;
		wheel_id_left_feedback.previous_tx = wheel_previous_tx(0);
        wheel_id_left_feedback.age_us = (DWT->CYCCNT - chassis_move.Wheel_Left.chassis_motor_measure->feedback_cycles) / (SystemCoreClock / 1000000U);
        wheel_id_left_feedback.temperature = chassis_move.Wheel_Left.chassis_motor_measure->temperate;
        wheel_id_left_feedback.feedback_seq = chassis_move.Wheel_Left.chassis_motor_measure->feedback_seq;
		wheel_id_left_feedback.given_current = chassis_move.Wheel_Left.chassis_motor_measure->given_current;
		wheel_id_left_feedback.speed_rpm = chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm;
		wheel_id_left_feedback.angle_rad = chassis_move.Wheel_Left.chassis_motor_measure->angle;
		wheel_id_right_feedback.previous_tx = wheel_previous_tx(1);
        wheel_id_right_feedback.age_us = (DWT->CYCCNT - chassis_move.Wheel_Right.chassis_motor_measure->feedback_cycles) / (SystemCoreClock / 1000000U);
        wheel_id_right_feedback.temperature = chassis_move.Wheel_Right.chassis_motor_measure->temperate;
        wheel_id_right_feedback.feedback_seq = chassis_move.Wheel_Right.chassis_motor_measure->feedback_seq;
		wheel_id_right_feedback.given_current = chassis_move.Wheel_Right.chassis_motor_measure->given_current;
		wheel_id_right_feedback.speed_rpm = chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm;
		wheel_id_right_feedback.angle_rad = chassis_move.Wheel_Right.chassis_motor_measure->angle;
		wheel_prbs_id_update(&wheel_id_left_feedback,
		                      &wheel_id_right_feedback,
		                      (uint8_t)(!toe_is_error(CHASSIS_MOTOR1_TOE) &&
		                                !toe_is_error(CHASSIS_MOTOR2_TOE) &&
		                                !toe_is_error(CHASSIS_MOTOR3_TOE) &&
		                                !toe_is_error(CHASSIS_MOTOR4_TOE) &&
		                                !toe_is_error(CHASSIS_MOTOR5_TOE) &&
		                                !toe_is_error(CHASSIS_MOTOR6_TOE) &&
                                        chassis_move.chassis_mode == CHASSIS_DEBUG_MODE &&
                                        toe_is_error(DBUS_TOE)),
                              chassis_timing.period_cycles, SystemCoreClock / 1000U);
			//当遥控器掉线的时候，发送给底盘电机零电流.
            policy_disable();
            policy_update_wheel_observation();
#else
    chassis_feedback_update();
    chassis_control_loop();
#endif
#if !defined(HOLEPASS_POLICY_SHADOW)
    int16_t left = 0, right = 0;
#if HOLEPASS_WHEEL_PRBS_ID
    if (wheel_prbs_id_is_active())
    {
        uint8_t online = 1U;
        for (unsigned i = 0; i < 6U; ++i)
            if (toe_is_error(CHASSIS_MOTOR1_TOE + i)) online = 0U;
        if (online) {
            left = wheel_prbs_id_left_command();
            right = wheel_prbs_id_right_command();
        }
    }
    else if (!was_active && chassis_output_allowed())
#else
    if (chassis_output_allowed())
#endif
    {
        left = chassis_move.Wheel_Left.set_current;
        right = chassis_move.Wheel_Right.set_current;
    }
    CAN_cmd_wheel_left(left);
    CAN_cmd_wheel_right(right);
#if !HOLEPASS_WHEEL_PRBS_ID
	if(chassis_move.Joint_Left_Back.chassis_motor_measure->Status!=1||
		 chassis_move.Joint_Left_Ahead.chassis_motor_measure->Status!=1||
		 chassis_move.Joint_Right_Back.chassis_motor_measure->Status!=1||
		 chassis_move.Joint_Right_Ahead.chassis_motor_measure->Status!=1)
   {
	//关节电机初始化
	Joint_motor_Init();
   }
#endif
#endif /* !HOLEPASS_POLICY_SHADOW */
	
    //系统延时
    TickType_t now = xTaskGetTickCount();
    if (now != wake)
    {
        chassis_timing.missed_ticks += now - wake;
        wake = now; /* Skip missed deadlines instead of issuing catch-up commands. */
    }
    vTaskDelayUntil(&wake, CHASSIS_CONTROL_TIME_MS);
  }
#endif
#endif /* !HOLEPASS_PREPARE_TEST */
}

static void chassis_init(void)
{
	//速度估计卡尔曼
	Kalman_Filter_Init(&BodyMotionEstimation,2,0,2);
	memcpy(BodyMotionEstimation.P_data,MotionEstimation_P,sizeof(MotionEstimation_P));
	memcpy(BodyMotionEstimation.F_data,MotionEstimation_F,sizeof(MotionEstimation_F));
	memcpy(BodyMotionEstimation.H_data,MotionEstimation_H,sizeof(MotionEstimation_H));
	memcpy(BodyMotionEstimation.Q_data,MotionEstimation_Q,sizeof(MotionEstimation_Q));
	memcpy(BodyMotionEstimation.R_data,MotionEstimation_R,sizeof(MotionEstimation_R));
	//通过指针获取各个电机数据
	chassis_move.Wheel_Left.chassis_motor_measure=get_wheel_left_measure_point();
	chassis_move.Wheel_Right.chassis_motor_measure=get_wheel_right_measure_point();
	wheel_prbs_id_init();
	chassis_move.Joint_Left_Back.chassis_motor_measure=get_joint_left_back_measure_point();
	chassis_move.Joint_Left_Ahead.chassis_motor_measure=get_joint_left_ahead_measure_point();
	chassis_move.Joint_Right_Back.chassis_motor_measure=get_joint_right_back_measure_point();
	chassis_move.Joint_Right_Ahead.chassis_motor_measure=get_joint_right_ahead_measure_point();
	//腿长PID
	PID_init(&chassis_move.Right_Leg.L_PID,JOINT_CURRENT_KP,JOINT_CURRENT_KI,JOINT_CURRENT_KD,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
	PID_init(&chassis_move.Left_Leg.L_PID,JOINT_CURRENT_KP,JOINT_CURRENT_KI,JOINT_CURRENT_KD,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
	gimbal_PID_init(&chassis_move.Joint_Right_Back.JointAngle,JOINT_Angle_KP,JOINT_Angle_KI,JOINT_Angle_KD,JOINT_Angle_KF,JOINT_Angle_I_BAND,JOINT_Angle_DT,JOINT_Angle_MAX_OUT,JOINT_Angle_MAX_IOUT);//5,0,0,0,0,0.001,5,
	PID_init(&chassis_move.Joint_Right_Back.JointSpeed,JOINT_Speed_KP,JOINT_Speed_KI,JOINT_Speed_KD,JOINT_Speed_I_BAND,JOINT_Speed_DT,JOINT_Speed_MAX_OUT,JOINT_Speed_MAX_IOUT);//10,0,0,0,0.001,30,0
	gimbal_PID_init(&chassis_move.Joint_Right_Ahead.JointAngle,JOINT_Angle_KP,JOINT_Angle_KI,JOINT_Angle_KD,JOINT_Angle_KF,JOINT_Angle_I_BAND,JOINT_Angle_DT,JOINT_Angle_MAX_OUT,JOINT_Angle_MAX_IOUT);
	PID_init(&chassis_move.Joint_Right_Ahead.JointSpeed,JOINT_Speed_KP,JOINT_Speed_KI,JOINT_Speed_KD,JOINT_Speed_I_BAND,JOINT_Speed_DT,JOINT_Speed_MAX_OUT,JOINT_Speed_MAX_IOUT);
	gimbal_PID_init(&chassis_move.Joint_Left_Back.JointAngle,JOINT_Angle_KP,JOINT_Angle_KI,JOINT_Angle_KD,JOINT_Angle_KF,JOINT_Angle_I_BAND,JOINT_Angle_DT,JOINT_Angle_MAX_OUT,JOINT_Angle_MAX_IOUT);
	PID_init(&chassis_move.Joint_Left_Back.JointSpeed,JOINT_Speed_KP,JOINT_Speed_KI,JOINT_Speed_KD,JOINT_Speed_I_BAND,JOINT_Speed_DT,JOINT_Speed_MAX_OUT,JOINT_Speed_MAX_IOUT);
	gimbal_PID_init(&chassis_move.Joint_Left_Ahead.JointAngle,JOINT_Angle_KP,JOINT_Angle_KI,JOINT_Angle_KD,JOINT_Angle_KF,JOINT_Angle_I_BAND,JOINT_Angle_DT,JOINT_Angle_MAX_OUT,JOINT_Angle_MAX_IOUT);
	PID_init(&chassis_move.Joint_Left_Ahead.JointSpeed,JOINT_Speed_KP,JOINT_Speed_KI,JOINT_Speed_KD,JOINT_Speed_I_BAND,JOINT_Speed_DT,JOINT_Speed_MAX_OUT,JOINT_Speed_MAX_IOUT);
	//防劈叉PD
	chassis_move.Coordinate_Tp_P=COORDINATE_TP_P;
	chassis_move.Coordinate_Tp_D=COORDINATE_TP_D;
	//转向力矩的P
	chassis_move.Yaw_turn_P=YAW_TURN_P;
	//腿长初始设置
	chassis_move.Left_Leg.leg_L_set=CHASSIS_LEG_MIN;
	chassis_move.Right_Leg.leg_L_set=CHASSIS_LEG_MIN;
	chassis_move.L_set=CHASSIS_LEG_MIN;
	chassis_move.Left_Leg.leg_phi0_set=LEG_DOWN_RAD;
	chassis_move.Right_Leg.leg_phi0_set=LEG_DOWN_RAD;
	//初始化为无力模式
#if DEBUG == 1
	chassis_move.chassis_mode = CHASSIS_DEBUG_MODE;
#else
	chassis_move.chassis_mode = CHASSIS_ZERO_FORCE;
#endif
	//底盘数据获取
	chassis_feedback_update();
	//跳跃相关初始化
	chassis_move.chassis_jump_stage=SQUAT_DOWN;
	chassis_move.ClimbTheStairsFlag=0;
	//爬台阶相关初始化
	chassis_move.chassis_climb_stage=FALL_DOWN;
	chassis_move.ChassisClimbFallDownTime=0;
	//变速小陀螺相关初始化
	chassis_move.TopSwitchTime=0;
	
	chassis_move.ClimbFlag=0;
	impact_detector_init();
	chassis_move.AutoSave=0;
   //强行保证复位后时电机使能
#if !HOLEPASS_HIP_SYSID && !HOLEPASS_WHEEL_PRBS_ID && !defined(HOLEPASS_POLICY_SHADOW)
   while (chassis_move.Joint_Left_Back.chassis_motor_measure->Status!=1||
		  chassis_move.Joint_Left_Ahead.chassis_motor_measure->Status!=1||
		  chassis_move.Joint_Right_Back.chassis_motor_measure->Status!=1||
		  chassis_move.Joint_Right_Ahead.chassis_motor_measure->Status!=1)
   {
	//关节电机初始化
	Joint_motor_Init();
	vTaskDelay(CHASSIS_CONTROL_TIME_MS);
   }
#endif
}

static void chassis_feedback_update(void)
{
    chassis_move.Left_Leg.leg_phi4 = rad_format(chassis_move.Joint_Left_Back.chassis_motor_measure->Position - HIP_LR_ZERO_RAD);
    chassis_move.Left_Leg.leg_phi1 = rad_format(chassis_move.Joint_Left_Ahead.chassis_motor_measure->Position - HIP_LF_ZERO_RAD);
    chassis_move.Right_Leg.leg_phi4 = -rad_format(chassis_move.Joint_Right_Back.chassis_motor_measure->Position - HIP_RR_ZERO_RAD);
    chassis_move.Right_Leg.leg_phi1 = -rad_format(chassis_move.Joint_Right_Ahead.chassis_motor_measure->Position - HIP_RF_ZERO_RAD);
    leg_position(chassis_move.Left_Leg.leg_phi1, chassis_move.Left_Leg.leg_phi4, &chassis_move.Left_Leg.leg_L, &chassis_move.Left_Leg.leg_phi0);
    leg_position(chassis_move.Right_Leg.leg_phi1, chassis_move.Right_Leg.leg_phi4, &chassis_move.Right_Leg.leg_L, &chassis_move.Right_Leg.leg_phi0);
    chassis_move.Left_Leg.leg_angle = leg_body_angle(chassis_move.Left_Leg.leg_phi0);
    chassis_move.Right_Leg.leg_angle = leg_body_angle(chassis_move.Right_Leg.leg_phi0);
	chassis_move.Left_Leg.leg_d_phi1=chassis_move.Joint_Left_Ahead.chassis_motor_measure->Speed;
	chassis_move.Left_Leg.leg_d_phi4=chassis_move.Joint_Left_Back.chassis_motor_measure->Speed;
	leg_speed(chassis_move.Left_Leg.leg_d_phi1,chassis_move.Left_Leg.leg_d_phi4,chassis_move.Left_Leg.leg_phi1,chassis_move.Left_Leg.leg_phi4,&chassis_move.Left_Leg.leg_d_L,&chassis_move.Left_Leg.leg_d_phi0);
	chassis_move.Right_Leg.leg_d_phi1=-chassis_move.Joint_Right_Ahead.chassis_motor_measure->Speed;
	chassis_move.Right_Leg.leg_d_phi4=-chassis_move.Joint_Right_Back.chassis_motor_measure->Speed;
	leg_speed(chassis_move.Right_Leg.leg_d_phi1,chassis_move.Right_Leg.leg_d_phi4,chassis_move.Right_Leg.leg_phi1,chassis_move.Right_Leg.leg_phi4,&chassis_move.Right_Leg.leg_d_L,&chassis_move.Right_Leg.leg_d_phi0);
		/*更新状态空间*/
	//更新模型二阶倒立摆的一阶倾角（腿）
	chassis_move.Leg_State.left_theta=rad_format(chassis_move.Left_Leg.leg_angle-INS_data.angle_pitch);
	chassis_move.Leg_State.left_d_theta=chassis_move.Left_Leg.leg_d_phi0-INS_data.wy;
	chassis_move.Leg_State.right_theta=rad_format(chassis_move.Right_Leg.leg_angle-INS_data.angle_pitch);
	chassis_move.Leg_State.right_d_theta=((chassis_move.Right_Leg.leg_d_phi0))-INS_data.wy;
	chassis_move.Leg_State.theta=rad_format(-INS_data.angle_pitch+(chassis_move.Left_Leg.leg_angle+chassis_move.Right_Leg.leg_angle)/2);//使电机旋转角度符合模型
	chassis_move.Leg_State.d_theta=-INS_data.wy+(chassis_move.Left_Leg.leg_d_phi0+(chassis_move.Right_Leg.leg_d_phi0))/2;//INS_data.wy;
	//更新模型二阶倒立摆的二阶倾角（机体）
	chassis_move.Leg_State.phi=INS_data.angle_pitch;
	chassis_move.Leg_State.d_phi=INS_data.wy;
	//更新速度融合原始值
	chassis_speed_calc();
	//速度融合
	if(chassis_move.chassis_mode==CHASSIS_ZERO_FORCE)
	{
		chassis_move.Leg_State.kf_x=0;
		chassis_move.Leg_State.kf_dx=0;
		chassis_move.Leg_State.d_x_raw=0;
		BodyMotionEstimation.MeasuredVector[0]=0;
		BodyMotionEstimation.MeasuredVector[1]=0;
		Kalman_Filter_Update(&BodyMotionEstimation);
	}
	else
	{
		BodyMotionEstimation.MeasuredVector[0]=chassis_move.Leg_State.d_x_raw;
		BodyMotionEstimation.MeasuredVector[1]=chassis_move.Leg_State.dd_x;
		Kalman_Filter_Update(&BodyMotionEstimation);
		chassis_move.Leg_State.kf_dx=BodyMotionEstimation.FilteredValue[0];
	}
	/*控速度控位移QR参数是差不多的，但是控速度手感更好，控位移起初调试的时候好用*/
	
	//控位移，相当于PD控制
//	chassis_move.Leg_State.kf_x+=chassis_move.Leg_State.kf_dx*0.001f;
//	x_set=x_set+chassis_move.vx_set*0.001f;
//	dx_set=0;
	//控速度，相当于PI控制
	if(fabs(chassis_move.Leg_State.kf_dx)<=0.1f)
	{	
	chassis_move.Leg_State.kf_x+=chassis_move.Leg_State.kf_dx*0.001f;
	}
	else
	{
	chassis_move.Leg_State.kf_x=0;
	}
/////////////////////////最后来不及细弄功率控制的下限方案//////////////////////
	//这个是我为了防止超功率，对速度项的最大限制
	if(chassis_move.ChassisPowerOutFlag)
	{
		OutPowerWheelDx=0.4;
		OutPowerJointDx=0.6;
	}
	else
	{
		OutPowerWheelDx=0.8;
		OutPowerJointDx=1.2;
	}
	//这个是我为了防止超功率，对速度set的最大限制
	if(chassis_move.ChassisPowerOutFlag)
	{
		dx_set=limit_symmetric(chassis_move.vx_set,1.3);
		if(SuperCap.capEnergy>100&&chassis_move.vx_set==0)
		{
		chassis_move.ChassisPowerOutFlag=0;
		}
	}
	else
	{
		dx_set=chassis_move.vx_set;
	}
///////////////////////////////////////////////////////////////////////////////
	//支持力计算
	chassis_Fn_calc();
}

static void chassis_set_mode(void)
{
	chassis_behaviour_mode_set(&chassis_move);
}

static void chassis_set_contorl(void)
{
  chassis_behaviour_control_set(&chassis_move);
}

#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
/* One frame per applied decision. In the other modes log at 50 Hz and on transitions. */
static void shadow_publish(TickType_t now, const PolicyOutput *decision, const float *q,
                           const float *dq, const float *wheel, const float *integral, const float *drive)
{
    static TickType_t next;
    static uint32_t last_mode = UINT32_MAX;
#if HOLEPASS_TAKEOVER_SHADOW
    /* Keep the complete one-shot decision trace until the host retrieves it. */
    if (!decision || policy_shadow_seq >= SHADOW_SLOTS) return;
#endif
    if (!decision && last_mode == shadow_sample.mode && (int32_t)(now - next) < 0)
        return;
    next = now + POLICY_PERIOD_TICKS;
    last_mode = shadow_sample.mode;
    ShadowFrame frame = {0};
    frame.seq = policy_shadow_seq + 1U;
    frame.applied = now;
    frame.ready = chassis_timing.ready;
    frame.sample = decision ? decision->sample : shadow_sample;
    if (decision) {
        memcpy(frame.observation, decision->observation, sizeof(frame.observation));
        memcpy(frame.action, last_action, sizeof(frame.action));
        memcpy(frame.drive, drive, sizeof(frame.drive));
    }
    if (frame.ready) {
        frame.target[0] = chassis_move.Left_Leg.leg_phi4_set;
        frame.target[1] = chassis_move.Left_Leg.leg_phi1_set;
        frame.target[2] = chassis_move.Right_Leg.leg_phi4_set;
        frame.target[3] = chassis_move.Right_Leg.leg_phi1_set;
    }
    frame.motor_nm[0] = chassis_move.Joint_Left_Back.set_Tp;
    frame.motor_nm[1] = chassis_move.Joint_Left_Ahead.set_Tp;
    frame.motor_nm[2] = chassis_move.Joint_Right_Back.set_Tp;
    frame.motor_nm[3] = chassis_move.Joint_Right_Ahead.set_Tp;
    frame.current[0] = chassis_move.Wheel_Left.set_current;
    frame.current[1] = chassis_move.Wheel_Right.set_current;
    memcpy(frame.q, q, sizeof(frame.q));
    memcpy(frame.dq, dq, sizeof(frame.dq));
    memcpy(frame.wheel, wheel, sizeof(frame.wheel));
    memcpy(frame.integral, integral, sizeof(frame.integral));
    policy_shadow_frames[frame.seq & (SHADOW_SLOTS - 1U)] = frame;
    __DMB();
    policy_shadow_seq = frame.seq;
}
#endif

static void policy_set_hips(const float target[4], const float motor_nm[4])
{
    chassis_move.Left_Leg.leg_phi4_set = target[0];
    chassis_move.Left_Leg.leg_phi1_set = target[1];
    chassis_move.Right_Leg.leg_phi4_set = target[2];
    chassis_move.Right_Leg.leg_phi1_set = target[3];
    chassis_move.Joint_Left_Back.set_Tp = motor_nm[0];
    chassis_move.Joint_Left_Ahead.set_Tp = motor_nm[1];
    chassis_move.Joint_Right_Back.set_Tp = motor_nm[2];
    chassis_move.Joint_Right_Ahead.set_Tp = motor_nm[3];
}

static void policy_drive(const float *action, const float *hip_q, const float *hip_dq,
                         const float *wheel, TickType_t tick)
{
    float target[4], motor_nm[4];
    if (!hip_policy_command(action, hip_q, hip_dq, target, motor_nm))
    {
        chassis_timing.invalid_actions++;
        policy_disable();
        return;
    }
#if HOLEPASS_TAKEOVER_SHADOW
    memcpy(shadow_drive, action, sizeof(shadow_drive));
#endif
    policy_set_hips(target, motor_nm);

    chassis_move.Wheel_Left.set_current = wheel_pi_command(&wheel_pi[0], 0, action[4], wheel[0]);
    chassis_move.Wheel_Right.set_current = wheel_pi_command(&wheel_pi[1], 1, action[5], wheel[1]);
    applied_tick = tick;
    chassis_timing.ready = 1U;
}

/* Direct DR16 control, with output dispatch kept separate from the calculated setpoints. */
#if HOLEPASS_TAKEOVER_SHADOW
static void chassis_control_loop(TickType_t now, const RC_ctrl_t *sample, uint32_t age, const float imu[6])
#else
static void chassis_control_loop(void)
#endif
{
    static PolicyRc cmd = POLICY_RC_INIT;
    static float prepare[6];
    static PrepareRelease release;
    _Static_assert(configTICK_RATE_HZ == 1000 && CHASSIS_CONTROL_TIME_MS == 1, "PREPARE tick");
#if HOLEPASS_TAKEOVER_SHADOW
    /* Called only after PREPARE accepted this exact RC/IMU sample. */
    RC_ctrl_t rc = *sample;
    uint8_t valid = 1, imu_valid = 1;
#else
    RC_ctrl_t rc;
    uint32_t age;
    uint8_t valid = dr16_read(&rc, &age);
    float imu[6];
    uint8_t imu_valid = INS_read_policy_imu(imu);
    TickType_t now = xTaskGetTickCount();
#endif
    uint32_t online = 0;
    for (unsigned i = 0; i < 6; ++i)
        if (!toe_is_error(CHASSIS_MOTOR1_TOE + i)) online |= 1U << i;
    PolicyMode previous = cmd.mode;
    /* Do not enqueue a replacement for a missing first decision, or overwrite
     * that decision before completing its ramp if the worker ran late. */
    uint8_t due = !policy_enabled || (entry_phase != ENTRY_WAIT &&
        (entry_phase != ENTRY_BLEND || now - entry_tick >= ENTRY_BLEND_MS) &&
        (int32_t)(now - next_policy_tick) >= 0);
    const float hip_q[4] = {
        chassis_move.Left_Leg.leg_phi4, chassis_move.Left_Leg.leg_phi1,
        chassis_move.Right_Leg.leg_phi4, chassis_move.Right_Leg.leg_phi1
    };
    const float hip_dq[4] = {
        chassis_move.Left_Leg.leg_d_phi4, chassis_move.Left_Leg.leg_d_phi1,
        chassis_move.Right_Leg.leg_d_phi4, chassis_move.Right_Leg.leg_d_phi1
    };
    const float wheel[2] = { chassis_move.Wheel_Left.chassis_motor_measure->speed_rads,
                             chassis_move.Wheel_Right.chassis_motor_measure->speed_rads };
    uint32_t status = chassis_move.Joint_Left_Back.chassis_motor_measure->Status |
        (chassis_move.Joint_Left_Ahead.chassis_motor_measure->Status << 4) |
        (chassis_move.Joint_Right_Back.chassis_motor_measure->Status << 8) |
        (chassis_move.Joint_Right_Ahead.chassis_motor_measure->Status << 12);
    uint8_t sensors = imu_valid && online == 0x3fU && !toe_is_error(DBUS_TOE) &&
                      isfinite(wheel[0]) && isfinite(wheel[1]);
#if defined(HOLEPASS_POLICY_SHADOW)
    sensors = sensors && status == 0U;
#else
    sensors = sensors && status == 0x1111U;
#endif
#if defined(HOLEPASS_RL_LIVE)
    /* Reuse the suspended takeover test's settling criteria. Count only
     * physical MID samples. Holding UP after a rejected edge must never arm. */
    static uint16_t settled;
    uint8_t hold_prepare = 0U;
    if (previous == POLICY_PREPARE && valid && sensors && !tx_blocked && chassis_action_fresh())
    {
        uint8_t still = now - applied_tick <= 2U && policy_rc_neutral(&rc) &&
                        abs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm) <= 5 &&
                        abs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm) <= 5;
        for (unsigned i = 0; i < 4; ++i)
            if (prepare[i] != 0.0f || !(fabsf(hip_dq[i]) <= 0.2f)) still = 0U;
        hold_prepare = switch_is_up(rc.rc.s[POLICY_MODE_SW]) && (!still || settled < 250U);
        if (!still || !switch_is_mid(rc.rc.s[POLICY_MODE_SW])) settled = 0U;
        else if (settled < 250U) ++settled;
    }
    else settled = 0U;
    /* Keep the PD support and zero speed command on an early UP edge.
     * Faults bypass the hold and use the normal inhibit path below. */
    if (!hold_prepare)
#endif
        policy_rc_step(&cmd, &rc, valid, sensors && due && entry_phase != ENTRY_BLOCKED);
    chassis_move.vx_set = (float)cmd.vx_mm_s / 1000.0f;
    chassis_move.wz_set = cmd.wz;
    chassis_move.L_set = (float)cmd.height_mm * 0.001f;
    /* Only a live PREPARE -> down edge can start a controlled release. */
    uint8_t allow = valid && cmd.mode == POLICY_IDLE && switch_is_down(rc.rc.s[POLICY_MODE_SW]) &&
                    sensors && chassis_action_fresh();
    const float length[2] = { (float)chassis_move.Left_Leg.leg_L, (float)chassis_move.Right_Leg.leg_L };
    float release_target[4], release_nm[4];
    uint8_t releasing = prepare_release_step(&release, now, previous == POLICY_PREPARE,
                                             allow, prepare, length, hip_q, hip_dq,
                                             release_target, release_nm);
    if (valid && cmd.mode != POLICY_RL)
    {
        entry_phase = ENTRY_NONE;
        tx_blocked = 0U;
    }
    if (previous == POLICY_PREPARE && cmd.mode == POLICY_RL)
    {
        /* Never clear ready or the live setpoints on a valid transition. */
        entry_phase = sensors && chassis_action_fresh() ? ENTRY_WAIT : ENTRY_BLOCKED;
        entry_tick = now;
    }
    else if (previous != cmd.mode && !releasing) policy_disable();
#if !defined(HOLEPASS_POLICY_SHADOW)
    /* A cold start, a fault or a lost link cannot start/restart RL in high. */
    if (cmd.mode == POLICY_RL && (tx_blocked ||
        (!policy_enabled && entry_phase != ENTRY_WAIT)))
        entry_phase = ENTRY_BLOCKED;
#endif
    uint8_t active = releasing || (sensors && (cmd.mode == POLICY_PREPARE ||
                                (cmd.mode == POLICY_RL && entry_phase != ENTRY_BLOCKED)));
#if DEBUG || defined(HOLEPASS_POLICY_SHADOW)
    chassis_move.chassis_mode = active ? CHASSIS_DEBUG_MODE : CHASSIS_ZERO_FORCE;
#else
    chassis_move.chassis_mode = active ? CHASSIS_POLICY_CONTROL : CHASSIS_ZERO_FORCE;
#endif
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
    const float integral[2] = { wheel_pi[0].integral, wheel_pi[1].integral };
    /* Mode 4 distinguishes a down-switch release from fully unloaded IDLE. */
    shadow_sample = (ShadowSample){ now, age, releasing ? 4U : cmd.mode, online, status, imu_valid, policy_epoch,
        rc.rc.s[0], rc.rc.s[1], rc.rc.ch[RC_LEFT_Y], rc.rc.ch[RC_RIGHT_X],
        cmd.height_mm, cmd.vx_mm_s, cmd.wz };
#endif
    if (!active || releasing || cmd.mode == POLICY_PREPARE)
    {
        if (!active)
        {
            if (!imu_valid && cmd.mode == POLICY_RL) chassis_timing.invalid_observations++;
            policy_disable();
            cmd.vx_mm_s = 0;
            chassis_move.vx_set = chassis_move.wz_set = 0.0f;
        }
        else if (releasing)
        {
            memset(wheel_pi, 0, sizeof(wheel_pi));
            chassis_move.Wheel_Left.set_current = chassis_move.Wheel_Right.set_current = 0;
            policy_set_hips(release_target, release_nm);
            applied_tick = now;
            chassis_timing.ready = 1U;
        }
        else
        {
            prepare_move_step(prepare, hip_q, !chassis_timing.ready);
            policy_drive(prepare, hip_q, hip_dq, wheel, now);
        }
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
        shadow_publish(now, NULL, hip_q, hip_dq, wheel, integral, NULL);
#endif
        return;
    }

    policy_enabled = 1U;
    const PolicyOutput *latest = &policy_output[published_index];
    __DMB();
    uint8_t waiting = entry_phase == ENTRY_WAIT;
    uint8_t fresh = latest->epoch == policy_epoch && now - latest->tick < POLICY_TIMEOUT_TICKS &&
                    (!waiting || latest->tick == entry_tick);
    if (rejected_epoch == policy_epoch)
    {
        policy_disable();
        return;
    }
    if ((waiting && now - entry_tick >= POLICY_PERIOD_TICKS) ||
        (!waiting && chassis_timing.ready && !fresh))
    {
        chassis_timing.timeouts++;
        policy_disable();
        return;
    }
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
    uint8_t new_decision = waiting || !chassis_timing.ready || latest->tick != applied_tick;
#endif
    if (fresh)
    {
        memcpy(last_action, latest->action, sizeof(last_action));
        if (waiting)
        {
            entry_tick = now;
            entry_phase = ENTRY_BLEND;
        }
    }
    if (due)
    {
        float *observation = policy_input.observation;
        next_policy_tick = now + POLICY_PERIOD_TICKS;
        g_policy_observation.command_vx = chassis_move.vx_set;
        g_policy_observation.command_vy = 0.0f;
        g_policy_observation.command_wz = chassis_move.wz_set;
        g_policy_observation.command_leg_length = (float)cmd.height_mm * 0.005f;
        for (unsigned i = 0; i < 3; ++i)
        {
            g_policy_observation.body_angular_velocity[i] = imu[i];
            g_policy_observation.projected_gravity[i] = imu[3U + i];
        }
        for (unsigned i = 0; i < 4; ++i)
        {
            g_policy_observation.leg_position[i] = hip_q[i];
            g_policy_observation.motor_velocity[i] = 0.1f * hip_dq[i];
        }
        policy_update_wheel_observation();
        for (uint8_t i = 0U; i < 6U; ++i)
        {
            g_policy_observation.previous_action[i] = last_action[i];
        }
        g_policy_observation.gait_phase[0] = 1.0f;
        g_policy_observation.gait_phase[1] = 0.0f;
        g_policy_observation.gait_phase[2] = 0.0f;
        g_policy_observation.gait_phase[3] = 0.0f;
        g_policy_observation.gait_phase[4] = 0.0f;
        g_policy_observation.body_height_command = 0.0f; /* obs[33]: jump target, normal mode */
        g_policy_observation.reserved = 0.0f;
        policy_observation_pack(&g_policy_observation, observation);
        for (uint8_t i = 0U; i < POLICY_OBSERVATION_COUNT; ++i)

        {
            if (!isfinite(observation[i]))
            {
                chassis_timing.invalid_observations++;
                policy_disable();
                return;
            }
            observation[i] = limit_symmetric(observation[i], 100.0f);
        }
        /* The worker runs below this task and snapshots under a critical section. */
        policy_input.tick = now;
        policy_input.epoch = policy_epoch;
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
        policy_input.sample = shadow_sample;
#endif
        xTaskNotifyGive(policy_handle);
    }
    if (!fresh)
    {
        /* Hold the last target, not a frozen torque. PREPARE keeps zero wheel
         * speed and resets both wheel integrators on each 1 kHz update. */
        if (waiting) policy_drive(prepare, hip_q, hip_dq, wheel, now);
        else chassis_stay_ZERO_FORCE();
        return;
    }

    float blended[6];
    const float *drive = last_action;
    if (entry_phase == ENTRY_BLEND)
    {
        TickType_t elapsed = now - entry_tick;
        if (elapsed >= ENTRY_BLEND_MS)
            entry_phase = ENTRY_NONE;
        else
        {
            float w = release_curve((float)elapsed / ENTRY_BLEND_MS);
            for (unsigned i = 0; i < 6; ++i)
                blended[i] = prepare[i] + w * (last_action[i] - prepare[i]);
            drive = blended;
        }
    }
    policy_drive(drive, hip_q, hip_dq, wheel, latest->tick);
#if defined(HOLEPASS_POLICY_SHADOW) || HOLEPASS_TAKEOVER_SHADOW
    if (new_decision && chassis_timing.ready)
        shadow_publish(now, latest, hip_q, hip_dq, wheel, integral, drive);
#endif
}

#if HOLEPASS_TAKEOVER_SHADOW
/* The only writable destination provided by prepare_test_run is its log field.
 * No pointer to the physical command buffer or its PD/retreat state is shared. */
void takeover_observe(TakeoverTrace *out, uint32_t tick, const RC_ctrl_t *rc, uint32_t age,
                      const float imu[6], const HipSysId *fb, const int16_t rpm[2])
{
    static motor_measure_t wheels[2];
    static Joint_Motor_t hips[4];
    for (unsigned i=0; i<2; ++i)
        wheels[i].speed_rads = rpm[i] * (3.14159265f / 30.0f / WHEEL_RATIO);
    for (unsigned i=0; i<4; ++i) hips[i].Status = fb->motor_status[i];
    chassis_move.Wheel_Left.chassis_motor_measure = &wheels[0];
    chassis_move.Wheel_Right.chassis_motor_measure = &wheels[1];
    chassis_move.Joint_Left_Back.chassis_motor_measure = &hips[0];
    chassis_move.Joint_Left_Ahead.chassis_motor_measure = &hips[1];
    chassis_move.Joint_Right_Back.chassis_motor_measure = &hips[2];
    chassis_move.Joint_Right_Ahead.chassis_motor_measure = &hips[3];
    chassis_move.Left_Leg.leg_phi4 = fb->joint_angle[0];
    chassis_move.Left_Leg.leg_phi1 = fb->joint_angle[1];
    chassis_move.Right_Leg.leg_phi4 = fb->joint_angle[2];
    chassis_move.Right_Leg.leg_phi1 = fb->joint_angle[3];
    chassis_move.Left_Leg.leg_d_phi4 = fb->joint_velocity[0];
    chassis_move.Left_Leg.leg_d_phi1 = fb->joint_velocity[1];
    chassis_move.Right_Leg.leg_d_phi4 = fb->joint_velocity[2];
    chassis_move.Right_Leg.leg_d_phi1 = fb->joint_velocity[3];
    chassis_move.Left_Leg.leg_L = fb->leg_length[0];
    chassis_move.Right_Leg.leg_L = fb->leg_length[1];
    memset(shadow_drive, 0, sizeof(shadow_drive));
    chassis_control_loop(tick, rc, age, imu);
    out->state = entry_phase | (chassis_action_fresh() << 8) | (policy_enabled << 9);
    out->decision = policy_shadow_seq;
    out->applied = applied_tick;
    memcpy(out->drive, shadow_drive, sizeof(out->drive));
    const float nm[4] = {chassis_move.Joint_Left_Back.set_Tp, chassis_move.Joint_Left_Ahead.set_Tp,
                         chassis_move.Joint_Right_Back.set_Tp, chassis_move.Joint_Right_Ahead.set_Tp};
    for (unsigned i=0; i<4; ++i) out->nm_centi[i] = (int16_t)roundf(nm[i]*100.f);
    out->counts[0] = chassis_move.Wheel_Left.set_current;
    out->counts[1] = chassis_move.Wheel_Right.set_current;
}

void takeover_cancel(void)
{
    policy_disable();
}
#endif

static void chassis_speed_calc(void)
{
	static float left_wheel_w,right_wheel_w;
	static float left_body_dx,right_body_dx;
	//最后要的dx是平动的速度，不能直接用编码器值，具体为何解算看论文
		left_wheel_w=chassis_move.Wheel_Left.chassis_motor_measure->speed_rads+INS_data.wy-chassis_move.Left_Leg.leg_d_phi0;//沿y轴正方向，四指方向为减小的方向
		right_wheel_w=-chassis_move.Wheel_Right.chassis_motor_measure->speed_rads+INS_data.wy-chassis_move.Right_Leg.leg_d_phi0;//沿y轴正方向，四指方向为减小的方向
		chassis_move.Leg_State.wheel_dx=(-left_wheel_w-right_wheel_w)*WheelRadius;
		chassis_move.Leg_State.wheel_dx_Gap=(left_wheel_w-right_wheel_w)*WheelRadius;
		left_body_dx=-left_wheel_w*WheelRadius+chassis_move.Left_Leg.leg_L*chassis_move.Leg_State.d_theta*arm_cos_f32(chassis_move.Leg_State.left_theta)+chassis_move.Left_Leg.leg_d_L*arm_sin_f32(chassis_move.Leg_State.left_theta);
		right_body_dx=-right_wheel_w*WheelRadius+chassis_move.Right_Leg.leg_L*chassis_move.Leg_State.d_theta*arm_cos_f32(chassis_move.Leg_State.right_theta)+chassis_move.Right_Leg.leg_d_L*arm_sin_f32(chassis_move.Leg_State.right_theta);
		chassis_move.Leg_State.d_x_raw=(right_body_dx+left_body_dx)/2;
	chassis_move.Leg_State.dd_x=INS_data.ax;
}

static void chassis_Fn_calc(void)
{
	//离地检测的支持力计算，具体看玺佬论文
	chassis_move.Right_Leg.leg_dd_L=0.19f*((chassis_move.Right_Leg.leg_d_L-chassis_move.Right_Leg.leg_d_L_last)/0.001f)+0.81f*chassis_move.Right_Leg.leg_dd_L;
	chassis_move.Left_Leg.leg_dd_L=0.19f*((chassis_move.Left_Leg.leg_d_L-chassis_move.Left_Leg.leg_d_L_last)/0.001f)+0.81f*chassis_move.Left_Leg.leg_dd_L;
	chassis_move.Leg_State.right_dd_theta=0.19f*((chassis_move.Leg_State.d_theta - chassis_move.Leg_State.right_d_theta_last)/0.001f)+0.81f*chassis_move.Leg_State.right_dd_theta;
	chassis_move.Leg_State.left_dd_theta=0.19f*((chassis_move.Leg_State.d_theta - chassis_move.Leg_State.left_d_theta_last)/0.001f)+0.81f*chassis_move.Leg_State.left_dd_theta;

	float P_R,P_L;
	P_R=-chassis_move.Right_Leg.F*arm_cos_f32(chassis_move.Leg_State.right_theta)+chassis_move.Right_Leg.Tp*arm_sin_f32(chassis_move.Leg_State.right_theta)/chassis_move.Right_Leg.leg_L;
	chassis_move.Right_Leg.Fn=P_R+1.54f*9.76f+1.54f*
	(
	INS_data.az-
	chassis_move.Right_Leg.leg_dd_L*arm_cos_f32(chassis_move.Leg_State.right_theta)+
	2*chassis_move.Right_Leg.leg_d_L*chassis_move.Leg_State.right_d_theta*arm_sin_f32(chassis_move.Leg_State.right_theta)+
	chassis_move.Right_Leg.leg_L*chassis_move.Leg_State.right_dd_theta*arm_sin_f32(chassis_move.Leg_State.right_theta)+
	chassis_move.Right_Leg.leg_L*chassis_move.Leg_State.right_d_theta*chassis_move.Leg_State.right_d_theta*arm_cos_f32(chassis_move.Leg_State.right_theta)
	);//注意：这里的Fn是地面对轮子的支持力，所以不应该加上气弹簧的竖值分量。但是可能是我忽略气弹簧带来的Tp，所以Fn算的较小（30、0），所以FnMax变成了-20
	
	P_L=-chassis_move.Left_Leg.F*arm_cos_f32(chassis_move.Leg_State.left_theta)+chassis_move.Left_Leg.Tp*arm_sin_f32(chassis_move.Leg_State.left_theta)/chassis_move.Left_Leg.leg_L;
	chassis_move.Left_Leg.Fn=P_L+1.54f*9.76f+1.54f*
	(
	INS_data.az-
	chassis_move.Left_Leg.leg_dd_L*arm_cos_f32(chassis_move.Leg_State.left_theta)+
	2*chassis_move.Left_Leg.leg_d_L*chassis_move.Leg_State.left_d_theta*arm_sin_f32(chassis_move.Leg_State.left_theta)+
	chassis_move.Left_Leg.leg_L*chassis_move.Leg_State.left_dd_theta*arm_sin_f32(chassis_move.Leg_State.left_theta)+
	chassis_move.Left_Leg.leg_L*chassis_move.Leg_State.left_d_theta*chassis_move.Leg_State.left_d_theta*arm_cos_f32(chassis_move.Leg_State.left_theta)
	);
	
	chassis_move.Right_Leg.leg_d_L_last=chassis_move.Right_Leg.leg_d_L;
	chassis_move.Leg_State.right_d_theta_last=chassis_move.Leg_State.d_theta;
	chassis_move.Left_Leg.leg_d_L_last=chassis_move.Left_Leg.leg_d_L;
	chassis_move.Leg_State.left_d_theta_last=chassis_move.Leg_State.d_theta;
}

static void chassis_stay_STANDING(void)
{
	 //不同的腿长情况给不同的补充，实现一个比较好的原地站立效果
		if(TwoBoardControlGimbal.legL_mode==3)
		{
		pitchToBadyBalance=0.13;
		}
		else if(TwoBoardControlGimbal.legL_mode==1)
		{
		pitchToBadyBalance=0.17;
		}
		else
		{
		pitchToBadyBalance=0.20;
		}
		
		chassis_move.Wheel_Left.Tp=	
		(0
		+chassis_move.Left_Leg.K[0]*(chassis_move.Leg_State.theta-pitchToBadyBalance)		
		+chassis_move.Left_Leg.K[2]*chassis_move.Leg_State.d_theta		
		-chassis_move.Left_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
		-chassis_move.Left_Leg.K[6]*limit_symmetric((dx_set-chassis_move.Leg_State.kf_dx),OutPowerWheelDx)				
		+chassis_move.Left_Leg.K[8]*(chassis_move.Leg_State.phi)		
		+chassis_move.Left_Leg.K[10]*(chassis_move.Leg_State.d_phi)
		);
		chassis_move.Wheel_Right.Tp=	
		-(0
		+chassis_move.Right_Leg.K[0]*(chassis_move.Leg_State.theta-pitchToBadyBalance)			
		+chassis_move.Right_Leg.K[2]*chassis_move.Leg_State.d_theta	
		-chassis_move.Right_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
		-chassis_move.Right_Leg.K[6]*limit_symmetric((dx_set-chassis_move.Leg_State.kf_dx),OutPowerWheelDx)					
		+chassis_move.Right_Leg.K[8]*(chassis_move.Leg_State.phi)		
		+chassis_move.Right_Leg.K[10]*(chassis_move.Leg_State.d_phi)			
		);
		chassis_move.Left_Leg.Tp=
		-(0
		+chassis_move.Left_Leg.K[1]*(chassis_move.Leg_State.theta-pitchToBadyBalance)	
		+chassis_move.Left_Leg.K[3]*chassis_move.Leg_State.d_theta
		-chassis_move.Left_Leg.K[5]*(x_set-chassis_move.Leg_State.kf_x)	
		-chassis_move.Left_Leg.K[7]*limit_symmetric((dx_set-chassis_move.Leg_State.kf_dx),OutPowerJointDx)				
		+chassis_move.Left_Leg.K[9]*(chassis_move.Leg_State.phi)	
		+chassis_move.Left_Leg.K[11]*chassis_move.Leg_State.d_phi		
		);
		chassis_move.Right_Leg.Tp=
		-(0
		+chassis_move.Right_Leg.K[1]*(chassis_move.Leg_State.theta-pitchToBadyBalance)		
		+chassis_move.Right_Leg.K[3]*chassis_move.Leg_State.d_theta	
		-chassis_move.Right_Leg.K[5]*(x_set-chassis_move.Leg_State.kf_x)	
		-chassis_move.Right_Leg.K[7]*limit_symmetric((dx_set-chassis_move.Leg_State.kf_dx),OutPowerJointDx)				
		+chassis_move.Right_Leg.K[9]*(chassis_move.Leg_State.phi)	
		+chassis_move.Right_Leg.K[11]*chassis_move.Leg_State.d_phi			
		);
		
		//对于刚加速时转弯，可能会倾斜并且触地，本质是转弯的扭矩影响平衡了，所以自己这里有个限幅
		if(fabs((chassis_move.Right_Leg.leg_angle+chassis_move.Left_Leg.leg_angle)/2)>=0.45f)
		{
			chassis_move.Yaw_turn=limit_symmetric(chassis_move.Yaw_turn,fabs(chassis_move.Right_Leg.Tp)/2);
		}
		
					if(chassis_move.chassis_jump_stage==CONTRACTING_LEGS||chassis_move.chassis_jump_stage==EXTENDING_LEGS)
					{
					chassis_move.Wheel_Left.Tp=	
					(0
					+chassis_move.Left_Leg.K[0]*(chassis_move.Leg_State.theta-0.25)//在跳跃离地前给个神秘的偏置有利于身体在空中平衡，本质应该是离地前轮子旋转打滑了		
					+chassis_move.Left_Leg.K[2]*chassis_move.Leg_State.d_theta		
					+chassis_move.Left_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
					+chassis_move.Left_Leg.K[6]*(dx_set-chassis_move.Leg_State.kf_dx)		
					+chassis_move.Left_Leg.K[8]*(chassis_move.Leg_State.phi)		
					+chassis_move.Left_Leg.K[10]*(chassis_move.Leg_State.d_phi)	
					);
					chassis_move.Wheel_Right.Tp=	
					-(0
					+chassis_move.Right_Leg.K[0]*(chassis_move.Leg_State.theta-0.25)			
					+chassis_move.Right_Leg.K[2]*chassis_move.Leg_State.d_theta		
					+chassis_move.Right_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
					+chassis_move.Right_Leg.K[6]*(dx_set-chassis_move.Leg_State.kf_dx)		
					+chassis_move.Right_Leg.K[8]*(chassis_move.Leg_State.phi)		
					+chassis_move.Right_Leg.K[10]*(chassis_move.Leg_State.d_phi)	
					);
					}
		chassis_move.Wheel_Left.Tp=limit_symmetric(chassis_move.Wheel_Left.Tp,Maxout_3508);
		chassis_move.Wheel_Right.Tp=limit_symmetric(chassis_move.Wheel_Right.Tp,Maxout_3508);
		
		chassis_move.Wheel_Left.set_current=wheel_current_command(limit_symmetric((chassis_move.Wheel_Left.Tp-chassis_move.Yaw_turn/2),Maxout_3508));
		chassis_move.Wheel_Right.set_current=wheel_current_command(limit_symmetric((chassis_move.Wheel_Right.Tp-chassis_move.Yaw_turn/2),Maxout_3508));

		//在这里加功率限制的函数，超级丑陋的功率控制，参考了港科轮腿功率控制和狼牙23功率控制////////////////////////////////////////////////////////////////////////////			
				Chassis_Power_Control();
				
		chassis_move.Left_Leg.Fn_flag=0;
		chassis_move.Right_Leg.Fn_flag=0;
		//防劈叉PID计算
		chassis_move.Coordinate_Tp=chassis_move.Coordinate_Tp_P*(chassis_move.Left_Leg.leg_phi0-chassis_move.Right_Leg.leg_phi0)+chassis_move.Coordinate_Tp_D*(chassis_move.Left_Leg.leg_d_phi0-chassis_move.Right_Leg.leg_d_phi0);
		
		//参考alan哥的话的KNN离地检测，但是自己采集的数据好像不太好，只有竖值抱着的时候腿和轮子才是松的，但是仍然可以下台阶和飞坡
		//原本采用离心力监测方案，可是在带气弹簧后容易误判导致抖动。（也是自己笨，气弹簧的补充本来不应该算入支持力里的）
	float raw_state[10] = {
			chassis_move.Leg_State.theta,    
			chassis_move.Leg_State.d_theta,   
			chassis_move.Leg_State.kf_x,      
			chassis_move.Leg_State.kf_dx,    
			chassis_move.Leg_State.phi,      
			chassis_move.Leg_State.d_phi,     
			chassis_move.Left_Leg.F,         
			chassis_move.Right_Leg.F,         
			chassis_move.Right_Leg.Tp,        
			chassis_move.Left_Leg.Tp          
	};

    confidence = knn_predict(raw_state);

    if (confidence >= THRESHOLD) {
        // 判断为离地
        liftoff_detected = 1;
    } else {
        liftoff_detected = 0;
    }
					
			//跳跃时同时进入离地检测
			if(liftoff_detected||(chassis_move.JumpFlyFlag==1&&chassis_move.Right_Leg.Fn_flag==1))
			{
				chassis_move.Left_Leg.Fn_flag=1;
				chassis_move.Left_Leg.Tp=
				-(0
				+chassis_move.Left_Leg.K[1]*(chassis_move.Leg_State.left_theta)
				+chassis_move.Left_Leg.K[3]*chassis_move.Leg_State.left_d_theta			
				);
				chassis_move.Wheel_Left.set_current=0;
				chassis_move.Coordinate_Tp=0;
				
						if(chassis_move.JumpFlyFlag==1)
						{
							chassis_move.Left_Leg.Tp=
							-(0
							+chassis_move.Left_Leg.K[1]*(chassis_move.Leg_State.theta)	
							+chassis_move.Left_Leg.K[3]*chassis_move.Leg_State.d_theta	
							);
						}
				
			}
			if(liftoff_detected||(chassis_move.JumpFlyFlag==1&&chassis_move.Left_Leg.Fn_flag==1))
			{
				chassis_move.Right_Leg.Fn_flag=1;
				chassis_move.Right_Leg.Tp=
				-(0
				+chassis_move.Right_Leg.K[1]*(chassis_move.Leg_State.right_theta)		
				+chassis_move.Right_Leg.K[3]*chassis_move.Leg_State.right_d_theta
				);
				chassis_move.Wheel_Right.set_current=0;
				chassis_move.Coordinate_Tp=0;
				
						if(chassis_move.JumpFlyFlag==1)
						{
							chassis_move.Right_Leg.Tp=
							-(0
							+chassis_move.Right_Leg.K[1]*(chassis_move.Leg_State.right_theta)		
							+chassis_move.Right_Leg.K[3]*chassis_move.Leg_State.right_d_theta
							);
						}
			}

		//计算平衡腿部力矩-
		chassis_move.Left_Leg.Tp=chassis_move.Left_Leg.Tp-chassis_move.Coordinate_Tp;//-LeftSpringForceForTp;
		chassis_move.Right_Leg.Tp=chassis_move.Right_Leg.Tp+chassis_move.Coordinate_Tp;//-RightSpringForceForTp;
			
		/*正方向看关节电机，逆时针为负*/
		//关节所需力矩解算到各个关节电机
		leg_force(chassis_move.Left_Leg.F,chassis_move.Left_Leg.Tp,chassis_move.Left_Leg.leg_phi1,chassis_move.Left_Leg.leg_phi4,chassis_move.Left_Leg.T);//chassis_move.Left_Leg.Tp
		chassis_move.Joint_Left_Back.set_Tp=chassis_move.Left_Leg.T[0];//+
		chassis_move.Joint_Left_Ahead.set_Tp=chassis_move.Left_Leg.T[1];//-
			
		leg_force(chassis_move.Right_Leg.F,chassis_move.Right_Leg.Tp,chassis_move.Right_Leg.leg_phi1,chassis_move.Right_Leg.leg_phi4,chassis_move.Right_Leg.T);//chassis_move.Right_Leg.Tp
		chassis_move.Joint_Right_Back.set_Tp=-chassis_move.Right_Leg.T[0];//-
		chassis_move.Joint_Right_Ahead.set_Tp=-chassis_move.Right_Leg.T[1];//+
}

static void chassis_stay_PID_CONTROL_LEG_AND_WHEEL(void)
{
		//底盘phi范围太小，倒地启动时加入x、dx会发散，也为之后加入腿部启动做准备
		chassis_move.Wheel_Left.Tp=	
		(0
//		+chassis_move.Left_Leg.K[0]*(chassis_move.Leg_State.theta)			
//		+chassis_move.Left_Leg.K[2]*(chassis_move.Leg_State.d_theta)
		-chassis_move.Right_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)		
		-chassis_move.Right_Leg.K[6]*(dx_set-chassis_move.Leg_State.kf_dx)//limit_symmetric((dx_set-chassis_move.Leg_State.kf_dx),0.2)			
		+chassis_move.Left_Leg.K[8]*(chassis_move.Leg_State.phi)		
		+chassis_move.Left_Leg.K[10]*(chassis_move.Leg_State.d_phi)
		)
		;
		//扭矩赋值
		chassis_move.Wheel_Left.Tp=limit_symmetric(chassis_move.Wheel_Left.Tp,Maxout_3508);
		chassis_move.Wheel_Right.Tp=-chassis_move.Wheel_Left.Tp;
		chassis_move.Wheel_Left.set_current=wheel_current_command((chassis_move.Wheel_Left.Tp-chassis_move.Yaw_turn/2));
		chassis_move.Wheel_Right.set_current=wheel_current_command((chassis_move.Wheel_Right.Tp-chassis_move.Yaw_turn/2));
		
			chassis_move.Left_Leg.leg_L_set=CHASSIS_LEG_MIN;
			chassis_move.Right_Leg.leg_L_set=CHASSIS_LEG_MIN;
			chassis_move.L_set=CHASSIS_LEG_MIN;
			chassis_move.Left_Leg.leg_phi0_set=LEG_DOWN_RAD;
			chassis_move.Right_Leg.leg_phi0_set=LEG_DOWN_RAD;
			//逆解腿部，用于起立
			LegToJoint(chassis_move.Right_Leg.leg_L_set,chassis_move.Right_Leg.leg_phi0_set,&chassis_move.Right_Leg.leg_phi1_set,&chassis_move.Right_Leg.leg_phi4_set);
			gimbal_PID_calc(&chassis_move.Joint_Right_Back.JointAngle,chassis_move.Right_Leg.leg_phi4,chassis_move.Right_Leg.leg_phi4_set);
			PID_calc(&chassis_move.Joint_Right_Back.JointSpeed,chassis_move.Right_Leg.leg_d_phi4,chassis_move.Joint_Right_Back.JointAngle.out);
			chassis_move.Joint_Right_Back.set_Tp=-chassis_move.Joint_Right_Back.JointSpeed.out;
			
			gimbal_PID_calc(&chassis_move.Joint_Right_Ahead.JointAngle,chassis_move.Right_Leg.leg_phi1,chassis_move.Right_Leg.leg_phi1_set);
			PID_calc(&chassis_move.Joint_Right_Ahead.JointSpeed,chassis_move.Right_Leg.leg_d_phi1,chassis_move.Joint_Right_Ahead.JointAngle.out);
			chassis_move.Joint_Right_Ahead.set_Tp=-chassis_move.Joint_Right_Ahead.JointSpeed.out;

			LegToJoint(chassis_move.Left_Leg.leg_L_set,chassis_move.Left_Leg.leg_phi0_set,&chassis_move.Left_Leg.leg_phi1_set,&chassis_move.Left_Leg.leg_phi4_set);
			gimbal_PID_calc(&chassis_move.Joint_Left_Back.JointAngle,chassis_move.Left_Leg.leg_phi4,chassis_move.Left_Leg.leg_phi4_set);
			PID_calc(&chassis_move.Joint_Left_Back.JointSpeed,chassis_move.Joint_Left_Back.chassis_motor_measure->Speed,chassis_move.Joint_Left_Back.JointAngle.out);
			chassis_move.Joint_Left_Back.set_Tp=chassis_move.Joint_Left_Back.JointSpeed.out;
			
			gimbal_PID_calc(&chassis_move.Joint_Left_Ahead.JointAngle,chassis_move.Left_Leg.leg_phi1,chassis_move.Left_Leg.leg_phi1_set);
			PID_calc(&chassis_move.Joint_Left_Ahead.JointSpeed,chassis_move.Joint_Left_Ahead.chassis_motor_measure->Speed,chassis_move.Joint_Left_Ahead.JointAngle.out);
			chassis_move.Joint_Left_Ahead.set_Tp=chassis_move.Joint_Left_Ahead.JointSpeed.out;

}

static void chassis_stay_FAILING(void)
{
		chassis_move.Wheel_Left.set_current=0;
		chassis_move.Wheel_Right.set_current=0;
		//逆解腿部，用于起立
		LegToJoint(chassis_move.Right_Leg.leg_L_set,chassis_move.Right_Leg.leg_phi0_set,&chassis_move.Right_Leg.leg_phi1_set,&chassis_move.Right_Leg.leg_phi4_set);
	
		gimbal_PID_calc(&chassis_move.Joint_Right_Back.JointAngle,chassis_move.Right_Leg.leg_phi4,chassis_move.Right_Leg.leg_phi4_set);
		PID_calc(&chassis_move.Joint_Right_Back.JointSpeed,chassis_move.Right_Leg.leg_d_phi4,chassis_move.Joint_Right_Back.JointAngle.out);
		chassis_move.Joint_Right_Back.set_Tp=-chassis_move.Joint_Right_Back.JointSpeed.out;
		gimbal_PID_calc(&chassis_move.Joint_Right_Ahead.JointAngle,chassis_move.Right_Leg.leg_phi1,chassis_move.Right_Leg.leg_phi1_set);
		PID_calc(&chassis_move.Joint_Right_Ahead.JointSpeed,chassis_move.Right_Leg.leg_d_phi1,chassis_move.Joint_Right_Ahead.JointAngle.out);
		chassis_move.Joint_Right_Ahead.set_Tp=-chassis_move.Joint_Right_Ahead.JointSpeed.out;

		LegToJoint(chassis_move.Left_Leg.leg_L_set,chassis_move.Left_Leg.leg_phi0_set,&chassis_move.Left_Leg.leg_phi1_set,&chassis_move.Left_Leg.leg_phi4_set);
	
		gimbal_PID_calc(&chassis_move.Joint_Left_Back.JointAngle,chassis_move.Left_Leg.leg_phi4,chassis_move.Left_Leg.leg_phi4_set);
		PID_calc(&chassis_move.Joint_Left_Back.JointSpeed,chassis_move.Joint_Left_Back.chassis_motor_measure->Speed,chassis_move.Joint_Left_Back.JointAngle.out);
		chassis_move.Joint_Left_Back.set_Tp=chassis_move.Joint_Left_Back.JointSpeed.out;
		gimbal_PID_calc(&chassis_move.Joint_Left_Ahead.JointAngle,chassis_move.Left_Leg.leg_phi1,chassis_move.Left_Leg.leg_phi1_set);
		PID_calc(&chassis_move.Joint_Left_Ahead.JointSpeed,chassis_move.Joint_Left_Ahead.chassis_motor_measure->Speed,chassis_move.Joint_Left_Ahead.JointAngle.out);
		chassis_move.Joint_Left_Ahead.set_Tp=chassis_move.Joint_Left_Ahead.JointSpeed.out;
}

static void chassis_stay_ZERO_FORCE(void)
{
        memset(wheel_pi, 0, sizeof(wheel_pi));
		chassis_move.Wheel_Left.set_current=0;
		chassis_move.Wheel_Right.set_current=0;
		chassis_move.Joint_Right_Back.set_Tp=0;
		chassis_move.Joint_Right_Ahead.set_Tp=0;
		chassis_move.Joint_Left_Back.set_Tp=0;
		chassis_move.Joint_Left_Ahead.set_Tp=0;
}

static void chassis_jump_set(void)
{
	//用elseif的状态机
	if(chassis_move.chassis_jump_stage==SQUAT_DOWN)//收腿
	{
		chassis_move.JumpFlyFlag=0;
		PID_init(&chassis_move.Right_Leg.L_PID,3000,0,200,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
		PID_init(&chassis_move.Left_Leg.L_PID,3000,0,200,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
		chassis_move.L_set=0.15f;
		chassis_move.Left_Leg.leg_L_set=0.15f;
		chassis_move.Right_Leg.leg_L_set=0.15f;
		chassis_move.JumpF=-200.0f;
		chassis_move.chassis_jump_stage=EXTENDING_LEGS;
	}
	//伸腿
	else if(chassis_move.chassis_jump_stage==EXTENDING_LEGS&&(chassis_move.Left_Leg.leg_L<=0.16f)&&(chassis_move.Right_Leg.leg_L<=0.16f))//&&(fabs(chassis_move.Leg_State.theta)<0.1f))
	{
		chassis_move.JumpFlyFlag=1;
		chassis_move.L_set=0.4f;
		chassis_move.Left_Leg.leg_L_set=0.4f;
		chassis_move.Right_Leg.leg_L_set=0.4f;
		chassis_move.JumpF=0.0f;//200.0f;
		chassis_move.chassis_jump_stage=CONTRACTING_LEGS;
	}
	//空中收腿
	else if(chassis_move.chassis_jump_stage==CONTRACTING_LEGS&&(chassis_move.Left_Leg.leg_L>=0.30f)&&(chassis_move.Right_Leg.leg_L>=0.30f))//&&(fabs(chassis_move.Leg_State.theta)<0.1f))
	{
		chassis_move.JumpFlyFlag=1;
		chassis_move.L_set=0.15f;
		chassis_move.Left_Leg.leg_L_set=0.1f;
		chassis_move.Right_Leg.leg_L_set=0.1f;
		chassis_move.JumpF=-200.0f;//0
		chassis_move.chassis_jump_stage=SOFT_LANDING;
	}
	//为落地准备伸腿
	else if(chassis_move.chassis_jump_stage==SOFT_LANDING&&(chassis_move.Left_Leg.leg_L<=0.18f)&&(chassis_move.Right_Leg.leg_L<=0.18f))
	{
		chassis_move.JumpFlyTime++;
		chassis_move.JumpFlyFlag=1;
		chassis_move.L_set=0.24f;
		chassis_move.Left_Leg.leg_L_set=0.18f;
		chassis_move.Right_Leg.leg_L_set=0.18f;
		chassis_move.JumpF=-200.0f;//0
		if(chassis_move.JumpFlyTime>=220)
		{
		chassis_move.chassis_jump_stage=RETURN_TO_READY;
		}
	}
	//为落地准备收腿
	else if(chassis_move.chassis_jump_stage==RETURN_TO_READY)//&&(chassis_move.Left_Leg.leg_L>=0.24f)&&(chassis_move.Right_Leg.leg_L>=0.24f))//&&(chassis_move.Left_Leg.Fn>FnMax)&&(chassis_move.Right_Leg.Fn>FnMax)
	{
		chassis_move.JumpFlyTime=0;
		chassis_move.JumpFlyFlag=1;
		chassis_move.L_set=0.24f;
		chassis_move.Left_Leg.leg_L_set=0.18f;
		chassis_move.Right_Leg.leg_L_set=0.18f;
		chassis_move.JumpF=60.0f;
		chassis_move.chassis_jump_stage=READY_TO_JUMP;
	}
	//为下次跳跃做准备，防止继续联调
	else if(chassis_move.chassis_jump_stage==READY_TO_JUMP)
	{
		chassis_move.JumpFlyFlag=0;
		chassis_move.L_set=0.24f;
		chassis_move.Left_Leg.leg_L_set=0.18f;
		chassis_move.Right_Leg.leg_L_set=0.18f;
		chassis_move.JumpF=60.0f;
	}
	
}

static void chassis_get_F(void)
{
	//跳的时候有新的F和腿长PID不一样，所以有个选择
	if(chassis_move.JumpFlag==1)
	{
		chassis_jump_set();
	}
	else
	{
		chassis_move.JumpFlyFlag=0;
		chassis_move.JumpF=0;
		chassis_move.chassis_jump_stage=SQUAT_DOWN;
		if(chassis_move.Right_Leg.L_PID.Ki!=JOINT_CURRENT_KI)
		{
		PID_init(&chassis_move.Right_Leg.L_PID,JOINT_CURRENT_KP,JOINT_CURRENT_KI,JOINT_CURRENT_KD,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
		PID_init(&chassis_move.Left_Leg.L_PID,JOINT_CURRENT_KP,JOINT_CURRENT_KI,JOINT_CURRENT_KD,JOINT_CURRENT_I_BAND,JOINT_CURRENT_DT,JOINT_CURRENT_MAX_OUT,JOINT_CURRENT_MAX_IOUT);
		}
	}
	/*设定腿的F，包括跳跃力，roll轴补偿力，前馈力，设定L的PID力*/
	
				//roll轴补偿力计算，简单直接套了一个PD	
				stab_roll_F=(chassis_move.roll_set-INS_data.angle_roll)*StabRollForceKP-INS_data.wx*StabRollForceKD;
				//roll轴补偿力限幅
				if(stab_roll_F>StabRollForceMAX) 
				{
				stab_roll_F=StabRollForceMAX;
				}
				else if(stab_roll_F<-StabRollForceMAX) 
				{
				stab_roll_F=-StabRollForceMAX;
				}
				
		Forward_F_Right=ForwardForceRight;
		Forward_F_Left=ForwardForceRight;
	
							//无力时清零防止影响下次控制
							if(chassis_move.chassis_mode==CHASSIS_ZERO_FORCE)
							{
							stab_roll_F=0;
							Forward_F_Right=0;
							Forward_F_Left=0;
							}

	Leg_L=(chassis_move.Left_Leg.leg_L+chassis_move.Right_Leg.leg_L)/2;
						
			//南方科技大学24轮腿开源报告的离心力补偿方案，用于解决高速运动转向时离心力太大导致的翻车。
			FnForFa=1.5*(24*(2*Leg_L+0.5f)/8/0.5f/0.5f*fabs(pow(chassis_move.Wheel_Right.chassis_motor_measure->speed_rads*0.065f,2)-pow(chassis_move.Wheel_Left.chassis_motor_measure->speed_rads*0.065f,2)));
			if(fabs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rads)>fabs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rads))
			{
				RightFnForFa=FnForFa;
				LeftFnForFa=-FnForFa;
			}
			else if(fabs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rads)<fabs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rads))
			{
				LeftFnForFa=FnForFa;
				RightFnForFa=-FnForFa;
			}

		//气弹簧补偿部分
		LeftGasSpringLegToAngle=acos((0.21*0.21+0.25*0.25-chassis_move.Left_Leg.leg_L*chassis_move.Left_Leg.leg_L)/(2.0*0.21*0.25));
		LeftGasSpringL=sqrt(0.049*0.049+0.2*0.2-2*0.049*0.2*arm_cos_f32(LeftGasSpringLegToAngle-GasSpringTempAngle));
		LeftGasSpringForceForV=-2*300.0f*((0.049*0.2*arm_sin_f32(LeftGasSpringLegToAngle-GasSpringTempAngle))/(0.2*0.25*arm_sin_f32(LeftGasSpringLegToAngle)))*(chassis_move.Left_Leg.leg_L/LeftGasSpringL);
	
		RightGasSpringLegToAngle=acos((0.21*0.21+0.25*0.25-chassis_move.Right_Leg.leg_L*chassis_move.Right_Leg.leg_L)/(2.0*0.21*0.25));
		RightGasSpringL=sqrt(0.049*0.049+0.2*0.2-2*0.049*0.2*arm_cos_f32(RightGasSpringLegToAngle-GasSpringTempAngle));
		RightGasSpringForceForV=-2*300.0f*((0.049*0.2*arm_sin_f32(RightGasSpringLegToAngle-GasSpringTempAngle))/(0.2*0.25*arm_sin_f32(RightGasSpringLegToAngle)))*(chassis_move.Right_Leg.leg_L/RightGasSpringL);

		if(chassis_move.JumpFlyFlag==1)//跳跃时应该放开气弹簧的补充，不如就会像我一样0N和450N跳跃高度一样QAQ
		{
		LeftGasSpringForceForV=0;
		RightGasSpringForceForV=0;
		}
			
		//暂时通过设定腿长然后KP设定F,-是上提，正是下拉
	chassis_move.Right_Leg.F=-LeftGasSpringForceForV-Forward_F_Right-PID_calc(&chassis_move.Right_Leg.L_PID,chassis_move.Right_Leg.leg_L,chassis_move.Right_Leg.leg_L_set)-chassis_move.JumpF-RightFnForFa-stab_roll_F;
	chassis_move.Left_Leg.F=-RightGasSpringForceForV-Forward_F_Left-PID_calc(&chassis_move.Left_Leg.L_PID,chassis_move.Left_Leg.leg_L,chassis_move.Left_Leg.leg_L_set)-chassis_move.JumpF-LeftFnForFa+stab_roll_F;
			
}

static void chassis_stay_CLIMB_THE_STAIRS(void)
{
				//蹭台阶状态机
				switch(chassis_move.chassis_climb_stage)
				{
					case FALL_DOWN://身体刚倒下，腿定死
					{
						//这个状态应该是进入之后立马切换，是之前腿长时可直接通过倾角上台阶的方式
						chassis_move.ChassisClimbFallDownTime++;
						//腿身长摆正的控制量
						chassis_move.Left_Leg.leg_phi0_set=LEG_DOWN_RAD;
						chassis_move.Right_Leg.leg_phi0_set=LEG_DOWN_RAD;
						chassis_move.Right_Leg.leg_L_set=0.4;
						chassis_move.Left_Leg.leg_L_set=0.4;
										if(TwoBoardControlGimbal.legL_mode==3)//只要是伸着腿就可以进下一阶段，因为这个状态的逻辑判断已经放在STANDING
										{
											chassis_move.chassis_climb_stage=LEGS_TURN;
										}
									if(((chassis_move.ChassisClimbFallDownTime)>=20))//键鼠控制时的一个小bug的补充
									{
										chassis_move.ChassisClimbFallDownTime=0;
										chassis_move.chassis_state=STANDING;
									}
							break;
					}
					case LEGS_TURN://旋转腿
					{
						chassis_move.ChassisClimbFallDownTime++;
						chassis_move.Right_Leg.leg_L_set=0.4;
						chassis_move.Left_Leg.leg_L_set=0.4;
						chassis_move.Left_Leg.leg_phi0_set=chassis_move.Left_Leg.leg_phi0+0.5f;//改大小控制旋转速度
						chassis_move.Right_Leg.leg_phi0_set=chassis_move.Right_Leg.leg_phi0+0.5f;
						if((fabs(1.4f-chassis_move.Leg_State.left_theta)<0.1f))//旋转到大概的角度就停下
						{
							chassis_move.Left_Leg.leg_phi0_set=chassis_move.Left_Leg.leg_phi0;
						}
						if(fabs(1.4f-chassis_move.Leg_State.right_theta)<0.1f)
						{
							chassis_move.Right_Leg.leg_phi0_set=chassis_move.Right_Leg.leg_phi0;
						}
										//两条腿都转到目标位置然后准备收腿
										if((fabs(1.4f-chassis_move.Leg_State.left_theta)<0.1f)&&(fabs(1.4f-chassis_move.Leg_State.right_theta)<0.1f))
										{
											chassis_move.chassis_climb_stage=LEGS_SHORT;
										}
							break;
					}
					case LEGS_SHORT://收腿
					{
						//腿长变短，腿倾角不变
						chassis_move.Right_Leg.leg_L_set=0.1;
						chassis_move.Left_Leg.leg_L_set=0.1;
						chassis_move.Left_Leg.leg_phi0_set=chassis_move.Left_Leg.leg_phi0;
						chassis_move.Right_Leg.leg_phi0_set=chassis_move.Right_Leg.leg_phi0;
										if(chassis_move.Right_Leg.leg_L<0.2&&chassis_move.Left_Leg.leg_L<0.2)//收完腿就可以起立了
										{
											chassis_move.chassis_state=FALLING_TO_STANDING;
										}
							break;
					}
			default:
				chassis_move.chassis_state=ZERO_FORCE;
				break;
				}

			chassis_move.Wheel_Left.set_current=0;
			chassis_move.Wheel_Right.set_current=0;
			//逆解腿部，用于起立
			LegToJoint(chassis_move.Right_Leg.leg_L_set,chassis_move.Right_Leg.leg_phi0_set,&chassis_move.Right_Leg.leg_phi1_set,&chassis_move.Right_Leg.leg_phi4_set);
			gimbal_PID_calc(&chassis_move.Joint_Right_Back.JointAngle,chassis_move.Right_Leg.leg_phi4,chassis_move.Right_Leg.leg_phi4_set);
			PID_calc(&chassis_move.Joint_Right_Back.JointSpeed,chassis_move.Right_Leg.leg_d_phi4,chassis_move.Joint_Right_Back.JointAngle.out);
			chassis_move.Joint_Right_Back.set_Tp=-chassis_move.Joint_Right_Back.JointSpeed.out;
			
			gimbal_PID_calc(&chassis_move.Joint_Right_Ahead.JointAngle,chassis_move.Right_Leg.leg_phi1,chassis_move.Right_Leg.leg_phi1_set);
			PID_calc(&chassis_move.Joint_Right_Ahead.JointSpeed,chassis_move.Right_Leg.leg_d_phi1,chassis_move.Joint_Right_Ahead.JointAngle.out);
			chassis_move.Joint_Right_Ahead.set_Tp=-chassis_move.Joint_Right_Ahead.JointSpeed.out;

			LegToJoint(chassis_move.Left_Leg.leg_L_set,chassis_move.Left_Leg.leg_phi0_set,&chassis_move.Left_Leg.leg_phi1_set,&chassis_move.Left_Leg.leg_phi4_set);
			gimbal_PID_calc(&chassis_move.Joint_Left_Back.JointAngle,chassis_move.Left_Leg.leg_phi4,chassis_move.Left_Leg.leg_phi4_set);
			PID_calc(&chassis_move.Joint_Left_Back.JointSpeed,chassis_move.Joint_Left_Back.chassis_motor_measure->Speed,chassis_move.Joint_Left_Back.JointAngle.out);
			chassis_move.Joint_Left_Back.set_Tp=chassis_move.Joint_Left_Back.JointSpeed.out;
			
			gimbal_PID_calc(&chassis_move.Joint_Left_Ahead.JointAngle,chassis_move.Left_Leg.leg_phi1,chassis_move.Left_Leg.leg_phi1_set);
			PID_calc(&chassis_move.Joint_Left_Ahead.JointSpeed,chassis_move.Joint_Left_Ahead.chassis_motor_measure->Speed,chassis_move.Joint_Left_Ahead.JointAngle.out);
			chassis_move.Joint_Left_Ahead.set_Tp=chassis_move.Joint_Left_Ahead.JointSpeed.out;					
}

#define   MOTOR_3508_R 0.0989f//电阻常数
#define   MOTOR_3508_K 0.001709f
#define   MOTOR_3508_P 8.186f//热损耗和静息损耗常数
#define RM3508_CURRENT_RATIO (1.0f / WHEEL_COUNTS_PER_A)
		float Mright,Mleft,UleftSpeed,UrightSpeed,Uyaw,BlancePower,RemainPower,MovePower,TurnPower;
		float MleftToCurrent,MrightToCurrent,UyawToCurrent,UleftSpeedToCurrent,UrightSpeedToCurrent;
static void Chassis_Power_Control(void)
{
	//功率预测
	chassis_move.chassisPowerControl.ChassisPowerPredict=(0
	+MOTOR_3508_K*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm)
	+MOTOR_3508_K*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm)
	+MOTOR_3508_R*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO
	+MOTOR_3508_R*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO
	+MOTOR_3508_P
	+MOTOR_3508_P
	);
	
	//当预测的功率超出当前功率上限时
	if(((chassis_move.chassisPowerControl.ChassisPowerPredict>=TwoBoardControlGimbal.chassis_power_limit)&&(SuperCap.capEnergy<100)&&chassis_move.vx_set==0)||SuperCap.capEnergy<50)//TwoBoardControlGimbal.ChassisPower
	{
		chassis_move.ChassisPowerOutFlag=1;
		Mleft=// 左腿保持平衡扭矩
		(0
		+chassis_move.Left_Leg.K[0]*(chassis_move.Leg_State.theta-pitchToBadyBalance)//JumpThetaToMid是为了保持原地平衡的补充，JumpThetaToMid是跳跃时保证姿态		
		+chassis_move.Left_Leg.K[2]*chassis_move.Leg_State.d_theta		
		+chassis_move.Left_Leg.K[8]*(chassis_move.Leg_State.phi)		
		+chassis_move.Left_Leg.K[10]*(chassis_move.Leg_State.d_phi)	
		);
		Mright=//右腿保持平衡扭矩	
		-(0
		+chassis_move.Right_Leg.K[0]*(chassis_move.Leg_State.theta-pitchToBadyBalance)			
		+chassis_move.Right_Leg.K[2]*chassis_move.Leg_State.d_theta		
		+chassis_move.Right_Leg.K[8]*(chassis_move.Leg_State.phi)		
		+chassis_move.Right_Leg.K[10]*(chassis_move.Leg_State.d_phi)	
		);
		Uyaw=chassis_move.Yaw_turn;//旋转扭矩
		UleftSpeed=//左腿前进扭矩
		(-
		+chassis_move.Left_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
		+chassis_move.Left_Leg.K[6]*(dx_set-chassis_move.Leg_State.kf_dx)	
		);
		UrightSpeed=//右腿前进扭矩
		(-
		+chassis_move.Right_Leg.K[4]*(x_set-chassis_move.Leg_State.kf_x)				
		+chassis_move.Right_Leg.K[6]*(dx_set-chassis_move.Leg_State.kf_dx)	
		);
		
		/*底盘保持平衡所需功率*/
		MleftToCurrent=Mleft*WHEEL_COUNTS_PER_NM;
		MrightToCurrent=Mright*WHEEL_COUNTS_PER_NM;
		BlancePower=
		(0
			+MOTOR_3508_K*fabs(MleftToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_K*fabs(MrightToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_R*fabs(MleftToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO
			+MOTOR_3508_R*fabs(MrightToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO
			+MOTOR_3508_P
			+MOTOR_3508_P
		);

		/*底盘移动需要的功率*/
		UleftSpeedToCurrent=UleftSpeed*WHEEL_COUNTS_PER_NM;
		UrightSpeedToCurrent=UrightSpeed*WHEEL_COUNTS_PER_NM;
		MovePower=
		(0
			+MOTOR_3508_K*fabs(UleftSpeedToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_K*fabs(UrightSpeedToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_R*fabs(UleftSpeedToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO
			+MOTOR_3508_R*fabs(UrightSpeedToCurrent)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO
		);
		/*底盘旋转需要的功率*/
		UyawToCurrent=Uyaw*WHEEL_COUNTS_PER_NM;
		TurnPower=
		(0
			+MOTOR_3508_K*fabs(UyawToCurrent/2)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_K*fabs(UyawToCurrent/2)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.chassis_motor_measure->speed_rpm)
			+MOTOR_3508_R*fabs(UyawToCurrent/2)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Left.set_current)*RM3508_CURRENT_RATIO
			+MOTOR_3508_R*fabs(UyawToCurrent/2)*RM3508_CURRENT_RATIO*abs(chassis_move.Wheel_Right.set_current)*RM3508_CURRENT_RATIO
		);
		
		//除保持平衡以外的剩余功率
		RemainPower=chassis_move.chassisPowerControl.ChassisPowerPredict-BlancePower;
		if(RemainPower<0)
		{
			RemainPower=0;
		}
		
		//衰减功率
		chassis_move.Wheel_Left.Tp=Mleft+UleftSpeed/(MovePower+TurnPower)*RemainPower*0.5f-Uyaw/2/(MovePower+TurnPower)*RemainPower*0.5f;//这里是固定衰减，最好肯定是可变衰减
		chassis_move.Right_Leg.Tp=Mright+UrightSpeed/(MovePower+TurnPower)*RemainPower*0.5f-Uyaw/2/(MovePower+TurnPower)*RemainPower*0.5f;
		if(chassis_move.vx_set==0)//不移动超功率的情况
		{
		chassis_move.Wheel_Left.Tp=Mleft+UleftSpeed/(MovePower+TurnPower)*RemainPower*0-Uyaw/2/(MovePower+TurnPower)*RemainPower*1;
		chassis_move.Right_Leg.Tp=Mright+UrightSpeed/(MovePower+TurnPower)*RemainPower*0-Uyaw/2/(MovePower+TurnPower)*RemainPower*1;
		}
		
		//重新设置电流
		chassis_move.Wheel_Left.Tp=limit_symmetric(chassis_move.Wheel_Left.Tp,Maxout_3508);
		chassis_move.Wheel_Right.Tp=limit_symmetric(chassis_move.Wheel_Right.Tp,Maxout_3508);
		chassis_move.Wheel_Left.set_current=wheel_current_command((chassis_move.Wheel_Left.Tp));
		chassis_move.Wheel_Right.set_current=wheel_current_command((chassis_move.Wheel_Right.Tp));

	}
}
