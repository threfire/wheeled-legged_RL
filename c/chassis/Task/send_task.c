//Ö÷ÒªÊÇ¸ø¹Ø½ÚËÄ¸öµç»ú·¢ÏûÏ¢£¬ÎÒÒ»¿ªÊ¼Ğı×ªµÄÊÇMITÄ£Ê½£¬ËùÒÔ±ä³ÉÁËÕâÑù£¬Ò²ĞíÓÃÒ»ÍÏËÄÄ£Ê½»áºÃÒ»µã

#include "send_task.h"
#include "detect_task.h"
#include "Freertos.h"
#include "task.h"
#include "CAN_receive.h"
#include "chassis_task.h"
#include "USART7_Receive.h"
#include "user_lib.h"
#include "Image_Trans_Receive.h"
#include "wheel_prbs_id.h"
#include "hip_sysid.h"

extern chassis_move_t chassis_move;//µ×ÅÌÔË¶¯Êı¾İ
static uint8_t SendFrequencyflag=0;
void send_task(void const *pvParameters)
{
  //¿ÕÏĞÒ»¶ÎÊ±¼ä
    vTaskDelay(610);
	
	while(1)
	{			
#if HOLEPASS_HIP_ACTIVE
            /* ä¸»åŠ¨ç‰ˆç”±åº•ç›˜ä»»åŠ¡ç‹¬å é«‹å‘½ä»¤ï¼Œç¦æ­¢ç‹¬ç«‹é›¶å¸§è¦†ç›–æ¿€åŠ±ã€‚ */
            vTaskDelay(1000);
#elif HOLEPASS_HIP_SYSID
            CAN_cmd_joint1(0);
            CAN_cmd_joint3(0);
            My_delay_us(200);
            CAN_cmd_joint2(0);
            CAN_cmd_joint4(0);
            vTaskDelay(1);
#else
			user_send_data();//ÎŞÏß´®¿Ú·¢ËÍÊı¾İ£¬ÓÃÓÚdebug
			SendFrequencyflag++;
			if(SendFrequencyflag>=2)
			{
			SendFrequencyflag=0;
			chassisToGimbal();//¸øÉÏÔÆÌ¨·¢ÏûÏ¢
			}
	//¹Ø½Úµç»úµôÏßÊ±µç»úµçÁ÷ÖÃÁã
	if(toe_is_error(CHASSIS_MOTOR1_TOE) || toe_is_error(CHASSIS_MOTOR2_TOE) || toe_is_error(CHASSIS_MOTOR3_TOE) || toe_is_error(CHASSIS_MOTOR4_TOE) || toe_is_error(CHASSIS_MOTOR5_TOE) || toe_is_error(CHASSIS_MOTOR6_TOE))
	{
		CAN_cmd_joint1(0);
		CAN_cmd_joint3(0);
		My_delay_us(200);
		CAN_cmd_joint2(0);
		CAN_cmd_joint4(0);
		vTaskDelay(1);
	}
		//µ±Ò£¿ØÆ÷µôÏßµÄÊ±ºò£¬·¢ËÍ¸øµ×ÅÌµç»úÁãµçÁ÷.
		if (toe_is_error(DBUS_TOE))
		{
			CAN_cmd_joint1(0);
			CAN_cmd_joint3(0);
			My_delay_us(200);//¿´±ğÈËÌû×ÓÌáµ½À´»ØÊ±¼äÊÇ126us£¬ÒòÎªÊµ¼ÊfreertosµÄ1msÒ²Ã»ÓĞÅÜÂú£¬ËùÒÔÕâÀï¸ÄÎªÓ²µÈ200us£¬ºóĞøÓÅ»¯´ÓÕâÀïÏÂÊÖ
			CAN_cmd_joint2(0);
			CAN_cmd_joint4(0);
			vTaskDelay(1);
		}
		else
		{
			if (chassis_move.chassis_mode == CHASSIS_ZERO_FORCE ||
			    chassis_move.chassis_mode == CHASSIS_DEBUG_MODE ||
			    wheel_prbs_id_is_active() || !chassis_action_fresh())
			{
				
			CAN_cmd_joint1(0);
			CAN_cmd_joint3(0);
			My_delay_us(200);
			CAN_cmd_joint2(0);
			CAN_cmd_joint4(0);
			vTaskDelay(1);
			}
			else
			{				
//			CAN_cmd_joint1(0);
//			CAN_cmd_joint3(0);
//			My_delay_us(200);
//			CAN_cmd_joint2(0);
//			CAN_cmd_joint4(0);
//			vTaskDelay(1);
//				
			CAN_cmd_joint1(chassis_move.Joint_Left_Back.set_Tp);
			CAN_cmd_joint3(chassis_move.Joint_Right_Back.set_Tp);
			My_delay_us(200);
			CAN_cmd_joint2(chassis_move.Joint_Left_Ahead.set_Tp);
			CAN_cmd_joint4(chassis_move.Joint_Right_Ahead.set_Tp);
			vTaskDelay(1);
			}
			
		}
		
#endif
	}
	
}
