//÷˜“™ «∏¯πÿΩ⁄Àƒ∏ˆµÁª˙∑¢œ˚œ¢£¨Œ““ªø™ º–˝◊™µƒ «MITƒ£ Ω£¨À˘“‘±‰≥…¡À’‚—˘£¨“≤–Ì”√“ªÕœÀƒƒ£ Ωª·∫√“ªµ„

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

extern chassis_move_t chassis_move;//µ◊≈Ã‘À∂Ø ˝æ›
static uint8_t SendFrequencyflag=0;
void send_task(void const *pvParameters)
{
  //ø’œ–“ª∂Œ ±º‰
    vTaskDelay(610);
	
	while(1)
	{			
#if HOLEPASS_HIP_ACTIVE
            /* ‰∏ªÂä®ÁâàÁî±Â∫ïÁõò‰ªªÂä°Áã¨Âç†È´ãÂëΩ‰ª§ÔºåÁ¶ÅÊ≠¢Áã¨Á´ãÈõ∂Â∏ßË¶ÜÁõñÊøÄÂä±„ÄÇ */
            vTaskDelay(1000);
#elif HOLEPASS_HIP_SYSID || defined(HOLEPASS_POLICY_SHADOW)
            CAN_cmd_joint1(0);
            CAN_cmd_joint3(0);
            My_delay_us(200);
            CAN_cmd_joint2(0);
            CAN_cmd_joint4(0);
            vTaskDelay(1);
#else
			user_send_data();//Œﬁœﬂ¥Æø⁄∑¢ÀÕ ˝æ›£¨”√”⁄debug
			SendFrequencyflag++;
			if(SendFrequencyflag>=2)
			{
			SendFrequencyflag=0;
			chassisToGimbal();//∏¯…œ‘∆Ã®∑¢œ˚œ¢
			}
            /* Apply the same gate as the wheel task. During the 200 us gap
             * a fault may revoke permission, but cannot re-arm the second pair. */
            uint8_t allow = !wheel_prbs_id_is_active() && chassis_output_allowed();
            CAN_cmd_joint1(allow ? chassis_move.Joint_Left_Back.set_Tp : 0.0f);
            CAN_cmd_joint3(allow ? chassis_move.Joint_Right_Back.set_Tp : 0.0f);
            My_delay_us(200);
            allow = allow && chassis_output_allowed();
            CAN_cmd_joint2(allow ? chassis_move.Joint_Left_Ahead.set_Tp : 0.0f);
            CAN_cmd_joint4(allow ? chassis_move.Joint_Right_Ahead.set_Tp : 0.0f);
            vTaskDelay(1);
#endif
	}
	
}
