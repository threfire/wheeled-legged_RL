"""在主机上检查固件 CAN 帧、临界区和异常统计，无需连接开发板。"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

def test_can_tx():
    root = Path(__file__).resolve().parents[1]
    s = (root/'c/chassis/application/CAN_receive.c').read_text(encoding='latin1')
    def block(start, end):
        a = s.index(start)
        return s[a:s.index(end,a)]
    code = r"""
#define HOLEPASS_HIP_ACTIVE 1
#define HOLEPASS_HIP_SYSID 1
#include "hip_sysid.h"
#include "hip_drive.h"
#include <stdint.h>
#include <string.h>
#include <assert.h>
typedef struct {unsigned Identifier,IdType,TxFrameType,DataLength,ErrorStateIndicator,BitRateSwitch,FDFormat,TxEventFifoControl,MessageMarker;} FDCAN_TxHeaderTypeDef;
typedef struct {unsigned TXBCR,TXBTO,TXBCF,TXBRP,TXFQS,CCCR,ECR,PSR,IR;} FDCAN_GlobalTypeDef;
typedef struct {FDCAN_GlobalTypeDef *Instance;} FDCAN_HandleTypeDef;
static FDCAN_GlobalTypeDef regs[3];
static FDCAN_HandleTypeDef hfdcan1={regs},hfdcan2={regs+1},hfdcan3={regs+2};
enum {HAL_OK=0,FDCAN_STANDARD_ID=0,FDCAN_DATA_FRAME=0,FDCAN_ESI_ACTIVE=0,FDCAN_BRS_OFF=0,FDCAN_CLASSIC_CAN=0,FDCAN_NO_TX_EVENTS=0,FDCAN_DLC_BYTES_8=8};
enum {FDCAN_PSR_LEC=7,FDCAN_PSR_BO=128,FDCAN_PSR_EP=32,FDCAN_PSR_EW=64,
      FDCAN_CCCR_DAR=64,FDCAN_ECR_CEL=0xff0000,FDCAN_ECR_CEL_Pos=16,FDCAN_TXFQS_TFFL=63};
#define DM_J8009_TMIN -54.0f
#define DM_J8009_TMAX 54.0f
static int locked, pending, fail, n;
static unsigned ids[4], masks[4];
static uint8_t payload[4][8];
void CAN_cmd_joint3(float);
static void taskENTER_CRITICAL(void){
    if(pending==1){pending=0; CAN_cmd_joint3(0);}
    assert(!locked); locked=1;
}
static void taskEXIT_CRITICAL(void){
    assert(locked); locked=0;
    if(pending==2){pending=0; CAN_cmd_joint3(0);}
}
static int HAL_FDCAN_AddMessageToTxFifoQ(FDCAN_HandleTypeDef *bus,const FDCAN_TxHeaderTypeDef *h,const uint8_t *p){
    assert(locked && h->DataLength==8 && n<4);
    if(fail)return 1;
    ids[n]=h->Identifier; masks[n]=1u<<(28+n);
    memcpy(payload[n++],p,8);return HAL_OK;
}
static uint32_t HAL_FDCAN_GetLatestTxFifoQRequestBuffer(FDCAN_HandleTypeDef *bus){
    assert(locked);return masks[n-1];
}
"""
    code += block('typedef struct\n{\n    uint32_t queued;', 'motor_measure_t motor_chassis')
    code += block('float Data_Clipping(', 'const motor_measure_t *get_')
    code += r"""
int main(void){
    assert(hip_tx_send(0,HIP_ENABLE) && hip_tx_send(1,HIP_DISABLE));
    assert(hip_tx_send(2,2062) && hip_tx_send(3,2033));
    assert(!hip_tx_send(4,0) && !hip_tx_send(0,4096));
    for(int i=0;i<4;i++){
        assert(ids[i]==i+1);
        for(int j=0;j<6;j++)assert(payload[i][j]==(i<2?255:0));
    }
    assert(payload[0][6]==255 && payload[0][7]==252 && payload[1][7]==253);
    assert(payload[2][6]==8 && payload[2][7]==14 && payload[3][6]==7 && payload[3][7]==241);
    regs[1].TXBTO=masks[0]|masks[1]; regs[0].TXBTO=masks[2]; regs[0].TXBRP=masks[3];
    hip_tx_poll();
    assert(hip_tx_confirmed()==7 && regs[0].TXBCR==masks[3]);
    memset(regs,0,sizeof regs);
    memset(joint_mask,0,sizeof joint_mask);
    memset((void *)can_tx_stats,0,sizeof can_tx_stats);
    for(int k=0;k<3;k++){
        n=0;pending=k;CAN_cmd_wheel_right(8192);
        int j=k==1;
        assert(!locked && n==1+(k!=0) && ids[j]==0x200 && masks[j]==wheel_tx_mask[1]);
        assert(!memcmp(payload[j],(uint8_t[8]){0,0,0x20,0,0,0,0,0},8));
        if(k)assert(ids[1-j]==3 && payload[1-j][7]==255);
    }
    n=0;CAN_cmd_wheel_left(-8192);
    assert(ids[0]==0x200 && payload[0][0]==224 && payload[0][1]==0);
    regs[1].TXBCF=masks[0]; assert(wheel_previous_tx(0)==2 && can_tx_stats[1].wheel_cancelled==1);
    assert(can_tx_stats[1].first_cancel_tick==1 && can_tx_stats[1].max_cancel_streak==1);
    regs[1].TXBRP=masks[0]; regs[1].PSR=3; regs[1].ECR=0x20008; regs[1].CCCR=64;
    regs[1].TXBCF=0; assert(wheel_previous_tx(0)==3 && can_tx_stats[1].wheel_unconfirmed==1);
    assert(can_tx_stats[1].wheel_pending==1 && can_tx_stats[1].error_total==2);
    assert(can_tx_stats[1].dar==1 && can_tx_stats[1].lec[3]==1);
    regs[1].TXBRP=0; regs[1].PSR=7; regs[1].ECR=0;
    regs[1].TXBTO=masks[0]; assert(wheel_previous_tx(0)==1);
    assert(can_tx_stats[1].wheel_sent==1 && !can_tx_stats[1].cancel_streak);
    regs[0].TXBCF=joint_mask[0]; assert(regs[0].TXBCF);
    fail=1;CAN_cmd_wheel_right(0);CAN_cmd_joint3(0);
    assert(!locked && wheel_previous_tx(1)==0 && can_tx_stats[0].enqueue_failed==2);
    assert(can_tx_stats[0].joint_cancelled==1);
    assert(can_tx_stats[0].wheel_failed==1 && can_tx_stats[0].queued==5);

    /* Body-frame feedback, right motor commands reversed once. */
    float action[6]={.6f,-.2f,.6f,-.2f,100,-100};
    float q[4]={.2f,-.1f,.2f,-.1f}, dq[4]={2,-1,2,-1}, target[4], nm[4];
    assert(hip_policy_command(action,q,dq,target,nm));
    assert(fabsf(target[0]-.3f)<1e-6f && fabsf(target[1]+.1f)<1e-6f);
    assert(fabsf(nm[0]-7)<1e-4f && fabsf(nm[1]-2.5f)<1e-4f);
    assert(nm[0]==-nm[2] && nm[1]==-nm[3]);

    /* Check both saturation limits through the 12-bit MIT encoder. */
    float large[4]={8,-8,8,-8};
    assert(hip_policy_command(large,q,dq,target,nm));
    assert(fabsf(target[0]-3.4906585f)<1e-6f && target[1]==-target[0]);
    assert(nm[0]==40 && nm[1]==-40 && nm[2]==-40 && nm[3]==40);
    n=fail=0;
    CAN_cmd_joint1(nm[0]); CAN_cmd_joint2(nm[1]);
    CAN_cmd_joint3(nm[2]); CAN_cmd_joint4(nm[3]);
    for(int i=0;i<4;i++){
        int code=payload[i][6]*256+payload[i][7];
        assert(ids[i]==i+1 && code==(nm[i]>0?3564:531));
        assert(fabsf(code*108.0f/4095.0f-54.0f)<=40.0f);
    }
    assert(joint_torque_code(NAN)==joint_torque_code(0));
    q[2]=NAN;
    assert(!hip_policy_command(action,q,dq,target,nm));
    q[2]=0; dq[0]=INFINITY;
    assert(!hip_policy_command(action,q,dq,target,nm));
    dq[0]=0; action[3]=NAN;
    assert(!hip_policy_command(action,q,dq,target,nm));
}
"""
    gcc = shutil.which('gcc') or 'C:/msys64/ucrt64/bin/gcc.exe'
    env = dict(os.environ, PATH=str(Path(gcc).parent)+os.pathsep+os.environ['PATH'])
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'test.exe'
        subprocess.run([gcc,'-I',str(root/'c/chassis/algorithm'),'-O2','-x','c','-','-o',str(exe)],input=code.encode('latin1'),env=env,check=True)
        subprocess.run([str(exe)],env=env,check=True)

if __name__=='__main__':
    test_can_tx()

