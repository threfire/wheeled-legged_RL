"""用实车收腿样本在主机上执行 chassis_control_loop 和量化策略，不连接探针。"""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile


def test_policy_entry():
    root = Path(__file__).resolve().parents[1]
    chassis = root / "c/chassis"
    alg = chassis / "algorithm"
    source = (chassis / "Task/chassis_task.c").read_text(encoding="latin1")

    def block(begin, end):
        a = source.index(begin)
        return source[a:source.index(end, a)]

    # 保留固件控制循环、策略任务、实际 PD/PI 和模式判断，只替换时钟、外设和调度。
    code = r"""
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "policy.h"
#include "policy_observation.h"
#include "prepare_release.h"
#include "wheel_pi.h"
typedef unsigned TickType_t, StaticTask_t, StackType_t, TaskHandle_t;
#define configTICK_RATE_HZ 1000
#define CHASSIS_CONTROL_TIME_MS 1
#define pdMS_TO_TICKS(x) (x)
#define __DMB() ((void)0)
#define taskENTER_CRITICAL() ((void)0)
#define taskEXIT_CRITICAL() ((void)0)
static unsigned clock_ms = UINT32_MAX - 169U, requests, notified, bad;
#define xTaskGetTickCount() clock_ms
#define xTaskNotifyGive(x) do { ++requests; notified=1; } while (0)
#define ulTaskNotifyTake(x,y) do { if (!notified) return; notified=0; } while (0)
static struct {unsigned CYCCNT;} cycles, *DWT=&cycles;
#define policy_predict(x,y) do {policy_predict(x,y);if (bad) (y)[5]=NAN;} while(0)
static float limit_symmetric(float v,float lim){return fmaxf(-lim,fminf(lim,v));}
typedef struct {struct {short ch[5];char s[2];} rc;} RC_ctrl_t;
"""
    remote = (chassis / "application/remote_control.h").read_text(encoding="latin1")
    code += remote[remote.index("#define RC_LEFT_Y"):remote.index("#define RC_CIRCLE")]
    code += (alg / "policy_rc.h").read_text(encoding="utf8").replace('#include "remote_control.h"', '')
    code += r"""
enum { DBUS_TOE=0, CHASSIS_MOTOR1_TOE, CHASSIS_ZERO_FORCE, CHASSIS_POLICY_CONTROL, CHASSIS_DEBUG_MODE };
static int offline=-1, rc_ok=1, imu_ok=1;
static unsigned sw=RC_SW_MID, height_sw=RC_SW_MID;
static short left_y;
static int dr16_read(RC_ctrl_t *rc,unsigned *age){
    *rc=(RC_ctrl_t){0}; *age=rc_ok?1:101; rc->rc.s[0]=sw; rc->rc.s[1]=height_sw;
    rc->rc.ch[RC_LEFT_Y]=left_y; return rc_ok;
}
static int toe_is_error(int id){return id==offline;}
/* 2026-12-30 prepare-shadow 序号 102924，角速度已乘 0.5，轮速为零。 */
static int INS_read_policy_imu(float *imu){
    const float sample[]={.00139284739f,-.0037587462f,.00053263223f,.0150356516f,.031705983f,-.999384165f};
    memcpy(imu,sample,sizeof(sample)); return imu_ok;
}
typedef struct {float speed_rads; unsigned Status; short speed_rpm;} Feedback;
typedef struct {Feedback *chassis_motor_measure; float set_Tp; short set_current;} Motor;
typedef struct {float leg_phi4,leg_phi1,leg_d_phi4,leg_d_phi1,leg_L,leg_phi4_set,leg_phi1_set;} Leg;
static struct {
  Leg Left_Leg,Right_Leg;
  Motor Wheel_Left,Wheel_Right,Joint_Left_Back,Joint_Left_Ahead,Joint_Right_Back,Joint_Right_Ahead;
  float vx_set,wz_set,L_set; int chassis_mode;
} chassis_move;
static Feedback hip, wheel;
static void chassis_stay_ZERO_FORCE(void);
"""
    code += block("#define POLICY_PERIOD_TICKS", "void chassis_task(void const")
    code += "\n#if defined(HOLEPASS_POLICY_SHADOW)\n"
    code += block("/* One frame per applied decision.", "static void chassis_speed_calc(void)\n{")
    code += block("static void chassis_stay_ZERO_FORCE(void)\n{", "static void chassis_jump_set(void)\n{")
    # 直接采集发送函数的参数，确保故障拍没有先发非零再补零。
    send = (chassis / "Task/send_task.c").read_text(encoding="latin1")
    code += r"""
static float sent[6];
static int writes[6], gap_fault;
static void emit(int n,float u){assert(!writes[n]++);sent[n]=u;}
#define CAN_cmd_joint1(x) emit(0,x)
#define CAN_cmd_joint2(x) emit(1,x)
#define CAN_cmd_joint3(x) emit(2,x)
#define CAN_cmd_joint4(x) emit(3,x)
#define CAN_cmd_wheel_left(x) emit(4,x)
#define CAN_cmd_wheel_right(x) emit(5,x)
#define wheel_prbs_id_is_active() 0
#define My_delay_us(t) do {if(gap_fault) offline=CHASSIS_MOTOR1_TOE;} while(0)
#define vTaskDelay(t) ((void)0)
static void dispatch(void){
    memset(writes,0,sizeof(writes));
"""
    code += block("    int16_t left = 0, right = 0;", "#if !HOLEPASS_WHEEL_PRBS_ID\n")
    pos = send.index("uint8_t allow = !wheel_prbs_id_is_active()")
    code += send[pos:send.index("#endif", pos)]
    code += r"""
    for (int i=0;i<6;i++) assert(writes[i]==1);
}
static void require_inhibited(void){
    dispatch();
    for (int i=0;i<6;i++) assert(sent[i]==0);
}
"""
    code += r"""
#define C chassis_move
#ifdef HOLEPASS_POLICY_SHADOW
#define HEALTHY 0
#else
#define HEALTHY 1
#endif
static void step(unsigned s){
    sw=s; clock_ms++; chassis_control_loop();
}
static void check_zero(void){
    assert(!chassis_action_fresh() && !C.Wheel_Left.set_current && !C.Wheel_Right.set_current);
    assert(!C.Joint_Left_Back.set_Tp && !C.Joint_Left_Ahead.set_Tp &&
           !C.Joint_Right_Back.set_Tp && !C.Joint_Right_Ahead.set_Tp);
    assert(!wheel_pi[0].integral && !wheel_pi[1].integral);
}
static void start(void){
    for (int i=0;i<410;i++) step(RC_SW_MID);
    assert(C.Left_Leg.leg_phi4_set==0 && chassis_action_fresh());
    unsigned prev=requests;
    step(RC_SW_UP);
    assert(requests==prev+1 && entry_phase==ENTRY_WAIT && chassis_action_fresh());
    for (int i=22;i<28;i++) assert(!policy_input.observation[i]);
}
int main(void){
    /* 直接注入物理 S0 和 S1，避免用实现侧索引掩盖接反问题。 */
    PolicyRc mapped=POLICY_RC_INIT;
    RC_ctrl_t packet={0};
    packet.rc.s[0]=RC_SW_DOWN; packet.rc.s[1]=RC_SW_UP;
    policy_rc_step(&mapped,&packet,1,1);
    assert(mapped.mode==POLICY_IDLE && mapped.height_mm==220);
    packet.rc.s[0]=RC_SW_MID;
    policy_rc_step(&mapped,&packet,1,1);
    assert(mapped.mode==POLICY_PREPARE && mapped.height_mm==220);
    packet.rc.s[0]=RC_SW_UP;
    policy_rc_step(&mapped,&packet,1,1);
    assert(mapped.mode==POLICY_RL && mapped.height_mm==222);
    packet.rc.s[1]=RC_SW_MID;
    policy_rc_step(&mapped,&packet,1,1);
    assert(mapped.mode==POLICY_RL && mapped.height_mm==222);
    packet.rc.s[1]=RC_SW_DOWN;
    policy_rc_step(&mapped,&packet,1,1);
    assert(mapped.mode==POLICY_RL && mapped.height_mm==220);
    hip.Status=HEALTHY;
    C.Joint_Left_Back.chassis_motor_measure=C.Joint_Left_Ahead.chassis_motor_measure=&hip;
    C.Joint_Right_Back.chassis_motor_measure=C.Joint_Right_Ahead.chassis_motor_measure=&hip;
    C.Wheel_Left.chassis_motor_measure=C.Wheel_Right.chassis_motor_measure=&wheel;
    C.Left_Leg=(Leg){-.1377727985f,.141032219f,-.0109901428f,-.0109901428f,.155237645f};
    C.Right_Leg=(Leg){-.139210701f,.14649725f,.0109901428f,.0109901428f,.156061947f};
#ifndef HOLEPASS_POLICY_SHADOW
    step(RC_SW_UP);check_zero();require_inhibited();
    step(RC_SW_DOWN);step(RC_SW_UP);check_zero();require_inhibited();
    assert(!requests);
#ifdef HOLEPASS_RL_LIVE
    /* 一帧中档、长按上档、差一拍以及上拨时反馈或摇杆变化均不能接管。 */
    step(RC_SW_DOWN); step(RC_SW_MID);
    for(int i=0;i<500;i++) step(RC_SW_UP);
    assert(!requests && chassis_action_fresh() && fabsf(C.Joint_Left_Back.set_Tp-16.56f)<.006f);
    for(int i=0;i<249;i++) step(RC_SW_MID);
    step(RC_SW_UP); assert(!requests && chassis_action_fresh());
    for(int n=0;n<4;n++){
        for(int i=0;i<250;i++) step(RC_SW_MID);
        if(n==0) wheel.speed_rpm=-6;
        if(n==1) left_y=660;
        if(n==2) C.Left_Leg.leg_d_phi4=.21f;
        if(n==3) height_sw=RC_SW_UP;
        step(RC_SW_UP);
        height_sw=RC_SW_MID;
        wheel.speed_rpm=left_y=0; C.Left_Leg.leg_d_phi4=-.0109901428f;
        step(RC_SW_UP); assert(!requests && chassis_action_fresh());
    }
    step(RC_SW_DOWN); assert(chassis_action_fresh() && !requests);
    for(int i=0;i<2400;i++) step(RC_SW_DOWN);
    check_zero();
    puts("live PREPARE gate, early UP hold and release OK");
#endif
#endif
    start();
    float pre[]={C.Joint_Left_Back.set_Tp,C.Joint_Left_Ahead.set_Tp,
                 C.Joint_Right_Back.set_Tp,C.Joint_Right_Ahead.set_Tp};
    float measured[]={16.56f,-16.90f,-16.68f,17.61f};
    float expected[]={10.80876f,-11.07576f,-11.39744f,13.16479f};
    for(int i=0;i<4;i++) assert(fabsf(pre[i]-measured[i])<.006f);
    /* 一拍后首帧可用。保持真实收腿反馈，隔离指令自身的变化。 */
    policy_worker(NULL);
    float max_nm=0, max_counts=0, old[4]; memcpy(old,pre,sizeof(old));
    int left=0,right=0;
    for(unsigned t=0;t<=ENTRY_BLEND_MS;t++){
        step(RC_SW_UP);
        assert(chassis_action_fresh() && requests==1);
        float nm[]={C.Joint_Left_Back.set_Tp,C.Joint_Left_Ahead.set_Tp,
                    C.Joint_Right_Back.set_Tp,C.Joint_Right_Ahead.set_Tp};
        float a=(float)t/ENTRY_BLEND_MS;
        float w=a*a*(3-2*a);
        for(int i=0;i<4;i++){
            assert(fabsf(nm[i]-(pre[i]+w*(expected[i]-pre[i])))<.002f);
            max_nm=fmaxf(max_nm,fabsf(nm[i]-old[i])); old[i]=nm[i];
        }
        int l=C.Wheel_Left.set_current,r=C.Wheel_Right.set_current;
        assert(l>=left && r<=right && l<16384 && r>-16384);
        if (!t) assert(!l && !r);
        max_counts=fmaxf(max_counts,fmaxf(l-left,right-r));left=l;right=r;
        if (t==0 || t==8 || t==16)
            printf("%u ms: %.4f %.4f %.4f %.4f Nm, %d %d counts\n",t,nm[0],nm[1],nm[2],nm[3],l,r);
    }
    assert(entry_phase==ENTRY_NONE && max_nm<.56f && max_counts<800);
    printf("peak delta %.5f Nm, %.0f counts, %.5f A\n",max_nm,max_counts,max_counts/819.2f);
    assert(left>5505 && right< -3864); /* 静止台架反馈下，PI 已开始积分 */
    for(unsigned i=1+ENTRY_BLEND_MS;i<20;i++) step(RC_SW_UP);
    assert(requests==2);
    for(int i=0;i<6;i++) assert(policy_input.observation[22+i]==last_action[i]);
    policy_worker(NULL);step(RC_SW_UP);
#ifdef HOLEPASS_POLICY_SHADOW
    ShadowFrame s=policy_shadow_frames[(policy_shadow_seq-1)&63];
    assert(s.sample.mode==POLICY_RL && s.ready && s.action[4]!=0 && s.drive[4]==0);
    assert(s.motor_nm[0]==pre[0] && !s.current[0]);
    s=policy_shadow_frames[policy_shadow_seq&63];
    assert(!memcmp(s.action,s.drive,sizeof(s.action)));
#endif
    /* 稳态动作过期仍按原有 40 ms 处理。 */
    for(unsigned i=1;i<40;i++) step(RC_SW_UP);
    check_zero();
#ifndef HOLEPASS_POLICY_SHADOW
    unsigned at_timeout=requests;
    policy_worker(NULL); /* 超时后即使迟到的任务完成，也不能重新接管。 */
    step(RC_SW_UP); check_zero(); require_inhibited();
    assert(entry_phase==ENTRY_BLOCKED && requests==at_timeout);
    for (int fault=0;fault<13;fault++){
        start();policy_worker(NULL);
        for(unsigned i=0;i<=ENTRY_BLEND_MS;i++)step(RC_SW_UP);
        dispatch();
        for(int i=0;i<6;i++)assert(sent[i]!=0);
        unsigned prior=requests;
        /* 故障发生在控制计算后，不允许任意一路抢先发出旧命令。 */
        if(fault<6) offline=CHASSIS_MOTOR1_TOE+fault;
        if(fault==6) imu_ok=0;
        if(fault==7) rc_ok=0;
        if(fault==8) hip.Status=0;
        if(fault==9) offline=DBUS_TOE;
        if(fault==10) clock_ms+=40;
        if(fault==11) {
            gap_fault=1;dispatch();gap_fault=0;
            assert(sent[0]!=0 && sent[2]!=0 && sent[1]==0 && sent[3]==0);
        }
        if(fault==12) {rc_ok=0;step(RC_SW_UP);check_zero();}
        require_inhibited();
        offline=-1;imu_ok=rc_ok=1;hip.Status=HEALTHY;
        step(RC_SW_UP);check_zero();require_inhibited();
        assert(requests==prior && entry_phase==ENTRY_BLOCKED);
    }
    puts("pre-enqueue gate and high-switch restart checks OK");
#endif
    /* 模拟推理任务迟到、异常、反馈掉线、失能、掉遥控。 */
    start();
    unsigned first=requests;
    C.Left_Leg.leg_phi4+=.001f; step(RC_SW_UP);
    assert(fabsf(C.Joint_Left_Back.set_Tp-pre[0]+.12f)<.0001f);
    C.Left_Leg.leg_phi4-=.001f;
    for(unsigned i=2;i<20;i++){step(RC_SW_UP);assert(chassis_action_fresh() && requests==first);}
    policy_worker(NULL);step(RC_SW_UP);check_zero();
    assert(entry_phase==ENTRY_BLOCKED && requests==first);
    step(RC_SW_UP);check_zero();
    for(int i=0;i<6;i++){
        start();
        if (i==0) bad=1;
        policy_worker(NULL);bad=0;
        if (i) step(RC_SW_UP);
        if (i==1) rc_ok=0;
        if (i==2) imu_ok=0;
        if (i==3) offline=CHASSIS_MOTOR1_TOE;
        if (i==4) hip.Status=2;
        if (i==5) offline=DBUS_TOE;
        step(RC_SW_UP);check_zero();
        rc_ok=imu_ok=1; offline=-1;hip.Status=HEALTHY;
        step(RC_SW_UP);check_zero();assert(entry_phase==ENTRY_BLOCKED);
    }
    start(); step(RC_SW_DOWN);check_zero();policy_worker(NULL);step(RC_SW_DOWN);check_zero();
    /* 新鲜度不足时禁止从旧 PREPARE 接管。 */
    step(RC_SW_MID);clock_ms+=40;step(RC_SW_UP);check_zero();
    assert(entry_phase==ENTRY_BLOCKED);
    for(int i=0;i<160;i++)step(RC_SW_MID);
    step(RC_SW_DOWN);
    assert(chassis_action_fresh() && fabsf(C.Joint_Left_Back.set_Tp-pre[0])<.001f);
    puts("entry OK");
}
"""
    gcc = shutil.which("gcc") or "C:/msys64/ucrt64/bin/gcc.exe"
    env = dict(os.environ, PATH=str(Path(gcc).parent) + os.pathsep + os.environ["PATH"])
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "entry.exe"
        for flags in (["-DHOLEPASS_RL_LIVE=1"], ["-DHOLEPASS_POLICY_SHADOW=1"]):
            subprocess.run([gcc, "-O2", "-DDEBUG=0", *flags, "-I", str(alg),
                            *[str(alg / (name + ".c")) for name in ("leg_position", "policy", "policy_observation")],
                            "-x", "c", "-", "-lm", "-o", str(exe)], input=code.encode(), check=True, env=env)
            subprocess.run([str(exe)], check=True, env=env)


if __name__ == "__main__":
    test_policy_entry()
