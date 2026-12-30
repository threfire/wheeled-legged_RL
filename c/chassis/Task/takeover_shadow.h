#ifndef TAKEOVER_SHADOW_H
#define TAKEOVER_SHADOW_H

#include "hip_sysid.h"
#include "remote_control.h"

#if !HOLEPASS_PREPARE_TEST || !HOLEPASS_HIP_ACTIVE || HOLEPASS_ENTRY_SHADOW || defined(HOLEPASS_POLICY_SHADOW)
#error "takeover-shadow must be isolated from all other output paths"
#endif

/* 1 kHz 影子记录，仅接收底盘控制计算的结果。 */
typedef struct {
    uint32_t state, decision, applied;
    float drive[6];
    int16_t nm_centi[4], counts[2];
} TakeoverTrace;
_Static_assert(sizeof(TakeoverTrace) == 48, "takeover trace ABI");
void takeover_observe(TakeoverTrace *out, uint32_t tick, const RC_ctrl_t *rc, uint32_t age,
                      const float imu[6], const HipSysId *fb, const int16_t rpm[2]);
void takeover_cancel(void);
#endif
