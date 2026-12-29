/** @file leg_speed.c
 *  @brief 训练闭链的速度映射。
 *  @note 输出单位为 m/s 和 rad/s。
 */
#include "leg_speed.h"
#include "leg_position.h"

void leg_speed(double dr, double df, double rear, double front, double *dL, double *dp)
{
    if (!dL || !dp) return;
    double a, b;
    leg_jacobian(rear, front, &a, &b);
    *dL = a * (dr - df);
    *dp = df + b * (dr - df);
}
