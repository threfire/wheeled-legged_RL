/** @file leg_force.c
 *  @brief 通过速度雅可比转置计算髋力矩。
 *  @note 输入为伸腿力 N 和极角力矩 Nm，输出顺序为后电机 phi4、前电机 phi1。
 */
#include "leg_force.h"
#include "leg_position.h"

void leg_force(double F, double Tp, double rear, double front, double T[2])
{
    if (!T) return;
    double a, b;
    leg_jacobian(rear, front, &a, &b);
    T[0] = -a * F + (1.0 - b) * Tp;
    T[1] = a * F + b * Tp;
}
