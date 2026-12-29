/**
 * @file leg_position.c
 * @brief Holepassleg-v2 同轴闭链运动学，使用训练资产 model.json 的矢状面锚点。
 * @note 前后髋均相对机身绕 +Y 转动。机身系腿摆角为 phi0 - pi/2，前摆为负。
 */
#include "leg_position.h"
#include <math.h>

/* 大腿、膝到轮轴、两根等长主动短臂与两根等长闭链杆，单位 m。 */
static const double thigh = 0.210;
static const double calf = 0.248;
static const double ratio = 0.1134 / 0.135;
/* 零位下短臂夹角的一半、闭链底角、反向大腿的倾角和小腿相对反向大腿的夹角。 */
static const double half_span = 1.523478771427682;
static const double base_angle = 0.575243569429658;
static const double tilt = 0.033892195622424;
static const double bend = 0.527926007157502;
static const double pi = 3.141592653589793;

/* 先对差角解等腰闭链，再通过平行四边形将转角传到小腿。 */
static double leg_bend(double rear, double front, double *slope)
{
    double d = rear - front;
    if (d > pi) d -= 2.0 * pi;
    if (d < -pi) d += 2.0 * pi;
    double h = 0.5 * d;
    double u = ratio * sin(half_span + h);
    if (slope)
        *slope = 0.5 * (1.0 - ratio * cos(half_span + h) / sqrt(1.0 - u*u));
    return bend + h + acos(u) - base_angle;
}

void leg_position(double rear, double front, double *length, double *phi0)
{
    if (!length || !phi0) return;
    double b = leg_bend(rear, front, NULL);
    double x = calf * cos(b) - thigh;
    double y = calf * sin(b);
    *length = sqrt(x*x + y*y);
    *phi0 = remainder(front + tilt + atan2(y, x), 2.0*pi);
}

void leg_jacobian(double rear, double front, double *dl, double *dp)
{
    if (!dl || !dp) return;
    double slope;
    double b = leg_bend(rear, front, &slope);
    double c = cos(b);
    double l2 = thigh*thigh + calf*calf - 2.0*thigh*calf*c;
    *dl = slope * thigh * calf * sin(b) / sqrt(l2);
    *dp = slope * calf * (calf - thigh*c) / l2;
}

void JointToLeg(float rear, float front, float *length, float *phi0)
{
    if (!length || !phi0) return;
    double l, p;
    leg_position(rear, front, &l, &p);
    *length = (float)l;
    *phi0 = (float)p;
}

void LegToJoint(float length, float phi0, float *rear, float *front)
{
    if (!rear || !front) return;
    /* 仅逆解目标限制在训练范围，实测正解不截断。 */
    double l = length;
    if (l < 0.115) l = 0.115;
    if (l > 0.397) l = 0.397;
    double b = acos((thigh*thigh + calf*calf - l*l) / (2.0*thigh*calf));
    double a = b - bend + base_angle;
    double h = atan2(ratio*sin(half_span) - cos(a), sin(a) - ratio*cos(half_span));
    double q = phi0 - tilt - atan2(calf*sin(b), calf*cos(b) - thigh);
    *front = (float)remainder(q, 2.0*pi);
    *rear = (float)remainder(q + 2.0*h, 2.0*pi);
}
