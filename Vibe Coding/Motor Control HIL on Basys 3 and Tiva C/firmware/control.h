/* Cascaded motor controller: position -> speed -> current -> PWM duty.
 *
 * Pure C with no hardware access, so the same file runs on the Tiva C and, compiled for the
 * PC, in the software-in-the-loop tests. Single precision only and no fused multiply-add
 * (-ffp-contract=off), which makes both builds produce identical bits.
 */
#ifndef CONTROL_H
#define CONTROL_H
#include <stdint.h>

#define CTRL_HZ      10000          /* current loop */
#define SPEED_DIV    10             /* speed and position loops run at 1 kHz */

typedef enum { ST_IDLE, ST_CALIB, ST_RUN, ST_FAULT } state_t;
typedef enum { MODE_CURRENT, MODE_SPEED, MODE_POSITION } ctrl_mode_t;

enum {                              /* fault bits, latched until cleared */
    FLT_OVERCURRENT = 1 << 0,
    FLT_ENCODER     = 1 << 1,       /* back-EMF says the motor turns, the encoder does not */
    FLT_SENSOR      = 1 << 2,       /* current, voltage and speed do not fit together */
    FLT_STALL       = 1 << 3,
    FLT_UNDERVOLT   = 1 << 4,
    FLT_OVERSPEED   = 1 << 5,
    FLT_CALIB       = 1 << 6,       /* implausible current-sensor offset at start-up */
    FLT_LINK        = 1 << 7,       /* wired mode: host silent for too long */
};

/* Parameters that the host may write; the order is the parameter address */
typedef enum {
    P_RESET, P_ENABLE, P_CLEAR, P_MODE, P_TARGET,
    P_KP_I, P_KI_I, P_KP_W, P_KI_W, P_KP_POS,
    P_I_MAX, P_W_MAX, P_ACC_MAX, P_HW_MODE, P_COUNT
} param_t;

typedef struct { uint16_t pos; int16_t iadc; uint16_t vbus_mv; } sense_t;
typedef struct { int16_t duty; uint8_t enable; } drive_t;

typedef struct {
    /* configuration */
    float kp_i, ki_i, kp_w, ki_w, kp_pos, i_max, w_max, acc_max;
    float target;
    ctrl_mode_t mode;
    uint8_t enable;
    /* state machine */
    state_t state;
    uint8_t faults;
    uint16_t timer;
    int32_t calib_sum;
    float i_off;
    /* encoder tracking loop */
    uint8_t  started;
    uint16_t pos_last;
    int32_t  cnt, est_i;            /* measured and estimated position, whole counts */
    float    est_f, w_cps;          /* fraction of a count; speed in counts/s */
    /* loops */
    float w, i, i_ref, w_ref, w_cmp, i_int, w_int, v1, v2;
    float prof_p, prof_v;           /* position profile, counts and counts/s */
    int32_t prof_base;
    uint8_t div;
    /* supervision */
    float w_filt, emf_filt, i_filt;
    int32_t cnt_mark;
    uint16_t t_emf, t_stall, t_oc, t_mark;
    uint8_t moved;
} ctrl_t;

void    ctrl_init(ctrl_t *c);
int     ctrl_param(ctrl_t *c, int id, float v);      /* 1 if the parameter exists */
void    ctrl_trip(ctrl_t *c, uint8_t fault);         /* external fault, e.g. FLT_LINK */
drive_t ctrl_step(ctrl_t *c, const sense_t *s);      /* call every 100 us */
#endif
