#include "control.h"
#include <math.h>

/* ---- nominal motor and sensor constants (see host/hil/params.py) ---- */
#define T_I       1.0e-4f                 /* s, current-loop period */
#define T_W       1.0e-3f                 /* s, speed-loop period */
#define MOT_R     1.0f                    /* ohm */
#define MOT_K     0.05f                   /* V s/rad */
#define MOT_JK    4.0e-4f                 /* J/K: A per rad/s^2, acceleration feed-forward */
#define ADC_A     (32.0f / 2048.0f)       /* A per ADC code */
#define CNT_RAD   1.5339807878856412e-3f  /* rad per encoder count */
#define RAD_CNT   651.8986469044033f

#ifndef WN_ENC
#define WN_ENC    2000.0f                 /* rad/s, encoder tracking loop */
#endif
#ifndef REF_LAG
#define REF_LAG   2.2e-3f                 /* s, reference-to-measured-speed delay */
#endif

/* ---- supervision limits ---- */
#define OC_AMPS      16.0f                /* 3 samples in a row */
#define OV_SPEED     520.0f               /* rad/s */
#define UV_MV        16000u
#define EMF_DIFF     40.0f                /* rad/s between encoder and back-EMF speed ... */
#define EMF_DIFF_A   8.0f                 /* ... plus this per ampere: R is only known to about 40 % */
#define EMF_TICKS    80u                  /* 8 ms net above the limit */
#define STILL_TICKS  50u                  /* 5 ms without encoder movement */
#define STALL_TICKS  2500u                /* 250 ms at the current limit without moving */
#define CALIB_TICKS  64u
#define CALIB_MAX_A  0.75f

static float clampf(float x, float lim) { return x > lim ? lim : (x < -lim ? -lim : x); }
static float absf(float x) { return x < 0.0f ? -x : x; }

void ctrl_init(ctrl_t *c)
{
    *c = (ctrl_t){0};
    c->kp_i = 1.75f;   c->ki_i = 3500.0f;       /* 3500 rad/s, cancels the R-L pole */
    c->kp_w = 0.20f;   c->ki_w = 25.0f;         /* 500 rad/s, zero at 125 rad/s */
    c->kp_pos = 60.0f;
    c->i_max = 10.0f;  c->w_max = 400.0f;  c->acc_max = 8000.0f;
    c->mode = MODE_SPEED;
}

static void loops_reset(ctrl_t *c)
{
    c->i_int = c->w_int = c->i_ref = 0.0f;
    c->v1 = c->v2 = 0.0f;
    c->w_ref = c->w_cmp = c->w;
    c->prof_base = c->cnt; c->prof_p = 0.0f; c->prof_v = 0.0f;
    c->w_filt = c->emf_filt = c->w; c->i_filt = 0.0f;
    c->t_emf = c->t_stall = c->t_oc = c->t_mark = 0;
    c->cnt_mark = c->cnt; c->moved = 1;
    c->div = 0;
}

int ctrl_param(ctrl_t *c, int id, float v)
{
    switch (id) {
    case P_RESET:   ctrl_init(c); break;
    case P_ENABLE:  c->enable = v != 0.0f; break;
    case P_CLEAR:   if (c->state == ST_FAULT) { c->faults = 0; c->enable = 0; c->state = ST_IDLE; } break;
    case P_MODE:
        if (v < 0.0f || v > 2.0f) return 0;
        c->mode = (ctrl_mode_t)(int)v; c->target = 0.0f; loops_reset(c); break;
    case P_TARGET:  c->target = v; break;       /* A, rad/s or rad */
    case P_KP_I:    c->kp_i = v; break;
    case P_KI_I:    c->ki_i = v; break;
    case P_KP_W:    c->kp_w = v; break;
    case P_KI_W:    c->ki_w = v; break;
    case P_KP_POS:  c->kp_pos = v; break;
    case P_I_MAX:   c->i_max = v; break;
    case P_W_MAX:   c->w_max = v; break;
    case P_ACC_MAX: c->acc_max = v; break;
    default: return 0;
    }
    return 1;
}

/* Second-order tracking loop: far less speed ripple than differencing counts.
 * Works on the difference in counts, so precision does not decay with distance. */
static void encoder_update(ctrl_t *c, uint16_t pos)
{
    const float wn = WN_ENC;                    /* rad/s */
    if (!c->started) { c->started = 1; c->pos_last = pos; }
    c->cnt += (int16_t)(uint16_t)(pos - c->pos_last);
    c->pos_last = pos;

    float err = (float)(c->cnt - c->est_i) - c->est_f;
    c->w_cps += wn * wn * T_I * err;
    c->est_f += T_I * (c->w_cps + 2.0f * wn * err);
    int32_t whole = (int32_t)c->est_f;
    c->est_i += whole;
    c->est_f -= (float)whole;
    c->w = c->w_cps * CNT_RAD;
}

/* Trapezoidal position profile (1 kHz); returns the speed feed-forward in counts/s */
static float profile_step(ctrl_t *c)
{
    float goal = c->target * RAD_CNT;
    float vmax = c->w_max * 0.8f * RAD_CNT, acc = c->acc_max * 0.5f * RAD_CNT;
    float d = goal - c->prof_p;
    float vlim = sqrtf(2.0f * acc * absf(d));    /* fastest speed that can still stop in time */
    if (vlim > vmax) vlim = vmax;
    if (vlim * T_W > absf(d)) vlim = absf(d) / T_W;
    float v = d < 0.0f ? -vlim : vlim;
    c->prof_v += clampf(v - c->prof_v, acc * T_W * 1.5f);
    c->prof_p += c->prof_v * T_W;
    return c->prof_v;
}

static void speed_loop(ctrl_t *c)
{
    if (c->mode == MODE_CURRENT) { c->i_ref = clampf(c->target, c->i_max); return; }

    float acc;                                   /* reference acceleration, rad/s^2 */
    if (c->mode == MODE_POSITION) {
        float v0 = c->prof_v;
        float ff = profile_step(c);
        acc = (ff - v0) * (CNT_RAD / T_W);
        int32_t whole = (int32_t)c->prof_p;
        float e = (float)(whole + c->prof_base - c->cnt) + (c->prof_p - (float)whole);
        c->w_ref = clampf((ff + c->kp_pos * e) * CNT_RAD, c->w_max);
    } else {
        float dw = clampf(clampf(c->target, c->w_max) - c->w_ref, c->acc_max * T_W);
        c->w_ref += dw;
        acc = dw / T_W;
    }
    /* Measured speed follows the reference late (tracking loop 2/wn, then current loop and PWM).
     * In speed mode compare against an equally late reference, otherwise the integrator winds
     * up on that lag during every ramp and the speed overshoots. */
    if (c->mode == MODE_SPEED) c->w_cmp += (T_W / (T_W + REF_LAG)) * (c->w_ref - c->w_cmp);
    else c->w_cmp = c->w_ref;
    float e = c->w_cmp - c->w;
    float u = c->kp_w * e + c->w_int + MOT_JK * acc;
    c->i_ref = clampf(u, c->i_max);
    if (u == c->i_ref || (u > 0.0f) != (e > 0.0f))   /* integrate unless pushing into the limit */
        c->w_int += c->ki_w * T_W * e;
}

static float current_loop(ctrl_t *c, float vbus)
{
    float vmax = 0.97f * vbus;
    float e = c->i_ref - c->i;
    float u = c->kp_i * e + c->i_int + MOT_K * c->w;  /* back-EMF feed-forward */
    float v = clampf(u, vmax);
    if (u == v || (u > 0.0f) != (e > 0.0f))
        c->i_int += c->ki_i * T_I * e;
    return v;
}

/* Plausibility checks. The back-EMF estimate gives a second opinion on the speed. */
static uint8_t supervise(ctrl_t *c, uint16_t vbus_mv)
{
    uint8_t f = 0;
    if (absf(c->i) > OC_AMPS) { if (++c->t_oc >= 3u) f |= FLT_OVERCURRENT; } else c->t_oc = 0;
    if (absf(c->w) > OV_SPEED) f |= FLT_OVERSPEED;
    if (vbus_mv < UV_MV) f |= FLT_UNDERVOLT;

    /* the voltage acting during the last period was computed two steps ago */
    float emf = (c->v2 - MOT_R * c->i) * (1.0f / MOT_K);
    c->emf_filt += 0.03f * (emf - c->emf_filt);
    c->w_filt   += 0.03f * (c->w - c->w_filt);
    c->i_filt   += 0.03f * (absf(c->i) - c->i_filt);

    /* Did the encoder move by more than a jitter in the last 5 ms? The time runs from the last real
     * movement: checking at fixed 5 ms marks named a broken encoder wrongly if it failed just after a mark. */
    int32_t d = c->cnt - c->cnt_mark;
    if (d > 2 || d < -2) { c->cnt_mark = c->cnt; c->t_mark = 0; }
    else if (c->t_mark < STILL_TICKS) c->t_mark++;
    c->moved = c->t_mark < STILL_TICKS;
    if (absf(c->emf_filt - c->w_filt) > EMF_DIFF + EMF_DIFF_A * c->i_filt) {
        if (++c->t_emf >= EMF_TICKS) f |= c->moved ? FLT_SENSOR : FLT_ENCODER;
    } else if (c->t_emf > 0u) c->t_emf--;        /* leaky: with a dead current sensor the loop
                                                  * oscillates and the mismatch crosses zero */

    if (!c->moved && absf(c->i_ref) >= 0.95f * c->i_max && c->i_max > 0.0f) {
        if (++c->t_stall >= STALL_TICKS) f |= FLT_STALL;
    } else c->t_stall = 0;
    return f;
}

void ctrl_trip(ctrl_t *c, uint8_t fault) { c->faults |= fault; c->state = ST_FAULT; }

drive_t ctrl_step(ctrl_t *c, const sense_t *s)
{
    drive_t out = {0, 0};
    encoder_update(c, s->pos);
    c->i = (float)s->iadc * ADC_A - c->i_off;
    float vbus = (float)s->vbus_mv * 0.001f;

    switch (c->state) {
    case ST_IDLE:
        c->i_ref = 0.0f;
        if (c->enable) { c->state = ST_CALIB; c->timer = 0; c->calib_sum = 0; }
        break;

    case ST_CALIB:                               /* bridge off: measure the sensor offset */
        c->calib_sum += s->iadc;
        if (++c->timer >= CALIB_TICKS) {
            float off = (float)c->calib_sum * (ADC_A / (float)CALIB_TICKS);
            if (absf(off) > CALIB_MAX_A) { c->faults |= FLT_CALIB; c->state = ST_FAULT; }
            else { c->i_off = off; loops_reset(c); c->state = ST_RUN; }
        }
        break;

    case ST_RUN: {
        if (!c->enable) { c->state = ST_IDLE; break; }
        uint8_t f = supervise(c, s->vbus_mv);
        if (f) { c->faults |= f; c->state = ST_FAULT; break; }
        if (c->div == 0) speed_loop(c);
        if (++c->div >= SPEED_DIV) c->div = 0;
        float v = current_loop(c, vbus);
        c->v2 = c->v1; c->v1 = v;
        out.duty = (int16_t)(int32_t)(v / vbus * 32767.0f);
        out.enable = 1;
        break; }

    case ST_FAULT:
        c->i_ref = 0.0f;
        break;                                   /* bridge stays open until cleared */
    }
    return out;
}
