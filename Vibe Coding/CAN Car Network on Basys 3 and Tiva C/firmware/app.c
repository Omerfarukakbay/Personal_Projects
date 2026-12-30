#include "app.h"
#include <string.h>
#define CHECK_MS 50u                         /* one self-check per message in this time */
#define LOST_ENGINE 50u                      /* ms: five missing messages */
#define LOST_BRAKES 100u
#define BAD_LIMIT 3u                         /* so many wrong messages in a row: value not valid any more */
#define GOOD_LIMIT 3u                        /* so many good ones: valid again */
#define HYSTERESIS 200u                      /* 2 km/h */
const uint32_t app_dtcs[APP_N_DTC] = { DTC_LOST_ENGINE, DTC_LOST_BRAKES, DTC_BAD_ENGINE, DTC_BAD_BRAKES, DTC_BUS_OFF };

uint8_t app_crc8(uint8_t c, const uint8_t *d, uint32_t n)
{
    while (n--) { c ^= *d++; for (int k = 0; k < 8; k++) c = (uint8_t)((c & 0x80u) ? c << 1 ^ 0x1D : c << 1); }
    return c;
}

void app_init(app_t *a, uint16_t limit, uint32_t now) { memset(a, 0, sizeof *a); a->limit = limit; a->engine.last = a->brakes.last = a->check = now; }

static void signal(signal_t *s, uint8_t id, const uint8_t *d, uint8_t dlc, uint32_t now)
{
    s->last = now;
    uint8_t c = d[6] & 0x0Fu;
    int ok = dlc == 8u && (uint8_t)~app_crc8(app_crc8(0xFFu, &id, 1), d, 7) == d[7];
    if (ok) {                                /* the counter may skip one lost message, but it must not stand still */
        uint8_t step = (uint8_t)((c - s->counter) & 0x0Fu);
        if (s->seen && (step == 0u || step > 2u)) ok = 0;
        s->counter = c; s->seen = 1;
    }
    if (ok) {
        s->value = (uint16_t)(d[0] << 8 | d[1]); s->bad = 0;
        if (s->good < GOOD_LIMIT && ++s->good == GOOD_LIMIT) s->valid = 1;
    } else {
        s->good = 0; if (s->bad < BAD_LIMIT && ++s->bad == BAD_LIMIT) s->valid = 0;
    }
}

void app_frame(app_t *a, uint16_t id, const uint8_t *d, uint8_t dlc, uint32_t now)
{
    if (id == ID_ENGINE) signal(&a->engine, 0xC0u, d, dlc, now);
    else if (id == ID_BRAKES) signal(&a->brakes, 0xA0u, d, dlc, now);
}

static void lost(signal_t *s) { s->valid = 0; s->good = 0; s->seen = 0; s->bad = 0; }

void app_check(app_t *a, uds_t *u, int bus_ok, uint32_t now)
{
    if (!bus_ok) {                           /* we hear nothing: trust no value, but do not blame the others */
        lost(&a->engine); lost(&a->brakes); a->engine.last = a->brakes.last = a->check = now; a->warning = 0;
        return;
    }
    int le = now - a->engine.last > LOST_ENGINE, lb = now - a->brakes.last > LOST_BRAKES;
    if (le) lost(&a->engine);
    if (lb) lost(&a->brakes);
    if (now - a->check >= CHECK_MS) {
        a->check = now;
        uds_fault(u, DTC_LOST_ENGINE, le); uds_fault(u, DTC_LOST_BRAKES, lb);
        if (!le) uds_fault(u, DTC_BAD_ENGINE, a->engine.bad == BAD_LIMIT);
        if (!lb) uds_fault(u, DTC_BAD_BRAKES, a->brakes.bad == BAD_LIMIT);
    }
    uint32_t limit = a->limit * 100u;
    if (!a->brakes.valid) a->warning = 0;    /* without a trustworthy speed there is no warning, the status says "not valid" */
    else if (a->brakes.value > limit) a->warning = 1;
    else if (a->brakes.value + HYSTERESIS < limit) a->warning = 0;
}

void app_status(app_t *a, uint8_t o[8])
{
    static const uint8_t id = 0xA0u ^ 0x02u;                   /* 0x2A0: both identifier bytes, so that it differs from 0x1A0 */
    o[0] = (uint8_t)(a->warning | a->brakes.valid << 1 | a->engine.valid << 2);
    o[1] = (uint8_t)(a->brakes.value >> 8); o[2] = (uint8_t)a->brakes.value;
    o[3] = (uint8_t)(a->limit >> 8); o[4] = (uint8_t)a->limit; o[5] = 0;
    o[6] = a->counter; a->counter = (a->counter + 1u) & 0x0Fu;
    o[7] = (uint8_t)~app_crc8(app_crc8(0xFFu, &id, 1), o, 7);
}
