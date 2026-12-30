#include "uds.h"
#include <string.h>

#define S3_MS 5000u
#define LOCK_MS 10000u
#define CONFIRM_AFTER 3u                    /* failed checks before a fault counts as confirmed */
enum { NRC_SERVICE = 0x11, NRC_SUBFUNCTION = 0x12, NRC_LENGTH = 0x13, NRC_CONDITIONS = 0x22, NRC_SEQUENCE = 0x24, NRC_RANGE = 0x31,
       NRC_SECURITY = 0x33, NRC_INVALID_KEY = 0x35, NRC_ATTEMPTS = 0x36, NRC_DELAY = 0x37, NRC_SERVICE_IN_SESSION = 0x7F };

void uds_init(uds_t *u, const uds_did_t *dids, uint8_t n_dids, const uint32_t *codes, uint8_t n_dtc, uint32_t seed)
{
    memset(u, 0, sizeof *u);
    u->dids = dids; u->n_dids = n_dids; u->session = UDS_DEFAULT; u->rnd = seed | 1u;
    u->n_dtc = n_dtc < UDS_DTCS ? n_dtc : (uint8_t)UDS_DTCS;
    for (uint8_t k = 0; k < u->n_dtc; k++) u->dtc[k].code = codes[k];
}

uint32_t uds_key(uint32_t seed) { seed ^= 0x5A3C96E1u; return (seed << 7 | seed >> 25) + 0x1F2E3D4Cu; }

static void to_default(uds_t *u) { u->session = UDS_DEFAULT; u->unlocked = 0; u->seed_sent = 0; }

void uds_poll(uds_t *u, uint32_t now) { if (u->session != UDS_DEFAULT && now - u->last_request > S3_MS) to_default(u); }

void uds_fault(uds_t *u, uint32_t code, int failed)
{
    for (uint8_t k = 0; k < u->n_dtc; k++) {
        uds_dtc_t *d = &u->dtc[k];
        if (d->code != code) continue;
        if (failed) {
            d->status |= DTC_FAILED | DTC_PENDING;
            if (d->count < CONFIRM_AFTER && ++d->count == CONFIRM_AFTER) d->status |= DTC_CONFIRMED;
        } else { d->status &= (uint8_t)~DTC_FAILED; if (d->count < CONFIRM_AFTER) d->count = 0; }
    }
}

static uint16_t nrc(uint8_t *r, uint8_t sid, uint8_t code) { r[0] = 0x7F; r[1] = sid; r[2] = code; return 3; }
static const uds_did_t *find(const uds_t *u, uint16_t id)
{
    for (uint8_t k = 0; k < u->n_dids; k++) if (u->dids[k].id == id) return &u->dids[k];
    return 0;
}

static uint16_t session_control(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r)
{
    if (n != 2u) return nrc(r, q[0], NRC_LENGTH);
    uint8_t s = q[1] & 0x7Fu;
    if (s != UDS_DEFAULT && s != UDS_EXTENDED) return nrc(r, q[0], NRC_SUBFUNCTION);
    to_default(u); u->session = s;
    static const uint8_t timing[4] = { 0x00, 0x32, 0x01, 0xF4 };    /* P2 = 50 ms, P2* = 5000 ms */
    r[0] = 0x50; r[1] = s; memcpy(r + 2, timing, 4);
    return 6;
}

static uint16_t read_data(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r)
{
    if (n < 3u || (n & 1u) == 0u) return nrc(r, q[0], NRC_LENGTH);
    uint16_t len = 1; r[0] = 0x62;
    for (uint16_t k = 1; k < n; k = (uint16_t)(k + 2u)) {           /* unknown identifiers are left out, unless none is known */
        const uds_did_t *d = find(u, (uint16_t)(q[k] << 8 | q[k + 1]));
        if (!d || !d->read) continue;
        if (d->secured && !u->unlocked) return nrc(r, q[0], NRC_SECURITY);
        if (len + 2u + d->len > UDS_MAX) return nrc(r, q[0], 0x14); /* answer too long */
        r[len] = q[k]; r[len + 1] = q[k + 1]; d->read(r + len + 2);
        len = (uint16_t)(len + 2u + d->len);
    }
    return len > 1u ? len : nrc(r, q[0], NRC_RANGE);
}

static uint16_t write_data(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r)
{
    if (u->session == UDS_DEFAULT) return nrc(r, q[0], NRC_SERVICE_IN_SESSION);
    if (n < 4u) return nrc(r, q[0], NRC_LENGTH);
    const uds_did_t *d = find(u, (uint16_t)(q[1] << 8 | q[2]));
    if (!d || !d->write) return nrc(r, q[0], NRC_RANGE);
    if (n != 3u + d->len) return nrc(r, q[0], NRC_LENGTH);
    if (!u->unlocked) return nrc(r, q[0], NRC_SECURITY);
    if (!d->write(q + 3)) return nrc(r, q[0], NRC_RANGE);
    r[0] = 0x6E; r[1] = q[1]; r[2] = q[2];
    return 3;
}

static uint16_t security(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r, uint32_t now)
{
    if (u->session == UDS_DEFAULT) return nrc(r, q[0], NRC_SERVICE_IN_SESSION);
    if (n < 2u) return nrc(r, q[0], NRC_LENGTH);
    uint8_t sub = q[1] & 0x7Fu;
    if (sub == 1u) {
        if (n != 2u) return nrc(r, q[0], NRC_LENGTH);
        if (u->wrong_keys >= 3u) {
            if ((int32_t)(now - u->locked_until) < 0) return nrc(r, q[0], NRC_DELAY);
            u->wrong_keys = 2;                              /* one more attempt after the delay */
        }
        u->rnd ^= u->rnd << 13; u->rnd ^= u->rnd >> 17; u->rnd ^= u->rnd << 5;
        u->seed = u->unlocked ? 0u : (u->rnd ^ now) | 1u; u->seed_sent = !u->unlocked;
        r[0] = 0x67; r[1] = 1; for (int k = 0; k < 4; k++) r[2 + k] = (uint8_t)(u->seed >> (24 - 8 * k));
        return 6;
    }
    if (sub == 2u) {
        if (n != 6u) return nrc(r, q[0], NRC_LENGTH);
        if (!u->seed_sent) return nrc(r, q[0], NRC_SEQUENCE);
        uint32_t key = (uint32_t)q[2] << 24 | (uint32_t)q[3] << 16 | (uint32_t)q[4] << 8 | q[5];
        u->seed_sent = 0;                                   /* every seed works once */
        if (key != uds_key(u->seed)) {
            if (++u->wrong_keys >= 3u) { u->locked_until = now + LOCK_MS; return nrc(r, q[0], NRC_ATTEMPTS); }
            return nrc(r, q[0], NRC_INVALID_KEY);
        }
        u->unlocked = 1; u->wrong_keys = 0; r[0] = 0x67; r[1] = 2;
        return 2;
    }
    return nrc(r, q[0], NRC_SUBFUNCTION);
}

static uint16_t read_dtc(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r)
{
    if (n < 2u) return nrc(r, q[0], NRC_LENGTH);
    uint8_t sub = q[1] & 0x7Fu;
    if (sub != 1u && sub != 2u) return nrc(r, q[0], NRC_SUBFUNCTION);
    if (n != 3u) return nrc(r, q[0], NRC_LENGTH);
    uint16_t len = 3, count = 0; r[0] = 0x59; r[1] = sub; r[2] = DTC_MASK;
    for (uint8_t k = 0; k < u->n_dtc; k++) {
        const uds_dtc_t *d = &u->dtc[k];
        if (!(d->status & q[2] & DTC_MASK)) continue;
        count++;
        if (sub == 2u) { r[len] = (uint8_t)(d->code >> 16); r[len + 1] = (uint8_t)(d->code >> 8); r[len + 2] = (uint8_t)d->code; r[len + 3] = d->status; len = (uint16_t)(len + 4u); }
    }
    if (sub == 1u) { r[3] = 0x01; r[4] = (uint8_t)(count >> 8); r[5] = (uint8_t)count; len = 6; }     /* format ISO 14229-1 */
    return len;
}

static uint16_t clear_dtc(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r)
{
    if (n != 4u) return nrc(r, q[0], NRC_LENGTH);
    uint32_t group = (uint32_t)q[1] << 16 | (uint32_t)q[2] << 8 | q[3]; int hit = group == 0xFFFFFFu;
    for (uint8_t k = 0; k < u->n_dtc; k++) if (group == 0xFFFFFFu || u->dtc[k].code == group) { u->dtc[k].status = 0; u->dtc[k].count = 0; hit = 1; }
    if (!hit) return nrc(r, q[0], NRC_RANGE);
    r[0] = 0x54;
    return 1;
}

uint16_t uds_request(uds_t *u, const uint8_t *q, uint16_t n, uint8_t *r, uint32_t now)
{
    if (n == 0u) return 0;
    uds_poll(u, now); u->last_request = now;
    uint16_t len; int has_sub = 1;
    switch (q[0]) {
    case 0x10: len = session_control(u, q, n, r); break;
    case 0x11:
        if (n != 2u) len = nrc(r, q[0], NRC_LENGTH);
        else if ((q[1] & 0x7Fu) != 1u) len = nrc(r, q[0], NRC_SUBFUNCTION);
        else { u->reset_request = 1; r[0] = 0x51; r[1] = 1; len = 2; }
        break;
    case 0x14: len = clear_dtc(u, q, n, r); has_sub = 0; break;
    case 0x19: len = read_dtc(u, q, n, r); break;
    case 0x22: len = read_data(u, q, n, r); has_sub = 0; break;
    case 0x27: len = security(u, q, n, r, now); break;
    case 0x2E: len = write_data(u, q, n, r); has_sub = 0; break;
    case 0x3E:
        if (n != 2u) len = nrc(r, q[0], NRC_LENGTH);
        else if ((q[1] & 0x7Fu) != 0u) len = nrc(r, q[0], NRC_SUBFUNCTION);
        else { r[0] = 0x7E; r[1] = 0; len = 2; }
        break;
    default: len = nrc(r, q[0], NRC_SERVICE); has_sub = 0; break;
    }
    if (has_sub && n >= 2u && (q[1] & 0x80u) && r[0] != 0x7Fu) return 0;       /* "suppress positive response" */
    return len;
}
