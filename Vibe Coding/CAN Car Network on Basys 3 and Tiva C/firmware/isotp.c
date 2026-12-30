#include "isotp.h"
#include <string.h>

#define T_FC 1000u                          /* ms to wait for a flow control frame (N_Bs) */
#define T_CF 1000u                          /* ms to wait for a consecutive frame (N_Cr) */
#define MAX_WAITS 10u
#define PAD 0xCCu
enum { TX_IDLE, TX_SINGLE, TX_FIRST, TX_WAIT_FC, TX_CONSECUTIVE };
enum { FC_CTS, FC_WAIT, FC_OVERFLOW };

void isotp_init(isotp_t *c, isotp_send_fn send, void *user)
{
    memset(c, 0, sizeof *c);
    c->send = send; c->user = user; c->block_size = 8; c->st_min = 0;
}

static void rx_fail(isotp_t *c, isotp_error_t e) { c->error = e; c->rx_active = 0; }
static void tx_fail(isotp_t *c, isotp_error_t e) { c->error = e; c->tx_state = TX_IDLE; }

static uint32_t gap_ms(uint8_t st)          /* STmin: 0..127 ms, F1..F9 = 100..900 us, everything else counts as 127 ms */
{
    if (st <= 0x7Fu) return st;
    return (st >= 0xF1u && st <= 0xF9u) ? 1u : 127u;
}

static void on_flow_control(isotp_t *c, const uint8_t *d, uint8_t dlc, uint32_t now)
{
    if (c->tx_state != TX_WAIT_FC || dlc < 3u) return;
    switch (d[0] & 0x0Fu) {
    case FC_CTS:
        c->tx_bs = d[1]; c->tx_block = 0; c->tx_gap = gap_ms(d[2]); c->tx_waits = 0;
        c->tx_time = now - c->tx_gap;       /* the first frame may leave at once */
        c->tx_state = TX_CONSECUTIVE; break;
    case FC_WAIT:
        if (++c->tx_waits > MAX_WAITS) tx_fail(c, ISOTP_TOO_MANY_WAITS); else c->tx_time = now;
        break;
    case FC_OVERFLOW: tx_fail(c, ISOTP_OVERFLOW); break;
    default: tx_fail(c, ISOTP_BAD_FC); break;
    }
}

void isotp_frame(isotp_t *c, const uint8_t *d, uint8_t dlc, uint32_t now)
{
    if (dlc == 0u || dlc > 8u) return;
    switch (d[0] >> 4) {
    case 0: {                               /* single frame; it also ends an unfinished message */
        uint8_t n = d[0] & 0x0Fu;
        if (n == 0u || n > 7u || n + 1u > dlc) return;
        if (c->rx_ready) return;            /* the last message has not been read yet */
        c->rx_active = 0; memcpy(c->rx, d + 1, n); c->rx_len = n; c->rx_ready = 1;
        break; }
    case 1: {                               /* first frame */
        uint16_t n = (uint16_t)((d[0] & 0x0Fu) << 8 | d[1]);
        if (dlc != 8u || n < 8u || c->rx_ready) return;
        if (n > ISOTP_MAX) { c->error = ISOTP_OVERFLOW; c->rx_active = 0; c->fc_pending = FC_OVERFLOW + 1u; break; }
        memcpy(c->rx, d + 2, 6); c->rx_len = n; c->rx_pos = 6; c->rx_sn = 1; c->rx_block = 0;
        c->rx_active = 1; c->rx_time = now; c->fc_pending = FC_CTS + 1u;
        break; }
    case 2: {                               /* consecutive frame */
        if (!c->rx_active) return;
        uint16_t left = (uint16_t)(c->rx_len - c->rx_pos), n = left < 7u ? left : 7u;
        if ((d[0] & 0x0Fu) != c->rx_sn) { rx_fail(c, ISOTP_WRONG_SEQUENCE); return; }
        if (n + 1u > dlc) return;
        memcpy(c->rx + c->rx_pos, d + 1, n); c->rx_pos = (uint16_t)(c->rx_pos + n);
        c->rx_sn = (c->rx_sn + 1u) & 0x0Fu; c->rx_time = now;
        if (c->rx_pos == c->rx_len) { c->rx_active = 0; c->rx_ready = 1; }
        else if (c->block_size != 0u && ++c->rx_block == c->block_size) { c->rx_block = 0; c->fc_pending = FC_CTS + 1u; }
        break; }
    case 3: on_flow_control(c, d, dlc, now); break;
    default: break;
    }
}

isotp_result_t isotp_send(isotp_t *c, const uint8_t *data, uint16_t len, uint32_t now)
{
    if (c->tx_state != TX_IDLE) return ISOTP_BUSY;
    if (len == 0u || len > ISOTP_MAX) return ISOTP_TOO_LONG;
    memcpy(c->tx, data, len); c->tx_len = len; c->tx_pos = 0;
    c->tx_state = len <= 7u ? TX_SINGLE : TX_FIRST;
    isotp_poll(c, now);
    return ISOTP_OK;
}

int isotp_sending(const isotp_t *c) { return c->tx_state != TX_IDLE; }

void isotp_poll(isotp_t *c, uint32_t now)
{
    uint8_t f[8];
    if (c->rx_active && !c->fc_pending && now - c->rx_time > T_CF) rx_fail(c, ISOTP_TIMEOUT_CF);
    if (c->fc_pending) {
        memset(f, PAD, 8); f[0] = (uint8_t)(0x30u | (c->fc_pending - 1u)); f[1] = c->block_size; f[2] = c->st_min;
        if (c->send(c->user, f)) { c->fc_pending = 0; c->rx_time = now; }
    }
    switch (c->tx_state) {
    case TX_SINGLE:
        memset(f, PAD, 8); f[0] = (uint8_t)c->tx_len; memcpy(f + 1, c->tx, c->tx_len);
        if (c->send(c->user, f)) c->tx_state = TX_IDLE;
        break;
    case TX_FIRST:
        f[0] = (uint8_t)(0x10u | c->tx_len >> 8); f[1] = (uint8_t)c->tx_len; memcpy(f + 2, c->tx, 6);
        if (c->send(c->user, f)) { c->tx_pos = 6; c->tx_sn = 1; c->tx_waits = 0; c->tx_time = now; c->tx_state = TX_WAIT_FC; }
        break;
    case TX_WAIT_FC:
        if (now - c->tx_time > T_FC) tx_fail(c, ISOTP_TIMEOUT_FC);
        break;
    case TX_CONSECUTIVE:
        while (c->tx_state == TX_CONSECUTIVE && now - c->tx_time >= c->tx_gap) {
            uint16_t left = (uint16_t)(c->tx_len - c->tx_pos), n = left < 7u ? left : 7u;
            memset(f, PAD, 8); f[0] = (uint8_t)(0x20u | c->tx_sn); memcpy(f + 1, c->tx + c->tx_pos, n);
            if (!c->send(c->user, f)) return;
            c->tx_pos = (uint16_t)(c->tx_pos + n); c->tx_sn = (c->tx_sn + 1u) & 0x0Fu; c->tx_time = now;
            if (c->tx_pos == c->tx_len) c->tx_state = TX_IDLE;
            else if (c->tx_bs != 0u && ++c->tx_block == c->tx_bs) c->tx_state = TX_WAIT_FC;
            if (c->tx_gap != 0u) break;
        }
        break;
    default: break;
    }
}
