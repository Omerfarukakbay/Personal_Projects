/* The unmodified firmware files behind a small C interface for the tests on the PC. */
#include "isotp.h"
#include "uds.h"
#include <string.h>
static isotp_t tp; static uds_t uds; static uint8_t q[256][8]; static uint8_t qh, qt; static int space = -1;   /* free mailboxes, -1 = always one free */
static uint8_t limit[2] = { 0x01, 0x2C }; static uint8_t resp[UDS_MAX];
static int put(void *u, const uint8_t d[8]) { (void)u; if (space == 0) return 0; if (space > 0) space--; memcpy(q[qh++], d, 8); return 1; }
static void rd_vin(uint8_t *o) { memcpy(o, "VIBE0CAN0ECU0LAB1", 17); }
static void rd_speed(uint8_t *o) { o[0] = 0x07; o[1] = 0x76; }
static void rd_limit(uint8_t *o) { memcpy(o, limit, 2); }
static int  wr_limit(const uint8_t *i) { unsigned v = (unsigned)i[0] << 8 | i[1]; if (v > 400u) return 0; memcpy(limit, i, 2); return 1; }
static void rd_secret(uint8_t *o) { memset(o, 0x42, 4); }
static const uds_did_t dids[] = { { 0xF190, 17, 0, rd_vin, 0 }, { 0x0100, 2, 0, rd_speed, 0 }, { 0x0200, 2, 0, rd_limit, wr_limit }, { 0x0300, 4, 1, rd_secret, 0 } };
static const uint32_t codes[] = { 0xC10000, 0x050011, 0x050162 };
void ecu_init(int bs, int st) { isotp_init(&tp, put, 0); tp.block_size = (uint8_t)bs; tp.st_min = (uint8_t)st; uds_init(&uds, dids, 4, codes, 3, 12345); qh = qt = 0; space = -1; }
void ecu_space(int n) { space = n; }
void ecu_frame(const uint8_t *d, int n, uint32_t now) { isotp_frame(&tp, d, (uint8_t)n, now); }
int  ecu_out(uint8_t *d) { if (qh == qt) return 0; memcpy(d, q[qt++], 8); return 1; }
void ecu_poll(uint32_t now, int with_uds) { isotp_poll(&tp, now); if (with_uds) { uds_poll(&uds, now); if (tp.rx_ready && !isotp_sending(&tp)) { uint16_t n = uds_request(&uds, tp.rx, tp.rx_len, resp, now); tp.rx_ready = 0; if (n) isotp_send(&tp, resp, n, now); } } }
int  tp_send(const uint8_t *d, int n, uint32_t now) { return isotp_send(&tp, d, (uint16_t)n, now); }
int  tp_recv(uint8_t *d) { if (!tp.rx_ready) return -1; memcpy(d, tp.rx, tp.rx_len); tp.rx_ready = 0; return tp.rx_len; }
int  tp_error(void) { int e = tp.error; tp.error = 0; return e; }
int  tp_busy(void) { return isotp_sending(&tp); }
void ecu_fault(uint32_t c, int f) { uds_fault(&uds, c, f); }
int  ecu_raw(const uint8_t *r, int n, uint8_t *o, uint32_t now) { return uds_request(&uds, r, (uint16_t)n, o, now); }
int  ecu_session(void) { return uds.session; }
uint32_t ecu_key(uint32_t s) { return uds_key(s); }
