/* Control unit on the EK-TM4C123GXL LaunchPad, bare metal at 80 MHz. Its only connection to the world is the CAN bus.
 *
 * The board stands in Pmod JC of the Basys 3 (motor project, position 1). Two cables on its upper header join
 * PB5 (CAN0Tx) to PD1 and PB4 (CAN0Rx) to PD0; PD1 = PB7 = JC9 and PD0 = PB6 = JC8 reach the FPGA.
 * PB6, PB7, PD0, PD1 and the pins on supply contacts (PC4, PF0, PB3, PE0) must stay inputs. */
#include <string.h>
#include "tm4c.h"
#include "can.h"
#include "isotp.h"
#include "uds.h"
#include "app.h"

#define F_CPU 80000000u
#define BOX_STATUS 0u                       /* the lowest mailbox is sent first */
#define BOX_ANSWER 1u                       /* one mailbox only, so the frames of an answer keep their order */
#define LIMIT_MAX 250u
#define BUS_OFF_PAUSE 50u                   /* ms before we come back */

static volatile uint32_t ms;
void SysTick_Handler(void) { ms++; }
static app_t app; static uds_t uds; static isotp_t tp; static uint8_t answer[UDS_MAX];
static uint32_t loop_max;

/* ---------------------------------------------------------------- memory that survives a reset */
static struct { uint32_t magic; uint16_t limit, resets; uds_dtc_t dtc[UDS_DTCS]; uint8_t crc; } keep __attribute__((section(".noinit")));
static uint8_t keep_crc(void) { return app_crc8(0x5Au, (const uint8_t *)&keep, (uint32_t)((const uint8_t *)&keep.crc - (const uint8_t *)&keep)); }
static void keep_store(void) { keep.limit = app.limit; memcpy(keep.dtc, uds.dtc, sizeof keep.dtc); keep.crc = keep_crc(); }

/* ---------------------------------------------------------------- data identifiers */
static void p16(uint8_t *o, uint32_t v) { o[0] = (uint8_t)(v >> 8); o[1] = (uint8_t)v; }
static void p32(uint8_t *o, uint32_t v) { p16(o, v >> 16); p16(o + 2, v); }
static void rd_vin(uint8_t *o) { memcpy(o, "VIBE0CAN0ECU0LAB1", 17); }
static void rd_version(uint8_t *o) { memcpy(o, "ECU 1.0 ", 8); }
static void rd_speed(uint8_t *o) { p16(o, app.brakes.valid ? app.brakes.value : 0xFFFFu); }
static void rd_rpm(uint8_t *o) { p16(o, app.engine.valid ? app.engine.value : 0xFFFFu); }
static void rd_limit(uint8_t *o) { p16(o, app.limit); }
static int  wr_limit(const uint8_t *i) { uint32_t v = (uint32_t)i[0] << 8 | i[1]; if (v < 10u || v > LIMIT_MAX) return 0; app.limit = (uint16_t)v; return 1; }
static void rd_can(uint8_t *o)
{
    uint32_t e = can_error_counters();
    p32(o, can_stats.received); p32(o + 4, can_stats.sent); p16(o + 8, can_stats.overrun); p16(o + 10, can_stats.bus_off);
    o[12] = (uint8_t)e; o[13] = (uint8_t)(e >> 8 & 0x7Fu);
    for (uint32_t k = 1; k <= 6u; k++) p16(o + 12 + 2u * k, can_stats.last_error[k]);     /* stuff, form, acknowledge, bit 1, bit 0, CRC */
}
static void rd_time(uint8_t *o) { p32(o, ms); p16(o + 4, can_stats.isr_cycles); p32(o + 6, loop_max); p16(o + 10, keep.resets); }
static const uds_did_t dids[] = {
    { 0xF190, 17, 0, rd_vin, 0 }, { 0xF195, 8, 0, rd_version, 0 }, { 0x0100, 2, 0, rd_speed, 0 }, { 0x0101, 2, 0, rd_rpm, 0 },
    { 0x0200, 2, 0, rd_limit, wr_limit }, { 0x0110, 26, 0, rd_can, 0 }, { 0x0111, 12, 0, rd_time, 0 },
};

static int send_answer(void *user, const uint8_t d[8]) { (void)user; return can_send(BOX_ANSWER, ID_ANSWER, d, 8); }

/* ---------------------------------------------------------------- start-up */
static void clock_80mhz(void)
{
    SYSCTL_RCC2 |= 0x80000000u;                 /* use RCC2 */
    SYSCTL_RCC2 |= 0x00000800u;                 /* bypass the PLL while it changes */
    SYSCTL_RCC = (SYSCTL_RCC & ~0x000007C0u) | 0x00000540u;       /* 16 MHz crystal */
    SYSCTL_RCC2 &= ~0x00000070u;                /* main oscillator: CAN needs an exact clock */
    SYSCTL_RCC2 &= ~0x00002000u;                /* PLL on */
    SYSCTL_RCC2 = (SYSCTL_RCC2 & ~0x1FC00000u) | 0x40000000u | (4u << 22);  /* 400 MHz / 5 */
    while (!(SYSCTL_RIS & 0x40u)) { }
    SYSCTL_RCC2 &= ~0x00000800u;
}

static void serve(uint32_t now)                 /* after every frame: one request, one answer */
{
    isotp_poll(&tp, now);
    if (tp.rx_ready && !isotp_sending(&tp)) {
        uint16_t n = uds_request(&uds, tp.rx, tp.rx_len, answer, now);
        tp.rx_ready = 0;
        if (n != 0u) isotp_send(&tp, answer, n, now);
    }
}

int main(void)
{
    clock_80mhz();
    SYSCTL_RCGCGPIO |= 0x22u; SYSCTL_RCGCWD |= 1u;      /* ports B and F */
    while ((SYSCTL_PRGPIO & 0x22u) != 0x22u) { }
    GPIO_DIR(GPIOF) |= 0x0Eu; GPIO_DEN(GPIOF) |= 0x0Eu; /* LEDs only; PF0 stays an input */
    DEMCR |= 1u << 24; DWT_CYCCNT = 0; DWT_CTRL |= 1u;
    SYST_RVR = F_CPU / 1000u - 1u; SYST_CVR = 0; SYST_CSR = 7u;
    WDT0_TEST = 1u << 8; WDT0_LOAD = F_CPU / 10u; WDT0_CTL = 3u;    /* reset after 2 x 100 ms without service */

    int kept = keep.magic == 0x45435531u && keep.crc == keep_crc();
    if (!kept) { memset(&keep, 0, sizeof keep); keep.magic = 0x45435531u; keep.limit = 130; }
    keep.resets++;
    app_init(&app, keep.limit, ms);
    uds_init(&uds, dids, sizeof dids / sizeof dids[0], app_dtcs, APP_N_DTC, keep.resets * 2654435761u);
    if (kept) memcpy(uds.dtc, keep.dtc, sizeof uds.dtc);
    isotp_init(&tp, send_answer, 0);
    static const uint16_t ids[] = { ID_REQUEST, ID_ENGINE, ID_BRAKES };
    can_init(ids, 3);

    uint32_t last = ms, off_since = 0, offs = 0, t_loop = DWT_CYCCNT;
    for (;;) {
        can_frame_t f;
        uint32_t now = ms;
        while (can_read(&f)) {
            if (f.id == ID_REQUEST) { isotp_frame(&tp, f.data, f.dlc, now); serve(now); }
            else app_frame(&app, f.id, f.data, f.dlc, now);
        }
        serve(now);
        if (now != last) {
            last = now; WDT0_ICR = 1u;
            app_check(&app, &uds, !can_is_bus_off(), now); uds_poll(&uds, now);
            if (now % 20u == 0u) { uint8_t s[8]; app_status(&app, s); can_send(BOX_STATUS, ID_STATUS, s, 8); }
            if (can_stats.bus_off != offs) {                       /* the controller has left the bus: a fault that counts at once */
                offs = can_stats.bus_off; off_since = now; for (int k = 0; k < 3; k++) uds_fault(&uds, DTC_BUS_OFF, 1);
            }
            if (can_is_stopped() && now - off_since >= BUS_OFF_PAUSE) can_recover();
            if (offs != 0u && now - off_since == 1000u) uds_fault(&uds, DTC_BUS_OFF, 0);
            uint8_t led = (now & 512u) ? 0x08u : 0u;               /* green blinks: alive; blue: diagnosis; red: stored fault */
            if (uds.session != UDS_DEFAULT) led |= 0x04u;
            for (uint32_t k = 0; k < uds.n_dtc; k++) if (uds.dtc[k].status & DTC_CONFIRMED) led |= 0x02u;
            GPIO_BITS(GPIOF, 0x0Eu) = led;
            keep_store();
        }
        if (uds.reset_request && !isotp_sending(&tp)) {
            while (CAN0_TXRQ1 & 2u && ms - now < 20u) { }          /* let the answer leave */
            keep_store(); __asm__ volatile("dsb"); SCB_AIRCR = 0x05FA0004u; for (;;) { }
        }
        uint32_t t = DWT_CYCCNT; if (now > 20u && t - t_loop > loop_max) loop_max = t - t_loop;
        t_loop = t;
    }
}
