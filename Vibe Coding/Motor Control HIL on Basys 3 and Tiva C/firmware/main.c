/* Motor controller for the EK-TM4C123GXL LaunchPad, bare metal at 80 MHz.
 *
 * Lockstep mode (default): a SENSE frame arrives on the USB serial port, one control step runs,
 *   a STEP frame goes back. The sequence number makes this safe to repeat: a duplicate SENSE
 *   gets the stored answer and the controller state does not advance.
 * Direct-link mode: the board is plugged into Pmod JC of the Basys 3 (connect/README.md, position 1).
 *   The PWM timer triggers the control step every 100 us, sensor data comes over a 10 Mbaud serial line,
 *   the position from the QEI, and USB is only used for commands and telemetry. Works without a PC: button SW1.
 *
 * Pins that touch the supply or RESET in this position must stay inputs: PC4, PF0, PB3, PE0.
 *
 * Frame format and types: host/hil/protocol.py.
 */
#include <string.h>
#include "tm4c.h"
#include "control.h"

#define F_CPU 80000000u
#ifndef BAUD
#define BAUD 921600u
#endif

enum { T_STEP = 0x01, T_PARAM = 0x12, T_GET = 0x13, T_STATS = 0x14, T_SENSE = 0x81, T_ACK = 0x92, T_TELEM = 0x93, T_STATS_R = 0x94, T_NAK = 0x9F };

static ctrl_t ctrl;
static volatile uint32_t ms;
static volatile uint16_t exec_cycles;
static volatile uint8_t wired;

/* ---------------------------------------------------------------- serial port */
#define RX_SIZE 256u
static volatile uint8_t rx_buf[RX_SIZE];
static volatile uint32_t rx_head, rx_tail;

void UART0_Handler(void)
{
    UART0_ICR = 0x7F0u;
    while (!(UART0_FR & 0x10u)) {               /* until the hardware FIFO is empty */
        uint32_t d = UART0_DR;
        uint32_t next = (rx_head + 1u) % RX_SIZE;
        if (!(d & 0xF00u) && next != rx_tail) { rx_buf[rx_head] = (uint8_t)d; rx_head = next; }
    }
}

static uint16_t crc16(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0xFFFFu;
    while (n--) {
        c ^= (uint32_t)*p++ << 8;
        for (int k = 0; k < 8; k++) c = (c & 0x8000u) ? (c << 1) ^ 0x1021u : c << 1;
    }
    return (uint16_t)c;
}

static void send_frame(uint8_t type, uint16_t seq, const void *payload, uint8_t len)
{
    uint8_t f[7 + 16];
    f[0] = 0xA5u; f[1] = type; f[2] = len; f[3] = (uint8_t)seq; f[4] = (uint8_t)(seq >> 8);
    memcpy(f + 5, payload, len);
    uint16_t c = crc16(f + 1, 4u + len);
    f[5 + len] = (uint8_t)c; f[6 + len] = (uint8_t)(c >> 8);
    for (uint32_t k = 0; k < 7u + len; k++) {
        while (UART0_FR & 0x20u) { }
        UART0_DR = f[k];
    }
}

/* ---------------------------------------------------------------- control */
static uint16_t last_seq;
static struct { int16_t duty; uint8_t enable; } __attribute__((packed)) last_step;
static struct {
    uint8_t state, faults; uint16_t cycles; float w, i_ref, w_ref;
} __attribute__((packed)) telem;

static drive_t timed_step(const sense_t *s)
{
    uint32_t t0 = DWT_CYCCNT;
    drive_t d = ctrl_step(&ctrl, s);
    exec_cycles = (uint16_t)(DWT_CYCCNT - t0);
    return d;
}

static void telem_update(void)
{
    telem.state = (uint8_t)ctrl.state; telem.faults = ctrl.faults; telem.cycles = exec_cycles;
    telem.w = ctrl.w; telem.i_ref = ctrl.i_ref; telem.w_ref = ctrl.w_ref;
}

static void irq_off(void) { __asm__ volatile("cpsid i"); }
static void irq_on(void)  { __asm__ volatile("cpsie i"); }

/* ---------------------------------------------------------------- direct link
 * To the FPGA:  PB6 PWM (M0PWM0), PB7 DIR, PC7 EN, PA4 SAMPLE (rising edge = measure now)
 * From the FPGA: PD6 sensor data (UART2), PC5/PC6 encoder A/B (QEI1)
 * For a logic analyzer on J1/J3: PD0 = PWM and PD1 = DIR (the same wires through R9 and R10), PA5 = copy of SAMPLE,
 * PE4 interrupt running, PE5 = copy of EN, PE3 control step running, PE2 fault, PE1 every tenth step (1 kHz) */
#define PWM_LOAD 2000u                          /* up/down count: 80 MHz / 4000 = 20 kHz */
#define LINK_TIMEOUT_MS 500u
#define MAX_BAD 3u                              /* damaged or missing sensor messages in a row */
static volatile uint32_t last_host_ms;
static volatile uint8_t local;                  /* 1: operated with the button, no PC needed */
static struct {
    uint32_t periods, bad; uint16_t max_cycles, pos; uint16_t iadc, vbus;
} __attribute__((packed)) stats;

static void bridge(drive_t d)
{
    uint32_t mag = (uint32_t)(d.duty < 0 ? -(int32_t)d.duty : d.duty);
    uint32_t cmp = (mag * PWM_LOAD + 16384u) >> 15;
    GPIO_BITS(GPIOB, 0x80u) = d.duty < 0 ? 0x80u : 0u;             /* DIR */
    GPIO_BITS(GPIOC, 0x80u) = d.enable ? 0x80u : 0u;               /* EN  */
    GPIO_BITS(GPIOE, 0x20u) = d.enable ? 0x20u : 0u;
    PWM0_0_GENA = (cmp == 0u || !d.enable) ? 0xAAAu : (3u << 4) | (2u << 6);  /* A up: high, A down: low */
    if (cmp != 0u) PWM0_0_CMPA = PWM_LOAD - cmp;                   /* taken over at counter = 0 */
}

static uint8_t crc8(const uint8_t *p, uint32_t n)
{
    uint32_t c = 0;
    while (n--) {
        c ^= *p++;
        for (int k = 0; k < 8; k++) c = (c & 0x80u) ? ((c << 1) ^ 0x07u) & 0xFFu : c << 1;
    }
    return (uint8_t)c;
}

/* The width of the sample pulse carries the state to the monitor: 5 us start, then 16 bits, 3 us = 1, 1 us = 0 */
static uint32_t pulse_cycles(void)
{
    static uint32_t word, left;
    if (left == 0u) {
        uint32_t v = (uint32_t)ctrl.state << 14 | (uint32_t)ctrl.mode << 12 | (uint32_t)ctrl.faults << 4;
        word = v | ((v >> 12 ^ v >> 8 ^ v >> 4 ^ 0xAu) & 0xFu);
        left = 16u;
        return 5u * 80u;
    }
    left--;
    return (word >> left & 1u) ? 3u * 80u : 1u * 80u;
}

/* 20 kHz, in the middle of the high pulse, where the current equals its average */
void PWM0_0_Handler(void)
{
    static uint8_t half, tenth;
    static uint32_t bad_row;
    static sense_t s;
    PWM0_0_ISC = 0x02u;
    if ((half ^= 1u) != 0u) return;             /* control runs at 10 kHz */
    uint32_t t0 = DWT_CYCCNT;
    uint32_t width = pulse_cycles();
    while (!(UART2_FR & 0x10u)) (void)UART2_DR; /* drop leftovers of a damaged message */
    GPIO_BITS(GPIOA, 0x30u) = 0x30u;            /* SAMPLE and its copy: the FPGA measures now */
    uint16_t pos = (uint16_t)QEI1_POS;          /* 32 of 65536 counts later than the sample at most */
    GPIO_BITS(GPIOE, 0x10u) = 0x10u;

    uint8_t m[6];
    uint32_t n = 0, err = 0, high = 1, t;
    while ((t = DWT_CYCCNT - t0) < 12u * 80u && (n < 6u || high)) {
        if (high && t >= width) { GPIO_BITS(GPIOA, 0x30u) = 0; high = 0; }
        if (n < 6u && !(UART2_FR & 0x10u)) { uint32_t d = UART2_DR; err |= d & 0xF00u; m[n++] = (uint8_t)d; }
    }
    GPIO_BITS(GPIOA, 0x30u) = 0;
    s.pos = pos;
    if (n == 6u && !err && (m[0] & 0xF0u) == 0xA0u && crc8(m, 5) == m[5]) {
        s.iadc = (int16_t)(m[1] | m[2] << 8); s.vbus_mv = (uint16_t)(m[3] | m[4] << 8);
        bad_row = 0;
    } else {                                    /* keep the last values for a moment, then stop */
        stats.bad++;
        if (++bad_row >= MAX_BAD && (ctrl.state == ST_RUN || ctrl.state == ST_CALIB)) ctrl_trip(&ctrl, FLT_LINK);
    }
    if (!local && ms - last_host_ms > LINK_TIMEOUT_MS && ctrl.state == ST_RUN) ctrl_trip(&ctrl, FLT_LINK);

    if (++tenth >= 10u) tenth = 0;
    GPIO_BITS(GPIOE, 0x0Au) = tenth == 0u ? 0x0Au : 0x08u;
    bridge(timed_step(&s));
    GPIO_BITS(GPIOE, 0x0Eu) = ctrl.state == ST_FAULT ? 0x04u : 0u;
    stats.periods++; stats.pos = pos; stats.iadc = (uint16_t)s.iadc; stats.vbus = s.vbus_mv;
    t = DWT_CYCCNT - t0;
    if (t > stats.max_cycles) stats.max_cycles = (uint16_t)t;
    GPIO_BITS(GPIOE, 0x10u) = 0;
}

static void wired_init(void)
{
    SYSCTL_RCGCUART |= 4u; SYSCTL_RCGCPWM |= 1u; SYSCTL_RCGCQEI |= 2u;
    while (!(SYSCTL_PRUART & 4u) || !(SYSCTL_PRPWM & 1u) || !(SYSCTL_PRQEI & 2u)) { }

    /* outputs, low: PB7 DIR, PC7 EN, PA4 SAMPLE, PA5, PE1..PE5 */
    GPIO_BITS(GPIOB, 0x80u) = 0; GPIO_DIR(GPIOB) |= 0x80u; GPIO_DEN(GPIOB) |= 0x80u;
    GPIO_BITS(GPIOC, 0x80u) = 0; GPIO_DIR(GPIOC) |= 0x80u; GPIO_DEN(GPIOC) |= 0x80u;
    GPIO_BITS(GPIOA, 0x30u) = 0; GPIO_DIR(GPIOA) |= 0x30u; GPIO_DEN(GPIOA) |= 0x30u;
    GPIO_BITS(GPIOE, 0x3Eu) = 0; GPIO_DIR(GPIOE) |= 0x3Eu; GPIO_DEN(GPIOE) |= 0x3Eu;
    /* PB6 = M0PWM0 */
    GPIO_AFSEL(GPIOB) |= 0x40u; GPIO_PCTL(GPIOB) = (GPIO_PCTL(GPIOB) & ~0x0F000000u) | 0x04000000u;
    GPIO_DEN(GPIOB) |= 0x40u;
    /* PC5, PC6 = PhA1, PhB1 (PC0..PC3 are JTAG: only touch our own bits) */
    GPIO_AFSEL(GPIOC) |= 0x60u; GPIO_PCTL(GPIOC) = (GPIO_PCTL(GPIOC) & ~0x0FF00000u) | 0x06600000u;
    GPIO_PDR(GPIOC) |= 0x60u; GPIO_DEN(GPIOC) |= 0x60u;
    /* PD6 = U2RX, 10 Mbaud 8N1: 80 MHz / 8 / 1 */
    GPIO_AFSEL(GPIOD) |= 0x40u; GPIO_PCTL(GPIOD) = (GPIO_PCTL(GPIOD) & ~0x0F000000u) | 0x01000000u;
    GPIO_PUR(GPIOD) |= 0x40u; GPIO_DEN(GPIOD) |= 0x40u;
    UART2_CTL = 0; UART2_IBRD = 1u; UART2_FBRD = 0; UART2_LCRH = 0x70u; UART2_CTL = 0x221u;   /* RXE, HSE, enable */

    QEI1_MAXPOS = 0xFFFFu;
    QEI1_CTL = (1u << 3) | (1u << 1) | 1u;      /* count all edges, swap A/B, enable */

    PWM0_0_CTL = 0; PWM0_0_LOAD = PWM_LOAD; PWM0_0_CMPA = PWM_LOAD - 1u; PWM0_0_GENA = 0xAAAu;
    PWM0_0_INTEN = 0x02u; PWM0_INTEN |= 1u;     /* interrupt at counter = LOAD */
    PWM0_0_CTL = 0x03u;                         /* up/down count, enable */
    PWM0_ENABLE |= 1u;
}

static void set_wired(int on)
{
    static uint8_t ready;
    if (on && !ready) { wired_init(); ready = 1; }
    irq_off(); ctrl_init(&ctrl); wired = (uint8_t)on; local = 0; memset(&stats, 0, sizeof stats); irq_on();
    if (on) NVIC_EN0 = 1u << IRQ_PWM0_0;
    else if (ready) { REG(0xE000E180u) = 1u << IRQ_PWM0_0; bridge((drive_t){0, 0}); }
}

/* ---------------------------------------------------------------- frames */
static void handle_frame(uint8_t type, uint16_t seq, const uint8_t *p, uint8_t len)
{
    last_host_ms = ms;
    if (type == T_PARAM) local = 0;             /* the PC takes over */
    if (type == T_SENSE && len == 7u && !wired) {
        if (seq == (uint16_t)(last_seq + 1u)) {
            sense_t s;
            memcpy(&s, p, sizeof s);
            drive_t d = timed_step(&s);
            last_seq = seq;
            last_step.duty = d.duty; last_step.enable = d.enable;
            telem_update();
        } else if (seq != last_seq) {
            send_frame(T_NAK, seq, &last_seq, 2);
            return;
        }
        send_frame(T_STEP, (uint16_t)(seq + 1u), &last_step, 3);
        send_frame(T_TELEM, seq, &telem, sizeof telem);
    } else if (type == T_PARAM && len == 5u) {
        float v;
        memcpy(&v, p + 1, 4);
        int ok = 1;
        if (p[0] == P_HW_MODE) set_wired(v != 0.0f);
        else { irq_off(); ok = ctrl_param(&ctrl, p[0], v); irq_on(); }
        if (p[0] == P_RESET) { last_seq = 0; last_step.duty = 0; last_step.enable = 0; }
        if (ok) send_frame(T_ACK, seq, p, 5); else send_frame(T_NAK, seq, p, 1);
    } else if (type == T_GET) {
        irq_off(); telem_update(); irq_on();
        send_frame(T_TELEM, seq, &telem, sizeof telem);
    } else if (type == T_STATS) {               /* counters of the direct link; the maximum starts again */
        irq_off(); uint8_t c[sizeof stats]; memcpy(c, &stats, sizeof c); stats.max_cycles = 0; irq_on();
        send_frame(T_STATS_R, seq, c, sizeof c);
    }
}

/* Button SW1 runs the demo without a PC. First press: direct-link mode and 100 rad/s; then the next speed;
 * after a shutdown: clear the fault and start again. Holding it for a second stops the motor. */
static void button(void)
{
    static const float speed[] = { 100.0f, 200.0f, 300.0f, -200.0f };
    static uint32_t t_down, step; static uint8_t down, held;
    uint8_t now = GPIO_BITS(GPIOF, 0x10u) == 0u;
    if (now && !down) { t_down = ms; down = 1; held = 0; }
    else if (now && !held && ms - t_down > 1000u) {
        held = 1;
        irq_off(); ctrl_param(&ctrl, P_ENABLE, 0.0f); irq_on();
    } else if (!now && down && ms - t_down > 20u) {
        down = 0;
        if (held) return;
        if (!wired) { set_wired(1); step = 0; }
        else if (ctrl.state == ST_FAULT || ctrl.state == ST_IDLE) step = 0;
        else step = (step + 1u) % 4u;
        irq_off();
        local = 1;
        ctrl_param(&ctrl, P_CLEAR, 1.0f);
        if (ctrl.mode != MODE_SPEED) ctrl_param(&ctrl, P_MODE, (float)MODE_SPEED);
        ctrl_param(&ctrl, P_TARGET, speed[step]); ctrl_param(&ctrl, P_ENABLE, 1.0f);
        irq_on();
    } else if (!now) down = 0;
}

static void parse(uint8_t b)
{
    static uint8_t f[4 + 16 + 2];               /* type, len, seq, payload, crc */
    static uint32_t n;
    static uint8_t in_frame;
    static uint32_t t_last;
    if (in_frame && ms - t_last > 20u) in_frame = 0;
    t_last = ms;
    if (!in_frame) { if (b == 0xA5u) { in_frame = 1; n = 0; } return; }
    f[n++] = b;
    if (n == 2u && f[1] > 16u) { in_frame = 0; return; }
    if (n >= 6u && n == 6u + f[1]) {
        in_frame = 0;
        if (crc16(f, 4u + f[1]) == (uint16_t)(f[n - 2u] | f[n - 1u] << 8))
            handle_frame(f[0], (uint16_t)(f[2] | f[3] << 8), f + 4, f[1]);
    }
}

/* ---------------------------------------------------------------- start-up */
void SysTick_Handler(void) { ms++; }

static void clock_80mhz(void)
{
    SYSCTL_RCC2 |= 0x80000000u;                 /* use RCC2 */
    SYSCTL_RCC2 |= 0x00000800u;                 /* bypass the PLL while it changes */
    SYSCTL_RCC = (SYSCTL_RCC & ~0x000007C0u) | 0x00000540u;       /* 16 MHz crystal */
    SYSCTL_RCC2 &= ~0x00000070u;                /* main oscillator */
    SYSCTL_RCC2 &= ~0x00002000u;                /* PLL on */
    SYSCTL_RCC2 = (SYSCTL_RCC2 & ~0x1FC00000u) | 0x40000000u | (4u << 22);  /* 400 MHz / 5 */
    while (!(SYSCTL_RIS & 0x40u)) { }
    SYSCTL_RCC2 &= ~0x00000800u;
}

int main(void)
{
    clock_80mhz();
    SYSCTL_RCGCGPIO |= 0x3Fu;                   /* ports A to F */
    SYSCTL_RCGCUART |= 1u;
    SYSCTL_RCGCWD |= 1u;
    while ((SYSCTL_PRGPIO & 0x3Fu) != 0x3Fu || !(SYSCTL_PRUART & 1u)) { }

    GPIO_DIR(GPIOF) |= 0x0Eu; GPIO_DEN(GPIOF) |= 0x0Eu;            /* RGB LED */
    GPIO_PUR(GPIOF) |= 0x10u; GPIO_DEN(GPIOF) |= 0x10u;            /* SW1 */

    GPIO_AFSEL(GPIOA) |= 3u; GPIO_PCTL(GPIOA) = (GPIO_PCTL(GPIOA) & ~0xFFu) | 0x11u; GPIO_DEN(GPIOA) |= 3u;
    const uint32_t div64 = (F_CPU * 4u + BAUD / 2u) / BAUD;        /* 64 x divisor, rounded */
    UART0_CTL = 0; UART0_IBRD = div64 >> 6; UART0_FBRD = div64 & 63u;
    UART0_LCRH = 0x70u; UART0_IFLS = 0; UART0_IM = 0x50u; UART0_CTL = 0x301u;
    NVIC_EN0 = 1u << IRQ_UART0;
    NVIC_PRI1 = (NVIC_PRI1 & ~0x0000E000u) | 0x00004000u;          /* UART0: 2 */
    NVIC_PRI2 = (NVIC_PRI2 & ~0x00E00000u) | 0x00200000u;          /* PWM0: 1, more urgent */

    DEMCR |= 1u << 24; DWT_CYCCNT = 0; DWT_CTRL |= 1u;             /* cycle counter */
    SYST_RVR = F_CPU / 1000u - 1u; SYST_CVR = 0; SYST_CSR = 7u;
    ctrl_init(&ctrl);

    WDT0_TEST = 1u << 8;                        /* pause while a debugger halts the CPU */
    WDT0_LOAD = F_CPU / 2u; WDT0_CTL = 3u;      /* reset after 2 x 0.5 s without service */

    static const uint8_t color[] = { 0x04u, 0x0Cu, 0x08u, 0x02u };  /* idle blue, calib cyan, run green, fault red */
    for (;;) {
        WDT0_ICR = 1u;
        while (rx_tail != rx_head) {
            uint8_t b = rx_buf[rx_tail];
            rx_tail = (rx_tail + 1u) % RX_SIZE;
            parse(b);
        }
        button();
        GPIO_BITS(GPIOF, 0x0Eu) = color[ctrl.state];
    }
}
