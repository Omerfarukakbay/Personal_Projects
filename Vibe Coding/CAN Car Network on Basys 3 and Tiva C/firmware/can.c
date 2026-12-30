#include "can.h"
#include "tm4c.h"

/* Message objects: 1..8 transmit; from 9 on every receive identifier has a FIFO of 6 objects */
#define FIRST_RX 9u
#define DEPTH 6u
#define RING 64u
static can_frame_t ring[RING];
static volatile uint32_t head, tail;
volatile can_stats_t can_stats;

static void if1_wait(void) { while (CAN0_IF1CRQ & 0x8000u) { } }

void can_init(const uint16_t *ids, uint32_t n)
{
    SYSCTL_RCGCCAN |= 1u; while (!(SYSCTL_PRCAN & 1u)) { }
    GPIO_AFSEL(GPIOB) |= 0x30u; GPIO_PCTL(GPIOB) = (GPIO_PCTL(GPIOB) & ~0x00FF0000u) | 0x00880000u;
    GPIO_PUR(GPIOB) |= 0x10u;                                  /* an open receive line means a free bus */
    GPIO_DEN(GPIOB) |= 0x30u;

    CAN0_CTL = 0x41u;                                          /* INIT, CCE */
    /* 80 MHz / 8 = 10 MHz: 20 quanta per bit = 1 + 14 + 5, SJW 4 */
    CAN0_BIT = (5u - 1u) << 12 | (14u - 1u) << 8 | (4u - 1u) << 6 | (8u - 1u);
    for (uint32_t k = 1; k <= 32u; k++) {                      /* the message memory is undefined after power-on */
        if1_wait(); CAN0_IF1CMSK = 0xB0u; CAN0_IF1ARB1 = 0; CAN0_IF1ARB2 = 0; CAN0_IF1MCTL = 0; CAN0_IF1CRQ = k;
    }
    for (uint32_t k = 0; k < n * DEPTH; k++) {
        if1_wait();
        CAN0_IF1CMSK = 0xF0u;                                  /* write mask, arbitration, control */
        CAN0_IF1MSK1 = 0; CAN0_IF1MSK2 = 0xC000u | 0x7FFu << 2;                /* format, direction and all 11 bits must match */
        CAN0_IF1ARB1 = 0; CAN0_IF1ARB2 = 0x8000u | (uint32_t)ids[k / DEPTH] << 2;
        CAN0_IF1MCTL = 0x1400u | ((k + 1u) % DEPTH == 0u ? 0x80u : 0u) | 8u;    /* UMASK, RXIE, end of FIFO */
        CAN0_IF1CRQ = FIRST_RX + k;
    }
    if1_wait();
    (void)CAN0_STS;
    CAN0_CTL = 0x0Eu;                                          /* run; interrupts for messages, status and errors */
    NVIC_EN1 = 1u << (IRQ_CAN0 - 32);
}

void CAN0_Handler(void)
{
    uint32_t t0 = DWT_CYCCNT, why;
    while ((why = CAN0_INT & 0xFFFFu) != 0u) {
        if (why == 0x8000u) {
            uint32_t s = CAN0_STS;                             /* reading ends this interrupt */
            CAN0_STS = 7u;                                     /* "no change": the next error is recognised as new */
            uint32_t lec = s & 7u; if (lec != 0u && lec != 7u) can_stats.last_error[lec]++;
            if (s & 0x08u) can_stats.sent++;
            if ((s & 0x80u) && !can_stats.off) can_stats.bus_off++;
            can_stats.off = s & 0x80u;
            continue;
        }
        CAN0_IF2CMSK = 0x7Fu;                                  /* read everything, clear the interrupt and "new data" */
        CAN0_IF2CRQ = why; while (CAN0_IF2CRQ & 0x8000u) { }
        uint32_t c = CAN0_IF2MCTL, next = (head + 1u) % RING;
        if (!(c & 0x8000u)) continue;
        if (c & 0x4000u) {                                     /* a message was overwritten before we came */
            can_stats.overrun++; CAN0_IF2CMSK = 0x90u; CAN0_IF2MCTL = c & ~0xE000u; CAN0_IF2CRQ = why; while (CAN0_IF2CRQ & 0x8000u) { }
        }
        if (next == tail) { can_stats.overrun++; continue; }
        can_frame_t *f = &ring[head];
        f->time = t0; f->id = (uint16_t)(CAN0_IF2ARB2 >> 2 & 0x7FFu); f->dlc = (uint8_t)(c & 0xFu); if (f->dlc > 8u) f->dlc = 8;
        for (uint32_t k = 0; k < 4u; k++) { uint32_t d = CAN0_IF2DATA(k); f->data[2u * k] = (uint8_t)d; f->data[2u * k + 1u] = (uint8_t)(d >> 8); }
        head = next; can_stats.received++;
    }
    uint32_t dt = DWT_CYCCNT - t0; if (dt > can_stats.isr_cycles) can_stats.isr_cycles = dt;
}

int can_read(can_frame_t *f)
{
    if (tail == head) return 0;
    *f = ring[tail]; tail = (tail + 1u) % RING;
    return 1;
}

int can_send(uint32_t box, uint16_t id, const uint8_t *d, uint8_t dlc)
{
    if (CAN0_TXRQ1 & 1u << box) return 0;
    if1_wait();
    CAN0_IF1CMSK = 0xB7u;                                      /* write arbitration, control, data; send */
    CAN0_IF1ARB1 = 0; CAN0_IF1ARB2 = 0xA000u | (uint32_t)id << 2;
    for (uint32_t k = 0; k < 4u; k++) CAN0_IF1DATA(k) = d[2u * k] | (uint32_t)d[2u * k + 1u] << 8;
    CAN0_IF1MCTL = 0x0180u | dlc;                              /* TXRQST, end of buffer */
    CAN0_IF1CRQ = box + 1u; if1_wait();
    return 1;
}

int can_is_stopped(void) { return (CAN0_CTL & 1u) != 0u; }     /* the controller stops itself by setting INIT */
int can_is_bus_off(void) { return can_is_stopped() || can_stats.off != 0u; }   /* until the 128 x 11 bits are over */
void can_recover(void) { CAN0_CTL &= ~1u; }
uint32_t can_error_counters(void) { return CAN0_ERR & 0xFFFFu; }
