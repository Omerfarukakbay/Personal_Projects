/* The TM4C123GH6PM registers this project uses, named as in the datasheet. */
#ifndef TM4C_H
#define TM4C_H
#include <stdint.h>
#define REG(a) (*(volatile uint32_t *)(a))

/* system control */
#define SYSCTL_RIS      REG(0x400FE050u)
#define SYSCTL_RCC      REG(0x400FE060u)
#define SYSCTL_RCC2     REG(0x400FE070u)
#define SYSCTL_RCGCWD   REG(0x400FE600u)
#define SYSCTL_RCGCGPIO REG(0x400FE608u)
#define SYSCTL_RCGCCAN  REG(0x400FE634u)
#define SYSCTL_PRGPIO   REG(0x400FEA08u)
#define SYSCTL_PRCAN    REG(0x400FEA34u)

/* GPIO ports */
#define GPIOB 0x40005000u
#define GPIOF 0x40025000u
#define GPIO_BITS(p, m) REG((p) + ((uint32_t)(m) << 2))   /* atomic access to the masked pins */
#define GPIO_DIR(p)     REG((p) + 0x400u)
#define GPIO_AFSEL(p)   REG((p) + 0x420u)
#define GPIO_PUR(p)     REG((p) + 0x510u)
#define GPIO_DEN(p)     REG((p) + 0x51Cu)
#define GPIO_PCTL(p)    REG((p) + 0x52Cu)

/* CAN0. IF1 is used by the main program, IF2 only by the interrupt. */
#define CAN0_CTL     REG(0x40040000u)
#define CAN0_STS     REG(0x40040004u)
#define CAN0_ERR     REG(0x40040008u)
#define CAN0_BIT     REG(0x4004000Cu)
#define CAN0_INT     REG(0x40040010u)
#define CAN0_IF1CRQ  REG(0x40040020u)
#define CAN0_IF1CMSK REG(0x40040024u)
#define CAN0_IF1MSK1 REG(0x40040028u)
#define CAN0_IF1MSK2 REG(0x4004002Cu)
#define CAN0_IF1ARB1 REG(0x40040030u)
#define CAN0_IF1ARB2 REG(0x40040034u)
#define CAN0_IF1MCTL REG(0x40040038u)
#define CAN0_IF1DATA(k) REG(0x4004003Cu + 4u * (k))       /* DA1 DA2 DB1 DB2 */
#define CAN0_IF2CRQ  REG(0x40040080u)
#define CAN0_IF2CMSK REG(0x40040084u)
#define CAN0_IF2ARB1 REG(0x40040090u)
#define CAN0_IF2ARB2 REG(0x40040094u)
#define CAN0_IF2MCTL REG(0x40040098u)
#define CAN0_IF2DATA(k) REG(0x4004009Cu + 4u * (k))
#define CAN0_TXRQ1   REG(0x40040100u)

/* watchdog 0 */
#define WDT0_LOAD REG(0x40000000u)
#define WDT0_CTL  REG(0x40000008u)
#define WDT0_ICR  REG(0x4000000Cu)
#define WDT0_TEST REG(0x40000418u)

/* Cortex-M4 core */
#define SYST_CSR   REG(0xE000E010u)
#define SYST_RVR   REG(0xE000E014u)
#define SYST_CVR   REG(0xE000E018u)
#define NVIC_EN1   REG(0xE000E104u)
#define SCB_AIRCR  REG(0xE000ED0Cu)
#define SCB_CPACR  REG(0xE000ED88u)
#define DEMCR      REG(0xE000EDFCu)
#define DWT_CTRL   REG(0xE0001000u)
#define DWT_CYCCNT REG(0xE0001004u)
#define IRQ_CAN0   39
#endif
