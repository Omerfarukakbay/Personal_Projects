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
#define SYSCTL_RCGCUART REG(0x400FE618u)
#define SYSCTL_RCGCPWM  REG(0x400FE640u)
#define SYSCTL_RCGCQEI  REG(0x400FE644u)
#define SYSCTL_PRGPIO   REG(0x400FEA08u)
#define SYSCTL_PRUART   REG(0x400FEA18u)
#define SYSCTL_PRPWM    REG(0x400FEA40u)
#define SYSCTL_PRQEI    REG(0x400FEA44u)

/* GPIO ports */
#define GPIOA 0x40004000u
#define GPIOB 0x40005000u
#define GPIOC 0x40006000u
#define GPIOD 0x40007000u
#define GPIOE 0x40024000u
#define GPIOF 0x40025000u
#define GPIO_BITS(p, m) REG((p) + ((uint32_t)(m) << 2))   /* atomic access to the masked pins */
#define GPIO_DIR(p)     REG((p) + 0x400u)
#define GPIO_AFSEL(p)   REG((p) + 0x420u)
#define GPIO_PUR(p)     REG((p) + 0x510u)
#define GPIO_PDR(p)     REG((p) + 0x514u)
#define GPIO_DEN(p)     REG((p) + 0x51Cu)
#define GPIO_PCTL(p)    REG((p) + 0x52Cu)

/* UART0 */
#define UART0_DR   REG(0x4000C000u)
#define UART0_FR   REG(0x4000C018u)
#define UART0_IBRD REG(0x4000C024u)
#define UART0_FBRD REG(0x4000C028u)
#define UART0_LCRH REG(0x4000C02Cu)
#define UART0_CTL  REG(0x4000C030u)
#define UART0_IFLS REG(0x4000C034u)
#define UART0_IM   REG(0x4000C038u)
#define UART0_ICR  REG(0x4000C044u)

/* UART2 */
#define UART2_DR   REG(0x4000E000u)
#define UART2_FR   REG(0x4000E018u)
#define UART2_IBRD REG(0x4000E024u)
#define UART2_FBRD REG(0x4000E028u)
#define UART2_LCRH REG(0x4000E02Cu)
#define UART2_CTL  REG(0x4000E030u)

/* PWM0, generator 0 */
#define PWM0_ENABLE REG(0x40028008u)
#define PWM0_INTEN  REG(0x40028014u)
#define PWM0_0_CTL  REG(0x40028040u)
#define PWM0_0_INTEN REG(0x40028044u)
#define PWM0_0_ISC  REG(0x4002804Cu)
#define PWM0_0_LOAD REG(0x40028050u)
#define PWM0_0_CMPA REG(0x40028058u)
#define PWM0_0_GENA REG(0x40028060u)

/* QEI1 */
#define QEI1_CTL    REG(0x4002D000u)
#define QEI1_POS    REG(0x4002D008u)
#define QEI1_MAXPOS REG(0x4002D00Cu)

/* watchdog 0 */
#define WDT0_LOAD REG(0x40000000u)
#define WDT0_CTL  REG(0x40000008u)
#define WDT0_ICR  REG(0x4000000Cu)
#define WDT0_TEST REG(0x40000418u)

/* Cortex-M4 core */
#define SYST_CSR   REG(0xE000E010u)
#define SYST_RVR   REG(0xE000E014u)
#define SYST_CVR   REG(0xE000E018u)
#define NVIC_EN0   REG(0xE000E100u)
#define NVIC_PRI1  REG(0xE000E404u)
#define NVIC_PRI2  REG(0xE000E408u)
#define SCB_CPACR  REG(0xE000ED88u)
#define DEMCR      REG(0xE000EDFCu)
#define DWT_CTRL   REG(0xE0001000u)
#define DWT_CYCCNT REG(0xE0001004u)
#define IRQ_UART0  5
#define IRQ_PWM0_0 10
#endif
