/* Reset code and vector table for the TM4C123GH6PM. */
#include "tm4c.h"
extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
int main(void);
void CAN0_Handler(void);
void SysTick_Handler(void);

void Reset_Handler(void)
{
    SCB_CPACR |= 0xFu << 20;
    __asm__ volatile("dsb\n isb");
    uint32_t *src = &_sidata;
    for (uint32_t *d = &_sdata; d < &_edata; ) *d++ = *src++;
    for (uint32_t *d = &_sbss; d < &_ebss; ) *d++ = 0u;
    main();
    for (;;) { }
}

/* Any unexpected exception: red LED, then the watchdog resets us. */
void Fault_Handler(void) { GPIO_BITS(GPIOF, 0x0Eu) = 0x02u; for (;;) { } }

__attribute__((section(".isr_vector"), used))
void (* const vector_table[16 + 139])(void) = {
    (void (*)(void))&_estack, Reset_Handler,
    Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler, Fault_Handler, 0, 0, 0, 0,
    Fault_Handler, Fault_Handler, 0, Fault_Handler, SysTick_Handler,
    [16 + IRQ_CAN0] = CAN0_Handler,
};
