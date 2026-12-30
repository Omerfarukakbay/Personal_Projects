/* Driver for the CAN controller CAN0 of the TM4C123 (PB4 = Rx, PB5 = Tx, 500 kbit/s, sample point 75 %).
 * Standard identifiers only. Reception by interrupt into a ring buffer; every transmit identifier has its own mailbox. */
#ifndef CAN_H
#define CAN_H
#include <stdint.h>
typedef struct { uint32_t time; uint16_t id; uint8_t dlc; uint8_t data[8]; } can_frame_t;       /* time in CPU clocks */
typedef struct { uint32_t received, sent, overrun, bus_off, last_error[8]; uint32_t isr_cycles, off; } can_stats_t;
extern volatile can_stats_t can_stats;

void can_init(const uint16_t *rx_ids, uint32_t n);             /* n <= 4 */
int  can_read(can_frame_t *f);                                 /* 1 = a frame was taken from the buffer */
int  can_send(uint32_t mailbox, uint16_t id, const uint8_t *data, uint8_t dlc);     /* mailbox 0..7; 0 = still busy */
int  can_is_stopped(void);                                     /* bus-off, waiting for can_recover */
int  can_is_bus_off(void);                                     /* bus-off or still returning */
void can_recover(void);                                        /* leave bus-off: the controller waits for 128 x 11 free bits */
uint32_t can_error_counters(void);                             /* bits 7:0 TEC, 14:8 REC, 15 receive error passive */
#endif
