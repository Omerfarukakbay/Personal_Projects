/* ISO 15765-2 transport over classical CAN: messages of up to ISOTP_MAX bytes in 8-byte frames.
 * One channel with one receive and one transmit message. Read a finished message after EVERY frame: the next one is
 * dropped while rx_ready is set, and after a request without an answer it can follow at once. No hardware access: frames leave through a callback. */
#ifndef ISOTP_H
#define ISOTP_H
#include <stdint.h>
#define ISOTP_MAX 512u

typedef enum { ISOTP_OK, ISOTP_BUSY, ISOTP_TOO_LONG } isotp_result_t;
typedef enum { ISOTP_NO_ERROR, ISOTP_TIMEOUT_FC, ISOTP_TIMEOUT_CF, ISOTP_WRONG_SEQUENCE, ISOTP_OVERFLOW, ISOTP_BAD_FC, ISOTP_TOO_MANY_WAITS } isotp_error_t;
typedef int (*isotp_send_fn)(void *user, const uint8_t data[8]);     /* 1 = accepted, 0 = no free mailbox, try again */

typedef struct {
    isotp_send_fn send; void *user;
    uint8_t block_size, st_min;             /* what we ask of the other side */
    /* receive */
    uint8_t  rx[ISOTP_MAX]; uint16_t rx_len, rx_pos; uint8_t rx_active, rx_ready, rx_sn, rx_block; uint32_t rx_time;
    uint8_t  fc_pending;                    /* flow status to send + 1 */
    /* transmit */
    uint8_t  tx[ISOTP_MAX]; uint16_t tx_len, tx_pos; uint8_t tx_state, tx_sn, tx_block, tx_bs, tx_waits; uint32_t tx_time, tx_gap;
    isotp_error_t error;                    /* last error, for diagnosis */
} isotp_t;

void isotp_init(isotp_t *c, isotp_send_fn send, void *user);
void isotp_frame(isotp_t *c, const uint8_t *data, uint8_t dlc, uint32_t now);    /* a CAN frame for this channel arrived */
void isotp_poll(isotp_t *c, uint32_t now);                                       /* call every millisecond */
isotp_result_t isotp_send(isotp_t *c, const uint8_t *data, uint16_t len, uint32_t now);
int  isotp_sending(const isotp_t *c);
#endif
