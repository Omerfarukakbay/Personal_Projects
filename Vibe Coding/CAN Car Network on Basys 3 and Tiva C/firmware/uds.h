/* A small UDS server (ISO 14229-1): sessions, reading and writing data, security access, fault memory.
 * No hardware access. The application supplies the data identifiers. */
#ifndef UDS_H
#define UDS_H
#include <stdint.h>
#define UDS_MAX 256u
#define UDS_DTCS 8u

enum { UDS_DEFAULT = 1, UDS_EXTENDED = 3 };
enum { DTC_FAILED = 0x01, DTC_PENDING = 0x04, DTC_CONFIRMED = 0x08, DTC_MASK = 0x0D };   /* status bits used here */

typedef struct {                             /* a data identifier */
    uint16_t id; uint8_t len; uint8_t secured;
    void (*read)(uint8_t *out);              /* NULL: not readable */
    int  (*write)(const uint8_t *in);        /* NULL: not writable; 0 = value refused */
} uds_did_t;

typedef struct { uint32_t code; uint8_t status; uint8_t count; } uds_dtc_t;

typedef struct {
    const uds_did_t *dids; uint8_t n_dids;
    uds_dtc_t dtc[UDS_DTCS]; uint8_t n_dtc;
    uint8_t session, unlocked, seed_sent, wrong_keys, reset_request;
    uint32_t seed, rnd, last_request, locked_until;
} uds_t;

void uds_init(uds_t *u, const uds_did_t *dids, uint8_t n_dids, const uint32_t *dtc_codes, uint8_t n_dtc, uint32_t seed);
uint16_t uds_request(uds_t *u, const uint8_t *req, uint16_t len, uint8_t *resp, uint32_t now);   /* returns the length of the answer, 0 = none */
void uds_poll(uds_t *u, uint32_t now);       /* back to the default session after 5 s of silence */
void uds_fault(uds_t *u, uint32_t code, int failed);   /* report the result of a self-check */
uint32_t uds_key(uint32_t seed);             /* demonstration algorithm, not secret */
#endif
