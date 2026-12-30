/* The job of this control unit: watch the vehicle speed and warn above a limit. No hardware access.
 * It only trusts values that arrive in time, with a correct CRC and a moving message counter. */
#ifndef APP_H
#define APP_H
#include <stdint.h>
#include "uds.h"
enum { ID_ENGINE = 0x0C0, ID_BRAKES = 0x1A0, ID_STATUS = 0x2A0, ID_REQUEST = 0x7E0, ID_ANSWER = 0x7E8 };
enum { DTC_LOST_ENGINE = 0xC10000, DTC_LOST_BRAKES = 0xC12100, DTC_BAD_ENGINE = 0xC40100, DTC_BAD_BRAKES = 0xC41500, DTC_BUS_OFF = 0xC07300 };
#define APP_N_DTC 5u
extern const uint32_t app_dtcs[APP_N_DTC];

typedef struct { uint32_t last; uint16_t value; uint8_t counter, seen, bad, valid, good; } signal_t;     /* bad, good: messages in a row */
typedef struct {
    signal_t engine, brakes;
    uint16_t limit;                          /* km/h */
    uint8_t warning, counter;
    uint32_t check;
} app_t;

void app_init(app_t *a, uint16_t limit, uint32_t now);
void app_frame(app_t *a, uint16_t id, const uint8_t *d, uint8_t dlc, uint32_t now);
void app_check(app_t *a, uds_t *u, int bus_ok, uint32_t now);  /* call every millisecond; bus_ok = 0: we are off the bus ourselves */
void app_status(app_t *a, uint8_t out[8]);                     /* the status message, sent every 20 ms */
uint8_t app_crc8(uint8_t crc, const uint8_t *d, uint32_t n);   /* SAE J1850 */
#endif
