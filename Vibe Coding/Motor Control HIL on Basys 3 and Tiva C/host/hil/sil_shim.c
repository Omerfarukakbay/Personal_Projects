#include "control.h"
typedef struct { int16_t duty; uint8_t enable, state, faults; float w, i_ref, w_ref; } telem_t;
static ctrl_t c;
int sil_param(int id, float v) { return ctrl_param(&c, id, v); }
void sil_step(uint16_t pos, int16_t iadc, uint16_t vbus_mv, telem_t *t)
{
    sense_t s = {pos, iadc, vbus_mv};
    drive_t d = ctrl_step(&c, &s);
    *t = (telem_t){d.duty, d.enable, (uint8_t)c.state, c.faults, c.w, c.i_ref, c.w_ref};
}
