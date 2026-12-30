// Computes the VGA picture from the real Verilog (rtl/vga_scope.v), fed with recorded data, and writes raw RGB frames.
// Input lines: w25 i25 angle duty_permyriad enable state mode faults broken react switches mouse_x mouse_y. One line = 100 us of motor time.
#include "Vvga_scope.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
    int slow = atoi(argv[1]), every = atoi(argv[2]);      // slow motion factor, keep every n-th picture
    Vvga_scope t; t.rst = 1; for (int k = 0; k < 20; k++) { t.clk = 0; t.eval(); t.clk = 1; t.eval(); } t.rst = 0;
    t.wired = 1; t.fresh = 1; t.timing_r = 0; t.mshow = 1;
    std::vector<unsigned char> f(800 * 600 * 3); long n = 0; int x = 0, y = 0, frame = 0, hs = 0, vs = 0; long since_h = 0; int line = -1;
    int w, i, a, d, en, st, mo, fl, br, re, sw, mx, my;
    while (scanf("%d %d %d %d %d %d %d %d %d %d %d %d %d", &w, &i, &a, &d, &en, &st, &mo, &fl, &br, &re, &sw, &mx, &my) == 13) {
        int rpm = abs(w) / (double)(1 << 24) * 1024 * 9.5492966;
        t.w25 = w & 0x1FFFFFF; t.i25 = i & 0x1FFFFFF; t.ang = a & 1023; t.duty = d & 0xFFFF; t.rpm = rpm; t.en = en; t.stat = st << 10 | mo << 8 | fl;
        t.brk = br; t.react = re; t.sws = sw; t.mx = mx; t.my = my; t.mon = my >= 560 && my < 592 && mx < 512; t.msel = (my >= 576) << 2 | (mx >> 7 & 3);
        for (long c = 0; c < 10000L * slow; c++) {
            t.step = c % (100 * slow) == 50; t.tick = c == 60;
            t.clk = 0; t.eval(); t.clk = 1; t.eval();
            if (n++ & 1) continue;                        // one pixel is two clocks
            if (t.vs && !vs) { if (line > 500 && frame++ % every == 0) fwrite(f.data(), 1, f.size(), stdout); line = -1000; }
            if (!t.vs && vs) line = 666 - 643 >= 0 ? -23 - 1 : 0;
            if (t.hs && !hs) since_h = 0; else since_h++;
            if (!t.hs && hs) { x = -64; line++; } else x++;
            vs = t.vs; hs = t.hs; y = line;
            if (x >= 0 && x < 800 && y >= 0 && y < 600) { unsigned char *p = &f[(y * 800 + x) * 3]; p[0] = t.r * 17; p[1] = t.g * 17; p[2] = t.b * 17; }
        }
    }
}
