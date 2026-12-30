// Draws the monitor picture from the real Verilog. The ECU runs its real C code (firmware/app.c, uds.c, isotp.c) on a second can_core.
// Usage: Vscreen_top script out_prefix [every]      script lines: <ms> move x y | click | rclick | wheel n | shot name | end
// With "every" > 0 every n-th picture goes to stdout as raw RGB (800 x 600).
#include "Vscreen_top.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
extern "C" {
#include "app.h"
#include "isotp.h"
#include "uds.h"
}
typedef std::vector<unsigned char> Img;
static Vscreen_top *t; static uint64_t now_clk;
// ---------------- ECU: the same calls as firmware/main.c
static app_t app; static uds_t uds; static isotp_t tp; static uint8_t ans[UDS_MAX];
struct Box { bool full; uint16_t id; uint8_t d[8]; }; static Box box[2];
static int put(int b, uint16_t id, const uint8_t *d) { if (box[b].full) return 0; box[b].full = true; box[b].id = id; memcpy(box[b].d, d, 8); return 1; }
static int answer(void *, const uint8_t d[8]) { return put(1, ID_ANSWER, d); }
static void serve(uint32_t ms) { isotp_poll(&tp, ms); if (tp.rx_ready && !isotp_sending(&tp)) { uint16_t n = uds_request(&uds, tp.rx, tp.rx_len, ans, ms); tp.rx_ready = 0; if (n) isotp_send(&tp, ans, n, ms); } }
static uint64_t pack(const uint8_t *d) { uint64_t v = 0; for (int k = 0; k < 8; k++) v = v << 8 | d[k]; return v; }
static void ecu() {
    static int cur = -1; static uint32_t last = 0, off_until = 0, off_at = 0; static bool was_off = false; uint32_t ms = now_clk / 100000;
    if (t->e_done && cur >= 0) { box[cur].full = false; cur = -1; t->e_req = 0; }
    else if (cur < 0) for (int b = 0; b < 2; b++) if (box[b].full) { cur = b; t->e_id = box[b].id; t->e_dlc = 8; t->e_data = pack(box[b].d); t->e_req = 1; break; }
    if (t->e_val) { uint8_t d[8]; uint64_t v = t->e_rdata; for (int k = 7; k >= 0; k--) { d[k] = v; v >>= 8; } uint16_t id = t->e_rid >> 18; if (id == ID_REQUEST) { isotp_frame(&tp, d, t->e_rdlc, ms); serve(ms); } else app_frame(&app, id, d, t->e_rdlc, ms); }
    if (t->e_off && !was_off) { was_off = true; off_at = ms; off_until = ms + 50; for (int k = 0; k < 3; k++) uds_fault(&uds, DTC_BUS_OFF, 1); }
    t->erst = now_clk < 100 || (was_off && ms < off_until);                      // stopped for 50 ms, then a fresh start
    if (was_off && ms >= off_until + 4) was_off = false;
    if (ms != last) { last = ms; app_check(&app, &uds, !was_off, ms); uds_poll(&uds, ms); if (ms % 20 == 0) { uint8_t s[8]; app_status(&app, s); put(0, ID_STATUS, s); } if (off_at && ms - off_at == 1000) uds_fault(&uds, DTC_BUS_OFF, 0); }
    if (now_clk % 1000 == 0) serve(ms);
}
// ---------------- PS/2 mouse with a wheel; one step every 20 us
static std::deque<int> out; static void mouse() {
    static int st = 0, bit = 0, ph = 0, rx = 0, rate[3] = {0}, wait = 0, want = 0; static bool wheel = false; static int fr = 0;
    bool c = t->pc, d = t->pd;
    if (st == 0) {
        if (!c) st = 1; else if (wait > 0) wait--; else if (!out.empty()) { int b = out.front(); out.pop_front(); fr = (1 << 10) | (!__builtin_parity(b)) << 9 | b << 1; bit = 0; ph = 0; st = 3; }
    } else if (st == 1) { if (c && !d) { st = 2; bit = 0; ph = 0; rx = 0; } else if (c) st = 0; }
    else if (st == 2) {                                                       // the host sends: 8 data, parity, stop, then we acknowledge
        if (ph == 0) t->mc = 1; if (ph == 2) { t->mc = 0; } if (ph == 3) { if (bit < 10) rx |= d << bit; if (bit == 9) t->md = 1; if (bit == 10) t->md = 0; bit++; }
        ph = (ph + 1) & 3;
        if (bit == 11) {
            int b = rx & 255; st = 0; wait = 10; out.clear(); out.push_back(0xFA);
            if (want) { rate[0] = rate[1]; rate[1] = rate[2]; rate[2] = b; want = 0; if (rate[0] == 200 && rate[1] == 100 && rate[2] == 80) wheel = true; }
            else if (b == 0xF3) want = 1; else if (b == 0xF2) out.push_back(wheel ? 3 : 0);
        }
    } else { if (ph == 0) t->md = !(fr >> bit & 1); if (ph == 1) t->mc = 1; if (ph == 3) { t->mc = 0; if (++bit == 11) { t->md = 0; st = 0; wait = 5; } } ph = (ph + 1) & 3; }
}
static void packet(int btn, int dx, int dy, int dz) { out.push_back(8 | btn | (dx < 0) << 4 | (dy < 0) << 5); out.push_back(dx & 255); out.push_back(dy & 255); out.push_back(dz & 255); }
static void ppm(const std::string &n, const Img &f) { FILE *o = fopen(n.c_str(), "wb"); fprintf(o, "P6 800 600 255\n"); fwrite(f.data(), 1, f.size(), o); fclose(o); }
int main(int argc, char **argv) {
    std::ifstream in(argv[1]); std::string pre = argv[2], line; int every = argc > 3 ? atoi(argv[3]) : 0; std::vector<std::pair<int, std::string>> S; while (std::getline(in, line)) if (!line.empty() && line[0] != '#') { std::istringstream q(line); int ms; q >> ms; std::string r; std::getline(q, r); S.push_back({ms, r}); }
    t = new Vscreen_top; t->clk = 0; app_init(&app, 130, 0); uds_init(&uds, 0, 0, app_dtcs, APP_N_DTC, 1); isotp_init(&tp, answer, 0);
    Img f(800 * 600 * 3), full(f); int px = 400, py = 300, tx = 400, ty = 300; size_t k = 0; int x = 0, y = 0, hs = 0, vs = 0, frame = 0; std::string shot;
    for (now_clk = 0;; now_clk++) {
        t->rst = now_clk < 50; ecu(); if (now_clk % 2000 == 0) mouse();
        if (now_clk % 1200000 == 0 && out.empty() && (px != tx || py != ty)) { auto lim = [](int v) { return v > 40 ? 40 : v < -40 ? -40 : v; }; int dx = lim((tx - px + (tx > px ? 5 : -5)) / 6), dy = lim((ty - py + (ty > py ? 5 : -5)) / 6); if (abs(tx - px) < 7) dx = tx - px; if (abs(ty - py) < 7) dy = ty - py; packet(0, dx, -dy, 0); px += dx; py += dy; }
        if (now_clk % 100000 == 0) while (k < S.size() && S[k].first <= (int)(now_clk / 100000)) {
            std::istringstream q(S[k++].second); std::string a; q >> a;
            if (a == "move") q >> tx >> ty; else if (a == "click") { packet(1, 0, 0, 0); packet(0, 0, 0, 0); } else if (a == "rclick") { packet(2, 0, 0, 0); packet(0, 0, 0, 0); }
            else if (a == "wheel") { int n; q >> n; while (n) { int s = n > 7 ? 7 : n < -7 ? -7 : n; packet(0, 0, 0, -s); n -= s; } } else if (a == "shot") q >> shot; else if (a == "end") return 0;
        }
        t->clk = 0; t->eval(); t->clk = 1; t->eval();
        if (now_clk & 1) continue;
        if (t->vs && !vs) { if (y > 500) { if (!shot.empty()) { ppm(pre + shot + ".ppm", f); shot.clear(); } if (every && frame % every == 0) fwrite(f.data(), 1, f.size(), stdout); frame++; } }
        if (!t->vs && vs) y = -24;
        if (!t->hs && hs) { x = -64; y++; } else x++;
        vs = t->vs; hs = t->hs;
        if (x >= 0 && x < 800 && y >= 0 && y < 600) { unsigned char *p = &f[(y * 800 + x) * 3]; p[0] = t->r * 17; p[1] = t->g * 17; p[2] = t->b * 17; }
    }
}
