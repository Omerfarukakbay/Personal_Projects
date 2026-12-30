// The car around the ECU. The Tiva C is plugged into Pmod JC; its CAN controller sends on JC9 and listens on JC8.
// The FPGA forms the bus (wired AND of all participants) and contains three more nodes:
//   V: engine and brake control units (vehicle.v)     G: gateway, sends frames for the PC
//   M: monitor, only listens and reports everything to the PC; it can never switch itself off
// Faults on demand: single inverted bits at an exact place (injector.v), silent nodes, wrong vehicle messages.
// Without a PC: the car drives by itself; the VGA monitor shows everything (vga_bus.v) and tester.v reads the fault memory.
//   USB mouse: left click on a button = break / repair, right click = repair everything and drive automatically, wheel = vehicle speed.
//   sw[0] car off, sw[6:1] the first six faults (see vehicle.v).
module lab_top #(parameter DIV = 25, parameter MS = 100_000, parameter REFRESH = 23, parameter MOUSE = 23'd1_000_000) (    // 4 Mbaud
    input  wire        clk, btnC,
    input  wire [15:0] sw,
    input  wire        RsRx,
    output wire        RsTx,
    input  wire        jc_tx,                       // JC9 = PB7, joined with PB5 (CAN0Tx) by a cable
    output wire        jc_bus,                      // JC8 = PB6, joined with PB4 (CAN0Rx) by a cable
    output wire [15:0] led,
    output wire [6:0]  seg,
    output wire [3:0]  an,
    output wire [3:0]  vga_r, vga_g, vga_b,
    output wire        vga_hs, vga_vs,
    inout  wire        ps2_clk, ps2_data
);
    reg [7:0] por = 8'hFF;  always @(posedge clk) por <= {por[6:0], btnC};
    reg rst = 1;  always @(posedge clk) rst <= |por;
    wire [6:0] s;  sync2 #(.W(7)) u_sw (.clk(clk), .d(sw[6:0]), .q(s));

    // ---- registers written by the PC
    reg [2:0]  ctrl;                                // [0] gateway silent (does not even acknowledge) [1] vehicle on [2] driving profile
    reg [5:0]  vfault;  reg [15:0] rpm_set, speed_set;
    reg        auto;                                // built-in tester on (the PC switches it off while it is testing itself)
    wire von = ctrl[1] & !s[0], prof = ctrl[2] & !s[0];

    // ---- messages from the PC
    wire [7:0] rxd, txd;  wire rxv, txs, txr, uart_in;
    sync2 #(.W(1), .INIT(1)) u_u (.clk(clk), .d(RsRx), .q(uart_in));
    uart_rx #(.DIV(DIV)) u_urx (.clk(clk), .rst(rst), .rx(uart_in), .data(rxd), .valid(rxv));
    uart_tx #(.DIV(DIV)) u_utx (.clk(clk), .rst(rst), .data(txd), .start(txs), .ready(txr), .tx(RsTx));
    wire [7:0] ct;  wire [15:0] cs;  wire [127:0] cp;  wire cok;
    msg_rx u_mr (.clk(clk), .rst(rst), .data(rxd), .valid(rxv), .ftype(ct), .seq(cs), .payload(cp), .ok(cok));
    localparam C_SEND = 8'h10, C_WRITE = 8'h11, C_STATUS = 8'h12, C_READ = 8'h13, A_ACK = 8'h50, A_EVENT = 8'h51, A_STATUS = 8'h52, A_REC = 8'h53;
    wire [31:0] val = cp[39:8];
    wire wr = cok && ct == C_WRITE;
    wire arm = wr && cp[7:0] == 8'd4, flush = wr && cp[7:0] == 8'd5, rec_go = wr && cp[7:0] == 8'd6;
    always @(posedge clk) begin
        if (wr) case (cp[7:0]) 8'd0: ctrl <= val[2:0]; 8'd1: vfault <= val[5:0]; 8'd2: rpm_set <= val[15:0]; 8'd3: speed_set <= val[15:0]; 8'd7: auto <= val[0]; default: ; endcase
        if (rst) begin ctrl <= 3'b110; auto <= 1'b1; vfault <= 0; rpm_set <= 16'd800; speed_set <= 0; end
    end

    // ---- the bus
    wire tg, tv, flip;
    wire line = (jc_tx & (tg | ctrl[0]) & tv) ^ flip;
    assign jc_bus = line;
    wire rx;  sync2 #(.W(1), .INIT(1)) u_rx (.clk(clk), .d(line), .q(rx));

    // ---- mouse
    wire [15:0] speed;
    wire m_cl, m_dl, m_l, m_r, m_t, m_found, m_wheel;  wire [9:0] m_x, m_y;  wire signed [3:0] m_dz;  wire [3:0] m_btn;  reg [7:0] mf;  reg clr;
    assign ps2_clk = m_cl ? 1'b0 : 1'bz;  assign ps2_data = m_dl ? 1'b0 : 1'bz;
    ps2_mouse #(.US(MS / 1000), .RETRY(MOUSE)) u_mouse (.clk(clk), .rst(rst), .c_in(ps2_clk), .d_in(ps2_data), .c_low(m_cl), .d_low(m_dl), .px(m_x), .py(m_y), .left(m_l), .right(m_r), .turn(m_t), .dz(m_dz), .found(m_found), .wheel(m_wheel));
    wire fix = m_r || (m_l && m_btn == 4'd8);       // repair everything
    reg  hand;  reg [15:0] hv;                      // speed set with the wheel, 2 km/h per notch
    wire signed [17:0] hn = $signed({2'b00, hand ? hv : speed}) + m_dz * $signed(18'sd200);
    always @(posedge clk) begin
        clr <= m_l && m_btn == 4'd9;
        if (m_l && !m_btn[3]) mf[m_btn[2:0]] <= ~mf[m_btn[2:0]];
        if (m_t && von) begin hand <= 1'b1; hv <= hn < 0 ? 16'd0 : hn > 25000 ? 16'd25000 : hn[15:0]; end
        if (fix) begin mf <= 0; hand <= 1'b0; end
        if (rst) begin mf <= 0; hand <= 0; hv <= 0; clr <= 0; end
        if (wr && cp[7:0] == 8'd7) begin mf <= 0; hand <= 1'b0; end                  // the PC takes over or lets go
    end
    wire [5:0] vf = vfault | s[6:1] | mf[5:0];

    // ---- vehicle
    reg [15:0] pv;  reg up;  reg [$clog2(MS)-1:0] pd;
    always @(posedge clk) begin
        pd <= pd == MS-1 ? 0 : pd + 1'b1;
        if (pd == 0) begin if (up) begin pv <= pv + 1'b1; if (pv == 16'd15999) up <= 0; end else begin pv <= pv - 1'b1; if (pv == 16'd1) up <= 1; end end
        if (rst || !prof) begin pv <= 0; up <= 1; pd <= 1; end
    end
    assign speed = hand ? hv : prof ? pv : speed_set;  wire [15:0] rpm = (hand | prof) ? 16'd800 + speed[15:2] : rpm_set;
    wire v_req, v_done, v_err;  wire [10:0] v_id;  wire [63:0] v_data;  wire [8:0] v_tec;
    vehicle #(.MS(MS)) u_v (.clk(clk), .rst(rst), .on(von), .fault(vf), .rpm(rpm), .speed(speed), .tx_req(v_req), .tx_id(v_id), .tx_data(v_data), .tx_done(v_done));
    can_core V (.clk(clk), .rst(rst | !von), .rx(rx), .tx(tv), .tx_req(v_req), .tx_ide(1'b0), .tx_rtr(1'b0), .tx_id({v_id, 18'd0}), .tx_dlc(4'd8), .tx_data(v_data), .tx_done(v_done),
        .rx_valid(), .rx_ide(), .rx_rtr(), .rx_id(), .rx_dlc(), .rx_data(), .err(v_err), .err_code(), .arb_lost(), .tec(v_tec), .rec(), .passive(), .bus_off(), .sample_tick(), .busy(),
        .bit_start(), .field(), .pos(), .next_stuff(), .mine(), .now_id());

    // ---- gateway: queue of 64 frames to send.  payload: flags [0] extended [1] remote, identifier (4 bytes), length, 8 data bytes
    reg [98:0] q [0:63];  reg [5:0] qw, qr;  reg [98:0] g;  reg g_req, q_ok;  reg [15:0] last_seq;  reg seen;
    wire [5:0] qn = qw - qr;  wire t_push;  wire [63:0] t_frame;  reg t_wait;  reg [63:0] t_hold;
    wire push = cok && ct == C_SEND && !(seen && cs == last_seq) && qn != 6'd63;     // a repeated message is acknowledged but not sent twice
    wire [63:0] pd8 = {cp[55:48], cp[63:56], cp[71:64], cp[79:72], cp[87:80], cp[95:88], cp[103:96], cp[111:104]};
    wire [28:0] pid = cp[0] ? cp[36:8] : {cp[18:8], 18'd0};
    wire g_done, g_val, g_ide, g_rtr, g_err, g_bs, g_ns, g_off, g_st;  wire [28:0] g_id, g_now;  wire [3:0] g_dlc;  wire [63:0] g_dat;  wire [2:0] g_code;
    wire [8:0] g_tec;  wire [7:0] g_rec;  wire [4:0] g_f;  wire [6:0] g_n;  wire g_me;
    always @(posedge clk) begin
        if (push || (t_wait && !cok)) q[qw] <= push ? {cp[1:0], pid, cp[43:40], pd8} : {2'b00, 11'h7E0, 18'd0, 4'd8, t_hold};
        if (t_wait && !cok && !push) begin t_wait <= 1'b0; qw <= qw + 1'b1; end
        if (t_push && qn < 6'd60) begin t_wait <= 1'b1; t_hold <= t_frame; end
        q_ok <= 1'b0;
        if (cok && ct == C_SEND) begin q_ok <= push || (seen && cs == last_seq); if (push) begin qw <= qw + 1'b1; last_seq <= cs; seen <= 1'b1; end end
        if (g_done) g_req <= 1'b0;
        else if (!g_req && qn != 0) begin g <= q[qr]; qr <= qr + 1'b1; g_req <= 1'b1; end
        if (rst || flush) begin qw <= 0; qr <= 0; g_req <= 0; seen <= 0; t_wait <= 0; end
        if (rst) begin last_seq <= 0; g <= 0; end
    end
    can_core G (.clk(clk), .rst(rst), .rx(rx), .tx(tg), .tx_req(g_req && !ctrl[0]), .tx_ide(g[97]), .tx_rtr(g[98]), .tx_id(g[96:68]), .tx_dlc(g[67:64]), .tx_data(g[63:0]), .tx_done(g_done),
        .rx_valid(), .rx_ide(), .rx_rtr(), .rx_id(), .rx_dlc(), .rx_data(), .err(), .err_code(), .arb_lost(), .tec(g_tec), .rec(g_rec), .passive(), .bus_off(g_off),
        .sample_tick(), .busy(), .bit_start(), .field(), .pos(), .next_stuff(), .mine(g_me), .now_id());
    can_core M (.clk(clk), .rst(rst), .rx(rx), .tx(), .tx_req(1'b0), .tx_ide(1'b0), .tx_rtr(1'b0), .tx_id(29'd0), .tx_dlc(4'd0), .tx_data(64'd0), .tx_done(),
        .rx_valid(g_val), .rx_ide(g_ide), .rx_rtr(g_rtr), .rx_id(g_id), .rx_dlc(g_dlc), .rx_data(g_dat), .err(g_err), .err_code(g_code), .arb_lost(), .tec(), .rec(), .passive(), .bus_off(),
        .sample_tick(g_st), .busy(), .bit_start(g_bs), .field(g_f), .pos(g_n), .next_stuff(g_ns), .mine(), .now_id(g_now));
    // faults 6 and 7 of the monitor: a random bit about ten times a second; every message of the ECU
    reg m_arm;  reg [31:0] m_cfg;  reg [1:0] mfo;  reg [$clog2(MS)-1:0] m_div;  reg [6:0] m_ms;  reg [15:0] lf;
    always @(posedge clk) begin
        m_arm <= 1'b0; mfo <= mf[7:6]; lf <= {lf[14:0], lf[15] ^ lf[13] ^ lf[12] ^ lf[10]};
        m_div <= m_div == MS-1 ? 0 : m_div + 1'b1; if (m_div == 0) m_ms <= m_ms == 7'd99 ? 7'd0 : m_ms + 1'b1;
        if (mfo != mf[7:6]) begin m_arm <= 1'b1; m_cfg <= mf[7] ? {8'd255, 11'h2A0, 1'b0, 7'd5, 5'd11} : 32'd0; end
        else if (mf[7:6] == 2'b01 && m_div == 0 && m_ms == 0) begin m_arm <= 1'b1; m_cfg <= {8'd1, 11'd0, 1'b1, 1'b0, lf[5:0], 5'd11}; end
        if (rst) begin m_arm <= 0; m_cfg <= 0; mfo <= 0; m_div <= 0; m_ms <= 0; lf <= 16'hACE1; end
    end
    wire hit;  wire [15:0] n_hit;
    injector u_i (.clk(clk), .rst(rst), .arm(arm || m_arm), .cfg(arm ? val : m_cfg), .bit_start(g_bs), .next_stuff(g_ns), .field(g_f), .pos(g_n), .id(g_now[10:0]), .flip(flip), .hit(hit), .count(n_hit));
    wire rec_full;  reg [13:0] ra;  wire [15:0] rq;
    recorder u_rec (.clk(clk), .rst(rst), .start(rec_go), .line(rx), .full(rec_full), .addr(ra), .q(rq));

    wire [9:0] dtc;  wire dtc_known;
    tester #(.MS(MS)) u_t (.clk(clk), .rst(rst), .on(auto), .clear(clr), .push(t_push), .frame(t_frame), .rx_valid(g_val && !g_ide && g_id[28:18] == 11'h7E8 && g_dlc == 4'd8), .rx(g_dat), .dtc(dtc), .known(dtc_known));
    vga_bus #(.T01(MS / 10), .REFRESH(REFRESH)) u_vga (.clk(clk), .rst(rst), .val(g_val), .ide(g_ide), .id(g_id), .dlc(g_dlc), .dat(g_dat), .err(g_err), .code(g_code),
        .bstart(g_bs), .bsample(g_st), .blevel(rx), .field(g_f), .pos(g_n), .nstuff(g_ns), .flip(flip), .now_id(g_now[10:0]), .car(von), .speed(speed), .rpm(rpm), .tester(auto), .known(dtc_known), .dtc(dtc),
        .fault({mf[7:6], vf}), .mx(m_x), .my(m_y), .mshow(m_found), .over(m_btn), .r(vga_r), .g(vga_g), .b(vga_b), .hs(vga_hs), .vs(vga_vs));

    // ---- events: time (4 bytes, 100 ns), kind, flags, identifier (4), length, data (8)   kind 0 from another node 1 sent by the gateway 2 error 3 injected bit
    reg [3:0] d10;  reg [31:0] now;
    always @(posedge clk) if (rst) begin d10 <= 0; now <= 0; end else if (d10 == 9) begin d10 <= 0; now <= now + 1'b1; end else d10 <= d10 + 1'b1;
    reg  [4:0] pf;  reg [6:0] pn;  reg pm;                   // place of the bit that is being judged
    always @(posedge clk) if (g_bs) begin pf <= g_f; pn <= g_n; pm <= g_me; end
    (* ram_style = "block" *) reg [151:0] ev [0:511];
    reg [8:0] ew, ew1, ew2, er;  reg [151:0] eo, ei;  reg ewe;  reg [15:0] dropped, eseq;  reg [1:0] est;  reg hit_w;  reg [31:0] hit_t;
    wire [31:0] ida = g_ide ? {3'd0, g_id} : {21'd0, g_id[28:18]};
    function [63:0] rev; input [63:0] x; rev = {x[7:0], x[15:8], x[23:16], x[31:24], x[39:32], x[47:40], x[55:48], x[63:56]}; endfunction
    always @(posedge clk) begin
        ewe <= 1'b0;
        if (hit) begin hit_w <= 1'b1; hit_t <= now; end
        if (g_val)       begin ewe <= 1; ei <= {rev(g_dat), 4'd0, g_dlc, ida, 6'd0, g_rtr, g_ide, 7'd0, g_me, now}; end
        else if (g_err)  begin ewe <= 1; ei <= {23'd0, g_tec, 8'd0, g_rec, 1'b0, pn, 3'd0, pf, 5'd0, g_code, 3'd0, g_now, 7'd0, pm, 8'd2, now}; end
        else if (hit_w)  begin ewe <= 1; hit_w <= 1'b0; ei <= {64'd0, 8'd0, 21'd0, g_now[10:0], 8'd0, 8'd3, hit_t}; end
        if (ewe) begin if (ew + 9'd1 == er) dropped <= dropped + 1'b1; else begin ev[ew] <= ei; ew <= ew + 1'b1; end end
        eo <= ev[er]; ew1 <= ew; ew2 <= ew1;        // the reader sees a new event only when the block RAM delivers it
        if (rst) begin ew <= 0; ew1 <= 0; ew2 <= 0; ewe <= 0; dropped <= 0; hit_w <= 0; end
    end

    // ---- answers to the PC: acknowledge, status, recording, events
    reg  mt_go;  reg [7:0] mt_t;  reg [4:0] mt_l;  reg [15:0] mt_s;  reg [159:0] mt_p;  wire mt_rdy;
    msg_tx u_mt (.clk(clk), .rst(rst), .start(mt_go), .ftype(mt_t), .len(mt_l), .seq(mt_s), .payload(mt_p), .ready(mt_rdy), .tx_data(txd), .tx_start(txs), .tx_ready(txr));
    reg ack, ackok, sta;  reg [15:0] aseq, sseq;  reg [7:0] rl;  reg [3:0] rk;  reg [127:0] rw;  reg ck;     // rl: rows of 8 entries still to be sent
    wire idle = mt_rdy && !mt_go;
    always @(posedge clk) begin
        mt_go <= 1'b0; ck <= cok;
        if (ck && (ct == C_SEND || ct == C_WRITE)) begin ack <= 1'b1; aseq <= cs; ackok <= ct == C_WRITE || q_ok; end
        if (cok && ct == C_STATUS) begin sta <= 1'b1; sseq <= cs; end
        if (est != 0) est <= est + 1'b1;            // two clocks for the block RAM after a change of the address
        if (rl != 0 && rk < 10) begin               // read 8 entries: address, one clock, data
            rk <= rk + 1'b1; if (rk < 7) ra <= ra + 1'b1; if (rk >= 1 && rk <= 8) rw <= {rq, rw[127:16]};
        end
        if (cok && ct == C_READ) begin ra <= {cp[10:0], 3'd0}; rl <= cp[23:16]; rk <= 0; end
        else if (idle) begin
            if (ack)      begin ack <= 1'b0; mt_go <= 1; mt_t <= A_ACK; mt_l <= 5'd2; mt_s <= aseq; mt_p <= {144'd0, 2'd0, 6'd63 - qn, 7'd0, ackok}; end
            else if (sta) begin sta <= 1'b0; mt_go <= 1; mt_t <= A_STATUS; mt_l <= 5'd20; mt_s <= sseq;
                mt_p <= {40'd0, 16'd1, eseq, n_hit, dropped, 6'd0, rec_full, g_off, 7'd0, v_tec, 8'd0, g_rec, 7'd0, g_tec}; end
            else if (rl != 0 && rk == 10) begin mt_go <= 1; mt_t <= A_REC; mt_l <= 5'd16; mt_s <= {5'd0, ra[13:3]}; mt_p <= {32'd0, rw}; rl <= rl - 1'b1; rk <= 0; ra <= ra + 1'b1; end
            else if (er != ew2 && est == 0) begin mt_go <= 1; mt_t <= A_EVENT; mt_l <= 5'd19; mt_s <= eseq; mt_p <= {8'd0, eo}; er <= er + 1'b1; eseq <= eseq + 1'b1; est <= 1; end
        end
        if (rst) begin ack <= 0; ackok <= 0; sta <= 0; rl <= 0; rk <= 0; ra <= 0; er <= 0; eseq <= 0; est <= 1; aseq <= 0; sseq <= 0; mt_t <= 0; mt_l <= 0; mt_s <= 0; mt_p <= 0; rw <= 0; end
    end

    // ---- LEDs: heartbeat, bus error, injected, ECU sends, gateway queue; display: vehicle speed in 0.1 km/h
    reg [26:0] hb;  reg [22:0] l1, l2, l3;
    always @(posedge clk) begin
        hb <= hb + 1'b1;
        l1 <= g_err ? 23'h7FFFFF : l1 - (l1 != 0);  l2 <= hit ? 23'h7FFFFF : l2 - (l2 != 0);  l3 <= (g_val && !g_ide && g_id[28:18] == 11'h2A0) ? 23'h7FFFFF : l3 - (l3 != 0);
    end
    assign led = {hb[26], |l1, |l2, |l3, von, ctrl[0], 4'd0, vf};
    reg [15:0] tenth;  reg [19:0] mul;
    always @(posedge clk) begin mul <= speed * 5'd13; tenth <= {3'd0, mul[19:7]}; end      // about speed / 10 (13/128 = 0.1016)
    seg7 u_s (.clk(clk), .value(tenth[13:0]), .seg(seg), .an(an));
endmodule
