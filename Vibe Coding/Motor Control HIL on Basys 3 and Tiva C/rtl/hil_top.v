// Motor hardware-in-the-loop simulator, top level for the Basys 3 (100 MHz).
//
// sw[15] = 0  lockstep: each valid STEP frame advances the motor by exactly one 100 us
//             control period, then the sensor values are sent back. Fully deterministic.
// sw[15] = 1  direct link: the Tiva C is plugged into Pmod JC and the motor runs in real time.
//             PWM/DIR/EN come in, encoder and sensor data go out. sw[7:0] break things:
//             0 encoder cut, 1 encoder line A stuck, 2 current sensor dead, 3 sensor offset,
//             4 rotor jammed, 5 supply 14 V, 6 load 4 A, 7 sensor noise. sw[9:8] scope speed.
//             A USB mouse does the same with a click on the names on the monitor.
`include "params.vh"
module hil_top #(
    parameter DIV = 100,                            // 1 Mbaud
    parameter GAP = 200_000
) (
    input  wire        clk,
    input  wire        btnC,                        // reset
    input  wire [15:0] sw,
    input  wire        RsRx,
    output wire        RsTx,
    input  wire        jc_pwm, jc_dir, jc_en, jc_sample, jc_reset_n,
    output wire        jc_enc_a, jc_enc_b, jc_data,
    output wire [3:0]  vga_r, vga_g, vga_b,
    output wire        vga_hs, vga_vs,
    inout  wire        ps2_clk, ps2_data,           // USB mouse through the board's helper chip
    output wire [15:0] led,
    output wire [6:0]  seg,
    output wire [3:0]  an
);
    // ---- inputs ---------------------------------------------------------------
    wire rx, sw15, rst_btn, x_pwm, x_dir, x_en, x_smp, x_up;
    wire [9:0] xsw;
    sync2 #(.INIT(1)) s_rx (.clk(clk), .d(RsRx), .q(rx));
    sync2 #(.W(17))   s_in (.clk(clk), .d({btnC, sw[15], jc_pwm, jc_dir, jc_en, jc_sample, jc_reset_n, sw[9:0]}),
                                       .q({rst_btn, sw15, x_pwm, x_dir, x_en, x_smp, x_up, xsw}));
    reg  usb_mode;                                  // register 13: the PC can select lockstep although sw[15] is up
    wire wired = sw15 && !usb_mode;
    reg [3:0] por = 4'hF;
    reg       rst = 1'b1;
    always @(posedge clk) begin por <= {por[2:0], 1'b0}; rst <= por[3] | rst_btn; end

    // ---- mouse: a click on a fault name on the monitor works like its switch, a right click repairs everything
    wire m_cl, m_dl, m_left, m_right, m_found;  wire [9:0] m_x, m_y;  reg [7:0] mflt;
    assign ps2_clk  = m_cl ? 1'b0 : 1'bz;
    assign ps2_data = m_dl ? 1'b0 : 1'bz;
    ps2_mouse u_mouse (.clk(clk), .rst(rst), .c_in(ps2_clk), .d_in(ps2_data), .c_low(m_cl), .d_low(m_dl),
                       .px(m_x), .py(m_y), .left(m_left), .right(m_right), .found(m_found));
    wire       m_on  = (m_y >= 10'd560) && (m_y < 10'd592) && (m_x < 10'd512);
    wire [2:0] m_sel = {m_y >= 10'd576, m_x[8:7]};
    wire [9:0] xs = {xsw[9:8], xsw[7:0] | mflt};
    always @(posedge clk)
        if (rst || !wired || m_right) mflt <= 8'd0;
        else if (m_left && m_on) mflt[m_sel] <= ~mflt[m_sel];

    // ---- UART and framing -----------------------------------------------------
    wire [7:0] rxd, txd;  wire rxv, txs, txr;
    wire [7:0] f_type;  wire [15:0] f_seq;  wire [63:0] f_pay;  wire f_ok, f_bad;
    uart_rx  #(.DIV(DIV)) u_rx (.clk(clk), .rst(rst), .rx(rx), .data(rxd), .valid(rxv));
    frame_rx #(.GAP(GAP)) u_fr (.clk(clk), .rst(rst), .data(rxd), .valid(rxv), .ftype(f_type),
                                .seq(f_seq), .payload(f_pay), .ok(f_ok), .bad(f_bad));
    reg         t_start;  reg [7:0] t_type;  reg [3:0] t_len;  reg [15:0] t_seq;
    reg  [95:0] t_pay;    wire t_ready;
    frame_tx u_ft (.clk(clk), .rst(rst), .start(t_start), .ftype(t_type), .len(t_len), .seq(t_seq),
                   .payload(t_pay), .ready(t_ready), .tx_data(txd), .tx_start(txs), .tx_ready(txr));
    uart_tx  #(.DIV(DIV)) u_tx (.clk(clk), .rst(rst), .data(txd), .start(txs), .ready(txr), .tx(RsTx));

    // ---- registers (motor parameters, faults) ----------------------------------
    reg signed [17:0] kv, kr, ke, kt, kb, kth;
    reg signed [24:0] iload, icoul;
    reg [15:0] vbus;
    reg [3:0]  fault;
    reg        noise;
    wire [7:0]  wa = f_pay[7:0];
    wire [31:0] wd = f_pay[39:8];

    // values the motor really sees: in direct-link mode the slide switches can break things
    reg signed [17:0] kv_e;  reg signed [24:0] iload_e, icoul_e;
    reg [15:0] vbus_e;  reg [3:0] fault_e;  reg noise_e;  reg broken;
    always @(posedge clk) begin
        kv_e    <= (wired && xs[5]) ? `KV14 : kv;
        vbus_e  <= (wired && xs[5]) ? 16'd14000 : vbus;
        icoul_e <= (wired && xs[4]) ? 25'sd7864320 : icoul;         // 30 A
        iload_e <= (wired && xs[6]) ? iload + 25'sd1048576 : iload; // + 4 A
        fault_e <= wired ? fault | xs[3:0] : fault;
        noise_e <= noise | (wired & xs[7]);
        broken  <= (fault_e != 0) | (icoul_e[23:22] != 0) | (vbus_e < 16'd16000);
    end

    // ---- control ----------------------------------------------------------------
    localparam STEP = 8'h01, WRITE = 8'h02, SENSE = 8'h81, ACK = 8'h82, TRUTH = 8'h84, NAK = 8'h8F,
               READ = 8'h03, TRACE = 8'h85, STAT = 8'h86;
    localparam IDLE=0, RUN=1, SETTLE=2, SAMPLE=3, SEND=4, SEND2=5, DUMP=6, DUMP2=7;
    reg [2:0]  st;
    reg [15:0] last_seq;
    reg [13:0] tick;                                // clocks inside the control period
    reg [16:0] act, shd;                            // {enable, duty}: active and shadow command
    reg        prst;                                // plant reset
    reg [2:0]  wait_c;
    reg        lk_sample;
    wire       plant_rst = rst | prst;
    wire       running = (st == RUN);

    // compare value = round(|duty| * 2500 / 32768)
    wire [15:0] mag  = (act[15:0] == 16'h8000) ? 16'd32767 : act[15] ? -act[15:0] : act[15:0];
    reg  [27:0] cm0;  reg [11:0] cmp;
    always @(posedge clk) begin cm0 <= mag[14:0] * 12'd2500 + 28'd16384; cmp <= cm0[26:15]; end

    // PWM starts three clocks into RUN so that cmp has settled
    wire carrier_on = running && (tick >= 14'd3) && (tick < 14'd10003);
    wire g_pwm;
    pwm_gen u_pwm (.clk(clk), .run(carrier_on), .cmp(cmp), .pwm(g_pwm));

    // ---- 1 us windows: count how long the bridge input was high ------------------
    reg  [6:0] wc;  reg [6:0] hi;  reg signed [7:0] vcnt;  reg pstart;
    wire       count_on = wired | carrier_on;
    wire       pin   = wired ? x_pwm : g_pwm;
    wire       dir   = wired ? x_dir : act[15];
    wire       en    = wired ? x_en  : act[16];
    wire [6:0] hi_n  = hi + pin;
    always @(posedge clk) begin
        pstart <= 1'b0;
        if (plant_rst || !count_on) begin wc <= 0; hi <= 0; end
        else if (wc == 7'd99) begin
            wc <= 0; hi <= 0; pstart <= 1'b1;
            vcnt <= dir ? -$signed({1'b0, hi_n}) : $signed({1'b0, hi_n});
        end else begin wc <= wc + 1'b1; hi <= hi_n; end
    end

    // ---- motor and sensors ---------------------------------------------------------
    wire signed [24:0] i25, w25;  wire signed [55:0] th;  wire pdone;
    plant u_plant (.clk(clk), .rst(plant_rst), .start(pstart), .enable(en), .vcnt(vcnt),
                   .kv(kv_e), .kr(kr), .ke(ke), .kt(kt), .kb(kb), .kth(kth),
                   .iload(iload_e), .icoul(icoul_e), .i25(i25), .w25(w25), .th(th), .done(pdone));
    wire [1:0] ab;  wire [15:0] pos;
    encoder u_enc (.clk(clk), .rst(plant_rst), .q(th[41:40]), .freeze(fault_e[0]), .a_stuck(fault_e[1]),
                   .ab(ab), .pos(pos));
    wire signed [11:0] iadc;  wire adc_v, sens_tx;
    reg smp_d;  always @(posedge clk) smp_d <= x_smp;
    wire edge_smp = wired && x_smp && !smp_d;
    adc_model u_adc (.clk(clk), .rst(plant_rst), .sample(wired ? edge_smp : lk_sample), .i25(i25),
                     .noise(noise_e), .offset(fault_e[3]), .zero(fault_e[2]), .code(iadc), .valid(adc_v));
    sens_link u_sens (.clk(clk), .rst(rst), .code_valid(adc_v & wired), .code(iadc), .vbus(vbus_e), .tx(sens_tx));
    wire [11:0] tstat;  wire tfresh;
    stat_rx u_stat (.clk(clk), .rst(rst), .pulse(x_smp & wired), .stat(tstat), .fresh(tfresh));
    // the outputs only drive the connector in direct-link mode
    assign jc_enc_a = wired ? ab[1]   : 1'bz;
    assign jc_enc_b = wired ? ab[0]   : 1'bz;
    assign jc_data  = wired ? sens_tx : 1'bz;

    // ---- 100 us tick, recorder, reaction time -----------------------------------------
    reg [6:0]  us;  reg pt;  reg signed [15:0] dsum, duty_m;  wire tsync;
    always @(posedge clk) begin
        pt <= 1'b0;
        if (plant_rst || tsync) begin us <= 0; dsum <= 0; end
        else if (pdone) begin
            if (us == 7'd99) begin us <= 0; pt <= 1'b1; duty_m <= dsum + vcnt; dsum <= 0; end
            else begin us <= us + 1'b1; dsum <= dsum + vcnt; end
        end
        if (rst) duty_m <= 0;
    end
    reg  t_arm, t_clr, ev_push;  reg [20:0] ev_hdr;  wire ev_fire;  wire [4:0] ev_reg;  wire [31:0] ev_val;
    reg  [11:0] t_addr;  wire [63:0] t_data;  wire [12:0] t_count;  reg [31:0] ev_wd;
    trace u_trace (.clk(clk), .rst(rst), .arm(t_arm), .clear(t_clr), .en(en), .tick(pt), .sync(tsync),
                   .din({en, duty_m[14:0], pos, i25[24:9], w25[24:9]}), .ev_push(ev_push), .ev_in({ev_hdr, ev_wd}),
                   .ev_fire(ev_fire), .ev_reg(ev_reg), .ev_val(ev_val), .raddr(t_addr), .rdata(t_data), .count(t_count));
    reg [31:0] n_smp;  reg [15:0] react;  reg timing_r, brk_d;  reg [6:0] c1;  reg [6:0] c2;
    always @(posedge clk) begin                     // reaction time in steps of 100 us
        brk_d <= broken;
        if (rst) begin n_smp <= 0; react <= 0; timing_r <= 0; c1 <= 0; c2 <= 0; end
        else begin
            if (edge_smp) n_smp <= n_smp + 1'b1;
            if (broken && !brk_d && wired && en) begin timing_r <= 1'b1; react <= 0; c1 <= 0; c2 <= 0; end
            else if (timing_r) begin
                if (!en) timing_r <= 1'b0;
                else if (!broken) begin timing_r <= 1'b0; react <= 0; end
                else if (c1 == 7'd99) begin
                    c1 <= 0; if (c2 == 7'd99) begin c2 <= 0; if (react != 16'd9999) react <= react + 1'b1; end else c2 <= c2 + 1'b1;
                end else c1 <= c1 + 1'b1;
            end
        end
    end

    wire [95:0] truth = {th[55:24], {{7{w25[24]}}, w25}, {{7{i25[24]}}, i25}};
    wire [7:0]  status = {7'd0, wired};

    reg [15:0] d_left;  reg [1:0] d_wait;
    always @(posedge clk) begin
        t_start <= 1'b0; prst <= 1'b0; lk_sample <= 1'b0; t_arm <= 1'b0; t_clr <= 1'b0; ev_push <= 1'b0;
        if (rst) begin
            st <= IDLE; last_seq <= 0; tick <= 0; act <= 0; shd <= 0; wait_c <= 0;
            t_type <= 0; t_len <= 0; t_seq <= 0; t_pay <= 0;
            kv <= `KV0; kr <= `KR0; ke <= `KE0; kt <= `KT0; kb <= `KB0; kth <= `KTH0;
            iload <= 0; icoul <= `ICOUL0; vbus <= `VBUS0; fault <= 0; noise <= 0;
            t_addr <= 0; d_left <= 0; d_wait <= 0; ev_hdr <= 0; ev_wd <= 0; usb_mode <= 1'b0;
        end else begin
        if (ev_fire) case (ev_reg)                  // timed writes of the recorder
            5'h1: kv <= ev_val[17:0];  5'h7: iload <= ev_val[24:0];  5'h8: icoul <= ev_val[24:0];
            5'h9: vbus <= ev_val[15:0];  5'hA: fault <= ev_val[3:0];  default: ;
        endcase
        case (st)
            IDLE: if (f_ok) begin
                t_seq <= f_seq;
                if (f_type == STEP) begin
                    if (wired || f_seq == last_seq) st <= SEND;      // wired: snapshot; else resend
                    else if (f_seq == last_seq + 16'd1) begin
                        last_seq <= f_seq;
                        act <= shd; shd <= {f_pay[16], f_pay[15:0]};
                        tick <= 0; st <= RUN;
                    end else begin
                        t_type <= NAK; t_len <= 4'd2; t_pay <= last_seq; t_start <= 1'b1;
                    end
                end else if (f_type == WRITE) begin
                    t_type <= ACK; t_len <= 4'd5; t_pay <= {wd, wa}; t_start <= 1'b1;
                    case (wa[4:0])
                        5'h0: if (wd[0]) begin prst <= 1'b1; last_seq <= 0; act <= 0; shd <= 0; end
                        5'h1: kv  <= wd[17:0];
                        5'h2: kr  <= wd[17:0];
                        5'h3: ke  <= wd[17:0];
                        5'h4: kt  <= wd[17:0];
                        5'h5: kb  <= wd[17:0];
                        5'h6: kth <= wd[17:0];
                        5'h7: iload <= wd[24:0];
                        5'h8: icoul <= wd[24:0];
                        5'h9: vbus  <= wd[15:0];
                        5'hA: fault <= wd[3:0];
                        5'hB: noise <= wd[0];
                        5'hF: t_pay <= {`HIL_ID, wa};
                        5'h10: begin t_arm <= wd[0]; t_clr <= wd[1]; end
                        5'h11: ev_hdr <= {wd[20:16], wd[15:0]};      // register, time
                        5'h13: usb_mode <= wd[0];
                        5'h12: begin ev_wd <= wd; ev_push <= 1'b1; end
                        default: ;
                    endcase
                end else if (f_type == READ) begin   // recorder contents, or the status frame at FFFF
                    if (f_pay[15:0] == 16'hFFFF) begin
                        t_type <= STAT; t_len <= 4'd12; t_start <= 1'b1;
                        t_pay <= {3'd0, tfresh, tstat, 3'd0, t_count, react, n_smp, xs[7:0], 4'd0, m_found, x_up, en, wired};
                    end else begin
                        t_addr <= f_pay[11:0]; d_left <= f_pay[31:16]; d_wait <= 0;
                        if (f_pay[31:16] != 0) st <= DUMP;
                    end
                end
            end
            DUMP: begin
                d_wait <= d_wait + 1'b1;
                if (d_wait == 2'd2) st <= DUMP2;
            end
            DUMP2: if (t_ready && !t_start) begin
                t_type <= TRACE; t_len <= 4'd8; t_seq <= {4'd0, t_addr}; t_pay <= t_data; t_start <= 1'b1;
                t_addr <= t_addr + 1'b1; d_left <= d_left - 1'b1; d_wait <= 0;
                st <= (d_left == 1) ? IDLE : DUMP;
            end
            RUN: begin
                tick <= tick + 1'b1;
                if (tick == 14'd10040) begin st <= SETTLE; wait_c <= 0; end   // last step done
            end
            SETTLE: begin
                wait_c <= wait_c + 1'b1;
                if (wait_c == 3'd4) begin lk_sample <= 1'b1; st <= SAMPLE; wait_c <= 0; end
            end
            SAMPLE: begin wait_c <= wait_c + 1'b1; if (wait_c == 3'd3) st <= SEND; end
            SEND: if (t_ready && !t_start) begin
                t_type <= SENSE; t_len <= 4'd7;
                t_pay <= {status, vbus_e, {{4{iadc[11]}}, iadc}, pos};
                t_start <= 1'b1; st <= SEND2;
            end
            SEND2: if (t_ready && !t_start) begin
                t_type <= TRUTH; t_len <= 4'd12; t_pay <= truth;
                t_start <= 1'b1; st <= IDLE;
            end
            default: st <= IDLE;
        endcase
        end
    end

    // ---- VGA scope
    reg [23:0] wabs;  reg [30:0] rpm;
    vga_scope u_vga (.clk(clk), .rst(rst), .step(pdone), .tick(pt), .i25(i25), .w25(w25), .ang(th[55:46]),
        .duty(duty_m), .rpm(rpm[30:17]), .en(en), .wired(wired), .stat(tstat), .fresh(tfresh), .react(react), .timing_r(timing_r),
        .brk(broken), .sws(xs), .mx(m_x), .my(m_y), .mshow(m_found), .mon(m_on), .msel(m_sel), .r(vga_r), .g(vga_g), .b(vga_b), .hs(vga_hs), .vs(vga_vs));

    // ---- front panel ------------------------------------------------------------------
    // rpm = |w25| * 60*1024/(2 pi)/2^24 = (|w25| >> 9) * 39112 >> 17
    always @(posedge clk) begin
        wabs <= w25[24] ? -w25[23:0] : w25[23:0];
        rpm  <= wabs[23:9] * 16'd39112;
    end
    seg7 u_seg (.clk(clk), .value(rpm[30:17]), .seg(seg), .an(an));

    reg [26:0] hb = 0;  reg [23:0] link = 0;  reg [23:0] iabs;  reg [7:0] bar;  integer k;
    always @(posedge clk) begin
        hb <= hb + 1'b1;
        if (f_ok) link <= 24'hFFFFFF; else if (link != 0) link <= link - 1'b1;
        iabs <= i25[24] ? -i25[23:0] : i25[23:0];
        for (k = 0; k < 8; k = k + 1) bar[k] <= iabs[23:18] > (k * 2);     // 2 A per LED
    end
    assign led = {bar, fault_e, wired, en, |link, hb[26]};
endmodule
