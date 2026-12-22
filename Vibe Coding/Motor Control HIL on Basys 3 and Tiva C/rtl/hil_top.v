// Motor hardware-in-the-loop simulator, top level for the Basys 3 (100 MHz).
//
// sw[15] = 0  lockstep: each valid STEP frame advances the motor by exactly one 100 us
//             control period, then the sensor values are sent back. Fully deterministic.
// sw[15] = 1  wired: the motor runs freely; PWM/DIR/EN come in and encoder + SPI ADC go
//             out on Pmod JA.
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
    input  wire        ja_pwm, ja_dir, ja_en, ja_sck, ja_cs_n,
    output wire        ja_enc_a, ja_enc_b, ja_miso,
    output wire [15:0] led,
    output wire [6:0]  seg,
    output wire [3:0]  an
);
    // ---- inputs ---------------------------------------------------------------
    wire rx, wired, rst_btn, x_pwm, x_dir, x_en, x_sck, x_cs_n;
    sync2 #(.INIT(1)) s_rx (.clk(clk), .d(RsRx), .q(rx));
    sync2 #(.INIT(1)) s_cs (.clk(clk), .d(ja_cs_n), .q(x_cs_n));
    sync2 #(.W(6))    s_in (.clk(clk), .d({btnC, sw[15], ja_pwm, ja_dir, ja_en, ja_sck}),
                                       .q({rst_btn, wired, x_pwm, x_dir, x_en, x_sck}));
    reg [3:0] por = 4'hF;
    reg       rst = 1'b1;
    always @(posedge clk) begin por <= {por[2:0], 1'b0}; rst <= por[3] | rst_btn; end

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

    // ---- control ----------------------------------------------------------------
    localparam STEP = 8'h01, WRITE = 8'h02, SENSE = 8'h81, ACK = 8'h82, TRUTH = 8'h84, NAK = 8'h8F;
    localparam IDLE=0, RUN=1, SETTLE=2, SAMPLE=3, SEND=4, SEND2=5;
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
                   .kv(kv), .kr(kr), .ke(ke), .kt(kt), .kb(kb), .kth(kth),
                   .iload(iload), .icoul(icoul), .i25(i25), .w25(w25), .th(th), .done(pdone));
    wire [1:0] ab;  wire [15:0] pos;
    encoder u_enc (.clk(clk), .rst(plant_rst), .q(th[41:40]), .freeze(fault[0]), .a_stuck(fault[1]),
                   .ab(ab), .pos(pos));
    assign {ja_enc_a, ja_enc_b} = ab;
    wire signed [11:0] iadc;  wire adc_v, spi_sample;
    adc_model u_adc (.clk(clk), .rst(plant_rst), .sample(wired ? spi_sample : lk_sample), .i25(i25),
                     .noise(noise), .offset(fault[3]), .zero(fault[2]), .code(iadc), .valid(adc_v));
    spi_adc u_spi (.clk(clk), .cs_n(x_cs_n), .sck(x_sck), .code(iadc), .code_valid(adc_v),
                   .sample(spi_sample), .miso(ja_miso));

    wire [95:0] truth = {th[55:24], {{7{w25[24]}}, w25}, {{7{i25[24]}}, i25}};
    wire [7:0]  status = {7'd0, wired};

    always @(posedge clk) begin
        t_start <= 1'b0; prst <= 1'b0; lk_sample <= 1'b0;
        if (rst) begin
            st <= IDLE; last_seq <= 0; tick <= 0; act <= 0; shd <= 0; wait_c <= 0;
            t_type <= 0; t_len <= 0; t_seq <= 0; t_pay <= 0;
            kv <= `KV0; kr <= `KR0; ke <= `KE0; kt <= `KT0; kb <= `KB0; kth <= `KTH0;
            iload <= 0; icoul <= `ICOUL0; vbus <= `VBUS0; fault <= 0; noise <= 0;
        end else case (st)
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
                    case (wa[3:0])
                        4'h0: if (wd[0]) begin prst <= 1'b1; last_seq <= 0; act <= 0; shd <= 0; end
                        4'h1: kv  <= wd[17:0];
                        4'h2: kr  <= wd[17:0];
                        4'h3: ke  <= wd[17:0];
                        4'h4: kt  <= wd[17:0];
                        4'h5: kb  <= wd[17:0];
                        4'h6: kth <= wd[17:0];
                        4'h7: iload <= wd[24:0];
                        4'h8: icoul <= wd[24:0];
                        4'h9: vbus  <= wd[15:0];
                        4'hA: fault <= wd[3:0];
                        4'hB: noise <= wd[0];
                        4'hF: t_pay <= {`HIL_ID, wa};
                        default: ;
                    endcase
                end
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
                t_pay <= {status, vbus, {{4{iadc[11]}}, iadc}, pos};
                t_start <= 1'b1; st <= SEND2;
            end
            SEND2: if (t_ready && !t_start) begin
                t_type <= TRUTH; t_len <= 4'd12; t_pay <= truth;
                t_start <= 1'b1; st <= IDLE;
            end
            default: st <= IDLE;
        endcase
    end

    // ---- front panel ------------------------------------------------------------------
    // rpm = |w25| * 60*1024/(2 pi)/2^24 = (|w25| >> 9) * 39112 >> 17
    reg [23:0] wabs;  reg [30:0] rpm;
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
    assign led = {bar, fault, wired, en, |link, hb[26]};
endmodule
