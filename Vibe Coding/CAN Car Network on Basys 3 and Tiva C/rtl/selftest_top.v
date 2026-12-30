// Hardware self-test of can_core: two controllers inside the FPGA share one bus and send known frames as fast as they can.
// The bus leaves on JC9 (Tiva C pin PB7, on the LaunchPad also PD1) and node A's transmit line on JC8 (PB6 = PD0),
// where a logic analyzer can listen. The Tiva C must keep both pins as inputs.
// sw[0]: disturb the bus about 100 times per second. Display: disturbances. LEDs: heartbeat, frames, errors.
module selftest_top (
    input  wire        clk, btnC,
    input  wire [15:0] sw,
    output wire        jc_bus, jc_txa,
    output wire [15:0] led,
    output wire [6:0]  seg,
    output wire [3:0]  an
);
    reg [7:0] por = 8'hFF;  always @(posedge clk) por <= {por[6:0], btnC};
    wire rst = |por;
    wire ta, tb;  wire [1:0] s;  reg flip;
    wire line = (ta & tb) ^ flip;
    reg r1, r2;  always @(posedge clk) begin r1 <= line; r2 <= r1; end

    // frame n of each node is a fixed function of n, so the PC can check every byte
    reg [15:0] na, nb, ga, gb;  reg [15:0] bad, lost;
    function [63:0] pat; input [15:0] n; pat = {n, n ^ 16'hA5C3, n + 16'h1234, ~n}; endfunction
    function [63:0] cut; input [63:0] d; input [3:0] l; cut = d & ~(64'hFFFFFFFFFFFFFFFF >> {l, 3'd0}); endfunction
    wire [3:0]  la = na[2:0] + 1'b1, lb = nb[2:0] + 1'b1, xa = ga[2:0] + 1'b1, xb = gb[2:0] + 1'b1;
    wire        da, db, va, vb, ea, eb, ia, ib;  wire [28:0] ra, rb;  wire [3:0] dla, dlb;  wire [63:0] rda, rdb;  wire al, bl;
    // A: standard identifier 0x100 + n mod 256.  B: extended identifier 0x04000000 + 257 n (often wins, often loses)
    wire [28:0] ida = {3'b001, na[7:0], 18'd0}, idb = {3'b001, nb[7:0], 2'b0, nb};
    // Neither node may get more than 8 frames ahead: a node that always has something to send would starve lower priorities.
    wire [15:0] ahead = na - nb;
    wire        goa = ahead[15] || ahead < 16'd8, gob = !ahead[15] || ahead > 16'hFFF8;
    can_core A (.clk(clk), .rst(rst), .rx(r2), .tx(ta), .tx_req(goa), .tx_ide(1'b0), .tx_rtr(1'b0), .tx_id(ida), .tx_dlc(la), .tx_data(pat(na)), .tx_done(da),
        .rx_valid(va), .rx_ide(ia), .rx_rtr(), .rx_id(ra), .rx_dlc(dla), .rx_data(rda), .err(ea), .err_code(), .arb_lost(al), .tec(), .rec(), .passive(), .bus_off(), .sample_tick(), .busy());
    can_core B (.clk(clk), .rst(rst), .rx(r2), .tx(tb), .tx_req(gob), .tx_ide(1'b1), .tx_rtr(1'b0), .tx_id(idb), .tx_dlc(lb), .tx_data(pat(nb)), .tx_done(db),
        .rx_valid(vb), .rx_ide(ib), .rx_rtr(), .rx_id(rb), .rx_dlc(dlb), .rx_data(rdb), .err(eb), .err_code(), .arb_lost(bl), .tec(), .rec(), .passive(), .bus_off(), .sample_tick(), .busy());
    wire okb = !ib && rb == {3'b001, gb[7:0], 18'd0} && dlb == xb && rdb == cut(pat(gb), xb);     // what B receives from A
    wire oka =  ia && ra == {3'b001, ga[7:0], 2'b0, ga} && dla == xa && rda == cut(pat(ga), xa);
    always @(posedge clk)
        if (rst) begin na <= 0; nb <= 0; ga <= 0; gb <= 0; bad <= 0; lost <= 0; end
        else begin
            if (da) na <= na + 1'b1;
            if (db) nb <= nb + 1'b1;
            if (va) begin ga <= ga + 1'b1; if (!oka) bad <= bad + 1'b1; end
            if (vb) begin gb <= gb + 1'b1; if (!okb) bad <= bad + 1'b1; end
        end

    reg [19:0] tm;  reg [15:0] lf;  reg [15:0] nf;  reg s0, s1;
    always @(posedge clk) begin
        s0 <= sw[0]; s1 <= s0; tm <= tm + 1'b1; lf <= {lf[14:0], lf[15] ^ lf[13] ^ lf[12] ^ lf[10]};
        flip <= s1 && tm < {13'd0, lf[7:1]} + 20'd80;
        if (tm == 0 && s1) nf <= nf + 1'b1;
        if (rst) begin tm <= 1; lf <= 16'hACE1; nf <= 0; flip <= 0; end
    end
    assign jc_bus = line;
    assign jc_txa = ta;
    reg [26:0] hb;  reg [22:0] el;
    always @(posedge clk) begin hb <= hb + 1'b1; if (ea | eb) el <= 23'h7FFFFF; else if (el != 0) el <= el - 1'b1; end
    assign led = {hb[26], |el, bad != 0, 1'b0, na[15:4]};
    seg7 u (.clk(clk), .value(s1 ? nf[13:0] : bad[13:0]), .seg(seg), .an(an));
endmodule
