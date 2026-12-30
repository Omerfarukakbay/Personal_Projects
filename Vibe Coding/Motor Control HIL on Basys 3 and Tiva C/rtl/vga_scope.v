// Motor scope on the VGA port, drawn without a PC: 800 x 600 at 72 Hz. The 50 MHz pixel clock is every second
// clock (ce), so there is only one clock domain and no PLL.
//
// Layers: two sweeping traces (minimum and maximum of every column, so the PWM ripple is visible),
// a rotor, small text (8x16) and large text (16x32). A small state machine writes the numbers and words.
module vga_scope (
    input  wire               clk, rst,
    input  wire               step,                 // the motor advanced by 1 us
    input  wire               tick,                 // ... by 100 us
    input  wire signed [24:0] i25, w25,
    input  wire        [9:0]  ang,                  // rotor angle, 1/16 speed
    input  wire signed [15:0] duty,                 // -10000..10000
    input  wire        [13:0] rpm,
    input  wire               en, wired, fresh, timing_r, brk,
    input  wire        [11:0] stat,                 // {state, mode, faults} from the Tiva C
    input  wire        [15:0] react,                // 100 us
    input  wire        [9:0]  sws,
    input  wire        [9:0]  mx, my,               // mouse pointer; mon/msel: it is on a fault name
    input  wire               mshow, mon,
    input  wire        [2:0]  msel,
    output reg         [3:0]  r, g, b,
    output reg                hs, vs
);
    localparam X0 = 48, NCOL = 560, YW = 168, YI = 424, RX = 712, RY = 130;
    localparam DIM=3'd0, WHITE=3'd1, BLUE=3'd2, ORANGE=3'd3, GREEN=3'd4, RED=3'd5, AMBER=3'd6;

    // ================================================================= traces
    function [7:0] ypos; input signed [24:0] v; input integer sh; reg signed [24:0] s; begin
        s = v >>> sh;                               // pixels above the zero line, moved to 1..207
        ypos = (s > 103) ? 8'd207 : (s < -103) ? 8'd1 : s[7:0] + 8'd104;
    end endfunction
    reg [7:0] yw, yi, wlo, whi, ilo, ihi;
    reg [9:0] col;  reg [5:0] tc;  reg first, we;  reg [31:0] wd;  reg [9:0] wa;  reg step_d;
    reg [5:0] tn;
    always @* case (sws[9:8]) 2'd0: tn = 6'd5; 2'd1: tn = 6'd2; 2'd2: tn = 6'd20; default: tn = 6'd50; endcase
    always @(posedge clk) begin
        we <= 1'b0; step_d <= step;
        yw <= ypos(w25, 16); yi <= ypos(i25, 15);   // 4 rad/s and 0.125 A per pixel
        if (rst) begin col <= 0; tc <= 0; wlo <= 104; whi <= 104; ilo <= 104; ihi <= 104; end
        else if (tick && tc + 1'b1 >= tn) begin
            tc <= 0; we <= 1'b1; wa <= col; wd <= {wlo, whi, ilo, ihi};
            col <= (col == NCOL-1) ? 10'd0 : col + 1'b1;
            wlo <= yw; whi <= yw; ilo <= yi; ihi <= yi;   // the next column starts where this one ended
        end else begin
            if (tick) tc <= tc + 1'b1;
            if (step_d) begin
                if (yw < wlo) wlo <= yw;  if (yw > whi) whi <= yw;
                if (yi < ilo) ilo <= yi;  if (yi > ihi) ihi <= yi;
            end
        end
    end
    reg [31:0] tmem [0:1023];
    integer n;  initial for (n = 0; n < 1024; n = n + 1) tmem[n] = 32'h68686868;
    always @(posedge clk) if (we) tmem[wa] <= wd;

    // ================================================================= raster
    reg ce = 0;  always @(posedge clk) ce <= ~ce;
    reg [10:0] x = 0;  reg [9:0] y = 0;
    always @(posedge clk) if (ce) begin
        if (x == 1039) begin x <= 0; y <= (y == 665) ? 10'd0 : y + 1'b1; end else x <= x + 1'b1;
    end
    // ---- stage 1: addresses
    reg [9:0] tcol;  reg [10:0] x1;  reg [9:0] y1;
    reg signed [10:0] dx, dy;
    always @(posedge clk) if (ce) begin
        x1 <= x; y1 <= y; tcol <= x[9:0] - X0; dx <= $signed(x) - RX; dy <= RY - $signed({1'b0, y});
    end
    // ---- stage 2: memories (text, trace), products of the rotor
    reg [9:0] smem [0:8191];  reg [9:0] lmem [0:2047];  reg [7:0] fmem [0:2047];
    initial begin $readmemh("rtl/text_small.hex", smem); $readmemh("rtl/text_large.hex", lmem); $readmemh("rtl/font.hex", fmem); end
    reg [9:0] sc, lc;  reg [31:0] tq;  reg [10:0] x2;  reg [9:0] y2;  reg gap2, inx2;
    reg signed [17:0] p0, p1, p2, p3;  reg [16:0] q0, q1;  reg signed [9:0] sn, cs;  reg near2;
    wire [9:0] ahead = tcol - col;
    always @(posedge clk) if (ce) begin
        sc <= smem[{y1[9:4], x1[9:3]}]; lc <= lmem[{y1[9:5], x1[9:4]}]; tq <= tmem[tcol];
        x2 <= x1; y2 <= y1; inx2 <= (x1 >= X0) && (x1 < X0 + NCOL); gap2 <= ahead < 10'd8;
        near2 <= (dx > -68) && (dx < 68) && (dy > -68) && (dy < 68);
        p0 <= $signed(dx[7:0]) * cs;  p1 <= $signed(dy[7:0]) * sn;
        p2 <= $signed(dy[7:0]) * cs;  p3 <= $signed(dx[7:0]) * sn;
        q0 <= $signed(dx[7:0]) * $signed(dx[7:0]);  q1 <= $signed(dy[7:0]) * $signed(dy[7:0]);
    end
    // ---- stage 3: font rows, comparisons
    reg [7:0] sf, lf;  reg [2:0] sa, la, sb;  reg [2:0] lb;  reg [10:0] x3;  reg [9:0] y3;
    reg signed [18:0] dot, crs;  reg [16:0] r2;  reg near3, inx3;
    reg inw, ini, gw, gi, zw, zi, tw, ti;
    wire signed [10:0] ew = YW + 104 - $signed({1'b0, y2}), ei = YI + 104 - $signed({1'b0, y2});
    wire iw = (ew >= 0) && (ew <= 208), ii = (ei >= 0) && (ei <= 208);
    always @(posedge clk) if (ce) begin
        sf <= fmem[{sc[6:0], y2[3:0]}]; sa <= sc[9:7]; sb <= x2[2:0];
        la <= lc[9:7]; lb <= x2[3:1]; x3 <= x2; y3 <= y2;
        dot <= p0 + p1; crs <= p2 - p3; r2 <= q0 + q1; near3 <= near2; inx3 <= inx2;
        inw <= inx2 && iw; ini <= inx2 && ii;
        gw <= (ew == 4) || (ew == 54) || (ew == 154) || (ew == 204); zw <= (ew == 104);
        gi <= (ei == 24) || (ei == 64) || (ei == 144) || (ei == 184); zi <= (ei == 104);
        tw <= !gap2 && ew[7:0] >= tq[31:24] && ew[7:0] <= tq[23:16] + 1'b1;
        ti <= !gap2 && ei[7:0] >= tq[15:8]  && ei[7:0] <= tq[7:0] + 1'b1;
    end
    reg [7:0] fmem2 [0:2047];  initial $readmemh("rtl/font.hex", fmem2);
    always @(posedge clk) if (ce) lf <= fmem2[{lc[6:0], y2[4:1]}];
    // ---- mouse pointer: an arrow 14 lines high with a dark border
    reg signed [11:0] ax, ay;  reg cin, cbd;
    always @(posedge clk) if (ce) begin
        ax <= $signed({1'b0, x1}) - $signed({2'b0, mx}); ay <= $signed({2'b0, y1}) - $signed({2'b0, my});
        cin <= mshow && ax >= 0 && ay >= 0 && ay < 14 && ax <= ay - (ay >>> 2) && !(ay > 10 && ax < 3);
        cbd <= mshow && ax >= -1 && ay >= -1 && ay < 16 && ax <= ay + 2 - (ay >>> 2);
    end
    // ---- stage 4: priorities
    function [11:0] rgb; input [2:0] c; case (c)
        WHITE: rgb = 12'hFFF; BLUE: rgb = 12'h4AF; ORANGE: rgb = 12'hF83; GREEN: rgb = 12'h3D6;
        RED: rgb = 12'hF55; AMBER: rgb = 12'hFC3; default: rgb = 12'h9AA; endcase endfunction
    reg [11:0] c4;  reg de4, hs4, vs4;
    wire       stext = sf[~sb], ltext = lf[~lb];
    wire       swrow = (y3[9:4] >= 6'd35) && (x3[10:9] == 0);       // switch names light up while active
    wire [2:0] swidx = {y3[9:4] == 6'd36, x3[8:7]};
    wire       swon  = wired && sws[swidx];
    wire [18:0] acrs = crs[18] ? -crs : crs;
    always @(posedge clk) if (ce) begin
        de4 <= (x3 < 800) && (y3 < 600);
        hs4 <= (x3 >= 856) && (x3 < 976);  vs4 <= (y3 >= 637) && (y3 < 643);
        c4 <= 12'h112;
        if (inw || ini) c4 <= ((inw && gw) || (ini && gi)) ? 12'h233 : ((inw && zw) || (ini && zi)) ? 12'h566 : 12'h000;
        if (near3 && r2 < 17'd4225) begin
            if (r2 >= 17'd3721) c4 <= brk ? 12'hF55 : 12'h899;                      // stator ring
            else if (r2 < 17'd3364) c4 <= (dot > 0 && acrs < 19'd1280) ? 12'hFFF : crs[18] ? 12'h136 : 12'h258;
        end
        if (inw && tw) c4 <= rgb(BLUE);
        if (ini && ti) c4 <= rgb(ORANGE);
        if (stext && !(inw || ini)) c4 <= swrow ? (swon ? rgb(RED) : (mon && msel == swidx) ? 12'hFFF : 12'h899) : rgb(sa);
        if (ltext) c4 <= rgb(la);
        if (cbd) c4 <= 12'h000;
        if (cin) c4 <= 12'hFFF;
    end
    always @(posedge clk) if (ce) begin {r, g, b} <= de4 ? c4 : 12'h000; hs <= hs4; vs <= vs4; end

    // ---- rotor angle, once per picture
    reg [9:0] sine [0:1023];  initial $readmemh("rtl/sine.hex", sine);
    reg [9:0] af, sq, sadr;  reg vd;  reg [2:0] sst;
    always @(posedge clk) begin
        sq <= sine[sadr]; vd <= vs4;
        if (vs4 && !vd) begin af <= ang; sst <= 1; end
        else case (sst)
            1: begin sadr <= af; sst <= 2; end
            2: sst <= 3;
            3: begin sst <= 4; sadr <= af + 10'd256; end
            4: begin sn <= sq; sst <= 5; end
            5: sst <= 6;
            6: begin cs <= sq; sst <= 0; end
            default: sst <= 0;
        endcase
        if (rst) begin sst <= 0; af <= 0; end
    end

    // ================================================================= numbers and words, 12 times a second
    reg signed [24:0] ifil;                         // display filter, about 3 ms
    always @(posedge clk) if (rst) ifil <= 0; else if (tick) ifil <= ifil + ((i25 - ifil) >>> 5);
    reg [7:0] words [0:511];  initial $readmemh("rtl/words.hex", words);
    reg [22:0] tmr;  reg [3:0] fld;  reg [2:0] ws;  reg [4:0] k;
    reg        neg, dot1, isnum, show;  reg [13:0] val;  reg [4:0] word;  reg [2:0] colr;
    reg [15:0] bcd;  reg [13:0] shv;  reg [10:0] pos;  reg [8:0] wadr;  reg [7:0] wq;
    reg        lwe;  reg [10:0] lwa;  reg [9:0] lwd;  reg swe;  reg [12:0] swa;
    wire [23:0] iabs = ifil[24] ? -ifil[23:0] : ifil[23:0];
    wire [15:0] dabs = duty[15] ? -duty : duty;
    wire [1:0] tst = stat[11:10];  wire [7:0] tfl = stat[7:0];
    reg [4:0] w_state, w_diag;
    always @* begin
        w_state = !wired ? (en ? 5'd4 : 5'd5) : !fresh ? 5'd6 : {3'd0, tst};
        w_diag  = !wired ? 5'd17 : !fresh ? 5'd7 : tfl[0] ? 5'd8 : tfl[1] ? 5'd9 : tfl[2] ? 5'd10 : tfl[3] ? 5'd11 :
                  tfl[4] ? 5'd12 : tfl[5] ? 5'd13 : tfl[6] ? 5'd14 : tfl[7] ? 5'd15 : 5'd16;
    end
    function [3:0] adj; input [3:0] v; adj = (v >= 5) ? v + 4'd3 : v; endfunction
    wire [15:0] ba = {adj(bcd[15:12]), adj(bcd[11:8]), adj(bcd[7:4]), adj(bcd[3:0])};
    reg [7:0] ch;                                   // character k of a number: sign d3 d2 d1 [.] d0
    wire z3 = bcd[15:12] == 0, z2 = z3 && bcd[11:8] == 0, z1 = z2 && bcd[7:4] == 0 && !dot1;
    always @* begin
        ch = 8'h20;
        case (k)
            0: ch = (neg && !z3) ? "-" : " ";
            1: ch = !z3 ? {4'h3, bcd[15:12]} : (neg && !z2) ? "-" : " ";
            2: ch = !z2 ? {4'h3, bcd[11:8]}  : (neg && !z1) ? "-" : " ";
            3: ch = !z1 ? {4'h3, bcd[7:4]}   : (neg && val != 0) ? "-" : " ";
            4: ch = dot1 ? "." : {4'h3, bcd[3:0]};
            5: ch = dot1 ? {4'h3, bcd[3:0]} : " ";
            default: ch = " ";
        endcase
        if (!show) ch = (k == 3) ? "-" : " ";
    end
    reg [15:0] ia5;  reg [28:0] d41;
    always @(posedge clk) begin ia5 <= iabs[23:12] * 3'd5; d41 <= dabs * 13'd2621; end
    always @(posedge clk) begin
        lwe <= 1'b0; swe <= 1'b0; tmr <= tmr + 1'b1; wq <= words[wadr];
        if (lwe) lmem[lwa] <= lwd;
        if (swe) smem[swa] <= lwd;
        if (rst) begin fld <= 0; ws <= 0; k <= 0; end
        else case (ws)
            0: if (tmr == 0) begin fld <= 0; ws <= 1; end
            1: begin                                // choose the field
                isnum <= 1'b0; dot1 <= 1'b0; neg <= 1'b0; show <= 1'b1; val <= 0; word <= 0; colr <= WHITE; ws <= 2;
                case (fld)
                    0: begin isnum <= 1; val <= rpm; neg <= w25[24]; pos <= {5'd7, 6'd40}; colr <= BLUE; end
                    1: begin isnum <= 1; val <= ia5[15:5]; neg <= ifil[24]; dot1 <= 1; pos <= {5'd9, 6'd40}; colr <= ORANGE; end
                    2: begin isnum <= 1; val <= en ? d41[28:18] : 14'd0; neg <= duty[15]; pos <= {5'd11, 6'd40}; end
                    3: begin word <= w_state; pos <= {5'd13, 6'd39}; colr <= (w_state == 2 || w_state == 4) ? GREEN : (w_state == 3) ? RED : (w_state == 1 || w_state == 6) ? AMBER : WHITE; end
                    4: begin word <= w_diag; pos <= {5'd15, 6'd39}; colr <= (w_diag >= 8 && w_diag < 16) ? RED : WHITE; end
                    5: begin isnum <= 1; val <= react[13:0]; dot1 <= 1; show <= (react != 0) && !timing_r; pos <= {5'd17, 6'd40}; colr <= AMBER; end
                    6: begin word <= wired ? 5'd18 : 5'd19; pos <= {5'd0, 6'd38}; colr <= AMBER; end
                    default: begin word <= {3'b110, sws[9:8]}; colr <= DIM; end
                endcase
            end
            2: begin bcd <= 0; shv <= val; k <= 0; ws <= isnum ? 3 : 4; wadr <= {word, 4'd0}; end
            3: begin                                // binary to decimal
                bcd <= {ba[14:0], shv[13]}; shv <= shv << 1; k <= k + 1'b1;
                if (k == 13) begin k <= 0; ws <= 5; end
            end
            4: ws <= 5;
            5: begin                                // one character
                lwa <= pos + k; swa <= {6'd33, 7'd13} + k;
                lwd <= {colr, isnum ? ch[6:0] : wq[6:0]};
                if (fld == 7) swe <= 1'b1; else lwe <= 1'b1;
                k <= k + 1'b1; wadr <= wadr + 1'b1;
                ws <= (k == (isnum ? 6 : 10)) ? 6 : isnum ? 5 : 4;
            end
            default: begin fld <= fld + 1'b1; ws <= (fld == 7) ? 0 : 1; end
        endcase
    end
endmodule
