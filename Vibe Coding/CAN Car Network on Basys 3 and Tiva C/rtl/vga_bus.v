// Live bus monitor on the VGA port, drawn without a PC: 800 x 600 at 72 Hz. The 50 MHz pixel clock is every second clock (ce).
// Layers: panels and buttons, one message drawn bit by bit, small text (8x16), large text (16x32), mouse pointer.
module vga_bus #(parameter T01 = 10_000, parameter REFRESH = 23) (          // clocks per 0.1 ms
    input  wire        clk, rst,
    input  wire        val, ide,                    // a frame was seen on the bus
    input  wire [28:0] id,
    input  wire [3:0]  dlc,
    input  wire [63:0] dat,
    input  wire        err,                         // the monitor saw an error
    input  wire [2:0]  code,
    input  wire        bstart, bsample, blevel,     // every bit on the bus
    input  wire [4:0]  field,                       // field of the bit that starts at bstart
    input  wire [6:0]  pos,
    input  wire        nstuff, flip,
    input  wire [10:0] now_id,
    input  wire        car,
    input  wire [15:0] speed, rpm,
    input  wire        tester, known,
    input  wire [9:0]  dtc,
    input  wire [7:0]  fault,                       // active faults, in the order of the buttons
    input  wire [9:0]  mx, my,
    input  wire        mshow,
    output wire [3:0]  over,                        // button under the mouse, 15 = none
    output reg  [3:0]  r, g, b,
    output reg         hs, vs
);
    localparam DIM=3'd0, WHITE=3'd1, BLUE=3'd2, ORANGE=3'd3, GREEN=3'd4, RED=3'd5, AMBER=3'd6;

    // ================================================================= what happens on the bus
    reg [$clog2(T01)-1:0] tdiv;  reg t01;
    always @(posedge clk) begin t01 <= tdiv == T01-1; tdiv <= (rst || tdiv == T01-1) ? 0 : tdiv + 1'b1; end
    wire [10:0] sid = id[28:18];
    wire [2:0] slot = ide ? 3'd5 : sid == 11'h0C0 ? 3'd0 : sid == 11'h1A0 ? 3'd1 : sid == 11'h2A0 ? 3'd2 : sid == 11'h7E0 ? 3'd3 : sid == 11'h7E8 ? 3'd4 : 3'd5;
    reg [67:0] sm [0:7];  reg [16:0] cnt [0:5];  reg [13:0] age [0:5], per [0:5];  integer i;
    always @(posedge clk) if (val) sm[slot] <= {dlc, dat};
    reg [7:0] es;  reg [15:0] espeed, elimit;       // last status message of the ECU
    always @(posedge clk) begin
        for (i = 0; i < 6; i = i + 1) begin
            if (t01 && age[i] != 14'd9999) age[i] <= age[i] + 1'b1;
            if (val && slot == i) begin per[i] <= age[i]; age[i] <= 0; cnt[i] <= cnt[i] == 17'd99999 ? 17'd0 : cnt[i] + 1'b1; end
            if (rst) begin age[i] <= 14'd9999; per[i] <= 0; cnt[i] <= 0; end
        end
        if (val && slot == 3'd2) begin es <= dat[63:56]; espeed <= dat[55:40]; elimit <= dat[39:24]; end
        if (rst) begin es <= 0; espeed <= 0; elimit <= 0; end
    end
    wire ecu_silent = age[2] > 14'd600;
    // ---- bus load in percent over 100,000 bits (0.2 s), errors
    reg [16:0] lw;  reg [9:0] lc1000;  reg [6:0] lpct, load;  reg [16:0] nerr;  reg [2:0] ecode;  reg [2:0] eplace;  reg [4:0] pf;  reg ps;
    wire isbusy = pf >= 5'd3 && pf != 5'd17 && pf != 5'd18 && pf != 5'd22;
    function [2:0] cls; input [4:0] f; cls = f == 19 || f == 20 || f == 21 ? 3'd6 : f >= 13 ? 3'd5 : f == 12 ? 3'd4 : f == 11 ? 3'd3 : f == 3 || f == 6 ? 3'd1 : f <= 2 ? 3'd0 : 3'd2; endfunction
    always @(posedge clk) begin
        if (bstart) begin pf <= field; ps <= nstuff; end
        if (bsample) begin
            if (lw == 17'd99999) begin lw <= 0; lc1000 <= 0; lpct <= 0; load <= lpct; end
            else begin lw <= lw + 1'b1; if (isbusy) begin if (lc1000 == 10'd999) begin lc1000 <= 0; lpct <= lpct + 1'b1; end else lc1000 <= lc1000 + 1'b1; end end
        end
        if (err) begin nerr <= nerr == 17'd99999 ? 17'd0 : nerr + 1'b1; ecode <= code; eplace <= cls(pf); end
        if (rst) begin lw <= 0; lc1000 <= 0; lpct <= 0; load <= 0; nerr <= 0; ecode <= 0; eplace <= 0; pf <= 0; ps <= 0; end
    end
    // ---- one message bit by bit: a disturbed one at once, otherwise the ECU's status about once a second
    reg [6:0] wm [0:511];  reg wwe;  reg [8:0] wwa;  reg [6:0] wwd;  reg wb, on, bad, lv;  reg [7:0] wn, dn;  reg disp;  reg [10:0] wid, did;  reg dbad;  reg [14:0] hold;  reg ready, vsd;          // ready: the finished message is shown with the next picture
    always @(posedge clk) begin
        if (wwe) wm[wwa] <= wwd;
        wwe <= 1'b0;
        if (t01 && hold != 0) hold <= hold - 1'b1;
        vsd <= vs;
        if (ready && vs && !vsd) begin ready <= 1'b0; disp <= ~disp; dn <= wn; did <= wid; dbad <= bad; hold <= bad ? 15'd20000 : 15'd8000; end
        if (bstart && field == 5'd3 && pos == 0 && !nstuff && !ready) begin       // the start bit is over: entry 0
            on <= 1'b1; bad <= 1'b0; wn <= 8'd1; lv <= 1'b0; wid <= 0; wwe <= 1'b1; wwa <= {~disp, 8'd0}; wwd <= {2'b00, 3'd1, 1'b1, 1'b0};
        end else if (on && bstart && (field == 5'd17 || field == 5'd1 || field == 5'd0)) begin
            on <= 1'b0;
            if (bad || (hold == 0 && wid == 11'h2A0)) ready <= 1'b1;
        end
        if (on && bsample && !(&wn)) begin
            wwe <= 1'b1; wwa <= {~disp, wn}; wwd <= {flip, ps, cls(pf), lv, blevel}; lv <= blevel; wn <= wn + 1'b1;
            if (pf >= 5'd4 && pf <= 5'd12) wid <= now_id;
            if (flip) bad <= 1'b1;
        end
        if (err && on) bad <= 1'b1;
        if (rst) begin ready <= 0; vsd <= 0; on <= 0; bad <= 0; wn <= 0; dn <= 0; disp <= 0; did <= 0; dbad <= 0; hold <= 0; lv <= 1; wid <= 0; end
    end

    // ================================================================= raster
    reg ce = 0;  always @(posedge clk) ce <= ~ce;
    reg [10:0] x = 0;  reg [9:0] y = 0;
    always @(posedge clk) if (ce) begin
        if (x == 1039) begin x <= 0; y <= (y == 665) ? 10'd0 : y + 1'b1; end else x <= x + 1'b1;
    end
    // ---- stage 1
    reg [10:0] x1;  reg [9:0] y1;  reg [7:0] bi;  reg [2:0] sub;  reg [7:0] bx;  reg [2:0] bcol;   // bit and pixel of the message; button column
    always @(posedge clk) if (ce) begin
        x1 <= x; y1 <= y;
        if (x == 11'd10) begin bi <= 0; sub <= 0; end else if (sub == 4) begin sub <= 0; if (!(&bi)) bi <= bi + 1'b1; end else sub <= sub + 1'b1;
        if (x == 0) begin bx <= 0; bcol <= 0; end else if (bx == 8'd159) begin bx <= 0; bcol <= bcol + 1'b1; end else bx <= bx + 1'b1;
    end
    // ---- stage 2: memories
    reg [9:0] smem [0:8191];  reg [9:0] lmem [0:2047];  reg [7:0] fmem [0:2047];
    initial begin $readmemh("rtl/text_small.hex", smem); $readmemh("rtl/text_large.hex", lmem); $readmemh("rtl/font.hex", fmem); end
    reg [9:0] sc, lc;  reg [10:0] x2;  reg [9:0] y2;  reg [6:0] wq2;  reg win2;  reg [2:0] sub2;  reg pan2, bta2, btb2, bin2;  reg [2:0] bc2;
    always @(posedge clk) if (ce) begin
        sc <= smem[{y1[9:4], x1[9:3]}]; lc <= lmem[{y1[9:5], x1[9:4]}]; wq2 <= wm[{disp, bi}];
        x2 <= x1; y2 <= y1; sub2 <= sub; win2 <= x1 >= 11'd10 && x1 < 11'd790 && bi < dn && y1 >= 10'd342 && y1 < 10'd410;
        pan2 <= (y1 >= 44 && y1 < 166 && ((x1 >= 4 && x1 < 276) || (x1 >= 280 && x1 < 556) || (x1 >= 560 && x1 < 796)))
             || (y1 >= 172 && y1 < 312 && ((x1 >= 4 && x1 < 556) || (x1 >= 560 && x1 < 796))) || (y1 >= 318 && y1 < 438 && x1 >= 4 && x1 < 796);
        bta2 <= y1 >= 474 && y1 < 502; btb2 <= y1 >= 506 && y1 < 534; bin2 <= bx >= 5 && bx < 155; bc2 <= bcol;
    end
    // ---- stage 3: font rows, message, buttons
    reg [7:0] sf, lf;  reg [2:0] sa, la, sb, lb;  reg [10:0] x3;  reg [9:0] y3;  reg pan3, btn3, bon3, bhv3;  reg [3:0] bk3;  reg wline, wfill, wbar, win3;  reg [2:0] wc3;
    reg [7:0] fmem2 [0:2047];  initial $readmemh("rtl/font.hex", fmem2);
    function [3:0] bmap; input row; input [2:0] c; bmap = c == 4 ? (row ? 4'd9 : 4'd8) : row ? {2'b01, c[1:0]} : {2'b00, c[1:0]}; endfunction
    wire [3:0] bk = bmap(btb2, bc2);
    reg [3:0] mk;                                   // button under the mouse, 15 = none
    wire hi = y2 >= 346 && y2 < 349, lo = y2 >= 402 && y2 < 405;
    always @(posedge clk) if (ce) begin
        sf <= fmem[{sc[6:0], y2[3:0]}]; sa <= sc[9:7]; sb <= x2[2:0]; lf <= fmem2[{lc[6:0], y2[4:1]}]; la <= lc[9:7]; lb <= x2[3:1]; x3 <= x2; y3 <= y2; pan3 <= pan2;
        btn3 <= (bta2 || btb2) && bin2; bk3 <= bk; bon3 <= !bk[3] && fault[bk[2:0]]; bhv3 <= mshow && mk == bk;
        win3 <= win2; wc3 <= wq2[4:2]; wbar <= wq2[6]; wfill <= !wq2[5];
        wline <= (wq2[0] ? hi : lo) || (sub2 == 0 && wq2[1] != wq2[0] && y2 >= 346 && y2 < 405);
    end
    // ---- mouse pointer: an arrow 14 lines high with a dark border
    reg signed [11:0] ax, ay;  reg cin, cbd;
    always @(posedge clk) if (ce) begin
        ax <= $signed({1'b0, x1}) - $signed({2'b0, mx}); ay <= $signed({2'b0, y1}) - $signed({2'b0, my});
        cin <= mshow && ax >= 0 && ay >= 0 && ay < 14 && ax <= ay - (ay >>> 2) && !(ay > 10 && ax < 3);
        cbd <= mshow && ax >= -1 && ay >= -1 && ay < 16 && ax <= ay + 2 - (ay >>> 2);
    end
    // ---- stage 4: priorities
    function [11:0] rgb; input [2:0] c; case (c)
        WHITE: rgb = 12'hFFF; BLUE: rgb = 12'h4AF; ORANGE: rgb = 12'hF83; GREEN: rgb = 12'h3D6; RED: rgb = 12'hF55; AMBER: rgb = 12'hFC3; default: rgb = 12'h9AA; endcase endfunction
    function [2:0] wcol; input [2:0] c; case (c) 3'd1: wcol = BLUE; 3'd2: wcol = AMBER; 3'd3: wcol = GREEN; 3'd4: wcol = ORANGE; 3'd6: wcol = RED; default: wcol = DIM; endcase endfunction
    reg [11:0] c4;  reg de4, hs4, vs4;  wire [11:0] wrgb = rgb(wcol(wc3));
    always @(posedge clk) if (ce) begin
        de4 <= (x3 < 800) && (y3 < 600); hs4 <= (x3 >= 856) && (x3 < 976); vs4 <= (y3 >= 637) && (y3 < 643);
        c4 <= pan3 ? 12'h112 : 12'h001;
        if (win3) c4 <= wline ? wrgb : wbar ? 12'hFFF : wfill ? {2'b00, wrgb[11:10], 2'b00, wrgb[7:6], 2'b00, wrgb[3:2]} : 12'h112;      // stuff bits have no filling
        if (win3 && wbar && wline) c4 <= 12'hD00;
        if (btn3) c4 <= bon3 ? 12'hC22 : bhv3 ? 12'h468 : 12'h234;
        if (sf[~sb]) c4 <= (btn3 && bk3 == 8) ? rgb(GREEN) : (btn3 && bk3 == 9) ? rgb(AMBER) : rgb(sa);
        if (lf[~lb]) c4 <= rgb(la);
        if (cbd) c4 <= 12'h000;
        if (cin) c4 <= 12'hFFF;
    end
    always @(posedge clk) if (ce) begin {r, g, b} <= de4 ? c4 : 12'h000; hs <= hs4; vs <= vs4; end
    function [3:0] hit; input [9:0] px, py; reg [2:0] c; reg [9:0] o; begin
        c = px < 160 ? 3'd0 : px < 320 ? 3'd1 : px < 480 ? 3'd2 : px < 640 ? 3'd3 : 3'd4; o = px - (c == 0 ? 10'd0 : c == 1 ? 10'd160 : c == 2 ? 10'd320 : c == 3 ? 10'd480 : 10'd640);
        hit = (o < 5 || o >= 155) ? 4'd15 : (py >= 474 && py < 502) ? bmap(1'b0, c) : (py >= 506 && py < 534) ? bmap(1'b1, c) : 4'd15; end endfunction
    always @(posedge clk) mk <= hit(mx, my);
    assign over = mk;

    // ================================================================= numbers and words, 12 times a second
    localparam NF = 36;
    reg [7:0] words [0:511];  initial $readmemh("rtl/words.hex", words);
    reg [REFRESH-1:0] tmr;  reg [5:0] fld;  reg [2:0] ws;  reg [4:0] k;  reg [1:0] kind;                    // kind 0 word 1 number 2 hex bytes 3 identifier
    reg dot, big, show;  reg [16:0] num;  reg [4:0] word;  reg [2:0] colr;  reg [12:0] at;  reg [19:0] bcd;  reg [16:0] sh;  reg [63:0] hx;  reg [1:0] c3;  reg [3:0] hl;
    reg [8:0] wadr;  reg [7:0] wq;  reg lwe, swe;  reg [12:0] twa;  reg [9:0] twd;
    reg [31:0] tenc, tene;  always @(posedge clk) begin tenc <= speed * 16'd52429; tene <= espeed * 16'd52429; end     // exact division by 10
    reg [2:0] sl;  reg [67:0] smq;  reg [16:0] cq;  reg [13:0] pq, aq;  always @(posedge clk) begin smq <= sm[sl]; cq <= cnt[sl]; pq <= per[sl]; aq <= age[sl]; end
    always @* sl = fld >= 6'd22 ? fld - 6'd22 : fld >= 6'd14 ? fld - 6'd14 : fld - 6'd6;       // fields 6..11 data, 14..19 period, 22..27 count
    wire [2:0] di = fld - 6'd28;  wire [1:0] ds = dtc[2*di +: 2];
    function [3:0] adj; input [3:0] v; adj = (v >= 5) ? v + 4'd3 : v; endfunction
    wire [19:0] ba = {adj(bcd[19:16]), adj(bcd[15:12]), adj(bcd[11:8]), adj(bcd[7:4]), adj(bcd[3:0])};
    wire z4 = bcd[19:16] == 0, z3 = z4 && bcd[15:12] == 0, z2 = z3 && bcd[11:8] == 0, z1 = z2 && bcd[7:4] == 0 && !dot;
    reg [7:0] ch;                                   // character k of a number: d4 d3 d2 d1 [.] d0
    always @* begin
        case (k)
            0: ch = z4 ? " " : {4'h3, bcd[19:16]}; 1: ch = z3 ? " " : {4'h3, bcd[15:12]}; 2: ch = z2 ? " " : {4'h3, bcd[11:8]}; 3: ch = z1 ? " " : {4'h3, bcd[7:4]};
            4: ch = dot ? "." : {4'h3, bcd[3:0]}; default: ch = dot ? {4'h3, bcd[3:0]} : " ";
        endcase
        if (!show) ch = (k == 3) ? "-" : " ";
    end
    function [7:0] hexc; input [3:0] v; hexc = v < 10 ? {4'h3, v} : 8'h37 + v; endfunction
    wire [4:0] len = kind == 0 ? 5'd16 : kind == 1 ? 5'd6 : kind == 2 ? 5'd24 : 5'd3;
    wire [7:0] hch = (kind == 2 && (c3 == 2 || hl == 0)) ? 8'h20 : hexc(hx[63:60]);
    always @(posedge clk) begin
        lwe <= 1'b0; swe <= 1'b0; tmr <= tmr + 1'b1; wq <= words[wadr];
        if (lwe) lmem[twa[10:0]] <= twd;
        if (swe) smem[twa] <= twd;
        if (rst) begin fld <= 0; ws <= 0; k <= 0; tmr <= 1; end
        else case (ws)
            0: if (tmr == 0) begin fld <= 0; ws <= 1; end
            1: ws <= 2;                             // the registered copies of the selected slot follow
            2: begin
                kind <= 2'd1; dot <= 1'b0; big <= 1'b0; show <= 1'b1; num <= 0; word <= 5'd27; colr <= WHITE; at <= 0; hx <= smq[63:0]; hl <= smq[67:64]; ws <= 3;
                case (fld)
                    0: begin big <= 1; num <= tenc[31:19]; dot <= 1; show <= car; at <= {5'd2, 6'd6}; colr <= BLUE; end
                    1: begin big <= 1; num <= rpm; show <= car; at <= {5'd3, 6'd7}; colr <= BLUE; end
                    2: begin big <= 1; num <= tene[31:19]; dot <= 1; show <= es[1] && !ecu_silent; at <= {5'd2, 6'd23}; colr <= es[1] && !ecu_silent ? GREEN : RED; end
                    3: begin big <= 1; num <= elimit; show <= !ecu_silent; at <= {5'd3, 6'd24}; end
                    4: begin big <= 1; kind <= 0; at <= {5'd4, 6'd1}; word <= car ? 5'd0 : 5'd1; colr <= car ? BLUE : DIM; end
                    5: begin big <= 1; kind <= 0; at <= {5'd4, 6'd18}; word <= ecu_silent ? 5'd5 : !es[1] ? 5'd4 : es[0] ? 5'd3 : 5'd2; colr <= ecu_silent ? RED : (!es[1] || es[0]) ? AMBER : GREEN; end
                    6, 7, 8, 9, 10, 11: begin kind <= 2; at <= {6'd13 + sl, 7'd21}; colr <= aq == 14'd9999 ? DIM : WHITE; if (cq == 0) hl <= 0; end
                    12: begin big <= 1; num <= load; at <= {5'd6, 6'd43}; end
                    13: begin big <= 1; num <= nerr; at <= {5'd7, 6'd43}; colr <= nerr != 0 ? RED : WHITE; end
                    14, 15, 16, 17, 18, 19: begin num <= pq; dot <= 1; show <= aq != 14'd9999 && cq > 1; at <= {6'd13 + sl, 7'd46}; colr <= show ? WHITE : DIM; end
                    20: begin kind <= 0; at <= {6'd18, 7'd70}; word <= nerr == 0 ? 5'd14 : 5'd14 + ecode; colr <= nerr == 0 ? DIM : RED; end
                    21: begin kind <= 0; at <= {6'd18, 7'd84}; word <= nerr == 0 ? 5'd27 : 5'd20 + eplace; colr <= RED; end
                    22, 23, 24, 25, 26, 27: begin num <= cq; at <= {6'd13 + sl, 7'd58}; end
                    28, 29, 30, 31, 32: begin kind <= 0; at <= {6'd4 + di, 7'd92}; word <= !known ? 5'd9 : ds == 2 ? 5'd7 : ds == 1 ? 5'd8 : 5'd6; colr <= !known ? DIM : ds == 2 ? RED : ds == 1 ? AMBER : DIM; end
                    33: begin kind <= 0; at <= {6'd9, 7'd70}; word <= tester ? 5'd10 : 5'd11; colr <= DIM; end
                    34: begin kind <= 3; at <= {6'd20, 7'd26}; hx <= {1'b0, did, 52'd0}; hl <= 4'd8; colr <= dn == 0 ? DIM : WHITE; end
                    default: begin kind <= 0; at <= {6'd20, 7'd31}; word <= dbad ? 5'd13 : 5'd12; colr <= dbad ? RED : DIM; end
                endcase
            end
            3: begin bcd <= 0; sh <= num; k <= 0; c3 <= 0; ws <= kind == 1 ? 4 : 5; wadr <= {word, 4'd0}; end
            4: begin bcd <= {ba[18:0], sh[16]}; sh <= sh << 1; k <= k + 1'b1; if (k == 16) begin k <= 0; ws <= 6; end end
            5: ws <= 6;                             // the words memory needs a clock
            6: begin
                twa <= at + k; twd <= {colr, kind == 0 ? wq[6:0] : kind == 1 ? ch[6:0] : hch[6:0]};
                if (big) lwe <= 1'b1; else if (!(kind == 0 && at[6:0] + k >= 7'd100)) swe <= 1'b1;
                if (kind == 2) begin c3 <= c3 == 2 ? 2'd0 : c3 + 1'b1; if (c3 == 2) begin if (hl != 0) hl <= hl - 1'b1; end else hx <= hx << 4; end else hx <= hx << 4;
                k <= k + 1'b1; wadr <= wadr + 1'b1;
                ws <= (k == len - 1'b1) ? 7 : kind == 0 ? 5 : 6;
            end
            default: begin fld <= fld + 1'b1; ws <= (fld == NF-1) ? 0 : 1; end
        endcase
    end
endmodule
