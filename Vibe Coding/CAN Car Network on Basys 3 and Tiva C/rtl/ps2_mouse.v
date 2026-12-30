// USB mouse on the Basys 3: the board's helper chip turns it into a PS/2 mouse. This module starts the mouse, reads its
// packets and keeps the pointer. Start: sample rates 200, 100, 80 switch the wheel on, F2 asks for the type (3 = with wheel,
// 4-byte packets), F4 starts the reports. If that is not answered, the next attempt is F4 alone (mouse without a wheel).
module ps2_mouse #(parameter US = 100, parameter RETRY = 23'd1_000_000) (   // clocks per us; retry after 1 s
    input  wire       clk, rst,
    input  wire       c_in, d_in,
    output reg        c_low, d_low,                 // open-drain outputs: 1 pulls the line to ground
    output reg  [9:0] px, py,                       // 0..799, 0..599
    output reg        left, right,                  // one clock when a button goes down
    output reg        turn,                         // one clock: the wheel moved by dz notches, positive = up
    output reg  signed [3:0] dz,
    output reg        found, wheel
);
    // ---- synchronise, sample every us, a level counts after 4 equal samples
    reg [1:0] cs, ds;  reg [6:0] pre;  reg us;  reg [3:0] ch;  reg c, cd;
    always @(posedge clk) begin
        cs <= {cs[0], c_in}; ds <= {ds[0], d_in};
        us <= (pre == US-1); pre <= (pre == US-1) ? 7'd0 : pre + 1'b1;
        if (us) begin ch <= {ch[2:0], cs[1]}; if (&ch) c <= 1'b1; else if (~|ch) c <= 1'b0; end
        cd <= c;
        if (rst) begin pre <= 0; ch <= 4'hF; c <= 1; cd <= 1; end
    end
    wire fall = cd && !c;

    reg        tx, waiting, getid, plain;           // sending; a command is not acknowledged yet; the type follows; without wheel
    reg [2:0]  ci;                                  // command of the start sequence
    reg [3:0]  n;  reg [10:0] sh;  reg [14:0] quiet;  reg [22:0] wt;  reg [7:0] hold;
    reg [1:0]  bn;  reg [7:0] b0, b1, b2;  reg lb, rb;
    wire [10:0] nx = {ds[1], sh[10:1]};             // stop, parity, data, start
    wire        good = !nx[0] && nx[10] && (^nx[9:1]);
    reg  [7:0]  cb;  always @* case (ci) 0, 2, 4: cb = 8'hF3; 1: cb = 8'd200; 3: cb = 8'd100; 5: cb = 8'd80; 6: cb = 8'hF2; default: cb = 8'hF4; endcase
    wire [9:0]  cmd = {1'b1, ~^cb, cb};             // stop, odd parity, data
    wire [7:0]  by = nx[8:1];
    wire [7:0]  yb = wheel ? b2 : by;
    wire signed [11:0] mx = $signed({2'b0, px}) + $signed({{4{b0[4]}}, b1});
    wire signed [11:0] my = $signed({2'b0, py}) - $signed({{4{b0[5]}}, yb});
    always @(posedge clk) begin
        left <= 1'b0; right <= 1'b0; turn <= 1'b0;
        if (us) begin
            if (!(&quiet)) quiet <= quiet + 1'b1;
            if (wt != 0) wt <= wt - 1'b1;
            if (hold != 0) begin                    // request to send: clock low for 120 us, then data low
                hold <= hold - 1'b1;
                if (hold == 8'd10) d_low <= 1'b1;
                if (hold == 8'd1) c_low <= 1'b0;
            end
        end
        if (rst) begin
            c_low <= 0; d_low <= 0; tx <= 0; n <= 0; quiet <= 0; wt <= RETRY; hold <= 0; bn <= 0; found <= 0; wheel <= 0;
            px <= 400; py <= 300; lb <= 0; rb <= 0; sh <= 0; b0 <= 0; b1 <= 0; b2 <= 0; dz <= 0; ci <= 0; waiting <= 0; getid <= 0; plain <= 0;
        end else if (fall && hold == 0) begin
            quiet <= 0;
            if (tx) begin
                if (n < 4'd10) d_low <= ~cmd[n]; else begin d_low <= 1'b0; tx <= 1'b0; end
                n <= (n == 4'd10) ? 4'd0 : n + 1'b1;
            end else begin
                sh <= nx;
                n <= (n == 4'd10) ? 4'd0 : n + 1'b1;
                if (n == 4'd10 && good) begin
                    if (!found) begin
                        if (getid) begin getid <= 1'b0; waiting <= 1'b0; wheel <= by == 8'd3; ci <= 3'd7; wt <= 0; end
                        else if (waiting && by == 8'hFA) begin
                            if (ci == 6) getid <= 1'b1;
                            else begin waiting <= 1'b0; wt <= 0; if (ci == 7) begin found <= 1'b1; bn <= 0; end else ci <= ci + 1'b1; end
                        end
                    end else if (by == 8'hAA && bn == 0) begin found <= 1'b0; ci <= 0; plain <= 1'b0; waiting <= 1'b0; getid <= 1'b0; wt <= RETRY; end    // plugged in again
                    else case (bn)
                        0: if (by[3]) begin b0 <= by; bn <= 1; end          // bit 3 is always 1 in the first byte
                        1: begin b1 <= by; bn <= 2; end
                        2: begin b2 <= by; bn <= wheel ? 2'd3 : 2'd0; end
                        default: bn <= 0;
                    endcase
                    if (found && bn == (wheel ? 2'd3 : 2'd2)) begin
                        if (!b0[6]) px <= (mx < 0) ? 10'd0 : (mx > 799) ? 10'd799 : mx[9:0];
                        if (!b0[7]) py <= (my < 0) ? 10'd0 : (my > 599) ? 10'd599 : my[9:0];
                        left <= b0[0] && !lb; right <= b0[1] && !rb; lb <= b0[0]; rb <= b0[1];
                        if (wheel && by[3:0] != 0) begin turn <= 1'b1; dz <= -$signed(by[3:0]); end
                    end
                end
            end
        end else if (us && quiet == 15'd20000) begin // 20 ms of silence: start again with the first bit and byte
            n <= 0; bn <= 0; tx <= 1'b0; d_low <= 1'b0;
        end else if (!found && wt == 0 && quiet > 15'd3000 && hold == 0) begin
            if (waiting) begin plain <= ~plain; ci <= plain ? 3'd0 : 3'd7; wheel <= 1'b0; waiting <= 1'b0; getid <= 1'b0; end      // no answer: the other way
            else begin wt <= RETRY; hold <= 8'd130; c_low <= 1'b1; tx <= 1'b1; n <= 0; quiet <= 0; waiting <= 1'b1; end
        end
    end
endmodule
