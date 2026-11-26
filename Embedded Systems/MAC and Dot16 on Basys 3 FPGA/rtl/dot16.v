// dot16.v - one neuron: result = w[0]*x[0] + w[1]*x[1] + ... + w[15]*x[15]
//   w: 16 fixed weights (Q1.7) in weight_rom, loaded from weights.mem
//   x: 16 inputs (Q1.7) in x_ram, written through the x_we/x_waddr/x_wdata port before start
//   result: 24-bit sum in Q2.14 (each product has 14 fraction bits)
// One MAC (mac_dsp_preg, the DSP48E1 version from step 1) does all 16 multiply-adds, one per clock.
//
// Data flow (one stage per clock):
//   rd_addr --> weight_rom --w_q--\
//          \--> x_ram ------x_q---> mac_dsp_preg --acc, acc_valid--> count 16 --> result, done
//
// Think-first answers:
//   1. Cycles from start to done: 1 (start seen) + 16 addresses + 1 (memory read) + 3 (MAC) = 21.
//   2. Largest |sum| = 16 * 128*128 = 262,144 = 2^18 -> 19 bits + sign = 20 bits are enough.
//      The 24-bit accumulator can never overflow for 16 terms, so ovf is not needed here.
module dot16 #(
    parameter ACC_W = 24,
    parameter WFILE = "weights.mem"
)(
    input  wire              clk,
    input  wire              rst,        // synchronous, active high
    // load x[0..15] before starting
    input  wire              x_we,
    input  wire [3:0]        x_waddr,
    input  wire [7:0]        x_wdata,
    // control
    input  wire              start,      // 1-cycle pulse while idle (busy = 0)
    output reg               busy,       // 1 from start until done
    output reg               done,       // 1-cycle pulse: result is valid
    output reg signed [ACC_W-1:0] result
);
    reg  [3:0] rd_addr;      // address sent to both memories: 0..15
    reg        issuing;      // 1 while rd_addr walks 0..15 (stage 0)
    reg        rd_valid;     // issuing delayed by 1: memory outputs are valid now (stage 1)
    reg  [4:0] n_out;        // how many MAC results came back (0..16, needs 5 bits)
    reg        mac_clr;      // 1-cycle pulse that clears the accumulator for a new dot product

    // ---- memories (both read the same address, both have 1 cycle latency) ----
    wire [7:0] w_q, x_q;
    weight_rom #(.FILE(WFILE)) u_rom (.clk(clk), .addr(rd_addr), .dout(w_q));
    x_ram u_ram (.clk(clk), .we(x_we), .waddr(x_waddr), .wdata(x_wdata),
                 .raddr(rd_addr), .dout(x_q));

    // ---- MAC (3-stage, inside one DSP48E1) ----
    // en = rd_valid, NOT issuing: the data arrives 1 cycle after the address, so the valid bit
    // must be delayed by the same 1 cycle (same idea as v1/v2 inside the MAC).
    wire signed [ACC_W-1:0] acc;
    wire acc_valid;
    wire mac_ovf;            // never 1 for 16 terms (see answer 2); left unused
    mac_dsp_preg #(.ACC_W(ACC_W)) u_mac (
        .clk(clk), .rst(rst | mac_clr), .en(rd_valid),
        .a(w_q), .b(x_q),
        .acc_valid(acc_valid), .acc(acc), .ovf(mac_ovf));

    // ---- control ----
    always @(posedge clk) begin
        if (rst) begin
            busy <= 0; done <= 0; issuing <= 0; rd_valid <= 0;
            rd_addr <= 0; n_out <= 0; mac_clr <= 0; result <= 0;
        end else begin
            done     <= 0;                        // default: pulses last 1 cycle
            mac_clr  <= 0;
            rd_valid <= issuing;                  // memory output valid 1 cycle after the address

            if (start && !busy) begin             // new dot product
                busy <= 1; issuing <= 1; rd_addr <= 0; n_out <= 0;
                mac_clr <= 1;                     // clear acc (the MAC sees it next cycle,
                                                  // before the first product arrives)
            end else if (issuing) begin           // walk the address 0..15
                if (rd_addr == 4'd15) issuing <= 0;
                else                  rd_addr <= rd_addr + 1;
            end

            if (busy && acc_valid) begin          // one MAC step finished
                n_out <= n_out + 1;
                if (n_out == 5'd15) begin         // this was the 16th: acc holds the full sum
                    result <= acc; done <= 1; busy <= 0;
                end
            end
        end
    end
endmodule
