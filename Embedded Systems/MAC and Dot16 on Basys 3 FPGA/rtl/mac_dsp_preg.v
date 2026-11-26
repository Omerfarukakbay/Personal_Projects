// MAC with the accumulator inside the DSP48E1 P register (PREG = 1).
// Difference from mac_dsp.v: the overflow flag is computed from the REGISTERED
// accumulator, never from the adder output, so nothing needs the unregistered sum
// and Vivado can keep acc in PREG.
//   acc_w : ACC_W+1 bits, lives in PREG. Its low ACC_W bits are exactly the
//           wrapped 24-bit result (wrap = keep the low bits).
//   ovf   : 1 when acc_w is outside the ACC_W range (top two bits differ),
//           and stays 1 (sticky) until rst. Same cycle as acc, no extra latency.
//           One guard bit is enough: a product is at most 2^14, so acc_w cannot jump
//           from inside the 24-bit range past the 25-bit range in one step.
// Wrap only: saturation would need logic inside the loop, which is what blocks PREG.
(* use_dsp = "yes" *)
module mac_dsp_preg #(
    parameter DATA_W = 8,
    parameter ACC_W  = 24
)(
    input  wire                      clk,
    input  wire                      rst,       // synchronous
    input  wire                      en,
    input  wire signed [DATA_W-1:0]  a,
    input  wire signed [DATA_W-1:0]  b,
    output reg                       acc_valid,
    output wire signed [ACC_W-1:0]   acc,
    output wire                      ovf
);
    reg signed [DATA_W-1:0]   a_r, b_r;   // AREG, BREG
    reg signed [2*DATA_W-1:0] p_r;        // MREG
    reg signed [ACC_W:0]      acc_w;      // PREG: one guard bit above the 24-bit result
    reg                       v1, v2;
    reg                       ovf_seen;   // remembers an overflow from an earlier cycle

    always @(posedge clk) begin
        a_r <= a;  b_r <= b;  v1 <= en & ~rst;
        p_r <= a_r * b_r;     v2 <= v1 & ~rst;
    end

    // the accumulate loop: only the adder sits between PREG and PREG
    always @(posedge clk) begin
        if (rst)     acc_w <= 0;
        else if (v2) acc_w <= acc_w + p_r;
    end

    // everything below reads the registered acc_w, so it is outside the DSP loop
    wire ovf_now = acc_w[ACC_W] ^ acc_w[ACC_W-1];   // top two bits differ: outside 24-bit range
    always @(posedge clk) begin
        if (rst) begin acc_valid <= 0; ovf_seen <= 0; end
        else begin
            acc_valid <= v2;
            if (ovf_now) ovf_seen <= 1;
        end
    end

    assign acc = acc_w[ACC_W-1:0];        // wrapped result = low ACC_W bits
    assign ovf = ovf_seen | ovf_now;      // sticky, and already 1 in the cycle it happens
endmodule
