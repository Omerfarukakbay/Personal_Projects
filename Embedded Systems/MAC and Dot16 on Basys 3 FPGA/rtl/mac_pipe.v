module mac_pipe #(
    parameter DATA_W   = 8,
    parameter ACC_W    = 24,
    parameter SATURATE = 1          // 1 = clamp, 0 = wrap
)(
    input  wire                      clk,
    input  wire                      rst,       // synchronous, clears acc and valid bits
    input  wire                      en,        // 1 = this cycle's a, b are a real input
    input  wire signed [DATA_W-1:0]  a,
    input  wire signed [DATA_W-1:0]  b,
    output reg                       acc_valid, // 1 = acc shows the result of a real input
    output reg  signed [ACC_W-1:0]   acc
);

// pipeline registers: internal, not ports
reg signed [DATA_W-1:0]   a_r, b_r;   // stage 1
reg signed [2*DATA_W-1:0] p_r;        // stage 2, 16 bit Q2.14
reg                       v1, v2;     // valid bit travelling with the data

wire signed [ACC_W:0] sum = acc + p_r;    // one extra bit to SEE the overflow

localparam signed [ACC_W-1:0] ACC_MAX = {1'b0, {(ACC_W-1){1'b1}}};
localparam signed [ACC_W-1:0] ACC_MIN = {1'b1, {(ACC_W-1){1'b0}}};

wire ovf_pos = ~sum[ACC_W] &  sum[ACC_W-1];   // 0,1 -> too big
wire ovf_neg =  sum[ACC_W] & ~sum[ACC_W-1];   // 1,0 -> too small

// stage 1: capture the inputs
always @(posedge clk) begin
    a_r <= a;  b_r <= b;  v1 <= en & ~rst;
end
// stage 2: multiply
always @(posedge clk) begin
    p_r <= a_r * b_r;  v2 <= v1 & ~rst;
end
// stage 3: add + saturate
always @(posedge clk) begin
    if (rst) begin acc <= 0; acc_valid <= 0; end
    else begin
        acc_valid <= v2;
        if (v2) acc <= SATURATE ? (ovf_pos ? ACC_MAX : (ovf_neg ? ACC_MIN : sum[ACC_W-1:0]))
                                : sum[ACC_W-1:0];
    end
end
endmodule
