// 12-bit current-sense ADC, +-32 A, with optional +-3 LSB triangular noise and faults.
module adc_model (
    input  wire               clk, rst,
    input  wire               sample,
    input  wire signed [24:0] i25,
    input  wire               noise, offset, zero,
    output reg  signed [11:0] code,
    output reg                valid
);
    reg  [15:0] lfsr;
    wire [15:0] nx = {lfsr[0]^lfsr[2]^lfsr[3]^lfsr[5], lfsr[15:1]};
    wire signed [14:0] n = noise  ? $signed({13'd0, nx[1:0]}) + $signed({13'd0, nx[3:2]}) - 15'sd3 : 15'sd0;
    wire signed [14:0] o = offset ? 15'sd96 : 15'sd0;
    wire signed [14:0] c = $signed(i25[24:12]) + n + o;
    always @(posedge clk) begin
        valid <= sample && !rst;
        if (rst) begin lfsr <= 16'hACE1; code <= 0; end
        else if (sample) begin
            lfsr <= nx;
            code <= zero ? 12'sd0 : (c > 15'sd2047) ? 12'sd2047 :
                    (c < -15'sd2048) ? -12'sd2048 : c[11:0];
        end
    end
endmodule
