// Sensor side of the direct link. Each rising edge of the sample line takes one ADC sample and sends
//   A | n (4-bit sample counter)   current lo hi   supply mV lo hi   CRC-8 (poly 07) over the first five bytes
// at 10 Mbaud, 8N1: finished 6.2 us after the edge.
module sens_link #(parameter DIV = 10) (
    input  wire               clk, rst,
    input  wire               code_valid,           // the sample has been converted
    input  wire signed [11:0] code,
    input  wire        [15:0] vbus,
    output wire               tx
);
    function [7:0] crc8; input [39:0] d; integer k; reg [7:0] c; begin
        c = 0;
        for (k = 39; k >= 0; k = k - 1) c = {c[6:0], 1'b0} ^ ((c[7] ^ d[k]) ? 8'h07 : 8'h00);
        crc8 = c;
    end endfunction
    reg [3:0]  n;
    reg [47:0] sh;                                  // first byte in [47:40]
    reg [2:0]  left;
    reg        calc, start;
    wire       ready;
    always @(posedge clk) begin
        start <= 1'b0; calc <= 1'b0;
        if (rst) begin n <= 0; left <= 0; sh <= 0; end
        else if (code_valid && left == 0) begin
            sh <= {4'hA, n, code[7:0], {4{code[11]}}, code[11:8], vbus[7:0], vbus[15:8], 8'h00};
            n <= n + 1'b1; left <= 3'd6; calc <= 1'b1;
        end else if (calc) sh[7:0] <= crc8(sh[47:8]);
        else if (left != 0 && ready && !start) start <= 1'b1;
        else if (start) begin sh <= sh << 8; left <= left - 1'b1; end
    end
    uart_tx #(.DIV(DIV)) u (.clk(clk), .rst(rst), .data(sh[47:40]), .start(start), .ready(ready), .tx(tx));
endmodule
