// Shows a 14-bit value (0..9999) on the Basys 3 display. Double-dabble conversion.
module seg7 (
    input  wire        clk,
    input  wire [13:0] value,
    output reg  [6:0]  seg,
    output reg  [3:0]  an
);
    reg [16:0] div;                                 // 763 Hz per digit
    reg [29:0] dd;
    reg [15:0] bcd;
    reg [3:0]  n;
    initial begin div = 0; dd = 0; bcd = 0; n = 0; seg = 7'h7F; an = 4'hF; end
    function [3:0] adj; input [3:0] x; adj = (x >= 5) ? x + 4'd3 : x; endfunction
    wire [29:0] a = {adj(dd[29:26]), adj(dd[25:22]), adj(dd[21:18]), adj(dd[17:14]), dd[13:0]};
    always @(posedge clk) begin
        div <= div + 1'b1;
        if (n == 0) begin
            if (div == 0) begin dd <= {16'd0, value}; n <= 4'd14; end
        end else begin
            dd <= {a[28:0], 1'b0}; n <= n - 1'b1;
            if (n == 1) bcd <= a[28:13];
        end
    end
    reg [3:0] dig;
    always @(posedge clk) begin
        an  <= ~(4'b0001 << div[16:15]);
        dig <= bcd[div[16:15]*4 +: 4];
        case (dig)
            4'd0: seg <= 7'b1000000; 4'd1: seg <= 7'b1111001; 4'd2: seg <= 7'b0100100;
            4'd3: seg <= 7'b0110000; 4'd4: seg <= 7'b0011001; 4'd5: seg <= 7'b0010010;
            4'd6: seg <= 7'b0000010; 4'd7: seg <= 7'b1111000; 4'd8: seg <= 7'b0000000;
            4'd9: seg <= 7'b0010000; default: seg <= 7'b1111111;
        endcase
    end
endmodule
