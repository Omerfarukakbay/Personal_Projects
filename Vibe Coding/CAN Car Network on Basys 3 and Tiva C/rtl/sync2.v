// Two-flip-flop synchroniser for asynchronous inputs.
module sync2 #(parameter W = 1, parameter INIT = 0) (
    input  wire         clk,
    input  wire [W-1:0] d,
    output reg  [W-1:0] q
);
    (* ASYNC_REG = "TRUE" *) reg [W-1:0] m;
    initial begin m = {W{INIT[0]}}; q = {W{INIT[0]}}; end
    always @(posedge clk) begin m <= d; q <= m; end
endmodule
