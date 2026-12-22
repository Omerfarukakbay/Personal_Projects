// Quadrature outputs from the simulated position, plus an x4 decoder that reads the same
// lines back, so that injected line faults corrupt the count as they would on real hardware.
module encoder (
    input  wire        clk, rst,
    input  wire [1:0]  q,                           // position modulo 4
    input  wire        freeze, a_stuck,
    output reg  [1:0]  ab,                          // {A, B}
    output reg  [15:0] pos
);
    wire [1:0] g   = freeze ? ab : {q[1], q[1] ^ q[0]};
    wire [1:0] nxt = {g[1] & ~a_stuck, g[0]};
    always @(posedge clk)
        if (rst) begin ab <= 2'b00; pos <= 16'd0; end
        else begin
            ab <= nxt;
            case ({ab, nxt})
                4'b0001, 4'b0111, 4'b1110, 4'b1000: pos <= pos + 1'b1;
                4'b0100, 4'b1101, 4'b1011, 4'b0010: pos <= pos - 1'b1;
                default: ;                          // no edge, or an illegal double edge
            endcase
        end
endmodule
