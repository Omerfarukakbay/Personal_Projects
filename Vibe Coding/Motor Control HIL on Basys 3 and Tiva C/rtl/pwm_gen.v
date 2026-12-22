// Centre-aligned PWM, 20 kHz at 100 MHz (triangle 0..2499..0 over 5000 clocks).
// The high pulse is centred on the period boundary, where the motor current equals its average.
module pwm_gen (
    input  wire        clk,
    input  wire        run,                         // low holds the carrier at the boundary
    input  wire [11:0] cmp,                         // 0..2500
    output wire        pwm
);
    reg [11:0] c;
    reg        down;
    initial begin c = 0; down = 0; end
    always @(posedge clk)
        if (!run) begin c <= 0; down <= 1'b0; end
        else if (!down) begin if (c == 2499) down <= 1'b1; else c <= c + 1'b1; end
        else            begin if (c == 0)    down <= 1'b0; else c <= c - 1'b1; end
    assign pwm = run && (c < cmp);
endmodule
