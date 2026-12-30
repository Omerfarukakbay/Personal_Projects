// The Tiva C reports its state in the width of the sample pulses: 1 us = 0, 3 us = 1, 5 us = start.
// 16 bits, MSB first: state[1:0], mode[1:0], faults[7:0], check[3:0] (nibbles XOR A).
module stat_rx (
    input  wire        clk, rst,
    input  wire        pulse,                       // synchronised sample line
    output reg  [11:0] stat,                        // {state, mode, faults}
    output reg         fresh                        // a valid report arrived in the last 84 ms
);
    reg         p;
    reg  [9:0]  w;
    reg  [15:0] sh;
    reg  [4:0]  left;
    reg  [22:0] age;
    wire [15:0] nx = {sh[14:0], w >= 10'd200};
    always @(posedge clk) begin
        p <= pulse;
        if (rst) begin w <= 0; sh <= 0; left <= 0; stat <= 0; fresh <= 0; age <= 0; end
        else begin
            if (age != 0) age <= age - 1'b1; else fresh <= 1'b0;
            if (pulse) begin if (!p) w <= 0; else if (w != 10'h3FF) w <= w + 1'b1; end
            else if (p) begin                       // end of a pulse
                if (w >= 10'd400) left <= 5'd16;
                else if (left != 0) begin
                    sh <= nx; left <= left - 1'b1;
                    if (left == 1 && (nx[15:12] ^ nx[11:8] ^ nx[7:4] ^ 4'hA) == nx[3:0]) begin
                        stat <= nx[15:4]; fresh <= 1'b1; age <= 23'h7FFFFF;
                    end
                end
            end
        end
    end
endmodule
