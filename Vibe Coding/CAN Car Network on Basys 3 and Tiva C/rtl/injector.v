// Inverts exactly one bit of chosen frames. Field and position are counted without stuff bits (numbers as in can_core).
// One arm value: [4:0] field, [11:5] position, [12] any identifier, [23:13] standard identifier, [31:24] number of frames, 255 = endless
module injector (
    input  wire        clk, rst, arm,
    input  wire [31:0] cfg,
    input  wire        bit_start, next_stuff,
    input  wire [4:0]  field,
    input  wire [6:0]  pos,
    input  wire [10:0] id,
    output reg         flip, hit,
    output reg  [15:0] count
);
    reg [31:0] c;
    always @(posedge clk) begin
        hit <= 1'b0;
        if (bit_start) begin
            flip <= 1'b0;
            if (c[31:24] != 0 && field == c[4:0] && pos == c[11:5] && !next_stuff && (c[12] || id == c[23:13])) begin
                flip <= 1'b1; hit <= 1'b1; count <= count + 1'b1; if (c[31:24] != 8'hFF) c[31:24] <= c[31:24] - 1'b1; end
        end
        if (arm) c <= cfg;
        if (rst) begin c <= 0; flip <= 0; count <= 0; end
    end
endmodule
