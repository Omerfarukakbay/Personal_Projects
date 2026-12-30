// Records the bus as run lengths: [15] level, [14:0] duration in units of 40 ns. 16384 entries, read back later by the PC.
module recorder (
    input  wire        clk, rst, start, line,
    output reg         full,
    input  wire [13:0] addr,
    output reg  [15:0] q
);
    (* ram_style = "block" *) reg [15:0] mem [0:16383];
    reg [13:0] wp;  reg [1:0] div;  reg [14:0] len;  reg lv, run, we;  reg [15:0] wd;
    always @(posedge clk) begin
        if (we) mem[wp] <= wd;
        q <= mem[addr];
    end
    always @(posedge clk) begin
        div <= div + 1'b1; we <= 1'b0;
        if (we) begin wp <= wp + 1'b1; if (&wp) begin run <= 1'b0; full <= 1'b1; end end
        if (run && div == 0) begin
            if (line != lv || &len) begin we <= 1'b1; wd <= {lv, len}; lv <= line; len <= 1; end else len <= len + 1'b1;
        end
        if (start) begin wp <= 0; run <= 1'b1; full <= 1'b0; lv <= line; len <= 0; end
        if (rst) begin wp <= 0; run <= 0; full <= 0; lv <= 1; len <= 0; wd <= 0; div <= 0; end
    end
endmodule
