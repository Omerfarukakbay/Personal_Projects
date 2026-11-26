// x_ram.v - 16 x 8-bit RAM that holds the neuron's inputs x[0..15] (Q1.7).
// One write port (to load x before a run) and one read port (used by dot16 during a run).
// Simple dual-port: write and read have separate addresses, so loading and reading never clash.
// Read is synchronous: dout has mem[raddr] 1 cycle after raddr (same as weight_rom).
module x_ram #(
    parameter DEPTH = 16,
    parameter AW    = 4,
    parameter W     = 8
)(
    input  wire          clk,
    // write port
    input  wire          we,            // 1 = write wdata into mem[waddr] on this clock edge
    input  wire [AW-1:0] waddr,
    input  wire [W-1:0]  wdata,
    // read port
    input  wire [AW-1:0] raddr,
    output reg  [W-1:0]  dout           // mem[raddr], valid 1 cycle after raddr
);
    (* ram_style = "block" *) reg [W-1:0] mem [0:DEPTH-1];   // force BRAM (see weight_rom.v)

    always @(posedge clk) begin
        if (we) mem[waddr] <= wdata;    // write
        dout <= mem[raddr];             // read every cycle; if waddr == raddr in the same cycle
                                        // you get the OLD value ("read first"), dot16 never does that
    end
endmodule
