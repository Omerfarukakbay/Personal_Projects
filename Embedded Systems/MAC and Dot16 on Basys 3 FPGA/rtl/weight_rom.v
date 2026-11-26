// weight_rom.v - 16 x 8-bit ROM that holds the neuron's weights (Q1.7).
// Contents come from a hex file (weights.mem, written by gen_dot16.py), one byte per line.
// Synchronous read: put an address in on one clock edge, dout has that word after the NEXT edge
// (1 cycle latency). That register on the output is what lets Vivado use a Block RAM.
module weight_rom #(
    parameter DEPTH = 16,               // number of words
    parameter AW    = 4,                // address width, 2^AW >= DEPTH
    parameter W     = 8,                // word width (Q1.7)
    parameter FILE  = "weights.mem"     // hex file loaded at start (synthesis and simulation)
)(
    input  wire          clk,
    input  wire [AW-1:0] addr,          // which weight to read
    output reg  [W-1:0]  dout           // weight at addr, valid 1 cycle after addr
);
    // rom_style = "block" forces a BRAM. For only 128 bits Vivado would normally pick LUTs
    // (distributed ROM); we force BRAM here to see it in the utilization report.
    (* rom_style = "block" *) reg [W-1:0] mem [0:DEPTH-1];

    initial $readmemh(FILE, mem);       // fill the ROM from the file

    always @(posedge clk)
        dout <= mem[addr];              // registered read -> 1 cycle latency
endmodule
