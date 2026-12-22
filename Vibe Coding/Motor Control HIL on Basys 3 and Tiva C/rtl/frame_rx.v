// Frame parser:  A5 | type | len | seq_lo seq_hi | payload | crc_lo crc_hi
// Pulses ok only for a frame with a correct CRC. A silent gap resynchronises it.
module frame_rx #(parameter GAP = 200_000) (       // clocks without a byte before giving up
    input  wire        clk, rst,
    input  wire [7:0]  data,
    input  wire        valid,
    output reg  [7:0]  ftype,
    output reg  [15:0] seq,
    output reg  [63:0] payload,                     // first byte in [7:0]
    output reg         ok,
    output reg         bad
);
    `include "crc16.vh"
    localparam S_SYNC=0, S_TYPE=1, S_LEN=2, S_SEQL=3, S_SEQH=4, S_PAY=5, S_CRCL=6, S_CRCH=7;
    reg [2:0]  st;
    reg [3:0]  len, idx;
    reg [15:0] crc;
    reg [7:0]  crcl;
    reg [$clog2(GAP)-1:0] gap;

    always @(posedge clk) begin
        ok <= 1'b0; bad <= 1'b0;
        if (rst) begin
            st <= S_SYNC; gap <= 0; crc <= 16'hFFFF; len <= 0; idx <= 0;
            ftype <= 0; seq <= 0; payload <= 0; crcl <= 0;
        end else if (valid) begin
            gap <= 0;
            if (st >= S_TYPE && st <= S_PAY) crc <= crc16_byte(crc, data);
            case (st)
                S_SYNC: if (data == 8'hA5) begin st <= S_TYPE; crc <= 16'hFFFF; end
                S_TYPE: begin ftype <= data; st <= S_LEN; end
                S_LEN:  begin
                    len <= data[3:0]; idx <= 0; payload <= 0;
                    if (data > 8) begin st <= S_SYNC; bad <= 1'b1; end
                    else st <= S_SEQL;
                end
                S_SEQL: begin seq[7:0]  <= data; st <= S_SEQH; end
                S_SEQH: begin seq[15:8] <= data; st <= (len == 0) ? S_CRCL : S_PAY; end
                S_PAY:  begin
                    payload[idx[2:0]*8 +: 8] <= data;
                    idx <= idx + 1'b1;
                    if (idx + 1'b1 == len) st <= S_CRCL;
                end
                S_CRCL: begin crcl <= data; st <= S_CRCH; end
                S_CRCH: begin
                    st <= S_SYNC;
                    if ({data, crcl} == crc) ok <= 1'b1; else bad <= 1'b1;
                end
            endcase
        end else if (st != S_SYNC) begin
            if (gap == GAP-1) begin st <= S_SYNC; gap <= 0; bad <= 1'b1; end
            else gap <= gap + 1'b1;
        end
    end
endmodule
