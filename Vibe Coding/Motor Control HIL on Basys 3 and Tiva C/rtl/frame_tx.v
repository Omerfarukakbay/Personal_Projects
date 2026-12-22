// Frame transmitter, the mirror of frame_rx. Payload up to 12 bytes, first byte in [7:0].
module frame_tx (
    input  wire        clk, rst,
    input  wire        start,                       // accepted when ready
    input  wire [7:0]  ftype,
    input  wire [3:0]  len,
    input  wire [15:0] seq,
    input  wire [95:0] payload,
    output wire        ready,
    output reg  [7:0]  tx_data,
    output reg         tx_start,
    input  wire        tx_ready
);
    `include "crc16.vh"
    reg [127:0] sh;                                 // type, len, seq, payload
    reg [4:0]   left;                               // bytes before the CRC
    reg [15:0]  crc;
    reg [2:0]   st;
    localparam IDLE=0, SYNC=1, BODY=2, CRCL=3, CRCH=4;
    assign ready = (st == IDLE);
    wire go = tx_ready && !tx_start;

    always @(posedge clk) begin
        tx_start <= 1'b0;
        if (rst) begin
            st <= IDLE; sh <= 0; left <= 0; crc <= 0; tx_data <= 0;
        end else case (st)
            IDLE: if (start) begin
                sh <= {payload, seq, 4'd0, len, ftype};
                left <= 5'd4 + len; crc <= 16'hFFFF; st <= SYNC;
            end
            SYNC: if (go) begin tx_data <= 8'hA5; tx_start <= 1'b1; st <= BODY; end
            BODY: if (go) begin
                tx_data <= sh[7:0]; tx_start <= 1'b1;
                crc <= crc16_byte(crc, sh[7:0]);
                sh <= sh >> 8; left <= left - 1'b1;
                if (left == 1) st <= CRCL;
            end
            CRCL: if (go) begin tx_data <= crc[7:0];  tx_start <= 1'b1; st <= CRCH; end
            CRCH: if (go) begin tx_data <= crc[15:8]; tx_start <= 1'b1; st <= IDLE; end
            default: st <= IDLE;
        endcase
    end
endmodule
