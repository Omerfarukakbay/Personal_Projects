// The rest of the car: an engine control unit and a brake control unit that send their values periodically.
//   0x0C0 engine, every 10 ms:  speed of rotation (2 bytes, 1/min), 4 bytes 0, message counter 0..15, CRC-8
//   0x1A0 brakes, every 20 ms:  vehicle speed (2 bytes, 0.01 km/h), 4 bytes 0, message counter 0..15, CRC-8
// CRC-8 SAE J1850 over the low identifier byte and bytes 0 to 6, so that a value in the wrong message is noticed as well.
// fault: [0] engine silent [1] brakes silent [2] engine wrong CRC [3] brakes wrong CRC [4] engine counter frozen [5] brakes counter frozen
module vehicle #(parameter MS = 100_000) (
    input  wire        clk, rst, on,
    input  wire [5:0]  fault,
    input  wire [15:0] rpm, speed,
    output reg         tx_req,
    output reg  [10:0] tx_id,
    output reg  [63:0] tx_data,
    input  wire        tx_done
);
    reg [$clog2(MS)-1:0] div;  reg [4:0] ms;  reg tick;
    reg pe, pb;  reg [3:0] ce, cb;  reg [3:0] k;  reg [7:0] crc;  reg who;  reg [63:0] m;  reg make;
    function [7:0] crc8; input [7:0] c, d; integer i; begin crc8 = c ^ d; for (i = 0; i < 8; i = i + 1) crc8 = crc8[7] ? {crc8[6:0], 1'b0} ^ 8'h1D : {crc8[6:0], 1'b0}; end endfunction
    always @(posedge clk) begin
        tick <= div == MS-1; div <= div == MS-1 ? 0 : div + 1'b1;
        if (tick) begin
            ms <= ms == 5'd19 ? 5'd0 : ms + 1'b1;
            if ((ms == 0 || ms == 10) && !fault[0]) pe <= 1'b1;
            if (ms == 5 && !fault[1]) pb <= 1'b1;
        end
        if (tx_done) tx_req <= 1'b0;
        if (!tx_req && !make) begin
            if (pe) begin pe <= 0; who <= 0; make <= 1; k <= 0; crc <= crc8(8'hFF, 8'hC0); m <= {rpm,   32'd0, 4'd0, ce, 8'd0}; if (!fault[4]) ce <= ce + 1'b1; end
            else if (pb) begin pb <= 0; who <= 1; make <= 1; k <= 0; crc <= crc8(8'hFF, 8'hA0); m <= {speed, 32'd0, 4'd0, cb, 8'd0}; if (!fault[5]) cb <= cb + 1'b1; end
        end
        if (make) begin
            k <= k + 1'b1;
            if (k < 7) crc <= crc8(crc, m[63 - 8*k -: 8]);
            else begin make <= 0; tx_req <= 1; tx_id <= who ? 11'h1A0 : 11'h0C0; tx_data <= {m[63:8], ~crc ^ {7'd0, fault[who ? 3 : 2]}}; end
        end
        if (rst || !on) begin div <= 0; ms <= 0; tick <= 0; pe <= 0; pb <= 0; make <= 0; tx_req <= 0; k <= 0; end
        if (rst) begin ce <= 0; cb <= 0; who <= 0; m <= 0; crc <= 0; tx_id <= 0; tx_data <= 0; end
    end
endmodule
