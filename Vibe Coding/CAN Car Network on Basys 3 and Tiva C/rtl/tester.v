// A small workshop tester without a PC: asks the ECU for its confirmed faults twice a second (UDS service 19 02),
// including answers that need several frames (ISO-TP with flow control), and clears them on demand (service 14).
module tester #(parameter MS = 100_000) (
    input  wire        clk, rst, on, clear,
    output reg         push,                        // one frame for the gateway's queue (identifier 0x7E0, 8 bytes)
    output reg  [63:0] frame,
    input  wire        rx_valid,                    // a frame with identifier 0x7E8 and 8 bytes
    input  wire [63:0] rx,
    output reg  [9:0]  dtc,                         // 5 faults: 0 none, 1 stored, 2 stored and present
    output reg         known
);
    localparam [119:0] CODES = {24'hC07300, 24'hC41500, 24'hC40100, 24'hC12100, 24'hC10000};
    reg [$clog2(MS)-1:0] div;  reg [9:0] ms;  reg [1:0] miss;  reg want_clear;
    reg [63:0] d;  reg [3:0] k;  reg run;  reg [11:0] left;  reg [11:0] p;  reg [31:0] w;  reg [9:0] nd;  reg active, eval;  reg [3:0] sn;
    integer i;
    always @(posedge clk) begin
        push <= 1'b0; eval <= 1'b0;
        div <= div == MS-1 ? 0 : div + 1'b1;
        if (clear) want_clear <= 1'b1;
        if (div == 0) begin
            ms <= ms == 10'd499 ? 10'd0 : ms + 1'b1;
            if (ms == 0) begin push <= 1'b1; frame <= 64'h03190208_CCCCCCCC; active <= 1'b0; if (&miss) known <= 1'b0; else miss <= miss + 1'b1; end
            if (ms == 250 && want_clear) begin push <= 1'b1; frame <= 64'h0414FFFFFF_CCCCCC; want_clear <= 1'b0; end
        end
        // ---- answer, one byte per clock
        if (rx_valid) begin
            d <= rx; run <= 1'b0;
            if (rx[63:60] == 0 && rx[55:48] == 8'h59) begin d <= rx << 8; k <= 4'd7; left <= {8'd0, rx[59:56]}; p <= 0; nd <= 0; run <= 1'b1; active <= 1'b0; end
            else if (rx[63:60] == 1 && rx[47:40] == 8'h59) begin d <= rx << 16; k <= 4'd6; left <= rx[59:48]; p <= 0; nd <= 0; run <= 1'b1; active <= 1'b1; sn <= 4'd1; push <= 1'b1; frame <= 64'h300000CC_CCCCCCCC; end
            else if (rx[63:60] == 2 && active && rx[59:56] == sn) begin d <= rx << 8; k <= 4'd7; run <= 1'b1; sn <= sn + 1'b1; end
        end else if (run) begin
            w <= {w[23:0], d[63:56]}; d <= d << 8; k <= k - 1'b1; p <= p + 1'b1; left <= left - 1'b1;
            if (p >= 3 && p[1:0] == 2'd2) eval <= 1'b1;                 // bytes 3..6, 7..10, ...: code and status
            if (k == 1 || left == 1) run <= 1'b0;
        end
        if (eval) for (i = 0; i < 5; i = i + 1) if (w[31:8] == CODES[24*i +: 24] && w[3]) nd[2*i +: 2] <= w[0] ? 2'd2 : 2'd1;
        if (left == 0 && !run && !eval && p != 0) begin dtc <= nd; known <= 1'b1; miss <= 0; p <= 0; active <= 1'b0; end
        if (rst || !on) begin div <= 1; ms <= 10'd400; push <= 0; miss <= 0; want_clear <= 0; run <= 0; active <= 0; p <= 0; left <= 0; known <= 0; dtc <= 0; eval <= 0; end
    end
endmodule
