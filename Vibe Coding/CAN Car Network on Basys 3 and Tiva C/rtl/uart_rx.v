// UART receiver, 8N1. Samples each bit once in its middle; DIV = clocks per bit.
module uart_rx #(parameter DIV = 100) (
    input  wire       clk, rst,
    input  wire       rx,          // already synchronised
    output reg  [7:0] data,
    output reg        valid        // one-clock pulse
);
    localparam CW = $clog2(DIV + DIV/2);
    reg [CW-1:0] cnt;
    reg [3:0]    bitn;             // 0 start, 1..8 data, 9 stop
    reg          busy;

    always @(posedge clk) begin
        valid <= 1'b0;
        if (rst) begin
            busy <= 1'b0; cnt <= 0; bitn <= 0; data <= 0;
        end else if (!busy) begin
            if (!rx) begin busy <= 1'b1; cnt <= DIV/2 - 1; bitn <= 0; end
        end else if (cnt != 0) begin
            cnt <= cnt - 1'b1;
        end else begin
            cnt  <= DIV - 1;
            bitn <= bitn + 1'b1;
            if (bitn == 0) begin
                if (rx) busy <= 1'b0;                  // glitch, not a start bit
            end else if (bitn <= 8) begin
                data <= {rx, data[7:1]};
            end else begin
                busy  <= 1'b0;
                valid <= rx;                           // drop bytes with a framing error
            end
        end
    end
endmodule
