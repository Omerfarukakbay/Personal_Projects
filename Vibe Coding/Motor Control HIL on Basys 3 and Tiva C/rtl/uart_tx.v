// UART transmitter, 8N1. DIV = clocks per bit.
module uart_tx #(parameter DIV = 100) (
    input  wire       clk, rst,
    input  wire [7:0] data,
    input  wire       start,       // accepted when ready
    output wire       ready,
    output reg        tx
);
    reg [$clog2(DIV)-1:0] cnt;
    reg [3:0] bitn;
    reg [8:0] sh;
    reg       busy;
    assign ready = !busy;

    initial tx = 1'b1;
    always @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; tx <= 1'b1; cnt <= 0; bitn <= 0; sh <= 9'h1FF;
        end else if (!busy) begin
            if (start) begin
                busy <= 1'b1; tx <= 1'b0; sh <= {1'b1, data};
                cnt <= DIV - 1; bitn <= 0;
            end
        end else if (cnt != 0) begin
            cnt <= cnt - 1'b1;
        end else begin
            cnt <= DIV - 1;
            if (bitn == 9) busy <= 1'b0;
            else begin tx <= sh[0]; sh <= {1'b1, sh[8:1]}; bitn <= bitn + 1'b1; end
        end
    end
endmodule
