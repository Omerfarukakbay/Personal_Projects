// Wired mode: the ADC as an SPI slave (mode 0, 16 bits, MSB first, sign-extended code).
// The falling edge of CS takes the sample; SCK may run up to clk/8.
module spi_adc (
    input  wire               clk,
    input  wire               cs_n, sck,            // synchronised
    input  wire signed [11:0] code,
    input  wire               code_valid,
    output reg                sample,
    output wire               miso
);
    reg cs_d, sck_d;
    reg [15:0] sh;
    initial begin cs_d = 1; sck_d = 0; sh = 0; sample = 0; end
    always @(posedge clk) begin
        cs_d <= cs_n; sck_d <= sck;
        sample <= cs_d && !cs_n;
        if (code_valid) sh <= {{4{code[11]}}, code};
        else if (!cs_n && sck_d && !sck) sh <= {sh[14:0], 1'b0};
    end
    assign miso = sh[15];
endmodule
