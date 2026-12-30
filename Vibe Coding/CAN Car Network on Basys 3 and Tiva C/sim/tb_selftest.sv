// Short run of the self-test design: both nodes must send, and nothing may be wrong.
`timescale 1ns/1ps
module tb_selftest;
    reg clk = 0; always #5 clk = ~clk; reg [15:0] sw = 0; wire bus, txa;
    selftest_top dut (.clk(clk), .btnC(1'b0), .sw(sw), .jc_bus(bus), .jc_txa(txa), .led(), .seg(), .an());
    integer e = 0; always @(posedge clk) if (dut.ea | dut.eb) e++;
    initial begin
        #80.0e6; $display("  clean: A sent %0d, B sent %0d, received %0d %0d, wrong %0d, errors %0d", dut.na, dut.nb, dut.gb, dut.ga, dut.bad, e);
        if (dut.bad || e || dut.na < 100 || dut.nb < 100 || dut.na - dut.gb > 1 || dut.nb - dut.ga > 1) $display("tb_selftest: FAIL"); else $display("tb_selftest: PASS");
        $finish;
    end
endmodule
