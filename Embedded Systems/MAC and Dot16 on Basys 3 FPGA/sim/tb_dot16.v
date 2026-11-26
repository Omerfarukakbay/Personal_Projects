`timescale 1ns / 1ps
// Self-checking testbench for dot16: loads each x vector, starts, compares with Python.
module tb_dot16;
    reg clk = 0;
    always #5 clk = ~clk;

    reg        rst = 1, start = 0, x_we = 0;
    reg  [3:0] x_waddr = 0;
    reg  [7:0] x_wdata = 0;
    wire       busy, done;
    wire signed [23:0] result;

    dot16 dut (.clk(clk), .rst(rst), .x_we(x_we), .x_waddr(x_waddr), .x_wdata(x_wdata),
               .start(start), .busy(busy), .done(done), .result(result));

    // rounding to Q1.7, the same as round_q in Python: (acc + 64) >>> 7, then clamp
    function [7:0] round_q17(input signed [23:0] acc);
        reg signed [24:0] r;
        begin
            r = ($signed({acc[23], acc}) + 25'sd64) >>> 7;
            if (r > 127)       round_q17 = 8'h7f;
            else if (r < -128) round_q17 = 8'h80;
            else               round_q17 = r[7:0];
        end
    endfunction

    localparam T = 8;
    reg [7:0]  xmem [0:16*T-1];
    reg [31:0] exp  [0:2*T-1];      // "acc q17" per line = 2 words
    integer t, i, errors = 0, t0, cycles;

    initial begin
        $readmemh("x_tests.mem", xmem);
        $readmemh("dot16_expected.mem", exp);
        @(posedge clk); @(posedge clk); #1 rst = 0;

        for (t = 0; t < T; t = t + 1) begin
            // load x[0..15] through the write port
            for (i = 0; i < 16; i = i + 1) begin
                x_we = 1; x_waddr = i; x_wdata = xmem[16*t + i];
                @(posedge clk); #1;
            end
            x_we = 0;
            // start and wait for done
            start = 1; t0 = $time; @(posedge clk); #1 start = 0;
            cycles = 0;
            while (!done && cycles < 100) begin @(posedge clk); #1; cycles = cycles + 1; end
            if (!done) begin
                $display("test %0d TIMEOUT: done never came (check the valid/count logic)", t);
                $display("FAIL"); $finish;
            end
            cycles = ($time - t0) / 10;
            if (result !== exp[2*t][23:0] || round_q17(result) !== exp[2*t+1][7:0]) begin
                errors = errors + 1;
                $display("test %0d MISMATCH: acc %h (exp %h), q1.7 %h (exp %h)",
                         t, result, exp[2*t][23:0], round_q17(result), exp[2*t+1][7:0]);
            end else
                $display("test %0d ok: acc %h q1.7 %h, %0d cycles from start to done", t, result, round_q17(result), cycles);
        end
        if (errors == 0) $display("PASS: all %0d dot products", T);
        else             $display("FAIL: %0d of %0d wrong", errors, T);
        $finish;
    end
endmodule
