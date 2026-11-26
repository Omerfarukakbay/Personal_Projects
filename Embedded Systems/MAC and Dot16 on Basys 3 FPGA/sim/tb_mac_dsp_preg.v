`timescale 1ns / 1ps
// Self-checking testbench for mac_dsp_preg (week 6, PREG version): wrap version with sticky overflow flag.
// Test 1: 1000 random vectors, ACC_W = 24 (vectors.txt). They never overflow,
//         so wrap and saturate give the same acc, and ovf must stay 0.
// Test 2: 12 vectors, ACC_W = 16, wrap (vectors_wrap16.txt): acc wraps, ovf goes to 1 and stays 1.
// Test 3: rst clears ovf.
module tb_mac_dsp_preg;
    reg clk = 0;
    always #5 clk = ~clk;

    reg               rst = 1, en24 = 0, en16 = 0;
    reg  signed [7:0] a = 0, b = 0;
    wire signed [23:0] acc24;
    wire signed [15:0] acc16;
    wire              val24, val16, ovf24, ovf16;

    mac_dsp_preg #(.ACC_W(24)) dut24 (.clk(clk), .rst(rst), .en(en24), .a(a), .b(b),
                                               .acc_valid(val24), .acc(acc24), .ovf(ovf24));
    mac_dsp_preg #(.ACC_W(16)) dut16 (.clk(clk), .rst(rst), .en(en16), .a(a), .b(b),
                                               .acc_valid(val16), .acc(acc16), .ovf(ovf16));

    reg [23:0] mem24 [0:2999];
    reg [23:0] mem16 [0:47];          // 12 lines x 4 words (a b acc ovf)
    integer i, j24 = 0, j16 = 0, errors = 0;

    // checker: compares each result as it comes out of the pipeline
    always @(posedge clk) begin
        #1;
        if (val24) begin
            if (acc24 !== mem24[3*j24+2][23:0] || ovf24 !== 1'b0) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("T1 MISMATCH result %0d: acc %h (exp %h), ovf %b (exp 0)", j24+1, acc24, mem24[3*j24+2][23:0], ovf24);
            end
            j24 = j24 + 1;
        end
        if (val16) begin
            if (acc16 !== mem16[4*j16+2][15:0] || ovf16 !== mem16[4*j16+3][0]) begin
                errors = errors + 1;
                $display("T2 MISMATCH result %0d: acc %h (exp %h), ovf %b (exp %0d)",
                         j16+1, acc16, mem16[4*j16+2][15:0], ovf16, mem16[4*j16+3][0]);
            end
            j16 = j16 + 1;
        end
    end

    initial begin
        $readmemh("vectors.txt",        mem24);
        $readmemh("vectors_wrap16.txt", mem16);
        @(posedge clk); @(posedge clk); #1 rst = 0;

        for (i = 0; i < 1000; i = i + 1) begin
            a = mem24[3*i]; b = mem24[3*i+1]; en24 = 1;
            @(posedge clk); #1;
        end
        en24 = 0;
        for (i = 0; i < 12; i = i + 1) begin
            a = mem16[4*i]; b = mem16[4*i+1]; en16 = 1;
            @(posedge clk); #1;
        end
        en16 = 0;
        repeat (5) @(posedge clk);
        #2;

        // Test 3: rst clears the sticky flag
        rst = 1; @(posedge clk); #1 rst = 0;
        if (ovf16 !== 1'b0) begin errors = errors + 1; $display("T3 MISMATCH: ovf still %b after rst", ovf16); end

        if (j24 != 1000) begin errors = errors + 1; $display("T1: got %0d results, expected 1000", j24); end
        if (j16 != 12)   begin errors = errors + 1; $display("T2: got %0d results, expected 12", j16); end
        if (errors == 0) $display("PASS: %0d + %0d results, ovf flag correct", j24, j16);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
