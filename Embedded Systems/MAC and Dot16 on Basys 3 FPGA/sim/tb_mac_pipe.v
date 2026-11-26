`timescale 1ns / 1ps
// Self-checking testbench for mac_pipe (week 5, step 3).
// The result of input i appears some cycles later, so driving and checking
// are two separate processes: the driver feeds one vector per cycle, the
// checker compares acc each time acc_valid is 1, in order.
// Test 1: 1000 random vectors, ACC_W = 24 (vectors.txt)
// Test 2: 12 saturation vectors, ACC_W = 16 (vectors_sat.txt)
// Test 3: gaps in en (bubbles) must not change the result.
module tb_mac_pipe;

    reg clk = 0;
    always #5 clk = ~clk;                       // 100 MHz

    reg               rst = 1;
    reg               en24 = 0, en16 = 0;
    reg  signed [7:0] a = 0, b = 0;
    wire signed [23:0] acc24;
    wire signed [15:0] acc16;
    wire              val24, val16;

    mac_pipe #(.ACC_W(24), .SATURATE(1)) dut24 (.clk(clk), .rst(rst), .en(en24), .a(a), .b(b), .acc_valid(val24), .acc(acc24));
    mac_pipe #(.ACC_W(16), .SATURATE(1)) dut16 (.clk(clk), .rst(rst), .en(en16), .a(a), .b(b), .acc_valid(val16), .acc(acc16));

    reg [23:0] mem24 [0:2999];
    reg [23:0] mem16 [0:35];
    integer i, j24 = 0, j16 = 0, errors = 0;
    integer t_first_in = -1, t_first_out = -1, cycle = 0;

    always @(posedge clk) cycle <= cycle + 1;

    // ---------- checker: runs on its own, after every clock edge ----------
    always @(posedge clk) begin
        #1;
        if (val24) begin
            if (t_first_out < 0) t_first_out = cycle;
            if (acc24 !== mem24[3*j24+2][23:0]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("T1 MISMATCH result %0d: got %h expected %h", j24+1, acc24, mem24[3*j24+2][23:0]);
            end
            j24 = j24 + 1;
        end
        if (val16) begin
            if (acc16 !== mem16[3*j16+2][15:0]) begin
                errors = errors + 1;
                $display("T2 MISMATCH result %0d: got %h expected %h", j16+1, acc16, mem16[3*j16+2][15:0]);
            end
            j16 = j16 + 1;
        end
    end

    // ---------- driver ----------
    initial begin
        $readmemh("vectors.txt",     mem24);
        $readmemh("vectors_sat.txt", mem16);
        @(posedge clk); @(posedge clk); #1 rst = 0;

        // Test 1 + 3: random vectors, one per cycle, with a 2-cycle gap (bubble) every 100 vectors
        for (i = 0; i < 1000; i = i + 1) begin
            if (i % 100 == 50) begin            // bubble: en = 0, inputs are garbage
                en24 = 0; a = 8'h7f; b = 8'h7f;
                @(posedge clk); @(posedge clk); #1;
            end
            a = mem24[3*i]; b = mem24[3*i+1]; en24 = 1;
            if (t_first_in < 0) t_first_in = cycle;
            @(posedge clk); #1;
        end
        en24 = 0;

        // Test 2: saturation, 16 bit, back to back
        for (i = 0; i < 12; i = i + 1) begin
            a = mem16[3*i]; b = mem16[3*i+1]; en16 = 1;
            @(posedge clk); #1;
        end
        en16 = 0;

        repeat (5) @(posedge clk);              // let the pipeline drain
        #2;
        $display("latency: first result appeared %0d clock edges after the first input", t_first_out - t_first_in);
        if (j24 != 1000) begin errors = errors + 1; $display("T1: got %0d results, expected 1000", j24); end
        if (j16 != 12)   begin errors = errors + 1; $display("T2: got %0d results, expected 12", j16); end
        if (errors == 0) $display("PASS: %0d + %0d results, all correct", j24, j16);
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end

endmodule
