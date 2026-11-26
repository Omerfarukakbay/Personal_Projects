`timescale 1ns / 1ps
// tb_sync2: change d_async at odd times (not on the clock edge) and check that q follows
// 1 to 2 clock edges later and never earlier.
module tb_sync2;
    reg clk = 0; always #5 clk = ~clk;
    reg d = 0; wire q;
    sync2 dut (.clk(clk), .d_async(d), .q(q));
    integer errors = 0, i, edges;
    reg want;
    initial begin
        #23;
        for (i = 0; i < 20; i = i + 1) begin
            want = ~d;
            #(3 + (i * 7) % 9) d = want;               // change somewhere between clock edges
            edges = 0;
            while (q !== want && edges < 5) begin @(posedge clk); #1; edges = edges + 1; end
            if (edges < 1 || edges > 2) begin
                errors = errors + 1; $display("change %0d: q followed after %0d edges (expected 1-2)", i, edges);
            end
            #(40);
        end
        if (errors == 0) $display("PASS: q always followed d_async after 1-2 clock edges");
        else             $display("FAIL: %0d errors", errors);
        $finish;
    end
endmodule
