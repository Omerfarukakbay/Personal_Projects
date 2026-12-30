// A PS/2 mouse model, with and without a wheel: must be started, then sends movement, click and wheel packets.
`timescale 1ns/1ps
module tb_mouse;
    reg clk = 0; always #5 clk = ~clk; reg rst = 1;
    reg mc = 0, md = 0; wire hc, hd; wire c = !(mc | hc), d = !(md | hd);          // 1 = pulls low
    wire [9:0] px, py; wire l, r, t, found, wheel; wire signed [3:0] dz; integer errors = 0, lefts = 0, rights = 0, z = 0;
    ps2_mouse #(.RETRY(23'd12000)) dut (.clk(clk), .rst(rst), .c_in(c), .d_in(d), .c_low(hc), .d_low(hd), .px(px), .py(py), .left(l), .right(r), .turn(t), .dz(dz), .found(found), .wheel(wheel));
    always @(posedge clk) begin lefts += l; rights += r; if (t) z += dz; end
    task check(input string what, input integer got, want); if (got != want) errors++; $display("  %-34s %5d   expected %5d  %s", what, got, want, got == want ? "ok" : "FAIL"); endtask
    task tick; #20000 mc = 1; #40000 mc = 0; #20000; endtask
    task send(input [7:0] b, input bit damage = 0); reg [10:0] f; f = {1'b1, ~^b ^ damage, b, 1'b0};
        for (int k = 0; k < 11; k++) begin md = !f[k]; tick; end md = 0; #300000; endtask
    task get(output [7:0] b, output bit ok); reg [9:0] f;
        wait (!c); wait (c && !d); for (int k = 0; k < 10; k++) begin tick; f[k] = d; end      // data is stable while the clock is high
        md = 1; tick; md = 0; b = f[7:0]; ok = (^f[8:0]) && f[9]; #300000; endtask
    reg [7:0] b; bit ok;
    task expect_cmd(input [7:0] w); get(b, ok); check("command", b, w); check("  parity and stop bit", ok, 1); endtask
    task start(input [7:0] ident); reg [7:0] q [0:6] = '{8'hF3, 8'd200, 8'hF3, 8'd100, 8'hF3, 8'd80, 8'hF2};
        for (int k = 0; k < 7; k++) begin expect_cmd(q[k]); send(8'hFA); end send(ident); expect_cmd(8'hF4); check("not found yet", found, 0); send(8'hFA); check("found", found, 1); check("wheel", wheel, ident == 3); endtask
    task move(input [7:0] f, dx, dy, dw = 0); send(f); send(dx); send(dy); if (wheel) send(dw); endtask
    task use_it;
        move(8'h08, 50, 0);  check("x", px, 450); check("y", py, 300); move(8'h38, -100, -20); check("x", px, 350); check("y", py, 320);
        lefts = 0; rights = 0; move(8'h09, 0, 0); move(8'h09, 1, 0); check("one left click", lefts, 1); move(8'h0A, 0, 0); check("one right click", rights, 1);
        for (int k = 0; k < 5; k++) move(8'h18, 8'h80, 0); check("stops at the edge", px, 0);
        send(8'h08); #25.0e6; move(8'h08, 7, 3); check("recovers after a lost byte", px, 7); check("y", py, 317); send(8'h08, 1); #25.0e6; move(8'h08, 5, 0); check("ignores a damaged byte", px, 12);
    endtask
    initial begin
        #200 rst = 0; start(3); use_it; z = 0; move(8'h08, 0, 0, 8'hFF); check("wheel up one notch", z, 1); move(8'h08, 0, 0, 8'h02); check("wheel down two notches", z, -1); check("wheel does not move the pointer", px, 12);
        send(8'hAA); check("mouse plugged in again", found, 0); start(0); rst = 1; #1000 rst = 0; start(0); use_it;                       // answers, but has no wheel
        rst = 1; #1000 rst = 0; expect_cmd(8'hF3); expect_cmd(8'hF4); send(8'hFA); check("old mouse: found with the plain start", found, 1); check("no wheel", wheel, 0); use_it;
        $display("tb_mouse: %0d errors: %s", errors, errors ? "FAIL" : "PASS"); $finish;
    end
    initial begin #900.0e6 $display("tb_mouse: timeout FAIL"); $finish; end
endmodule
