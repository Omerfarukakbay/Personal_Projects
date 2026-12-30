// Direct link: plays the Tiva C on Pmod JC. Drives PWM/DIR/EN and coded sample pulses, receives the 10 Mbaud
// sensor messages, counts encoder edges, uses the recorder with a timed event, and saves two VGA pictures.
`timescale 1ns/1ps
module tb_direct;
    tri1 pc, pd;
    reg clk = 0; always #5 clk = ~clk;
    reg pwm = 0, dir = 0, en = 0, smp = 0; wire a, b, data; reg [15:0] sw = 16'h8000;
    reg rx = 1; wire tx; wire [3:0] vr, vg, vb; wire hs, vs;
    hil_top #(.DIV(10), .GAP(20000)) dut (.clk(clk), .btnC(1'b0), .sw(sw), .RsRx(rx), .RsTx(tx),
        .jc_pwm(pwm), .jc_dir(dir), .jc_en(en), .jc_sample(smp), .jc_reset_n(1'b1),
        .jc_enc_a(a), .jc_enc_b(b), .jc_data(data), .vga_r(vr), .vga_g(vg), .vga_b(vb), .vga_hs(hs), .vga_vs(vs),
        .ps2_clk(pc), .ps2_data(pd), .led(), .seg(), .an());
    integer errors = 0;
    task check(input string what, input real got, want, tol);
        bit bad; bad = got > want + tol || got < want - tol; if (bad) errors++;
        $display("  %-34s %10.3f   expected %10.3f +-%.3f  %s", what, got, want, tol, bad ? "FAIL" : "ok");
    endtask

    // ---- 20 kHz PWM and sample pulses from an unrelated clock (80.004 MHz), like the timer of the Tiva C
    real duty = 0.0; localparam real T = 49997.5;
    integer half = 0, left = 0; reg [15:0] word; reg [11:0] report = 12'h900; real w;    // RUN, speed mode
    event mid;
    initial begin #3.3; forever begin
        if (duty > 0) pwm = 1;
        #(T/2*duty); half ^= 1; if (half) -> mid;
        #(T/2*duty); pwm = 0; #(T*(1.0-duty));
    end end
    always @(mid) begin
        if (left == 0) begin w = 5000; word = {report, report[11:8] ^ report[7:4] ^ report[3:0] ^ 4'hA}; left = 16; end
        else begin left--; w = word[left] ? 3000 : 1000; end
        smp = 1; #(w) smp = 0;
    end

    // ---- sensor messages, sampled with an 80.004 MHz based receiver
    function automatic [7:0] crc8(input [39:0] d); reg [7:0] c; c = 0;
        for (int k = 39; k >= 0; k--) c = {c[6:0], 1'b0} ^ ((c[7] ^ d[k]) ? 8'h07 : 8'h00); return c; endfunction
    integer msgs = 0, badmsg = 0, samples = 0; real amps, volts, tlast, late = 0, isum = 0; reg [47:0] m; reg [3:0] nlast = 15;
    always @(posedge smp) if ($realtime > 100) begin samples++;   // the first pulse falls into the power-on reset
        tlast = $realtime; end
    initial forever begin
        for (int n = 0; n < 6; n++) begin
            @(negedge data); #149.9;
            for (int k = 0; k < 8; k++) begin m[(5-n)*8 + k] = data; #99.99; end
            if (!data) badmsg++;
        end
        msgs++; if ($realtime - tlast > late) late = $realtime - tlast;
        if (m[47:44] != 4'hA || crc8(m[47:8]) != m[7:0] || m[43:40] != 4'(nlast + 1)) badmsg++;
        nlast = m[43:40]; amps = $signed({m[31:24], m[39:32]}) * 32.0 / 2048.0; volts = {m[15:8], m[23:16]} / 1000.0; isum += amps;
    end

    integer cnt = 0, illegal = 0; reg [1:0] p = 0;
    always @(a or b) begin
        case ({p, a, b})
            4'b0001, 4'b0111, 4'b1110, 4'b1000: cnt++;
            4'b0100, 4'b1101, 4'b1011, 4'b0010: cnt--;
            4'b0000, 4'b0101, 4'b1010, 4'b1111: ;
            default: illegal++;
        endcase
        p = {a, b};
    end

    // ---- USB side: send frames, collect recorder frames
    function automatic [15:0] crc16(input [15:0] c0, input [7:0] d); reg [15:0] c; c = c0 ^ {d, 8'h00};
        for (int k = 0; k < 8; k++) c = c[15] ? (c << 1) ^ 16'h1021 : c << 1; return c; endfunction
    task sendb(input [7:0] d); rx = 0; #100; for (int k = 0; k < 8; k++) begin rx = d[k]; #100; end rx = 1; #100; endtask
    task frame(input [7:0] ty, input integer len, input [63:0] pay);
        reg [15:0] c; c = 16'hFFFF; sendb(8'hA5); sendb(ty); c = crc16(c, ty); sendb(len); c = crc16(c, len);
        for (int k = 0; k < 2; k++) begin sendb(0); c = crc16(c, 0); end
        for (int k = 0; k < len; k++) begin sendb(pay[k*8 +: 8]); c = crc16(c, pay[k*8 +: 8]); end
        sendb(c[7:0]); sendb(c[15:8]);
    endtask
    task wreg(input [7:0] r, input [31:0] v); frame(8'h02, 5, {v, r}); #20000; endtask
    reg [7:0] rb [0:31]; integer rn = 0, rows = 0, badrow = 0; reg [63:0] tr [0:4095]; reg [95:0] st; reg stgot = 0; reg [7:0] d;
    initial forever begin
        @(negedge tx); #150; for (int k = 0; k < 8; k++) begin d[k] = tx; #100; end
        if (rn != 0 || d == 8'hA5) begin rb[rn] = d; rn++; end
        if (rn >= 7 && rn == 7 + rb[2]) begin : done
            reg [15:0] c; c = 16'hFFFF; for (int k = 1; k < rn - 2; k++) c = crc16(c, rb[k]);
            if (c != {rb[rn-1], rb[rn-2]}) badrow++;
            if (rb[1] == 8'h85) begin for (int k = 0; k < 8; k++) tr[{rb[4], rb[3]}][k*8 +: 8] = rb[5+k]; rows++; end
            if (rb[1] == 8'h86) begin for (int k = 0; k < 12; k++) st[k*8 +: 8] = rb[5+k]; stgot = 1; end
            rn = 0;
        end
    end

    // ---- pictures
    task picture(input string name);
        integer f, nx, ny; f = $fopen(name, "w"); $fwrite(f, "P3\n800 600\n15\n");
        @(negedge vs); repeat (23) begin @(negedge hs); end      // back porch of 23 lines
        for (ny = 0; ny < 600; ny++) begin
            @(negedge hs); #(64*20 + 12);
            for (nx = 0; nx < 800; nx++) begin $fwrite(f, "%0d %0d %0d\n", vr, vg, vb); #20; end
        end
        $fclose(f);
    endtask

    function automatic real w_ss(input real v); w_ss = (v - 0.1) / (0.05 + 1.0e-6/0.05); endfunction
    integer c0, m0, dip; real wsp;
    real tv, t0v;
    initial begin
        #2000;
        wreg(8'h10, 2); wreg(8'h11, {11'd0, 5'h7, 16'd900}); wreg(8'h12, 32'd1048576); wreg(8'h10, 1);   // 4 A load at 90 ms
        duty = 0.5; @(mid); #1000 en = 1;
        #80.0e6; @(mid); c0 = cnt; m0 = msgs; isum = 0; #10.0e6; @(mid);
        wsp = (cnt - c0) * 6.283185307 / 4096.0 / (200.0 * T * 0.5e-9 * 1.0); wsp = wsp / 1.0;
        check("speed at +50 % (rad/s)", (cnt - c0) * 6.283185307 / 4096.0 / ((msgs - m0) * 2 * T * 1e-9), w_ss(12.0), 1.0);
        check("current from messages (A)", isum / (msgs - m0), 0.1 + 1.0e-6*w_ss(12.0)/0.05, 0.05);
        check("supply from messages (V)", volts, 24.0, 0.001);
        #30.0e6;
        sw[0] = 1; report = 12'hD02; #5.0e6 en = 0; #10.0e6;                // encoder cut, "Tiva" reacts after 5 ms
        check("reaction time (0.1 ms)", dut.react, 50, 1);
        check("report from the Tiva", dut.tstat, 12'hD02, 0); check("report is fresh", dut.tfresh, 1, 0);
        frame(8'h03, 4, 64'h0000_FFFF); m0 = samples; #40000;
        check("status: messages", st[47:16], m0, 0); check("status: reaction", st[63:48], 50, 1); check("status: flags", st[7:0], 8'h05, 0);
        check("status: recorded", st[79:64] > 1250, 1, 0);
        frame(8'h03, 4, {32'd0, 16'd1200, 16'd0}); #(1200 * 17000.0);
        check("recorder rows read", rows, 1200, 0); check("damaged frames", badrow, 0, 0);
        check("speed before the load (rad/s)", $signed(tr[895][15:0]) / 32.0, w_ss(12.0), 1.0);
        dip = 880; while (dip < 1100 && $signed(tr[dip][15:0]) > $signed(tr[895][15:0]) - 20) dip++;
        check("load visible in row", dip, 902, 2);
        check("duty in the recorder (%)", $signed({tr[800][62], tr[800][62:48]}) / 100.0, 50.0, 0.5);
        picture("build/vga_fault.ppm");
        report = 12'h000; sw[0] = 0; sw[9:8] = 2'd1; #30.0e6; report = 12'h900; en = 1; duty = 0.35; dir = 1; #60.0e6;
        force dut.u_mouse.px = 10'd140; force dut.u_mouse.py = 10'd580; force dut.u_mouse.found = 1'b1;    // on "5 SUPPLY 14 V"
        @(posedge clk) force dut.u_mouse.left = 1'b1; @(posedge clk) force dut.u_mouse.left = 1'b0; #1.0e6;
        check("mouse click: supply (V)", volts, 14.0, 0.001);
        picture("build/vga_run.ppm");
        @(posedge clk) force dut.u_mouse.right = 1'b1; @(posedge clk) force dut.u_mouse.right = 1'b0; #1.0e6;
        check("right click: supply (V)", volts, 24.0, 0.001);
        check("longest message delay (us)", late / 1000.0, 6.2, 0.3);
        check("sensor messages lost", samples - msgs, 0, 1); check("sensor messages damaged", badmsg, 0, 0);
        check("illegal encoder edges", illegal, 0, 0);
        $display("tb_direct: %0d messages, %0d errors: %s", msgs, errors, errors ? "FAIL" : "PASS");
        $finish;
    end
endmodule
