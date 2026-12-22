// Wired mode: plays the role of the microcontroller on Pmod JA. Drives PWM/DIR/EN, reads the
// current over SPI, counts the encoder edges, and compares with steady-state motor theory.
`timescale 1ns/1ps
module tb_wired;
    reg clk = 0; always #5 clk = ~clk;
    reg pwm = 0, dir = 0, en = 0, sck = 0, cs_n = 1; wire a, b, miso;
    hil_top dut (.clk(clk), .btnC(1'b0), .sw(16'h8000), .RsRx(1'b1), .RsTx(),
        .ja_pwm(pwm), .ja_dir(dir), .ja_en(en), .ja_sck(sck), .ja_cs_n(cs_n),
        .ja_enc_a(a), .ja_enc_b(b), .ja_miso(miso), .led(), .seg(), .an());

    real duty = 0.0; integer errors = 0;
    // 20 kHz PWM from an unrelated clock: offset phase, 12.5 ns resolution like an 80 MHz timer
    // mid fires in the middle of the high pulse, where the ripple crosses its average
    event mid;
    initial begin #3.3; forever begin
        if (duty > 0) begin pwm = 1; #(25000.0*duty); -> mid; #(25000.0*duty); end
        pwm = 0; #(50000.0*(1.0-duty)); end end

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

    task spi_read(output real amps);
        reg signed [15:0] w;
        cs_n = 0;                                   // SSI timing: SCK rises half a bit after CS
        for (int k = 15; k >= 0; k--) begin #100 sck = 1; w[k] = miso; #100 sck = 0; end
        #100 cs_n = 1; amps = w * 32.0 / 2048.0;
    endtask

    task run(input real dty, input reg d, input integer ms, output real speed, output real amps);
        integer c0; real s, x;
        duty = dty; dir = d;
        #(ms * 1.0e6 - 10.0e6);
        @(mid); c0 = cnt; s = 0;
        for (int k = 0; k < 100; k++) begin
            @(mid); spi_read(x); s += x;            // synchronous sampling, every second pulse
            @(mid);
        end
        speed = (cnt - c0) * 6.283185307 / 4096.0 / 0.010; amps = s / 100.0;
    endtask

    task check(input string what, input real got, want, tol);
        if (got > want + tol || got < want - tol) errors++;
        $display("  %-28s %9.3f   expected %9.3f +-%.3f  %s", what, got, want, tol,
                 (got > want + tol || got < want - tol) ? "FAIL" : "ok");
    endtask

    // steady state: V = R i + K w,  K i = B w + Tc
    function automatic real w_ss(input real v); w_ss = (v - 0.1) / (0.05 + 1.0e-6/0.05); endfunction
    function automatic real i_ss(input real w); i_ss = 0.1 + 1.0e-6*w/0.05; endfunction
    real w, i;
    initial begin
        #2000 en = 1;
        run(0.50, 0, 70, w, i);
        check("speed at +50 % (rad/s)", w,  w_ss(12.0), 1.0); check("current (A)", i, i_ss(w), 0.05);
        run(0.25, 1, 80, w, i);
        check("speed at -25 % (rad/s)", w, -w_ss(6.0), 1.0);  check("current (A)", i, -i_ss(-w), 0.05);
        en = 0; #20.0e6; spi_read(i);
        check("current with bridge off (A)", i, 0.0, 0.001);
        check("illegal encoder edges", illegal, 0, 0);
        $display("tb_wired: %0d errors: %s", errors, errors ? "FAIL" : "PASS");
        $finish;
    end
endmodule
