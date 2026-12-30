// Replays a UART conversation and compares every reply byte with the Python model.
`timescale 1ns/1ps
module tb_lockstep;
    localparam DIV = 10;                            // fast UART keeps the simulation short
    tri1 pc, pd;
    reg clk = 0; always #5 clk = ~clk;
    reg rx_line = 1; wire tx_line; wire [15:0] led; wire [6:0] seg; wire [3:0] an;
    hil_top #(.DIV(DIV), .GAP(20000)) dut (.clk(clk), .btnC(1'b0), .sw(16'h00FF), .RsRx(rx_line), .RsTx(tx_line),
        .jc_pwm(1'b0), .jc_dir(1'b0), .jc_en(1'b0), .jc_sample(1'b0), .jc_reset_n(1'b1), .jc_enc_a(), .jc_enc_b(), .jc_data(),
        .vga_r(), .vga_g(), .vga_b(), .vga_hs(), .vga_vs(), .ps2_clk(pc), .ps2_data(pd), .led(led), .seg(seg), .an(an));

    integer fs, fe, r, got = 0, errors = 0, idle; reg [7:0] op; integer arg, want; integer b;
    string sfile, efile;

    // receiver and checker
    reg [7:0] d;
    initial begin
        if (!$value$plusargs("expect=%s", efile)) $fatal(1, "no expect file");
        fe = $fopen(efile, "r");
        forever begin
            @(negedge tx_line);
            repeat (DIV + DIV/2) @(posedge clk);
            for (int k = 0; k < 8; k++) begin d[k] = tx_line; repeat (DIV) @(posedge clk); end
            if (!tx_line) begin errors++; $display("framing error at byte %0d", got); end
            r = $fscanf(fe, "%h", want);
            if (r != 1) begin errors++; $display("unexpected extra byte %02x", d); end
            else if (want != int'(d)) begin
                errors++;
                if (errors < 10) $display("%0t byte %0d: got %02x, want %02x", $time, got, d, want);
            end
            got++;
        end
    end

    initial begin
        if (!$value$plusargs("stim=%s", sfile)) $fatal(1, "no stim file");
        fs = $fopen(sfile, "r");
        repeat (50) @(posedge clk);
        while ($fscanf(fs, " %c %h", op, arg) == 2) case (op)
            "S": begin
                rx_line <= 0; repeat (DIV) @(posedge clk);
                for (int k = 0; k < 8; k++) begin rx_line <= arg[k]; repeat (DIV) @(posedge clk); end
                rx_line <= 1; repeat (DIV) @(posedge clk);
            end
            "W": begin b = dec(arg); repeat (b) @(posedge clk); end
            "R": begin
                b = dec(arg); idle = 0;
                while (got < b && idle < 100000) begin @(posedge clk); idle++; end
                if (got < b) begin $display("timeout: %0d of %0d bytes", got, b); errors++; finish_up(); end
            end
            default: $fatal(1, "bad stimulus");
        endcase
        repeat (3000) @(posedge clk);
        if ($fscanf(fe, "%h", want) == 1) begin errors++; $display("missing reply bytes"); end
        finish_up();
    end
    // R and W arguments are decimal digits that were read as hex
    function automatic integer dec(input integer h);
        dec = 0; for (int k = 7; k >= 0; k--) dec = dec * 10 + ((h >> (4*k)) & 15);
    endfunction
    task finish_up;
        $display("tb_lockstep: %0d bytes checked, %0d errors: %s", got, errors, errors ? "FAIL" : "PASS");
        $finish;
    endtask
endmodule
