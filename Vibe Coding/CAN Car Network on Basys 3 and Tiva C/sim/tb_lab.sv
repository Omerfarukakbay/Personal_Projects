// Complete FPGA design with a second CAN controller in the place of the Tiva C (0.2 % slower clock) and a PC on the serial port.
`timescale 1ns/1ps
module tb_lab;
    reg clk = 0, ct = 0; always #5 clk = ~clk; always #5.01 ct = ~ct;
    reg btn = 1; reg [15:0] sw = 0; reg urx = 1; wire utx, bus, etx; wire [15:0] led;
    localparam DIV = 25;
    lab_top #(.DIV(DIV), .MS(20_000)) dut (.clk(clk), .btnC(btn), .sw(sw), .RsRx(urx), .RsTx(utx), .jc_tx(etx), .jc_bus(bus), .led(led), .seg(), .an(), .vga_r(), .vga_g(), .vga_b(), .vga_hs(), .vga_vs(), .ps2_clk(), .ps2_data());
    reg [1:0] se = 3; always @(posedge ct) se <= {se[0], bus};
    reg erst = 1, ereq = 0; wire edone, ev, eerr, eoff; wire [28:0] eid; wire [3:0] edlc; wire [63:0] edat; wire [8:0] etec; wire [2:0] ecode;
    can_core E (.clk(ct), .rst(erst), .rx(se[1]), .tx(etx), .tx_req(ereq), .tx_ide(1'b0), .tx_rtr(1'b0), .tx_id({11'h2A0, 18'd0}), .tx_dlc(4'd4), .tx_data(64'hDEADBEEF_00000000), .tx_done(edone),
        .rx_valid(ev), .rx_ide(), .rx_rtr(), .rx_id(eid), .rx_dlc(edlc), .rx_data(edat), .err(eerr), .err_code(ecode), .arb_lost(), .tec(etec), .rec(), .passive(), .bus_off(eoff), .sample_tick(), .busy(),
        .bit_start(), .field(), .pos(), .next_stuff(), .mine(), .now_id());
    // ---- PC: send and receive messages
    function automatic [15:0] crc(input [15:0] c, input [7:0] d); c ^= {d, 8'h0}; for (int k = 0; k < 8; k++) c = c[15] ? {c[14:0], 1'b0} ^ 16'h1021 : {c[14:0], 1'b0}; return c; endfunction
    task ub(input [7:0] b); urx = 0; #(DIV*10); for (int k = 0; k < 8; k++) begin urx = b[k]; #(DIV*10); end urx = 1; #(DIV*10); endtask
    task msg(input [7:0] t, input [15:0] s, input int l, input [127:0] p);
        automatic reg [15:0] c = 16'hFFFF; automatic reg [7:0] h [0:3] = '{t, l[7:0], s[7:0], s[15:8]};
        ub(8'hA5); for (int k = 0; k < 4; k++) begin ub(h[k]); c = crc(c, h[k]); end
        for (int k = 0; k < l; k++) begin ub(p[8*k +: 8]); c = crc(c, p[8*k +: 8]); end
        ub(c[7:0]); ub(c[15:8]);
    endtask
    task wr(input [7:0] a, input [31:0] v); msg(8'h11, 16'(a), 5, {88'd0, v, a}); endtask
    int crcv = 0; function automatic [7:0] crc8v(input [63:0] d); reg [7:0] c = 8'hFF; reg [63:0] x = {d[55:0], 8'hA0}; for (int k = 0; k < 8; k++) begin c ^= x[8*k +: 8]; for (int j = 0; j < 8; j++) c = c[7] ? {c[6:0], 1'b0} ^ 8'h1D : {c[6:0], 1'b0}; end return ~c; endfunction
    reg [7:0] rb [0:63]; int rn = 0, nmsg = 0, badcrc = 0, nack = 0; reg [7:0] b;
    int rx27 = 0, own = 0, errs = 0, hits = 0, engine = 0, brakes = 0, ecu = 0, lastseq = -1, gaps = 0; reg [159:0] st; int nst = 0; reg [15:0] recd [0:16383]; int nrec = 0; reg [63:0] lastdat; int lastf, lastn, lastcode, lastme;
    always begin
        @(negedge utx); #(DIV*15); for (int k = 0; k < 8; k++) begin b[k] = utx; if (k < 7) #(DIV*10); end #(DIV*8);
        if (rn > 0 || b == 8'hA5) begin rb[rn] = b; rn++; end
        if (rn >= 7 && rn == 7 + rb[2]) begin : done
            automatic reg [15:0] c = 16'hFFFF; automatic reg [159:0] p = 0;
            for (int k = 1; k < rn - 2; k++) c = crc(c, rb[k]);
            for (int k = 0; k < rb[2]; k++) p[8*k +: 8] = rb[5 + k];
            nmsg++; if (c != {rb[rn-1], rb[rn-2]}) badcrc++;
            else case (rb[1])
                8'h50: nack += p[0];
                8'h52: begin st = p; nst++; end
                8'h53: begin for (int k = 0; k < 8; k++) recd[{rb[4][2:0], rb[3], 3'(k)}] = p[16*k +: 16]; nrec++; end
                8'h51: begin
                    if (lastseq >= 0 && {rb[4], rb[3]} != 16'(lastseq + 1)) gaps++; lastseq = {rb[4], rb[3]};
                    case (p[39:32]) 0: begin case (p[79:48]) 32'h0C0: engine++; 32'h1A0: begin brakes++; if ({p[95:88], p[103:96]} != 16'd12345 || p[151:144] != crc8v(p[151:88])) crcv++; end 32'h2A0: begin ecu++; lastdat = p[151:88]; end endcase end
                        1: own++; 2: begin errs++; lastcode = p[87:80]; lastf = p[95:88]; lastn = p[103:96]; lastme = p[40]; end 3: hits++; endcase end
            endcase
            rn = 0;
        end
    end
    // ---- ECU side
    int e7 = 0, eany = 0, eerrs = 0; reg [63:0] e7d; always @(posedge ct) begin if (ev) begin eany++; if (eid[28:18] == 11'h7E0) begin e7++; e7d = edat; end end if (eerr) eerrs++; end
    int bad = 0; task chk(input string n, input bit ok); if (!ok) begin bad++; $display("  FAIL %s", n); end else $display("  ok   %s", n); endtask
    task ecusend(input int n); repeat (n) begin @(posedge ct) ereq <= 1; do @(posedge ct); while (!edone); ereq <= 0; repeat (3000) @(posedge ct); end endtask
    int a, b2, c2;
    initial begin
        #300 btn = 0; #200 erst = 0; #60000; wr(7, 0); wr(0, 0); wr(5, 0); #600000; hits = 0; eerrs = 0; e7 = 0; own = 0; nack = 0; errs = 0;
        msg(8'h10, 1, 14, {16'd0, 64'h8877665544332211, 8'd8, 32'h7E0, 8'h00}); #400000;
        chk("frame from the PC reaches the ECU", e7 == 1 && e7d == 64'h1122334455667788); chk("the PC is told that it was sent", own == 1 && nack == 1);
        msg(8'h10, 1, 14, {16'd0, 64'h8877665544332211, 8'd8, 32'h7E0, 8'h00}); #400000; chk("a repeated message is not sent twice", e7 == 1 && own == 1 && nack == 2);
        ecusend(3); #200000; chk("frames of the ECU reach the PC", ecu == 3 && lastdat == 64'h00000000EFBEADDE && $bits(dut.eo) == 152);
        for (int k = 0; k < 40; k++) msg(8'h10, 16'(100 + k), 14, {16'd0, 64'(k), 8'd8, 32'h7E0, 8'h00}); #9000000; chk("40 frames in a row, none lost", e7 == 41 && own == 41);
        wr(2, 3000); wr(3, 12345); wr(0, 2); #16100000; chk("vehicle messages, twice as many from the engine", engine >= 8 && engine <= 9 && brakes == 4 && eerrs == 0 && crcv == 0);
        wr(1, 1); #100000; a = engine; b2 = brakes; #2000000; chk("engine silent, brakes go on", engine == a && brakes > b2); wr(1, 0); wr(0, 0); #1000000;
        // CRC bit of the ECU's own frame inverted: exactly one error, frame repeated
        a = errs; b2 = ecu; wr(4, {8'd1, 11'h2A0, 1'b0, 7'd3, 5'd12}); ecusend(1); #500000;
        $display("  hits %0d errs +%0d ecu +%0d place %0d.%0d code %0d etec %0d eerrs %0d", hits, errs - a, ecu - b2, lastf, lastn, lastcode, etec, eerrs);
        chk("one inverted CRC bit: found once, frame repeated", hits == 1 && errs == a + 1 && ecu == b2 + 1 && lastf == 12 && lastn > 3 && lastn < 10 && ecode == 4); chk("counters: ECU 8 - 1 = 7", etec == 7);
        // every frame of the ECU destroyed: bus-off after 32 errors, others go on
        wr(4, {8'd255, 11'h2A0, 1'b0, 7'd5, 5'd11}); fork ecusend(1); join_none wait (eoff); c2 = etec; #1500000; $display("  hits %0d etec %0d eoff %b state %0d ecode %0d", hits, etec, eoff, E.f, ecode); chk("ECU switches itself off after 32 errors", eoff && hits == 33 && c2 == 263); wr(4, 0); a = $time / 1000; wait (!eoff); $display("  bus-off lasted %0d us", $time / 1000 - a + 1500); #600000; chk("and comes back after 128 x 11 bits", !eoff && etec == 0 && ecu == b2 + 2);
        // nobody acknowledges
        wr(0, 1); fork ecusend(1); join_none #4000000; chk("no acknowledge: ECU stays at 128, error passive", etec == 128); wr(0, 0); #600000; $display("  ecu +%0d etec %0d", ecu - b2, etec); chk("sent as soon as somebody listens", ecu >= b2 + 3 && etec == 127);
        wr(6, 0); wr(0, 2); #100000; msg(8'h12, 7, 0, 0); #200000; chk("status", nst == 1 && st[47:32] == 0 && st[71:56] == 0 && st[87:72] == 16'(hits));
        #50000000; msg(8'h12, 8, 0, 0); #200000; chk("recorder runs", nst == 2);
        msg(8'h13, 0, 3, {8'd16, 16'd0}); #2000000; a = 0; for (int k = 0; k < 127; k++) if (recd[k][15] == recd[k+1][15] && recd[k][14:0] != 15'h7FFF) a++; chk("recording read back", nrec >= 16 && a == 0);
        chk("no message damaged, no event missing", badcrc == 0 && gaps == 0);
        $display("tb_lab: %0d messages to the PC, %0d events, %s", nmsg, lastseq + 1, bad ? "FAIL" : "PASS"); $finish;
    end
    initial begin #400e6; $display("tb_lab: timeout FAIL"); $finish; end
endmodule
