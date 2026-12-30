// Two controllers with different clocks on one bus. Random frames in both directions at the same time, arbitration,
// optional random bus disturbances. Every frame must arrive exactly once and unchanged. The bus is written to a file
// (one sample per 100 ns), so that an independent decoder can judge it.
`timescale 1ns/1ps
module tb_can;
    reg ca = 0, cb = 0; always #5.000 ca = ~ca; real hb = 4.985; always #(hb) cb = ~cb;    // 0.3 % clock difference (+exact: 0.01 %)
    reg rst = 1; initial #500 rst = 0;
    wire ta, tb; reg flip = 0; wire line = ta & tb; wire bus = line ^ flip;
    reg [1:0] sa = 3, sb = 3; always @(posedge ca) sa <= {sa[0], bus}; always @(posedge cb) sb <= {sb[0], bus};
    typedef struct packed { logic ide, rtr; logic [28:0] id; logic [3:0] dlc; logic [63:0] data; } frame_t;
    frame_t fa, fb; reg qa = 0, qb = 0; wire da, db, va, vb, ea, eb; wire [2:0] eca, ecb; wire la, lb; wire [8:0] teca, tecb; wire [7:0] reca, recb;
    frame_t ra, rb; wire oa, ob, busya, busyb;
    can_core A (.clk(ca), .rst(rst), .rx(sa[1]), .tx(ta), .tx_req(qa), .tx_ide(fa.ide), .tx_rtr(fa.rtr), .tx_id(fa.id), .tx_dlc(fa.dlc), .tx_data(fa.data), .tx_done(da),
        .rx_valid(va), .rx_ide(ra.ide), .rx_rtr(ra.rtr), .rx_id(ra.id), .rx_dlc(ra.dlc), .rx_data(ra.data), .err(ea), .err_code(eca), .arb_lost(la), .tec(teca), .rec(reca), .passive(), .bus_off(oa), .sample_tick(), .busy(busya));
    can_core B (.clk(cb), .rst(rst), .rx(sb[1]), .tx(tb), .tx_req(qb), .tx_ide(fb.ide), .tx_rtr(fb.rtr), .tx_id(fb.id), .tx_dlc(fb.dlc), .tx_data(fb.data), .tx_done(db),
        .rx_valid(vb), .rx_ide(rb.ide), .rx_rtr(rb.rtr), .rx_id(rb.id), .rx_dlc(rb.dlc), .rx_data(rb.data), .err(eb), .err_code(ecb), .arb_lost(lb), .tec(tecb), .rec(recb), .passive(), .bus_off(ob), .sample_tick(), .busy(busyb));

    integer errors = 0, N = 300, seed = 1, nflip = 0, noise = 0, dup = 0, na = 0, nb = 0, nea = 0, neb = 0, lost = 0, gota = 0, gotb = 0, fd, ft, maxt = 0;
    integer codes [0:7]; string base;
    frame_t toB [$], toA [$]; frame_t lastA, lastB; bit hA = 0, hB = 0;
    function automatic frame_t rnd(input bit side);
        frame_t f; integer k; f.ide = $urandom % 3 == 0; f.rtr = $urandom % 8 == 0 && !$test$plusargs("nortr"); f.id = $urandom; f.dlc = $urandom % 9;
        case ($urandom % 6) 0: f.id = 0; 1: f.id = '1; 2: f.id = 29'h0F0F0F0F; default: ; endcase
        if (!f.ide) f.id[17:0] = 0;
        f.id[18] = side;                            // two nodes must never send the same identifier
        f.data = {$urandom, $urandom}; if ($urandom % 4 == 0) f.data = $urandom % 2 ? '1 : '0;
        for (k = 0; k < 8; k++) if (f.rtr || k >= f.dlc) f.data[63-8*k -: 8] = 0;
        return f;
    endfunction
    task judge(input string who, inout frame_t q [$], input frame_t got, inout frame_t prev, inout bit had);
        if (q.size() && q[0] == got) begin prev = q.pop_front(); had = 1; end
        else if (had && got == prev && noise > 0) dup++;                          // allowed by the standard: error in the last EOF bits
        else begin errors++; if (errors < 6) $display("%0t %s: unexpected frame %h (ide %b rtr %b dlc %0d data %h)", $time, who, got.id, got.ide, got.rtr, got.dlc, got.data); end
    endtask
    always @(posedge cb) if (vb) begin gotb++; judge("B", toB, rb, lastB, hB); end
    always @(posedge ca) if (va) begin gota++; judge("A", toA, ra, lastA, hA); end
    always @(posedge ca) begin if (ea) begin nea++; codes[eca]++; end if (la) lost++; if (teca > maxt) maxt = teca; end
    always @(posedge cb) begin if (eb) neb++; if (lb) lost++; end
    bit tr = 0;                                     // +trace: every sample of both controllers on stderr
    always @(posedge ca) if (tr) begin if (A.samp) $fwrite(32'h80000002, "A %0t f%0d n%0d b%b me%b cur%b same%0d\n", $time, A.f, A.n, A.b, A.me, A.cur, A.same); if (ea) $fwrite(32'h80000002, "A ERR %0d\n", eca); end
    always @(posedge cb) if (tr) begin if (B.samp) $fwrite(32'h80000002, "B %0t f%0d n%0d b%b me%b cur%b same%0d\n", $time, B.f, B.n, B.b, B.me, B.cur, B.same); if (eb) $fwrite(32'h80000002, "B ERR %0d\n", ecb); end
    // senders
    initial begin #1000; while (na < N) begin
        if ($urandom % 3 == 0) #($urandom % 400000); fa = rnd(0); toB.push_back(fa); @(posedge ca) qa <= 1; do @(posedge ca); while (!da); qa <= 0; na++; @(posedge ca); end end
    initial begin #1300; while (nb < N) begin
        if ($urandom % 3 == 0) #($urandom % 400000); fb = rnd(1); toA.push_back(fb); @(posedge cb) qb <= 1; do @(posedge cb); while (!db); qb <= 0; nb++; @(posedge cb); end end
    // log of sent frames for the outside judge (in bus order)
    task put(input frame_t f); $fwrite(ft, "%0d %0d %0h %0d %016h\n", f.ide, f.rtr, f.ide ? f.id : f.id[28:18], f.dlc, f.data); endtask
    always @(posedge ca) if (da) put(fa);
    always @(posedge cb) if (db) put(fb);
    initial forever begin #100; if (fd) $fwrite(fd, "%c", bus ? 8'h01 : 8'h00); end
    initial if ($value$plusargs("noise=%d", noise)) begin #100000; while (noise > 0) begin
        #($urandom % (noise * 1000)); flip = 1; nflip++; #(500 + $urandom % 2500); flip = 0; end end
    initial begin
        for (int k = 0; k < 8; k++) codes[k] = 0;
        if ($test$plusargs("exact")) hb = 4.9995;  tr = $test$plusargs("trace");
        void'($value$plusargs("n=%d", N)); void'($value$plusargs("s=%d", seed)); void'($urandom(seed)); fd = 0;
        if (!$value$plusargs("out=%s", base)) base = "build/can"; fd = $fopen({base, ".bin"}, "wb"); ft = $fopen({base, ".txt"}, "w");
        wait (na == N && nb == N); #300000;
        if (toA.size() || toB.size()) begin errors++; $display("frames missing: %0d %0d", toA.size(), toB.size()); end
        if (noise == 0 && (nea || neb)) begin errors++; $display("errors on a clean bus: A %0d B %0d", nea, neb); end
        $display("tb_can: %0d frames, %0d arbitrations lost, %0d disturbances, errors seen A %0d (stuff %0d form %0d ack %0d bit %0d crc %0d) B %0d, highest TEC %0d, %0d repeated, now TEC %0d/%0d REC %0d/%0d: %0d mistakes: %s",
            na + nb, lost, nflip, nea, codes[1], codes[2], codes[3], codes[4], codes[5], neb, maxt, dup, teca, tecb, reca, recb, errors, errors ? "FAIL" : "PASS");
        $fclose(fd); $fclose(ft); $finish;
    end
    initial begin #600.0e6; $display("tb_can: timeout, sent %0d and %0d, states A %0d B %0d TEC %0d %0d: FAIL", na, nb, A.f, B.f, teca, tecb); $finish; end
endmodule
