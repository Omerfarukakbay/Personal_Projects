// CAN 2.0A/B controller (ISO 11898-1 classical frames), one transmit and one receive frame.
//
// Bit = 20 time quanta of BRP clocks: 1 sync, 14 before the sample point (75 %), 5 after it. SJW = 4.
// 100 MHz and BRP = 10 give 500 kbit/s. All protocol decisions fall at the sample point; the next bit
// to send is decided one clock later and leaves at the start of the next bit.
module can_core #(parameter BRP = 10) (
    input  wire        clk, rst,
    input  wire        rx,                          // bus, synchronised, 1 = recessive
    output reg         tx,
    // transmit: hold tx_req and the frame until tx_done
    input  wire        tx_req,
    input  wire        tx_ide, tx_rtr,
    input  wire [28:0] tx_id,                       // standard frames use [28:18]
    input  wire [3:0]  tx_dlc,
    input  wire [63:0] tx_data,                     // first byte in [63:56]
    output reg         tx_done,
    // receive: valid for one clock
    output reg         rx_valid,
    output reg         rx_ide, rx_rtr,
    output reg  [28:0] rx_id,
    output reg  [3:0]  rx_dlc,
    output reg  [63:0] rx_data,
    // status
    output reg         err,                         // one clock per detected error
    output reg  [2:0]  err_code,                    // 1 stuff 2 form 3 ack 4 bit 5 crc
    output reg         arb_lost,
    output reg  [8:0]  tec,
    output reg  [7:0]  rec,
    output wire        passive, bus_off,
    output wire        sample_tick, busy,
    // position inside the frame, for a bus monitor and for exact fault injection: valid from one sample point to the next
    output wire        bit_start,                   // the next bit begins now
    output wire [4:0]  field,                       // field and position of the next bit
    output wire [6:0]  pos,
    output wire        next_stuff, mine,
    output wire [28:0] now_id                       // identifier received so far (standard frames: [10:0])
);
    localparam TQ = 20, SP = 14, SJW = 4;
    localparam INTEG=0, IDLE=1, SOF=2, IDA=3, SRR=4, IDE=5, IDB=6, RTR=7, R1=8, R0=9, DLC=10, DATA=11, CRC=12, CDEL=13,
               ACK=14, ADEL=15, EOF=16, IFS=17, SUSP=18, EFLAG=19, EWAIT=20, EDEL=21, OFF=22;
    localparam STUFF=3'd1, FORM=3'd2, ACKE=3'd3, BITE=3'd4, CRCE=3'd5;

    reg [4:0] f;                                    // field the next bit belongs to
    reg [6:0] n;                                    // position inside the field

    assign busy = f != IDLE && f != INTEG && f != OFF;
    assign passive = tec > 9'd127 || rec > 8'd127;
    assign bus_off = f == OFF;

    // ================================================================= bit timing
    reg [$clog2(BRP)-1:0] pre;
    reg [4:0] t;
    reg       rxd, synced, samp, start, lastb;      // lastb: bus value at the last sample point
    reg       bs;                                   // bus value stored at the sample point; a start bit may arrive one clock later
    wire      tqe  = pre == BRP-1;
    wire      edge_rd = rxd && !rx;                 // recessive -> dominant
    wire      hard = f == IDLE || f == INTEG || f == SUSP || (f == IFS && n == 2) || (f == IFS && n == 1 && t > SP);
    assign sample_tick = samp;
    always @(posedge clk) begin
        rxd <= rx; samp <= 1'b0; start <= 1'b0;
        pre <= tqe ? 0 : pre + 1'b1;
        if (tqe) begin
            t <= (t == TQ-1) ? 5'd0 : t + 1'b1;
            if (t == TQ-1) start <= 1'b1;
            if (t == SP) begin samp <= 1'b1; bs <= rx; synced <= 1'b0; end
        end
        if (edge_rd && lastb && !synced) begin
            synced <= 1'b1;
            if (hard) begin pre <= 0; t <= 0; start <= t != 0; samp <= 1'b0; end   // an edge in the clock of the sample point cancels it
            else if (t != 0) begin
                if (t <= SP) begin                  // edge came late: make this bit longer, unless it is our own edge
                    if (tx) begin t <= (t <= SJW) ? 5'd0 : t - SJW; pre <= 0; samp <= 1'b0; end
                end else if (TQ - t <= SJW) begin t <= 0; pre <= 0; start <= 1'b1; end
                else t <= t + SJW;                  // edge came early: make it shorter
            end
        end
        if (rst) begin pre <= 0; t <= 0; synced <= 0; samp <= 0; start <= 0; rxd <= 1; bs <= 1; end
    end

    // ================================================================= protocol
    reg         me;                                 // this node transmits the current frame
    reg         txn;                                // next bit to send
    reg         cur;                                // bit that is on the wire from this node
    reg [2:0]   same;
    reg         last;
    reg [14:0]  crc;
    reg         crcbad, samp2, was_tx, eact, ovl, suspend, ackseen;
    reg [102:0] sh;                                 // frame still to be sent, next bit on top
    reg [63:0]  d;
    reg [28:0]  id;  reg ide, rtr;  reg [3:0] dlc;
    reg [3:0]   run;                                // recessive bits in a row
    reg [7:0]   dom;                                // dominant bits after an error flag
    reg [6:0]   offc;
    reg         efirst;
    wire        b = bs;
    wire        stuffing = (f >= IDA && f <= CRC) || f == CDEL;
    wire        isstuff  = stuffing && same == 3'd5;
    assign bit_start = start; assign field = f; assign pos = n; assign next_stuff = isstuff; assign mine = me; assign now_id = id;
    wire        arb = f >= IDA && f <= RTR;
    wire [14:0] crcn = {crc[13:0], 1'b0} ^ ((crc[14] ^ b) ? 15'h4599 : 15'h0);
    wire [3:0]  dlcn = {dlc[2:0], b};
    wire [6:0]  bits = dlcn[3] ? 7'd64 : {1'b0, dlcn[2:0], 3'd0};

    task error; input [2:0] code; begin             // the error flag starts with the next bit
        err <= 1'b1; err_code <= code; f <= EFLAG; n <= 0; eact <= !passive; ovl <= 1'b0; was_tx <= me; me <= 1'b0; efirst <= 1'b1; ackseen <= 1'b0;
        if (me) begin
            if (!(code == STUFF && arb && cur && !b) && !(code == ACKE && passive)) tec <= tec + 9'd8;
        end else if (rec < 8'd248) rec <= rec + 1'b1;
    end endtask
    task overload; begin f <= EFLAG; n <= 0; eact <= 1'b1; ovl <= 1'b1; was_tx <= 1'b0; efirst <= 1'b0; end endtask
    task sof; begin                                 // the bit just seen was a start of frame
        f <= IDA; n <= 0; last <= 1'b0; same <= 3'd1; crc <= 0; crcbad <= 1'b0; d <= 0; id <= 0; ide <= 0; rtr <= 0; dlc <= 0;
        me <= (tx_req && !suspend) || f == SOF; suspend <= 1'b0;
        sh <= tx_ide ? {tx_id[28:18], 2'b11, tx_id[17:0], tx_rtr, 2'b00, tx_dlc, tx_data, 1'b0}
                     : {tx_id[28:18], tx_rtr, 2'b00, tx_dlc, tx_data, 21'd0};
    end endtask

    always @(posedge clk) begin
        tx_done <= 1'b0; rx_valid <= 1'b0; err <= 1'b0; arb_lost <= 1'b0; samp2 <= samp;
        if (start) begin tx <= txn; cur <= txn; end
        if (samp) begin
            lastb <= b;
            run <= b ? (run == 4'd11 ? run : run + 1'b1) : 4'd0;
            if (isstuff) begin
                if (b == last) error(STUFF);
                else if (me && b != cur) error(BITE);
                else begin last <= b; same <= 3'd1; end
            end else begin
                if (stuffing) begin
                    last <= b; same <= (b == last) ? same + 1'b1 : 3'd1;
                    if (f != CRC && f != CDEL) begin crc <= crcn; sh <= sh << 1; end
                end
                case (f)
                    INTEG: if (run >= 4'd10 && b) f <= IDLE;
                    IDLE:  if (!b) sof; else if (tx_req) f <= SOF;
                    SOF:   if (!b) sof; else error(BITE);
                    IDA:   begin id <= {id[27:0], b}; n <= n + 1'b1; if (n == 10) begin f <= SRR; n <= 0; end end
                    SRR:   begin rtr <= b; f <= IDE; end
                    IDE:   begin ide <= b; f <= b ? IDB : R0; end
                    IDB:   begin id <= {id[27:0], b}; n <= n + 1'b1; if (n == 17) begin f <= RTR; n <= 0; end end
                    RTR:   begin rtr <= b; f <= R1; end
                    R1:    f <= R0;
                    R0:    f <= DLC;
                    DLC:   begin dlc <= dlcn; n <= n + 1'b1;
                               if (n == 3) begin n <= 0; f <= (rtr || dlcn == 0) ? CRC : DATA; end end
                    DATA:  begin d[7'd63 - n] <= b; n <= n + 1'b1;
                               if (n + 1'b1 == (dlc[3] ? 7'd64 : {1'b0, dlc[2:0], 3'd0})) begin n <= 0; f <= CRC; end end
                    CRC:   begin if (b != crc[14]) crcbad <= 1'b1; crc <= crc << 1; n <= n + 1'b1; if (n == 14) begin f <= CDEL; n <= 0; end end
                    CDEL:  if (!b) error(FORM); else f <= ACK;
                    ACK:   if (me && b) error(ACKE); else f <= ADEL;
                    ADEL:  if (!b) error(FORM); else if (crcbad && !me) error(CRCE); else begin f <= EOF; n <= 0; end
                    EOF:   begin
                               n <= n + 1'b1;
                               if (!b) begin if (n == 6 && !me) overload; else error(FORM); end
                               else if (n == 5 && !me) begin
                                   rx_valid <= 1'b1; rx_ide <= ide; rx_rtr <= rtr; rx_dlc <= dlc; rx_data <= d;
                                   rx_id <= ide ? id : {id[10:0], 18'd0};
                                   if (rec > 8'd127) rec <= 8'd120; else if (rec != 0) rec <= rec - 1'b1;
                               end else if (n == 6) begin
                                   if (me) begin tx_done <= 1'b1; if (tec != 0) tec <= tec - 1'b1; suspend <= passive; end
                                   me <= 1'b0; f <= IFS; n <= 0;
                               end
                           end
                    IFS:   if (!b) begin if (n == 2) sof; else overload; end
                           else begin n <= n + 1'b1; if (n == 2) begin n <= 0; f <= suspend ? SUSP : (tx_req ? SOF : IDLE); end end
                    SUSP:  if (!b) sof; else begin n <= n + 1'b1; if (n == 7) begin suspend <= 1'b0; f <= tx_req ? SOF : IDLE; end end
                    EFLAG: begin
                               n <= n + 1'b1;
                               if (!b) ackseen <= 1'b1;
                               // a passive flag ends after six equal bits, whoever sends them
                               if (!eact && n != 0 && b != lastb) n <= 1;
                               if (n == 5 && (eact || b == lastb)) begin f <= EWAIT; n <= 0; dom <= 0; end
                           end
                    EWAIT: if (b) begin f <= EDEL; n <= 1; efirst <= 1'b0; end
                           else begin
                               efirst <= 1'b0; dom <= (dom == 8'd15) ? 8'd8 : dom + 1'b1;
                               if (!ovl && efirst && !was_tx && rec < 8'd241) rec <= rec + 8'd8;       // we were first to see it
                               else if (dom == 8'd7 || dom == 8'd15) begin     // 8 dominant bits after either kind of flag, and every 8 more
                                   if (was_tx) tec <= tec + 9'd8; else if (rec < 8'd241) rec <= rec + 8'd8;
                               end
                           end
                    EDEL:  if (!b) begin if (n == 7) overload; else error(FORM); end
                           else begin n <= n + 1'b1; if (n == 7) begin f <= IFS; n <= 0; suspend <= passive && was_tx; end end
                    OFF:   if (run == 4'd10 && b) begin     // 128 times eleven recessive bits
                               run <= 0; offc <= offc + 1'b1; if (offc == 7'd127) begin tec <= 0; rec <= 0; f <= IDLE; end end
                    default: f <= INTEG;
                endcase
                if (me && stuffing && f != CDEL && b != cur) begin
                    if (arb && cur) begin me <= 1'b0; arb_lost <= 1'b1; end          // somebody has a lower identifier
                    else error(BITE);
                end
            end
        end
        if (tec > 9'd255 && f != OFF) begin f <= OFF; me <= 1'b0; offc <= 0; run <= 0; end
        // ---- next bit to send
        if (samp2) begin
            txn <= 1'b1;
            if (f == SOF) txn <= 1'b0;
            else if (f == EFLAG) txn <= !eact;
            else if (f == ACK) txn <= !( !me && !crcbad);
            else if (me && isstuff) txn <= !last;
            else if (me && f >= IDA && f <= DATA) txn <= sh[102];
            else if (me && f == CRC) txn <= crc[14];
        end
        if (rst) begin
            f <= INTEG; n <= 0; me <= 0; txn <= 1; cur <= 1; tx <= 1; same <= 0; last <= 1; crc <= 0; crcbad <= 0; samp2 <= 0; lastb <= 1;
            tec <= 0; rec <= 0; run <= 0; dom <= 0; offc <= 0; eact <= 1; ovl <= 0; was_tx <= 0; suspend <= 0; efirst <= 0; ackseen <= 0;
            rx_ide <= 0; rx_rtr <= 0; rx_id <= 0; rx_dlc <= 0; rx_data <= 0; err_code <= 0;
        end
    end
endmodule
