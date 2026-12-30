// Records 4096 control periods (0.41 s) for the PC and applies up to four register writes at exact times.
// After arm, time zero is the moment the bridge is switched on.
module trace (
    input  wire        clk, rst,
    input  wire        arm, clear,                  // clear empties the event list
    input  wire        en,                          // bridge enable
    input  wire        tick,                        // one per 100 us of motor time
    output reg         sync,                        // restarts the 100 us tick at time zero
    input  wire [63:0] din,
    input  wire        ev_push,
    input  wire [52:0] ev_in,                       // {register[4:0], time[15:0], value[31:0]}
    output reg         ev_fire,
    output wire [4:0]  ev_reg,
    output wire [31:0] ev_val,
    input  wire [11:0] raddr,
    output reg  [63:0] rdata,
    output reg  [12:0] count
);
    reg [63:0] mem [0:4095];
    reg [52:0] ev [0:3];
    reg [2:0]  wp, rp;
    reg        armed, run, en_d;
    wire [52:0] e = ev[rp[1:0]];
    assign ev_reg = e[52:48];
    assign ev_val = e[31:0];
    always @(posedge clk) rdata <= mem[raddr];
    always @(posedge clk) if (run && tick) mem[count[11:0]] <= din;
    always @(posedge clk) begin
        ev_fire <= 1'b0; sync <= 1'b0; en_d <= en;
        if (rst) begin wp <= 0; rp <= 0; armed <= 0; run <= 0; count <= 0; end
        else begin
            if (clear) begin wp <= 0; rp <= 0; end
            else if (ev_push && !wp[2]) begin ev[wp[1:0]] <= ev_in; wp <= wp + 1'b1; end
            if (arm) begin armed <= 1'b1; run <= 1'b0; count <= 0; rp <= 0; end
            else if (armed && en && !en_d) begin armed <= 1'b0; run <= 1'b1; sync <= 1'b1; end
            else if (run) begin
                if (tick) begin count <= count + 1'b1; if (&count[11:0]) run <= 1'b0; end
                if (rp != wp && !ev_fire && {3'd0, count} >= e[47:32]) ev_fire <= 1'b1;
            end
            if (ev_fire) rp <= rp + 1'b1;
        end
    end
endmodule
