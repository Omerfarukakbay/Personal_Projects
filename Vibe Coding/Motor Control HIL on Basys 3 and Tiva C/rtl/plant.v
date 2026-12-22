// DC motor solved in real time, one 1 us step per start pulse, on a single DSP48E1.
//
//   i += dt/L (V - R i - K w)         w += dt/J (K i - T_load - B w) -/+ friction
//   theta += dt w                     (semi-implicit Euler: w uses the new i, theta the new w)
//
// All eight products go through one pipelined 25x18 multiply-accumulate (latency 3).
// host/hil/plant.py is the bit-exact reference.
module plant (
    input  wire               clk, rst,
    input  wire               start,
    input  wire               enable,               // 0: bridge open, current is zero
    input  wire signed [7:0]  vcnt,                 // high clocks in the last 1 us, signed: -100..100
    input  wire signed [17:0] kv, kr, ke, kt, kb, kth,
    input  wire signed [24:0] iload, icoul,
    output wire signed [24:0] i25, w25,
    output reg  signed [55:0] th,
    output reg                done
);
    reg signed [47:0] i48, w48;
    assign i25 = i48[47:23];
    assign w25 = w48[47:23];

    // ---- one DSP48E1: A, B, M and P registers -------------------------------
    localparam HOLD = 2'd0, LOAD = 2'd1, ADD = 2'd2, SUB = 2'd3;
    reg signed [24:0] op_a;  reg signed [17:0] op_b;  reg [1:0] op;
    reg signed [24:0] a_r;   reg signed [17:0] b_r;
    reg signed [42:0] m_r;   reg signed [47:0] p;
    reg [1:0] op1, op2;
    always @(posedge clk) begin
        a_r <= op_a; b_r <= op_b; op1 <= rst ? HOLD : op;
        m_r <= a_r * b_r;         op2 <= rst ? HOLD : op1;
        case (op2)
            LOAD: p <= m_r;
            ADD:  p <= p + m_r;
            SUB:  p <= p - m_r;
            default: p <= p;
        endcase
    end

    function signed [47:0] sat;                     // clamp a 49-bit sum to 48 bits
        input signed [48:0] x;
        sat = (x[48] != x[47]) ? {x[48], {47{~x[48]}}} : x[47:0];
    endfunction

    // ---- schedule: an operand issued at count n is in p at count n+3 --------
    reg [4:0] c;
    reg       en_r;
    reg signed [47:0] d, f, w1, lo, hi;

    always @* begin
        op = HOLD; op_a = 25'sd0; op_b = 18'sd0;
        case (c)
            5'd1:  begin op = LOAD; op_a = {vcnt[7], vcnt, 16'd0}; op_b = kv; end
            5'd2:  begin op = SUB;  op_a = i25;   op_b = kr;  end
            5'd3:  begin op = SUB;  op_a = w25;   op_b = ke;  end
            5'd7:  begin op = LOAD; op_a = i25;   op_b = kt;  end
            5'd8:  begin op = SUB;  op_a = iload; op_b = kt;  end
            5'd9:  begin op = SUB;  op_a = w25;   op_b = kb;  end
            5'd10: begin op = LOAD; op_a = icoul; op_b = kt;  end
            5'd17: begin op = LOAD; op_a = w25;   op_b = kth; end
            default: ;
        endcase
    end

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            c <= 0; en_r <= 0; i48 <= 0; w48 <= 0; th <= 0;
            d <= 0; f <= 0; w1 <= 0; lo <= 0; hi <= 0;
        end else begin
            if (c == 0) begin if (start) begin c <= 1; en_r <= enable; end end
            else c <= c + 1'b1;
            case (c)
                5'd6:  i48 <= en_r ? sat({i48[47], i48} + {p[47], p}) : 48'sd0;
                5'd12: d   <= p >>> 5;
                5'd13: begin f <= p >>> 5; w1 <= sat({w48[47], w48} + {d[47], d}); end
                5'd14: begin lo <= w1 - f; hi <= w1 + f; end
                5'd15: w48 <= !lo[47] ? lo : (hi[47] ? hi : 48'sd0);
                5'd20: begin th <= th + {{8{p[47]}}, p}; done <= 1'b1; c <= 0; end
                default: ;
            endcase
        end
    end
endmodule
