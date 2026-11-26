// sync2.v - 2-flip-flop synchronizer for ONE asynchronous 1-bit signal
// (a button, a switch, or the UART RX pin). Same idea as rx_sync1/rx_sync2 in the UART top.v.
//
//   d_async --> [s1] --> [s2] --> q        (no logic between s1 and s2!)
//
// s1 samples a signal that can change at any moment, so s1 may go metastable (hover between
// 0 and 1) for a short time. s2 samples s1 one full clock later, which gives s1 almost a whole
// period to settle. Only q (= s2) may be used by the rest of the design.
// Cost: q follows d_async 1 to 2 clock cycles late.
module sync2 #(
    parameter INIT = 1'b0               // value after configuration; use 1 for a UART line (idles high)
)(
    input  wire clk,
    input  wire d_async,                // asynchronous input, straight from a pin
    output wire q                       // synchronized copy, safe to use in clk's domain
);
    // ASYNC_REG tells Vivado: these flops are a synchronizer. It places them right next to each
    // other (shortest wire = most settling time), does not merge or retime them, and simulates
    // them without x-propagation on timing violations.
    (* ASYNC_REG = "TRUE" *) reg s1 = INIT, s2 = INIT;

    always @(posedge clk) begin
        s1 <= d_async;                  // first flop: may go metastable
        s2 <= s1;                       // second flop: gets a full period for s1 to settle
    end

    assign q = s2;
endmodule
