// Complete FPGA design, a second CAN controller for the ECU software and a PS/2 mouse. Used by sim/screen.cpp.
module screen_top (
    input wire clk, rst, erst,
    input wire e_req, input wire [10:0] e_id, input wire [3:0] e_dlc, input wire [63:0] e_data, output wire e_done,
    output wire e_val, e_off, output wire [28:0] e_rid, output wire [3:0] e_rdlc, output wire [63:0] e_rdata,
    input wire mc, md, output wire pc, pd,
    output wire [3:0] r, g, b, output wire hs, vs
);
    wire bus, etx;  reg [1:0] s;  always @(posedge clk) s <= {s[0], bus};
    wire hc, hd;  assign pc = !(mc | hc), pd = !(md | hd);
    wire kc, kd;  assign kc = mc ? 1'b0 : 1'bz, kd = md ? 1'b0 : 1'bz;  pullup (kc);  pullup (kd);
    lab_top #(.MOUSE(23'd20_000)) dut (.clk(clk), .btnC(rst), .sw(16'd0), .RsRx(1'b1), .RsTx(), .jc_tx(etx), .jc_bus(bus), .led(), .seg(), .an(), .vga_r(r), .vga_g(g), .vga_b(b), .vga_hs(hs), .vga_vs(vs), .ps2_clk(kc), .ps2_data(kd));
    assign hc = dut.m_cl, hd = dut.m_dl;
    can_core E (.clk(clk), .rst(erst), .rx(s[1]), .tx(etx), .tx_req(e_req), .tx_ide(1'b0), .tx_rtr(1'b0), .tx_id({e_id, 18'd0}), .tx_dlc(e_dlc), .tx_data(e_data), .tx_done(e_done),
        .rx_valid(e_val), .rx_ide(), .rx_rtr(), .rx_id(e_rid), .rx_dlc(e_rdlc), .rx_data(e_rdata), .err(), .err_code(), .arb_lost(), .tec(), .rec(), .passive(), .bus_off(e_off), .sample_tick(), .busy(),
        .bit_start(), .field(), .pos(), .next_stuff(), .mine(), .now_id());
endmodule
