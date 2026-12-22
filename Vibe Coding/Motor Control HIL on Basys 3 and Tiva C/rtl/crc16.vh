// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF), one byte per call.
function [15:0] crc16_byte;
    input [15:0] crc;
    input [7:0]  d;
    integer k;
    reg [15:0] c;
    begin
        c = crc ^ {d, 8'h00};
        for (k = 0; k < 8; k = k + 1)
            c = c[15] ? ({c[14:0], 1'b0} ^ 16'h1021) : {c[14:0], 1'b0};
        crc16_byte = c;
    end
endfunction
