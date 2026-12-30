"""Frame format shared by the FPGA, the Tiva C and the PC.

    A5 | type | len | seq_lo seq_hi | payload (len bytes) | crc_lo crc_hi

CRC-16/CCITT-FALSE over type..payload. Multi-byte fields are little-endian.
"""
import struct

SYNC = 0xA5
# FPGA
STEP, WRITE = 0x01, 0x02
SENSE, ACK, TRUTH, NAK = 0x81, 0x82, 0x84, 0x8F
# Tiva
PARAM, GET, PARAM_ACK, TELEM, TIVA_NAK = 0x12, 0x13, 0x92, 0x93, 0x9F
MAX_LEN = 16


def crc16(data, crc=0xFFFF):
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def frame(ftype, seq, payload=b""):
    body = bytes([ftype, len(payload), seq & 0xFF, (seq >> 8) & 0xFF]) + payload
    return bytes([SYNC]) + body + struct.pack("<H", crc16(body))


class Parser:
    """Incremental parser. feed() returns [(type, seq, payload, raw_frame)]."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            i = self.buf.find(SYNC)
            if i < 0:
                self.buf.clear()
                return out
            del self.buf[:i]
            if len(self.buf) < 7:
                return out
            n = self.buf[2]
            if n > MAX_LEN:
                del self.buf[0]
                continue
            if len(self.buf) < 7 + n:
                return out
            raw = bytes(self.buf[:7 + n])
            if crc16(raw[1:-2]) == struct.unpack("<H", raw[-2:])[0]:
                out.append((raw[1], raw[3] | raw[4] << 8, raw[5:5 + n], raw))
                del self.buf[:7 + n]
            else:
                self.crc_errors += 1
                del self.buf[0]


def pack_step(duty, enable):
    return struct.pack("<hB", duty, 1 if enable else 0)


def unpack_sense(p):
    """-> pos (u16 counts), iadc (s16), vbus (u16 mV), status (u8)"""
    return struct.unpack("<HhHB", p)


def unpack_truth(p):
    """-> i25, w25 (s32), theta (s32: 16 integer + 16 fractional count bits)"""
    return struct.unpack("<iii", p)


def unpack_telem(p):
    """-> state, faults (u8), cycles (u16), speed, current reference, speed reference (float32)"""
    return struct.unpack("<BBHfff", p)


# recorder and status of the direct link
READ, TRACE, FSTAT = 0x03, 0x85, 0x86          # FPGA
STATS, STATS_R = 0x14, 0x94                    # Tiva


def unpack_fstat(p):
    """-> dict: mode flags, switches, samples taken, reaction time (0.1 ms), recorded periods, report from the Tiva"""
    fl, sw, n, react, cnt, st = struct.unpack("<BBIHHH", p)
    return dict(wired=fl & 1, bridge=fl >> 1 & 1, tiva_up=fl >> 2 & 1, mouse=fl >> 3 & 1, switches=sw, samples=n, react=react,
                recorded=cnt, fresh=st >> 12 & 1, state=st >> 10 & 3, mode=st >> 8 & 3, faults=st & 255)


def unpack_stats(p):
    return dict(zip(("periods", "bad", "max_cycles", "pos", "iadc", "vbus"), struct.unpack("<IIHHhH", p)))
