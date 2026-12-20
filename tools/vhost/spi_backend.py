#!/usr/bin/env python3
"""vhost-user virtio-spi controller with a loopback and a SPI NOR flash.

Usage: spi_backend.py SOCKET FLASH_FILE

Serves QEMU's `vhost-user-spi-pci` (device id 45, one request queue of 4
entries, no feature bits).  Layouts are those of the virtio SPI controller
device (virtio specification after 1.2, "SPI Controller Device") and Linux
include/uapi/linux/virtio_spi.h.

Configuration (struct virtio_spi_config, 32 bytes): cs_max_number 2,
cs_change_supported 1, tx/rx_nbits_supported 0 (single-wire only),
bits_per_word_mask 0x8080 (8- and 16-bit words), mode_func_supported
CPHA_0 | CPHA_1 | CPOL_0 | CPOL_1 | LSB_FIRST | LOOPBACK (no CS_HIGH),
max_freq_hz 50 MHz (the W25Q80DV's limit for READ 0x03), and no word or
chip-select delays (maxima 0: unsupported).

Requests: struct spi_transfer_head (32 bytes) + tx_buf device-readable,
rx_buf + struct spi_transfer_result device-writable.  The head is checked
against the configuration and VIRTIO_SPI_PARAM_ERR returned when a field
asks for something the configuration does not offer: chip select >=
cs_max_number, bits_per_word 0, above 32 or not in the mask, a length that
is not a whole number of words, cs_change other than 0/1, an n-bit mode
other than 0/1 (no DUAL/QUAD/OCTAL support), reserved bytes, unknown mode
bits or mode bits without their mode_func_supported bit (CS_HIGH here), a
frequency above max_freq_hz, any non-zero delay, or tx and rx buffers of
different lengths (full duplex).  A rejected transfer does not touch the
bus.

Bus: words are shifted as bits_per_word bits each (buffers hold words in
little-endian bytes of ceil(bits_per_word / 8)), MSB first unless
LSB_FIRST; the targets see the bit stream in 8-bit bytes in wire order.
Without tx_buf the controller shifts out zeros.  LOOP mode routes MOSI back
into the controller's receive shift register (rx = tx); the selected target
still sees the transfer.  Requests available at one notification form one
SPI message (as vhost-device-spi submits them as one SPI_IOC_MESSAGE):
chip select is asserted at the first transfer, deasserted and asserted
again between transfers whose first has cs_change 1, and deasserted after
the last transfer unless that one has cs_change 1 (Linux spi_transfer
semantics: chip select then stays asserted into the next message; a
transfer on another chip select deselects it first).  CPOL/CPHA are
electrical: the byte-level targets are indifferent to them.

Chip select 0: MISO wired to MOSI (rx = tx on the wire).

Chip select 1: Winbond W25Q80DV (8 Mbit SPI NOR, datasheet rev. M) with
256-byte pages and 4 KiB sectors, erased state 0xFF.  Instructions (first
byte after chip select, MSB first):
  0x9F Read JEDEC ID   EF 40 14 after the opcode
  0x05 Read Status Register-1   BUSY (bit 0), WEL (bit 1), continuously
  0x06 Write Enable / 0x04 Write Disable   executed when chip select is
       deasserted after exactly the opcode
  0x03 Read Data       24-bit address, then data; the address wraps at the
       end of the array
  0x02 Page Program    24-bit address and 1..256 data bytes; the address
       wraps within the 256-byte page (later bytes overwrite earlier ones);
       executed at chip-select deassertion when WEL is set: bits only go
       from 1 to 0 (new = old AND data), tPP 0.7 ms
  0x20 Sector Erase    24-bit address, executed at deassertion after exactly
       4 bytes when WEL is set: 4 KiB to 0xFF, tSE 45 ms
While BUSY every instruction except 0x05 is ignored; program and erase
clear WEL when they complete (WEL reads 1 while BUSY).  MISO is high
impedance (read as 0xFF, pulled up) during opcode and address bytes and
for ignored or unknown instructions.  The array is saved to FLASH_FILE on
disconnect.

Costs: O(bits) per transfer (the bit stream is built explicitly); program
and erase are O(256) and O(4096).  On disconnect the back-end prints its
counters and "spi_backend: ok" when no protocol error occurred.
"""

import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vhost_user as vu

TRANS_OK = 0
PARAM_ERR = 1

MODE_CPHA = 1
MODE_CPOL = 2
MODE_CS_HIGH = 4
MODE_LSB_FIRST = 8
MODE_LOOP = 16

MF_CPHA_0 = 1
MF_CPHA_1 = 2
MF_CPOL_0 = 4
MF_CPOL_1 = 8
MF_CS_HIGH = 16
MF_LSB_FIRST = 32
MF_LOOPBACK = 64

CS_MAX = 2
CS_CHANGE_SUPPORTED = 1
NBITS_SUPPORTED = 0
BPW_MASK = (1 << 7) | (1 << 15)
MODE_FUNC = MF_CPHA_0 | MF_CPHA_1 | MF_CPOL_0 | MF_CPOL_1 | MF_LSB_FIRST | MF_LOOPBACK
MAX_FREQ = 50_000_000


def log(msg):
    print(f"spi_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too


class Loopback:
    """MISO wired to MOSI."""

    def __init__(self):
        self.bytes = 0

    def select(self):
        pass

    def byte(self, mosi):
        self.bytes += 1
        return mosi

    def deselect(self):
        pass


class W25q80:
    JEDEC = bytes([0xEF, 0x40, 0x14])
    SIZE = 1 << 20
    PAGE = 256
    SECTOR = 4096
    T_PP = 0.0007
    T_SE = 0.045
    RDSR, RDID, WREN, WRDI, READ, PP, SE = 0x05, 0x9F, 0x06, 0x04, 0x03, 0x02, 0x20

    def __init__(self):
        self.mem = bytearray(b"\xff" * self.SIZE)
        self.wel = False
        self.busy_until = 0.0
        self.cmd = None
        self.count = 0
        self.addr = 0
        self.prog = {}
        self.stats = {"rdid": 0, "rdsr": 0, "read": 0, "program": 0, "erase": 0,
                      "ignored": 0, "unexecuted": 0}

    def busy(self):
        return time.monotonic() < self.busy_until

    def status(self):
        if self.busy():
            return 0x03
        return 0x02 if self.wel else 0x00

    def select(self):
        self.cmd = None
        self.count = 0
        self.addr = 0
        self.prog = {}

    def byte(self, mosi):
        n = self.count
        self.count += 1
        if n == 0:
            if self.busy() and mosi != self.RDSR:
                self.stats["ignored"] += 1
                self.cmd = -1
            else:
                self.cmd = mosi
                if mosi == self.RDID:
                    self.stats["rdid"] += 1
                elif mosi == self.RDSR:
                    self.stats["rdsr"] += 1
                elif mosi == self.READ:
                    self.stats["read"] += 1
            return 0xFF
        c = self.cmd
        if c == self.RDSR:
            return self.status()
        if c == self.RDID:
            return self.JEDEC[n - 1] if n <= 3 else 0xFF
        if c in (self.READ, self.PP, self.SE):
            if n <= 3:
                self.addr = (self.addr << 8 | mosi) & (self.SIZE - 1)
                return 0xFF
            if c == self.READ:
                a = (self.addr + n - 4) % self.SIZE
                return self.mem[a]
            if c == self.PP:
                page = self.addr & ~(self.PAGE - 1)
                self.prog[page | ((self.addr + n - 4) & (self.PAGE - 1))] = mosi
        return 0xFF

    def deselect(self):
        c, n = self.cmd, self.count
        if c == self.WREN and n == 1:
            self.wel = True
        elif c == self.WRDI and n == 1:
            self.wel = False
        elif c == self.PP and n >= 5:
            if self.wel:
                for a, b in self.prog.items():
                    self.mem[a] &= b
                self.wel = False
                self.busy_until = time.monotonic() + self.T_PP
                self.stats["program"] += 1
            else:
                self.stats["unexecuted"] += 1
        elif c == self.SE and n == 4:
            if self.wel:
                base = self.addr & ~(self.SECTOR - 1)
                self.mem[base:base + self.SECTOR] = b"\xff" * self.SECTOR
                self.wel = False
                self.busy_until = time.monotonic() + self.T_SE
                self.stats["erase"] += 1
            else:
                self.stats["unexecuted"] += 1
        self.cmd = None


def to_bits(buf, bpw, lsb_first):
    width = (bpw + 7) // 8
    bits = []
    for i in range(0, len(buf), width):
        w = int.from_bytes(buf[i:i + width], "little") & ((1 << bpw) - 1)
        order = range(bpw) if lsb_first else range(bpw - 1, -1, -1)
        bits.extend(w >> k & 1 for k in order)
    return bits


def from_bits(bits, bpw, lsb_first):
    width = (bpw + 7) // 8
    out = bytearray()
    for i in range(0, len(bits), bpw):
        w = 0
        for j, b in enumerate(bits[i:i + bpw]):
            w |= b << (j if lsb_first else bpw - 1 - j)
        out += w.to_bytes(width, "little")
    return bytes(out)


class SpiController(vu.Device):
    num_queues = 1
    protocol_features = 1 << vu.PROTO_CONFIG

    def __init__(self):
        self.targets = [Loopback(), W25q80()]
        self.selected = None
        self.transfers = 0
        self.param_errors = 0
        self.protocol_errors = 0

    def config(self):
        return struct.pack("<BBBBIIIIIII", CS_MAX, CS_CHANGE_SUPPORTED, NBITS_SUPPORTED,
                           NBITS_SUPPORTED, BPW_MASK, MODE_FUNC, MAX_FREQ, 0, 0, 0, 0)

    def reset(self):
        self.deselect()

    def deselect(self):
        if self.selected is not None:
            self.targets[self.selected].deselect()
            self.selected = None

    def check(self, head, tx_len, rx_len):
        cs, bpw, cs_change, tx_nbits, rx_nbits = head[0:5]
        reserved = head[5:8]
        mode, freq, word_delay, setup, hold, inactive = struct.unpack_from("<6I", head, 8)
        if tx_len and rx_len and tx_len != rx_len:
            return False
        if cs >= CS_MAX:
            return False
        if bpw == 0 or bpw > 32 or not BPW_MASK >> (bpw - 1) & 1:
            return False
        if max(tx_len, rx_len) % ((bpw + 7) // 8):
            return False
        if cs_change > 1 or (cs_change and not CS_CHANGE_SUPPORTED):
            return False
        for nbits in (tx_nbits, rx_nbits):
            if nbits not in (0, 1, 2, 4, 8):
                return False
            if nbits > 1 and not NBITS_SUPPORTED >> (nbits.bit_length() - 2) & 1:
                return False
        if any(reserved) or mode & ~0x1F:
            return False
        need = MF_CPHA_1 if mode & MODE_CPHA else MF_CPHA_0
        need |= MF_CPOL_1 if mode & MODE_CPOL else MF_CPOL_0
        if mode & MODE_CS_HIGH:
            need |= MF_CS_HIGH
        if mode & MODE_LSB_FIRST:
            need |= MF_LSB_FIRST
        if mode & MODE_LOOP:
            need |= MF_LOOPBACK
        if need & ~MODE_FUNC:
            return False
        if MAX_FREQ and freq > MAX_FREQ:
            return False
        return not (word_delay or setup or hold or inactive)

    def transfer(self, chain, last):
        """Runs one request; returns the number of bytes written."""
        data = chain.read()
        wlen = chain.write_len
        if len(data) < 32 or wlen < 1:
            raise vu.ProtocolError(f"spi request: {len(data)} readable, {wlen} writable bytes")
        head, tx = data[:32], data[32:]
        rx_len = wlen - 1
        self.transfers += 1
        if not self.check(head, len(tx), rx_len):
            self.param_errors += 1
            chain.write(bytes([PARAM_ERR]), rx_len)
            return 1
        cs, bpw, cs_change = head[0], head[1], head[2]
        mode, = struct.unpack_from("<I", head, 8)
        lsb = bool(mode & MODE_LSB_FIRST)
        n = max(len(tx), rx_len)
        mosi = to_bits(tx if tx else bytes(n), bpw, lsb)
        if self.selected is not None and self.selected != cs:
            self.deselect()
        target = self.targets[cs]
        if self.selected is None:
            target.select()
            self.selected = cs
        miso = []
        for i in range(0, len(mosi), 8):
            b = 0
            for bit in mosi[i:i + 8]:
                b = b << 1 | bit
            r = target.byte(b)
            miso.extend(r >> k & 1 for k in range(7, -1, -1))
        if mode & MODE_LOOP:
            miso = mosi
        if rx_len:
            chain.write(from_bits(miso, bpw, lsb))
        if bool(cs_change) != last:
            self.deselect()
        chain.write(bytes([TRANS_OK]), rx_len)
        return wlen

    def kick(self, q):
        batch = []
        while True:
            chain = q.pop()
            if chain is None:
                break
            batch.append(chain)
        if not batch:
            return
        done = [(c, self.transfer(c, i == len(batch) - 1)) for i, c in enumerate(batch)]
        old = q.used_idx
        q.push_many(done)
        q.notify(old)


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: spi_backend.py SOCKET FLASH_FILE")
    dev = SpiController()
    try:
        vu.serve(dev, sys.argv[1])
    except vu.ProtocolError as e:
        dev.protocol_errors += 1
        log(f"protocol error: {e}")
    flash = dev.targets[1]
    with open(sys.argv[2], "wb") as f:
        f.write(flash.mem)
    log(f"transfers {dev.transfers} param_err {dev.param_errors}")
    log(f"loopback bytes {dev.targets[0].bytes}")
    log("w25q80 " + " ".join(f"{k} {v}" for k, v in flash.stats.items()))
    if dev.protocol_errors == 0 and dev.transfers:
        log("ok")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
