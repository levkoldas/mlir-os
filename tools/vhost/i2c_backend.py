#!/usr/bin/env python3
"""vhost-user virtio-i2c adapter (virtio 1.2 §5.19) with an AT24C02 EEPROM.

Usage: i2c_backend.py SOCKET EEPROM_FILE

Serves QEMU's `vhost-user-i2c-pci` (one request queue of 4 entries, no
configuration space).  Offers VIRTIO_I2C_F_ZERO_LENGTH_REQUEST (bit 0); per
§5.19.6 a driver that did not accept it is refused: every request fails
with VIRTIO_I2C_MSG_ERR.

Requests (§5.19.6): device-readable struct virtio_i2c_out_hdr {le16 addr,
le16 padding, le32 flags} (+ the write buffer), device-writable (read
buffer +) struct virtio_i2c_in_hdr {u8 status}.  Flags: FAIL_NEXT bit 0,
M_RD bit 1, the rest reserved (a request with reserved bits fails).  addr
holds a 7-bit target address in bits 7..1; the 10-bit form (bits 7..3 =
11110) addresses no target on this bus.

Bus model (NXP UM10204 §3.1): requests are executed in ring order as I2C
messages of one transaction; a message with FAIL_NEXT set is followed by a
repeated START, one without it by a STOP.  A message is START/Sr, the
address byte (7-bit address, R/W), then its data bytes; a target that does
not acknowledge its address (absent, or busy) fails the message
(VIRTIO_I2C_MSG_ERR), and every later message of the same FAIL_NEXT group
is failed without being executed (§5.19.6 "a device needs to fail them
instead of attempting to execute them"); the transaction then ends with a
STOP.  A zero-length message is the address byte alone (SMBus Quick: an
acknowledge probe).  The group may arrive over several notifications: the
transaction stays open until its last message.

Target 0x50 is an AT24C02 (Microchip AT24C02C datasheet, 2 Kbit = 256 x 8,
8-byte pages): the first byte of a write message sets the 8-bit word
address; further bytes are latched into the page buffer at the address,
rolling over within the 8-byte page; the STOP that ends the transaction
starts the self-timed write cycle (tWR = 5 ms), during which the device
does not acknowledge its address (acknowledge polling), and the latched
bytes reach the array.  A repeated START after write data aborts the write
(only the word address is kept).  Reads return bytes from the word address
counter, which increments after every byte and rolls over from 0xFF to
0x00 (sequential read); the counter keeps the last address accessed + 1.
A write-then-read with repeated START is the datasheet's random read.  The
array starts erased (0xFF) and is saved to EEPROM_FILE after every write
cycle.

Costs: each request is O(header + data); the EEPROM image write is O(256)
per write cycle.  On disconnect the back-end prints its counters and
"i2c_backend: ok" when no protocol error occurred.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vhost_user as vu

F_ZERO_LENGTH_REQUEST = 0
FLAG_FAIL_NEXT = 1
FLAG_M_RD = 2
MSG_OK = 0
MSG_ERR = 1


def log(msg):
    print(f"i2c_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too


class At24c02:
    """AT24C02 behind one 7-bit address."""

    SIZE = 256
    PAGE = 8
    T_WR = 0.005

    def __init__(self, path):
        self.path = path
        self.mem = bytearray(b"\xff" * self.SIZE)
        self.ptr = 0
        self.busy_until = 0.0
        self.latched = {}      # word address -> byte, until the STOP
        self.cycles = 0
        self.busy_nacks = 0
        self.save()

    def save(self):
        with open(self.path, "wb") as f:
            f.write(self.mem)

    def busy(self):
        return time.monotonic() < self.busy_until

    def address(self):
        """Address byte: acknowledged unless a write cycle runs."""
        if self.busy():
            self.busy_nacks += 1
            return False
        return True

    def write(self, data):
        if not data:
            return
        self.ptr = data[0]
        self.latched = {}
        page = self.ptr & ~(self.PAGE - 1)
        last = self.ptr
        for i, b in enumerate(data[1:]):
            last = page | ((self.ptr + i) & (self.PAGE - 1))
            self.latched[last] = b
        if self.latched:
            self.ptr = page | ((last + 1) & (self.PAGE - 1))

    def read(self, n):
        out = bytearray(n)
        for i in range(n):
            out[i] = self.mem[self.ptr]
            self.ptr = (self.ptr + 1) % self.SIZE
        return bytes(out)

    def restart(self):
        """Repeated START: latched write data is discarded."""
        self.latched = {}

    def stop(self):
        if self.latched:
            for a, b in self.latched.items():
                self.mem[a] = b
            self.latched = {}
            self.busy_until = time.monotonic() + self.T_WR
            self.cycles += 1
            self.save()


class I2cAdapter(vu.Device):
    features = 1 << F_ZERO_LENGTH_REQUEST
    num_queues = 1

    def __init__(self, eeprom_path):
        self.targets = {0x50: At24c02(eeprom_path)}
        self.reset_bus()
        self.requests = 0
        self.failed = 0
        self.skipped = 0
        self.nacked = {}
        self.refused = 0
        self.protocol_errors = 0

    def reset_bus(self):
        self.touched = set()     # targets addressed since the last STOP
        self.group_failed = False

    def reset(self):
        for t in self.targets.values():
            t.restart()
        self.reset_bus()

    def end_transaction(self):
        for t in self.touched:
            t.stop()
        self.reset_bus()

    def message(self, chain):
        """Executes one request; returns (status, bytes written)."""
        hdr = chain.read()
        wlen = chain.write_len
        if len(hdr) < 8 or wlen < 1:
            raise vu.ProtocolError(f"i2c request: {len(hdr)} readable, {wlen} writable bytes")
        addr = int.from_bytes(hdr[0:2], "little")
        flags = int.from_bytes(hdr[4:8], "little")
        wdata = hdr[8:]
        rlen = wlen - 1
        last = not flags & FLAG_FAIL_NEXT
        self.requests += 1
        if not self.backend.has_feature(F_ZERO_LENGTH_REQUEST):
            self.refused += 1
            ok = False
        elif self.group_failed:
            self.skipped += 1
            ok = False
        else:
            ok = self.execute(addr, flags, wdata, rlen, chain)
            if not ok:
                self.failed += 1
                self.group_failed = True
        if last:
            self.end_transaction()
        return (MSG_OK if ok else MSG_ERR), wlen

    def execute(self, addr, flags, wdata, rlen, chain):
        reading = bool(flags & FLAG_M_RD)
        ten_bit = (addr & 0xF8) == 0xF0
        if flags & ~(FLAG_FAIL_NEXT | FLAG_M_RD) or addr & 1 or (addr > 0xFF and not ten_bit):
            return False
        if (reading and wdata) or (not reading and rlen):
            return False
        # START, or a repeated START inside the transaction: every target
        # addressed so far sees it (latched AT24 write data is dropped).
        for t in self.touched:
            t.restart()
        seven = addr >> 1
        target = None if ten_bit else self.targets.get(seven)
        if target is None or not target.address():
            name = (f"10-bit:{(addr >> 1 & 3) << 8 | addr >> 8:#05x}" if ten_bit
                    else f"{seven:#04x}")
            self.nacked[name] = self.nacked.get(name, 0) + 1
            # Not acknowledged: the controller ends the transfer with STOP.
            for t in self.touched:
                t.stop()
            self.touched = set()
            return False
        self.touched.add(target)
        if reading:
            if rlen:
                chain.write(target.read(rlen))
        else:
            target.write(wdata)
        return True

    def kick(self, q):
        done = []
        while True:
            chain = q.pop()
            if chain is None:
                break
            status, n = self.message(chain)
            chain.write(bytes([status]), chain.write_len - 1)
            done.append((chain, n))
        if done:
            old = q.used_idx
            q.push_many(done)
            q.notify(old)

    def summary(self):
        eeprom = self.targets[0x50]
        nacks = " ".join(f"{a}x{n}" for a, n in sorted(self.nacked.items())) or "none"
        log(f"requests {self.requests} failed {self.failed} skipped {self.skipped} "
            f"refused {self.refused}")
        log(f"nacked {nacks}")
        log(f"at24 write_cycles {eeprom.cycles} busy_nacks {eeprom.busy_nacks}")


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: i2c_backend.py SOCKET EEPROM_FILE")
    dev = I2cAdapter(sys.argv[2])
    try:
        vu.serve(dev, sys.argv[1])
    except vu.ProtocolError as e:
        dev.protocol_errors += 1
        log(f"protocol error: {e}")
    dev.summary()
    if dev.protocol_errors == 0 and dev.requests:
        log("ok")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
