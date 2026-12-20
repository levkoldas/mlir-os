#!/usr/bin/env python3
"""vhost-user virtio-gpio controller (virtio 1.2 §5.18) with wired lines.

Usage: gpio_backend.py SOCKET

Serves QEMU's `vhost-user-gpio-pci` (device id 41, requestq 0 and eventq
1).  Offers VIRTIO_GPIO_F_IRQ (bit 0).  Configuration (§5.18.4): le16 ngpio
= 32, padding, le32 gpio_names_size; names (§5.18.6.1, zero-terminated,
unique, in line order): lines 0-7 "LOOP-OUT0".."LOOP-OUT7", 8-15
"LOOP-IN0".."LOOP-IN7", 16 "HOST-PULSE", 17-31 unnamed (a single zero
byte each).

Wiring: line k (0-7) and line k + 8 share a net with a pull-down; an
output drives its net with its output value (two outputs driving one net
with different values fight: the net reads low).  Line 16 is an
input-only line driven by the host: SET_DIRECTION OUT on it fails.  Lines
17-31 are not connected: an output reads back its own value, an input or
an unused line reads low.  GET_VALUE returns the level sensed on the net
for every direction.

Requests (§5.18.6, struct virtio_gpio_request {le16 type, le16 gpio, le32
value} + struct virtio_gpio_response {u8 status, u8 value}): GET_LINE_NAMES
(response of 1 + gpio_names_size bytes), GET_DIRECTION, SET_DIRECTION
(NONE discards all state of the line: output value, interrupt type,
latched edge, and returns a posted interrupt buffer INVALID), GET_VALUE,
SET_VALUE (kept while the line is not an output and used when it becomes
one), SET_IRQ_TYPE.  Status ERR for a line >= ngpio, an unknown type,
direction, value or trigger type, a response buffer of the wrong size,
SET_IRQ_TYPE without VIRTIO_GPIO_F_IRQ or on an output line, a change
between two enabled trigger types (the driver must disable first,
§5.18.6.1), and OUT on line 16.  Requests are answered in order.

Interrupts (§5.18.6.1, §5.18.6.2): SET_IRQ_TYPE enables the line's trigger
(EDGE_RISING 1, EDGE_FALLING 2, EDGE_BOTH 3, LEVEL_HIGH 4, LEVEL_LOW 8);
an eventq buffer pair {le16 gpio} + {u8 status} unmasks it.  An enabled
edge seen while masked is latched (one event) and reported when the line
is unmasked; a level is not latched and is reported whenever the line is
unmasked while the level is active.  Reporting returns the buffer with
status VALID, which masks the line again.  SET_IRQ_TYPE NONE drops the
latch and returns a posted buffer INVALID; a buffer posted for a line
whose interrupt is disabled, for a line >= ngpio, or while the line
already has one, is returned INVALID at once.  Buffers held when a ring is
restarted are dropped (they belong to the old ring).

Host pulse train: the first time line 16 is enabled and unmasked, the
back-end drives it with 8 pulses (high 10 ms) every 50 ms starting 50 ms
later, and counts the VALID returns for line 16.

Costs: a request is O(1) except GET_LINE_NAMES (O(names)); every level
change re-senses the 32 lines (O(ngpio)).  The back-end prints the
requests that change state as they happen and, on disconnect, the pulse
count, VALID returns on line 16 and "gpio_backend: ok" when no protocol
error occurred.
"""

import os
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vhost_user as vu

F_IRQ = 0
GET_LINE_NAMES, GET_DIRECTION, SET_DIRECTION, GET_VALUE, SET_VALUE, SET_IRQ_TYPE = range(1, 7)
STATUS_OK, STATUS_ERR = 0, 1
DIR_NONE, DIR_OUT, DIR_IN = 0, 1, 2
IRQ_NONE, IRQ_RISING, IRQ_FALLING, IRQ_BOTH, IRQ_HIGH, IRQ_LOW = 0, 1, 2, 3, 4, 8
IRQ_INVALID, IRQ_VALID = 0, 1

NGPIO = 32
PULSE_LINE = 16
PULSES = 8
PULSE_START = 0.050
PULSE_PERIOD = 0.050
PULSE_WIDTH = 0.010

DIR_NAMES = {DIR_NONE: "none", DIR_OUT: "out", DIR_IN: "in"}
IRQ_NAMES = {IRQ_NONE: "none", IRQ_RISING: "rising", IRQ_FALLING: "falling",
             IRQ_BOTH: "both", IRQ_HIGH: "high", IRQ_LOW: "low"}


def log(msg):
    print(f"gpio_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too


class Line:
    def __init__(self):
        self.direction = DIR_NONE
        self.out = 0
        self.irq = IRQ_NONE
        self.latched = False
        self.chain = None


class GpioDevice(vu.Device):
    features = 1 << F_IRQ
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = 2

    def __init__(self):
        names = [f"LOOP-OUT{i}" for i in range(8)] + [f"LOOP-IN{i}" for i in range(8)]
        names += ["HOST-PULSE"] + [""] * (NGPIO - 17)
        self.names = b"".join(n.encode("ascii") + b"\0" for n in names)
        self.lines = [Line() for _ in range(NGPIO)]
        self.level = [0] * NGPIO
        self.host = 0
        self.events = []          # (time, level) for line 16
        self.train = False
        self.pulses = 0
        self.pulse_valid = 0
        self.requests = 0
        self.errors = 0
        self.protocol_errors = 0

    def config(self):
        return struct.pack("<HHI", NGPIO, 0, len(self.names))

    @vu.serialized
    def reset(self):
        for ln in self.lines:
            ln.__init__()
        self.level = [0] * NGPIO

    @vu.serialized
    def started(self, q):
        # Buffers popped from a previous incarnation of the ring are gone.
        if q.index == 1:
            for ln in self.lines:
                ln.chain = None
        self.kick(q)

    # Wiring.

    def net(self, i):
        if i < 16:
            a, b = (i, i + 8) if i < 8 else (i - 8, i)
            drivers = [self.lines[k].out for k in (a, b) if self.lines[k].direction == DIR_OUT]
            if len(drivers) == 2 and drivers[0] != drivers[1]:
                return 0
            return drivers[0] if drivers else 0
        if i == PULSE_LINE:
            return self.host
        ln = self.lines[i]
        return ln.out if ln.direction == DIR_OUT else 0

    def sense(self):
        for i in range(NGPIO):
            new = self.net(i)
            old, self.level[i] = self.level[i], new
            ln = self.lines[i]
            if new != old and ln.irq in (IRQ_RISING, IRQ_FALLING, IRQ_BOTH):
                if ln.irq & (IRQ_RISING if new else IRQ_FALLING):
                    if ln.chain is not None:
                        self.report(i, IRQ_VALID)
                    else:
                        ln.latched = True
            self.level_check(i)

    def level_check(self, i):
        ln = self.lines[i]
        active = (ln.irq == IRQ_HIGH and self.level[i]) or (ln.irq == IRQ_LOW and not self.level[i])
        if active and ln.chain is not None:
            self.report(i, IRQ_VALID)

    def report(self, i, status):
        ln = self.lines[i]
        chain, ln.chain = ln.chain, None
        chain.write(bytes([status]))
        q = self.backend.queues[1]
        q.complete(chain, 1)
        log(f"irq {i} {'valid' if status == IRQ_VALID else 'invalid'}")
        if i == PULSE_LINE and status == IRQ_VALID:
            self.pulse_valid += 1

    def disable_irq(self, i):
        ln = self.lines[i]
        ln.irq = IRQ_NONE
        ln.latched = False
        if ln.chain is not None:
            self.report(i, IRQ_INVALID)

    # requestq.

    def request(self, rtype, g, value, chain, wlen):
        """Returns (status, value byte, bytes written)."""
        if rtype == GET_LINE_NAMES:
            if g != 0 or value != 0 or wlen != 1 + len(self.names):
                return STATUS_ERR, None, 1
            chain.write(self.names, 1)
            log("get_line_names")
            return STATUS_OK, None, wlen
        if wlen != 2 or g >= NGPIO:
            return STATUS_ERR, 0, min(wlen, 2)
        ln = self.lines[g]
        if rtype == GET_DIRECTION:
            return STATUS_OK, ln.direction, 2
        if rtype == GET_VALUE:
            return STATUS_OK, self.level[g], 2
        if rtype == SET_VALUE:
            if value > 1:
                return STATUS_ERR, 0, 2
            ln.out = value
            log(f"set_value {g} {value}")
        elif rtype == SET_DIRECTION:
            if value not in DIR_NAMES or (g == PULSE_LINE and value == DIR_OUT):
                return STATUS_ERR, 0, 2
            if value == DIR_NONE:
                self.disable_irq(g)
                ln.out = 0
            elif value == DIR_OUT and ln.irq != IRQ_NONE:
                self.disable_irq(g)
            ln.direction = value
            log(f"set_direction {g} {DIR_NAMES[value]}")
        elif rtype == SET_IRQ_TYPE:
            if (not self.backend.has_feature(F_IRQ) or value not in IRQ_NAMES
                    or ln.direction == DIR_OUT):
                return STATUS_ERR, 0, 2
            if value == IRQ_NONE:
                self.disable_irq(g)
            elif ln.irq not in (IRQ_NONE, value):
                return STATUS_ERR, 0, 2
            else:
                if ln.irq == IRQ_NONE:
                    ln.latched = False
                ln.irq = value
                self.level_check(g)
            log(f"irq_type {g} {IRQ_NAMES[value]}")
        else:
            return STATUS_ERR, 0, 2
        self.sense()
        return STATUS_OK, 0, 2

    def requestq(self, q):
        done = []
        while True:
            chain = q.pop()
            if chain is None:
                break
            data = chain.read()
            wlen = chain.write_len
            if len(data) < 8 or wlen < 1:
                raise vu.ProtocolError(f"gpio request: {len(data)} readable, {wlen} writable bytes")
            rtype, g, value = struct.unpack_from("<HHI", data)
            self.requests += 1
            status, val, n = self.request(rtype, g, value, chain, wlen)
            if status != STATUS_OK:
                self.errors += 1
                log(f"error type {rtype} line {g} value {value}")
            chain.write(bytes([status]) if val is None else bytes([status, val]))
            done.append((chain, n))
        if done:
            old = q.used_idx
            q.push_many(done)
            q.notify(old)

    # eventq.

    def eventq(self, q):
        while True:
            chain = q.pop()
            if chain is None:
                break
            data = chain.read()
            if len(data) < 2 or chain.write_len < 1:
                raise vu.ProtocolError(f"gpio irq request: {len(data)} readable, "
                                       f"{chain.write_len} writable bytes")
            g, = struct.unpack_from("<H", data)
            ln = self.lines[g] if g < NGPIO else None
            if ln is None or ln.chain is not None or ln.irq == IRQ_NONE:
                chain.write(bytes([IRQ_INVALID]))
                q.complete(chain, 1)
                log(f"irq {g} invalid (not enabled or already unmasked)")
                continue
            ln.chain = chain
            if ln.latched:
                ln.latched = False
                self.report(g, IRQ_VALID)
            else:
                self.level_check(g)
            if g == PULSE_LINE and not self.train:
                self.start_train()

    @vu.serialized
    def kick(self, q):
        if q.index == 0:
            self.requestq(q)
        else:
            self.eventq(q)

    # Host pulse train on line 16.

    def start_train(self):
        self.train = True
        t0 = time.monotonic() + PULSE_START
        for k in range(PULSES):
            self.events.append((t0 + k * PULSE_PERIOD, 1))
            self.events.append((t0 + k * PULSE_PERIOD + PULSE_WIDTH, 0))
        log(f"line {PULSE_LINE} pulse train armed")

    @vu.serialized
    def timeout(self):
        if not self.events:
            return None
        return max(0.0, self.events[0][0] - time.monotonic())

    @vu.serialized
    def tick(self):
        now = time.monotonic()
        while self.events and self.events[0][0] <= now:
            _, lvl = self.events.pop(0)
            self.host = lvl
            if lvl:
                self.pulses += 1
            self.sense()


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: gpio_backend.py SOCKET")
    dev = GpioDevice()
    try:
        vu.serve(dev, sys.argv[1])
    except vu.ProtocolError as e:
        dev.protocol_errors += 1
        log(f"protocol error: {e}")
    log(f"requests {dev.requests} errors {dev.errors}")
    log(f"line {PULSE_LINE} pulses {dev.pulses} valid {dev.pulse_valid}")
    if dev.protocol_errors == 0 and dev.requests:
        log("ok")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
