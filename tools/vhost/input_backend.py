#!/usr/bin/env python3
"""virtio-input device (virtio 1.2 §5.8, device id 18) as a vhost-user
back-end for QEMU's `vhost-user-input-pci,chardev=...` (eventq 0,
statusq 1; the configuration space is served here through
VHOST_USER_GET_CONFIG / SET_CONFIG, so VHOST_USER_PROTOCOL_F_CONFIG is
offered).

Configuration (§5.8.5, struct virtio_input_config: u8 select, u8 subsel,
u8 size, 5 reserved, 128-byte union): the driver writes select and subsel
(QEMU forwards each configuration write as SET_CONFIG with the whole
space) and reads size and the union (GET_CONFIG).  The device is a
combined pointer, tagged so the guest tests can find it:

  ID_NAME 0x01      "RING0 vhost-user input"
  ID_SERIAL 0x02    "RING0VHOSTI"
  ID_DEVIDS 0x03    {le16 bustype 0x06 (BUS_VIRTUAL), vendor 0x5230,
                    product 0x0001, version 0x0102}
  PROP_BITS 0x10    INPUT_PROP_DIRECT (bit 1)
  EV_BITS 0x11      EV_KEY: BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE;
                    EV_REL: REL_X, REL_Y, REL_HWHEEL, REL_WHEEL;
                    EV_ABS: ABS_X, ABS_Y; EV_LED: LED_NUML, LED_CAPSL,
                    LED_SCROLLL; any other subsel: size 0
  ABS_INFO 0x12     ABS_X {min 0, max 1919}, ABS_Y {min -100, max 1079}
  anything else     size 0

Event queue (§5.8.6): events wait in a FIFO until the driver has posted a
buffer; each goes out as one 8-byte virtio_input_event {le16 type, le16
code, le32 value}.  Status queue (§5.8.6.2): every EV_LED / EV_SYN event
the driver sends is logged and its buffer returned.  An EV_LED
LED_SCROLLL value 1 report triggers the scripted input below (once per
report), so the guest test decides when it starts:

  ABS_X 100, ABS_Y -50, SYN_REPORT
  BTN_LEFT 1, SYN_REPORT
  REL_X -30, REL_Y 20, REL_WHEEL -2, REL_HWHEEL 3, SYN_REPORT
  REL_X 999, SYN_DROPPED, REL_X 5, SYN_REPORT     (a dropped packet)
  BTN_LEFT 0, BTN_SIDE 1, SYN_REPORT

A driver following evdev packet semantics ends at x 70, y -30, wheel -2,
hwheel 3, buttons BTN_SIDE, 4 packets.

Log lines (stdout, "input_backend: ..."):
  config select=<NAME> subsel=<n> size=<n>   first GET_CONFIG of a selection
  statusq type=<EV_LED|EV_SYN|n> code=<n> value=<n>
  script queued events=<n>
  summary configs=<n> status=<n> led_reports=<n> delivered=<n> pending=<n>

Costs: a configuration read is O(128); an event O(1).

usage: input_backend.py SOCKET
"""

import collections
import struct
import sys

import vhost_user as vu

SEL_NAMES = {0x01: "ID_NAME", 0x02: "ID_SERIAL", 0x03: "ID_DEVIDS",
             0x10: "PROP_BITS", 0x11: "EV_BITS", 0x12: "ABS_INFO"}

EV_SYN, EV_KEY, EV_REL, EV_ABS, EV_LED = 0, 1, 2, 3, 0x11
SYN_REPORT, SYN_DROPPED = 0, 3
BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE = 0x110, 0x111, 0x112, 0x113
REL_X, REL_Y, REL_HWHEEL, REL_WHEEL = 0, 1, 6, 8
ABS_X, ABS_Y = 0, 1
LED_NUML, LED_CAPSL, LED_SCROLLL = 0, 1, 2
TYPE_NAMES = {EV_SYN: "EV_SYN", EV_KEY: "EV_KEY", EV_REL: "EV_REL",
              EV_ABS: "EV_ABS", EV_LED: "EV_LED"}

NAME = b"RING0 vhost-user input"
SERIAL = b"RING0VHOSTI"
DEVIDS = struct.pack("<HHHH", 0x06, 0x5230, 0x0001, 0x0102)
PROPS = bytes([1 << 1])
ABS = {ABS_X: (0, 1919), ABS_Y: (-100, 1079)}

SCRIPT = [
    (EV_ABS, ABS_X, 100), (EV_ABS, ABS_Y, -50), (EV_SYN, SYN_REPORT, 0),
    (EV_KEY, BTN_LEFT, 1), (EV_SYN, SYN_REPORT, 0),
    (EV_REL, REL_X, -30), (EV_REL, REL_Y, 20), (EV_REL, REL_WHEEL, -2),
    (EV_REL, REL_HWHEEL, 3), (EV_SYN, SYN_REPORT, 0),
    (EV_REL, REL_X, 999), (EV_SYN, SYN_DROPPED, 0), (EV_REL, REL_X, 5),
    (EV_SYN, SYN_REPORT, 0),
    (EV_KEY, BTN_LEFT, 0), (EV_KEY, BTN_SIDE, 1), (EV_SYN, SYN_REPORT, 0),
]


def bitmap(bits):
    out = bytearray(max(bits) // 8 + 1)
    for b in bits:
        out[b // 8] |= 1 << (b % 8)
    return bytes(out)


EV_BITS = {
    EV_KEY: bitmap([BTN_LEFT, BTN_RIGHT, BTN_MIDDLE, BTN_SIDE]),
    EV_REL: bitmap([REL_X, REL_Y, REL_HWHEEL, REL_WHEEL]),
    EV_ABS: bitmap([ABS_X, ABS_Y]),
    EV_LED: bitmap([LED_NUML, LED_CAPSL, LED_SCROLLL]),
}


class Input(vu.Device):
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = 2
    queue_num = 2

    def __init__(self):
        self.select = 0
        self.subsel = 0
        self.logged = None
        self.pending = collections.deque()
        self.configs = 0
        self.status = 0
        self.led_reports = 0
        self.delivered = 0

    def log(self, msg):
        print(f"input_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    def payload(self):
        sel, sub = self.select, self.subsel
        if sel == 0x01:
            return NAME
        if sel == 0x02:
            return SERIAL
        if sel == 0x03:
            return DEVIDS
        if sel == 0x10:
            return PROPS
        if sel == 0x11:
            return EV_BITS.get(sub, b"")
        if sel == 0x12 and sub in ABS:
            lo, hi = ABS[sub]
            return struct.pack("<iiiii", lo, hi, 0, 0, 0)
        return b""

    def config(self):
        data = self.payload()
        key = (self.select, self.subsel)
        if self.select and key != self.logged:
            self.logged = key
            self.configs += 1
            name = SEL_NAMES.get(self.select, f"{self.select:#x}")
            self.log(f"config select={name} subsel={self.subsel} size={len(data)}")
        return (bytes([self.select, self.subsel, len(data)]) + bytes(5)
                + data.ljust(128, b"\0"))

    def set_config(self, offset, data):
        for i, b in enumerate(data):
            if offset + i == 0:
                self.select = b
            elif offset + i == 1:
                self.subsel = b

    @vu.serialized
    def reset(self):
        self.pending.clear()
        self.select = self.subsel = 0
        self.logged = None

    @vu.serialized
    def kick(self, q):
        if q.index == 1:
            done = []
            while (chain := q.pop()) is not None:
                data = chain.read()
                for off in range(0, len(data) - 7, 8):
                    t, c, v = struct.unpack_from("<HHi", data, off)
                    self.status += 1
                    self.log(f"statusq type={TYPE_NAMES.get(t, t)} code={c} value={v}")
                    if t == EV_LED:
                        self.led_reports += 1
                        if c == LED_SCROLLL and v == 1:
                            self.pending.extend(SCRIPT)
                            self.log(f"script queued events={len(SCRIPT)}")
                done.append((chain, 0))
            if done:
                old = q.used_idx
                q.push_many(done)
                q.notify(old)
            self.flush()
        else:
            self.flush()

    def flush(self):
        q = self.backend.queues[0]
        if not q.active:
            return
        old = q.used_idx
        while self.pending:
            chain = q.pop()
            if chain is None:
                break
            t, c, v = self.pending.popleft()
            n = chain.write(struct.pack("<HHi", t, c, v))
            q.push(chain, n)
            self.delivered += 1
        q.notify(old)


def main():
    dev = Input()
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.log(f"summary configs={dev.configs} status={dev.status} "
                f"led_reports={dev.led_reports} delivered={dev.delivered} "
                f"pending={len(dev.pending)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
