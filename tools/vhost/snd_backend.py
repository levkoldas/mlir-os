#!/usr/bin/env python3
"""virtio-sound device (virtio 1.2 §5.14, device id 25) with control
elements (VIRTIO_SND_F_CTLS, bit 0, virtio 1.3 §5.14.6.10; message layouts
from Linux include/uapi/linux/virtio_snd.h) as a vhost-user back-end for
QEMU's `vhost-user-snd-pci,chardev=...,controls=on` (controlq 0, eventq 1,
txq 2, rxq 3; the configuration {le32 jacks, streams, chmaps, controls}
comes from here through VHOST_USER_GET_CONFIG).  QEMU's built-in
virtio-sound-pci has no control elements; this back-end exists for them.

Configuration: no jacks or channel maps, two PCM streams (0 output, 1
input: S16 only, every rate from 5512 to 192000 Hz, 1..2 channels) and
five control elements:

  0 "Master Playback Volume"  INTEGER, VOLUME, read/write/TLV read, 2
                              members, 0..100 step 1 (0..63 while Output
                              Mode is Headphone), TLV DB_SCALE -50.00 dB
                              step 0.50 dB
  1 "Master Playback Switch"  BOOLEAN, MUTE, read/write, 1 member
  2 "Output Mode"             ENUMERATED, read/write, items Speaker,
                              Headphone, Line Out
  3 "Capture Gain"            INTEGER64, GAIN, read/write/TLV
                              read/write/command, -1000..1000 step 10
  4 "Jack Detect"             BOOLEAN, read/volatile (not writable)

Control requests: CTL_INFO 0x0300 (item query {code, start_id, count,
size}), CTL_ENUM_ITEMS 0x0301, CTL_READ 0x0302, CTL_WRITE 0x0303 (512-byte
virtio_snd_ctl_value after the {code, control_id} head), CTL_TLV_READ /
WRITE / COMMAND 0x0304..0x0306 (TLV words after the head or the status).
BAD_MSG for an unknown control, a value outside the element's range or
step, a write to an element without the write right, TLV access without
the matching right, or a short request; NOT_SUPP for unknown codes.  A
CTL_WRITE that changes a value sends EVT_CTL_NOTIFY {le32 0x1200, le16
control_id, le16 mask} with VALUE (bit 0); switching Output Mode to or
from Headphone changes the volume range, so the volume control gets a
notify with INFO (bit 1) and VALUE when its value had to be clamped.
Events wait until the driver has posted an eventq buffer.

PCM (§5.14.6.6, §5.14.6.8): PCM_INFO, SET_PARAMS (validated against the
stream's formats, rates and channels, buffer a multiple of the period),
PREPARE, START, STOP, RELEASE.  After START the device consumes playback
periods and fills capture periods (silence) in real time, one period per
period duration back to back; RELEASE returns every queued period with an
OK status and no data.

Log lines (stdout, "snd_backend: ..."):
  features ctls=<0|1>                     when the control queue starts
  ctl <REQ> id=<n> ... status=<STATUS>    every control request
  notify id=<n> mask=<VALUE|INFO|TLV>     an event put on the eventq
  pcm <REQ> stream=<n> status=<STATUS>
  summary ctl_requests=<n> notifies=<n> pending_events=<n> tx_periods=<n> rx_periods=<n>

Costs: a request is O(its size); period timing O(streams) per loop
iteration.

usage: snd_backend.py SOCKET
"""

import collections
import struct
import sys
import time

import vhost_user as vu

F_CTLS = 0

S_OK, S_BAD_MSG, S_NOT_SUPP, S_IO_ERR = 0x8000, 0x8001, 0x8002, 0x8003
STATUS_NAMES = {S_OK: "OK", S_BAD_MSG: "BAD_MSG", S_NOT_SUPP: "NOT_SUPP",
                S_IO_ERR: "IO_ERR"}

R_JACK_INFO = 0x0001
R_PCM_INFO, R_PCM_SET_PARAMS, R_PCM_PREPARE = 0x0100, 0x0101, 0x0102
R_PCM_RELEASE, R_PCM_START, R_PCM_STOP = 0x0103, 0x0104, 0x0105
R_CHMAP_INFO = 0x0200
R_CTL_INFO, R_CTL_ENUM_ITEMS, R_CTL_READ, R_CTL_WRITE = 0x0300, 0x0301, 0x0302, 0x0303
R_CTL_TLV_READ, R_CTL_TLV_WRITE, R_CTL_TLV_COMMAND = 0x0304, 0x0305, 0x0306
CTL_NAMES = {R_CTL_INFO: "INFO", R_CTL_ENUM_ITEMS: "ENUM_ITEMS", R_CTL_READ: "READ",
             R_CTL_WRITE: "WRITE", R_CTL_TLV_READ: "TLV_READ",
             R_CTL_TLV_WRITE: "TLV_WRITE", R_CTL_TLV_COMMAND: "TLV_COMMAND"}
PCM_NAMES = {R_PCM_SET_PARAMS: "SET_PARAMS", R_PCM_PREPARE: "PREPARE",
             R_PCM_RELEASE: "RELEASE", R_PCM_START: "START", R_PCM_STOP: "STOP"}
EVT_CTL_NOTIFY = 0x1200

ROLE_UNDEFINED, ROLE_VOLUME, ROLE_MUTE, ROLE_GAIN = 0, 1, 2, 3
T_BOOLEAN, T_INTEGER, T_INTEGER64, T_ENUMERATED = 0, 1, 2, 3
A_READ, A_WRITE, A_VOLATILE, A_TLV_READ, A_TLV_WRITE, A_TLV_COMMAND = 0, 1, 2, 4, 5, 6
MASK_VALUE, MASK_INFO, MASK_TLV = 0, 1, 2
MASK_NAMES = ["VALUE", "INFO", "TLV"]

CTL_INFO_SIZE = 96
CTL_VALUE_SIZE = 512
ENUM_ITEM_SIZE = 44
PCM_INFO_SIZE = 32
HEAD = 8                       # {le32 code, le32 control_id} / {code, stream_id}
STATUS = 4
PCM_STATUS = 8                 # {le32 status, le32 latency_bytes}

FMT_S16 = 5
RATES = [5512, 8000, 11025, 16000, 22050, 32000, 44100, 48000, 64000, 88200,
         96000, 176400, 192000]
FORMAT_BYTES = {FMT_S16: 2}

TLV_DB_SCALE = 1


def bit(*bits):
    v = 0
    for b in bits:
        v |= 1 << b
    return v


def s32(v):
    return struct.unpack("<I", struct.pack("<i", v))[0]


class Control:
    def __init__(self, name, ctype, role, access, count, lo=0, hi=1, step=1,
                 items=None, value=None, tlv=None):
        self.name = name
        self.type = ctype
        self.role = role
        self.access = access
        self.count = count
        self.lo, self.hi, self.step = lo, hi, step
        self.items = items or []
        self.value = list(value)
        self.tlv = tlv

    def info(self):
        head = struct.pack("<IIIIII", 0, self.role, self.type, self.access,
                           self.count, 0) + self.name.encode().ljust(44, b"\0")
        head += bytes(4)
        if self.type == T_INTEGER:
            union = struct.pack("<iii", self.lo, self.hi, self.step)
        elif self.type == T_INTEGER64:
            union = struct.pack("<qqq", self.lo, self.hi, self.step)
        elif self.type == T_ENUMERATED:
            union = struct.pack("<I", len(self.items))
        else:
            union = b""
        return head + union.ljust(24, b"\0")

    def encode(self):
        fmt = "<q" if self.type == T_INTEGER64 else "<i"
        return b"".join(struct.pack(fmt, v) for v in self.value).ljust(CTL_VALUE_SIZE, b"\0")

    def decode(self, data):
        size = 8 if self.type == T_INTEGER64 else 4
        fmt = "<q" if self.type == T_INTEGER64 else "<i"
        return [struct.unpack_from(fmt, data, size * k)[0] for k in range(self.count)]

    def valid(self, vals):
        for v in vals:
            if self.type == T_BOOLEAN and v not in (0, 1):
                return False
            if self.type == T_ENUMERATED and not 0 <= v < len(self.items):
                return False
            if self.type in (T_INTEGER, T_INTEGER64):
                if not self.lo <= v <= self.hi or (self.step and (v - self.lo) % self.step):
                    return False
        return True


class Stream:
    def __init__(self, sid, direction):
        self.sid = sid
        self.direction = direction      # 0 output, 1 input
        self.params = None              # (buffer, period, channels, format, rate)
        self.started = False
        self.queue = collections.deque()
        self.due = None                 # monotonic time the head period completes


class Snd(vu.Device):
    features = 1 << F_CTLS
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = 4
    queue_num = 4

    def __init__(self):
        self.ctl_requests = 0
        self.notifies = 0
        self.tx_periods = 0
        self.rx_periods = 0
        self.events = collections.deque()
        self.init_state()

    def init_state(self):
        self.controls = [
            Control("Master Playback Volume", T_INTEGER, ROLE_VOLUME,
                    bit(A_READ, A_WRITE, A_TLV_READ), 2, 0, 100, 1, value=[80, 80],
                    tlv=[TLV_DB_SCALE, 8, s32(-5000), 50]),
            Control("Master Playback Switch", T_BOOLEAN, ROLE_MUTE,
                    bit(A_READ, A_WRITE), 1, value=[1]),
            Control("Output Mode", T_ENUMERATED, ROLE_UNDEFINED, bit(A_READ, A_WRITE), 1,
                    items=["Speaker", "Headphone", "Line Out"], value=[0]),
            Control("Capture Gain", T_INTEGER64, ROLE_GAIN,
                    bit(A_READ, A_WRITE, A_TLV_READ, A_TLV_WRITE, A_TLV_COMMAND), 1,
                    -1000, 1000, 10, value=[250], tlv=[TLV_DB_SCALE, 8, s32(-2000), 10]),
            Control("Jack Detect", T_BOOLEAN, ROLE_UNDEFINED, bit(A_READ, A_VOLATILE), 1,
                    value=[1]),
        ]
        self.streams = [Stream(0, 0), Stream(1, 1)]
        self.events.clear()

    def log(self, msg):
        print(f"snd_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    def config(self):
        return struct.pack("<IIII", 0, len(self.streams), 0, len(self.controls))

    @vu.serialized
    def reset(self):
        self.init_state()

    # The control queue starts serving once it is both started and enabled
    # (vhost-user "Ring states"); QEMU enables it after SET_VRING_KICK.
    @vu.serialized
    def started(self, q):
        self.serving(q)

    @vu.serialized
    def enabled(self, q, on):
        if on:
            self.serving(q)

    def serving(self, q):
        if q.index == 0:
            self.log(f"features ctls={int(self.backend.has_feature(F_CTLS))}")
        self.kick(q)

    # -- queues -------------------------------------------------------------

    @vu.serialized
    def kick(self, q):
        if q.index == 0:
            done = []
            while (chain := q.pop()) is not None:
                resp = self.request(chain.read())
                done.append((chain, chain.write(resp)))
            if done:
                old = q.used_idx
                q.push_many(done)
                q.notify(old)
            self.flush_events()
        elif q.index == 1:
            self.flush_events()
        else:
            while (chain := q.pop()) is not None:
                data = chain.read()
                sid = struct.unpack_from("<I", data)[0] if len(data) >= 4 else None
                if sid is None or sid >= len(self.streams) or \
                        self.streams[sid].direction != (q.index - 2):
                    self.finish(q, chain, S_BAD_MSG, 0)
                    continue
                self.streams[sid].queue.append((q, chain))
            self.tick()

    def finish(self, q, chain, status, data_bytes):
        """Completes an I/O message: capture data (silence) then the PCM
        status after it."""
        if data_bytes:
            chain.write(bytes(data_bytes))
        n = chain.write(struct.pack("<II", status, 0), data_bytes)
        q.complete(chain, data_bytes + n)

    def flush_events(self):
        q = self.backend.queues[1]
        if not q.active:
            return
        old = q.used_idx
        while self.events:
            chain = q.pop()
            if chain is None:
                break
            ev = self.events.popleft()
            q.push(chain, chain.write(ev))
        q.notify(old)

    def notify(self, cid, mask):
        self.notifies += 1
        names = "|".join(MASK_NAMES[b] for b in range(3) if mask >> b & 1)
        self.log(f"notify id={cid} mask={names}")
        self.events.append(struct.pack("<IHH", EVT_CTL_NOTIFY, cid, mask))

    # -- period timing --------------------------------------------------------

    def period_time(self, st):
        _, period, channels, fmt, rate = st.params
        return period / (RATES[rate] * channels * FORMAT_BYTES[fmt])

    @vu.serialized
    def timeout(self):
        dues = [st.due for st in self.streams if st.started and st.queue]
        if not dues:
            return None
        return max(0.0, min(dues) - time.monotonic())

    @vu.serialized
    def tick(self):
        now = time.monotonic()
        for st in self.streams:
            if not st.started:
                continue
            while st.queue:
                if st.due is None:
                    st.due = now + self.period_time(st)
                if st.due > now:
                    break
                q, chain = st.queue.popleft()
                if st.direction == 0:
                    self.tx_periods += 1
                    self.finish(q, chain, S_OK, 0)
                else:
                    self.rx_periods += 1
                    self.finish(q, chain, S_OK, max(0, chain.write_len - PCM_STATUS))
                st.due += self.period_time(st)
            if not st.queue:
                st.due = None

    # -- control queue ------------------------------------------------------

    def request(self, req):
        if len(req) < 4:
            return struct.pack("<I", S_BAD_MSG)
        code, = struct.unpack_from("<I", req)
        if code in (R_PCM_INFO, R_JACK_INFO, R_CHMAP_INFO, R_CTL_INFO):
            return self.query(code, req)
        if code in PCM_NAMES:
            return struct.pack("<I", self.pcm(code, req))
        if code in CTL_NAMES:
            if not self.backend.has_feature(F_CTLS):
                return struct.pack("<I", S_NOT_SUPP)
            self.ctl_requests += 1
            return self.ctl(code, req)
        return struct.pack("<I", S_NOT_SUPP)

    def query(self, code, req):
        if len(req) < 16:
            return struct.pack("<I", S_BAD_MSG)
        _, start, count, size = struct.unpack_from("<IIII", req)
        if code == R_PCM_INFO:
            items = [self.pcm_info(st) for st in self.streams]
        elif code == R_CTL_INFO:
            if not self.backend.has_feature(F_CTLS):
                return struct.pack("<I", S_NOT_SUPP)
            self.ctl_requests += 1
            items = [c.info() for c in self.controls]
        else:
            items = []
        ok = start + count <= len(items) and size > 0
        status = S_OK if ok else S_BAD_MSG
        if code == R_CTL_INFO:
            self.log(f"ctl INFO id={start} count={count} status={STATUS_NAMES[status]}")
        if not ok:
            return struct.pack("<I", status)
        return struct.pack("<I", S_OK) + b"".join(
            it[:size].ljust(size, b"\0") for it in items[start:start + count])

    def pcm_info(self, st):
        return struct.pack("<IIQQBBB5x", 0, 0, 1 << FMT_S16, (1 << len(RATES)) - 1,
                           st.direction, 1, 2)

    def pcm(self, code, req):
        sid = struct.unpack_from("<I", req, 4)[0] if len(req) >= HEAD else None
        status = S_OK
        if sid is None or sid >= len(self.streams):
            status = S_BAD_MSG
        else:
            st = self.streams[sid]
            if code == R_PCM_SET_PARAMS:
                status = self.set_params(st, req)
            elif code in (R_PCM_PREPARE, R_PCM_START) and st.params is None:
                status = S_BAD_MSG
            elif code == R_PCM_START:
                st.started = True
                st.due = None
            elif code == R_PCM_STOP:
                st.started = False
                st.due = None
            elif code == R_PCM_RELEASE:
                st.started = False
                st.due = None
                while st.queue:
                    q, chain = st.queue.popleft()
                    self.finish(q, chain, S_OK, 0)
        self.log(f"pcm {PCM_NAMES[code]} stream={sid} status={STATUS_NAMES[status]}")
        self.tick()
        return status

    def set_params(self, st, req):
        if len(req) < 24:
            return S_BAD_MSG
        _, _, buf, period, feats, ch, fmt, rate = struct.unpack_from("<IIIIIBBB", req)
        if not 1 <= ch <= 2 or fmt not in FORMAT_BYTES or rate >= len(RATES):
            return S_NOT_SUPP
        if period == 0 or buf % period or feats:
            return S_BAD_MSG
        st.params = (buf, period, ch, fmt, rate)
        return S_OK

    def ctl(self, code, req):
        name = CTL_NAMES[code]
        if len(req) < HEAD:
            self.log(f"ctl {name} short status=BAD_MSG")
            return struct.pack("<I", S_BAD_MSG)
        cid = struct.unpack_from("<I", req, 4)[0]
        if cid >= len(self.controls):
            self.log(f"ctl {name} id={cid} status=BAD_MSG")
            return struct.pack("<I", S_BAD_MSG)
        c = self.controls[cid]
        body = b""
        status = S_OK
        detail = ""
        if code == R_CTL_ENUM_ITEMS:
            if c.type != T_ENUMERATED:
                status = S_BAD_MSG
            else:
                body = b"".join(i.encode().ljust(ENUM_ITEM_SIZE, b"\0") for i in c.items)
                detail = f" items={len(c.items)}"
        elif code == R_CTL_READ:
            if not c.access >> A_READ & 1:
                status = S_BAD_MSG
            else:
                body = c.encode()
                detail = " value=" + ",".join(map(str, c.value))
        elif code == R_CTL_WRITE:
            vals = c.decode(req[HEAD:].ljust(CTL_VALUE_SIZE, b"\0"))
            detail = " value=" + ",".join(map(str, vals))
            if len(req) < HEAD + CTL_VALUE_SIZE or not c.access >> A_WRITE & 1 \
                    or not c.valid(vals):
                status = S_BAD_MSG
            elif vals != c.value:
                c.value = vals
                self.changed(cid)
        elif code == R_CTL_TLV_READ:
            if not c.access >> A_TLV_READ & 1 or c.tlv is None:
                status = S_BAD_MSG
            else:
                body = struct.pack(f"<{len(c.tlv)}I", *c.tlv)
                detail = f" len={len(body)}"
        else:
            right = A_TLV_WRITE if code == R_CTL_TLV_WRITE else A_TLV_COMMAND
            data = req[HEAD:]
            words = list(struct.unpack(f"<{len(data) // 4}I", data[:len(data) // 4 * 4]))
            detail = " words=" + ",".join(map(str, words))
            if not c.access >> right & 1 or len(words) < 2 or words[1] != 4 * (len(words) - 2):
                status = S_BAD_MSG
            elif code == R_CTL_TLV_WRITE:
                c.tlv = words
                self.notify(cid, 1 << MASK_TLV)
        self.log(f"ctl {name} id={cid}{detail} status={STATUS_NAMES[status]}")
        if status != S_OK:
            return struct.pack("<I", status)
        return struct.pack("<I", S_OK) + body

    def changed(self, cid):
        self.notify(cid, 1 << MASK_VALUE)
        if cid == 2:
            vol = self.controls[0]
            hi = 63 if self.controls[2].value[0] == 1 else 100
            if hi != vol.hi:
                vol.hi = hi
                clamped = [min(v, hi) for v in vol.value]
                mask = 1 << MASK_INFO
                if clamped != vol.value:
                    vol.value = clamped
                    mask |= 1 << MASK_VALUE
                self.notify(0, mask)


def main():
    dev = Snd()
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.log(f"summary ctl_requests={dev.ctl_requests} notifies={dev.notifies} "
                f"pending_events={len(dev.events)} tx_periods={dev.tx_periods} "
                f"rx_periods={dev.rx_periods}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
