#!/usr/bin/env python3
"""virtio-rtc device (virtio 1.4 §5.23 "RTC Device", device id 17) with
VIRTIO_RTC_F_ALARM, as a vhost-user back-end for QEMU's
`vhost-user-rtc-pci,chardev=...` (requestq 0, alarmq 1, no configuration
space).  QEMU's built-in virtio-rtc-pci offers no alarm; this back-end
exists for the alarm path.

Message numbers and layouts follow Linux include/uapi/linux/virtio_rtc.h
(little endian; request head {le16 msg_type, 6 reserved}, response head
{u8 status, 7 reserved}, notification head {le16 msg_type, 6 reserved}):

  READ 0x0001          {head, le16 clock_id, 6}       -> {head, le64 reading}
  READ_CROSS 0x0002    {head, le16 clock_id, u8 hw_counter, 5}
                       -> EOPNOTSUPP (no cross-timestamping)
  CFG 0x1000           {head}                         -> {head, le16 num_clocks, 6}
  CLOCK_CAP 0x1001     {head, le16 clock_id, 6}       -> {head, u8 type,
                       u8 leap_second_smearing, u8 flags (ALARM_CAP 1), 5}
  CROSS_CAP 0x1002     {head, le16 clock_id, u8 hw_counter, 5}
                       -> {head, u8 flags (CROSS_CAP 1), 7}
  READ_ALARM 0x1003    {head, le16 clock_id, 6}       -> {head, le64 alarm_time,
                       u8 flags (ALARM_ENABLED 1), 7}
  SET_ALARM 0x1004     {head, le64 alarm_time, le16 clock_id, u8 flags, 5}
                       -> {head}
  SET_ALARM_ENABLED 0x1005  {head, le16 clock_id, u8 flags, 5} -> {head}
  alarmq NOTIF_ALARM 0x2000  {head, le16 clock_id, 6}
Status: OK 0, EOPNOTSUPP 2, ENODEV 3, EINVAL 4, EIO 5.

The device has one clock, id 0, of type UTC (0) reading the host's
CLOCK_REALTIME in nanoseconds; with VIRTIO_RTC_F_ALARM negotiated it
carries ALARM_CAP and one alarm.  Device requirements honoured
(§5.23.6.2, §5.23.6.6): unknown msg_type or hw_counter -> EOPNOTSUPP;
clock id other than 0 -> ENODEV; request shorter than its message,
response buffer shorter than its response, or flag bits beyond
ALARM_ENABLED -> EINVAL (only the head is written; nothing when even the
status byte does not fit); alarm messages without VIRTIO_RTC_F_ALARM ->
ENODEV; CROSS_CAP answers no cross-timestamp support for the known
counters (Arm VCT 0, x86 TSC 1).

Alarm (§5.23.6.6): an expiration event happens when the clock reaches the
alarm time while the alarm is enabled, when SET_ALARM enables an alarm
whose time has passed, and when SET_ALARM_ENABLED enables one whose time
has passed.  The device serves the event with one NOTIF_ALARM as soon as
an alarmq buffer is available (buffers are held until then).  Disabling
the alarm or setting a new alarm stops serving a previous event before the
response is used.  An expired alarm stays enabled; it expires again only
when the host clock steps back before the alarm time and then reaches it
(checked every second while expired).  A device reset forgets the alarm
(time 0, disabled).

Timing: the back-end's timer thread (vhost_user.Timer) waits until
RTC_SPIN (2 ms) before the alarm time (timeout(); a wait on a monotonic
deadline, which a CLOCK_REALTIME alarm time only approximates), then
sleeps in clock_nanosleep (time.sleep) for the remainder, and fires when
CLOCK_REALTIME has reached the alarm time; `late_ns` in the log is the
difference.

Log lines (stdout, "rtc_backend: ..."):
  features alarm=<0|1>                  when the requestq starts
  req <NAME> clock=<id> status=<STATUS>
  alarm set clock=0 time=<ns> enabled=<0|1> / alarm enabled clock=0 on=<0|1>
  alarm fired clock=0 at=<ns> late_ns=<n>
  notify ALARM clock=0 delay_ns=<n>      delay from expiration to delivery
  summary requests=<n> errors=<n> fired=<n> notified=<n> pending=<0|1>

Costs: a request is O(1); expiration checks O(1) per loop iteration.

usage: rtc_backend.py SOCKET
"""

import collections
import struct
import sys
import time

import vhost_user as vu

F_ALARM = 0

REQ_READ = 0x0001
REQ_READ_CROSS = 0x0002
REQ_CFG = 0x1000
REQ_CLOCK_CAP = 0x1001
REQ_CROSS_CAP = 0x1002
REQ_READ_ALARM = 0x1003
REQ_SET_ALARM = 0x1004
REQ_SET_ALARM_ENABLED = 0x1005
NOTIF_ALARM = 0x2000

S_OK = 0
S_EOPNOTSUPP = 2
S_ENODEV = 3
S_EINVAL = 4
S_EIO = 5
STATUS_NAMES = {S_OK: "OK", S_EOPNOTSUPP: "EOPNOTSUPP", S_ENODEV: "ENODEV",
                S_EINVAL: "EINVAL", S_EIO: "EIO"}

CLOCK_UTC = 0
SMEAR_UNSPECIFIED = 0
FLAG_ALARM_CAP = 1
FLAG_ALARM_ENABLED = 1
COUNTER_ARM_VCT = 0
COUNTER_X86_TSC = 1

# msg_type -> (name, request size, response size), virtio_rtc.h structs.
MESSAGES = {
    REQ_READ: ("READ", 16, 16),
    REQ_READ_CROSS: ("READ_CROSS", 16, 24),
    REQ_CFG: ("CFG", 8, 16),
    REQ_CLOCK_CAP: ("CLOCK_CAP", 16, 16),
    REQ_CROSS_CAP: ("CROSS_CAP", 16, 16),
    REQ_READ_ALARM: ("READ_ALARM", 16, 24),
    REQ_SET_ALARM: ("SET_ALARM", 24, 8),
    REQ_SET_ALARM_ENABLED: ("SET_ALARM_ENABLED", 16, 8),
}
ALARM_MESSAGES = {REQ_READ_ALARM, REQ_SET_ALARM, REQ_SET_ALARM_ENABLED}

HEAD = 8
NOTIF_SIZE = 16
NUM_CLOCKS = 1
RTC_SPIN = 2_000_000          # ns before the alarm time spent in nanosleep
STEP_CHECK = 1.0              # s between step-back checks of an expired alarm


class Status(Exception):
    """A non-OK status for the request being handled."""

    def __init__(self, status):
        self.status = status


class Rtc(vu.Device):
    features = 1 << F_ALARM
    num_queues = 2
    queue_num = 2

    def __init__(self):
        self.held = collections.deque()
        self.requests = 0
        self.errors = 0
        self.fired = 0
        self.notified = 0
        self.init_alarm()

    def init_alarm(self):
        self.alarm_time = 0
        self.alarm_on = False
        self.expired = False       # this setting already expired
        self.serving = None        # realtime ns of the event being served

    def log(self, msg):
        print(f"rtc_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    @property
    def alarm(self):
        return self.backend.has_feature(F_ALARM)

    @vu.serialized
    def reset(self):
        self.log("device reset")
        self.held.clear()
        self.init_alarm()

    # ---- virtqueues ----

    @vu.serialized
    def started(self, q):
        if q.index == 0:
            self.log(f"features alarm={int(self.alarm)}")
        else:
            # Buffers of an earlier ring incarnation are gone.
            self.held.clear()
        self.kick(q)

    @vu.serialized
    def kick(self, q):
        if q.index == 0:
            done = []
            while (chain := q.pop()) is not None:
                done.append((chain, self.request(chain)))
            if done:
                old = q.used_idx
                q.push_many(done)
                q.notify(old)
        else:
            while (chain := q.pop()) is not None:
                self.held.append(chain)
        self.expire()
        self.flush()

    def flush(self):
        q = self.backend.queues[1]
        if self.serving is None or not q.active:
            return
        while self.held:
            chain = self.held.popleft()
            if chain.write_len < NOTIF_SIZE:
                self.log(f"alarmq buffer of {chain.write_len} bytes returned unused")
                q.complete(chain, 0)
                continue
            n = chain.write(struct.pack("<H6xH6x", NOTIF_ALARM, 0))
            q.complete(chain, n)
            self.notified += 1
            self.log(f"notify ALARM clock=0 delay_ns={time.time_ns() - self.serving}")
            self.serving = None
            return

    # ---- alarm ----

    def expire(self):
        """Fires the alarm once the clock reaches its time."""
        if not self.alarm_on:
            return
        now = time.time_ns()
        if self.expired:
            if now < self.alarm_time:
                self.log("clock stepped back before the alarm time: alarm re-armed")
                self.expired = False
            return
        rem = self.alarm_time - now
        if 0 < rem <= RTC_SPIN:
            time.sleep(rem / 1e9)
            now = time.time_ns()
        if now >= self.alarm_time:
            self.expired = True
            self.serving = now
            self.fired += 1
            self.log(f"alarm fired clock=0 at={now} late_ns={now - self.alarm_time}")

    @vu.serialized
    def timeout(self):
        if not self.alarm_on:
            return None
        if self.expired:
            return STEP_CHECK
        rem = self.alarm_time - time.time_ns() - RTC_SPIN
        return max(0.0, rem / 1e9)

    @vu.serialized
    def tick(self):
        self.expire()
        self.flush()

    # ---- requests ----

    def request(self, chain):
        req = chain.read()
        room = chain.write_len
        self.requests += 1
        if room < 1:
            self.errors += 1
            self.log("request without room for the status: used without a response")
            return 0
        name, clock = "?", None
        try:
            if len(req) < HEAD:
                raise Status(S_EINVAL)
            mtype, = struct.unpack_from("<H", req)
            if mtype not in MESSAGES:
                name = f"{mtype:#06x}"
                raise Status(S_EOPNOTSUPP)
            name, req_size, resp_size = MESSAGES[mtype]
            if len(req) < req_size or room < resp_size:
                raise Status(S_EINVAL)
            if mtype in ALARM_MESSAGES and not self.alarm:
                raise Status(S_ENODEV)
            if mtype == REQ_SET_ALARM:
                clock, = struct.unpack_from("<H", req, 16)
            elif mtype != REQ_CFG:
                clock, = struct.unpack_from("<H", req, 8)
            if clock is not None and clock >= NUM_CLOCKS:
                raise Status(S_ENODEV)
            payload = self.dispatch(mtype, req)
            status = S_OK
        except Status as s:
            status, payload = s.status, b""
        if status != S_OK:
            self.errors += 1
        self.log(f"req {name} clock={clock} status={STATUS_NAMES[status]}")
        resp = struct.pack("<B7x", status) + payload
        return chain.write(resp[:room])

    def dispatch(self, mtype, req):
        if mtype == REQ_CFG:
            return struct.pack("<H6x", NUM_CLOCKS)
        if mtype == REQ_CLOCK_CAP:
            flags = FLAG_ALARM_CAP if self.alarm else 0
            return struct.pack("<BBB5x", CLOCK_UTC, SMEAR_UNSPECIFIED, flags)
        if mtype in (REQ_CROSS_CAP, REQ_READ_CROSS):
            hw, = struct.unpack_from("<B", req, 10)
            if hw not in (COUNTER_ARM_VCT, COUNTER_X86_TSC):
                raise Status(S_EOPNOTSUPP)
            if mtype == REQ_READ_CROSS:
                raise Status(S_EOPNOTSUPP)
            return struct.pack("<B7x", 0)
        if mtype == REQ_READ:
            return struct.pack("<Q", time.time_ns())
        if mtype == REQ_READ_ALARM:
            flags = FLAG_ALARM_ENABLED if self.alarm_on else 0
            return struct.pack("<QB7x", self.alarm_time, flags)
        if mtype == REQ_SET_ALARM:
            when, _, flags = struct.unpack_from("<QHB", req, 8)
            if flags & ~FLAG_ALARM_ENABLED:
                raise Status(S_EINVAL)
            self.alarm_time = when
            self.set_enabled(bool(flags & FLAG_ALARM_ENABLED))
            self.log(f"alarm set clock=0 time={when} enabled={int(self.alarm_on)}")
            return b""
        _, flags = struct.unpack_from("<HB", req, 8)
        if flags & ~FLAG_ALARM_ENABLED:
            raise Status(S_EINVAL)
        self.set_enabled(bool(flags & FLAG_ALARM_ENABLED))
        self.log(f"alarm enabled clock=0 on={int(self.alarm_on)}")
        return b""

    def set_enabled(self, on):
        # A previous expiration stops being served before the response is
        # used; enabling makes a passed alarm time a new expiration.
        self.serving = None
        self.alarm_on = on
        self.expired = False

    def summary(self):
        self.log(f"summary requests={self.requests} errors={self.errors} "
                 f"fired={self.fired} notified={self.notified} "
                 f"pending={int(self.serving is not None)}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.rsplit("usage: ", 1)[1])
    dev = Rtc()
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.summary()


if __name__ == "__main__":
    main()
