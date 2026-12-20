#!/usr/bin/env python3
"""virtio-scmi device (virtio 1.2 §5.17, device id 32) as a vhost-user
back-end for QEMU's generic `vhost-user-test-device-pci,virtio-id=32,
num_vqs=2`, playing the SCMI platform of Arm DEN0056E (SCMI v3.2).

Transport (§5.17.6): cmdq (0) buffers hold `le32 hdr; u8 params[]`
(device-readable) and receive `le32 hdr; i32 status; u8 ret_values[]`
(device-writable; only the status when it is not SUCCESS).  The device
offers VIRTIO_SCMI_F_P2A_CHANNELS (0): eventq (1) buffers receive
notifications (`le32 hdr; u8 payload[]`).  Buffers posted on the eventq are
held until a notification needs one; notifications produced while none is
posted wait in a bounded queue (64) and go out when the driver posts more
(§5.17.6.3 allows sending later).  VIRTIO_SCMI_F_SHARED_MEMORY is not
offered.  There is no configuration space.

Header (DEN0056E §4.1.2 table 3): message_id 7:0, message_type 9:8,
protocol_id 17:10, token 27:18, 31:28 reserved.  The response echoes the
command header unmodified.  Unknown protocols and messages get
NOT_SUPPORTED; a header with reserved bits or a non-command type, and
parameters shorter than the message defines, get PROTOCOL_ERROR.

Protocols (versions are the ones DEN0056E defines):
  Base 0x10, v2.1 (§4.2): PROTOCOL_VERSION, PROTOCOL_ATTRIBUTES (no agent
    discovery: 0 agents, 9 protocols), PROTOCOL_MESSAGE_ATTRIBUTES,
    BASE_DISCOVER_VENDOR, BASE_DISCOVER_SUB_VENDOR,
    BASE_DISCOVER_IMPLEMENTATION_VERSION, BASE_DISCOVER_LIST_PROTOCOLS
    (skip > count: INVALID_PARAMETERS; as many ids as the response buffer
    holds), NEGOTIATE_PROTOCOL_VERSION (own version only).
  Power domain 0x11, v3.1 (§4.3): three device power domains (table 6
    encoding: ON 0, OFF 0x40000000):
      0 "gpu"  sync + async + notifications; ON, OFF, retention 0x1
      1 "dsp"  sync + notifications; ON, OFF
      2 "aon"  owned by another agent: no set (DENIED), no notifications
    POWER_DOMAIN_ATTRIBUTES (upper 16 bits of the id ignored),
    POWER_STATE_SET (async transitions complete after 30 ms),
    POWER_STATE_GET, POWER_STATE_NOTIFY -> POWER_STATE_CHANGED (message 0:
    agent_id 0, domain_id, power_state) on every completed change of state.
  Sensor 0x15, v3.1 (§4.7): six scalar sensors without extended
    attributes (28-byte descriptors), synchronous reads only:
      0 soc_temp   degrees C, 10^-3, triangle 25000..65000 with a 1 s
                   period, 2 trip points, timestamps (10^-6 s)
      1 gpu_temp   degrees C, 10^-3, 48000 +- 2000 (3 s sine), 1 trip point
      2 vdd_cpu    volts, 10^-3, 900
      3 cpu_power  watts, 10^-3, 1500 +- 500 (2 s sine)
      4 fan0       RPM, 2400
      5 outdoor    degrees C, 10^-3, -12500
    SENSOR_DESCRIPTION_GET (as many descriptors as the response buffer
    holds; desc_index >= count: INVALID_PARAMETERS), SENSOR_READING_GET
    (one SENSOR_READING: value, timestamp; disabled sensor:
    PROTOCOL_ERROR; async flag: NOT_SUPPORTED), SENSOR_CONFIG_GET/SET
    (enable, timestamps; update interval fixed at 5 ms),
    SENSOR_TRIP_POINT_NOTIFY, SENSOR_TRIP_POINT_CONFIG ->
    SENSOR_TRIP_POINT_EVENT (message 0: agent_id 0, sensor_id,
    trip_point_desc = direction << 16 | trip_point_id) when a sample
    reaches or crosses an armed trip point in an armed direction.
  Sensors are sampled every 5 ms while any trip point can fire.
  Performance 0x13, v4.0 (§4.5): power in mW, two domains (levels: perf
    value, power, latency, kHz, index; level indexing off):
      0 "cpu"  levels 100/200/300/400 (200/450/800/1300 mW, 400..1600 MHz),
               limits and level settable, both notifications; drives
               cpu_clk
      1 "gpu"  levels 100..800 step 100 (150 mW per 100), level settable,
               limits DENIED, both notifications
    PERFORMANCE_DOMAIN_ATTRIBUTES, PERFORMANCE_DESCRIBE_LEVELS (as many
    20-byte levels as the response holds), PERFORMANCE_LIMITS_SET/GET
    (both zero or outside the levels: OUT_OF_RANGE), PERFORMANCE_LEVEL_SET
    (not a level: INVALID_PARAMETERS; outside the limits: OUT_OF_RANGE)
    /GET, PERFORMANCE_NOTIFY_LIMITS/LEVEL -> PERFORMANCE_LIMITS_CHANGED
    (message 0: agent, domain, range_max, range_min) on every change of
    the effective limits, PERFORMANCE_LEVEL_CHANGED (message 1: agent,
    domain, level) on every change of level.
  Clock 0x14, v3.0 (§4.6): three clocks
      0 "cpu_clk"  400/800/1200/1600 MHz, restricted (set by the cpu
                   performance level: CLOCK_RATE_SET DENIED), notifications
      1 "uart_clk" segment 1..100 MHz step 1 MHz, notifications
      2 "gpu_clk"  100..2000 MHz step 100 MHz as 20 discrete rates
    CLOCK_ATTRIBUTES, CLOCK_DESCRIBE_RATES (as many rates as the response
    holds; a segment is one triplet; rate_index past the end:
    OUT_OF_RANGE), CLOCK_RATE_SET (sync; rounding bits 3:2 down / up /
    closest; an unsupported rate or async: INVALID_PARAMETERS /
    NOT_SUPPORTED), CLOCK_RATE_GET, CLOCK_CONFIG_SET/GET (enable bits 1:0;
    extended configurations: INVALID_PARAMETERS), CLOCK_RATE_NOTIFY ->
    CLOCK_RATE_CHANGED (message 0: agent, clock, rate low, rate high) when
    a clock changes rate other than by the agent's own CLOCK_RATE_SET
    (§4.6.4.1: cpu_clk following the performance level).
  Reset domain 0x16, v3.1 (§4.8): three domains
      0 "eth0"   latency 100 us, notifications
      1 "usb"    latency unknown, notifications
      2 "secure" owned by another agent: RESET DENIED, no notifications
    RESET_DOMAIN_ATTRIBUTES, RESET (synchronous; autonomous, or explicit
    assert / de-assert; async: NOT_SUPPORTED; reset_state architectural
    COLD_RESET 0 or IMPLEMENTATION defined 0..1, others
    INVALID_PARAMETERS), RESET_NOTIFY -> RESET_ISSUED (message 0: agent,
    domain, reset_state) on every autonomous reset and every assert.
  Voltage domain 0x17, v2.1 (§4.9): two domains, synchronous level set
      0 "vdd_cpu" 800..1000 mV step 50 mV as 5 discrete levels, 900 mV
      1 "vdd_io"  segment 1.7..3.3 V step 100 mV, 3.3 V
    VOLTAGE_DOMAIN_ATTRIBUTES, VOLTAGE_DESCRIBE_LEVELS, VOLTAGE_CONFIG_SET
    /GET (architectural OFF 0x0 / ON 0x7), VOLTAGE_LEVEL_SET (an
    unsupported level: INVALID_PARAMETERS; async: NOT_SUPPORTED) /GET.
  Power capping 0x18, v2.0 (§4.10): mW, PAI 1..100 ms step 1 ms
      0 "soc" caps 1000..10000 step 100, cap 8000; power = cpu + gpu + 500
      1 "cpu" caps 500..5000 step 50, cap 4000, parent soc; power = the
               cpu level's power + 100
    POWERCAP_DOMAIN_ATTRIBUTES, POWERCAP_CAP_GET/SET (0 disables; outside
    the range or off the step: INVALID_PARAMETERS; async: NOT_SUPPORTED),
    POWERCAP_PAI_GET/SET, POWERCAP_MEASUREMENTS_GET, POWERCAP_CAP_NOTIFY ->
    POWERCAP_CAP_CHANGED (message 0: agent, domain, cap, pai) when the
    platform changes a cap (§4.10.5.1: not for the agent's own set),
    POWERCAP_MEASUREMENTS_NOTIFY -> POWERCAP_MEASUREMENTS_CHANGED (message
    1: agent 0, domain, power) when a new measurement is outside the band.
  System power management 0x12, v2.1 (§4.4), OSPM-system view, the agent
    being the OSPM of a non-PSCI system: PROTOCOL_ATTRIBUTES 0,
    PROTOCOL_MESSAGE_ATTRIBUTES of SYSTEM_POWER_STATE_SET: warm reset yes,
    suspend no.  SYSTEM_POWER_STATE_SET {flags (bit 0 graceful),
    system_state}: shutdown 0, cold reset 1, warm reset 2 are accepted and
    logged (the virtual platform cannot power or reset QEMU itself: the
    agent falls through to its next mechanism); power-up 3 and suspend 4
    NOT_SUPPORTED, other states INVALID_PARAMETERS.  A forceful shutdown
    makes SYSTEM_POWER_STATE_GET report shutdown (0), else power-up (3).
    SYSTEM_POWER_STATE_NOTIFY (off after every device reset) ->
    SYSTEM_POWER_STATE_NOTIFIER (message 0: agent_id 0, flags 1 graceful,
    system_state, timeout: 10000 ms for a shutdown, else 0) when the
    request file SYSREQ (polled every 20 ms while notifications are on)
    appears holding "shutdown", "reboot" (cold reset) or "warm-reset"; the
    file is removed as the request is sent.
  Pin control 0x19, v1.0 (§4.11): six pins, two groups, three functions
      pins   0 pin_uart_tx  1 pin_uart_rx  2 pin_i2c_scl  3 pin_i2c_sda
             4 pin_gpio_expander_irq (extended name: PINCTRL_NAME_GET)
             5 pin_secure_key (held by another agent: REQUEST and
               SETTINGS_CONFIGURE answer IN_USE)
      groups 0 grp_uart {0, 1}  1 grp_i2c {2, 3}
      functions 0 f_uart {grp_uart}  1 f_i2c {grp_i2c}
             2 f_gpio (GPIO, pin-only) {pins 0..4}
    Every pin has the Table 24 config types bias-disable 2, bias-pull-up 4
    (ohms), bias-pull-down 6 (ohms), drive-strength 10 (2000, 4000, 8000 or
    12000 uA), input-mode 12, input-value 14 (read only: the output value
    when output-mode is on, else 1 with a pull-up), output-mode 17,
    output-value 18; a pull-up, a pull-down and bias-disable exclude each
    other.  Initially grp_uart selects f_uart (tx an output driven high, rx
    pulled up 10 kOhm), the i2c pins are pulled up 4.7 kOhm without a
    function and pin 4 selects f_gpio.  PINCTRL_ATTRIBUTES (upper 16 id
    bits ignored), PINCTRL_LIST_ASSOCIATIONS (at most 3 ids per reply,
    ascending; index past the end INVALID_PARAMETERS),
    PINCTRL_SETTINGS_GET (one type, all types with skip_configs, at most 6
    per reply, or the function only; a group reports the types on which
    its pins agree and the function they share, else 0xFFFFFFFF),
    PINCTRL_SETTINGS_CONFIGURE (configs strictly ascending by type;
    validated as a whole before any is applied; a group configures each of
    its pins; a function must list the group, or be pin-only and list the
    pin; 0xFFFFFFFF selects none), PINCTRL_REQUEST / PINCTRL_RELEASE
    (exclusive control; releasing what the agent does not hold
    INVALID_PARAMETERS), PINCTRL_NAME_GET (64-byte name).
    PINCTRL_SET_PERMISSIONS is not implemented.
  Platform policy (the cross-protocol effects the notifications report,
  agent 0 = the platform, 1 = this agent): a child cap above its parent's
  is lowered to it; the cpu cap bounds the cpu domain's maximum level (the
  highest whose power + 100 fits), the effective limits being the agent's
  within the platform's; a level outside new limits is moved into them;
  the cpu level sets cpu_clk to the level's frequency.

Every command, notification and the token sequence are logged on stdout
("scmi_backend: ..."); the final summary line counts commands, error
statuses, notifications delivered and dropped, and reports whether the
driver's tokens advanced by one (mod 1024) on every command.

Costs: a command is O(params + response); a sample is O(sensors x trip
points); event delivery O(1) per notification; a pin control command
O(pins of the group x config types).

usage: scmi_backend.py SOCKET [SYSREQ]
"""

import collections
import math
import os
import struct
import sys
import time

import vhost_user as vu

P2A_CHANNELS = 0

SUCCESS = 0
NOT_SUPPORTED = -1
INVALID_PARAMETERS = -2
DENIED = -3
NOT_FOUND = -4
OUT_OF_RANGE = -5
PROTOCOL_ERROR = -10
IN_USE = -11
STATUS_NAMES = {0: "SUCCESS", -1: "NOT_SUPPORTED", -2: "INVALID_PARAMETERS",
                -3: "DENIED", -4: "NOT_FOUND", -5: "OUT_OF_RANGE",
                -10: "PROTOCOL_ERROR", -11: "IN_USE"}

BASE, POWER, SYSTEM, PERF, CLOCK, SENSOR, RESET, VOLTAGE, POWERCAP, PINCTRL = (
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19)
VERSIONS = {BASE: 0x20001, POWER: 0x30001, SYSTEM: 0x20001, PERF: 0x40000,
            CLOCK: 0x30000, SENSOR: 0x30001, RESET: 0x30001, VOLTAGE: 0x20001,
            POWERCAP: 0x20000, PINCTRL: 0x10000}
AGENT_PLATFORM = 0
AGENT_SELF = 1

PS_ON = 0x0
PS_OFF = 0x40000000
PS_RET = 0x1
ASYNC_DELAY = 0.030
SAMPLE = 0.005
PENDING_MAX = 64

# System power states (§4.4.2.5) and the request words of the SYSREQ file.
SYS_STATES = {0: "shutdown", 1: "cold_reset", 2: "warm_reset", 3: "power_up",
              4: "suspend"}
SYS_REQUESTS = {"shutdown": 0, "reboot": 1, "warm-reset": 2}
SYS_SHUTDOWN_TIMEOUT_MS = 10000
SYSREQ_POLL = 0.020

# Pin control (§4.11): selectors, the config types every pin has (Table 24)
# and the platform's page sizes.
SEL_PIN, SEL_GROUP, SEL_FUNCTION = 0, 1, 2
NO_FUNCTION = 0xFFFFFFFF
CFG_BIAS_DISABLE, CFG_PULL_UP, CFG_PULL_DOWN, CFG_DRIVE = 2, 4, 6, 10
CFG_INPUT_MODE, CFG_INPUT_VALUE, CFG_OUTPUT_MODE, CFG_OUTPUT_VALUE = 12, 14, 17, 18
PIN_CONFIGS = (CFG_BIAS_DISABLE, CFG_PULL_UP, CFG_PULL_DOWN, CFG_DRIVE,
               CFG_INPUT_MODE, CFG_INPUT_VALUE, CFG_OUTPUT_MODE, CFG_OUTPUT_VALUE)
CFG_BOOLEAN = {CFG_BIAS_DISABLE, CFG_INPUT_MODE, CFG_OUTPUT_MODE, CFG_OUTPUT_VALUE}
DRIVE_STRENGTHS = {2000, 4000, 8000, 12000}
ASSOC_PAGE = 3
CONFIG_PAGE = 6


class Reply(Exception):
    """A non-SUCCESS status for the command being handled."""

    def __init__(self, status):
        self.status = status


def need(params, n):
    if len(params) < n:
        raise Reply(PROTOCOL_ERROR)
    return struct.unpack_from(f"<{n // 4}I", params)


def name16(s):
    return s.encode().ljust(16, b"\0")


def exp5(e):
    return e & 0x1F


class Domain:
    def __init__(self, name, attrs, states):
        self.name = name
        self.attrs = attrs
        self.states = states
        self.state = PS_ON
        self.notify = False
        self.pending = None        # (state, due)


class Sensor:
    def __init__(self, name, stype, exp, trip_points, value, timestamps=False):
        self.name = name
        self.stype = stype
        self.exp = exp
        self.trip_points = trip_points
        self.value = value
        self.timestamps = timestamps
        self.enabled = True
        self.ts_on = False
        self.notify = False
        self.trips = [(0, 0)] * trip_points    # (ev_ctrl, value)
        self.prev = None

    def descriptor(self, index):
        low = self.trip_points
        if self.timestamps:
            low |= 1 << 9 | exp5(-6) << 10
        high = exp5(self.exp) << 11 | self.stype
        return struct.pack("<III", index, low, high) + name16(self.name)

    def armed(self):
        return self.notify and any(c for c, _ in self.trips)


class Clock:
    def __init__(self, name, rate, rates=None, segment=None, notify=True,
                 restricted=False, delay=0):
        self.name = name
        self.rate = rate
        self.rates = rates          # discrete rates, or None for a segment
        self.segment = segment      # (lowest, highest, step)
        self.notify_ok = notify
        self.restricted = restricted
        self.delay = delay
        self.enabled = True
        self.notify = False

    def supported(self, rate):
        if self.rates is not None:
            return rate in self.rates
        lo, hi, step = self.segment
        return lo <= rate <= hi and (rate - lo) % step == 0

    def rounded(self, rate, mode):
        """mode 0 down, 1 up, 2 closest; None when no rate qualifies."""
        if self.rates is not None:
            cands = self.rates
        else:
            lo, hi, step = self.segment
            if rate < lo or rate > hi:
                cands = [lo, hi]
            else:
                k = (rate - lo) // step
                cands = [lo + k * step, min(hi, lo + (k + 1) * step)]
        if mode == 0:
            below = [r for r in cands if r <= rate]
            return max(below) if below else None
        if mode == 1:
            above = [r for r in cands if r >= rate]
            return min(above) if above else None
        return min(cands, key=lambda r: (abs(r - rate), r))


class PerfDomain:
    def __init__(self, name, levels, level, set_limits, sustained, clock=None):
        self.name = name
        self.levels = levels        # (perf, power mW, latency us, kHz)
        self.level = level
        self.set_limits = set_limits
        self.sustained = sustained  # (kHz, level)
        self.clock = clock
        self.amax, self.amin = levels[-1][0], levels[0][0]
        self.pmax = levels[-1][0]
        self.notify_limits = False
        self.notify_level = False

    def limits(self):
        top = min(self.amax, self.pmax)
        return top, min(self.amin, top)

    def entry(self, perf):
        return next(e for e in self.levels if e[0] == perf)


class ResetDomain:
    def __init__(self, name, latency, notify, allowed=True):
        self.name = name
        self.latency = latency
        self.notify_ok = notify
        self.allowed = allowed
        self.notify = False
        self.asserted = False


class VoltDomain:
    def __init__(self, name, level, levels=None, segment=None):
        self.name = name
        self.level = level
        self.levels = levels
        self.segment = segment
        self.mode = 0x7

    def supported(self, uv):
        if self.levels is not None:
            return uv in self.levels
        lo, hi, step = self.segment
        return lo <= uv <= hi and (uv - lo) % step == 0


class CapDomain:
    def __init__(self, name, caps, cap, sustainable, parent):
        self.name = name
        self.caps = caps            # (min, max, step)
        self.cap = cap
        self.sustainable = sustainable
        self.parent = parent
        self.pai = 10000
        self.notify = False
        self.band = None            # (low, high) with measurement notify

    def valid(self, cap):
        lo, hi, step = self.caps
        return cap == 0 or (lo <= cap <= hi and (cap - lo) % step == 0)


class Pin:
    def __init__(self, name, function=NO_FUNCTION, pull_up=0, output=None,
                 owner=None):
        self.name = name
        self.function = function
        self.owner = owner          # None, AGENT_SELF or "other"
        self.cfg = {CFG_BIAS_DISABLE: 0, CFG_PULL_UP: pull_up, CFG_PULL_DOWN: 0,
                    CFG_DRIVE: 4000, CFG_INPUT_MODE: int(output is None),
                    CFG_OUTPUT_MODE: int(output is not None),
                    CFG_OUTPUT_VALUE: output or 0}

    def config(self, ctype):
        if ctype == CFG_INPUT_VALUE:
            if self.cfg[CFG_OUTPUT_MODE]:
                return self.cfg[CFG_OUTPUT_VALUE]
            return int(self.cfg[CFG_PULL_UP] > 0)
        return self.cfg[ctype]


class PinFunction:
    def __init__(self, name, groups=(), pins=(), gpio=False):
        self.name = name
        self.groups = list(groups)
        self.pins = list(pins)      # a pin-only (single-pin) function
        self.gpio = gpio


PAI_RANGE = (1000, 100000, 1000)


def triangle(t):
    phase = t % 1.0
    frac = phase * 2 if phase < 0.5 else 2 - phase * 2
    return 25000 + round(40000 * frac)


class Scmi(vu.Device):
    features = 1 << P2A_CHANNELS
    num_queues = 2

    def __init__(self, sysreq=None):
        self.t0 = time.monotonic()
        self.sysreq = sysreq
        self.held = collections.deque()
        self.pending = collections.deque()
        self.commands = 0
        self.errors = 0
        self.delivered = 0
        self.dropped = 0
        self.last_token = None
        self.token_breaks = 0
        self.wraps = 0
        self.next_sample = 0.0
        self.init_state()

    def init_state(self):
        self.clocks = [
            Clock("cpu_clk", 1_200_000_000,
                  rates=[400_000_000, 800_000_000, 1_200_000_000, 1_600_000_000],
                  restricted=True),
            Clock("uart_clk", 48_000_000, segment=(1_000_000, 100_000_000, 1_000_000),
                  delay=10),
            Clock("gpu_clk", 500_000_000,
                  rates=[100_000_000 * k for k in range(1, 21)], notify=False, delay=50),
        ]
        self.perf = [
            PerfDomain("cpu", [(100, 200, 50, 400000), (200, 450, 50, 800000),
                               (300, 800, 60, 1200000), (400, 1300, 80, 1600000)],
                       300, True, (1200000, 300), clock=0),
            PerfDomain("gpu", [(100 * k, 150 * k, 100, 200000 * k) for k in range(1, 9)],
                       400, False, (800000, 400)),
        ]
        self.resets = [
            ResetDomain("eth0", 100, True),
            ResetDomain("usb", 0xFFFFFFFF, True),
            ResetDomain("secure", 0xFFFFFFFF, False, allowed=False),
        ]
        self.volts = [
            VoltDomain("vdd_cpu", 900000, levels=[800000, 850000, 900000, 950000, 1000000]),
            VoltDomain("vdd_io", 3300000, segment=(1700000, 3300000, 100000)),
        ]
        self.caps = [
            CapDomain("soc", (1000, 10000, 100), 8000, 6000, 0xFFFFFFFF),
            CapDomain("cpu", (500, 5000, 50), 4000, 3000, 0),
        ]
        self.domains = [
            Domain("gpu", 1 << 31 | 1 << 30 | 1 << 29, {PS_ON, PS_OFF, PS_RET}),
            Domain("dsp", 1 << 31 | 1 << 29, {PS_ON, PS_OFF}),
            Domain("aon", 0, {PS_ON}),
        ]
        self.sensors = [
            Sensor("soc_temp", 2, -3, 2, triangle, timestamps=True),
            Sensor("gpu_temp", 2, -3, 1,
                   lambda t: 48000 + round(2000 * math.sin(2 * math.pi * t / 3))),
            Sensor("vdd_cpu", 5, -3, 0, lambda t: 900),
            Sensor("cpu_power", 7, -3, 0,
                   lambda t: 1500 + round(500 * math.sin(math.pi * t))),
            Sensor("fan0", 19, 0, 0, lambda t: 2400),
            Sensor("outdoor", 2, -3, 0, lambda t: -12500),
        ]
        self.sys_notify = False
        self.sys_state = 3
        self.next_sysreq = 0.0
        self.pins = [
            Pin("pin_uart_tx", function=0, output=1),
            Pin("pin_uart_rx", function=0, pull_up=10000),
            Pin("pin_i2c_scl", pull_up=4700),
            Pin("pin_i2c_sda", pull_up=4700),
            Pin("pin_gpio_expander_irq", function=2, pull_up=10000),
            Pin("pin_secure_key", owner="other"),
        ]
        self.groups = [("grp_uart", [0, 1]), ("grp_i2c", [2, 3])]
        self.functions = [
            PinFunction("f_uart", groups=[0]),
            PinFunction("f_i2c", groups=[1]),
            PinFunction("f_gpio", pins=[0, 1, 2, 3, 4], gpio=True),
        ]

    def log(self, msg):
        print(f"scmi_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    def now(self):
        return time.monotonic() - self.t0

    @property
    def p2a(self):
        return self.backend.has_feature(P2A_CHANNELS)

    @vu.serialized
    def reset(self):
        self.log("device reset")
        self.held.clear()
        self.pending.clear()
        self.init_state()

    # ---- virtqueues ----

    @vu.serialized
    def started(self, q):
        if q.index == 1:
            # Buffers of an earlier ring incarnation are gone.
            self.held.clear()
        self.kick(q)

    @vu.serialized
    def kick(self, q):
        if q.index == 0:
            done = []
            while (chain := q.pop()) is not None:
                done.append((chain, self.command(chain)))
            if done:
                old = q.used_idx
                q.push_many(done)
                q.notify(old)
        else:
            while (chain := q.pop()) is not None:
                self.held.append(chain)
            self.flush()

    def send(self, proto, msg, payload, what):
        hdr = msg | 3 << 8 | proto << 10
        self.pending.append((struct.pack("<I", hdr) + payload, what))
        if len(self.pending) > PENDING_MAX:
            _, lost = self.pending.popleft()
            self.dropped += 1
            self.log(f"notification dropped (queue full): {lost}")
        self.flush()

    def flush(self):
        q = self.backend.queues[1]
        if not q.active:
            return
        sent = []
        while self.pending and self.held:
            data, what = self.pending.popleft()
            chain = self.held.popleft()
            if chain.write_len < len(data):
                self.dropped += 1
                self.log(f"notification dropped (buffer of {chain.write_len} bytes): {what}")
                sent.append((chain, 0))
                continue
            sent.append((chain, chain.write(data)))
            self.delivered += 1
            self.log(f"notify {what}")
        if sent:
            old = q.used_idx
            q.push_many(sent)
            q.notify(old)

    # ---- timers ----

    @vu.serialized
    def timeout(self):
        due = [d.pending[1] for d in self.domains if d.pending]
        if any(s.armed() for s in self.sensors):
            due.append(self.next_sample)
        if self.sysreq_armed():
            due.append(self.next_sysreq)
        if not due:
            return None
        return max(0.0, min(due) - self.now())

    @vu.serialized
    def tick(self):
        t = self.now()
        for i, d in enumerate(self.domains):
            if d.pending and d.pending[1] <= t:
                state = d.pending[0]
                d.pending = None
                self.set_state(i, d, state, "async")
        if t >= self.next_sample:
            self.next_sample = t + SAMPLE
            for i, s in enumerate(self.sensors):
                if s.armed():
                    self.sample(i, s, t)
        if self.sysreq_armed() and t >= self.next_sysreq:
            self.next_sysreq = t + SYSREQ_POLL
            self.sysreq_poll()

    def sample(self, i, s, t):
        v = s.value(t)
        prev, s.prev = s.prev, v
        if prev is None or not s.enabled:
            return
        for tp, (ctrl, level) in enumerate(s.trips):
            up = prev < level <= v and ctrl & 1
            down = prev > level >= v and ctrl & 2
            if up or down:
                desc = (1 << 16 if up else 0) | tp
                self.send(SENSOR, 0, struct.pack("<III", 0, i, desc),
                          f"SENSOR_TRIP_POINT_EVENT sensor={i} tp={tp} "
                          f"dir={'up' if up else 'down'} level={level} "
                          f"prev={prev} value={v}")

    # ---- commands ----

    def command(self, chain):
        req = chain.read()
        if len(req) < 4 or chain.write_len < 8:
            self.log(f"malformed cmdq buffer ({len(req)} readable, {chain.write_len} writable)")
            return 0
        hdr, = struct.unpack_from("<I", req)
        msg, mtype, proto, token = hdr & 0xFF, hdr >> 8 & 3, hdr >> 10 & 0xFF, hdr >> 18 & 0x3FF
        self.commands += 1
        if self.last_token is not None:
            if token != (self.last_token + 1) % 1024:
                self.token_breaks += 1
                self.log(f"token {token} after {self.last_token}")
            elif token == 0:
                self.wraps += 1
                self.log(f"token wrapped to 0 after {self.commands} commands")
        self.last_token = token
        room = chain.write_len - 8
        try:
            if hdr >> 28 or mtype != 0:
                raise Reply(PROTOCOL_ERROR)
            ret = self.dispatch(proto, msg, req[4:], room)
            status = SUCCESS
        except Reply as r:
            status, ret = r.status, b""
        if status != SUCCESS:
            self.errors += 1
        self.log(f"cmd proto={proto:#x} msg={msg:#x} token={token} "
                 f"status={STATUS_NAMES[status]} ret={len(ret)}")
        return chain.write(struct.pack("<Ii", hdr, status) + ret)

    def dispatch(self, proto, msg, params, room):
        handler = {BASE: self.base, POWER: self.power, SYSTEM: self.system_cmd,
                   SENSOR: self.sensor, PERF: self.perf_cmd, CLOCK: self.clock_cmd,
                   RESET: self.reset_cmd, VOLTAGE: self.voltage_cmd,
                   POWERCAP: self.powercap_cmd, PINCTRL: self.pinctrl_cmd}.get(proto)
        if handler is None:
            raise Reply(NOT_SUPPORTED)
        if msg == 0x0:
            return struct.pack("<I", VERSIONS[proto])
        if msg == 0x2:
            mid, = need(params, 4)
            if proto == SYSTEM and mid == 0x5 and not self.p2a:
                raise Reply(NOT_SUPPORTED)
            if mid not in self.implemented(proto):
                raise Reply(NOT_FOUND)
            # SYSTEM_POWER_STATE_SET: bit 31 warm reset, bit 30 suspend.
            attrs = 1 << 31 if proto == SYSTEM and mid == 0x3 else 0
            return struct.pack("<I", attrs)
        if msg == 0x10:
            version, = need(params, 4)
            if version != VERSIONS[proto]:
                raise Reply(NOT_SUPPORTED)
            return b""
        if msg not in self.implemented(proto):
            raise Reply(NOT_SUPPORTED)
        return handler(msg, params, room)

    def implemented(self, proto):
        if proto == BASE:
            return {0, 1, 2, 3, 4, 5, 6, 0x10}
        if proto == POWER:
            return {0, 1, 2, 3, 4, 5, 0x10} | ({6} if self.p2a else set())
        notify = self.p2a
        if proto == SYSTEM:
            return {0, 1, 2, 3, 4, 0x10} | ({5} if notify else set())
        if proto == PERF:
            return {0, 1, 2, 3, 4, 5, 6, 7, 8, 0x10} | ({9, 0xA} if notify else set())
        if proto == CLOCK:
            return {0, 1, 2, 3, 4, 5, 6, 7, 0xB, 0x10} | ({9} if notify else set())
        if proto == RESET:
            return {0, 1, 2, 3, 4, 0x10} | ({5} if notify else set())
        if proto == VOLTAGE:
            return {0, 1, 2, 3, 4, 5, 6, 7, 8, 0x10}
        if proto == POWERCAP:
            return {0, 1, 2, 3, 4, 5, 6, 7, 9, 0x10} | ({0xA, 0xB} if notify else set())
        if proto == PINCTRL:
            return {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0x10}
        return {0, 1, 2, 3, 5, 6, 9, 0xA, 0x10} | ({4} if self.p2a else set())

    def base(self, msg, params, room):
        protocols = [POWER, SYSTEM, PERF, CLOCK, SENSOR, RESET, VOLTAGE, POWERCAP,
                     PINCTRL]
        if msg == 0x1:
            return struct.pack("<I", 0 << 8 | len(protocols))
        if msg == 0x3:
            return name16("Ring0")
        if msg == 0x4:
            return name16("vhost-user")
        if msg == 0x5:
            return struct.pack("<I", 0x00010000)
        skip, = need(params, 4)
        if skip > len(protocols):
            raise Reply(INVALID_PARAMETERS)
        fit = max(0, room - 4) // 4 * 4
        ids = protocols[skip:skip + fit]
        words = bytearray(4 * ((len(ids) + 3) // 4))
        words[:len(ids)] = bytes(ids)
        return struct.pack("<I", len(ids)) + bytes(words)

    # Power domain management.

    def domain(self, ident):
        if ident >= len(self.domains):
            raise Reply(NOT_FOUND)
        return self.domains[ident]

    def set_state(self, i, d, state, how):
        old, d.state = d.state, state
        self.log(f"power domain {i} {how} {old:#x} -> {state:#x}")
        if old != state and d.notify:
            self.send(POWER, 0, struct.pack("<III", 0, i, state),
                      f"POWER_STATE_CHANGED domain={i} state={state:#x}")

    def power(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<IIII", len(self.domains), 0, 0, 0)
        if msg == 0x3:
            ident, = need(params, 4)
            d = self.domain(ident & 0xFFFF)
            return struct.pack("<I", d.attrs) + name16(d.name)
        if msg == 0x4:
            flags, ident, state = need(params, 12)
            d = self.domain(ident)
            if flags & ~1:
                raise Reply(INVALID_PARAMETERS)
            if not d.attrs & (1 << 29 | 1 << 30):
                raise Reply(DENIED)
            if flags & 1 and not d.attrs & 1 << 30:
                raise Reply(NOT_SUPPORTED)
            if state not in d.states:
                raise Reply(INVALID_PARAMETERS)
            if flags & 1:
                d.pending = (state, self.now() + ASYNC_DELAY)
                self.log(f"power domain {ident} async -> {state:#x} scheduled")
            else:
                d.pending = None
                self.set_state(ident, d, state, "sync")
            return b""
        if msg == 0x5:
            ident, = need(params, 4)
            return struct.pack("<I", self.domain(ident).state)
        ident, enable = need(params, 8)
        d = self.domain(ident)
        if enable & ~1:
            raise Reply(INVALID_PARAMETERS)
        if not d.attrs & 1 << 31:
            raise Reply(NOT_SUPPORTED)
        d.notify = bool(enable)
        self.log(f"power domain {ident} notifications {'on' if enable else 'off'}")
        return b""

    # Sensor management.

    def sensor_at(self, ident):
        if ident >= len(self.sensors):
            raise Reply(NOT_FOUND)
        return self.sensors[ident]

    def sensor(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<IIII", len(self.sensors), 0, 0, 0)
        if msg == 0x3:
            index, = need(params, 4)
            if index >= len(self.sensors):
                raise Reply(INVALID_PARAMETERS)
            n = min(len(self.sensors) - index, max(0, room - 4) // 28)
            remaining = len(self.sensors) - index - n
            self.log(f"SENSOR_DESCRIPTION_GET index={index} returned={n} remaining={remaining}")
            out = struct.pack("<I", remaining << 16 | n)
            for i in range(index, index + n):
                out += self.sensors[i].descriptor(i)
            return out
        if msg == 0x4:
            ident, control = need(params, 8)
            s = self.sensor_at(ident)
            if control & ~1:
                raise Reply(INVALID_PARAMETERS)
            if not s.trip_points:
                raise Reply(NOT_SUPPORTED)
            s.notify = bool(control)
            s.prev = None
            self.log(f"sensor {ident} trip point notifications {'on' if control else 'off'}")
            return b""
        if msg == 0x5:
            ident, ev, low, high = need(params, 16)
            s = self.sensor_at(ident)
            if not s.trip_points:
                raise Reply(NOT_SUPPORTED)
            tp = ev >> 4 & 0xFF
            if ev & ~0xFF3 or tp >= s.trip_points:
                raise Reply(INVALID_PARAMETERS)
            level = struct.unpack("<q", struct.pack("<II", low, high))[0]
            s.trips[tp] = (ev & 3, level)
            s.prev = None
            self.log(f"sensor {ident} trip point {tp} control={ev & 3} level={level}")
            return b""
        if msg == 0x6:
            ident, flags = need(params, 8)
            s = self.sensor_at(ident)
            if flags & ~1:
                raise Reply(INVALID_PARAMETERS)
            if flags & 1:
                raise Reply(NOT_SUPPORTED)
            if not s.enabled:
                raise Reply(PROTOCOL_ERROR)
            t = self.now()
            ts = round(t * 1e6) if s.ts_on else 0
            return struct.pack("<qQ", s.value(t), ts)
        if msg == 0x9:
            ident, = need(params, 4)
            s = self.sensor_at(ident)
            return struct.pack("<I", 5 << 16 | exp5(-3) << 11 | s.ts_on << 1 | s.enabled)
        ident, config = need(params, 8)
        s = self.sensor_at(ident)
        if config & 0x1FC:
            raise Reply(INVALID_PARAMETERS)
        interval = config >> 11
        if interval and interval != (5 << 5 | exp5(-3)):
            raise Reply(NOT_SUPPORTED)
        if config & 2 and not s.timestamps:
            raise Reply(NOT_SUPPORTED)
        s.enabled = bool(config & 1)
        s.ts_on = bool(config & 2)
        s.prev = None
        self.log(f"sensor {ident} config enabled={int(s.enabled)} timestamps={int(s.ts_on)}")
        return b""

    # Paged descriptions: as many fixed-size entries as the response holds.

    def page(self, entries, index, room, size, what):
        if index >= len(entries):
            raise Reply(OUT_OF_RANGE)
        n = min(len(entries) - index, max(0, room - 4) // size)
        remaining = len(entries) - index - n
        self.log(f"{what} index={index} returned={n} remaining={remaining}")
        return n, remaining

    def at(self, items, ident):
        if ident >= len(items):
            raise Reply(NOT_FOUND)
        return items[ident]

    # Platform policy (see the module header).

    def platform(self):
        soc, cpu = self.caps
        if soc.cap and cpu.cap > soc.cap:
            lo, _, step = cpu.caps
            new = max(lo, lo + (soc.cap - lo) // step * step)
            self.log(f"powercap domain 1 cap {cpu.cap} -> {new} (platform: parent cap {soc.cap})")
            cpu.cap = new
            if cpu.notify:
                self.send(POWERCAP, 0, struct.pack("<IIII", AGENT_PLATFORM, 1, cpu.cap, cpu.pai),
                          f"POWERCAP_CAP_CHANGED agent=0 domain=1 cap={cpu.cap} pai={cpu.pai}")
        d = self.perf[0]
        fit = [e[0] for e in d.levels if not cpu.cap or e[1] + 100 <= cpu.cap]
        pmax = fit[-1] if fit else d.levels[0][0]
        if pmax != d.pmax:
            before = d.limits()
            d.pmax = pmax
            self.log(f"perf domain 0 platform max {pmax} (cpu cap {cpu.cap})")
            self.limits_changed(0, d, before, AGENT_PLATFORM)

    def limits_changed(self, i, d, before, agent):
        top, bottom = d.limits()
        if (top, bottom) != before:
            self.log(f"perf domain {i} limits {before[1]}-{before[0]} -> {bottom}-{top}")
            if d.notify_limits:
                self.send(PERF, 0, struct.pack("<IIII", agent, i, top, bottom),
                          f"PERFORMANCE_LIMITS_CHANGED agent={agent} domain={i} max={top} min={bottom}")
        if not bottom <= d.level <= top:
            self.set_level(i, d, min(max(d.level, bottom), top), agent)

    def set_level(self, i, d, level, agent):
        old, d.level = d.level, level
        if old == level:
            return
        self.log(f"perf domain {i} level {old} -> {level} (agent {agent})")
        if d.notify_level:
            self.send(PERF, 1, struct.pack("<III", agent, i, level),
                      f"PERFORMANCE_LEVEL_CHANGED agent={agent} domain={i} level={level}")
        if d.clock is not None:
            self.clock_rate(d.clock, d.entry(level)[3] * 1000, AGENT_PLATFORM)
        self.measure_check()

    def clock_rate(self, i, rate, agent):
        c = self.clocks[i]
        old, c.rate = c.rate, rate
        self.log(f"clock {i} rate {old} -> {rate} (agent {agent})")
        if old != rate and c.notify and agent != AGENT_SELF:
            self.send(CLOCK, 0, struct.pack("<IIQ", agent, i, rate),
                      f"CLOCK_RATE_CHANGED agent={agent} clock={i} rate={rate}")

    def power_of(self, i):
        cpu = self.perf[0].entry(self.perf[0].level)[1] + 100
        if i == 1:
            return cpu
        return cpu + self.perf[1].entry(self.perf[1].level)[1] + 500

    def measure_check(self):
        for i, c in enumerate(self.caps):
            if c.band is None:
                continue
            p = self.power_of(i)
            if not c.band[0] <= p <= c.band[1]:
                self.send(POWERCAP, 1, struct.pack("<III", AGENT_PLATFORM, i, p),
                          f"POWERCAP_MEASUREMENTS_CHANGED domain={i} power={p}")

    def notify_flag(self, params, supported):
        ident, enable = need(params, 8)
        if enable & ~1:
            raise Reply(INVALID_PARAMETERS)
        if not supported:
            raise Reply(NOT_SUPPORTED)
        return ident, bool(enable)

    # Performance domain management.

    def perf_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<IIII", 1 << 16 | len(self.perf), 0, 0, 0)
        ident, = need(params, 4)
        d = self.at(self.perf, ident)
        if msg == 0x3:
            attrs = (d.set_limits << 31 | 1 << 30 | 1 << 29 | 1 << 28)
            return struct.pack("<IIII", attrs, 0, *d.sustained) + name16(d.name)
        if msg == 0x4:
            _, skip = need(params, 8)
            n, rem = self.page(d.levels, skip, room, 20, f"PERFORMANCE_DESCRIBE_LEVELS domain={ident}")
            out = struct.pack("<I", rem << 16 | n)
            for k in range(skip, skip + n):
                perf, power, lat, khz = d.levels[k]
                out += struct.pack("<IIIII", perf, power, lat, khz, k)
            return out
        if msg == 0x5:
            _, top, bottom = need(params, 12)
            if not d.set_limits:
                raise Reply(DENIED)
            values = [e[0] for e in d.levels]
            if (not top and not bottom) or any(v and not values[0] <= v <= values[-1]
                                               for v in (top, bottom)):
                raise Reply(OUT_OF_RANGE)
            before = d.limits()
            d.amax = top or d.amax
            d.amin = bottom or d.amin
            if d.amin > d.amax:
                d.amax, d.amin = before
                raise Reply(OUT_OF_RANGE)
            self.limits_changed(ident, d, before, AGENT_SELF)
            return b""
        if msg == 0x6:
            return struct.pack("<II", *d.limits())
        if msg == 0x7:
            _, level = need(params, 8)
            if level not in [e[0] for e in d.levels]:
                raise Reply(INVALID_PARAMETERS)
            top, bottom = d.limits()
            if not bottom <= level <= top:
                raise Reply(OUT_OF_RANGE)
            self.set_level(ident, d, level, AGENT_SELF)
            return b""
        if msg == 0x8:
            return struct.pack("<I", d.level)
        _, on = self.notify_flag(params, True)
        if msg == 0x9:
            d.notify_limits = on
        else:
            d.notify_level = on
        self.log(f"perf domain {ident} {'limits' if msg == 0x9 else 'level'} "
                 f"notifications {'on' if on else 'off'}")
        return b""

    # Clock management.

    def clock_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<I", len(self.clocks))
        if msg == 0x5:
            flags, ident, lo, hi = need(params, 16)
            c = self.at(self.clocks, ident)
            if flags & ~0xF:
                raise Reply(INVALID_PARAMETERS)
            if flags & 1:
                raise Reply(NOT_SUPPORTED)
            if c.restricted:
                raise Reply(DENIED)
            rate = hi << 32 | lo
            mode = 2 if flags & 8 else flags >> 2 & 1
            new = rate if c.supported(rate) else c.rounded(rate, mode)
            if new is None:
                raise Reply(INVALID_PARAMETERS)
            self.clock_rate(ident, new, AGENT_SELF)
            return b""
        ident, = need(params, 4)
        c = self.at(self.clocks, ident)
        if msg == 0x3:
            attrs = c.notify_ok << 31 | c.restricted << 1 | c.enabled
            return struct.pack("<I", attrs) + name16(c.name) + struct.pack("<I", c.delay)
        if msg == 0x4:
            _, index = need(params, 8)
            if c.rates is None:
                if index:
                    raise Reply(OUT_OF_RANGE)
                self.log(f"CLOCK_DESCRIBE_RATES clock={ident} segment")
                return struct.pack("<IQQQ", 1 << 12 | 3, *c.segment)
            n, rem = self.page(c.rates, index, room, 8, f"CLOCK_DESCRIBE_RATES clock={ident}")
            return struct.pack("<I", rem << 16 | n) + b"".join(
                struct.pack("<Q", r) for r in c.rates[index:index + n])
        if msg == 0x6:
            return struct.pack("<Q", c.rate)
        if msg == 0x7:
            _, attrs, _ = need(params, 12)
            if attrs & ~3 or attrs & 3 > 1:
                raise Reply(INVALID_PARAMETERS)
            c.enabled = bool(attrs & 1)
            self.log(f"clock {ident} {'enabled' if c.enabled else 'disabled'}")
            return b""
        if msg == 0xB:
            _, flags = need(params, 8)
            if flags & 0xFF:
                raise Reply(INVALID_PARAMETERS)
            return struct.pack("<III", 0, int(c.enabled), 0)
        _, on = self.notify_flag(params, c.notify_ok)
        c.notify = on
        self.log(f"clock {ident} rate notifications {'on' if on else 'off'}")
        return b""

    # Reset domain management.

    def reset_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<I", len(self.resets))
        ident, = need(params, 4)
        d = self.at(self.resets, ident)
        if msg == 0x3:
            return struct.pack("<II", d.notify_ok << 30, d.latency) + name16(d.name)
        if msg == 0x4:
            _, flags, state = need(params, 12)
            if flags & ~7 or state & 0x7FFFFFFF > (1 if state >> 31 else 0):
                raise Reply(INVALID_PARAMETERS)
            if flags & 1 and flags & 4:
                raise Reply(NOT_SUPPORTED)
            if not d.allowed:
                raise Reply(DENIED)
            if flags & 1:
                self.log(f"reset domain {ident} autonomous reset state={state:#x}")
                issued = True
            else:
                d.asserted = bool(flags & 2)
                self.log(f"reset domain {ident} {'asserted' if d.asserted else 'de-asserted'} "
                         f"state={state:#x}")
                issued = d.asserted
            if issued and d.notify:
                self.send(RESET, 0, struct.pack("<III", AGENT_SELF, ident, state),
                          f"RESET_ISSUED agent=1 domain={ident} state={state:#x}")
            return b""
        _, on = self.notify_flag(params, d.notify_ok)
        d.notify = on
        self.log(f"reset domain {ident} notifications {'on' if on else 'off'}")
        return b""

    # Voltage domain management.

    def voltage_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<I", len(self.volts))
        ident, = need(params, 4)
        d = self.at(self.volts, ident & 0xFFFF if msg == 0x3 else ident)
        if msg == 0x3:
            return struct.pack("<I", 0) + name16(d.name)
        if msg == 0x4:
            _, index = need(params, 8)
            if d.levels is None:
                if index:
                    raise Reply(OUT_OF_RANGE)
                self.log(f"VOLTAGE_DESCRIBE_LEVELS domain={ident} segment")
                return struct.pack("<Iiii", 1 << 12 | 3, *d.segment)
            n, rem = self.page(d.levels, index, room, 4, f"VOLTAGE_DESCRIBE_LEVELS domain={ident}")
            return struct.pack("<I", rem << 16 | n) + b"".join(
                struct.pack("<i", v) for v in d.levels[index:index + n])
        if msg == 0x5:
            _, config = need(params, 8)
            if config & ~0xF or config not in (0x0, 0x7):
                raise Reply(INVALID_PARAMETERS)
            d.mode = config
            self.log(f"voltage domain {ident} mode {config:#x}")
            return b""
        if msg == 0x6:
            return struct.pack("<I", d.mode)
        if msg == 0x7:
            _, flags, level = need(params, 12)
            if flags & ~1:
                raise Reply(INVALID_PARAMETERS)
            if flags & 1:
                raise Reply(NOT_SUPPORTED)
            uv = struct.unpack("<i", struct.pack("<I", level))[0]
            if not d.supported(uv):
                raise Reply(INVALID_PARAMETERS)
            self.log(f"voltage domain {ident} level {d.level} -> {uv}")
            d.level = uv
            return b""
        return struct.pack("<i", d.level)

    # Power capping and monitoring.

    def powercap_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<I", len(self.caps))
        ident, = need(params, 4)
        d = self.at(self.caps, ident & 0xFFFF if msg == 0x3 else ident)
        if msg == 0x3:
            attrs = (1 << 31 | 1 << 30 | 1 << 27 | 1 << 26 | 1 << 25 | 2 << 23)
            return (struct.pack("<I", attrs) + name16(d.name)
                    + struct.pack("<IIIIIIIII", *PAI_RANGE, *d.caps, d.sustainable, 100, d.parent))
        if msg == 0x4:
            return struct.pack("<I", d.cap)
        if msg == 0x5:
            _, flags, cap = need(params, 12)
            if flags & ~3:
                raise Reply(INVALID_PARAMETERS)
            if flags & 2:
                raise Reply(NOT_SUPPORTED)
            if not d.valid(cap):
                raise Reply(INVALID_PARAMETERS)
            self.log(f"powercap domain {ident} cap {d.cap} -> {cap}")
            d.cap = cap
            self.platform()
            return b""
        if msg == 0x6:
            return struct.pack("<I", d.pai)
        if msg == 0x7:
            _, flags, pai = need(params, 12)
            lo, hi, step = PAI_RANGE
            if flags or not lo <= pai <= hi or (pai - lo) % step:
                raise Reply(INVALID_PARAMETERS)
            self.log(f"powercap domain {ident} pai {d.pai} -> {pai}")
            d.pai = pai
            return b""
        if msg == 0x9:
            return struct.pack("<II", self.power_of(ident), d.pai)
        if msg == 0xA:
            _, on = self.notify_flag(params, True)
            d.notify = on
            self.log(f"powercap domain {ident} cap notifications {'on' if on else 'off'}")
            return b""
        _, enable, low, high = need(params, 16)
        if enable & ~1 or (enable and low > high):
            raise Reply(INVALID_PARAMETERS)
        d.band = (low, high) if enable else None
        self.log(f"powercap domain {ident} measurement band "
                 f"{f'{low}-{high}' if enable else 'off'}")
        return b""

    # System power management (§4.4).

    def sysreq_armed(self):
        return self.sysreq is not None and self.sys_notify

    def sysreq_poll(self):
        try:
            with open(self.sysreq) as f:
                word = f.read().strip()
        except FileNotFoundError:
            return
        os.unlink(self.sysreq)
        state = SYS_REQUESTS.get(word)
        if state is None:
            self.log(f"sysreq: unknown request {word!r}")
            return
        timeout = SYS_SHUTDOWN_TIMEOUT_MS if state == 0 else 0
        self.send(SYSTEM, 0, struct.pack("<IIII", AGENT_PLATFORM, 1, state, timeout),
                  f"SYSTEM_POWER_STATE_NOTIFIER agent={AGENT_PLATFORM} graceful "
                  f"state={SYS_STATES[state]} timeout={timeout}")

    def system_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<I", 0)
        if msg == 0x3:
            flags, state = need(params, 8)
            if flags & ~1:
                raise Reply(INVALID_PARAMETERS)
            if state in (3, 4):
                raise Reply(NOT_SUPPORTED)
            if state not in SYS_STATES:
                raise Reply(INVALID_PARAMETERS)
            how = "graceful" if flags & 1 else "forceful"
            self.log(f"SYSTEM_POWER_STATE_SET agent={AGENT_SELF} "
                     f"state={SYS_STATES[state]} {how}")
            if state == 0 and not flags & 1:
                self.sys_state = 0
            return b""
        if msg == 0x4:
            return struct.pack("<I", self.sys_state)
        enable, = need(params, 4)
        if enable & ~1:
            raise Reply(INVALID_PARAMETERS)
        self.sys_notify = bool(enable)
        self.next_sysreq = self.now()
        self.log(f"system power notifications {'on' if enable else 'off'}")
        return b""

    # Pin control (§4.11).  Identifiers keep their low 16 bits.

    @staticmethod
    def pc_selector(flags, allowed):
        sel = flags & 3
        if flags & ~3 or sel not in allowed:
            raise Reply(INVALID_PARAMETERS)
        return sel

    def pc_members(self, ident, sel):
        if sel == SEL_PIN:
            self.at(self.pins, ident)
            return [ident]
        return self.at(self.groups, ident)[1]

    def pc_name(self, ident, sel):
        if sel == SEL_GROUP:
            return self.at(self.groups, ident)[0]
        return self.at(self.pins if sel == SEL_PIN else self.functions, ident).name

    def pc_common(self, members):
        """The config values every pin of `members` shares, by type."""
        out = {}
        for t in PIN_CONFIGS:
            values = {self.pins[p].config(t) for p in members}
            if len(values) == 1:
                out[t] = values.pop()
        return out

    @staticmethod
    def pc_apply(pin, ctype, value):
        pin.cfg[ctype] = value
        others = {CFG_PULL_UP: (CFG_PULL_DOWN, CFG_BIAS_DISABLE),
                  CFG_PULL_DOWN: (CFG_PULL_UP, CFG_BIAS_DISABLE),
                  CFG_BIAS_DISABLE: (CFG_PULL_UP, CFG_PULL_DOWN)}.get(ctype, ())
        if value:
            for t in others:
                pin.cfg[t] = 0

    def pinctrl_cmd(self, msg, params, room):
        if msg == 0x1:
            return struct.pack("<II", len(self.groups) << 16 | len(self.pins),
                               len(self.functions))
        if msg in (0x3, 0x9):
            ident, flags = need(params, 8)
            sel = self.pc_selector(flags, (SEL_PIN, SEL_GROUP, SEL_FUNCTION))
            ident &= 0xFFFF
            name = self.pc_name(ident, sel)
            if msg == 0x9:
                return struct.pack("<I", 0) + name.encode().ljust(64, b"\0")
            extra = 0
            if sel == SEL_PIN:
                count = 1
            elif sel == SEL_GROUP:
                count = len(self.groups[ident][1])
            else:
                f = self.functions[ident]
                count = len(f.pins) if f.pins else len(f.groups)
                extra = f.gpio << 17 | bool(f.pins) << 16
            ext = len(name) >= 16
            return struct.pack("<I", ext << 31 | extra | count) + name16(name[:15] if ext else name)
        if msg == 0x4:
            ident, flags, index = need(params, 12)
            sel = self.pc_selector(flags, (SEL_GROUP, SEL_FUNCTION))
            ident &= 0xFFFF
            if sel == SEL_GROUP:
                ids, what = self.at(self.groups, ident)[1], f"group={ident}"
            else:
                f = self.at(self.functions, ident)
                ids, what = f.pins or f.groups, f"function={ident}"
            if index >= len(ids):
                raise Reply(INVALID_PARAMETERS)
            n = min(len(ids) - index, ASSOC_PAGE, max(0, room - 4) // 2)
            remaining = len(ids) - index - n
            self.log(f"PINCTRL_LIST_ASSOCIATIONS {what} index={index} returned={n} "
                     f"remaining={remaining}")
            body = struct.pack(f"<{n}H", *ids[index:index + n])
            return struct.pack("<I", remaining << 16 | n) + body + bytes(-len(body) % 4)
        if msg == 0x5:
            ident, attrs = need(params, 8)
            ident &= 0xFFFF
            flag, sel = attrs >> 18 & 3, attrs >> 16 & 3
            if attrs >> 20 or flag == 3 or sel > SEL_GROUP:
                raise Reply(INVALID_PARAMETERS)
            members = self.pc_members(ident, sel)
            cfgs = self.pc_common(members)
            funcs = {self.pins[p].function for p in members}
            func = funcs.pop() if len(funcs) == 1 else NO_FUNCTION
            if flag == 2:
                return struct.pack("<II", func, 0)
            if flag == 0:
                ctype = attrs & 0xFF
                if ctype not in cfgs:
                    raise Reply(NOT_SUPPORTED)
                return struct.pack("<IIII", func, 1, ctype, cfgs[ctype])
            skip, types = attrs >> 8 & 0xFF, sorted(cfgs)
            if skip > len(types):
                raise Reply(INVALID_PARAMETERS)
            n = min(len(types) - skip, CONFIG_PAGE, max(0, room - 8) // 8)
            remaining = len(types) - skip - n
            kind = "pin" if sel == SEL_PIN else "group"
            self.log(f"PINCTRL_SETTINGS_GET {kind}={ident} skip={skip} returned={n} "
                     f"remaining={remaining}")
            out = struct.pack("<II", func, remaining << 24 | n)
            for t in types[skip:skip + n]:
                out += struct.pack("<II", t, cfgs[t])
            return out
        if msg == 0x6:
            ident, func, attrs = need(params, 12)
            ident &= 0xFFFF
            n, sel, fvalid = attrs >> 2 & 0xFF, attrs & 3, attrs >> 10 & 1
            if attrs >> 11 or sel > SEL_GROUP or (n == 0 and not fvalid):
                raise Reply(INVALID_PARAMETERS)
            words = need(params, 12 + 8 * n)[3:]
            configs = list(zip(words[0::2], words[1::2], strict=True))
            members = self.pc_members(ident, sel)
            if any(self.pins[p].owner == "other" for p in members):
                raise Reply(IN_USE)
            prev = -1
            for t, v in configs:
                if t >> 8 or t <= prev or t == CFG_INPUT_VALUE:
                    raise Reply(INVALID_PARAMETERS)
                prev = t
                if t not in PIN_CONFIGS:
                    raise Reply(NOT_SUPPORTED)
                if (t in CFG_BOOLEAN and v > 1) or (t == CFG_DRIVE and v not in DRIVE_STRENGTHS):
                    raise Reply(INVALID_PARAMETERS)
            if fvalid and func != NO_FUNCTION:
                if func >= len(self.functions):
                    raise Reply(INVALID_PARAMETERS)
                f = self.functions[func]
                if ident not in (f.groups if sel == SEL_GROUP else f.pins):
                    raise Reply(INVALID_PARAMETERS)
            for p in members:
                for t, v in configs:
                    self.pc_apply(self.pins[p], t, v)
                if fvalid:
                    self.pins[p].function = func
            kind = "pin" if sel == SEL_PIN else "group"
            fn = f" function={func:#x}" if fvalid else ""
            cs = "".join(f" {t}:{v}" for t, v in configs)
            self.log(f"PINCTRL_SETTINGS_CONFIGURE {kind}={ident}{fn} configs={n}{cs}")
            return b""
        ident, flags = need(params, 8)
        sel = self.pc_selector(flags, (SEL_PIN, SEL_GROUP))
        ident &= 0xFFFF
        members = self.pc_members(ident, sel)
        owners = {self.pins[p].owner for p in members}
        if msg == 0x7:
            if "other" in owners:
                raise Reply(IN_USE)
            owner = AGENT_SELF
        else:
            if owners != {AGENT_SELF}:
                raise Reply(INVALID_PARAMETERS)
            owner = None
        for p in members:
            self.pins[p].owner = owner
        kind = "pin" if sel == SEL_PIN else "group"
        self.log(f"PINCTRL_{'REQUEST' if msg == 0x7 else 'RELEASE'} {kind}={ident}")
        return b""

    def summary(self):
        tokens = "sequential" if self.token_breaks == 0 else f"{self.token_breaks} breaks"
        self.log(f"summary commands={self.commands} errors={self.errors} "
                 f"notifications={self.delivered} dropped={self.dropped} "
                 f"tokens={tokens} wraps={self.wraps}")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__.rsplit("usage: ", 1)[1])
    dev = Scmi(sys.argv[2] if len(sys.argv) == 3 else None)
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.summary()


if __name__ == "__main__":
    main()
