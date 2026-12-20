#!/usr/bin/env python3
"""Open the system monitor in the production image (verify case monitor).

The `monitor` case boots build/out/os.elf with a virtio keyboard, a
virtio tablet, a virtio-gpu, a store disk and COM1 read from a FIFO.
Once the desktop reported its first settled frame ("desktop: presented
..."), this helper unlocks the boot greeter with Return and types Super +
M through QMP (input-send-event, one frame per event, 20 ms apart; Super +
M again every 2 s until the unlock landed) and waits for the monitor's
report of its first view ("monitor: presented WxH sha256 HEX", desktop/monitor.mlir).
It then takes a QMP screendump of gpu0, which must be W x H (the live
graphs update every second, so the pixels need not equal the reported
frame), and another 2.5 s later, which must differ from it (the
subscription delivers: at least the uptime changed), checks that the log names no
monitor failure ("monitor: not started", "monitor: subscribe failed",
"desktop: size failed for monitor", "desktop: window not opened:
monitor") and types `poweroff` on COM1.

Usage: monitor_drive.py QMP_SOCKET BOOT_LOG OUTPUT_PPM SERIAL_FIFO
Exit status 0 when every check passed (QEMU's own exit status is the
case's).
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from desktop_input import COMBOS, send
from hostpeer import ready
from qmp import Qmp
from screendump_check import presented, read_ppm

DESKTOP = presented("desktop")
MONITOR = presented("monitor")
FAILURES = re.compile(rb"^(monitor: not started|monitor: subscribe failed|"
                      rb"desktop: size failed for monitor|desktop: window not opened: monitor)",
                      re.M)
PROMPT = b"r0> "
# Super + M attempts after the greeter's Return, each waiting this long (s).
MONITOR_TRIES = 10
MONITOR_WAIT = 2


def wait_for(log, pattern, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = pattern.findall(open(log, "rb").read())
        if found:
            return found[-1]
        time.sleep(0.1)
    return None


def main():
    sock, log, out, fifo = sys.argv[1:5]
    ready(sock)
    # The boot opens COM1's FIFO for reading before QEMU starts: open the
    # writing end first (it blocks until then), then QMP.
    fd = os.open(fifo, os.O_WRONLY)
    q = Qmp(sock, 60)
    ok = True
    if wait_for(log, DESKTOP, 120) is None:
        print("monitor_drive: no desktop report")
        ok = False
    else:
        # The desktop presents the boot greeter first (no password is set
        # on the blank store: Return unlocks); Super + M reaches the
        # desktop once the unlock landed, so it is repeated until the
        # monitor reports (it only focuses an open monitor).
        send(q, COMBOS["ret"])
        print("monitor_drive: keys ret")
        rep = None
        for _ in range(MONITOR_TRIES):
            send(q, COMBOS["super_m"])
            print("monitor_drive: keys super_m")
            rep = wait_for(log, MONITOR, MONITOR_WAIT)
            if rep is not None:
                break
        if rep is None:
            print("monitor_drive: no monitor report")
            ok = False
        else:
            w, h = int(rep[0]), int(rep[1])
            if os.path.exists(out):
                os.unlink(out)
            q.call("screendump", filename=os.path.abspath(out), device="gpu0", format="ppm")
            gw, gh, first = read_ppm(out)
            good = (gw, gh) == (w, h)
            print(f"monitor_drive: monitor {w}x{h}, screendump {gw}x{gh}: "
                  f"{'ok' if good else 'MISMATCH'}")
            ok &= good
            # Live sampling: the uptime alone changes every second.
            time.sleep(2.5)
            os.unlink(out)
            q.call("screendump", filename=os.path.abspath(out), device="gpu0", format="ppm")
            _, _, later = read_ppm(out)
            live = later != first
            print(f"monitor_drive: live updates: {'ok' if live else 'NONE'}")
            ok &= live
    bad = FAILURES.findall(open(log, "rb").read())
    if bad:
        print("monitor_drive: " + ", ".join(b.decode() for b in bad))
        ok = False
    if wait_for(log, re.compile(re.escape(PROMPT)), 60) is None:
        print("monitor_drive: no shell prompt")
        ok = False
    os.write(fd, b"poweroff\r")
    q.wait_closed()
    return 0 if ok else 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
