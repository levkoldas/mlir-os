#!/usr/bin/env python3
"""Drive QEMU's virtio-mouse through QMP for test_vinputio_relptr.

Waits for the guest's "VINPUT REL READY" line in the boot log, then sends
ten input-send-event calls (QEMU ends each with EV_SYN SYN_REPORT, so each
is one packet on the virtio-mouse eventq):

  rel x +7 y -3; rel x +5; btn left down; btn right down;
  btn left up + right up; btn middle down; btn wheel-up down (twice);
  btn wheel-down down; rel x -20 y +10

QEMU's virtio-mouse turns wheel-up / wheel-down presses into REL_WHEEL +1
/ -1 (its wheel axis).  A driver summing the packets ends at x -8, y 7,
wheel +1, buttons BTN_MIDDLE, 10 packets.  Prints "qmp_rel: sent 10
packets" and waits until QEMU exits.  QEMU routes relative events to the
first registered input handler taking them, so the case turns the i8042
PS/2 mouse off.

Usage: qmp_rel.py QMP_SOCKET BOOT_LOG
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qmp import Qmp

MARKER = "VINPUT REL READY"
VERDICT = re.compile(r"TESTS (PASSED|FAILED)")


def rel(**axes):
    return [{"type": "rel", "data": {"axis": a, "value": v}} for a, v in axes.items()]


def btn(name, down):
    return {"type": "btn", "data": {"down": down, "button": name}}


PACKETS = [
    rel(x=7, y=-3),
    rel(x=5),
    [btn("left", True)],
    [btn("right", True)],
    [btn("left", False), btn("right", False)],
    [btn("middle", True)],
    [btn("wheel-up", True)],
    [btn("wheel-up", True)],
    [btn("wheel-down", True)],
    rel(x=-20, y=10),
]


def main():
    qmp, log = sys.argv[1:3]
    q = Qmp(qmp, 60)
    for line in q.follow_log(log):
        if MARKER in line:
            break
        if VERDICT.match(line):
            print("qmp_rel: the guest never asked for input")
            return 1
    else:
        print("qmp_rel: QEMU exited before VINPUT REL READY")
        return 1
    for events in PACKETS:
        q.call("input-send-event", events=events)
    print(f"qmp_rel: sent {len(PACKETS)} packets", flush=True)
    q.wait_closed()
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
