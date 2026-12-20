#!/usr/bin/env python3
"""Feed serial and keyboard input to the guest for test_input_merge.

The `uart-input` verify case boots the test image with COM1's stdin read
from a FIFO and a virtio keyboard tagged RING0MERGE.  This helper opens the
FIFO for writing (QEMU's end opens it for reading), connects to the QMP
socket and waits for the guest's "INPUT READY" line in the boot log; then it
writes "ring0" into the serial line, types k, e, y on the keyboard
(input-send-event key down/up) and writes "!" into the serial line, 300 ms
between the steps.  It keeps the FIFO open until QEMU exits.

Usage: input_feed.py FIFO QMP_SOCKET BOOT_LOG
Exit status 0 when the input was delivered and QEMU exited.
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp

MARKER = "INPUT READY"
VERDICT = re.compile(r"TESTS (PASSED|FAILED)")


def key(name, down):
    return {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": name}}}


def main():
    fifo, qmp, log = sys.argv[1:4]
    # QEMU opens the FIFO for reading only when it starts: ready first.
    ready(fifo, qmp)
    serial = os.open(fifo, os.O_WRONLY)
    q = Qmp(qmp, 60)
    for line in q.follow_log(log):
        if MARKER in line:
            break
        if VERDICT.match(line):
            print("input_feed: the guest never asked for input")
            return 1
    else:
        print("input_feed: QEMU exited before INPUT READY")
        return 1
    os.write(serial, b"ring0")
    time.sleep(0.3)
    for name in ("k", "e", "y"):
        q.call("input-send-event", events=[key(name, True)])
        q.call("input-send-event", events=[key(name, False)])
        time.sleep(0.05)
    time.sleep(0.3)
    os.write(serial, b"!")
    print("input_feed: sent 'ring0' (serial), 'key' (keyboard), '!' (serial)")
    # QEMU closes the QMP socket when it exits.
    q.wait_closed()
    os.close(serial)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
