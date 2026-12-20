#!/usr/bin/env python3
"""Inject input through QEMU's QMP socket on the guest's request (vinput).

The `vinput` verify case boots the test image with a virtio keyboard,
tablet and mouse and a virtio-gpu.  The guest tests
(guest/test/virtio/vinputio_test.mlir) print "VINPUT STEP <name>" on the
serial console; this helper follows the boot log and answers each with the
frames of that step: one input-send-event command per frame (QEMU closes
each with SYN_REPORT), 20 ms apart; a number in a step's frame list is a
pause of that many seconds (a key held).  Keys go to the virtio keyboard,
absolute moves to the tablet, relative moves and buttons to the mouse
(QEMU routes each event kind to the most recently activated handler that
takes it).

"VINPUT CURSOR <x> <y>" (test_vinputio_cursor, the compositor showing the
pointer cursor at display position x, y) makes it check the device's
cursor: the compositor draws it with the virtio-gpu cursor queue, which a
screendump does not show, so QEMU traces every cursor command
(virtio_gpu_update_cursor: "scanout S, x X, y Y, update|move, res R") to
TRACE_LOG and the last one must be at (x, y) on scanout 0 after an update
that showed a cursor resource (R not 0).

Usage: qmp_input.py QMP_SOCKET BOOT_LOG TRACE_LOG
Exit status 0 when QEMU exited after every request was served and the
cursor check (which must have been requested) passed.
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp

FRAME_GAP = 0.02


def key(name, down):
    return {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": name}}}


def tap(name):
    return [[key(name, True)], [key(name, False)]]


def absolute(x, y):
    return [{"type": "abs", "data": {"axis": "x", "value": x}},
            {"type": "abs", "data": {"axis": "y", "value": y}}]


def rel(dx, dy):
    events = []
    if dx:
        events.append({"type": "rel", "data": {"axis": "x", "value": dx}})
    if dy:
        events.append({"type": "rel", "data": {"axis": "y", "value": dy}})
    return events


def btn(name, down):
    return [{"type": "btn", "data": {"down": down, "button": name}}]


def dead(qcode, shift=False):
    """AltGr (+ shift) + qcode: a dead key of the guest's keymap."""
    frames = [[key("shift", True)]] if shift else []
    frames += [[key("alt_r", True)]] + tap(qcode) + [[key("alt_r", False)]]
    if shift:
        frames += [[key("shift", False)]]
    return frames


STEPS = {
    # 'a', then shift + 'a'.
    "keys": tap("a") + [[key("shift", True)]] + tap("a") + [[key("shift", False)]],
    # Two absolute positions.
    "tablet": [absolute(100, 200), absolute(3000, 500)],
    # Coalescing: 5 motion frames, left down, 3 motion frames, left up, two
    # wheel-up frames, a motion frame, a wheel-up frame (14 frames).
    "mouse": [rel(3, 2)] * 5 + [btn("left", True)] + [rel(4, 0)] * 3
    + [btn("left", False), btn("wheel-up", True), btn("wheel-up", True), rel(-1, 0),
       btn("wheel-up", True)],
    # é, ü, ` (20 frames).
    "compose": dead("apostrophe") + tap("e") + dead("apostrophe", True) + tap("u")
    + dead("grave_accent") + tap("spc"),
    "focus1": tap("q"),
    "focus2": tap("z"),
    "hold": [[key("shift_r", True)], [key("f1", True)]],
    "release": [[key("f1", False)], [key("shift_r", False)]],
    # 'a' held 0.9 s: QEMU sends the press and the release only; the
    # guest's seat repeats it meanwhile.
    "repeat": [[key("a", True)], 0.9, [key("a", False)]],
    # Ten motion frames for the cursor.
    "cursor": [rel(7, 5)] * 10,
}

STEP = re.compile(r"VINPUT STEP (\w+)$")
CURSOR = re.compile(r"VINPUT CURSOR (\d+) (\d+)$")
VERDICT = re.compile(r"TESTS (PASSED|FAILED)")


CURSOR_TRACE = re.compile(
    r"virtio_gpu_update_cursor scanout (\d+), x (-?\d+), y (-?\d+), (\w+), res 0x([0-9a-f]+)")


def check_cursor(trace, x, y):
    cmds = CURSOR_TRACE.findall(open(trace, errors="replace").read())
    shown = any(kind == "update" and int(res, 16) != 0 for _, _, _, kind, res in cmds)
    last = cmds[-1] if cmds else None
    ok = (shown and last is not None and int(last[0]) == 0
          and (int(last[1]), int(last[2])) == (x, y))
    print(f"qmp_input: cursor at ({x}, {y}): {len(cmds)} cursor commands, "
          f"shown {shown}, last {last}: {'ok' if ok else 'MISMATCH'}")
    return ok


def main():
    sock, log, trace = sys.argv[1:4]
    ready(sock)
    q = Qmp(sock, 60)
    ok = True
    cursor_checked = False
    for line in q.follow_log(log):
        m = STEP.search(line)
        if m:
            name = m.group(1)
            frames = STEPS.get(name)
            if frames is None:
                print(f"qmp_input: unknown step {name}")
                ok = False
                continue
            sent = 0
            for events in frames:
                if isinstance(events, float):
                    time.sleep(events)
                    continue
                q.call("input-send-event", events=events)
                sent += 1
                time.sleep(FRAME_GAP)
            print(f"qmp_input: step {name}: {sent} frames sent")
            continue
        m = CURSOR.search(line)
        if m:
            ok &= check_cursor(trace, int(m.group(1)), int(m.group(2)))
            cursor_checked = True
            continue
        if VERDICT.match(line):
            break
    if not cursor_checked:
        print("qmp_input: the guest never asked for the cursor check")
        ok = False
    q.wait_closed()
    return 0 if ok else 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
