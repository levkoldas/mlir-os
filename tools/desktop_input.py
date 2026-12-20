#!/usr/bin/env python3
"""Drive the desktop over QMP and check its held frame (verify case desktop).

The `desktop` case boots the test image with a virtio keyboard, a virtio
tablet and a virtio-gpu.  test_desktop_input
(guest/test/desktop/desktop_test.mlir) prints requests on the serial
console and this helper answers each through QEMU's QMP socket, one
input-send-event command per frame (QEMU closes each with SYN_REPORT),
20 ms apart (as tools/qmp_input.py):

  DESKTOP KEYS <combo>    a key chord of COMBOS: Super (meta_l) held
                          around a tap of the key
  DESKTOP TYPE <text>     taps of the keys of text (lower-case letters,
                          digits, space and - . / |: each its QEMU qcode,
                          Shift held around shifted characters)
  DESKTOP HOLD <tag>      the frame the guest holds after "<tag>:
                          presented WxH sha256 HEX" (the chrome's
                          scenario): checked like "<tag>: held" below
  DESKTOP CLICK x y w h   the tablet to display pixel (x, y) of a w x h
                          display (QEMU's absolute axes span 0..32767 over
                          the display; the guest scales the device's range
                          back, so the round trip lands within a pixel),
                          then a left click
  DESKTOP MOVE x y w h    the tablet to display pixel (x, y) as for
                          CLICK, without a click (one jump: no position
                          in between)

"TAG: held" (after "TAG: presented WxH sha256 HEX", the compositor's
report of the frame the guest holds 3 s; TAG "desktop" from
test_desktop_input, "launcher" and "viewer" from
guest/test/desktop/launcherui_test.mlir, "lock" from test_lock_input in
guest/test/desktop/lock_test.mlir, "monitor" from test_monitor_input in
guest/test/desktop/monitor_test.mlir, "shellwin" from test_shellwin_input in
guest/test/desktop/shellwin_test.mlir) makes it take a screendump of device
gpu0 through QMP (screendump, PPM) and compare against the newest report
of that tag, waiting for one newer than the last hold of the tag compared
(a tag is held more than once, and its report may reach the log after
"held"): the dump must be W x H
and its pixels, reordered to B, G, R, 0 per pixel, must hash to HEX
(tools/screendump_check.py's rule).

Usage: desktop_input.py QMP_SOCKET BOOT_LOG OUTPUT_PPM
Exit status 0 when QEMU exited after every request was served, every
held frame matched and the desktop's frame was among them.
"""
import hashlib
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
from qmp import Qmp
from screendump_check import presented, read_ppm, rgb_to_bgr0

FRAME_GAP = 0.02
REPORT_POLLS = 25       # 2.5 s of the guest's 3 s hold
REPORT_POLL_GAP = 0.1
ABS_MAX = 32767


def key(name, down):
    return {"type": "key", "data": {"down": down, "key": {"type": "qcode", "data": name}}}


def chord(mod, name):
    return [[key(mod, True)], [key(name, True)], [key(name, False)], [key(mod, False)]]


def tap(name):
    return [[key(name, True)], [key(name, False)]]


# Super chords for the hub's bindings, the launcher (Super + Space) and the
# lock screen (Super + L); plain taps drive the launcher, the viewer window
# and the greeter.
COMBOS = {
    "super_return": chord("meta_l", "ret"),
    "super_1": chord("meta_l", "1"),
    "super_2": chord("meta_l", "2"),
    "super_q": chord("meta_l", "q"),
    "super_l": chord("meta_l", "l"),
    "super_space": chord("meta_l", "spc"),
    "ret": tap("ret"),
    "esc": tap("esc"),
    "f": tap("f"),
    "1": tap("1"),
    "super_m": chord("meta_l", "m"),
    "up": tap("up"),
    "ctrl_c": chord("ctrl", "c"),
    # Shell window (test_shellwin_session): keypad Enter runs a line.
    "kp_enter": tap("kp_enter"),
    # Chrome (guest/test/desktop/chrome_test.mlir test_ui_chrome): the
    # OSD's volume keys, the dock's Super + D.
    "volume_up": tap("volumeup"),
    "volume_down": tap("volumedown"),
    "mute": tap("audiomute"),
    "super_d": chord("meta_l", "d"),
}

# Characters DESKTOP TYPE can send: their QEMU qcode and whether Shift is
# held around the tap (US layout).
TYPED = {" ": ("spc", False), "|": ("backslash", True), "-": ("minus", False),
         ".": ("dot", False), "/": ("slash", False)}
TYPED.update({c: (c, False) for c in "abcdefghijklmnopqrstuvwxyz0123456789"})


def typed(text):
    """Taps of text's keys, or None when a character is not in TYPED."""
    frames = []
    for ch in text:
        if ch not in TYPED:
            return None
        code, shifted = TYPED[ch]
        if shifted:
            frames.append([key("shift", True)])
        frames += tap(code)
        if shifted:
            frames.append([key("shift", False)])
    return frames


def move(x, y, w, h):
    ax = (x * ABS_MAX + (w - 1) // 2) // (w - 1)
    ay = (y * ABS_MAX + (h - 1) // 2) // (h - 1)
    return [[{"type": "abs", "data": {"axis": "x", "value": ax}},
             {"type": "abs", "data": {"axis": "y", "value": ay}}]]


def click(x, y, w, h):
    return move(x, y, w, h) + [
        [{"type": "btn", "data": {"down": True, "button": "left"}}],
        [{"type": "btn", "data": {"down": False, "button": "left"}}]]


KEYS = re.compile(r"DESKTOP KEYS (\w+)$")
TYPE = re.compile(r"DESKTOP TYPE (.+)$")
CLICK = re.compile(r"DESKTOP CLICK (\d+) (\d+) (\d+) (\d+)$")
MOVE = re.compile(r"DESKTOP MOVE (\d+) (\d+) (\d+) (\d+)$")
HELD = re.compile(r"^(\w+): held$")
# "DESKTOP HOLD <tag>" (the chrome's scenario): the same check for the
# frame held after "<tag>: presented ...".
HOLD = re.compile(r"DESKTOP HOLD (\w+)$")
VERDICT = re.compile(r"TESTS (PASSED|FAILED)")


def send(q, frames):
    for events in frames:
        q.call("input-send-event", events=events)
        time.sleep(FRAME_GAP)


def check_frame(q, log, out, tag, used):
    # The report follows the frame it describes, which a loaded host may
    # render after "held": wait for a report of the tag newer than the one
    # the last hold of the tag compared (a tag is held more than once),
    # while the guest holds the frame, and compare the newest.
    seen = used.get(tag, 0)
    found = []
    for _ in range(REPORT_POLLS):
        found = presented(tag).findall(open(log, "rb").read())
        if len(found) > seen:
            break
        time.sleep(REPORT_POLL_GAP)
    if len(found) <= seen:
        print(f"desktop_input: {tag} held without a new {tag} report")
        return False
    used[tag] = len(found)
    w, h, want = int(found[-1][0]), int(found[-1][1]), found[-1][2].decode()
    if os.path.exists(out):
        os.unlink(out)
    q.call("screendump", filename=os.path.abspath(out), device="gpu0", format="ppm")
    gw, gh, rgb = read_ppm(out)
    got = hashlib.sha256(rgb_to_bgr0(rgb)).hexdigest()
    ok = (gw, gh) == (w, h) and got == want
    print(f"desktop_input: {tag} screendump {gw}x{gh} sha256 {got}, guest {w}x{h} {want}: "
          f"{'ok' if ok else 'MISMATCH'}")
    return ok


def main():
    sock, log, out = sys.argv[1:4]
    ready(sock)
    q = Qmp(sock, 60)
    ok = True
    checked = False
    used = {}
    for line in q.follow_log(log):
        m = KEYS.search(line)
        if m:
            frames = COMBOS.get(m.group(1))
            if frames is None:
                print(f"desktop_input: unknown combo {m.group(1)}")
                ok = False
                continue
            send(q, frames)
            print(f"desktop_input: keys {m.group(1)}")
            continue
        m = TYPE.search(line)
        if m:
            frames = typed(m.group(1))
            if frames is None:
                print(f"desktop_input: cannot type {m.group(1)!r}")
                ok = False
                continue
            send(q, frames)
            print(f"desktop_input: typed {m.group(1)!r}")
            continue
        m = CLICK.search(line)
        if m:
            x, y, w, h = (int(v) for v in m.groups())
            send(q, click(x, y, w, h))
            print(f"desktop_input: click {x} {y} on {w}x{h}")
            continue
        m = MOVE.search(line)
        if m:
            x, y, w, h = (int(v) for v in m.groups())
            send(q, move(x, y, w, h))
            print(f"desktop_input: move {x} {y} on {w}x{h}")
            continue
        m = HELD.search(line)
        if m:
            ok &= check_frame(q, log, out, m.group(1), used)
            checked |= m.group(1) == "desktop"
            continue
        m = HOLD.search(line)
        if m:
            ok &= check_frame(q, log, out, m.group(1), used)
            print(f"desktop_input: held {m.group(1)}")
            continue
        if VERDICT.match(line):
            break
    if not checked:
        print("desktop_input: the guest never held the desktop frame")
        ok = False
    q.wait_closed()
    return 0 if ok else 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
