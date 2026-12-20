#!/usr/bin/env python3
"""Compare QEMU screendumps of the guest's virtio-gpu scanout.

The mode names the line the guest prints while it holds a frame on
scanout 0 (the test image for 3 s):

  pattern  "GPU PATTERN 640x480" (test_gpu_scanout): the dump's RGB pixels
           must hash (SHA-256) like the pattern computed here: pixel (x, y)
           has R = x mod 256, G = y mod 256, B = 255 when bit 5 of x and of
           y differ, else 0.
  TAG      any other word: "TAG: presented WxH sha256 HEX", the
           compositor's report of a frame shown without animation or
           transient content such as the audio meter
           (render/compositor.mlir compositor_report: "scene", "stack"
           and "commit" from the compositor tests, "boot" and "desktop" (desktop_ready: the boot greeter
           over the wallpaper) from the production image,
           "screen" after the screen presenter (render/screen.mlir:
           `view` and test_render_view without the desktop), "video"
           after a windowed
           playback (media/player.mlir), "fullscreen" after a
           reported fullscreen frame): the dump must be W x H and its
           pixels, reordered to bytes B, G, R, 0 per pixel, must hash to
           HEX.  With --view-pattern WxH (screen) the printed digest must
           also be that of the expected frame: test_render_view's pattern
           image of that size (pixel (x, y) = R 2x, G 3y, B x xor y, each
           mod 256) centered (offset floor((W - w) / 2), floor((H - h) /
           2)) on black.  With --expect (fullscreen) the guest must also
           have printed "fullscreen: expect WxH sha256 HEX"
           (test_video_fullscreen's own render of the expected frame) with
           the same digest.  With --differs TAG2 the digest must differ
           from TAG2's latest printed one (the frame before a change: a
           report answered by a stale frame would repeat it).

The helper connects to the HMP monitor socket, waits for the mode's line in
the boot log, then takes PPM screendumps of the device until one matches
the latest such line or the guest prints its verdict ("TESTS ...").  The
line may appear more than once (each view image reports); only a dump
taken while the frame is held can match.

With --vnc SOCKET the frames come from QEMU's VNC server on that unix
socket instead of HMP screendump: a GL scanout (virtio-gpu-gl with
virglrenderer, displayed through egl-headless, which reads every frame
back into the console's surface for VNC) has no surface HMP screendump
can save ("Error: no surface").  The client speaks RFB 3.8 (security
None, shared), asks for 32-bit true colour (red shift 16, green 8, blue
0, little endian) and Raw rectangles, and requests one full
non-incremental update; the reassembled frame is checked like a dump and
written to OUTPUT_PPM.

A screendump stalls the guest's vCPUs while QEMU copies the frame (tens of
ms for 1280x800), so with --after REGEX no dump is taken before REGEX
matches a line of the boot log (e.g. once a real-time task has finished).

Usage: screendump_check.py MODE MONITOR_SOCKET BOOT_LOG OUTPUT_PPM [DEVICE_ID]
                           [--after REGEX] [--view-pattern WxH]
                           [--expect] [--differs TAG2] [--vnc VNC_SOCKET]
Exit status 0 when a dump matched.
"""
import hashlib
import os
import re
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready

VERDICT = re.compile(rb"^TESTS (PASSED|FAILED)", re.M)
PATTERN = re.compile(rb"^GPU PATTERN (640)x(480)$", re.M)


def presented(tag):
    """The report line of tag (compositor_report)."""
    return re.compile(re.escape(tag.encode()) + rb": presented (\d+)x(\d+) sha256 ([0-9a-f]{64})$", re.M)

EXPECT = re.compile(rb"fullscreen: expect (\d+)x(\d+) sha256 ([0-9a-f]{64})$", re.M)


def pattern_digest():
    rows = []
    for y in range(480):
        row = bytearray()
        for x in range(640):
            b = 255 if ((x >> 5) ^ (y >> 5)) & 1 else 0
            row += bytes((x & 255, y & 255, b))
        rows.append(bytes(row))
    return hashlib.sha256(b"".join(rows)).hexdigest()


def view_pattern_digest(w, h, iw, ih):
    """SHA-256 of the W x H frame (bytes B, G, R, 0) holding the iw x ih
    test pattern centered on black."""
    x0, y0 = (w - iw) // 2, (h - ih) // 2
    black = bytes(4 * w)
    rows = []
    for y in range(h):
        if y < y0 or y >= y0 + ih:
            rows.append(black)
            continue
        iy = y - y0
        row = bytearray(4 * w)
        for ix in range(iw):
            o = 4 * (x0 + ix)
            row[o:o + 4] = bytes(((ix ^ iy) & 255, (3 * iy) & 255, (2 * ix) & 255, 0))
        rows.append(bytes(row))
    return hashlib.sha256(b"".join(rows)).hexdigest()


def rgb_to_bgr0(rgb):
    out = bytearray(len(rgb) // 3 * 4)
    out[0::4] = rgb[2::3]
    out[1::4] = rgb[1::3]
    out[2::4] = rgb[0::3]
    return bytes(out)


def read_ppm(path):
    data = open(path, "rb").read()
    fields = []
    pos = 0
    while len(fields) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[pos:end])
        pos = end
    pos += 1
    if fields[0] != b"P6" or fields[3] != b"255":
        raise ValueError(f"unexpected PPM header {fields!r}")
    return int(fields[1]), int(fields[2]), data[pos:]


def connect(path, deadline):
    while True:
        try:
            s = socket.socket(socket.AF_UNIX)
            s.connect(path)
            return s
        except OSError:
            if time.monotonic() > deadline:
                raise RuntimeError(f"no monitor at {path}") from None
            time.sleep(0.1)


def until_prompt(s, deadline):
    buf = b""
    s.settimeout(0.5)
    while b"(qemu) " not in buf:
        if time.monotonic() > deadline:
            raise RuntimeError("monitor did not answer")
        try:
            chunk = s.recv(4096)
        except TimeoutError:
            continue
        if not chunk:
            raise RuntimeError("monitor closed")
        buf += chunk
    return buf


def dump(s, out, device):
    if os.path.exists(out):
        os.unlink(out)
    s.sendall(f"screendump {out} -f ppm {device}\n".encode())
    until_prompt(s, time.monotonic() + 10)
    if not os.path.exists(out):
        return None
    return read_ppm(out)


def vnc_dump(path, out):
    """One full frame from the VNC server at path (header): (w, h, RGB
    rows), also saved to out as a PPM."""
    from vnc_resize import handshake, recv_exact, set_encodings, ENC_RAW, ENC_DESKTOP_SIZE
    deadline = time.monotonic() + 20
    s = socket.socket(socket.AF_UNIX)
    s.connect(path)
    try:
        w, h = handshake(s, deadline)
        # SetPixelFormat: 32 bpp, depth 24, little endian, true colour,
        # max 255 each, shifts R 16, G 8, B 0.
        s.sendall(struct.pack(">BxxxBBBBHHHBBBxxx", 0, 32, 24, 0, 1,
                              255, 255, 255, 16, 8, 0))
        set_encodings(s, [ENC_RAW, ENC_DESKTOP_SIZE])
        s.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, w, h))
        frame = bytearray(w * h * 4)
        covered = 0
        while covered < w * h:
            kind = recv_exact(s, 1, deadline)[0]
            if kind == 2:  # Bell
                continue
            if kind == 3:  # ServerCutText
                (n,) = struct.unpack(">3xI", recv_exact(s, 7, deadline))
                recv_exact(s, n, deadline)
                continue
            if kind != 0:
                raise RuntimeError(f"vnc: unexpected server message {kind}")
            (n,) = struct.unpack(">xH", recv_exact(s, 3, deadline))
            for _ in range(n):
                x, y, rw, rh, enc = struct.unpack(">HHHHi", recv_exact(s, 12, deadline))
                if enc == ENC_DESKTOP_SIZE:
                    w, h = rw, rh
                    frame = bytearray(w * h * 4)
                    covered = 0
                    s.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, w, h))
                    continue
                if enc != ENC_RAW:
                    raise RuntimeError(f"vnc: unrequested encoding {enc}")
                data = recv_exact(s, rw * rh * 4, deadline)
                for row in range(rh):
                    o = ((y + row) * w + x) * 4
                    frame[o:o + rw * 4] = data[row * rw * 4:(row + 1) * rw * 4]
                covered += rw * rh
    finally:
        s.close()
    rgb = bytearray(w * h * 3)
    rgb[0::3] = frame[2::4]
    rgb[1::3] = frame[1::4]
    rgb[2::3] = frame[0::4]
    with open(out, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h) + rgb)
    return w, h, bytes(rgb)


def main():
    argv = sys.argv[1:]
    after = None
    if "--after" in argv:
        i = argv.index("--after")
        after = re.compile(argv[i + 1].encode(), re.M)
        del argv[i:i + 2]
    pattern = None
    if "--view-pattern" in argv:
        i = argv.index("--view-pattern")
        pattern = tuple(int(v) for v in argv[i + 1].split("x"))
        del argv[i:i + 2]
    expect_line = "--expect" in argv
    if expect_line:
        argv.remove("--expect")
    differs = None
    if "--differs" in argv:
        i = argv.index("--differs")
        differs = argv[i + 1]
        del argv[i:i + 2]
    vnc = None
    if "--vnc" in argv:
        i = argv.index("--vnc")
        vnc = argv[i + 1]
        del argv[i:i + 2]
    mode, mon, log, out = argv[0:4]
    ready(mon)
    device = argv[4] if len(argv) > 4 else "gpu0"
    if mode == "pattern":
        marker = PATTERN
        want_pattern = pattern_digest()
    elif re.fullmatch(r"[a-z]+", mode):
        marker = presented(mode)
    else:
        print(f"screendump: bad mode {mode}")
        return 2
    start = time.monotonic()
    s = connect(mon, start + 60)
    until_prompt(s, start + 70)
    # QEMU created the socket after run_boot truncated the log, so every
    # line seen from here on belongs to this boot.
    last = None
    while True:
        text = open(log, "rb").read()
        lines = marker.findall(text)
        if lines and (after is None or after.search(text)):
            w, h = int(lines[-1][0]), int(lines[-1][1])
            want = want_pattern if mode == "pattern" else lines[-1][2].decode()
            if pattern is not None:
                expect = view_pattern_digest(w, h, *pattern)
                if expect != want:
                    print(f"screendump: the guest's view digest {want} is not the "
                          f"{pattern[0]}x{pattern[1]} pattern frame's {expect}")
                    return 1
            if expect_line:
                exp = EXPECT.findall(text)
                if not exp:
                    print("screendump: the guest printed no expected fullscreen frame")
                    return 1
                ew, eh, ed = int(exp[-1][0]), int(exp[-1][1]), exp[-1][2].decode()
                if (ew, eh, ed) != (w, h, want):
                    print(f"screendump: the fullscreen frame {w}x{h} {want} is not the "
                          f"expected {ew}x{eh} {ed}")
                    return 1
            if differs is not None:
                prev = presented(differs).findall(text)
                if not prev:
                    print(f"screendump: the guest printed no {differs} frame before the {mode}")
                    return 1
                if prev[-1][2].decode() == want:
                    print(f"screendump: the {mode} digest {want} repeats the {differs} frame's")
                    return 1
            got = vnc_dump(vnc, out) if vnc else dump(s, out, device)
            if got is not None:
                gw, gh, pixels = got
                if mode != "pattern":
                    pixels = rgb_to_bgr0(pixels)
                digest = hashlib.sha256(pixels).hexdigest()
                if (gw, gh) == (w, h) and digest == want:
                    print(f"screendump: {gw}x{gh} sha256 {digest} matches the {mode}")
                    return 0
                last = f"{gw}x{gh} sha256 {digest}, want {w}x{h} {want}"
        if VERDICT.search(text):
            if not lines:
                print(f"screendump: the guest never showed the {mode}")
            else:
                print(f"screendump: no dump matched the {mode}; last {last}")
            return 1
        if time.monotonic() > start + 200:
            print(f"screendump: timed out waiting for the {mode}")
            return 1
        time.sleep(0.2)


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
