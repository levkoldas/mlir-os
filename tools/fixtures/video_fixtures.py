#!/usr/bin/env python3
"""Generates the video fixtures embedded in guest/test/media/*_test.mlir.

Usage: video_fixtures.py OUTDIR
Writes OUTDIR/{dispose.gif,mjpeg.avi,legacy.avi} and prints, per fixture,
its length, the MLIR string-literal escape and the expected values the
tests check (FNV-1a 64 over each composited/decoded frame's 0xAARRGGBB
words as little-endian bytes).

dispose.gif  16x12, 5 frames, NETSCAPE loop 3: every frame's LZW data comes
             from Pillow's GIF encoder (a single-frame P-mode save); the
             blocks around it are written here so that every disposal
             method (1, 2, 3, and 0 through a frame without a GCE),
             transparency, a local colour table and interlacing appear.
             Expected canvases follow GIF89a 23.c with disposal 2 clearing
             to transparent (browsers; Pillow fills an opaque palette
             colour and keeps a frame's disposal for a following frame
             without a GCE, so it agrees on frames 0-1 only).
mjpeg.avi    ffmpeg -f lavfi -i testsrc=size=64x48:rate=10 -frames:v 6
             -c:v mjpeg -f avi (OpenDML-capable AVI 1.0 with idx1).
legacy.avi   ffmpeg's testsrc 32x24, 3 frames, -huffman default, rebuilt
             as old capture tools wrote AVI: the frames' DHT segments
             removed (decoding needs the default tables of T.81 K.3), an
             8 kHz mono S16 PCM stream interleaved as 01wb chunks, a JUNK
             chunk inside movi and no idx1.  ffmpeg decodes it to the same
             pixels as the DHT-carrying original.
The expected MJPEG pixels are Pillow's (libjpeg-turbo) decode of the
original frames, which media/codec/jpeg.mlir matches exactly.
"""
import io
import math
import os
import struct
import subprocess
import sys

from PIL import Image


def fnv(b):
    h = 0xcbf29ce484222325
    for c in b:
        h = ((h ^ c) * 0x100000001b3) & (2**64 - 1)
    return h - 2**64 if h >= 2**63 else h


def esc(d):
    return "".join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:02X}" for b in d)


# ---- dispose.gif -----------------------------------------------------------
W, H = 16, 12
GP = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 255)]
LP = [(10, 20, 30), (200, 100, 50), (50, 200, 100), (100, 50, 200), (1, 2, 3), (250, 250, 250), (128, 128, 128), (64, 0, 64)]
# x, y, w, h, disposal, delay (1/100 s), transparent index, local palette,
# interlaced, has a GCE
FRAMES = [
    (0, 0, 16, 12, 1, 10, None, False, False, True),
    (4, 3, 8, 6, 2, 20, 0, True, False, True),
    (2, 2, 6, 5, 3, 5, 7, False, False, True),
    (8, 6, 6, 5, 0, 0, None, False, True, False),
    (0, 0, 5, 4, 1, 30, 2, True, False, True),
]


def lzw(idx, w, h):
    im = Image.new("P", (w, h))
    im.putdata(idx)
    im.putpalette([v for c in GP for v in c])
    b = io.BytesIO()
    im.save(b, "GIF", optimize=False)
    d = b.getvalue()
    p = d.index(b",", 13)
    pk = d[p + 9]
    p += 10
    if pk & 0x80:
        p += 3 << ((pk & 7) + 1)
    q = p + 1
    while d[q]:
        q += d[q] + 1
    assert list(Image.open(io.BytesIO(d)).get_flattened_data()) == idx
    return d[p:q + 1]


def gif():
    out = bytearray(b"GIF89a" + struct.pack("<HHBBB", W, H, 0x82, 0, 0))
    for c in GP:
        out += bytes(c)
    out += b"!\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", 3) + b"\x00"
    canvas = [0] * (W * H)
    expect = []
    for k, (x0, y0, w, h, disp, delay, tr, local, inter, gce) in enumerate(FRAMES):
        idx = [(x * 3 + y * 5 + k * 7 + (x * y) % 3) % 8 for y in range(h) for x in range(w)]
        if gce:
            out += b"!\xf9\x04" + bytes([(disp << 2) | (tr is not None)]) + struct.pack("<H", delay) + bytes([tr or 0, 0])
        out += b"," + struct.pack("<HHHHB", x0, y0, w, h, (0x82 if local else 0) | (0x40 if inter else 0))
        if local:
            for c in LP:
                out += bytes(c)
        rows = list(range(h))
        if inter:
            rows = [r for s, st in ((0, 8), (4, 8), (2, 4), (1, 2)) for r in range(s, h, st)]
        out += lzw([idx[r * w + x] for r in rows for x in range(w)], w, h)
        pal = LP if local else GP
        saved = canvas[:]
        for y in range(h):
            for x in range(w):
                i = idx[y * w + x]
                if i == tr or x0 + x >= W or y0 + y >= H:
                    continue
                r, g, b = pal[i]
                canvas[(y0 + y) * W + x0 + x] = 0xFF000000 | r << 16 | g << 8 | b
        expect.append((fnv(struct.pack("<%dI" % len(canvas), *canvas)), delay if gce else 0))
        if gce and disp == 2:
            for y in range(h):
                for x in range(w):
                    if x0 + x < W and y0 + y < H:
                        canvas[(y0 + y) * W + x0 + x] = 0
        elif gce and disp == 3:
            canvas = saved
    out += b";"
    return bytes(out), expect


# ---- AVI -------------------------------------------------------------------
def chunks(d, p, end):
    while p + 8 <= end:
        f = d[p:p + 4]
        n = struct.unpack("<I", d[p + 4:p + 8])[0]
        yield f, p, n
        p += 8 + n + (n & 1)


def movi_frames(d):
    for f, p, n in chunks(d, 12, len(d)):
        if f == b"LIST" and d[p + 8:p + 12] == b"movi":
            return [(q, d[q + 8:q + 8 + m]) for g, q, m in chunks(d, p + 12, p + 8 + n) if g == b"00dc"]
    return []


def jpeg_hash(j):
    im = Image.open(io.BytesIO(j)).convert("RGB")
    b = bytearray()
    for r, g, bb in im.get_flattened_data():
        b += bytes((bb, g, r, 255))
    return fnv(bytes(b))


def strip_dht(j):
    out = bytearray(j[:2])
    p = 2
    while True:
        mk = j[p + 1]
        n = struct.unpack(">H", j[p + 2:p + 4])[0]
        if mk == 0xDA:
            out += j[p:]
            return bytes(out)
        if mk != 0xC4:
            out += j[p:p + 2 + n]
        p += 2 + n


def ck(f, b):
    return f + struct.pack("<I", len(b)) + b + (b"\0" if len(b) & 1 else b"")


def lst(t, b):
    return b"LIST" + struct.pack("<I", len(b) + 4) + t + b


def legacy(std):
    frames = [strip_dht(j) for _, j in movi_frames(std)]
    rate, per, w, h = 8000, 800, 32, 24
    pcm = [struct.pack("<%dh" % per, *[int(8000 * math.sin(2 * math.pi * 440 * (k * per + i) / rate)) for i in range(per)])
           for k in range(len(frames))]
    avih = struct.pack("<10I4I", 100000, 0, 0, 0x10, len(frames), 0, 2, 0, w, h, 0, 0, 0, 0)
    vstrh = b"vidsMJPG" + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1, 10, 0, len(frames), 0, 0xFFFFFFFF, 0, 0, 0, w, h)
    vstrf = struct.pack("<IiiHH4sIiiII", 40, w, h, 1, 24, b"MJPG", w * h * 3, 0, 0, 0, 0)
    astrh = b"auds\0\0\0\0" + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1, rate, 0, per * len(frames), 0, 0xFFFFFFFF, 2, 0, 0, 0, 0)
    astrf = struct.pack("<HHIIHH", 1, 1, rate, rate * 2, 2, 16)
    hdrl = lst(b"hdrl", ck(b"avih", avih) + lst(b"strl", ck(b"strh", vstrh) + ck(b"strf", vstrf))
               + lst(b"strl", ck(b"strh", astrh) + ck(b"strf", astrf)))
    movi = ck(b"JUNK", b"\0" * 6) + b"".join(ck(b"00dc", f) + ck(b"01wb", a) for f, a in zip(frames, pcm, strict=True))
    body = b"AVI " + hdrl + lst(b"movi", movi)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def ffmpeg(args, path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi"] + args + ["-f", "avi", path], check=True)
    return open(path, "rb").read()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    g, expect = gif()
    open(os.path.join(out, "dispose.gif"), "wb").write(g)
    print("dispose.gif", len(g))
    print(esc(g))
    for h, d in expect:
        print("  frame hash", h, "delay", d)
    m = ffmpeg(["-i", "testsrc=size=64x48:rate=10", "-frames:v", "6", "-c:v", "mjpeg"], os.path.join(out, "mjpeg.avi"))
    print("mjpeg.avi", len(m))
    print(esc(m))
    for q, j in movi_frames(m):
        print("  chunk at", q, "size", len(j), "hash", jpeg_hash(j))
    std = ffmpeg(["-i", "testsrc=size=32x24:rate=10", "-frames:v", "3", "-c:v", "mjpeg", "-huffman", "default"],
                 os.path.join(out, "std.avi"))
    lg = legacy(std)
    open(os.path.join(out, "legacy.avi"), "wb").write(lg)
    print("legacy.avi", len(lg))
    print(esc(lg))
    for (_, j), (q2, j2) in zip(movi_frames(std), movi_frames(lg), strict=True):
        print("  chunk at", q2, "size", len(j2), "hash", jpeg_hash(j))


if __name__ == "__main__":
    main()
