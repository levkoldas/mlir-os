#!/usr/bin/env python3
"""Check the image files the guest encoders wrote (codec-image case).

The guest test test_imgenc_host (guest/test/media/codec/imgenc_host_test)
prints `IMGENC:<fmt>:<variant>:<w>x<h>:<sha256 of the source RGBA>:<hex>`.
Nothing is regenerated here: every file must open with Pillow as its format
at w x h; the lossless ones (png, qoi, bmp, gif exact / trans) must decode to
RGBA bytes with the printed SHA-256; png:smooth (the source of the jpeg
variants) and png:rgb (of the quantised gif variants), both verified that
way, are the references for the lossy ones; png:mark must carry one mARK
(PNG Restart Marker 0.1, method 0, type 1) naming its IDATs, at least two:
  jpeg   444 / 444opt PSNR >= 40 dB, 420 / 420opt / 420rst >= 35 dB, q50 >=
         30 dB and smaller than 420; Pillow's sampling 4:4:4 or 4:2:0 as
         named; the opt files decode to the same pixels as the plain ones
         and are smaller; 420rst decodes like 420opt and holds a DRI and
         RST0..RST7 markers in sequence
  gif    wu / dither PSNR >= 33 dB; anim: 3 frames of 50, 100 and 200 ms,
         loop 0 (forever), the first frame >= 33 dB against png:rgb
Usage: imgenc_check.py BOOT_LOG
"""
import binascii
import hashlib
import io
import itertools
import math
import re
import sys

from PIL import Image, JpegImagePlugin

EXPECTED = {
    "png": ("rgba", "rgb", "grey", "smooth", "mark"),
    "qoi": ("rgba", "rgb"),
    "bmp": ("rgba", "rgb"),
    "gif": ("exact", "trans", "wu", "dither", "anim"),
    "jpeg": ("444", "420", "444opt", "420opt", "420rst", "q50"),
}
PIL_FORMAT = {"png": "PNG", "qoi": "QOI", "bmp": "BMP", "gif": "GIF", "jpeg": "JPEG"}
LOSSLESS = {("png", v) for v in EXPECTED["png"]} | {("qoi", v) for v in EXPECTED["qoi"]} | \
    {("bmp", v) for v in EXPECTED["bmp"]} | {("gif", "exact"), ("gif", "trans")}
JPEG_PSNR = {"444": 40.0, "444opt": 40.0, "420": 35.0, "420opt": 35.0, "420rst": 35.0, "q50": 30.0}
JPEG_SAMPLING = {"444": 0, "444opt": 0, "420": 2, "420opt": 2, "420rst": 2, "q50": 2}


def rgba(im):
    return im.convert("RGBA").tobytes()


def psnr(a, b):
    """PSNR over R, G, B of two RGBA byte strings."""
    se = sum((x - y) ** 2 for i, (x, y) in enumerate(zip(a, b, strict=True)) if i % 4 != 3)
    n = len(a) // 4 * 3
    return float("inf") if se == 0 else 10 * math.log10(255 * 255 * n / se)


def main():
    log = open(sys.argv[1], "rb").read()
    files = {}
    for m in re.finditer(rb"IMGENC:(\w+):(\w+):(\d+)x(\d+):([0-9a-f]{64}):([0-9a-f]+)\r?\n", log):
        fmt, var = m.group(1).decode(), m.group(2).decode()
        files[(fmt, var)] = (int(m.group(3)), int(m.group(4)), m.group(5).decode(),
                             binascii.unhexlify(m.group(6)))
    for fmt, variants in EXPECTED.items():
        for var in variants:
            if (fmt, var) not in files:
                raise RuntimeError(f"no IMGENC line for {fmt}:{var}")
    images = {}
    for (fmt, var), (w, h, digest, data) in sorted(files.items()):
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.format != PIL_FORMAT[fmt] or im.size != (w, h):
            raise RuntimeError(f"{fmt}:{var}: Pillow reads {im.format} {im.size}, expected {w}x{h}")
        images[(fmt, var)] = im
        if (fmt, var) in LOSSLESS and hashlib.sha256(rgba(im)).hexdigest() != digest:
            raise RuntimeError(f"{fmt}:{var}: decoded pixels differ from the source")
        print(f"imgenc-check: {fmt}:{var} {w}x{h} {len(data)} bytes {im.mode}")
    # png:mark carries the PNG Restart Marker extension (libspng mARK 0.1):
    # method 0, type 1, one IDAT per segment, decoded above as a plain PNG.
    data = files[("png", "mark")][3]
    chunks, pos = [], 8
    while pos < len(data):
        n = int.from_bytes(data[pos:pos + 4], "big")
        chunks.append((data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]))
        pos += 12 + n
    marks = [d for t, d in chunks if t == b"mARK"]
    idats = sum(1 for t, _ in chunks if t == b"IDAT")
    if len(marks) != 1 or len(marks[0]) != 6 or marks[0][:2] != b"\x00\x01" or \
            int.from_bytes(marks[0][2:], "big") != idats or idats < 2:
        raise RuntimeError(f"png:mark: mARK {marks} with {idats} IDATs, expected type 1 naming them")
    print(f"imgenc-check: png:mark {idats} mARK segments")
    ref_smooth = rgba(images[("png", "smooth")])
    ref_rgb = rgba(images[("png", "rgb")])
    jpeg_px = {}
    for var, bound in JPEG_PSNR.items():
        im = images[("jpeg", var)]
        if files[("jpeg", var)][2] != files[("png", "smooth")][2]:
            raise RuntimeError(f"jpeg:{var}: source differs from png:smooth")
        px = rgba(im)
        jpeg_px[var] = px
        q = psnr(ref_smooth, px)
        print(f"imgenc-check: jpeg:{var} PSNR {q:.2f} dB")
        if q < bound:
            raise RuntimeError(f"jpeg:{var}: PSNR {q:.2f} dB < {bound} dB")
        sampling = JpegImagePlugin.get_sampling(im)
        if sampling != JPEG_SAMPLING[var]:
            raise RuntimeError(f"jpeg:{var}: sampling {sampling}, expected {JPEG_SAMPLING[var]}")
        if im.info.get("jfif_version") != (1, 1):
            raise RuntimeError(f"jpeg:{var}: no JFIF 1.01 marker")
    size = {v: len(files[("jpeg", v)][3]) for v in JPEG_PSNR}
    for plain, opt in (("444", "444opt"), ("420", "420opt")):
        if jpeg_px[plain] != jpeg_px[opt] or size[opt] >= size[plain]:
            raise RuntimeError(f"jpeg:{opt}: not the same pixels in fewer bytes than jpeg:{plain}")
    if jpeg_px["420rst"] != jpeg_px["420opt"]:
        raise RuntimeError("jpeg:420rst: pixels differ from jpeg:420opt")
    rst = files[("jpeg", "420rst")][3]
    markers = [b for a, b in itertools.pairwise(rst) if a == 0xFF and 0xD0 <= b <= 0xD7]
    if b"\xff\xdd\x00\x04\x00\x04" not in rst or not markers or \
            any(b != 0xD0 + i % 8 for i, b in enumerate(markers)):
        raise RuntimeError("jpeg:420rst: DRI 4 and RST0..7 in sequence expected")
    if size["q50"] >= size["420"]:
        raise RuntimeError("jpeg:q50 is not smaller than jpeg:420")
    for var in ("wu", "dither"):
        if files[("gif", var)][2] != files[("png", "rgb")][2]:
            raise RuntimeError(f"gif:{var}: source differs from png:rgb")
        q = psnr(ref_rgb, rgba(images[("gif", var)]))
        print(f"imgenc-check: gif:{var} PSNR {q:.2f} dB")
        if q < 33.0:
            raise RuntimeError(f"gif:{var}: PSNR {q:.2f} dB < 33 dB")
    anim = Image.open(io.BytesIO(files[("gif", "anim")][3]))
    durations = []
    for k in range(anim.n_frames):
        anim.seek(k)
        durations.append(anim.info.get("duration"))
    anim.seek(0)
    first = psnr(ref_rgb, rgba(anim))
    print(f"imgenc-check: gif:anim {anim.n_frames} frames {durations} ms loop {anim.info.get('loop')} "
          f"first frame PSNR {first:.2f} dB")
    if anim.n_frames != 3 or durations != [50, 100, 200] or anim.info.get("loop") != 0 or first < 33.0:
        raise RuntimeError("gif:anim: expected 3 frames of 50, 100, 200 ms looping forever")
    print(f"imgenc-check: {len(files)} files accepted by Pillow")
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    try:
        sys.exit(main())
    except Exception as error:
        print(f"imgenc-check: FAILED: {error}", file=sys.stderr)
        sys.exit(1)
