#!/usr/bin/env python3
"""Check the audio encoder output a test-image boot printed (codec-audio case).

The guest test test_audenc_host (guest/test/media/codec/audenc_test.mlir)
encodes integer-generated signals and prints one console record per stream:

    AUDENC:<fmt>:<name>:<frames>:<channels>:<rate>:<src sha256>:<dec sha256>:<hex>

fmt is flac, mulaw, alaw or ima; name the signal (with _l<level> for FLAC);
src sha256 the SHA-256 of the source as s16le, dec sha256 that of the guest's
own decode of the stream (its first frames x channels samples), hex the whole
file (FLAC stream or WAV file).  This checker regenerates every signal from
its name with the same integer generator as the guest (SIGNALS below; the
source SHA-256 must match) and requires:

  flac         `flac -t` passes; `flac -d` gives exactly the source (SHA-256
               of the decode == src == dec); sinenoise compresses below 0.7
               at levels 5 and 8.
  mulaw, alaw  the data bytes equal the ITU-T G.191 reference quantiser
               (G191_ULAW / G191_ALAW below); ffmpeg's decode equals the
               guest's decode; SNR >= 30 dB.
  ima          the data bytes equal the IMA reference encoder run over the
               same block layout (IMA_BLOCKS); ffmpeg's decode (first frames)
               equals the guest's; SNR >= 25 dB and no worse than 0.5 dB
               below ffmpeg's own adpcm_ima_wav encoding of the source.

Usage: audenc_check.py BOOT_LOG
       audenc_check.py --fixtures   print the MLIR globals embedded in
                                    guest/test/media/codec/{flac,g711,adpcm}_test
                                    (FLAC streams from the flac / ffmpeg / metaflac
                                    CLIs, expected bytes from the reference models
                                    here, expected decodes from ffmpeg)

Every stream is checked by its own task on a process pool (check_stream):
the flac/ffmpeg subprocesses dominate, but the signal generators and the
reference quantisers/encoders are pure Python, so processes rather than
threads keep that part parallel too.  Report lines print in log order,
identical to a serial run; the first failing stream in log order raises.
Measured on a codec-audio log (10 streams) on a shared 20-CPU host at
load 110-170 (median of 3 alternating runs): serial 38.8 s, pool 31.8 s;
the bound is the ima stream's three ffmpeg runs, which stay sequential.
"""
import binascii
import hashlib
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

M32 = 0xFFFFFFFF
SEED = 2463534242


class Tone:
    """Integer resonator y[n] = (c y[n-1] >> 14) - y[n-2] from y[-1] = s1."""

    def __init__(self, c, s1):
        self.c, self.y1, self.y2 = c, s1, 0

    def next(self):
        y = ((self.c * self.y1) >> 14) - self.y2
        self.y2, self.y1 = self.y1, y
        return self.y2


class XorShift32:
    def __init__(self, seed):
        self.s = seed

    def next(self):
        x = self.s
        x ^= (x << 13) & M32
        x ^= x >> 17
        x ^= (x << 5) & M32
        self.s = x
        return x


def clamp16(v):
    return max(-32768, min(32767, v))


# name -> (frames, channels, rate); the generator below must stay in step
# with @gen in guest/test/media/codec/audenc_test.mlir.
SIGNALS = {
    "sinenoise": (16384, 2, 44100),
    "corr": (12000, 2, 44100),
    "silence": (5000, 1, 44100),
    "square": (9000, 1, 44100),
    "halfnoise": (8192, 1, 44100),
    "voice": (8000, 1, 8000),
    "music": (10000, 2, 22050),
}


def generate(name):
    frames, ch, _ = SIGNALS[name]
    xs = XorShift32(SEED)
    out = []
    if name in ("sinenoise", "corr"):
        a, b, c = Tone(32704, 752), Tone(29523, 1302), Tone(32623, 376)
        for _ in range(frames):
            left = a.next() + b.next() + (xs.next() >> 23) - 256
            if name == "sinenoise":
                right = ((3 * left) >> 2) + c.next() + (xs.next() >> 24) - 128
            else:
                right = left + (xs.next() >> 28) - 8
            out += [clamp16(left), clamp16(right)]
    elif name == "silence":
        out = [0] * frames
    elif name == "square":
        out = [32767 if (i // 50) & 1 else -32768 for i in range(frames)]
    elif name == "halfnoise":
        for i in range(frames):
            out.append(0 if i < frames // 2 else (xs.next() >> 16) - 32768)
    elif name == "voice":
        a, b = Tone(31863, 1868), Tone(19261, 2427)
        out = [clamp16(a.next() + b.next() + (xs.next() >> 23) - 256) for _ in range(frames)]
    elif name == "music":
        a, b, c = Tone(32511, 1251), Tone(24799, 1634), Tone(32361, 1415)
        for _ in range(frames):
            left = a.next() + b.next() + (xs.next() >> 24) - 128
            right = c.next() + (xs.next() >> 24) - 128
            out += [clamp16(left), clamp16(right)]
    assert len(out) == frames * ch
    return out


def s16le(samples):
    return struct.pack("<%dh" % len(samples), *samples)


# ITU-T G.191 STL g711.c ulaw_compress / alaw_compress: line bytes.
def g191_ulaw(x):
    absno = (((~x) >> 2) if x < 0 else (x >> 2)) + 33
    absno = min(absno, 0x1FFF)
    i, seg = absno >> 6, 1
    while i:
        seg += 1
        i >>= 1
    y = ((8 - seg) << 4) | (15 - ((absno >> seg) & 15))
    return y | 0x80 if x >= 0 else y


def g191_alaw(x):
    ix = ((~x) >> 4) if x < 0 else (x >> 4)
    if ix > 15:
        e = 1
        while ix > 31:
            ix >>= 1
            e += 1
        ix = ix - 16 + (e << 4)
    if x >= 0:
        ix |= 0x80
    return ix ^ 0x55


IMA_STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60,
            66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337,
            371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552,
            1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894,
            6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500,
            20350, 22385, 24623, 27086, 29794, 32767]
IMA_INDEX = [-1, -1, -1, -1, 2, 4, 6, 8] * 2


def ima_encode_sample(state, s):
    """IMA Recommended Practices 6.3 encoder; state = [predictor, index]."""
    step = IMA_STEP[state[1]]
    d = s - state[0]
    code = 8 if d < 0 else 0
    d = abs(d)
    vp = step >> 3
    for bit in (4, 2, 1):
        if d >= step:
            code |= bit
            d -= step
            vp += step
        step >>= 1
    state[0] = clamp16(state[0] - vp if code & 8 else state[0] + vp)
    state[1] = max(0, min(88, state[1] + IMA_INDEX[code]))
    return code


def ima_blocks(samples, ch, align):
    """WAVE IMA ADPCM data: header per channel, then 4-byte groups."""
    spb = (align - 4 * ch) * 2 // ch + 1
    frames = len(samples) // ch
    states = [[0, 0] for _ in range(ch)]
    out = bytearray()
    for b in range((frames + spb - 1) // spb):
        blk = [samples[min(b * spb + k, frames - 1) * ch:][:ch] for k in range(spb)]
        for c in range(ch):
            states[c][0] = blk[0][c]
            out += struct.pack("<hBB", blk[0][c], states[c][1], 0)
        for g in range((spb - 1) // 8):
            for c in range(ch):
                codes = [ima_encode_sample(states[c], blk[1 + 8 * g + k][c]) for k in range(8)]
                out += bytes(codes[j] | (codes[j + 1] << 4) for j in range(0, 8, 2))
    return bytes(out)


def wav_data(wav):
    pos = 12
    while pos + 8 <= len(wav):
        cid, size = wav[pos:pos + 4], struct.unpack("<I", wav[pos + 4:pos + 8])[0]
        if cid == b"data":
            return wav[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)
    raise RuntimeError("no data chunk")


def snr(src, dec):
    num = sum(v * v for v in src)
    den = sum((a - b) ** 2 for a, b in zip(src, dec, strict=True))
    return 10 * math.log10(num / den) if den else float("inf")


def run(args, data=None):
    return subprocess.run(args, input=data, capture_output=True, check=True).stdout


def ffmpeg_decode(ffmpeg, path, count):
    pcm = run([ffmpeg, "-v", "error", "-i", path, "-f", "s16le", "-"])
    n = len(pcm) // 2
    if n < count:
        raise RuntimeError(f"ffmpeg decoded {n} samples of {path}, need {count}")
    return list(struct.unpack("<%dh" % count, pcm[:2 * count]))


def check_stream(flac, ffmpeg, tmp, index, fmt, name, frames, ch, rate, src_sha, dec_sha, blob):
    """Verify one AUDENC stream; returns its report line."""
    signal = name.rsplit("_l", 1)[0]
    if SIGNALS.get(signal) != (frames, ch, rate):
        raise RuntimeError(f"{fmt} {name}: unexpected signal parameters {frames}/{ch}/{rate}")
    src = generate(signal)
    if hashlib.sha256(s16le(src)).hexdigest() != src_sha:
        raise RuntimeError(f"{fmt} {name}: guest source differs from the host generator")
    out = os.path.join(tmp, f"{index}_{fmt}_{name}." + ("flac" if fmt == "flac" else "wav"))
    open(out, "wb").write(blob)
    ratio = len(blob) / (2 * len(src))
    if fmt == "flac":
        run([flac, "-t", "-s", out])
        pcm = run([flac, "-d", "-s", "-c", "--force-raw-format", "--endian=little", "--sign=signed", out])
        got = hashlib.sha256(pcm).hexdigest()
        if got != src_sha or dec_sha != src_sha:
            raise RuntimeError(f"flac {name}: decode is not the source (flac {got[:16]}, guest {dec_sha[:16]})")
        if name in ("sinenoise_l5", "sinenoise_l8") and ratio >= 0.7:
            raise RuntimeError(f"flac {name}: ratio {ratio:.3f} >= 0.7")
        return f"audenc-check: flac {name} {len(blob)} bytes ratio {ratio:.3f} lossless"
    if fmt in ("mulaw", "alaw"):
        law = g191_ulaw if fmt == "mulaw" else g191_alaw
        if wav_data(blob)[:len(src)] != bytes(law(v) for v in src):
            raise RuntimeError(f"{fmt} {name}: data differs from the G.191 reference quantiser")
        dec = ffmpeg_decode(ffmpeg, out, len(src))
        if hashlib.sha256(s16le(dec)).hexdigest() != dec_sha:
            raise RuntimeError(f"{fmt} {name}: ffmpeg decode differs from the guest decode")
        q = snr(src, dec)
        if q < 30.0:
            raise RuntimeError(f"{fmt} {name}: SNR {q:.2f} dB < 30")
        return f"audenc-check: {fmt} {name} SNR {q:.2f} dB, ffmpeg decode == guest decode"
    if fmt == "ima":
        align = struct.unpack("<H", blob[32:34])[0]
        if wav_data(blob) != ima_blocks(src, ch, align):
            raise RuntimeError(f"ima {name}: data differs from the IMA reference encoder")
        dec = ffmpeg_decode(ffmpeg, out, len(src))
        if hashlib.sha256(s16le(dec)).hexdigest() != dec_sha:
            raise RuntimeError(f"ima {name}: ffmpeg decode differs from the guest decode")
        ref = os.path.join(tmp, f"{index}_ref_{name}.wav")
        run([ffmpeg, "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", str(ch), "-i", "-",
             "-c:a", "adpcm_ima_wav", "-block_size", str(align), ref], s16le(src))
        q, qref = snr(src, dec), snr(src, ffmpeg_decode(ffmpeg, ref, len(src)))
        if q < 25.0 or q < qref - 0.5:
            raise RuntimeError(f"ima {name}: SNR {q:.2f} dB (ffmpeg's encoder {qref:.2f} dB)")
        return (f"audenc-check: ima {name} SNR {q:.2f} dB (ffmpeg encoder {qref:.2f} dB), "
                f"ffmpeg decode == guest decode")
    raise RuntimeError(f"unknown format {fmt}")


def check_log(path):
    log = open(path, "rb").read()
    flac, ffmpeg = shutil.which("flac"), shutil.which("ffmpeg")
    if flac is None or ffmpeg is None:
        raise RuntimeError("host flac and ffmpeg CLIs are required")
    streams = [(m.group(1).decode(), m.group(2).decode(), int(m.group(3)), int(m.group(4)),
                int(m.group(5)), m.group(6).decode(), m.group(7).decode(), binascii.unhexlify(m.group(8)))
               for m in re.finditer(rb"AUDENC:(\w+):(\w+):(\d+):(\d+):(\d+):([0-9a-f]{64}):([0-9a-f]{64}):([0-9a-f]+)\r?\n", log)]
    tmp = tempfile.mkdtemp(prefix="audenc.")
    with ProcessPoolExecutor() as pool:
        futures = [pool.submit(check_stream, flac, ffmpeg, tmp, i, *s) for i, s in enumerate(streams)]
        for future in futures:
            print(future.result())
    seen = {(s[0], s[1]) for s in streams}
    want = {("flac", "sinenoise_l0"), ("flac", "sinenoise_l5"), ("flac", "sinenoise_l8"),
            ("flac", "corr_l8"), ("flac", "silence_l5"), ("flac", "square_l5"), ("flac", "halfnoise_l5"),
            ("mulaw", "voice"), ("alaw", "voice"), ("ima", "music")}
    missing = want - seen
    if missing:
        raise RuntimeError(f"no AUDENC line for {sorted(missing)}")
    print(f"audenc-check: {len(seen)} streams verified")


def mlir_bytes(name, data):
    body = "".join(chr(b) if b < 128 and chr(b).isalnum() else f"\\{b:02X}" for b in data)
    return f'  llvm.mlir.global internal constant @{name}("{body}")'


def mlir_i16(name, values):
    return (f"  llvm.mlir.global internal constant @{name}(dense<[{', '.join(map(str, values))}]> "
            f": tensor<{len(values)}xi16>) : !llvm.array<{len(values)} x i16>")


def wav_ima(blocks, ch, rate, align, frames):
    spb = (align - 4 * ch) * 2 // ch + 1
    fmt = struct.pack("<HHIIHHHH", 0x11, ch, rate, rate * align // spb, align, 4, 2, spb)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<II", 4, frames)
    body += b"data" + struct.pack("<I", len(blocks)) + blocks
    return b"RIFF" + struct.pack("<I", len(body)) + body


# FLAC decoder fixtures: name -> (source, channels, bits, rate, encoder
# command); sources are slices of the signals above (24-bit: the 16-bit
# value shifted left 8 plus 37 i mod 256; 8-bit: the value >> 8).
def flac_fixtures():
    sn = generate("sinenoise")[:2 * 1800]
    voice = generate("voice")
    music = generate("music")[:2 * 1000]
    corr = generate("corr")[:2 * 1100]
    s24 = [(v << 8) | ((37 * i) & 255) for i, v in enumerate(music)]
    s8 = [v >> 8 for v in voice[:500]]
    flac = ["flac", "-s", "-f", "--force-raw-format", "--endian=little", "--sign=signed"]
    return {
        "st16_l8": (sn, 2, 16, 44100, flac + ["-8", "-b", "576"]),
        "mono16_l0": (voice[:1200], 1, 16, 8000, flac + ["-0"]),
        "st24_l5": (s24, 2, 24, 48000, flac + ["-5", "-b", "576"]),
        "odd16_b1000": (corr, 2, 16, 11025, flac + ["-6", "-b", "1000"]),
        "mono8_b100": (s8, 1, 8, 22050, flac + ["-3", "-b", "100"]),
        "ff12": (sn, 2, 16, 44100, ["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", "44100", "-ac", "2"]),
    }


def fixtures():
    """MLIR globals for the codec unit tests (see their headers)."""
    tmp = tempfile.mkdtemp(prefix="audenc-fx.")
    ffmpeg = shutil.which("ffmpeg")
    for name, (src, ch, bits, rate, cmd) in flac_fixtures().items():
        raw = os.path.join(tmp, name + ".raw")
        out = os.path.join(tmp, name + ".flac")
        open(raw, "wb").write(b"".join(v.to_bytes(bits // 8, "little", signed=True) for v in src))
        if cmd[0] == "ffmpeg":
            run(cmd + ["-i", raw, "-c:a", "flac", "-compression_level", "12", out])
        else:
            run(cmd + [f"--channels={ch}", f"--bps={bits}", f"--sample-rate={rate}", "-o", out, raw])
        # Keep st16_l8's VORBIS_COMMENT so the decoder walks a metadata chain.
        drop = "PADDING,SEEKTABLE" + ("" if name == "st16_l8" else ",VORBIS_COMMENT")
        run(["metaflac", "--remove", f"--block-type={drop}", "--dont-use-padding", out])
        data = open(out, "rb").read()
        s16 = [v >> (bits - 16) if bits > 16 else v << (16 - bits) for v in src]
        print(mlir_bytes(f"fx_{name}", data))
        print(mlir_bytes(f"fx_{name}_s16", hashlib.sha256(s16le(s16)).digest()))
        if bits > 16:
            wide = struct.pack("<%di" % len(src), *src)
            print(mlir_bytes(f"fx_{name}_s32", hashlib.sha256(wide).digest()))
    # G.711 / IMA: the first frames of voice / music.
    voice = generate("voice")[:512]
    music = generate("music")[:2 * 800]
    for law, fn in (("ulaw", g191_ulaw), ("alaw", g191_alaw)):
        coded = bytes(fn(v) for v in voice)
        p = os.path.join(tmp, law)
        open(p, "wb").write(coded)
        pcm = run([ffmpeg, "-v", "error", "-f", "mulaw" if law == "ulaw" else "alaw", "-ar", "8000",
                   "-ac", "1", "-i", p, "-f", "s16le", "-"])
        print(mlir_bytes(f"g711_{law}_line", coded))
        print(mlir_bytes(f"g711_{law}_ffdec_sha", hashlib.sha256(pcm).digest()))
    print(mlir_i16("g711_src", voice))
    blocks = ima_blocks(music, 2, 512)
    p = os.path.join(tmp, "ima.wav")
    open(p, "wb").write(wav_ima(blocks, 2, 22050, 512, 800))
    print(mlir_i16("ima_src", music))
    print(mlir_bytes("ima_blocks", blocks))
    print(mlir_bytes("ima_ffdec_sha", hashlib.sha256(s16le(ffmpeg_decode(ffmpeg, p, 2 * 800))).digest()))
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    try:
        if sys.argv[1:] == ["--fixtures"]:
            sys.exit(fixtures())
        sys.exit(check_log(sys.argv[1]))
    except Exception as error:
        print(f"audenc-check: FAILED: {error}", file=sys.stderr)
        sys.exit(1)
