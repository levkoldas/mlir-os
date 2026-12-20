#!/usr/bin/env python3
"""Check the tones in a WAV recording of the guest's virtio-sound playback.

QEMU's wav audiodev records every stream the guest plays, back to back:
consecutive tests' sounds can be adjacent with no silence between them.
The recording is mixed to mono and cut into windows of WINDOW seconds every
HOP seconds.  WINDOW holds a whole number of cycles of every probe
frequency (all are multiples of 4 Hz), so each probe's single-bin DFT (the
quantity the Goertzel algorithm computes) is free of leakage from the
others.  The bins of all windows come from prefix sums of x cos(w n) and
x sin(w n), one pass per probe.  For a window of n samples with energy
E = sum x^2, a probe's share is 2 |X|^2 / (n E) (1.0 for a pure tone) and
its amplitude 2 |X| / n.

Modes:
  tone  (verify case `snd`; test_snd_playback plays 0.5 s of 1 kHz)
        a window passes when the 1 kHz share is at least 0.5 and at least
        20 times every other probe's share (440 Hz included, so the mixed
        graph output of the audio tests does not count); passing windows
        must cover at least 0.35 s without a gap.
  mix   (verify case `audio`; the audio graph plays 1 kHz at amplitude 0.4
        plus 440 Hz at 0.2)
        a window passes when 1 kHz and 440 Hz together hold at least 90% of
        its energy, every other probe less than 1%, and the amplitude ratio
        1 kHz / 440 Hz is within 15% of --ratio (default 2); passing
        windows must cover at least --seconds (default 1.5 s) without a gap.
  net   (verify case `audio-net`; `play --net` plays tools/audio_stream.py's
        RTP stream: 440 Hz at amplitude 0.5 with jitter, reordering and
        clock skew)
        a window passes when 440 Hz holds at least 80% of its energy and
        every other probe less than 2% (loss concealment and playout
        adjustments are brief discontinuities); passing windows must cover
        at least --seconds (default 5 s) without a gap, and from the first
        to the end of the last passing window no 20 ms block may be silent
        (RMS below 0.001) for longer than --max-silence (default 0.05 s) in
        a row (the recording also holds other tests' sounds before and
        after the stream).
Usage: wav_check.py [--mode tone|mix|net] [--ratio R] [--seconds S]
                    [--max-silence S] FILE.wav
"""
import argparse
import math
import struct
import sys

WINDOW = 0.25
HOP = 0.05
PROBES = (250.0, 440.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0, 2000.0, 3000.0, 5000.0)


def read_wav(path):
    data = open(path, "rb").read()
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if cid == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", data, body)
        elif cid == b"data":
            # QEMU fills in the sizes when it closes the file; a recording cut
            # short keeps 0 there, so the data then runs to the end of file.
            end = body + size if size and body + size <= len(data) else len(data)
            pcm = data[body:end]
            break
        pos = body + size + (size & 1)
    if fmt is None or pcm is None:
        raise ValueError("missing fmt or data chunk")
    tag, channels, rate, _, align, bits = fmt
    if tag != 1 or bits not in (8, 16, 32):
        raise ValueError(f"unsupported WAV format tag {tag}, {bits} bits")
    width = bits // 8
    frames = len(pcm) // align
    code = {1: "B", 2: "h", 4: "i"}[width]
    samples = struct.unpack_from(f"<{frames * channels}{code}", pcm)
    if width == 1:
        samples = [s - 128 for s in samples]
    full = float(1 << (bits - 1))
    mono = [sum(samples[i:i + channels]) / channels / full
            for i in range(0, frames * channels, channels)]
    return rate, mono


def prefix(values):
    out, acc = [0.0], 0.0
    for v in values:
        acc += v
        out.append(acc)
    return out


def analyse(rate, x):
    """Per window start: (energy, {probe: (share, amplitude)})."""
    n = int(round(WINDOW * rate))
    hop = int(round(HOP * rate))
    energy = prefix(v * v for v in x)
    bins = {}
    for f in PROBES:
        w = 2.0 * math.pi * f / rate
        bins[f] = (prefix(v * math.cos(w * k) for k, v in enumerate(x)),
                   prefix(v * math.sin(w * k) for k, v in enumerate(x)))
    windows = []
    for a in range(0, len(x) - n + 1, hop):
        e = energy[a + n] - energy[a]
        probes = {}
        for f, (c, s) in bins.items():
            re, im = c[a + n] - c[a], s[a + n] - s[a]
            power = re * re + im * im
            share = 2.0 * power / (n * e) if e > 0 else 0.0
            probes[f] = (share, 2.0 * math.sqrt(power) / n)
        windows.append((a / rate, e, probes))
    return windows


def tone_pass(e, p, _ratio):
    tone = p[1000.0][0]
    worst = max(s for f, (s, _) in p.items() if f != 1000.0)
    return e > 0 and tone >= 0.5 and tone >= 20 * worst


def mix_pass(e, p, ratio):
    if e <= 0:
        return False
    s1, a1 = p[1000.0]
    s2, a2 = p[440.0]
    worst = max(s for f, (s, _) in p.items() if f not in (1000.0, 440.0))
    return (s1 + s2 >= 0.9 and worst < 0.01 and a2 > 0
            and abs(a1 / a2 - ratio) <= 0.15 * ratio)


def net_pass(e, p, _ratio):
    if e <= 0:
        return False
    tone = p[440.0][0]
    worst = max(s for f, (s, _) in p.items() if f != 440.0)
    return tone >= 0.8 and worst < 0.02


def longest_silence(rate, x, start, block=0.02, floor=1e-3):
    """Longest run (seconds) of silent blocks between the first block with
    sound at or after sample `start` and the last block with sound."""
    n = int(round(block * rate))
    loud = []
    for a in range(start, len(x) - n + 1, n):
        e = sum(v * v for v in x[a:a + n]) / n
        loud.append(math.sqrt(e) >= floor)
    if True not in loud:
        return None
    first = loud.index(True)
    last = len(loud) - 1 - loud[::-1].index(True)
    best = run = 0
    for ok in loud[first:last + 1]:
        run = 0 if ok else run + 1
        best = max(best, run)
    return best * block


def longest_run(windows, ok):
    """(seconds covered, first, last) of the longest run of passing windows."""
    best = cur = None
    for i, (_, e, p) in enumerate(windows):
        if ok(e, p):
            cur = (cur[0], i) if cur else (i, i)
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    if best is None:
        return 0.0, None, None
    first, last = best
    return windows[last][0] - windows[first][0] + WINDOW, first, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("tone", "mix", "net"), default="tone")
    ap.add_argument("--max-silence", type=float, default=0.05)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("wav")
    args = ap.parse_args()
    rate, x = read_wav(args.wav)
    default = {"tone": 0.35, "mix": 1.5, "net": 5.0}[args.mode]
    need = args.seconds if args.seconds is not None else default
    windows = analyse(rate, x)
    test = {"tone": tone_pass, "mix": mix_pass, "net": net_pass}[args.mode]
    span, first, last = longest_run(windows, lambda e, p: test(e, p, args.ratio))
    print(f"wav: {rate} Hz, {len(x) / rate:.3f} s recorded, {len(windows)} windows; "
          f"mode {args.mode}: {span:.3f} s passing (need {need:.2f} s)")
    if first is not None:
        run = windows[first:last + 1]
        s1 = min(p[1000.0][0] for _, _, p in run)
        if args.mode == "net":
            s440 = min(p[440.0][0] for _, _, p in run)
            amp = [p[440.0][1] for _, _, p in run]
            worst = max(s for _, _, p in run for f, (s, _) in p.items() if f != 440.0)
            print(f"wav: from {windows[first][0]:.3f} s: 440 Hz share >= {s440:.3f}, "
                  f"amplitude {min(amp):.4f}..{max(amp):.4f}, "
                  f"largest other probe share {worst:.5f}")
        elif args.mode == "tone":
            worst = max(s for _, _, p in run for f, (s, _) in p.items() if f != 1000.0)
            print(f"wav: from {windows[first][0]:.3f} s: 1 kHz share >= {s1:.3f}, "
                  f"largest other probe share {worst:.5f}")
        else:
            ratios = [p[1000.0][1] / p[440.0][1] for _, _, p in run]
            amps = [(p[1000.0][1], p[440.0][1]) for _, _, p in run]
            worst = max(s for _, _, p in run for f, (s, _) in p.items()
                        if f not in (1000.0, 440.0))
            print(f"wav: from {windows[first][0]:.3f} s: amplitude 1 kHz "
                  f"{min(a for a, _ in amps):.4f}..{max(a for a, _ in amps):.4f}, "
                  f"440 Hz {min(b for _, b in amps):.4f}..{max(b for _, b in amps):.4f}, "
                  f"ratio {min(ratios):.3f}..{max(ratios):.3f}, "
                  f"largest other probe share {worst:.5f}")
    if span < need:
        print(f"wav: no {need:.2f} s stretch passes the {args.mode} check")
        return 1
    if args.mode == "net":
        # Earlier tests' sounds precede the stream and later ones follow
        # it (after the source's 1 s end-of-stream wait): look from the
        # first to the end of the last window where the 440 Hz stream
        # passes.
        passing = [t for t, e, p in windows if net_pass(e, p, 0)]
        t0, t1 = passing[0], passing[-1] + WINDOW
        gap = longest_silence(rate, x[:int(t1 * rate)], int(t0 * rate))
        if gap is None:
            print("wav: no sound recorded")
            return 1
        print(f"wav: longest silence after startup {gap:.3f} s (limit {args.max_silence:.3f} s)")
        if gap > args.max_silence:
            return 1
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
