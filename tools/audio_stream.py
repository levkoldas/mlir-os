#!/usr/bin/env python3
"""Send an RTP L16 audio stream to the guest's `play --net` (verify case
`audio-net`).

The stream is RTP (RFC 3550) with payload type 96 carrying L16/48000/2
(RFC 3551 section 4.5.11: 16-bit signed big-endian samples, both channels
interleaved; the RTP clock runs at the sampling rate): a 440 Hz sine at
amplitude 0.5, 240 frames (5 ms) per packet, random initial sequence
number, timestamp and SSRC (RFC 3550 section 5.1).  The network and the
sender's clock are made imperfect on purpose:
  --ppm P        the sender's sampling clock runs P ppm fast: packet k is
                 sent at k * 5 ms / (1 + P 1e-6) of host time
  --jitter-ms J  every packet is delayed by a uniform 0 .. J ms
  --reorder R    with probability R a packet is held back and sent after
                 its successor
Packets go out in send-time order from a heap, so jitter larger than the
packet interval reorders as well.  Prints READY at once (the case then
boots), waits until the serial log LOG contains MARKER (the guest has
bound its port), sends SECONDS of audio to 127.0.0.1:PORT (the hostfwd
rule), and prints "audio_stream: sent N packets, held back H" and exits 0;
exits 1 when the marker does not appear within --wait seconds.

usage: audio_stream.py --log LOG --port PORT [--marker TEXT] [--seconds S]
                       [--ppm P] [--jitter-ms J] [--reorder R] [--seed N]
                       [--wait S]
"""
import argparse
import heapq
import math
import os
import random
import socket
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready

RATE = 48000
CHANNELS = 2
FRAMES = 240
PT = 96


def packet(seq, ts, ssrc, first_frame):
    hdr = struct.pack(">BBHII", 0x80, PT, seq & 0xFFFF, ts & 0xFFFFFFFF, ssrc)
    body = bytearray()
    for n in range(first_frame, first_frame + FRAMES):
        s = int(round(0.5 * 32767 * math.sin(2 * math.pi * 440 * n / RATE)))
        body += struct.pack(">hh", s, s)
    return hdr + bytes(body)


def wait_marker(path, marker, deadline):
    while time.monotonic() < deadline:
        try:
            with open(path, "rb") as f:
                if marker.encode() in f.read():
                    return True
        except FileNotFoundError:
            pass
        time.sleep(0.1)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--marker", default="audio-net: listening")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--ppm", type=float, default=300.0)
    ap.add_argument("--jitter-ms", type=float, default=3.0)
    ap.add_argument("--reorder", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--wait", type=float, default=600.0)
    args = ap.parse_args()
    ready()
    if not wait_marker(args.log, args.marker, time.monotonic() + args.wait):
        print(f"audio_stream: no '{args.marker}' in {args.log}", flush=True)
        return 1
    rng = random.Random(args.seed)
    seq0, ts0, ssrc = rng.randrange(1 << 16), rng.randrange(1 << 32), rng.randrange(1 << 32)
    count = int(args.seconds * RATE / FRAMES)
    interval = FRAMES / RATE / (1 + args.ppm * 1e-6)
    # (send time offset, order, packet)
    plan = []
    held = 0
    for k in range(count):
        t = k * interval + rng.uniform(0, args.jitter_ms / 1000.0)
        if rng.random() < args.reorder:
            t += interval * 1.5
            held += 1
        plan.append((t, k, packet(seq0 + k, ts0 + k * FRAMES, ssrc, k * FRAMES)))
    heapq.heapify(plan)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    start = time.monotonic()
    sent = 0
    while plan:
        t, _, pkt = heapq.heappop(plan)
        delay = start + t - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        sock.sendto(pkt, ("127.0.0.1", args.port))
        sent += 1
    print(f"audio_stream: sent {sent} packets, held back {held}, "
          f"{args.ppm:+.0f} ppm, jitter 0..{args.jitter_ms:g} ms", flush=True)
    return 0


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
