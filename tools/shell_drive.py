#!/usr/bin/env python3
"""Drive the production shell over COM1 for the `shell` verify case.

The case boots build/out/os.elf with COM1's stdin read from a FIFO, a
virtio-net device on QEMU's user network and a blank store disk.  This
helper opens the FIFO for writing (QEMU's end opens it for reading), waits
for the `r0> ` prompt in the boot log, then types each command followed by
CR and waits for the next prompt.  The output of a command is the log text
between the echo of its line and the next prompt; each check is a regular
expression that must match it:

  help | grep snapshot the obj line of the command table, nothing else
  help | grep -E / -F  the same line through a regular expression and
                       through the Aho-Corasick set (one string absent);
                       (a?){30}a{30} matches nothing and returns at once
                       (linear-time engine); a malformed expression fails
                       with EINVAL
  obj create hello     "created 0x<id> (5 bytes)"
  obj read 0x<id>      "hello" (the id parsed from the previous output)
  obj snapshot 0x<id>  "snapshot 0x<snap> of 0x<id>"
  obj write 0x<id> goodbye, then obj read of the id ("goodbye") and of the
                       snapshot ("hello")
  obj ls               the id with size 7, not the snapshot
  obj get ID PATH      JSON values by path (lib/parse/jsontok), ENOENT for a
                       missing key
  obj create/append --b64   binary uploads (4 + 2 bytes)
  obj attr / find      typed attributes (varint/ALP encoded) and the index
                       queries: one predicate (range, string), two ANDed
                       predicates and two alternatives ORed (Roaring
                       bitmaps), results as object references in id order
  obj clone/rm, obj snapshot rm, obj stat, obj clean
  obj truncate/clone <id> <shard>/clonerange/coll put+scan, obj pcoll
  put/get/scan/parts, the volume
                       snapshot (obj snapshot, read and coll scan at it), obj
                       cache sieve/s3fifo/tinylfu, obj crypt (enable, lock: writes
                       fail with EACCES, a wrong passphrase is refused,
                       unlock, a sealed object reads back), obj mirror on and
                       obj scrub (no damage, nothing lost), the folder view
                       (mkdir, ln, ls, resolve, mv), obj bytype and obj
                       since, obj fua on/off
  net ip               the DHCP address 10.0.2.15/24 and the default route
                       via 10.0.2.2 (retried for up to 30 s while DHCP runs)
  net http 10.0.2.15   the kernel's own status page, served in-process
                       (http_call; contains "<h1>ring0</h1>")
  net dns NAME         NAME = the first entry of guest/net/dns_blocklist.txt
                       (the resolver blocklist compiled into the image):
                       "net dns: EACCES", refused by the blocklist before
                       any query is sent
  net dns probe.NAME.  the same in upper case with one more label and a
                       trailing dot: a subdomain of a listed name is blocked
  net ping 10.0.2.2 2  the gateway answers (header, a reply, the summary)
  net dns --top        the heavy-hitter view lists localhost and the
                       blocked name, which outcounts its probe. subdomain
                       (every suffix of a question counts)
  net dns localhost    "localhost A 127.0.0.1" (QEMU's DNS proxy asks the
                       host's resolver, which answers localhost itself)
  net cert             the TLS identity: "sha256 <hex>" and a PEM
                       certificate (generated on the store disk once the
                       clock and the DHCP address are there)
  time                 uptime and the civil time (from the virtio-rtc clock,
                       or SNTP once synchronised)
  stats                the scheduler and network counter lines, the
                       pressure monitor's reclaim rounds and the store's
                       flat-combining counters
  rng 8                16 hex digits
  echo hello  shell world   "hello shell world"
  help | head 2        the first two lines of the command table
  echo a bb ccc | wc   "1 3 9"
  info                 cpus, memory, uptime, TSC rate (Hz and GHz), display,
                       the boot command line ("case=shell ...")
  net qos              one CoDel line per TX queue (8 dropping/count pairs)
  ps                   the task table header and count
  hash ALG ID          for each of crc16, crc32c, crc64, fletcher16, murmur3
                       and xxh32 the digest of an object "hello world",
                       computed on the host as well (tools/digests.py)
  diff ID ID           "-goodbye" and "+hello world"; an object against
                       itself prints nothing
  hlep                 "hlep: command not found (did you mean help?)"
  history              numbered earlier lines, ending with hlep and history
  sleep 0.5            returns after at least 0.5 s
  histo<Tab>           completes the command to "history " (a completion
                       task, apps/shcomplete.mlir) and runs it: more than 32
                       numbered lines, the first being the first command of
                       the session, read back from the history object (the
                       editor's ring holds 32)
  obj read 0x<Tab>     several object ids stream in as a list, the prompt
                       and the line are redrawn; Ctrl-U and Enter drop it
  echo ab<U+6F22><BS>  the backspace removes the whole ideograph: "ab"
  echo xe<U+0301><BS>  and e with its combining accent: "x"
  echo <300 bytes>     a line past the old 255-byte limit
  obj ls | grep ID | obj read   object references through a pipeline
                       (grep passes the typed record, obj read turns it into
                       a span the console prints as the bytes)
  obj ls | wc -l       an integer record
  echo tagged &        a background job: "[n] tagged" in the log (after a
                       prompt when the job prints while the shell waits)
  sleep 30 &, jobs, fg, Ctrl-C
                       "[n] Running  sleep 30 &"; fg prints "[n] sleep 30"
                       and waits for it until Ctrl-C ("^C")
  sleep 30, Ctrl-Z     "^Z", "[n] Stopped  sleep 30" at once; jobs shows it
                       stopped, bg continues it, kill %n cancels it and the
                       next prompts announce "[n] Exit 130  sleep 30"
  rng 4096 | sleep 30 | wc, Ctrl-C   "^C" and the prompt within 3 s
  stats --history 5    per-second rows (rates, CPU busy %, free memory),
                       averages, interrupt totals, the sampler's lateness
                       quantiles and the rates' p50 / p99 / max since boot
                       (KLL sketches, core/metrics), ordered p50 <= p99 <=
                       max
  stats                the NIC's byte counters and link state (up: the
                       user network is attached)
  notify, volume       (last, after the recordings) "notify: event <seq>"
                       for a notice with urgency and body; "volume: 35",
                       "volume: 35 muted", back to 100
  theme, wallpaper, tz, motion
                       (after notify and volume) the scheme shown, set to
                       light and back; the uploaded JPEG as the wallpaper
                       ("wallpaper: <id>") and back to the default, a text
                       object refused (EINVAL); the time zone from the boot argument tz=,
                       set to a CET rule, a bad one refused, utc; reduced
                       and full motion
  passwd               asked twice without echo: set ("passwd: password
                       set"), two different entries refused ("passwd:
                       passwords differ"), empty ones refused ("passwd:
                       empty password"); `passwd -d` removes it; the
                       entries never appear in the log
  iommu                units/domain-table/fault summary and one line per
                       device; `iommu translate` reports the DMA layer's view
                       and fails the walk with an errno name, `iommu irte`
                       too (no IOMMU in this case)
  trace                `trace on irq,lat-irq` reports the enabled kinds,
                       `trace dump 0` CPU 0's interrupt records, `trace lat`
                       interrupt latency samples and quantiles (core/trace);
                       `trace off`
  net stat/ntp/host/wait/msg/loss/h3 close, net cert base32
  net trace tcp on, net nc 10.0.2.15 80 GET /
                       the outgoing segments of a loopback TCP connection to
                       the status page appear in the command's output
  view/media/play      tools/fixtures/test.jpg and test.wav uploaded with
                       obj create/append --b64: the JPEG opened twice in
                       viewer windows (each "viewer: presented" in the log),
                       resized to 640x480 by `resize` (3 tiles, no display
                       preview under the desktop; the result and the PNG it
                       stores open as windows, png 640x480), container metadata of
                       both, the WAV streamed twice: unfiltered (the device
                       grants its 8 kHz mono S16: passthrough) and with a
                       sixth-order 3 kHz low-pass (48 kHz, resampled)
  poweroff             "powering off"; then QEMU must exit by itself

Before poweroff the helper waits (up to 120 s) until every --hold FILE
exists and every --expect-log REGEX matches a line of the boot log, so
host-side checks of the running system (screendumps, recordings) finish
first.

Prints READY (tools/hostpeer.py) before it opens the FIFO.

Usage: shell_drive.py FIFO BOOT_LOG [CPUS] [--hold FILE]... [--expect-log REGEX]...
Prints one line per command and "shell_drive: all N commands ok"; exit
status 0 when every check passed and QEMU exited after poweroff.
"""
import argparse
import base64
import os
import pathlib
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready
import digests

BLOCKLIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guest", "net",
                         "dns_blocklist.txt")

PROMPT = b"r0> "


class Driver:
    def __init__(self, fifo, log):
        # Blocks until QEMU opens the FIFO for reading (the boot log exists
        # by then).
        self.fd = os.open(fifo, os.O_WRONLY)
        # The boot log is read incrementally from a tracked offset: each
        # poll appends only the bytes written since the previous one.
        self.logf = open(log, "rb")
        self.buf = bytearray()
        self.seen = 0  # offset in buf after the last consumed prompt

    def text(self):
        self.buf += self.logf.read()
        return self.buf

    def wait_prompt(self, timeout):
        """Waits for a prompt after self.seen; returns the text before it."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            data = self.text()
            at = data.find(PROMPT, self.seen)
            if at >= 0:
                out = bytes(data[self.seen:at])
                self.seen = at + len(PROMPT)
                return out
            time.sleep(0.1)
        raise RuntimeError(f"no prompt within {timeout}s")

    def run(self, line, timeout=60):
        os.write(self.fd, line.encode() + b"\r")
        out = self.wait_prompt(timeout)
        # The guest serialises the console while a line is typed and run
        # (io/serial.mlir Console claim): log lines released after the
        # previous prompt may precede the echo as whole lines, but nothing
        # splits the echoed line or follows it before the command's output.
        m = re.search(rb"(?:^|\n)" + re.escape(line.encode()) + rb"\n", out)
        if not m:
            raise RuntimeError(f"{line}: echo not intact on its own line:\n"
                               f"{out.decode('ascii', 'replace')}")
        return out[m.end():].decode("ascii", "replace")


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def task_stride():
    """Object stride of the typed task slab cache (mm/slab.mlir): the size
    of guest/layout/task.mlir's @task rounded up to a 64-byte line."""
    text = (pathlib.Path(__file__).resolve().parent.parent
            / "guest/layout/task.mlir").read_text()
    size = int(re.search(r"layout\.struct @task expect_size (\d+)", text).group(1))
    return (size + 63) // 64 * 64


def upload(d, path):
    """Stores the file as a new object through `obj create --b64` and
    `obj append <id> --b64` in 200-character chunks; returns the id."""
    data = base64.b64encode(open(path, "rb").read()).decode()
    chunks = [data[i:i + 200] for i in range(0, len(data), 200)]
    out = d.run(f"obj create --b64 {chunks[0]}")
    m = re.search(r"^created (0x[0-9a-f]+)", out, re.M)
    if not m:
        raise RuntimeError(f"upload {path}: {out}")
    oid = m.group(1)
    for c in chunks[1:]:
        out = d.run(f"obj append {oid} --b64 {c}")
        if not re.search(rf"^wrote \d+ bytes to {oid}$", out, re.M):
            raise RuntimeError(f"upload {path}: {out}")
    print(f"shell_drive: ok upload {os.path.basename(path)} as {oid}")
    return oid


def check(name, out, pattern):
    if not re.search(pattern, out, re.M):
        raise RuntimeError(f"{name}: no match for {pattern!r} in:\n{out}")
    print(f"shell_drive: ok {name}")


def shell_jobs(d, oid, hid):
    """Completion, the history object, long lines, typed pipelines and job
    control (spec 17.1, 17.2); returns the number of checks."""
    os.write(d.fd, b"histo\t\r")
    out = d.wait_prompt(30).decode("ascii", "replace")
    lines = re.findall(r"^ +(\d+) (.*)$", out, re.M)
    if len(lines) <= 32 or lines[0][1] != "help | grep snapshot":
        raise RuntimeError(f"history from the object: {len(lines)} lines:\n{out}")
    check("complete command + history object", out, r"^ +\d+ history $")

    os.write(d.fd, b"obj read 0x\t")
    out = d.wait_prompt(30).decode("ascii", "replace")
    for want in (oid, hid):
        if want not in out:
            raise RuntimeError(f"completion of 0x lists no {want}:\n{out}")
    print("shell_drive: ok complete object ids")
    os.write(d.fd, b"\x15\r")
    d.wait_prompt(30)

    # UTF-8 edited by grapheme clusters: one backspace removes the whole
    # 3-byte ideograph, one more e with its combining acute accent.
    os.write(d.fd, "echo ab\u6f22".encode() + b"\x7f\r")
    out = d.wait_prompt(30).decode("utf-8", "replace")
    check("utf8 backspace wide", out, r"^ab$")
    os.write(d.fd, "echo xe\u0301".encode() + b"\x7f\r")
    out = d.wait_prompt(30).decode("utf-8", "replace")
    check("utf8 backspace cluster", out, r"^x$")

    long = "x" * 300
    out = d.run(f"echo {long}")
    check("long line", out, rf"^{long}$")

    out = d.run(f"obj ls | grep {hid} | obj read")
    check("typed object reference", out, r"^hello world$")
    out = d.run("obj ls | wc -l")
    check("typed integer", out, r"^\d+$")

    d.run("echo tagged &")
    deadline = time.monotonic() + 10
    # The job may print while the next prompt is already out, after it.
    while not re.search(rb"\[\d+\] tagged$", d.text(), re.M):
        if time.monotonic() > deadline:
            raise RuntimeError("no [n] tagged line from the background job")
        time.sleep(0.1)
    print("shell_drive: ok background output")

    # A job that outlives every step (the driver ends it), so `jobs` and
    # `fg` never race its end: fg prints the job's line and waits for it;
    # Ctrl-C then reaches the job fg brought to the foreground.
    out = d.run("sleep 30 &")
    check("background job", out, r"^\[(\d+)\] sleep 30 &$")
    fgnum = re.search(r"^\[(\d+)\] sleep 30 &$", out, re.M).group(1)
    out = d.run("jobs")
    check("jobs", out, rf"^\[{fgnum}\] Running  sleep 30 &$")
    os.write(d.fd, b"fg\r")
    deadline = time.monotonic() + 10
    fgline = rf"(?:^|\n)fg\n\[{fgnum}\] sleep 30\n".encode()
    while not re.search(fgline, d.text()[d.seen:]):
        if time.monotonic() > deadline:
            raise RuntimeError("fg: no job line")
        time.sleep(0.1)
    os.write(d.fd, b"\x03")
    out = d.wait_prompt(10).decode("ascii", "replace")
    check("fg", out, rf"^\[{fgnum}\] sleep 30$")
    check("fg ctrl-c", out, r"^\^C$")

    os.write(d.fd, b"sleep 30\r")
    time.sleep(0.5)
    t0 = time.monotonic()
    os.write(d.fd, b"\x1a")
    out = d.wait_prompt(10).decode("ascii", "replace")
    if time.monotonic() - t0 > 3:
        raise RuntimeError("Ctrl-Z took more than 3 s")
    check("ctrl-z", out, r"^\[(\d+)\] Stopped  sleep 30$")
    num = re.search(r"^\[(\d+)\] Stopped", out, re.M).group(1)
    out = d.run("jobs")
    check("jobs stopped", out, rf"^\[{num}\] Stopped  sleep 30$")
    out = d.run("bg")
    check("bg", out, rf"^\[{num}\] sleep 30 &$")
    out = d.run("jobs")
    check("jobs running", out, rf"^\[{num}\] Running  sleep 30 &$")
    out = d.run(f"kill %{num}")
    seen = out
    deadline = time.monotonic() + 10
    while not re.search(rf"^\[{num}\] Exit 130  sleep 30$", seen, re.M):
        if time.monotonic() > deadline:
            raise RuntimeError(f"kill: no exit notice:\n{seen}")
        time.sleep(0.2)
        seen += d.run("jobs")
    print("shell_drive: ok kill")

    os.write(d.fd, b"rng 4096 | sleep 30 | wc\r")
    time.sleep(0.5)
    t0 = time.monotonic()
    os.write(d.fd, b"\x03")
    out = d.wait_prompt(10).decode("ascii", "replace")
    if time.monotonic() - t0 > 3:
        raise RuntimeError("Ctrl-C took more than 3 s")
    check("ctrl-c pipeline", out, r"\^C")
    return 16


def first_blocked():
    with open(BLOCKLIST) as f:
        for line in f:
            name = line.split("#", 1)[0].strip()
            if name:
                return name
    raise RuntimeError(f"{BLOCKLIST}: no names")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fifo")
    ap.add_argument("log")
    ap.add_argument("cpus", nargs="?", default="4")
    ap.add_argument("--hold", action="append", default=[])
    ap.add_argument("--expect-log", action="append", default=[])
    args = ap.parse_args()
    cpus = args.cpus
    # The verify driver boots QEMU once this is printed; opening the FIFO
    # then waits for QEMU.
    ready()
    global DRIVER
    d = DRIVER = Driver(args.fifo, args.log)
    d.wait_prompt(120)
    count = 0

    out = d.run("help | grep snapshot")
    check("help | grep snapshot", out, r"^obj {7}obj create ")
    if len(re.findall(r"^\w+ +\S", out, re.M)) != 1:
        raise RuntimeError(f"help | grep snapshot: more than one line:\n{out}")
    count += 1

    for line in ("help | grep -E '^obj +obj create .*snap(shot)?'",
                 "help | grep -F nosuchword snapshot"):
        out = d.run(line)
        check(line, out, r"^obj {7}obj create ")
        if len(re.findall(r"^\w+ +\S", out, re.M)) != 1:
            raise RuntimeError(f"{line}: not exactly one line:\n{out}")
    t0 = time.monotonic()
    out = d.run("help | grep -E '(a?){30}a{30}'")
    if re.search(r"^\w+ +\S", out, re.M) or time.monotonic() - t0 > 10:
        raise RuntimeError(f"grep -E (a?){{30}}a{{30}}: matched or slow:\n{out}")
    print("shell_drive: ok grep -E pathological")
    out = d.run("grep -E 'a**'")
    check("grep -E malformed", out, r"^grep: EINVAL$")
    count += 1

    out = d.run("obj create hello")
    check("obj create", out, r"^created 0x[0-9a-f]+ \(5 bytes\)$")
    oid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    count += 1

    out = d.run(f"obj read {oid}")
    check("obj read", out, r"^hello$")
    count += 1

    out = d.run(f"obj snapshot {oid}")
    check("obj snapshot", out, rf"^snapshot 0x[0-9a-f]+ of {oid}$")
    snap = re.search(r"^snapshot (0x[0-9a-f]+)", out, re.M).group(1)
    count += 1

    out = d.run(f"obj write {oid} goodbye")
    check("obj write", out, rf"^wrote 7 bytes to {oid}$")
    count += 1

    out = d.run(f"obj read {oid}")
    check("obj read after write", out, r"^goodbye$")
    out = d.run(f"obj read {snap}")
    check("obj read snapshot", out, r"^hello$")
    count += 1

    out = d.run("obj ls")
    check("obj ls", out, rf"^{oid} 7 bytes$")
    if snap in out:
        raise RuntimeError(f"obj ls lists the snapshot {snap}:\n{out}")
    count += 1

    out = d.run("""obj create '{"a": {"b": [1, {"c": "x y"}], "n": -2.5e3}, "t": true}'""")
    check("obj create json", out, r"^created 0x[0-9a-f]+ \(\d+ bytes\)$")
    jid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    for path, want in (("a.b.1.c", r"^x y$"), ("a.n", r"^-2\.5e3$"),
                       ("a.b", r'^\[1, \{"c": "x y"\}\]$'), ("a.z", r"^obj get: ENOENT$")):
        out = d.run(f"obj get {jid} {path}")
        check(f"obj get {path}", out, want)
    # A string with an escaped quote across the first 64-byte SIMD block
    # of the structural index (lib/parse/jsontok stage 1).
    long = "x" * 60
    out = d.run(f"""obj create '{{"k": "{long}\\"q", "v": [1, 2]}}'""")
    lid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj get {lid} v")
    check("obj get after escaped quote", out, r"^\[1, 2\]$")
    out = d.run(f"obj get {lid} k")
    check("obj get escaped string", out, rf'^{long}\\"q$')
    count += 1

    out = d.run("obj create --b64 AAEC/w==")
    check("obj create b64", out, r"^created 0x[0-9a-f]+ \(4 bytes\)$")
    bid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj append {bid} --b64 aGk=")
    check("obj append b64", out, rf"^wrote 2 bytes to {bid}$")
    out = d.run("obj ls")
    check("obj ls b64", out, rf"^{bid} 6 bytes$")
    count += 1

    for line, want in ((f"obj attr {jid} set color dark red", r"^color=dark red$"),
                       (f"obj attr {jid} set n -42", r"^n=-42$"),
                       (f"obj attr {jid} set w 1.250", r"^w=1\.25$"),
                       (f"obj attr {jid} get w", r"^1\.25$"),
                       (f"obj attr {jid} ls", r"^color=dark red\nn=-42\nw=1\.25$"),
                       ("obj find n=[-100,0]", rf"^{jid} \d+ bytes\n1 objects$"),
                       ("obj find 'color=dark red'", rf"^{jid} \d+ bytes\n1 objects$")):
        out = d.run(line)
        check(line, out, want)
    # A second object sharing the colour: the colour alone finds both (in
    # id order), ANDed with the range only the first, ORed alternatives
    # both again.
    out = d.run("obj create second")
    kid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    both = r"\n".join(rf"{i} \d+ bytes" for i in sorted((jid, kid), key=lambda x: int(x, 16)))
    for line, want in ((f"obj attr {kid} set color dark red", r"^color=dark red$"),
                       (f"obj attr {kid} set n 5", r"^n=5$"),
                       ("obj find 'color=dark red'", rf"^{both}\n2 objects$"),
                       ("obj find 'color=dark red' n=[-100,0]", rf"^{jid} \d+ bytes\n1 objects$"),
                       ("obj find n=5 'color=dark red'", rf"^{kid} \d+ bytes\n1 objects$"),
                       ("obj find n=5 or w=1.25", rf"^{both}\n2 objects$"),
                       ("obj find n=5 or", r"^obj find: EINVAL$"),
                       (f"obj rm {kid}", rf"^removed {kid}$"),
                       (f"obj attr {jid} rm color", r"^removed color$")):
        out = d.run(line)
        check(line, out, want)
    count += 1

    out = d.run(f"obj clone {bid}")
    check("obj clone", out, rf"^clone 0x[0-9a-f]+ of {bid}$")
    cid = re.search(r"^clone (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj rm {cid}")
    check("obj rm", out, rf"^removed {cid}$")
    out = d.run(f"obj snapshot rm {snap}")
    check("obj snapshot rm", out, rf"^removed snapshot {snap}$")
    out = d.run("obj stat")
    check("obj stat", out, r"^objects \d+, shards \d+, generation \d+$")
    check("obj stat cache", out, r"^cache hits \d+, misses \d+")
    check("obj stat segment", out, r"^segment \d+: live bytes \d+$")
    out = d.run("obj clean 1")
    check("obj clean", out, r"^cleaned \d+ segments$")
    # Allocator accounting: page allocator, the typed task cache (tasks
    # exist), the TLSF pool (the store's chunk cache uses it), arenas and
    # the meshing pool (the store's B+tree handles).
    out = d.run("mem pools")
    check("mem pools phys", out, r"^phys: managed \d+ free \d+ pages, pageblocks movable \d+ unmovable \d+, hot blocks online \d+$")
    check("mem pools slab task", out, rf"^slab task: stride {task_stride()} in use \d+ cached \d+ free \d+ free slots, slabs [1-9]\d* bytes \d+ meta \d+$")
    check("mem pools tlsf", out, r"^tlsf: areas \d+ in use \d+ bytes in \d+ blocks, free \d+ meta \d+$")
    check("mem pools arena", out, r"^arena: arenas \d+ held \d+ bytes, trimmed \d+$")
    check("mem pools mesh", out, r"^mesh: frames \d+ spans \d+ live \d+ meshes \d+ relocated \d+ saved \d+ by class (\d+/){11}\d+$")
    check("mem pools group", out, r"^group pinned: areas \d+ in use \d+ bytes in \d+ blocks, free \d+$")
    check("mem pools imgcache", out, r"^imgcache: entries \d+ bytes \d+ hits \d+ misses \d+ evicted \d+, retired \d+ freed \d+ era \d+$")
    count += 1
    # The page allocator's free-list audit (mm/phys.mlir phys_check).
    out = d.run("mem check")
    check("mem check", out, r"^phys: check ok, free blocks [1-9]\d* pages [1-9]\d*$")
    count += 1

    # Range operations, collections, the volume cut and FUA mode
    # (apps/cmd_objx.mlir).
    # The clone is truncated, so the later checks still see "goodbye".
    out = d.run(f"obj clone {oid} 0")
    check("obj clone shard", out, rf"^clone 0x[0-9a-f]+ of {oid}$")
    kid = re.search(r"^clone (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj truncate {kid} 4")
    check("obj truncate", out, r"^size 4$")
    out = d.run(f"obj read {kid}")
    check("obj read truncated", out, r"^good$")
    out = d.run(f"obj clonerange {oid} 0 {kid} 4 4")
    check("obj clonerange", out, rf"^copied 4 bytes into {kid}$")
    out = d.run(f"obj read {kid}")
    check("obj read clonerange", out, r"^goodgood$")
    out = d.run(f"obj coll put 0 9 5 {kid}")
    check("obj coll put", out, r"^$")
    out = d.run("obj coll scan 0 9 0 100")
    check("obj coll scan", out, rf"^0x5 {kid}\nentries 1$")
    out = d.run(f"obj pcoll put 5 1 {kid}")
    check("obj pcoll put", out, r"^$")
    out = d.run("obj pcoll get 5 1")
    check("obj pcoll get", out, rf"^{kid}$")
    out = d.run("obj pcoll scan 5 0 100")
    check("obj pcoll scan", out, rf"^0x1 {kid}\nentries 1$")
    out = d.run(f"obj cdc {kid}")
    check("obj cdc", out, r"^cdc: shared \d+ bytes$")
    out = d.run("obj pcoll parts 5")
    check("obj pcoll parts", out, r"^0x0 shard \d+$")
    out = d.run("obj pcoll del 5 1")
    check("obj pcoll del", out, r"^$")
    out = d.run("obj pcoll scan 5 0 100")
    check("obj pcoll scan after del", out, r"^entries 0$")
    out = d.run("obj snapshot")
    check("obj snapshot volume", out, r"^volume snapshot 0x[0-9a-f]+$")
    vsnap = re.search(r"^volume snapshot (0x[0-9a-f]+)", out, re.M).group(1)
    d.run(f"obj truncate {kid} 0")
    out = d.run(f"obj read {kid} {vsnap}")
    check("obj read volume snapshot", out, r"^goodgood$")
    out = d.run("obj coll scan 0 9 0 100 " + vsnap)
    check("obj coll scan volume snapshot", out, rf"^0x5 {kid}\nentries 1$")
    out = d.run(f"obj snapshot rm {vsnap}")
    check("obj snapshot rm volume", out, rf"^removed snapshot {vsnap}$")
    out = d.run("obj cache sieve")
    check("obj cache sieve", out, r"^cache policy sieve$")
    out = d.run(f"obj read {kid}")
    check("obj read under sieve", out, r"^$")
    out = d.run("obj cache s3fifo")
    check("obj cache s3fifo", out, r"^cache policy s3fifo$")
    out = d.run("obj cache tinylfu")
    check("obj cache tinylfu", out, r"^cache policy tinylfu$")
    out = d.run(f"obj read {kid}")
    check("obj read under tinylfu", out, r"^$")
    out = d.run("obj crypt")
    check("obj crypt off", out, r"^crypt: off$")
    out = d.run("obj crypt enable hunter2")
    check("obj crypt enable", out, r"^crypt: unlocked$")
    out = d.run("obj crypt lock")
    check("obj crypt lock", out, r"^crypt: locked$")
    out = d.run("obj create secret")
    check("obj create locked", out, r"^obj create: EACCES$")
    out = d.run("obj crypt unlock hunter3")
    check("obj crypt unlock wrong", out, r"^obj crypt: EACCES$")
    out = d.run("obj crypt unlock hunter2")
    check("obj crypt unlock", out, r"^crypt: unlocked$")
    out = d.run("obj create secret")
    check("obj create sealed", out, r"^created 0x[0-9a-f]+ \(6 bytes\)$")
    sid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj read {sid}")
    check("obj read sealed", out, r"^secret$")
    out = d.run("obj mirror on")
    check("obj mirror on", out, r"^mirror: on$")
    out = d.run("obj scrub")
    check("obj scrub", out, r"^scrubbed \d+, damaged copies 0, rewritten \d+, lost 0$")
    out = d.run("obj mkdir /docs")
    check("obj mkdir", out, r"^dir 0x[0-9a-f]+$")
    did = re.search(r"^dir (0x[0-9a-f]+)", out, re.M).group(1)
    out = d.run(f"obj ln /docs/k.txt {kid}")
    check("obj ln", out, r"^$")
    out = d.run("obj ls /docs")
    check("obj ls path", out, rf"^k\.txt {kid}$")
    out = d.run("obj resolve /docs/k.txt")
    check("obj resolve", out, rf"^{kid}$")
    out = d.run("obj mv /docs/k.txt /m.txt")
    check("obj mv", out, r"^$")
    out = d.run("obj ls /")
    check("obj ls root", out, rf"^m\.txt {kid}$")
    check("obj ls root dir", out, rf"^docs {did}$")
    out = d.run("obj bytype dir")
    check("obj bytype", out, rf"^{did}$")
    out = d.run("obj since 3600")
    check("obj since", out, rf"^{kid} \d+$")
    out = d.run("obj fua on")
    check("obj fua on", out, r"^write cache: writethrough \(FUA\)$")
    out = d.run("obj fua off")
    check("obj fua off", out, r"^write cache: writeback \(FLUSH\)$")
    count += 1

    deadline = time.monotonic() + 30
    while True:
        out = d.run("net ip")
        if re.search(r"^  10\.0\.2\.15/24$", out, re.M) or time.monotonic() > deadline:
            break
        time.sleep(1)
    check("net ip address", out, r"^  10\.0\.2\.15/24$")
    check("net ip route", out, r"^  0\.0\.0\.0/0 via 10\.0\.2\.2 metric \d+$")
    count += 1

    out = d.run("net http 10.0.2.15")
    check("net http", out, r"<h1>ring0</h1>")
    count += 1

    name = first_blocked()
    out = d.run(f"net dns {name}")
    check("net dns blocked", out, r"^net dns: EACCES$")
    count += 1

    sub = f"probe.{name.upper()}."
    out = d.run(f"net dns {sub}")
    check("net dns blocked subdomain", out, r"^net dns: EACCES$")
    count += 1

    out = d.run("net ping 10.0.2.2 2")
    check("net ping", out, r"^PING 10\.0\.2\.2 \(10\.0\.2\.2\): 56 data bytes$")
    check("net ping reply", out, r"^64 bytes from 10\.0\.2\.2: seq=\d+ time=")
    check("net ping summary", out, r"^2 packets transmitted, [12] received$")
    count += 1

    out = d.run("net dns localhost")
    check("net dns", out, r"^localhost A 127\.0\.0\.1$")
    count += 1

    # Heavy hitters: the blocked name's questions (refused ones count) and
    # those of its subdomain both count towards the name itself.
    out = d.run("net dns --top")
    check("net dns --top head", out, r"^dns top: \d+ queries, 0 untracked$")
    check("net dns --top localhost", out, r"^[1-9]\d* localhost$")
    blocked = re.search(rf"^([1-9]\d*) {re.escape(name.lower())}$", out, re.M)
    probe = re.search(rf"^([1-9]\d*) {re.escape(sub.lower().rstrip('.'))}$", out, re.M)
    if not blocked or not probe or int(blocked.group(1)) <= int(probe.group(1)):
        raise RuntimeError(f"net dns --top: {name} must outcount {sub}:\n{out}")
    print("shell_drive: ok net dns --top")
    count += 1

    out = d.run("net cert")
    check("net cert fingerprint", out, r"^sha256 [0-9a-f]{64}$")
    check("net cert pem", out, r"^-----BEGIN CERTIFICATE-----$(\n[A-Za-z0-9+/=]{1,64})+\n-----END CERTIFICATE-----$")
    check("net cert base32", out, r"^base32 [A-Z2-7]{52}=+$")
    count += 1

    out = d.run("net stat")
    check("net stat eth", out, r"^eth: in=\d+ dropped=\d+$")
    check("net stat tcp", out, r"^tcp: in=\d+ .* conns=\d+$")
    check("net stat quic", out, r"^quic: port=443 rx=\d+")
    count += 1

    out = d.run("net ntp 10.0.2.2")
    check("net ntp", out, r"^ntp: 10\.0\.2\.2 port 123$")
    out = d.run("net ip")
    check("net ip ntp", out, r"^ntp: 10\.0\.2\.2 port 123$")
    check("net ip lease", out, r"^dhcp lease: 10\.0\.2\.15 from 10\.0\.2\.2 for \d+ s")
    out = d.run("net ntp off")
    check("net ntp off", out, r"^ntp: off")
    count += 1

    out = d.run("net host r0.test 10.0.2.99")
    check("net host", out, r"^r0\.test A 10\.0\.2\.99$")
    out = d.run("net wait")
    check("net wait", out, r"^dhcp: bound$")
    count += 1

    out = d.run("net trace tcp on")
    check("net trace on", out, r"^tcp trace: on$")
    # net http to our own address is served in-process (http_call); nc
    # opens a TCP connection.
    out = d.run("net nc 10.0.2.15 80 GET /")
    check("net trace connect", out, r"^nc: connected to 10\.0\.2\.15:80$")
    check("net trace segment", out, r"^tcp: 10\.0\.2\.15:\d+ > 10\.0\.2\.15:80 S ")
    out = d.run("net trace tcp off")
    check("net trace off", out, r"^tcp trace: off$")
    count += 1

    out = d.run("net msg open")
    check("net msg open", out, r"^msg: key [A-Z2-7]{52}=+ port \d+$")
    out = d.run("net msg stat")
    check("net msg stat", out, r"^msg: delivered=\d+ rejected=")
    out = d.run("net msg close")
    check("net msg close", out, r"^msg: ok$")
    out = d.run("net loss 0")
    check("net loss", out, r"^quic loss: off$")
    out = d.run("net h3 close")
    check("net h3 close", out, r"^h3: closed \d+$")
    count += 1

    out = d.run("time")
    check("time uptime", out, r"^uptime: \d+\.\d{6} s$")
    check("time utc", out, r"^utc: \d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} \((sntp|rtc)\)$")
    count += 1

    out = d.run("stats")
    check("stats sched", out, r"^sched: switches=\d+ tasks=\d+ interrupts=\d+$")
    check("stats net", out, r"^net: rx=\d+ tx=\d+ rx_dropped=\d+ tx_errors=\d+ tx_dropped=\d+ rx_bytes=\d+ tx_bytes=\d+ link=1$")
    check("stats pressure", out, r"^pressure: reclaims=\d+$")
    check("stats store", out, r"^store: fc_passes=\d+ fc_served=\d+$")
    count += 1

    out = d.run("net qos")
    check("net qos", out, r"^qos q0( [01]/\d+){8}$")
    count += 1

    out = d.run("rng 8")
    check("rng", out, r"^[0-9a-f]{16}$")
    count += 1

    out = d.run("echo hello  shell world")
    check("echo", out, r"^hello shell world$")
    count += 1

    out = d.run("help | head 2")
    check("head", out, r"^help +list commands\ninfo +CPUs")
    if len(re.findall(r"^\w+ +\S", out, re.M)) != 2:
        raise RuntimeError(f"help | head 2: not two lines:\n{out}")
    count += 1

    out = d.run("echo a bb ccc | wc")
    check("wc", out, r"^1 3 9$")
    count += 1

    out = d.run("info")
    check("info", out,
          rf"^cpus: {cpus}\nmemory: \d+ MiB free of \d+ MiB\nuptime: \d+\.\d{{3}} s\n"
          r"tsc: \d+ Hz \(\d+(\.\d+)? GHz\)\n")
    check("info display", out, r"^display: (none|presents \d+ interval ms min \S+ max \S+ failures \d+"
          r" fullscreen \d+ renderer (cpu|gpu frames \d+ draws \d+ build count_us \d+ fill_us \d+)( cursor \d+,\d+)?)$")
    check("info cmdline", out, r"^cmdline: case=shell( \S+)*$")
    count += 1

    out = d.run("ps")
    check("ps", out, r"^   ID CLASS       STATE      CPU  RUNTIME ms$")
    check("ps count", out, r"^\d+ tasks$")
    count += 1

    out = d.run("obj create hello world")
    check("obj create text", out, r"^created 0x[0-9a-f]+ \(11 bytes\)$")
    hid = re.search(r"^created (0x[0-9a-f]+)", out, re.M).group(1)
    data = b"hello world"
    for alg, fn, width in (("crc16", digests.crc16_ccitt_false, 4),
                           ("crc32c", digests.crc32c, 8),
                           ("crc64", digests.crc64_we, 16),
                           ("fletcher16", digests.fletcher16, 4),
                           ("murmur3", digests.murmur3_32, 8),
                           ("xxh32", digests.xxh32, 8)):
        out = d.run(f"hash {alg} {hid}")
        check(f"hash {alg}", out, rf"^{alg} {fn(data):0{width}x}$")
    count += 1

    out = d.run(f"diff {oid} {hid}")
    check("diff", out, r"^-goodbye\n\+hello world$")
    out = d.run(f"diff {hid} {hid}")
    if re.search(r"^[-+]", out, re.M):
        raise RuntimeError(f"diff of an object with itself printed lines:\n{out}")
    count += 1

    out = d.run("hlep")
    check("did you mean", out, r"^hlep: command not found \(did you mean help\?\)$")
    count += 1

    out = d.run("history")
    check("history", out, r"^ +\d+ hlep\n +\d+ history$")
    count += 1

    t0 = time.monotonic()
    out = d.run("sleep 0.5")
    if time.monotonic() - t0 < 0.5:
        raise RuntimeError("sleep 0.5 returned early")
    print("shell_drive: ok sleep")
    count += 1

    count += shell_jobs(d, oid, hid)

    out = d.run("stats --history 5")
    check("stats --history head", out, r"^history: [2-5] samples, 1 s apart$")
    check("stats --history row", out, r"^ +\d+ +\d+ +\d+ +\d+ +\d+ +\d+\.\d \d+(\.\d+)? -?\d+$")
    check("stats --history avg", out, r"^avg: rxB/s \S+ txB/s \S+ busy% \S+ free% \d+(\.\d+)?$")
    check("stats --history irq", out, r"^interrupts: \d+ over \d+ s, busy seconds \(>= 1000/s\) \d+$")
    check("stats --history lateness", out, r"^sampler lateness: p50 < \d+ us, p99 < \d+ us, over 1 ms \d+$")
    check("stats --history since boot", out, r"^since boot: \d+ rates, per second p50 / p99 / max$")
    for name in ("switches", "interrupts", "rx bytes", "tx bytes"):
        check(f"stats --history {name} since boot", out, rf"^  {name} (\d+) / (\d+) / (\d+)$")
    for name in ("switches", "interrupts"):
        p50, p99, top = map(int, re.search(rf"^  {name} (\d+) / (\d+) / (\d+)$", out, re.M).groups())
        if not p50 <= p99 <= top or top == 0:
            raise RuntimeError(f"stats --history {name}: p50 {p50} p99 {p99} max {top} out of order")
    count += 1

    out = d.run("iommu")
    check("iommu", out, r"^iommu: units \d+ domain-tables \d+ faults \d+ viommu-faults \d+$")
    check("iommu device", out, r"^[0-9a-f]+ virtio \d+: (direct|maps=\d+ .*)$")
    rid = re.search(r"^([0-9a-f]+) virtio \d+: ", out, re.M).group(1)
    # No IOMMU in this case: the DMA layer still answers, the table walk
    # fails by name.
    out = d.run(f"iommu translate 0x{rid} 0x1000")
    check("iommu translate dma", out, r"^dma: (used|free)$")
    check("iommu translate", out, r"^iommu translate: E[A-Z]+$")
    out = d.run("iommu irte 0")
    check("iommu irte", out, r"^iommu irte: E[A-Z]+$")
    count += 1

    out = d.run("trace on irq,lat-irq")
    check("trace on", out, r"^trace: irq,lat-irq period 1/64$")
    # The 1 ms scheduler tick alone samples about 15 interrupts per second
    # per CPU.
    d.run("sleep 0.5")
    out = d.run("trace dump 0")
    check("trace dump", out, r"^cpu 0 #\d+ \d+ irq a=0x[0-9a-f]+ b=0x[0-9a-f]+$")
    out = d.run("trace lat")
    check("trace lat", out, r"^lat-irq: n [1-9]\d* p50 \d+ ns p99 \d+ ns max \d+ ns$")
    check("trace lat wake", out, r"^lat-wake: n 0$")
    out = d.run("trace off")
    check("trace off", out, r"^trace: off period 1/64$")
    count += 1

    deadline = time.monotonic() + 120
    for path in args.hold:
        while not os.path.exists(path):
            if time.monotonic() > deadline:
                raise RuntimeError(f"hold file {path} never appeared")
            time.sleep(0.2)
        print(f"shell_drive: ok hold {path}")
    for pattern in args.expect_log:
        while not re.search(pattern.encode(), d.text(), re.M):
            if time.monotonic() > deadline:
                raise RuntimeError(f"boot log never matched {pattern!r}")
            time.sleep(0.2)
        print(f"shell_drive: ok log {pattern}")

    # Media last: the windows `view` opens change the frame the boot report
    # check above dumped.
    jpg = upload(d, os.path.join(FIXTURES, "test.jpg"))
    wav = upload(d, os.path.join(FIXTURES, "test.wav"))
    # Under the desktop `view` and `resize` open viewer windows
    # (desktop/viewerwin.mlir): each window reports its first shown frame
    # once ("viewer: presented").  A window decodes its own source (zoom
    # needs it at 100 %), so there is no image-cache line, and the
    # resize has no display preview.
    def presented(n, what):
        deadline = time.monotonic() + 30
        while len(re.findall(rb"viewer: presented \d+x\d+ sha256 [0-9a-f]{64}", d.text(), re.M)) < n:
            if time.monotonic() > deadline:
                raise RuntimeError(f"{what}: viewer window {n} never presented")
            time.sleep(0.2)
        print(f"shell_drive: ok {what} presented")
    out = d.run(f"view {jpg}")
    check("view", out, r"^view: jpeg 64x48$")
    presented(1, "view")
    out = d.run(f"view {jpg}")
    check("view again", out, r"^view: jpeg 64x48$")
    presented(2, "view again")
    out = d.run(f"resize {jpg} 640 480")
    # Tiles are the PNG's mARK segments (media/resize.mlir): an opaque
    # colour JPEG is truecolour, 480 rows of 1 + 640 * 3 filtered bytes,
    # floor(922080 / PNG_SEG_BYTES 262144) = 3 segments.
    m = re.search(r"^resize: 64x48 -> 640x480, tiles 3, in flight [1-3] of \d+ bytes, "
                  r"previews 0, png (0x[0-9a-f]+) \d+ bytes$", out, re.M)
    if not m:
        raise RuntimeError(f"resize: unexpected output {out!r}")
    presented(3, "resize")
    out = d.run(f"view {m.group(1)}")
    check("view resized", out, r"^view: png 640x480$")
    presented(4, "view resized")
    out = d.run(f"media {jpg}")
    check("media jpeg", out,
          r"^media: jpeg 64x48 3 components progressive, JFIF 1\.01 density 1x1 \(aspect\)$")
    out = d.run(f"media {wav}")
    check("media wav", out, r"^media: wav ima-adpcm 8000 Hz 1 ch 4 bit 2020 frames$")
    out = d.run(f"play {wav}")
    check("play", out, r"^play: wav ima-adpcm 8000 Hz 1 ch 2020 frames$")
    check("play device", out, r"^play: device 8000 Hz 1 ch s16$")
    check("play passthrough", out, r"^play: passthrough$")
    check("play periods", out, r"^play: 13 periods, underruns \d+, clipped 0$")
    check("play stream", out, r"^play: stream underflow 0 frames in 0 events$")
    out = d.run(f"play --lp 3000 --order 6 {wav}")
    check("play lp device", out, r"^play: device 48000 Hz 1 ch float$")
    check("play lp", out, r"^play: low-pass 3000 Hz, order 6$")
    check("play resample", out, r"^play: resample 8000 -> 48000 Hz, 6/1, \d+ taps$")
    check("play lp periods", out, r"^play: 1[34] periods, underruns \d+, clipped 0$")
    out = d.run(f"media {oid}")
    check("media text", out, r"^media: EINVAL$")
    count += 8

    # The master volume after every recording: the chime and the plays
    # above are checked at full volume.
    out = d.run("notify -u low 'Backup done' '3 files'")
    check("notify", out, r"^notify: event \d+$")
    out = d.run("volume 35")
    check("volume set", out, r"^volume: 35$")
    out = d.run("volume mute")
    check("volume mute", out, r"^volume: 35 muted$")
    out = d.run("volume unmute")
    check("volume unmute", out, r"^volume: 35$")
    out = d.run("volume 100")
    check("volume restore", out, r"^volume: 100$")
    count += 1

    # Desktop settings (apps/cmd_settings.mlir), stored in the store's
    # "desktop.settings" record: the scheme, the uploaded JPEG as the
    # wallpaper (Lanczos-3 cover scaling on the display) and back, a time
    # zone, reduced motion.
    for line, want in (("theme", r"^theme: dark$"),
                       ("theme light", r"^theme: light$"),
                       ("theme", r"^theme: light$"),
                       ("theme dark", r"^theme: dark$"),
                       ("wallpaper", r"^wallpaper: default$"),
                       (f"wallpaper {jpg}", rf"^wallpaper: {jpg}$"),
                       ("wallpaper", rf"^wallpaper: {jpg}$"),
                       (f"wallpaper {oid}", r"^wallpaper: EINVAL$"),
                       ("wallpaper default", r"^wallpaper: default$"),
                       ("tz", r"^tz: CET-1CEST,M3\.5\.0,M10\.5\.0/3 \(boot\)$"),
                       ("tz CET-1CEST,M3.5.0,M10.5.0/3", r"^tz: CET-1CEST,M3\.5\.0,M10\.5\.0/3$"),
                       ("tz bogus!", r"^tz: EINVAL$"),
                       ("tz utc", r"^tz: UTC0$"),
                       ("motion reduce", r"^motion: reduce$"),
                       ("motion full", r"^motion: full$")):
        out = d.run(line)
        check(line, out, want)
    count += 15

    # passwd (apps/cmd_settings.mlir): asked twice on the session without
    # echo (sh_read_secret); equal entries set the password, different
    # ones are refused, empty ones too; `passwd -d` removes it.  The typed bytes never
    # appear in the log.
    def passwd(first, second):
        os.write(d.fd, b"passwd\r")
        for prompt, entry in ((b"new password: ", first), (b"retype password: ", second)):
            deadline = time.monotonic() + 30
            while d.text().find(prompt, d.seen) < 0:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"passwd: no {prompt!r} prompt")
                time.sleep(0.1)
            os.write(d.fd, entry + b"\r")
        out = d.wait_prompt(60).decode("ascii", "replace")
        if (first and first.decode() in out) or (second and second.decode() in out):
            raise RuntimeError(f"passwd: entry echoed:\n{out}")
        return out
    check("passwd set", passwd(b"still-water-42", b"still-water-42"), r"^passwd: password set$")
    check("passwd differ", passwd(b"still-water-42", b"still-water-43"), r"^passwd: passwords differ$")
    check("passwd empty", passwd(b"", b""), r"^passwd: empty password$")
    os.write(d.fd, b"passwd -d\r")
    check("passwd remove", d.wait_prompt(60).decode("ascii", "replace"), r"^passwd: password removed$")
    count += 4

    os.write(d.fd, b"poweroff\r")
    count += 1
    deadline = time.monotonic() + 30
    while b"powering off" not in d.text()[d.seen:]:
        if time.monotonic() > deadline:
            raise RuntimeError("poweroff not acknowledged")
        time.sleep(0.1)
    print("shell_drive: ok poweroff")
    print(f"shell_drive: all {count} commands ok")
    os.close(d.fd)


# The open console, so a failure can end the boot instead of leaving the
# guest at its prompt until the case's time limit.
DRIVER = None

if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    try:
        main()
    except RuntimeError as e:
        print(f"shell_drive: FAIL {e}")
        if DRIVER is not None:
            os.write(DRIVER.fd, b"\x03poweroff\r")
        sys.exit(1)
