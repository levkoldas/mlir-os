#!/usr/bin/env python3
"""Self-tests of the harness's host-side libraries (tools/verify.sh runs
them before any boot; about a second).

Each test pins a failure mode the harness had, so it fails on the old
code and passes on the fix:
  qmp       a reply line that is not JSON (QEMU killed mid-line) closes
            the connection: call() raises QmpError instead of blocking
            forever on a reader thread that died
  readline  hostpeer.readline ends at its deadline against a peer that
            keeps trickling bytes without a newline, and consumes nothing
            past the line it returns
  checksum  pkt.ones_sum equals the RFC 1071 word loop (lengths 0-64,
            random data, and the all-ones / zero edge sums)
  checkers  imgenc_check.psnr and audenc_check.snr refuse a decode whose
            length differs from the reference instead of comparing the
            common prefix
  vring     vhost_user.Virtqueue.start takes the used index from the
            ring (a stop that dropped held chains left last_avail ahead
            of it)
  cases     case_check: a line a suite=own case greps for, printed only
            by a test tagged for another case, is reported (vcrypto's
            "vcrypto: no aead service" after suite=own); a helper
            function's string counts for the tests calling it

usage: selftest.py [-v]      exit status 0 when every test passed
"""
import hashlib
import os
import random
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vhost"))

import bolt_sample
import audenc_check  # noqa: E402
import case_check  # noqa: E402
import hostpeer  # noqa: E402
import pkt  # noqa: E402
import tcp_peer
import vhost_user as vu  # noqa: E402
from qmp import Qmp, QmpError  # noqa: E402


class BoltSampleTest(unittest.TestCase):
    def test_halted_cpu_before_running_cpu(self):
        regs = ('RIP=0000000000000042 RFL=00000246 CPL=0 HLT=1\r\n'
                'RIP=0000000000000080 RFL=00000202 CPL=0 HLT=0\r\n')
        self.assertEqual(bolt_sample.RIP.findall(regs), ['0000000000000080'])

    def test_merge_only_executable_samples(self):
        lo, hi = bolt_sample.exec_ranges(sys.executable)[0]
        with tempfile.TemporaryDirectory() as d:
            paths = [os.path.join(d, name) for name in ('one', 'two')]
            out = os.path.join(d, 'merged')
            with open(paths[0], 'w') as f:
                f.write(f'{lo:x} 2\n{hi - 1:x} 1\n')
            with open(paths[1], 'w') as f:
                f.write(f'0 99\n{lo:x} 3\n')
            bolt_sample.fdata(paths, sys.executable, out)
            with open(out) as f:
                self.assertEqual(f.read(), f'E cycles\nS {lo:x} 5\nS {hi - 1:x} 1\n')


class QmpTest(unittest.TestCase):
    def test_garbage_line_closes(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "qmp.sock")
            srv = socket.socket(socket.AF_UNIX)
            srv.bind(path)
            srv.listen(1)

            def qemu():
                conn, _ = srv.accept()
                f = conn.makefile("rwb")
                f.write(b'{"QMP": {"version": {}, "capabilities": []}}\n')
                f.flush()
                f.readline()
                f.write(b'{"return": {}}\n')
                f.flush()
                f.readline()
                # Killed in the middle of its reply.
                f.write(b'{"return": {"trunc')
                f.flush()
                conn.close()

            t = threading.Thread(target=qemu, daemon=True)
            t.start()
            q = Qmp(path, 5)
            result = []

            def call():
                try:
                    q.call("query-status")
                    result.append("returned")
                except QmpError:
                    result.append("QmpError")

            c = threading.Thread(target=call, daemon=True)
            c.start()
            c.join(5)
            self.assertEqual(result, ["QmpError"])
            self.assertTrue(q.wait_closed(5))
            srv.close()


class ReadlineTest(unittest.TestCase):
    def test_trickle_times_out(self):
        a, b = socket.socketpair()
        stop = threading.Event()

        def trickle():
            while not stop.is_set():
                b.send(b"x")
                time.sleep(0.02)

        t = threading.Thread(target=trickle, daemon=True)
        t.start()
        got = []

        def read():
            try:
                got.append(hostpeer.readline(a, time.monotonic() + 0.3))
            except TimeoutError:
                got.append("timeout")

        r = threading.Thread(target=read, daemon=True)
        r.start()
        r.join(2.0)
        self.assertEqual(got, ["timeout"])
        stop.set()
        t.join()
        a.close()
        b.close()

    def test_line_boundary(self):
        a, b = socket.socketpair()
        b.sendall(b"one\ntwo\nrest")
        self.assertEqual(hostpeer.readline(a, time.monotonic() + 1), "one")
        self.assertEqual(hostpeer.readline(a, time.monotonic() + 1), "two")
        self.assertEqual(a.recv(16), b"rest")
        a.close()
        b.close()


class TcpBulkTest(unittest.TestCase):
    def setUp(self):
        self.host, self.guest = socket.socketpair()
        self.addCleanup(self.host.close)
        self.addCleanup(self.guest.close)
        self.guest.settimeout(2)

    def test_slow_progress(self):
        data = bytes(range(256)) * 512
        self.host.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        received = bytearray()

        def transfer():
            while len(received) < len(data):
                part = self.guest.recv(4096)
                if not part:
                    return
                received.extend(part)
                time.sleep(0.015)

        t = threading.Thread(target=transfer, daemon=True)
        t.start()
        tcp_peer._send_bulk(self.host, data, time.monotonic() + 3, 0.3)
        self.host.shutdown(socket.SHUT_WR)
        t.join(2)
        self.assertEqual(received, data)

    def test_stalled_after_data(self):
        self.guest.sendall(b"abc")
        start = time.monotonic()
        with self.assertRaisesRegex(TimeoutError, "after 3 bytes"):
            tcp_peer._recv_bulk(self.host, start + 2, 0.05)
        self.assertLess(time.monotonic() - start, 1)

    def test_queued_data_cannot_extend_deadline(self):
        self.guest.sendall(b"abc")
        self.guest.shutdown(socket.SHUT_WR)
        with self.assertRaises(TimeoutError):
            tcp_peer._recv_bulk(self.host, time.monotonic() - 1, 1)
        total, digest = tcp_peer._recv_bulk(self.host, time.monotonic() + 2, 1)
        self.assertEqual((total, digest), (3, hashlib.sha256(b"abc").hexdigest()))

    def test_unterminated_digest_too_long(self):
        self.guest.sendall(b"DIGEST " + b"a" * 128)
        with self.assertRaisesRegex(RuntimeError, "control line exceeds"):
            tcp_peer._bulk_digest(self.host, "DIGEST", time.monotonic() + 1)


def rfc1071(data):
    data = bytes(data) + b"\0" * (len(data) % 2)
    s = 0
    for i in range(0, len(data), 2):
        s += data[i] << 8 | data[i + 1]
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return s


class ChecksumTest(unittest.TestCase):
    def test_against_word_loop(self):
        rng = random.Random(1071)
        cases = [b"", b"\0\0", b"\xff\xff", b"\xff\xff" * 9, b"\xff", b"\x00\x01\xff\xfe"]
        cases += [rng.randbytes(n) for n in range(65) for _ in range(20)]
        for d in cases:
            self.assertEqual(pkt.fold(pkt.ones_sum(d)), rfc1071(d), d.hex())
            self.assertEqual(pkt.fold(pkt.ones_sum(memoryview(bytearray(d)), 7)),
                             pkt.fold(rfc1071(d) + 7))


class CheckerTest(unittest.TestCase):
    def test_psnr_length_mismatch(self):
        try:
            import imgenc_check
        except ImportError as e:     # Pillow missing: the codec-image case needs it anyway
            self.skipTest(str(e))
        ref = bytes(range(256)) * 4
        with self.assertRaises(ValueError):
            imgenc_check.psnr(ref, ref[:512])
        self.assertEqual(imgenc_check.psnr(ref, ref), float("inf"))

    def test_snr_length_mismatch(self):
        src = [i * 7 % 300 - 150 for i in range(400)]
        with self.assertRaises(ValueError):
            audenc_check.snr(src, src[:200])
        self.assertEqual(audenc_check.snr(src, src), float("inf"))


class Idle(vu.Device):
    def kick(self, q):
        pass


class VringTest(unittest.TestCase):
    def test_start_reads_used_index(self):
        backend = vu.Backend(Idle())
        ram = memoryview(bytearray(4096))
        backend.mem.regions = [(0, len(ram), 0, ram)]
        q = backend.queues[0]
        q.num, q.desc_uva, q.avail_uva, q.used_uva = 8, 0, 256, 512
        ram[512 + 2:512 + 4] = (3).to_bytes(2, "little")
        q.last_avail = 5            # two popped chains dropped by the stop
        q.start(os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC))
        try:
            self.assertEqual(q.used_idx, 3)
        finally:
            q.stop()


class Hooks(vu.Device):
    def __init__(self):
        super().__init__()
        self.calls = []

    def kick(self, q):
        pass

    def started(self, q):
        self.calls.append("started")

    def enabled(self, q, on):
        self.calls.append(f"enabled {int(on)}")


class RingStartTest(unittest.TestCase):
    # QEMU restarts a ring after a device reset with SET_VRING_KICK while it
    # is disabled, then SET_VRING_ENABLE: that enable is the ring's start
    # for the device (started(), which drops buffers held from the old
    # incarnation), a later re-enable of the running ring is not.
    def test_enable_after_kick_is_the_start(self):
        dev = Hooks()
        backend = vu.Backend(dev)
        ram = memoryview(bytearray(4096))
        backend.mem.regions = [(0, len(ram), 0, ram)]
        q = backend.queues[0]
        q.num, q.desc_uva, q.avail_uva, q.used_uva = 8, 0, 256, 512
        q.start(os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC))
        try:
            def enable(on):
                backend.handle(vu.SET_VRING_ENABLE, 0, struct.pack("<II", 0, on), [])
            def settle(n):
                deadline = time.monotonic() + 2
                while len(dev.calls) < n and time.monotonic() < deadline:
                    time.sleep(0.01)
            enable(1)
            settle(1)
            enable(0)
            enable(1)
            settle(3)
            self.assertEqual(dev.calls, ["started", "enabled 0", "enabled 1"])
        finally:
            q.stop()


class CaseCheckTest(unittest.TestCase):
    def test_checked_line_needs_its_printer(self):
        with tempfile.TemporaryDirectory() as d:
            t = os.path.join(d, "guest", "test")
            os.makedirs(t)
            os.makedirs(os.path.join(d, "tools", "cases"))
            with open(os.path.join(t, "x_test.mlir"), "w") as f:
                f.write('''module {
  llvm.mlir.global internal constant @m("dev: no special service\\0A\\00")
  func.func private @say() {
    %p = llvm.mlir.addressof @m : !llvm.ptr
    return
  }
  func.func @test_x_special() -> i64 attributes {test.cases = "dev-b"} {
    func.call @say() : () -> ()
  }
  func.func @test_x_basic() -> i64 attributes {test.cases = "dev-a,dev-b"} {
  }
}
''')
            with open(os.path.join(d, "tools", "cases", "dev-a.sh"), "w") as f:
                f.write("check() { grep -aq '^dev: no special service' \"$LOG\"; }\n")
            cwd = os.getcwd()
            os.chdir(d)
            try:
                tests, texts = case_check.test_cases(), case_check.printed_by()
                bad = list(case_check.problems(["dev-a own dev-a test_x_basic"], tests, texts))
                ok = list(case_check.problems(["dev-b own dev-b test_x_basic"], tests, texts))
            finally:
                os.chdir(cwd)
            self.assertEqual(len(bad), 1)
            self.assertIn("test_x_special", bad[0][2])
            self.assertEqual(ok, [])


if __name__ == "__main__":
    unittest.main()
