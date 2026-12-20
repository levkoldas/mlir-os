#!/usr/bin/env python3
"""Host side of the verify `vsock` case (guest/test/io/vsock_test.mlir).

The driver boots the test image with vhost-vsock-pci (guest CID CID); this
helper, started first:
  1. listens on vsock port ECHO_PORT and prints READY; accepts the guest's
     connection, sends 1 MiB of random bytes while reading the echo, shuts
     down its sending side and reads to end of stream; the echo must match;
  2. connects to guest port CLOSED_PORT, where nothing listens: the guest
     must answer RST (ECONNRESET / ECONNREFUSED);
  3. connects to the guest's listener on LISTEN_PORT, sends "PING\\n",
     expects "PONG\\n" and closes;
  4. connects a SOCK_SEQPACKET socket to the guest's listener on SEQ_PORT
     (virtio 1.2 §5.10, VIRTIO_VSOCK_F_SEQPACKET; vhost-vsock splits a
     message over several guest receive buffers and flags only the last
     part EOM), sends the SEQ_SIZES messages of random bytes before reading
     anything (message SEQ_EOR with MSG_EOR), then reads the guest's echoes
     one recvmsg each: every echo is one whole message equal to the one
     sent, carries MSG_EOR exactly when the sent one did and is not
     truncated; message SEQ_TRUNC comes back as its first SEQ_TRUNC_KEEP
     bytes (the guest read it into a buffer that small).  Prints
     "vsock_e2e: seqpacket ok messages N".
Then the guest's shell command `vsock` (test_vsock_shell):
  5. LISTEN_PORT again (`vsock listen`): "PING\n" answered by "PONG\n";
  6. SEQ_PORT as SOCK_SEQPACKET (`vsock listen -s`): the message "PING"
     answered by the message "PONG" with MSG_EOR;
  7. a second connection on ECHO_PORT (`vsock connect`): echoes it to end
     of stream.  Prints "vsock_e2e: shell ok".
Throughout, a listener on MULTI_PORT echoes every connection it accepts in
a thread of its own until the guest shuts down its sending side, then
closes it (test_vsock_parallel: concurrent connections from several guest
CPUs); each one is logged as "vsock_e2e: multi echoed N bytes".
Prints "vsock_e2e: ok sha256 <hex of the sent data>" and exits 0 when every
step passed, else "vsock_e2e: FAIL ..." and 1; the case's check compares
the digest with the one the guest prints ("vsock: echo bytes N sha256
<hex>").

usage: vsock_e2e.py CID ECHO_PORT LISTEN_PORT CLOSED_PORT SEQ_PORT MULTI_PORT [SECONDS]
"""
import hashlib
import os
import random
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import ready

PAYLOAD = 1 << 20
IO_SECONDS = 60
# guest/test/io/vsock_test.mlir @seq_sizes and its message indices.
SEQ_SIZES = (1, 100, 4052, 4053, 10000, 30000, 3000)
SEQ_EOR = 5
SEQ_TRUNC = 6
SEQ_TRUNC_KEEP = 1000


_log_lock = threading.Lock()


def log(msg):
    """One whole line per call: the multi echo threads log concurrently."""
    with _log_lock:
        sys.stdout.write("vsock_e2e: " + msg + "\n")
        sys.stdout.flush()


def echo(conn, data):
    """Sends data while reading the echo; returns the bytes read to EOF."""
    conn.settimeout(IO_SECONDS)
    received = bytearray()
    errors = []

    def send():
        try:
            conn.sendall(data)
            conn.shutdown(socket.SHUT_WR)
        except OSError as exc:
            errors.append(exc)

    sender = threading.Thread(target=send)
    sender.start()
    while True:
        chunk = conn.recv(65536)
        if not chunk:
            break
        received += chunk
    sender.join()
    if errors:
        raise errors[0]
    return bytes(received)


def expect_reset(cid, port):
    s = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    s.settimeout(IO_SECONDS)
    try:
        s.connect((cid, port))
    except (ConnectionResetError, ConnectionRefusedError):
        return True
    finally:
        s.close()
    return False


def connect_retry(cid, port, kind, deadline):
    """Connects once the guest listens (it answers RST until then)."""
    while True:
        s = socket.socket(socket.AF_VSOCK, kind)
        s.settimeout(IO_SECONDS)
        try:
            s.connect((cid, port))
            return s
        except (ConnectionResetError, ConnectionRefusedError):
            s.close()
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)


def seqpacket(cid, port, deadline):
    """Step 4; True when every echo matched."""
    s = connect_retry(cid, port, socket.SOCK_SEQPACKET, deadline)
    ok = True
    with s:
        msgs = [random.randbytes(n) for n in SEQ_SIZES]
        for i, m in enumerate(msgs):
            sent = s.sendmsg([m], [], socket.MSG_EOR if i == SEQ_EOR else 0)
            if sent != len(m):
                log("seqpacket message %d: sent %d of %d bytes" % (i, sent, len(m)))
                ok = False
        for i, m in enumerate(msgs):
            data, _, flags, _ = s.recvmsg(1 << 16)
            want = m[:SEQ_TRUNC_KEEP] if i == SEQ_TRUNC else m
            eor = bool(flags & socket.MSG_EOR)
            good = data == want and eor == (i == SEQ_EOR) and not flags & socket.MSG_TRUNC
            log("seqpacket echo %d: %d bytes (want %d), eor %s, match %s"
                % (i, len(data), len(want), eor, good))
            ok = ok and good
    if ok:
        log("seqpacket ok messages %d" % len(SEQ_SIZES))
    return ok


def seq_ping(cid, port, deadline):
    """Step 6; True when the reply is the message PONG with MSG_EOR."""
    s = connect_retry(cid, port, socket.SOCK_SEQPACKET, deadline)
    with s:
        s.sendmsg([b"PING"], [], socket.MSG_EOR)
        data, _, flags, _ = s.recvmsg(1 << 16)
    log(f"seqpacket ping reply {data!r}, eor {bool(flags & socket.MSG_EOR)}")
    return data == b"PONG" and bool(flags & socket.MSG_EOR)


def echo_once(listener):
    """Step 7: echoes one accepted connection to end of stream."""
    conn, _ = listener.accept()
    with conn:
        conn.settimeout(IO_SECONDS)
        got = bytearray()
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            got += chunk
            conn.sendall(chunk)
    log(f"echoed {bytes(got)!r}")
    return bytes(got)


def ping(cid, port, deadline):
    s = connect_retry(cid, port, socket.SOCK_STREAM, deadline)
    try:
        s.sendall(b"PING\n")
        reply = b""
        while len(reply) < 5:
            chunk = s.recv(5 - len(reply))
            if not chunk:
                break
            reply += chunk
        return reply
    finally:
        s.close()


def multi_echo(conn):
    """Echoes one MULTI_PORT connection to the guest's end of stream."""
    total = 0
    try:
        with conn:
            conn.settimeout(IO_SECONDS)
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                conn.sendall(chunk)
                total += len(chunk)
        log("multi echoed %d bytes" % total)
    except OSError as exc:
        log(f"multi FAIL {exc!r}")


def multi_serve(listener):
    """Accepts MULTI_PORT connections, each echoed by its own thread."""
    while True:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        threading.Thread(target=multi_echo, args=(conn,), daemon=True).start()


def main():
    if len(sys.argv) not in (7, 8):
        raise SystemExit(__doc__)
    cid, echo_port, listen_port, closed_port, seq_port, multi_port = (int(a) for a in sys.argv[1:7])
    seconds = int(sys.argv[7]) if len(sys.argv) == 8 else 170
    deadline = time.monotonic() + seconds
    multi = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    multi.bind((socket.VMADDR_CID_ANY, multi_port))
    multi.listen(16)
    threading.Thread(target=multi_serve, args=(multi,), daemon=True).start()
    listener = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
    listener.bind((socket.VMADDR_CID_ANY, echo_port))
    listener.listen(1)
    ready(echo_port)
    try:
        listener.settimeout(seconds)
        conn, _ = listener.accept()
        data = random.randbytes(PAYLOAD)
        with conn:
            back = echo(conn, data)
        sha = hashlib.sha256(data).hexdigest()
        log("sent %d bytes, echo %d bytes, match %s" % (len(data), len(back), back == data))
        reset = expect_reset(cid, closed_port)
        log("port %d reset by guest: %s" % (closed_port, reset))
        reply = ping(cid, listen_port, deadline)
        log(f"guest listener replied {reply!r}")
        seq = seqpacket(cid, seq_port, deadline)
        reply2 = ping(cid, listen_port, deadline)
        log(f"guest shell listener replied {reply2!r}")
        seq2 = seq_ping(cid, seq_port, deadline)
        echoed = echo_once(listener)
        shell = reply2 == b"PONG\n" and seq2 and echoed == b"hello vsock\n"
        if shell:
            log("shell ok")
    except OSError as exc:
        log(f"FAIL {exc!r}")
        return 1
    finally:
        listener.close()
    if back == data and reset and reply == b"PONG\n" and seq and shell:
        log("ok sha256 " + sha)
        return 0
    log("FAIL")
    return 1


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    sys.exit(main())
