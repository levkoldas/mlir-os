#!/usr/bin/env python3
"""Stand-in for the guest side of tools/quic_cases.py, for testing the host
driver without booting the kernel.

Speaks the guest's half of the control protocol (see quic_cases.py) as a
TCP client of 127.0.0.1:CTRL_PORT and serves HTTP/3 (RFC 9114) with aioquic
on UDP 127.0.0.1:H3_PORT, the address the hostfwd rule gives the real
guest:
  GET /         a small HTML page titled "ring0" (as net/quic/h3.mlir)
  GET /bytes/N  N bytes, byte i = (31 i + (i >> 8)) mod 256
Per mode:
  retry        address validation with a Retry packet for every new
               connection (RFC 9000 §8.1.2, aioquic serve(retry=True));
  zrtt         session tickets allow early data (max_early_data_size
               0xffffffff, RFC 9001 §4.6.1) and 0-RTT is accepted;
  zrtt-reject  tickets still allow early data, but a resumed connection
               declines it (the ticket is presented without early data, so
               the EncryptedExtensions carry no early_data extension and the
               client retransmits its 0-RTT data as 1-RTT, RFC 9001 §4.6.2).
STATS keys: retry_sent (Retry packets sent), tokens_valid (Initials with a
valid Retry token), zrtt_accepted (handshakes that accepted early data),
zrtt_rejected (resumed handshakes that declined early data after 0-RTT
packets arrived), zrtt_packets (0-RTT packets received, v1 long-header
type 1, coalesced packets walked), requests (HTTP/3 requests answered).

Runs under the verify helpers' venv (build/out/venv from
tools/requirements.txt, created by `build/build.sh venv`).

usage: quic_fake_guest.py CTRL_PORT H3_PORT [SECONDS]
Prints "quic_fake_guest: ..." lines; exits 0 when the host answers "DONE ok".
"""
import asyncio
import datetime
import functools
import ipaddress
import os
import sys
import tempfile

from aioquic import tls
from aioquic.asyncio import QuicConnectionProtocol, serve
from aioquic.h3.connection import H3_ALPN, H3Connection
from aioquic.h3.events import HeadersReceived
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import HandshakeCompleted, ProtocolNegotiated
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pcap_quic import walk

MODES = ("retry", "zrtt", "zrtt-reject")
PAGE = b"<!doctype html><html><head><title>ring0</title></head><body>quic_fake_guest</body></html>"


def log(msg):
    print("quic_fake_guest: " + msg, flush=True)


def pattern(n):
    return bytes(((31 * i + (i >> 8)) & 255) for i in range(n))


def write_cert(workdir):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ring0")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False)
            .sign(key, hashes.SHA256()))
    cpath, kpath = os.path.join(workdir, "cert.pem"), os.path.join(workdir, "key.pem")
    with open(cpath, "wb") as fh:
        fh.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(kpath, "wb") as fh:
        fh.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                   serialization.NoEncryption()))
    return cpath, kpath


class Stats:
    def __init__(self):
        self.v = dict(retry_sent=0, tokens_valid=0, zrtt_accepted=0, zrtt_rejected=0,
                      zrtt_packets=0, requests=0)

    def line(self):
        return "STATS " + " ".join("%s=%d" % kv for kv in self.v.items())


class H3Server(QuicConnectionProtocol):
    def __init__(self, *args, stats, **kwargs):
        super().__init__(*args, **kwargs)
        self._stats = stats
        self._h3 = None

    def quic_event_received(self, event):
        if isinstance(event, ProtocolNegotiated) and event.alpn_protocol in H3_ALPN:
            self._h3 = H3Connection(self._quic)
        if isinstance(event, HandshakeCompleted):
            s = self._stats.v
            if event.early_data_accepted:
                s["zrtt_accepted"] += 1
            elif event.session_resumed and s["zrtt_packets"]:
                s["zrtt_rejected"] += 1
            log(f"handshake done: resumed {event.session_resumed}, early data accepted {event.early_data_accepted}")
        if self._h3 is None:
            return
        for ev in self._h3.handle_event(event):
            if isinstance(ev, HeadersReceived):
                self.respond(ev)

    def respond(self, ev):
        headers = dict(ev.headers)
        method, path = headers.get(b":method"), headers.get(b":path", b"")
        body, status = b"not found\n", b"404"
        if method == b"GET" and path == b"/":
            body, status = PAGE, b"200"
        elif method == b"GET" and path.startswith(b"/bytes/") and path[7:].isdigit():
            body, status = pattern(int(path[7:])), b"200"
        self._stats.v["requests"] += 1
        self._h3.send_headers(ev.stream_id, [(b":status", status),
                                             (b"content-length", str(len(body)).encode())])
        self._h3.send_data(ev.stream_id, body, end_stream=True)
        self.transmit()


async def start_server(mode, port, cert, key, stats):
    config = QuicConfiguration(is_client=False, alpn_protocols=H3_ALPN)
    config.load_cert_chain(cert, key)
    tickets = {}

    def fetch(label):
        return tickets.pop(label, None)

    if mode == "zrtt-reject":
        pull = tls.pull_client_hello

        def pull_without_early_data(buf):
            hello = pull(buf)
            hello.early_data = False
            return hello

        tls.pull_client_hello = pull_without_early_data

    def store(ticket):
        tickets[ticket.ticket] = ticket

    server = await serve("127.0.0.1", port, configuration=config,
                         create_protocol=functools.partial(H3Server, stats=stats),
                         session_ticket_fetcher=fetch, session_ticket_handler=store,
                         retry=(mode == "retry"))
    if mode == "retry":
        retry = server._retry
        create, validate = retry.create_token, retry.validate_token

        def counted_create(*args, **kw):
            stats.v["retry_sent"] += 1
            return create(*args, **kw)

        def counted_validate(*args, **kw):
            odcid = validate(*args, **kw)
            stats.v["tokens_valid"] += 1
            return odcid

        retry.create_token, retry.validate_token = counted_create, counted_validate
    received = server.datagram_received

    def counted_received(data, addr):
        stats.v["zrtt_packets"] += sum(1 for kind, _, _, _ in walk(data) if kind == "zrtt")
        received(data, addr)

    server.datagram_received = counted_received
    return server


async def readline(reader, deadline):
    line = await asyncio.wait_for(reader.readline(), max(0.1, deadline - asyncio.get_running_loop().time()))
    if not line.endswith(b"\n"):
        raise RuntimeError(f"control connection closed (got {line!r})")
    return line.decode().strip()


async def main(ctrl_port, h3_port, seconds):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while True:
        try:
            reader, writer = await asyncio.open_connection("127.0.0.1", ctrl_port)
            break
        except ConnectionRefusedError:
            if loop.time() >= deadline:
                raise RuntimeError(f"no host driver on 127.0.0.1:{ctrl_port}") from None
            await asyncio.sleep(0.2)
    line = await readline(reader, deadline)
    mode = line[5:] if line.startswith("MODE ") else None
    if mode not in MODES:
        raise RuntimeError("expected MODE <{}>, got {!r}".format("|".join(MODES), line))
    stats = Stats()
    with tempfile.TemporaryDirectory() as workdir:
        cert, key = write_cert(workdir)
        server = await start_server(mode, h3_port, cert, key, stats)
        log("mode %s, serving HTTP/3 on 127.0.0.1:%d" % (mode, h3_port))
        writer.write(b"READY\n")
        await writer.drain()
        line = await readline(reader, deadline)
        if line != "STATS":
            raise RuntimeError(f"expected STATS, got {line!r}")
        writer.write(stats.line().encode() + b"\n")
        await writer.drain()
        log(stats.line())
        verdict = await readline(reader, deadline)
        server.close()
    writer.close()
    log(f"host verdict: {verdict}")
    return verdict == "DONE ok"


if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    if not 3 <= len(sys.argv) <= 4:
        raise SystemExit(__doc__)
    ok = asyncio.run(main(int(sys.argv[1]), int(sys.argv[2]),
                          int(sys.argv[3]) if len(sys.argv) == 4 else 120))
    sys.exit(0 if ok else 1)
