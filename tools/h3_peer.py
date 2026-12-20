#!/usr/bin/env python3
"""Host side of the h3-client verify case (guest/test/net/quic/h3_client_host_test.mlir).

Runs under the verify helpers' venv (build/out/venv, aioquic 1.2.0 / pylsqpack
0.3.24, an independent QUIC + HTTP/3 + QPACK implementation).

1. Runs tools/udp_echo_probe.py against the hostfwd'd UDP echo port.
2. Generates a self-signed ECDSA P-256 certificate and starts an aioquic
   HTTP/3 server on 127.0.0.1:SERVER_PORT (the guest reaches it as
   10.0.2.2:SERVER_PORT through QEMU's user network) with session tickets,
   QUIC DATAGRAM support (max_datagram_frame_size 65536, RFC 9221) and
   SETTINGS_H3_DATAGRAM = 1 (RFC 9297; aioquic only sends it together with
   WebTransport, so DatagramH3 adds it):
     /       200 text/plain "ring0 h3 host page\\n"
     /big    200 application/octet-stream, BIG bytes, byte i = (7 i + (i >> 9)) & 255
     /dgram  200 HEADERS at once, the stream stays open: every HTTP Datagram
             of the stream is echoed on it, the response ends after the
             request's FIN
   every / and /big response carries "x-ring0-check: dynamic-table" three
   times, which makes ls-qpack insert it into the dynamic table on the
   first response.  GOAWAY frames on the guest's control streams are
   recorded per connection.
3. Accepts the guest's control connection on 127.0.0.1:CTRL_PORT and waits
   for "READY" (the guest runs h3_start(443)).
4. aioquic HTTP/3 client -> the guest server through hostfwd UDP
   GUEST_PORT -> 443, one connection: GET /, /bytes/65536, / ; checks the
   statuses, "server: ring0", the /bytes SHA-256, that the guest's encoder
   stream sent instructions and that this client's decoder acknowledged
   sections (dynamic references in the guest's responses), and that the
   guest acknowledged our sections when our encoder inserted.
5. Sends "GO"; the guest fetches /, fetches / again on its pooled
   connection ("REUSE status reused opened"), opens /dgram on it and
   echoes one HTTP Datagram ("DGRAM open_status send_rc echo_len
   echo_equal close_status reused"), fetches /big by name through its
   resolver cache offering the session ticket of the first connection,
   POSTs to /echo on a new connection with the second connection's ticket,
   closes its pool ("POOL closed opened reused retried": every pooled
   connection sends GOAWAY and closes), and reports "GET|POST i status
   length sha256 ins_recv refs_recv ins_sent refs_sent acks session
   zero_rtt retries" per GET/POST and "STATS h3_stat 4..9".  Checks: the
   second / and /dgram ran on the first connection (the guest opened one
   connection for both GETs), the datagram arrived here on the /dgram
   stream and came back unchanged ("h3_peer: datagram ok"), each of the
   three connections received the guest's GOAWAY with id 0 ("h3_peer:
   goaway ok"); statuses,
   lengths and digests; the request headers that arrived here (:method GET,
   :scheme https, :authority, :path, user-agent ring0-h3); the guest
   inserted into our decoder's table and referenced it (our decoder
   acknowledged its sections); our encoder inserted and the guest decoded
   dynamic references; the second connection resumed the session and
   aioquic accepted its request as 0-RTT data (that request is encoded
   with the static table only, RFC 9114 §7.2.4.2, so the dynamic-table
   request checks apply to the first request); the guest's POST /echo of
   5000 bytes (http_test_pattern), sent in 0-RTT on request, got 425 Too Early
   from this server (its HEADERS arrived before the handshake completed)
   and was repeated once after the handshake with a 200 echo; the
   guest's server statistics show dynamic-table use in both directions.
6. Sends "DONE ok" or "DONE fail" and waits for the guest to close.
Prints "h3_peer: ..." lines and "h3_peer: ok", exits 0 on success, else 1.

usage: h3_peer.py UDP_ECHO_PORT CTRL_PORT SERVER_PORT GUEST_PORT [SECONDS]
"""
import asyncio
import datetime
import hashlib
import os
import ssl
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hostpeer import done, listen, readline, ready, with_echo_probe

from aioquic.asyncio import connect, serve
from aioquic.asyncio.protocol import QuicConnectionProtocol
from aioquic.buffer import Buffer
from aioquic.h3.connection import H3_ALPN, FrameType, H3Connection, Setting
from aioquic.h3.events import DatagramReceived, DataReceived, HeadersReceived
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.events import HandshakeCompleted, ProtocolNegotiated
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

BIG = 300000
PAGE = b"ring0 h3 host page\n"
CHECK = (b"x-ring0-check", b"dynamic-table")
CTRL_PORT = SERVER_PORT = GUEST_PORT = 0
DGRAM_PAYLOAD = b"ring0 h3 datagram echo"


def log(msg):
    print("h3_peer: " + msg, flush=True)


def big_body():
    return bytes(((7 * i + (i >> 9)) & 255) for i in range(BIG))


def guest_pattern(n):
    return bytes(((31 * i + (i >> 8)) & 255) for i in range(n))


def make_cert(workdir):
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "h3host.ring0.test")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("h3host.ring0.test")]), critical=False)
            .sign(key, hashes.SHA256()))
    cf = os.path.join(workdir, "cert.pem")
    kf = os.path.join(workdir, "key.pem")
    with open(cf, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(kf, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    return cf, kf


class DatagramH3(H3Connection):
    """H3Connection that sends SETTINGS_H3_DATAGRAM = 1 without WebTransport
    and records the ids of the GOAWAY frames on the peer's control stream
    (aioquic itself ignores them)."""

    def __init__(self, quic):
        super().__init__(quic)
        self.goaways = []

    def _get_local_settings(self):
        settings = super()._get_local_settings()
        settings[Setting.H3_DATAGRAM] = 1
        return settings

    def _handle_control_frame(self, frame_type, frame_data):
        if frame_type == FrameType.GOAWAY:
            self.goaways.append(Buffer(data=frame_data).pull_uint_var())
        super()._handle_control_frame(frame_type, frame_data)


class Server(QuicConnectionProtocol):
    """HTTP/3 server; records every connection's H3Connection and requests.

    POST /echo answers 200 with the request content once the request stream
    ends; a POST whose HEADERS arrive before the handshake completed came in
    0-RTT data and is answered 425 Too Early (RFC 8470 §5.2).  GET /dgram
    answers 200 at once and keeps the stream open: its HTTP Datagrams are
    echoed (and recorded) until the request stream ends."""
    conns = []
    requests = []
    posts = []
    dgrams = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.h3 = None
        self.handshake_done = False
        self.collecting = {}
        self.dgram_streams = set()

    def quic_event_received(self, event):
        if isinstance(event, HandshakeCompleted):
            self.handshake_done = True
        if isinstance(event, ProtocolNegotiated) and event.alpn_protocol in H3_ALPN:
            self.h3 = DatagramH3(self._quic)
            Server.conns.append(self)
        if self.h3 is None:
            return
        for ev in self.h3.handle_event(event):
            if isinstance(ev, HeadersReceived):
                if dict(ev.headers).get(b":method") == b"POST":
                    self.post_headers(ev)
                else:
                    self.respond(ev.stream_id, ev.headers)
            elif isinstance(ev, DataReceived) and ev.stream_id in self.collecting:
                self.collecting[ev.stream_id][1].extend(ev.data)
                if ev.stream_ended:
                    self.post_done(ev.stream_id)
            elif isinstance(ev, DataReceived) and ev.stream_id in self.dgram_streams and ev.stream_ended:
                self.dgram_streams.discard(ev.stream_id)
                self.h3.send_data(ev.stream_id, b"", end_stream=True)
                self.transmit()
            elif isinstance(ev, DatagramReceived):
                Server.dgrams.append((self, ev.stream_id, ev.data))
                if ev.stream_id in self.dgram_streams:
                    self.h3.send_datagram(ev.stream_id, ev.data)
                    self.transmit()

    def post_headers(self, ev):
        early = not self.handshake_done
        if early:
            Server.posts.append({"headers": ev.headers, "early": True, "status": 425, "body": b""})
            body = b"too early\n"
            self.h3.send_headers(ev.stream_id, [(b":status", b"425"), (b"content-type", b"text/plain"),
                                                (b"content-length", str(len(body)).encode()),
                                                (b"server", b"aioquic")])
            self.h3.send_data(ev.stream_id, body, end_stream=True)
            self.transmit()
            return
        self.collecting[ev.stream_id] = (ev.headers, bytearray())
        if ev.stream_ended:
            self.post_done(ev.stream_id)

    def post_done(self, sid):
        headers, content = self.collecting.pop(sid)
        path = dict(headers).get(b":path", b"")
        status = b"200" if path == b"/echo" else b"404"
        body = bytes(content) if status == b"200" else b"not found\n"
        Server.posts.append({"headers": headers, "early": False, "status": int(status), "body": bytes(content)})
        self.h3.send_headers(sid, [(b":status", status), (b"content-type", b"application/octet-stream"),
                                   (b"content-length", str(len(body)).encode()), (b"server", b"aioquic")])
        self.h3.send_data(sid, body, end_stream=True)
        self.transmit()

    def respond(self, sid, headers):
        Server.requests.append((self, headers))
        path = dict(headers).get(b":path", b"")
        if path == b"/dgram":
            self.dgram_streams.add(sid)
            self.h3.send_headers(sid, [(b":status", b"200"), (b"content-type", b"text/plain"),
                                       (b"server", b"aioquic")])
            self.transmit()
            return
        if path == b"/":
            body, ctype = PAGE, b"text/plain"
        elif path == b"/big":
            body, ctype = big_body(), b"application/octet-stream"
        else:
            body, ctype = b"not found\n", b"text/plain"
        status = b"200" if path in (b"/", b"/big") else b"404"
        hdr = [(b":status", status), (b"content-type", ctype),
               (b"content-length", str(len(body)).encode()), (b"server", b"aioquic")] + [CHECK] * 3
        self.h3.send_headers(sid, hdr)
        self.h3.send_data(sid, body, end_stream=True)
        self.transmit()


class Client(QuicConnectionProtocol):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.h3 = H3Connection(self._quic)
        self.waiting = {}

    def quic_event_received(self, event):
        for ev in self.h3.handle_event(event):
            if isinstance(ev, (HeadersReceived, DataReceived)) and ev.stream_id in self.waiting:
                fut, parts = self.waiting[ev.stream_id]
                parts.append(ev)
                if ev.stream_ended and not fut.done():
                    fut.set_result(parts)

    async def get(self, authority, path):
        sid = self._quic.get_next_available_stream_id()
        self.h3.send_headers(sid, [(b":method", b"GET"), (b":scheme", b"https"), (b":authority", authority),
                                   (b":path", path), (b"user-agent", b"aioquic-ring0")], end_stream=True)
        fut = asyncio.get_running_loop().create_future()
        self.waiting[sid] = (fut, [])
        self.transmit()
        parts = await asyncio.wait_for(fut, 60)
        hdrs = [h for p in parts if isinstance(p, HeadersReceived) for h in p.headers]
        body = b"".join(p.data for p in parts if isinstance(p, DataReceived))
        return dict(hdrs), body


async def client_against_guest(port):
    cfg = QuicConfiguration(is_client=True, alpn_protocols=H3_ALPN, verify_mode=ssl.CERT_NONE,
                            server_name="ring0.test")
    async with connect("127.0.0.1", port, configuration=cfg, create_protocol=Client) as c:
        auth = b"127.0.0.1:%d" % port
        results = []
        for path in (b"/", b"/bytes/65536", b"/"):
            results.append((path,) + await c.get(auth, path))
        await asyncio.sleep(0.5)
        h3 = c.h3
        stats = (h3._encoder_bytes_sent, h3._encoder_bytes_received,
                 h3._decoder_bytes_sent, h3._decoder_bytes_received)
    for path, hdrs, body in results:
        log("aioquic GET %s -> %s, %d bytes, server %s" % (path.decode(), hdrs.get(b":status"), len(body),
                                                           hdrs.get(b"server")))
        if hdrs.get(b":status") != b"200" or hdrs.get(b"server") != b"ring0":
            raise RuntimeError(f"bad response for {path!r}: {hdrs!r}")
        if path == b"/bytes/65536" and hashlib.sha256(body).digest() != hashlib.sha256(guest_pattern(65536)).digest():
            raise RuntimeError("/bytes/65536 body mismatch")
        if path == b"/" and b"<title>ring0</title>" not in body:
            raise RuntimeError("status page missing")
    enc_sent, enc_recv, dec_sent, dec_recv = stats
    log("aioquic client qpack: encoder sent %d received %d, decoder sent %d received %d"
        % (enc_sent, enc_recv, dec_sent, dec_recv))
    # The guest's encoder stream carries more than Set Dynamic Table Capacity
    # (3 bytes) and our decoder acknowledged sections with dynamic references.
    if enc_recv <= 3 or dec_sent == 0:
        raise RuntimeError("guest server did not use the dynamic table in responses")
    if enc_sent > 3 and dec_recv == 0:
        raise RuntimeError("guest server did not acknowledge our dynamic references")
    return stats


def check_post(lines):
    posts = [l.split() for l in lines if l.startswith("POST ")]
    if len(posts) != 1:
        raise RuntimeError(f"guest POST report missing: {lines!r}")
    _, i, status, length, digest, ins_r, refs_r, ins_s, refs_s, acks, sess, zrtt, retries = posts[0]
    want = guest_pattern(5000)
    log(f"guest POST /echo -> {status}, {length} bytes, sha256 {digest}; 0-RTT {zrtt}, repeated after 425: {retries}")
    if status != "200" or int(length) != len(want) or digest != hashlib.sha256(want).hexdigest():
        raise RuntimeError(f"guest POST /echo failed: {posts[0]!r}")
    if zrtt != "2" or retries != "1":
        raise RuntimeError(f"the POST was not sent in accepted 0-RTT data and repeated once: {posts[0]!r}")
    log("server POSTs: %r" % [(p["early"], p["status"], len(p["body"])) for p in Server.posts])
    if [(p["early"], p["status"]) for p in Server.posts] != [(True, 425), (False, 200)]:
        raise RuntimeError("expected a 425 for the 0-RTT POST and a 200 after the handshake")
    for p in Server.posts:
        d = dict(p["headers"])
        if (d.get(b":method"), d.get(b":path"), d.get(b"content-length")) != (b"POST", b"/echo", b"5000"):
            raise RuntimeError("unexpected POST headers {!r}".format(p["headers"]))
    if Server.posts[1]["body"] != want:
        raise RuntimeError("POST content differs from http_test_pattern(5000)")


def one_line(lines, tag):
    found = [l.split() for l in lines if l.startswith(tag + " ")]
    if len(found) != 1:
        raise RuntimeError(f"guest {tag} report missing: {lines!r}")
    return found[0][1:]


def check_pool(lines):
    """Requests 2 and 3 ran on request 1's pooled connection, the datagram
    went both ways, h3_pool_close_all sent GOAWAY on every connection."""
    status, reused, opened = one_line(lines, "REUSE")
    log(f"guest second GET / -> {status}, reused {reused}, connections opened for both GETs {opened}")
    if (status, reused, opened) != ("200", "1", "1"):
        raise RuntimeError("the second GET / did not reuse the pooled connection")
    ost, src, elen, equal, cst, dreused = one_line(lines, "DGRAM")
    log(f"guest /dgram: open {ost}, datagram send {src}, echo {elen} bytes equal {equal}, close {cst}, reused {dreused}")
    if (ost, src, elen, equal, cst, dreused) != ("200", "0", str(len(DGRAM_PAYLOAD)), "1", "200", "1"):
        raise RuntimeError("HTTP datagram echo on the open request failed")
    first = [p for p, h in Server.requests if dict(h).get(b":path") == b"/"][0]
    dg = [(p, h) for p, h in Server.requests if dict(h).get(b":path") == b"/dgram"]
    if len(dg) != 1 or dg[0][0] is not first:
        raise RuntimeError("/dgram did not run on the pooled connection")
    got = [(sid, data) for p, sid, data in Server.dgrams]
    log(f"datagrams received: {got!r}")
    if not got or any(p is not first or data != DGRAM_PAYLOAD for p, sid, data in Server.dgrams):
        raise RuntimeError(f"unexpected HTTP datagrams {got!r}")
    log("datagram ok")
    closed, opened_all, reused_all, retried = one_line(lines, "POOL")
    goaways = [c.h3.goaways for c in Server.conns]
    log(f"guest pool: closed {closed}, opened {opened_all}, reused {reused_all}, retried {retried}; GOAWAY ids per connection {goaways!r}")
    if (closed, opened_all, reused_all, retried) != ("3", "3", "2", "0"):
        raise RuntimeError("unexpected guest pool statistics")
    if len(Server.conns) != 3 or goaways != [[0]] * 3:
        raise RuntimeError("the guest did not send GOAWAY (id 0) on each of its 3 connections")
    log("goaway ok")


def check_guest(lines):
    gets = [l.split() for l in lines if l.startswith("GET ")]
    stats = [l.split() for l in lines if l.startswith("STATS ")]
    if len(gets) != 2 or len(stats) != 1:
        raise RuntimeError(f"guest report incomplete: {lines!r}")
    check_post(lines)
    check_pool(lines)
    want = [(b"/", PAGE), (b"/big", big_body())]
    for g, (path, body) in zip(gets, want, strict=True):
        _, i, status, length, digest, ins_r, refs_r, ins_s, refs_s, acks, sess, zrtt, retries = g
        log(f"guest GET {path.decode()} -> {status}, {length} bytes, sha256 {digest}; qpack received ins {ins_r} refs {refs_r}, sent ins {ins_s} refs {refs_s}, acks {acks}, session {sess}, 0-RTT {zrtt}")
        if status != "200" or int(length) != len(body) or digest != hashlib.sha256(body).hexdigest():
            raise RuntimeError(f"guest fetch of {path!r} failed: {g!r}")
        if int(refs_r) == 0:
            raise RuntimeError(f"guest decoded no dynamic references in the response to {path!r}")
        # A request sent as 0-RTT data is encoded before our SETTINGS are
        # known: static table only (RFC 9114 §7.2.4.2).
        if zrtt == "0" and (int(ins_s) == 0 or int(refs_s) == 0 or int(acks) == 0):
            raise RuntimeError(f"guest request {path!r} did not use our dynamic table")
    if gets[0][11] != "0":
        raise RuntimeError(f"the first guest request had no session to send 0-RTT with: {gets[0]!r}")
    if gets[1][11] != "2":
        raise RuntimeError(f"the resumed guest request was not accepted as 0-RTT data: {gets[1]!r}")
    if gets[0][10] != "1":
        raise RuntimeError("no session ticket stored by the guest")
    paths = [dict(h).get(b":path") for _, h in Server.requests]
    if paths != [b"/", b"/", b"/dgram", b"/big"]:
        raise RuntimeError(f"server saw requests {paths!r}")
    ip_auth = b"10.0.2.2:%d" % SERVER_PORT
    for _, hdrs in Server.requests[1:3]:
        d = dict(hdrs)
        if (d.get(b":method"), d.get(b":scheme"), d.get(b":authority"), d.get(b"user-agent")) != \
                (b"GET", b"https", ip_auth, b"ring0-h3"):
            raise RuntimeError(f"unexpected request headers {hdrs!r}")
    fetched = [Server.requests[0], Server.requests[3]]
    for (proto, hdrs), (path, _), auth in zip(fetched, want, (ip_auth, b"h3host.ring0.test:%d" % SERVER_PORT), strict=True):
        d = dict(hdrs)
        log(f"server request headers: {hdrs!r}")
        if (d.get(b":method"), d.get(b":scheme"), d.get(b":path"), d.get(b":authority"), d.get(b"user-agent")) != \
                (b"GET", b"https", path, auth, b"ring0-h3"):
            raise RuntimeError(f"unexpected request headers {hdrs!r}")
        h3 = proto.h3
        log("server qpack: encoder sent %d received %d, decoder sent %d received %d"
            % (h3._encoder_bytes_sent, h3._encoder_bytes_received, h3._decoder_bytes_sent, h3._decoder_bytes_received))
        early = proto._quic.tls.session_resumed and gets[1][11] == "2" and path == b"/big"
        if not early and (h3._encoder_bytes_received <= 3 or h3._decoder_bytes_sent == 0):
            raise RuntimeError("guest client did not use the dynamic table in its request")
        if h3._encoder_bytes_sent <= 3 or h3._decoder_bytes_received == 0:
            raise RuntimeError("guest client did not decode our dynamic-table response")
    resumed = [p._quic.tls.session_resumed for p, _ in fetched]
    log(f"server TLS session resumed per connection: {resumed!r}")
    if resumed != [False, True]:
        raise RuntimeError("the second guest connection did not resume the session")
    s = [int(x) for x in stats[0][1:]]
    log(f"guest server h3_stat 4..9: {s!r}")
    # 4 inserts received, 5 dynamic references decoded, 7 inserts sent,
    # 8 dynamic references encoded, 9 acknowledgments received.
    if s[0] == 0 or s[1] == 0 or s[3] == 0 or s[4] == 0 or s[5] == 0:
        raise RuntimeError(f"guest server statistics show no dynamic-table use: {s!r}")


async def session(ctrl, deadline):
    loop = asyncio.get_running_loop()
    line = await loop.run_in_executor(None, readline, ctrl, deadline)
    if line != "READY":
        raise RuntimeError(f"expected READY, got {line!r}")
    log("guest ready")
    await client_against_guest(GUEST_PORT)
    ctrl.sendall(b"GO\n")
    lines = []
    while not lines or not lines[-1].startswith("STATS "):
        lines.append(await loop.run_in_executor(None, readline, ctrl, deadline))
    check_guest(lines)


async def amain(deadline):
    with tempfile.TemporaryDirectory() as workdir:
        cf, kf = make_cert(workdir)
        cfg = QuicConfiguration(is_client=False, alpn_protocols=H3_ALPN, max_datagram_frame_size=65536)
        cfg.load_cert_chain(cf, kf)
        tickets = {}
        server = await serve("127.0.0.1", SERVER_PORT, configuration=cfg, create_protocol=Server,
                             session_ticket_fetcher=tickets.pop,
                             session_ticket_handler=lambda t: tickets.__setitem__(t.ticket, t))
        lsock = listen("127.0.0.1", CTRL_PORT, backlog=1)
        ready(CTRL_PORT, SERVER_PORT)
        lsock.setblocking(False)
        loop = asyncio.get_running_loop()
        ctrl, peer = await asyncio.wait_for(loop.sock_accept(lsock), deadline - time.monotonic())
        ctrl.setblocking(True)
        log("guest %s:%d connected" % peer)
        try:
            await session(ctrl, deadline)
        except Exception:
            done(ctrl, False)
            raise
        done(ctrl, True)
        while True:
            ctrl.settimeout(max(0.1, deadline - time.monotonic()))
            if not await loop.run_in_executor(None, ctrl.recv, 4096):
                break
        ctrl.close()
        server.close()


def main():
    global CTRL_PORT, SERVER_PORT, GUEST_PORT
    if not 5 <= len(sys.argv) <= 6:
        raise SystemExit(__doc__)
    udp_port = int(sys.argv[1])
    CTRL_PORT, SERVER_PORT, GUEST_PORT = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    seconds = int(sys.argv[5]) if len(sys.argv) > 5 else 170
    deadline = time.monotonic() + seconds
    with with_echo_probe("127.0.0.1", udp_port, deadline) as probe:
        try:
            asyncio.run(amain(deadline))
            log("ok")
            ok = True
        except Exception as e:
            log(f"FAILED: {e}")
            ok = False
    sys.exit(0 if ok and probe.ok else 1)

if __name__ == "__main__":
    import lifeline
    lifeline.bind_to_parent()
    main()
