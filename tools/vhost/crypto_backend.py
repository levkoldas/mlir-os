#!/usr/bin/env python3
"""virtio-crypto device (virtio 1.2 §5.9, device id 20) as a vhost-user
back-end for QEMU's generic `vhost-user-test-device-pci,virtio-id=20,
num_vqs=5,config_size=56`, with the cryptography package doing the
arithmetic.  QEMU's own virtio-crypto front end refuses every AEAD, HASH
and MAC session (and its builtin back-end offers AKCIPHER only when QEMU
has an RSA implementation), so this device model is the only way to run
those services.

Queues (§5.9.2): data queues 0..3, control queue 4 (= max_dataqueues);
every data queue serves every session (sessions are device-wide).  Each
queue has its own worker thread (vhost_user.py): the data queues run their
operations in parallel (the cryptography primitives release the GIL);
the session table and the counters are under the device lock, sessions
are immutable once created.  No
feature bits are offered (no VIRTIO_CRYPTO_F_REVISION_1, no stateless
modes): every request uses the fixed 72-byte layouts of
include/uapi/linux/virtio_crypto.h.  Configuration (§5.9.5, struct
virtio_crypto_config, 56 bytes): status VIRTIO_CRYPTO_S_HW_READY,
max_dataqueues 4, services CIPHER | HASH | MAC | AEAD | AKCIPHER, cipher
AES-ECB/CBC/CTR, hash SHA-1/224/256/384/512 (FIPS 180-4), MAC HMAC over
the same hashes (RFC 2104), AEAD GCM and ChaCha20-Poly1305, akcipher RSA
and ECDSA, max_cipher_key_len 32, max_auth_key_len 128, max_size 1 MiB.

Control queue (§5.9.7.2): readable struct virtio_crypto_op_ctrl_req (16-byte
header + 56-byte union) then the key; writable struct
virtio_crypto_session_input {le64 session_id; le32 status; le32 pad} for
CREATE_SESSION, struct virtio_crypto_inhdr {u8 status} for
DESTROY_SESSION.
  CIPHER_CREATE_SESSION: op_type SYM_OP_CIPHER (chaining: NOTSUPP),
    cipher_session_para {algo, keylen, op}; AES keys of 16/24/32 bytes.
  AEAD_CREATE_SESSION: aead_session_para {algo, key_len, hash_result_len
    (tag length), aad_len (the largest AAD the session accepts), op};
    GCM keys 16/24/32 with tags of 4, 8 or 12..16 bytes (SP 800-38D
    §5.2.1.2), ChaCha20-Poly1305 32-byte keys with 16-byte tags (RFC 8439).
  HASH_CREATE_SESSION: hash_session_para {algo, hash_result_len}; the
    result length must be 1 .. the digest length (the digest is truncated
    to it), no key.
  MAC_CREATE_SESSION: mac_session_para {algo, hash_result_len,
    auth_key_len}, then the HMAC key (1 .. 128 bytes); result length as
    for HASH.
  AKCIPHER_CREATE_SESSION (opcode 0x404): akcipher_session_para {algo,
    keytype (PUBLIC 1, PRIVATE 2), keylen, u}, then the key.  RSA:
    u = {padding_algo, hash_algo}, PKCS#1 v1.5 padding (1) with SHA-1/
    224/256/384/512 (RAW padding: NOTSUPP), keys DER RSAPublicKey /
    RSAPrivateKey (RFC 8017 §A.1).  ECDSA: u = {curve_id}, NIST P-256
    (3) only, public key the SEC 1 §2.3.3 uncompressed point, private key
    DER ECPrivateKey (RFC 5915).  A key that does not parse: ERR.
  *_DESTROY_SESSION (AKCIPHER: 0x405): unknown id (or an id of another
    service): ERR.
  Algorithms or services the configuration does not list: NOTSUPP; bad key
  or tag length, bad op: ERR; more than 256 live sessions: NOSPC.

Data queue (§5.9.7.3): readable struct virtio_crypto_op_data_req (24-byte
header {opcode, algo, session_id, flag} + 48-byte union), then the
variable-length part; writable dst_data then the 1-byte status.  The
used length is always dst_data_len + 1 (the status is the last byte); dst
is zeroed when the status is not OK, so a failed authentication returns
no plaintext.
  CIPHER_ENCRYPT/DECRYPT: cipher_para {iv_len, src_data_len,
    dst_data_len}, op_type SYM_OP_CIPHER; readable iv, src.
    ECB takes no IV, CBC/CTR a 16-byte IV; ECB/CBC need whole blocks.
  AEAD_ENCRYPT/DECRYPT: aead_data_flf {iv_len, aad_len, src_data_len,
    dst_data_len, tag_len} (§5.9.7.7); readable iv, src, aad in that
    order.  Encrypt: dst = ciphertext || tag, dst_data_len >= src + tag.
    Decrypt: src = ciphertext || tag, dst_data_len >= src - tag; a tag that
    does not verify is BADMSG.  iv_len must be 12 (a 16-byte GCM J0 is
    NOTSUPP); tag_len must equal the session's and aad_len must not exceed
    it (ERR).
  HASH / MAC: hash_para {src_data_len, hash_result_len}; readable src;
    writable the hash_result_len-byte digest (the session's length).
  AKCIPHER_ENCRYPT/DECRYPT/SIGN/VERIFY (0x400..0x403): akcipher_para
    {src_data_len, dst_data_len}; readable src (and dst for VERIFY), the
    other operations write dst.  RSA: ENCRYPT and DECRYPT are PKCS#1
    v1.5 encryption (RFC 8017 §7.2; DECRYPT zero-pads the message to
    dst_data_len), SIGN takes the digest and writes the
    k-byte RSASSA-PKCS1-v1_5 signature (§8.2, DigestInfo of the session's
    hash), VERIFY takes signature (src) and digest (dst).  ECDSA: SIGN
    takes the digest and writes the DER ECDSA-Sig-Value (RFC 3279
    §2.2.3) zero-padded to dst_data_len; VERIFY takes it back as src;
    ENCRYPT/DECRYPT: NOTSUPP.  SIGN and DECRYPT need a private key.  A
    signature that does not verify: KEY_REJECTED.
  The opcode must match the session's service (and for CIPHER/AEAD the
  direction) and the header algo the session's algorithm (ERR); an
  unknown session is INVSESS.

Every session operation and data request is logged on stdout
("crypto_backend: ..."), with a summary of the counts at disconnect.

Costs: O(request bytes) per request; sessions are a dict by id.

usage: crypto_backend.py SOCKET
"""

import struct
import sys

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, hmac, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, utils
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

import vhost_user as vu

OK, ERR, BADMSG, NOTSUPP, INVSESS, NOSPC, KEY_REJECTED = 0, 1, 2, 3, 4, 5, 6
STATUS = {OK: "OK", ERR: "ERR", BADMSG: "BADMSG", NOTSUPP: "NOTSUPP",
          INVSESS: "INVSESS", NOSPC: "NOSPC", KEY_REJECTED: "KEY_REJECTED"}

SERVICE_CIPHER, SERVICE_HASH, SERVICE_MAC, SERVICE_AEAD, SERVICE_AKCIPHER = 0, 1, 2, 3, 4
SERVICE_NAMES = {SERVICE_CIPHER: "cipher", SERVICE_HASH: "hash", SERVICE_MAC: "mac",
                 SERVICE_AEAD: "aead", SERVICE_AKCIPHER: "akcipher"}
# virtio_crypto.h: VIRTIO_CRYPTO_HASH_SHA1 2 .. SHA_512 6; the MAC
# numbering HMAC_SHA1 2 .. HMAC_SHA_512 6 is the same.
HASHES = {2: ("sha1", hashes.SHA1), 3: ("sha224", hashes.SHA224), 4: ("sha256", hashes.SHA256),
          5: ("sha384", hashes.SHA384), 6: ("sha512", hashes.SHA512)}
# VIRTIO_CRYPTO_RSA_SHA1 5, SHA256 6, SHA384 7, SHA512 8, SHA224 9.
RSA_HASHES = {5: ("sha1", hashes.SHA1), 6: ("sha256", hashes.SHA256), 7: ("sha384", hashes.SHA384),
              8: ("sha512", hashes.SHA512), 9: ("sha224", hashes.SHA224)}
AKCIPHER_RSA, AKCIPHER_ECDSA = 1, 2
RSA_PKCS1_PADDING = 1
CURVE_NIST_P256 = 3
KEY_PUBLIC, KEY_PRIVATE = 1, 2
AK_ENCRYPT, AK_DECRYPT, AK_SIGN, AK_VERIFY = 0, 1, 2, 3
AK_NAMES = {AK_ENCRYPT: "enc", AK_DECRYPT: "dec", AK_SIGN: "sign", AK_VERIFY: "verify"}
CIPHER_AES_ECB, CIPHER_AES_CBC, CIPHER_AES_CTR = 2, 3, 4
AEAD_GCM, AEAD_CHACHA20_POLY1305 = 1, 3
CIPHER_NAMES = {CIPHER_AES_ECB: "aes-ecb", CIPHER_AES_CBC: "aes-cbc", CIPHER_AES_CTR: "aes-ctr"}
AEAD_NAMES = {AEAD_GCM: "gcm", AEAD_CHACHA20_POLY1305: "chacha20-poly1305"}
OP_ENCRYPT, OP_DECRYPT = 1, 2
SYM_OP_CIPHER = 1

MAX_KEY = 32
MAX_AUTH_KEY = 128
MAX_SIZE = 1 << 20
MAX_SESSIONS = 256
GCM_TAGS = {4, 8, 12, 13, 14, 15, 16}


class Fail(Exception):
    def __init__(self, status, why):
        self.status = status
        self.why = why


class Session:
    def __init__(self, service, algo, key, op, tag_len=0, aad_len=0, hash_cls=None, private=False):
        self.service = service
        self.algo = algo
        self.key = key
        self.op = op
        self.tag_len = tag_len      # AEAD tag / HASH and MAC result length
        self.aad_len = aad_len
        self.hash_cls = hash_cls    # HASH, MAC, RSA
        self.private = private      # AKCIPHER key type


DATA_QUEUES = 4


def digest_alg(n):
    """A hash algorithm of digest size n, for utils.Prehashed: ECDSA signs a
    digest of any length."""
    sizes = {20: hashes.SHA1, 28: hashes.SHA224, 32: hashes.SHA256, 48: hashes.SHA384, 64: hashes.SHA512}
    if n not in sizes:
        raise Fail(ERR, f"digest of {n} bytes")
    return sizes[n]()


class Crypto(vu.Device):
    protocol_features = 1 << vu.PROTO_CONFIG
    num_queues = DATA_QUEUES + 1

    def __init__(self):
        self.sessions = {}
        self.next_id = 1
        self.counts = {}

    def log(self, msg):
        print(f"crypto_backend: {msg}\n", end="", flush=True)  # one write per line: threads log too

    def count(self, key):
        with self.lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def config(self):
        services = sum(1 << sv for sv in SERVICE_NAMES)
        digests = sum(1 << a for a in HASHES)
        return struct.pack("<12IQ", 1, DATA_QUEUES, services,
                           1 << CIPHER_AES_ECB | 1 << CIPHER_AES_CBC | 1 << CIPHER_AES_CTR,
                           0, digests, digests, 0, 1 << AEAD_GCM | 1 << AEAD_CHACHA20_POLY1305,
                           MAX_KEY, MAX_AUTH_KEY, 1 << AKCIPHER_RSA | 1 << AKCIPHER_ECDSA, MAX_SIZE)

    def reset(self):
        self.log("device reset: sessions dropped")
        with self.lock:
            self.sessions.clear()

    def kick(self, q):
        handler = self.control if q.index == DATA_QUEUES else self.data
        done = []
        while (chain := q.pop()) is not None:
            done.append((chain, handler(chain)))
            if q.index < DATA_QUEUES:
                self.count(f"dataq{q.index}")
        if done:
            old = q.used_idx
            q.push_many(done)
            q.notify(old)

    # ---- control queue ----

    def control(self, chain):
        req = chain.read()
        if len(req) < 72:
            self.log(f"control request of {len(req)} bytes")
            return 0
        opcode, = struct.unpack_from("<I", req)
        service, op = opcode >> 8, opcode & 0xFF
        akcipher = service == SERVICE_AKCIPHER
        if op == (5 if akcipher else 3):
            sid, = struct.unpack_from("<Q", req, 16)
            with self.lock:
                s = self.sessions.get(sid)
                if s is None or s.service != service:
                    status = ERR
                else:
                    del self.sessions[sid]
                    status = OK
            self.count(f"destroy-{STATUS[status]}")
            self.log(f"destroy service={service} session={sid} status={STATUS[status]}")
            return chain.write(bytes([status]))
        try:
            if service not in SERVICE_NAMES or op != (4 if akcipher else 2):
                raise Fail(NOTSUPP, f"opcode {opcode:#x}")
            s, what = {SERVICE_CIPHER: self.cipher_session, SERVICE_HASH: self.hash_session,
                       SERVICE_MAC: self.mac_session, SERVICE_AEAD: self.aead_session,
                       SERVICE_AKCIPHER: self.akcipher_session}[service](req)
            with self.lock:
                if len(self.sessions) >= MAX_SESSIONS:
                    raise Fail(NOSPC, "session table full")
                sid = self.next_id
                self.next_id += 1
                self.sessions[sid] = s
            status = OK
        except Fail as f:
            sid, status, what = 0, f.status, f.why
        self.count(f"create-{STATUS[status]}")
        self.log(f"create {what} session={sid} status={STATUS[status]}")
        return chain.write(struct.pack("<QII", sid, status, 0))

    @staticmethod
    def key(req, keylen, limit=MAX_KEY):
        if keylen == 0 or keylen > limit or len(req) != 72 + keylen:
            raise Fail(ERR, f"key length {keylen} ({len(req) - 72} bytes sent)")
        return bytes(req[72:72 + keylen])

    @staticmethod
    def result_len(algo, result_len, what):
        if algo not in HASHES:
            raise Fail(NOTSUPP, what)
        cls = HASHES[algo][1]
        if not 1 <= result_len <= cls.digest_size:
            raise Fail(ERR, what)
        return cls

    def hash_session(self, req):
        algo, result_len = struct.unpack_from("<II", req, 16)
        what = f"hash algo={HASHES.get(algo, (algo,))[0]} result={result_len}"
        cls = self.result_len(algo, result_len, what)
        if len(req) != 72:
            raise Fail(ERR, f"{what} with {len(req) - 72} extra bytes")
        return Session(SERVICE_HASH, algo, b"", 0, result_len, hash_cls=cls), what

    def mac_session(self, req):
        algo, result_len, keylen = struct.unpack_from("<III", req, 16)
        what = f"mac algo=hmac-{HASHES.get(algo, (algo,))[0]} keylen={keylen} result={result_len}"
        cls = self.result_len(algo, result_len, what)
        key = self.key(req, keylen, MAX_AUTH_KEY)
        return Session(SERVICE_MAC, algo, key, 0, result_len, hash_cls=cls), what

    def akcipher_session(self, req):
        algo, keytype, keylen, para0, para1 = struct.unpack_from("<5I", req, 16)
        kind = {KEY_PUBLIC: "public", KEY_PRIVATE: "private"}.get(keytype, keytype)
        what = f"keytype={kind} keylen={keylen}"
        if keytype not in (KEY_PUBLIC, KEY_PRIVATE):
            raise Fail(ERR, f"akcipher {what}")
        der = self.key(req, keylen, MAX_SIZE)
        private = keytype == KEY_PRIVATE
        if algo == AKCIPHER_RSA:
            what = f"akcipher algo=rsa {what} padding={para0} hash={RSA_HASHES.get(para1, (para1,))[0]}"
            if para0 != RSA_PKCS1_PADDING or para1 not in RSA_HASHES:
                raise Fail(NOTSUPP, what)
            try:
                key = (serialization.load_der_private_key(der, None) if private
                       else serialization.load_der_public_key(der))
            except ValueError:
                raise Fail(ERR, f"{what} malformed key") from None
            if not isinstance(key, (rsa.RSAPrivateKey, rsa.RSAPublicKey)):
                raise Fail(ERR, f"{what} not an RSA key")
            return Session(SERVICE_AKCIPHER, algo, key, 0, hash_cls=RSA_HASHES[para1][1], private=private), what
        if algo == AKCIPHER_ECDSA:
            what = f"akcipher algo=ecdsa {what} curve={para0}"
            if para0 != CURVE_NIST_P256:
                raise Fail(NOTSUPP, what)
            try:
                key = (serialization.load_der_private_key(der, None) if private
                       else ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), der))
            except ValueError:
                raise Fail(ERR, f"{what} malformed key") from None
            if not isinstance(key, (ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey)) or \
                    not isinstance(key.curve, ec.SECP256R1):
                raise Fail(ERR, f"{what} not a P-256 key")
            return Session(SERVICE_AKCIPHER, algo, key, 0, private=private), what
        raise Fail(NOTSUPP, f"akcipher algo={algo} {what}")

    def cipher_session(self, req):
        algo, keylen, op = struct.unpack_from("<III", req, 16)
        op_type, = struct.unpack_from("<I", req, 64)
        what = f"cipher algo={CIPHER_NAMES.get(algo, algo)} keylen={keylen} op={op}"
        if op_type != SYM_OP_CIPHER:
            raise Fail(NOTSUPP, f"{what} op_type={op_type}")
        if algo not in CIPHER_NAMES:
            raise Fail(NOTSUPP, what)
        if keylen not in (16, 24, 32) or op not in (OP_ENCRYPT, OP_DECRYPT):
            raise Fail(ERR, what)
        return Session(SERVICE_CIPHER, algo, self.key(req, keylen), op), what

    def aead_session(self, req):
        algo, keylen, tag_len, aad_len, op = struct.unpack_from("<5I", req, 16)
        what = (f"aead algo={AEAD_NAMES.get(algo, algo)} keylen={keylen} "
                f"taglen={tag_len} aadlen={aad_len} op={op}")
        if algo not in AEAD_NAMES:
            raise Fail(NOTSUPP, what)
        if algo == AEAD_GCM:
            good = keylen in (16, 24, 32) and tag_len in GCM_TAGS
        else:
            good = keylen == 32 and tag_len == 16
        if not good or op not in (OP_ENCRYPT, OP_DECRYPT):
            raise Fail(ERR, what)
        return Session(SERVICE_AEAD, algo, self.key(req, keylen), op, tag_len, aad_len), what

    # ---- data queue ----

    def data(self, chain):
        req = chain.read()
        if len(req) < 72 or chain.write_len < 1:
            self.log(f"data request of {len(req)} bytes, {chain.write_len} writable")
            return 0
        opcode, algo, sid = struct.unpack_from("<IIQ", req)
        dst_room = chain.write_len - 1
        service, low = opcode >> 8, opcode & 0xFF
        if service in (SERVICE_CIPHER, SERVICE_AEAD):
            name = f"{SERVICE_NAMES[service]}-{'dec' if low & 1 else 'enc'}"
        elif service == SERVICE_AKCIPHER:
            name = f"akcipher-{AK_NAMES.get(low, low)}"
        else:
            name = SERVICE_NAMES.get(service, f"opcode-{opcode:#x}")
        try:
            sym = service in (SERVICE_CIPHER, SERVICE_AEAD)
            valid = {SERVICE_CIPHER: (0, 1), SERVICE_HASH: (0,), SERVICE_MAC: (0,),
                     SERVICE_AEAD: (0, 1), SERVICE_AKCIPHER: tuple(AK_NAMES)}
            if low not in valid.get(service, ()):
                raise Fail(NOTSUPP, f"opcode {opcode:#x}")
            s = self.sessions.get(sid)
            if s is None:
                raise Fail(INVSESS, f"session {sid}")
            if service != s.service or (sym and low + 1 != s.op) or algo != s.algo:
                raise Fail(ERR, f"opcode {opcode:#x} algo {algo} on session {sid}")
            if service == SERVICE_CIPHER:
                out, what = self.cipher_op(s, req, dst_room)
            elif service == SERVICE_AEAD:
                out, what = self.aead_op(s, req, dst_room)
            elif service == SERVICE_AKCIPHER:
                out, what = self.akcipher_op(s, low, req, dst_room)
            else:
                out, what = self.digest_op(s, req, dst_room)
            status = OK
        except Fail as f:
            out, what, status = b"", f.why, f.status
        self.count(f"{name}-{STATUS[status]}")
        self.log(f"op {name} session={sid} {what} status={STATUS[status]}")
        chain.write(out.ljust(dst_room, b"\0"))
        chain.write(bytes([status]), dst_room)
        return chain.write_len

    @staticmethod
    def parts(req, lens, dst_len, dst_room):
        if sum(lens) + dst_len > MAX_SIZE:
            raise Fail(ERR, f"request of {sum(lens) + dst_len} bytes exceeds max_size")
        if len(req) != 72 + sum(lens) or dst_room != dst_len:
            raise Fail(ERR, f"buffers {len(req) - 72}+{dst_room} for lengths {lens}+{dst_len}")
        out, off = [], 72
        for n in lens:
            out.append(bytes(req[off:off + n]))
            off += n
        return out

    def cipher_op(self, s, req, dst_room):
        iv_len, src_len, dst_len = struct.unpack_from("<III", req, 24)
        op_type, = struct.unpack_from("<I", req, 64)
        what = f"iv={iv_len} src={src_len} dst={dst_len}"
        if op_type != SYM_OP_CIPHER:
            raise Fail(NOTSUPP, f"{what} op_type={op_type}")
        iv, src = self.parts(req, (iv_len, src_len), dst_len, dst_room)
        if dst_len < src_len:
            raise Fail(ERR, what)
        if s.algo == CIPHER_AES_ECB:
            if iv_len or src_len % 16:
                raise Fail(ERR, what)
            mode = modes.ECB()
        elif s.algo == CIPHER_AES_CBC:
            if iv_len != 16 or src_len % 16:
                raise Fail(ERR, what)
            mode = modes.CBC(iv)
        else:
            if iv_len != 16:
                raise Fail(ERR, what)
            mode = modes.CTR(iv)
        c = Cipher(algorithms.AES(s.key), mode)
        ctx = c.encryptor() if s.op == OP_ENCRYPT else c.decryptor()
        return ctx.update(src) + ctx.finalize(), what

    def aead_op(self, s, req, dst_room):
        iv_len, aad_len, src_len, dst_len, tag_len = struct.unpack_from("<5I", req, 24)
        what = f"iv={iv_len} aad={aad_len} src={src_len} dst={dst_len} tag={tag_len}"
        iv, src, aad = self.parts(req, (iv_len, src_len, aad_len), dst_len, dst_room)
        if iv_len != 12:
            raise Fail(NOTSUPP, what)
        if tag_len != s.tag_len or aad_len > s.aad_len:
            raise Fail(ERR, what)
        if s.op == OP_ENCRYPT:
            if dst_len < src_len + tag_len:
                raise Fail(ERR, what)
            if s.algo == AEAD_GCM:
                enc = Cipher(algorithms.AES(s.key), modes.GCM(iv)).encryptor()
                enc.authenticate_additional_data(aad)
                ct = enc.update(src) + enc.finalize()
                return ct + enc.tag[:tag_len], what
            return ChaCha20Poly1305(s.key).encrypt(iv, src, aad), what
        if src_len < tag_len or dst_len < src_len - tag_len:
            raise Fail(ERR, what)
        ct, tag = src[:src_len - tag_len], src[src_len - tag_len:]
        try:
            if s.algo == AEAD_GCM:
                dec = Cipher(algorithms.AES(s.key), modes.GCM(iv, tag, min_tag_length=tag_len)).decryptor()
                dec.authenticate_additional_data(aad)
                return dec.update(ct) + dec.finalize(), what
            return ChaCha20Poly1305(s.key).decrypt(iv, ct + tag, aad), what
        except InvalidTag:
            raise Fail(BADMSG, f"{what} tag mismatch") from None

    def digest_op(self, s, req, dst_room):
        src_len, result_len = struct.unpack_from("<II", req, 24)
        what = f"src={src_len} result={result_len}"
        src, = self.parts(req, (src_len,), result_len, dst_room)
        if result_len != s.tag_len:
            raise Fail(ERR, what)
        if s.service == SERVICE_HASH:
            h = hashes.Hash(s.hash_cls())
        else:
            h = hmac.HMAC(s.key, s.hash_cls())
        h.update(src)
        return h.finalize()[:result_len], what

    def akcipher_op(self, s, op, req, dst_room):
        src_len, dst_len = struct.unpack_from("<II", req, 24)
        what = f"src={src_len} dst={dst_len}"
        verify = op == AK_VERIFY
        if verify:
            src, dst = self.parts(req, (src_len, dst_len), 0, dst_room)
        else:
            src, = self.parts(req, (src_len,), dst_len, dst_room)
        if op in (AK_SIGN, AK_DECRYPT) and not s.private:
            raise Fail(ERR, f"{what} needs a private key")
        key = s.key
        pub = key.public_key() if s.private else key
        if s.algo == AKCIPHER_RSA:
            k = pub.key_size // 8
            prehashed = utils.Prehashed(s.hash_cls())
            if op == AK_ENCRYPT:
                if dst_len != k:
                    raise Fail(ERR, what)
                return pub.encrypt(src, padding.PKCS1v15()), what
            if op == AK_DECRYPT:
                try:
                    out = key.decrypt(src, padding.PKCS1v15())
                except ValueError:
                    raise Fail(ERR, f"{what} bad padding") from None
                if len(out) > dst_len:
                    raise Fail(ERR, what)
                return out, what
            if op == AK_SIGN:
                if dst_len != k or src_len != s.hash_cls.digest_size:
                    raise Fail(ERR, what)
                return key.sign(src, padding.PKCS1v15(), prehashed), what
            if dst_len != s.hash_cls.digest_size:
                raise Fail(ERR, what)
            try:
                pub.verify(src, dst, padding.PKCS1v15(), prehashed)
            except InvalidSignature:
                raise Fail(KEY_REJECTED, f"{what} bad signature") from None
            return b"", what
        if op in (AK_ENCRYPT, AK_DECRYPT):
            raise Fail(NOTSUPP, what)
        # ECDSA signs and verifies the digest as given (SEC 1 §4.1.3 step 5
        # truncates it to the order's length).
        alg = ec.ECDSA(utils.Prehashed(digest_alg(src_len if op == AK_SIGN else dst_len)))
        if op == AK_SIGN:
            sig = key.sign(src, alg)
            if len(sig) > dst_len:
                raise Fail(ERR, f"{what} signature of {len(sig)} bytes")
            return sig, what
        try:
            pub.verify(src, dst, alg)
        except InvalidSignature:
            raise Fail(KEY_REJECTED, f"{what} bad signature") from None
        return b"", what

    def summary(self):
        counts = " ".join(f"{k}={v}" for k, v in sorted(self.counts.items()))
        self.log(f"summary sessions_live={len(self.sessions)} {counts}")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.rsplit("usage: ", 1)[1])
    dev = Crypto()
    try:
        vu.serve(dev, sys.argv[1])
    finally:
        dev.summary()


if __name__ == "__main__":
    main()
