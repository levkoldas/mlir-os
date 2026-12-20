// virtio-crypto driver (virtio 1.2 §5.9), fixed-size (non-MUX) requests:
// no device feature bits are negotiated (VIRTIO_CRYPTO_F_REVISION_1 and the
// *_STATELESS_MODE bits are not requested).  The control queue (index
// max_dataqueues, §5.9.2) carries session create/destroy; data queues
// 0 .. n - 1 carry operations.  Queue model (io/vqset.mlir): n =
// min(max_dataqueues, CPUs) data queues are created before DRIVER_OK; an
// operation goes to the submitting CPU's queue (cpu mod n, Linux blk-mq's
// map; Linux's virtio_crypto submits every operation on data queue 0 and
// leaves the others idle), whose MSI-X vector follows the first CPU
// submitting on it.
// Picking the queue is O(1).  Sessions belong to the device, not to a
// queue (§5.9.7.2.1: the create request's queue_id is 0, as in Linux), so
// any data queue may use any session.  The configuration (§5.9.5) must
// report VIRTIO_CRYPTO_S_HW_READY; its service bits (CIPHER 0, HASH 1, MAC
// 2, AEAD 3, AKCIPHER 4) and algorithm masks (cipher_algo_l/h, hash_algo,
// mac_algo_l/h, aead_algo, akcipher_algo) gate every session (-EOPNOTSUPP
// for anything the device does not advertise), as do max_cipher_key_len
// (CIPHER, AEAD keys), max_auth_key_len (MAC keys) and max_size
// (AKCIPHER keys).
//
// Sessions (§5.9.7.2.1): CIPHER (struct virtio_crypto_sym_create_session_req
// with op_type SYM_OP_CIPHER, key as a separate readable buffer), HASH
// (virtio_crypto_hash_create_session_req {algo, hash_result_len}, no key),
// MAC (virtio_crypto_mac_create_session_req {algo, hash_result_len,
// auth_key_len}, key after it), AEAD (virtio_crypto_aead_create_session_req,
// key after it) and AKCIPHER (virtio_crypto_akcipher_create_session_req
// {algo, keytype, keylen, RSA {padding_algo, hash_algo} | ECDSA {curve_id}},
// key after it; opcode AKCIPHER_CREATE_SESSION 0x404).  AKCIPHER keys are
// DER, as Linux's virtio_crypto_akcipher and QEMU send them: RSA
// RSAPublicKey / RSAPrivateKey (RFC 8017 §A.1); ECDSA the SEC 1 §2.3.3
// uncompressed point (public) / ECPrivateKey (RFC 5915, private).  The
// device answers with struct virtio_crypto_session_input {session_id,
// status}.  DESTROY_SESSION (AKCIPHER: 0x405) answers a 1-byte status.
// Records in layout/crypto.mlir (control requests @vcrypto_*_create /
// @vcrypto_destroy, data requests @vcrypto_*_data, @vcrypto_session_input,
// @virtio_crypto_config).
// Operations (§5.9.7.3): struct virtio_crypto_op_data_req (72 bytes),
// then the variable-length part readable (CIPHER: iv, src; AEAD §5.9.7.7:
// iv, src, aad; HASH / MAC §5.9.7.5-6: src; AKCIPHER §5.9.7.8: src, and for
// VERIFY also dst), destination and the 1-byte status writable (HASH / MAC:
// the hash_result_len-byte digest).  AEAD requests carry tag_len in the
// fixed part; the device appends the tag to the ciphertext on encryption
// and takes ciphertext || tag as the source on decryption.  AKCIPHER SIGN
// takes the message digest as src and writes the signature (RSA: k bytes;
// ECDSA: DER ECDSA-Sig-Value, RFC 3279 §2.2.3, zero-padded to dst_len);
// VERIFY reads the signature as src and the digest as dst and answers OK
// or KEY_REJECTED.  Device status maps OK 0, ERR -EIO, BADMSG -EBADMSG,
// NOTSUPP -EOPNOTSUPP, INVSESS -EINVAL, NOSPC -ENOSPC, KEY_REJECTED
// -EKEYREJECTED.  Every operation is one vq_call: O(request bytes) for the
// device, O(1) for the driver; vcrypto_aead_batch instead posts n AEAD
// requests at once over all data queues and then waits.
//
//   vcrypto_probe(pci) -> 0|err          bind the first device (device_init);
//                                        -EBUSY for a second one
//   vcrypto_remove(pci) -> 0|-ENODEV     unbind it (device_remove, below)
//   vcrypto_services() -> crypto_services mask (0 without a device)
//   vcrypto_cipher_algos() -> cipher_algo_h << 32 | cipher_algo_l
//   vcrypto_hash_algos() -> hash_algo mask (SHA1 2, SHA-224 3, SHA-256 4,
//       SHA-384 5, SHA-512 6, ...)
//   vcrypto_mac_algos() -> mac_algo_h << 32 | mac_algo_l (HMAC-SHA1 2,
//       HMAC-SHA-224 3, HMAC-SHA-256 4, HMAC-SHA-384 5, HMAC-SHA-512 6, ...)
//   vcrypto_aead_algos() -> aead_algo mask
//   vcrypto_akcipher_algos() -> akcipher_algo mask (RSA 1, ECDSA 2)
//   vcrypto_cipher_session(algo, key, keylen, op, out_id) -> 0|err
//       op VIRTIO_CRYPTO_OP_ENCRYPT 1 / DECRYPT 2; *out_id = session id
//   vcrypto_hash_session(algo, result_len, out_id) -> 0|err
//   vcrypto_mac_session(algo, key, keylen, result_len, out_id) -> 0|err
//   vcrypto_aead_session(algo, key, keylen, taglen, aadlen, op, out_id)
//       -> 0|err
//   vcrypto_akcipher_session(algo, keytype, key, keylen, para0, para1,
//       out_id) -> 0|err   keytype PUBLIC 1 / PRIVATE 2; RSA: para0
//       padding (RAW 0, PKCS1 1), para1 hash (VIRTIO_CRYPTO_RSA_SHA1 5,
//       SHA256 6, SHA384 7, SHA512 8, SHA224 9); ECDSA: para0 curve
//       (NIST_P256 3, ...), para1 0
//   vcrypto_session_destroy(service, id) -> 0|err   service CIPHER 0,
//       HASH 1, MAC 2, AEAD 3, AKCIPHER 4
//   vcrypto_cipher(id, algo, op, iv, ivlen, src, dst, len) -> 0|err
//   vcrypto_hash(id, algo, src, len, out, outlen) -> 0|err   out = the
//       session's digest (outlen = its result_len)
//   vcrypto_mac(id, algo, src, len, out, outlen) -> 0|err
//   vcrypto_aead(id, algo, op, iv, ivlen, aad, aadlen, src, srclen, dst,
//       dstlen, taglen) -> 0|err        encrypt: dst = ciphertext || tag
//       (dstlen >= srclen + taglen); decrypt: src = ciphertext || tag,
//       dst = plaintext (dstlen >= srclen - taglen), -EBADMSG when the tag
//       does not verify
//   vcrypto_aead_batch(id, algo, op, jobs, n) -> 0|err   n AEAD
//       operations of one session described by @aead_job records
//       (layout/aead.mlir; encrypt: dst = out, len + 16 bytes; decrypt:
//       src = in, len bytes incl. the tag, dst = out, len - 16 bytes),
//       posted asynchronously round-robin over all data queues starting
//       at the caller's, each queue kicked once, then awaited (a waiter
//       per request, completed by the data queues' callback); each job's
//       @status = 0 | -EBADMSG | errno; returns the first errno other
//       than -EBADMSG.  O(n) driver work, the device's latency once per
//       batch rather than per request (crypto/offload.mlir's device
//       path)
//   vcrypto_akcipher(id, algo, op, src, srclen, dst, dstlen) -> 0|err
//       op ENCRYPT 0, DECRYPT 1, SIGN 2, VERIFY 3 (the AKCIPHER opcodes'
//       low byte); VERIFY: src = signature, dst = digest (both read),
//       -EKEYREJECTED for a signature that does not verify
//   vcrypto_queues() -> data queue set (io/vqset.mlir) | null without a
//       device
//
// Removal (hot-plug, io/pciehp.mlir through device_remove): every request
// enters a user count before it loads its queue; vcrypto_remove closes the
// device (requests in flight end with -EIO), unpublishes the queues and
// the service mask, waits until no request is inside, frees the queue set
// and drops the claim.
module {
  llvm.mlir.global internal @vc_claimed(0 : i64) {alignment = 8 : i64} : i64
  // The bound device (vcrypto_remove matches it) and the callers inside a
  // request (vcrypto_remove waits for none before freeing the queue set).
  llvm.mlir.global internal @vc_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vc_users(0 : i64) {alignment = 8 : i64} : i64
  // Data queue set (io/vqset.mlir), published after DRIVER_OK.
  llvm.mlir.global internal @vc_dqs() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vc_cq() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vc_services(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_cipher(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_aead(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_maxkey(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_hash(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_mac(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_akcipher(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_maxauth(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @vc_maxsize(0 : i64) {alignment = 8 : i64} : i64
  // Indexed by device status: OK, ERR, BADMSG, NOTSUPP, INVSESS, NOSPC,
  // KEY_REJECTED.
  llvm.mlir.global internal constant @vc_errnos(dense<[0, -5, -74, -95, -22, -28, -129]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @msg_ready("vcrypto: ready, services \00")
  llvm.mlir.global internal constant @msg_bad("vcrypto: setup failed \00")
  llvm.mlir.global internal constant @msg_gone("vcrypto: removed\0A\00")
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @virtio_cfg_read32(!llvm.ptr, i64) -> i64
  llvm.func @virtio_cfg_read64(!llvm.ptr, i64) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_new(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  func.func private @vqset_pick(!llvm.ptr) -> !llvm.ptr
  func.func private @vqset_index(!llvm.ptr) -> i64
  func.func private @vqset_count(!llvm.ptr) -> i64
  func.func private @vqset_vq(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @vq_kick(!llvm.ptr)
  llvm.func @vq_wait_unstolen(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vq_waiter_init(!llvm.ptr)
  func.func private @vq_waiter_complete(!llvm.ptr, i64)
  llvm.func @vq_waiter_result(!llvm.ptr) -> i64
  llvm.func @vq_reset(!llvm.ptr) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @vq_call(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @virtio_status_errno(i64, !llvm.ptr, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)

  func.func private @gget(%g: !llvm.ptr) -> i64 {
    %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @bit(%mask: i64, %b: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %inr = arith.cmpi ule, %b, %c63 : i64
    %bs = arith.select %inr, %b, %c0 : i64
    %m = arith.shli %c1, %bs : i64
    %a = arith.andi %mask, %m : i64
    %set = arith.cmpi ne, %a, %c0 : i64
    %r = arith.andi %set, %inr : i1
    return %r : i1
  }
  // Device status (§5.9.7.1 VIRTIO_CRYPTO_OK..KEY_REJECTED) -> errno.
  func.func private @dev_errno(%s: i64) -> i64 {
    %t = llvm.mlir.addressof @vc_errnos : !llvm.ptr
    %n = arith.constant 7 : i64
    %e = func.call @virtio_status_errno(%s, %t, %n) : (i64, !llvm.ptr, i64) -> i64
    return %e : i64
  }

  func.func @vcrypto_queues() -> !llvm.ptr {
    %g = llvm.mlir.addressof @vc_dqs : !llvm.ptr
    %s = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %s : !llvm.ptr
  }
  // This CPU's data queue, null without a device.
  func.func private @data_queue() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @vc_dqs : !llvm.ptr
    %set = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %set, %null : !llvm.ptr
    %q = scf.if %none -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %p = func.call @vqset_pick(%set) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    }
    return %q : !llvm.ptr
  }
  func.func private @control_queue() -> !llvm.ptr {
    %g = llvm.mlir.addressof @vc_cq : !llvm.ptr
    %q = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    return %q : !llvm.ptr
  }

  // vq_call on this CPU's data queue (`data`) or the control queue
  // (-ENODEV without a device); the request must make the device write
  // exactly `want` bytes.  Returns 0 or an errno.
  func.func private @call(%data: i1, %sg: !llvm.ptr, %nout: i64, %nin: i64, %want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %eio = arith.constant -5 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %vcu1 = llvm.mlir.addressof @vc_users : !llvm.ptr
    llvm.call @drv_enter(%vcu1) : (!llvm.ptr) -> ()
    %q = scf.if %data -> (!llvm.ptr) {
      %x = func.call @data_queue() : () -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    } else {
      %x = func.call @control_queue() : () -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
    %r = scf.if %noq -> (i64) {
      scf.yield %enodev : i64
    } else {
      %tmo = arith.constant 1000000000 : i64
      %got = llvm.call @vq_call(%q, %sg, %nout, %nin, %tmo) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %failed = arith.cmpi slt, %got, %c0 : i64
      %exact = arith.cmpi eq, %got, %want : i64
      %bad = arith.select %failed, %got, %eio : i64
      %res = arith.select %exact, %c0, %bad : i64
      scf.yield %res : i64
    }
    %vcu2 = llvm.mlir.addressof @vc_users : !llvm.ptr
    llvm.call @drv_exit(%vcu2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @vcrypto_services() -> i64 {
    %g = llvm.mlir.addressof @vc_services : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @vcrypto_cipher_algos() -> i64 {
    %g = llvm.mlir.addressof @vc_cipher : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @vcrypto_hash_algos() -> i64 {
    %g = llvm.mlir.addressof @vc_hash : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @vcrypto_mac_algos() -> i64 {
    %g = llvm.mlir.addressof @vc_mac : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @vcrypto_akcipher_algos() -> i64 {
    %g = llvm.mlir.addressof @vc_akcipher : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }
  func.func @vcrypto_aead_algos() -> i64 {
    %g = llvm.mlir.addressof @vc_aead : !llvm.ptr
    %v = func.call @gget(%g) : (!llvm.ptr) -> i64
    return %v : i64
  }

  // 1 when the device advertises `service` and `algo` within it and the
  // key (keylen bytes, at least 1) fits the limit in global `limit`.
  func.func private @supported(%service: i64, %algos: i64, %algo: i64, %keylen: i64, %limit: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %sv = func.call @vcrypto_services() : () -> i64
    %s = func.call @bit(%sv, %service) : (i64, i64) -> i1
    %a = func.call @bit(%algos, %algo) : (i64, i64) -> i1
    %mk = func.call @gget(%limit) : (!llvm.ptr) -> i64
    %kfit = arith.cmpi ule, %keylen, %mk : i64
    %knz = arith.cmpi ne, %keylen, %c0 : i64
    %k = arith.andi %kfit, %knz : i1
    %x = arith.andi %s, %a : i1
    %r = arith.andi %x, %k : i1
    return %r : i1
  }

  // Sends a control request (`len` bytes) plus the key (none when keylen
  // is 0) and reads the session input; *out_id receives the session id.
  func.func private @create(%req: !llvm.ptr, %len: i64, %key: !llvm.ptr, %keylen: i64, %out_id: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c16 = layout.size @vcrypto_session_input
    %sg_esz = layout.size @sg
    %sg_bytes = arith.muli %c3, %sg_esz : i64
    %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %resp = llvm.alloca %c16 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %unset = arith.constant -1 : i32
    layout.store %unset, %resp, @vcrypto_session_input::@status : i32, !llvm.ptr
    func.call @sg_set(%sg, %c0, %req, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %haskey = arith.cmpi ne, %keylen, %c0 : i64
    %nout = scf.if %haskey -> (i64) {
      func.call @sg_set(%sg, %c1, %key, %keylen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      scf.yield %c2 : i64
    } else {
      scf.yield %c1 : i64
    }
    func.call @sg_set(%sg, %nout, %resp, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %ctl = arith.constant false
    %r = func.call @call(%ctl, %sg, %nout, %c1, %c16) : (i1, !llvm.ptr, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %st32 = layout.load %resp, @vcrypto_session_input::@status : !llvm.ptr -> i32
      %st = arith.extui %st32 : i32 to i64
      %e = func.call @dev_errno(%st) : (i64) -> i64
      %good = arith.cmpi eq, %e, %c0 : i64
      scf.if %good {
        %id = layout.load %resp, @vcrypto_session_input::@session_id : !llvm.ptr -> i64
        llvm.store %id, %out_id : i64, !llvm.ptr
      }
      scf.yield %e : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  func.func @vcrypto_cipher_session(%algo: i64, %key: !llvm.ptr, %keylen: i64, %op: i64, %out_id: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c72 = layout.size @vcrypto_cipher_create
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ga = llvm.mlir.addressof @vc_cipher : !llvm.ptr
    %algos = func.call @gget(%ga) : (!llvm.ptr) -> i64
    %gk = llvm.mlir.addressof @vc_maxkey : !llvm.ptr
    %sup = func.call @supported(%c0, %algos, %algo, %keylen, %gk) : (i64, i64, i64, i64, !llvm.ptr) -> i1
    %op1 = arith.cmpi eq, %op, %c1 : i64
    %op2 = arith.cmpi eq, %op, %c2 : i64
    %opok = arith.ori %op1, %op2 : i1
    %r = scf.if %opok -> (i64) {
      %rr = scf.if %sup -> (i64) {
        %z = arith.constant 0 : i8
        "llvm.intr.memset"(%req, %z, %c72) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        // header: CIPHER_CREATE_SESSION, algo, flag 0, data queue 0
        %opcode = arith.constant 2 : i32
        %algo32 = arith.trunci %algo : i64 to i32
        layout.store %opcode, %req, @vcrypto_ctrl_hdr::@opcode : i32, !llvm.ptr
        layout.store %algo32, %req, @vcrypto_ctrl_hdr::@algo : i32, !llvm.ptr
        // cipher_session_para {algo, keylen, op}, op_type SYM_OP_CIPHER
        layout.store %algo32, %req, @vcrypto_cipher_create::@algo : i32, !llvm.ptr
        %keylen_32 = arith.trunci %keylen : i64 to i32
        layout.store %keylen_32, %req, @vcrypto_cipher_create::@keylen : i32, !llvm.ptr
        %op_32 = arith.trunci %op : i64 to i32
        layout.store %op_32, %req, @vcrypto_cipher_create::@op : i32, !llvm.ptr
        %symop = arith.constant 1 : i32
        layout.store %symop, %req, @vcrypto_cipher_create::@op_type : i32, !llvm.ptr
        %s = func.call @create(%req, %c72, %key, %keylen, %out_id) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vcrypto_aead_session(%algo: i64, %key: !llvm.ptr, %keylen: i64, %taglen: i64, %aadlen: i64, %op: i64, %out_id: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c72 = layout.size @vcrypto_aead_create
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ga = llvm.mlir.addressof @vc_aead : !llvm.ptr
    %algos = func.call @gget(%ga) : (!llvm.ptr) -> i64
    %gk = llvm.mlir.addressof @vc_maxkey : !llvm.ptr
    %sup = func.call @supported(%c3, %algos, %algo, %keylen, %gk) : (i64, i64, i64, i64, !llvm.ptr) -> i1
    %op1 = arith.cmpi eq, %op, %c1 : i64
    %op2 = arith.cmpi eq, %op, %c2 : i64
    %opok = arith.ori %op1, %op2 : i1
    %r = scf.if %opok -> (i64) {
      %rr = scf.if %sup -> (i64) {
        %z = arith.constant 0 : i8
        "llvm.intr.memset"(%req, %z, %c72) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
        // header: AEAD_CREATE_SESSION (service 3, op 2)
        %opcode = arith.constant 770 : i32
        %algo32 = arith.trunci %algo : i64 to i32
        layout.store %opcode, %req, @vcrypto_ctrl_hdr::@opcode : i32, !llvm.ptr
        layout.store %algo32, %req, @vcrypto_ctrl_hdr::@algo : i32, !llvm.ptr
        // aead_session_para {algo, key_len, hash_result_len, aad_len, op}
        layout.store %algo32, %req, @vcrypto_aead_create::@algo : i32, !llvm.ptr
        %key_len_32 = arith.trunci %keylen : i64 to i32
        layout.store %key_len_32, %req, @vcrypto_aead_create::@key_len : i32, !llvm.ptr
        %hash_result_len_32 = arith.trunci %taglen : i64 to i32
        layout.store %hash_result_len_32, %req, @vcrypto_aead_create::@hash_result_len : i32, !llvm.ptr
        %aad_len_32 = arith.trunci %aadlen : i64 to i32
        layout.store %aad_len_32, %req, @vcrypto_aead_create::@aad_len : i32, !llvm.ptr
        %op_32 = arith.trunci %op : i64 to i32
        layout.store %op_32, %req, @vcrypto_aead_create::@op : i32, !llvm.ptr
        %s = func.call @create(%req, %c72, %key, %keylen, %out_id) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %s : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Clears a 72-byte control request and sets its header (opcode, algo).
  func.func private @ctrl_header(%req: !llvm.ptr, %opcode: i64, %algo: i64) {
    %c72 = arith.constant 72 : i64
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%req, %z, %c72) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %op32 = arith.trunci %opcode : i64 to i32
    %algo32 = arith.trunci %algo : i64 to i32
    layout.store %op32, %req, @vcrypto_ctrl_hdr::@opcode : i32, !llvm.ptr
    layout.store %algo32, %req, @vcrypto_ctrl_hdr::@algo : i32, !llvm.ptr
    return
  }

  // HASH_CREATE_SESSION (0x102): the device must offer HASH and algo.
  func.func @vcrypto_hash_session(%algo: i64, %result_len: i64, %out_id: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c72 = layout.size @vcrypto_hash_create
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sv = func.call @vcrypto_services() : () -> i64
    %s = func.call @bit(%sv, %c1) : (i64, i64) -> i1
    %algos = func.call @vcrypto_hash_algos() : () -> i64
    %a = func.call @bit(%algos, %algo) : (i64, i64) -> i1
    %sup = arith.andi %s, %a : i1
    %lenok = arith.cmpi ne, %result_len, %c0 : i64
    %r = scf.if %lenok -> (i64) {
      %rr = scf.if %sup -> (i64) {
        %opcode = arith.constant 258 : i64
        func.call @ctrl_header(%req, %opcode, %algo) : (!llvm.ptr, i64, i64) -> ()
        %algo32 = arith.trunci %algo : i64 to i32
        layout.store %algo32, %req, @vcrypto_hash_create::@algo : i32, !llvm.ptr
        %rl = arith.trunci %result_len : i64 to i32
        layout.store %rl, %req, @vcrypto_hash_create::@hash_result_len : i32, !llvm.ptr
        %x = func.call @create(%req, %c72, %null, %c0, %out_id) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // MAC_CREATE_SESSION (0x202): MAC and algo offered, key within
  // max_auth_key_len.
  func.func @vcrypto_mac_session(%algo: i64, %key: !llvm.ptr, %keylen: i64, %result_len: i64, %out_id: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c72 = layout.size @vcrypto_mac_create
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %algos = func.call @vcrypto_mac_algos() : () -> i64
    %gk = llvm.mlir.addressof @vc_maxauth : !llvm.ptr
    %sup = func.call @supported(%c2, %algos, %algo, %keylen, %gk) : (i64, i64, i64, i64, !llvm.ptr) -> i1
    %lenok = arith.cmpi ne, %result_len, %c0 : i64
    %r = scf.if %lenok -> (i64) {
      %rr = scf.if %sup -> (i64) {
        %opcode = arith.constant 514 : i64
        func.call @ctrl_header(%req, %opcode, %algo) : (!llvm.ptr, i64, i64) -> ()
        %algo32 = arith.trunci %algo : i64 to i32
        layout.store %algo32, %req, @vcrypto_mac_create::@algo : i32, !llvm.ptr
        %rl = arith.trunci %result_len : i64 to i32
        layout.store %rl, %req, @vcrypto_mac_create::@hash_result_len : i32, !llvm.ptr
        %kl = arith.trunci %keylen : i64 to i32
        layout.store %kl, %req, @vcrypto_mac_create::@auth_key_len : i32, !llvm.ptr
        %x = func.call @create(%req, %c72, %key, %keylen, %out_id) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // AKCIPHER_CREATE_SESSION (0x404): AKCIPHER and algo offered, key within
  // max_size, keytype PUBLIC 1 or PRIVATE 2.
  func.func @vcrypto_akcipher_session(%algo: i64, %keytype: i64, %key: !llvm.ptr, %keylen: i64, %para0: i64, %para1: i64, %out_id: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c72 = layout.size @vcrypto_akcipher_create
    %eopnotsupp = arith.constant -95 : i64
    %einval = arith.constant -22 : i64
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %algos = func.call @vcrypto_akcipher_algos() : () -> i64
    %gk = llvm.mlir.addressof @vc_maxsize : !llvm.ptr
    %sup = func.call @supported(%c4, %algos, %algo, %keylen, %gk) : (i64, i64, i64, i64, !llvm.ptr) -> i1
    %k1 = arith.cmpi eq, %keytype, %c1 : i64
    %k2 = arith.cmpi eq, %keytype, %c2 : i64
    %kok = arith.ori %k1, %k2 : i1
    %r = scf.if %kok -> (i64) {
      %rr = scf.if %sup -> (i64) {
        %opcode = arith.constant 1028 : i64
        func.call @ctrl_header(%req, %opcode, %algo) : (!llvm.ptr, i64, i64) -> ()
        %algo32 = arith.trunci %algo : i64 to i32
        layout.store %algo32, %req, @vcrypto_akcipher_create::@algo : i32, !llvm.ptr
        %kt = arith.trunci %keytype : i64 to i32
        layout.store %kt, %req, @vcrypto_akcipher_create::@keytype : i32, !llvm.ptr
        %kl = arith.trunci %keylen : i64 to i32
        layout.store %kl, %req, @vcrypto_akcipher_create::@keylen : i32, !llvm.ptr
        %p0 = arith.trunci %para0 : i64 to i32
        layout.store %p0, %req, @vcrypto_akcipher_create::@para0 : i32, !llvm.ptr
        %p1 = arith.trunci %para1 : i64 to i32
        layout.store %p1, %req, @vcrypto_akcipher_create::@para1 : i32, !llvm.ptr
        %x = func.call @create(%req, %c72, %key, %keylen, %out_id) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %eopnotsupp : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vcrypto_session_destroy(%service: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c72 = layout.size @vcrypto_destroy
    %einval = arith.constant -22 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %known = arith.cmpi ule, %service, %c4 : i64
    %r = scf.if %known -> (i64) {
      %z = arith.constant 0 : i8
      "llvm.intr.memset"(%req, %z, %c72) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
      // opcode = service << 8 | 3 (AKCIPHER: | 5)
      %ak = arith.cmpi eq, %service, %c4 : i64
      %low = arith.select %ak, %c5, %c3 : i64
      %sh = arith.shli %service, %c8 : i64
      %opcode = arith.ori %sh, %low : i64
      %opcode32 = arith.trunci %opcode : i64 to i32
      layout.store %opcode32, %req, @vcrypto_ctrl_hdr::@opcode : i32, !llvm.ptr
      layout.store %id, %req, @vcrypto_destroy::@session_id : i64, !llvm.ptr
      %unset = arith.constant -1 : i8
      llvm.store %unset, %st : i8, !llvm.ptr
      %vcu3 = llvm.mlir.addressof @vc_users : !llvm.ptr
      llvm.call @drv_enter(%vcu3) : (!llvm.ptr) -> ()
      %q = func.call @control_queue() : () -> !llvm.ptr
      %noq = llvm.icmp "eq" %q, %null : !llvm.ptr
      %res = scf.if %noq -> (i64) {
        scf.yield %enodev : i64
      } else {
        %tmo = arith.constant 1000000000 : i64
        %u = func.call @vq_request(%q, %req, %c72, %st, %c1, %c1, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        %ok = arith.cmpi sge, %u, %c0 : i64
        %e = scf.if %ok -> (i64) {
          %s8 = llvm.load %st : !llvm.ptr -> i8
          %s = arith.extui %s8 : i8 to i64
          %se = func.call @dev_errno(%s) : (i64) -> i64
          scf.yield %se : i64
        } else {
          scf.yield %u : i64
        }
        scf.yield %e : i64
      }
      %vcu4 = llvm.mlir.addressof @vc_users : !llvm.ptr
      llvm.call @drv_exit(%vcu4) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Clears a `len`-byte data request and sets its header (@vcrypto_op_hdr,
  // first in every data request): opcode, algo, session id.
  func.func private @op_header(%req: !llvm.ptr, %len: i64, %opcode: i64, %algo: i64, %id: i64) {
    %z = arith.constant 0 : i8
    "llvm.intr.memset"(%req, %z, %len) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %op32 = arith.trunci %opcode : i64 to i32
    %algo32 = arith.trunci %algo : i64 to i32
    layout.store %op32, %req, @vcrypto_op_hdr::@opcode : i32, !llvm.ptr
    layout.store %algo32, %req, @vcrypto_op_hdr::@algo : i32, !llvm.ptr
    layout.store %id, %req, @vcrypto_op_hdr::@session_id : i64, !llvm.ptr
    return
  }

  // Status byte written last by the device -> errno.
  func.func private @data_status(%r: i64, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %res = scf.if %ok -> (i64) {
      %s8 = llvm.load %st : !llvm.ptr -> i8
      %s = arith.extui %s8 : i8 to i64
      %e = func.call @dev_errno(%s) : (i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %r : i64
    }
    return %res : i64
  }

  // CIPHER_ENCRYPT / CIPHER_DECRYPT (op 1 / 2) of len bytes src -> dst.
  func.func @vcrypto_cipher(%id: i64, %algo: i64, %op: i64, %iv: !llvm.ptr, %ivlen: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c72 = layout.size @vcrypto_cipher_data
    %einval = arith.constant -22 : i64
    %c5 = arith.constant 5 : i64
    %sg_esz = layout.size @sg
    %sg_bytes = arith.muli %c5, %sg_esz : i64
    %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %op1 = arith.cmpi eq, %op, %c1 : i64
    %op2 = arith.cmpi eq, %op, %c2 : i64
    %opok = arith.ori %op1, %op2 : i1
    %nz = arith.cmpi ne, %len, %c0 : i64
    %valid = arith.andi %opok, %nz : i1
    %r = scf.if %valid -> (i64) {
      // opcode CIPHER_ENCRYPT 0x000 / CIPHER_DECRYPT 0x001
      %opcode = arith.subi %op, %c1 : i64
      func.call @op_header(%req, %c72, %opcode, %algo, %id) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %iv_len_32 = arith.trunci %ivlen : i64 to i32
      layout.store %iv_len_32, %req, @vcrypto_cipher_data::@iv_len : i32, !llvm.ptr
      %len32 = arith.trunci %len : i64 to i32
      layout.store %len32, %req, @vcrypto_cipher_data::@src_data_len : i32, !llvm.ptr
      layout.store %len32, %req, @vcrypto_cipher_data::@dst_data_len : i32, !llvm.ptr
      %symop = arith.constant 1 : i32
      layout.store %symop, %req, @vcrypto_cipher_data::@op_type : i32, !llvm.ptr
      %unset = arith.constant -1 : i8
      llvm.store %unset, %st : i8, !llvm.ptr
      %hasiv = arith.cmpi ne, %ivlen, %c0 : i64
      // readable: request, [iv], src; writable: dst, status
      func.call @sg_set(%sg, %c0, %req, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %nout = scf.if %hasiv -> (i64) {
        func.call @sg_set(%sg, %c1, %iv, %ivlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        func.call @sg_set(%sg, %c2, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c3 : i64
      } else {
        func.call @sg_set(%sg, %c1, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c2 : i64
      }
      %i0 = arith.addi %nout, %c0 : i64
      func.call @sg_set(%sg, %i0, %dst, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %i1 = arith.addi %nout, %c1 : i64
      func.call @sg_set(%sg, %i1, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %want = arith.addi %len, %c1 : i64
      %dq = arith.constant true
      %c = func.call @call(%dq, %sg, %nout, %c2, %want) : (i1, !llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @data_status(%c, %st) : (i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Builds an AEAD_ENCRYPT / AEAD_DECRYPT (op 1 / 2) request,
  // @vcrypto_aead_data (§5.9.7.7), in req with its sg list (six elements)
  // and status byte st.  Readable: request, iv, [src], [aad] (the
  // variable-length part's order); writable: [dst], status.  Returns
  // (n_out, n_in, bytes the device writes); n_out = 0 for invalid
  // arguments (-EINVAL).
  func.func private @aead_req(%req: !llvm.ptr, %sg: !llvm.ptr, %st: !llvm.ptr, %id: i64, %algo: i64, %op: i64, %iv: !llvm.ptr, %ivlen: i64, %aad: !llvm.ptr, %aadlen: i64, %src: !llvm.ptr, %srclen: i64, %dst: !llvm.ptr, %dstlen: i64, %taglen: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c72 = layout.size @vcrypto_aead_data
    %op1 = arith.cmpi eq, %op, %c1 : i64
    %op2 = arith.cmpi eq, %op, %c2 : i64
    %opok = arith.ori %op1, %op2 : i1
    %ivnz = arith.cmpi ne, %ivlen, %c0 : i64
    %valid = arith.andi %opok, %ivnz : i1
    %r:3 = scf.if %valid -> (i64, i64, i64) {
      // opcode AEAD_ENCRYPT 0x300 / AEAD_DECRYPT 0x301
      %base = arith.constant 767 : i64
      %opcode = arith.addi %base, %op : i64
      func.call @op_header(%req, %c72, %opcode, %algo, %id) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %iv_len_32 = arith.trunci %ivlen : i64 to i32
      layout.store %iv_len_32, %req, @vcrypto_aead_data::@iv_len : i32, !llvm.ptr
      %aad_len_32 = arith.trunci %aadlen : i64 to i32
      layout.store %aad_len_32, %req, @vcrypto_aead_data::@aad_len : i32, !llvm.ptr
      %src_data_len_32 = arith.trunci %srclen : i64 to i32
      layout.store %src_data_len_32, %req, @vcrypto_aead_data::@src_data_len : i32, !llvm.ptr
      %dst_data_len_32 = arith.trunci %dstlen : i64 to i32
      layout.store %dst_data_len_32, %req, @vcrypto_aead_data::@dst_data_len : i32, !llvm.ptr
      %tag_len_32 = arith.trunci %taglen : i64 to i32
      layout.store %tag_len_32, %req, @vcrypto_aead_data::@tag_len : i32, !llvm.ptr

      %unset = arith.constant -1 : i8
      llvm.store %unset, %st : i8, !llvm.ptr
      func.call @sg_set(%sg, %c0, %req, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c1, %iv, %ivlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %hassrc = arith.cmpi ne, %srclen, %c0 : i64
      %n2 = scf.if %hassrc -> (i64) {
        func.call @sg_set(%sg, %c2, %src, %srclen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %c3 = arith.constant 3 : i64
        scf.yield %c3 : i64
      } else {
        scf.yield %c2 : i64
      }
      %hasaad = arith.cmpi ne, %aadlen, %c0 : i64
      %nout = scf.if %hasaad -> (i64) {
        func.call @sg_set(%sg, %n2, %aad, %aadlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %n3 : i64
      } else {
        scf.yield %n2 : i64
      }
      // An empty destination (decrypting a tag-only message) gets no
      // descriptor of its own.
      %hasdst = arith.cmpi ne, %dstlen, %c0 : i64
      %nin = scf.if %hasdst -> (i64) {
        func.call @sg_set(%sg, %nout, %dst, %dstlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        %i1 = arith.addi %nout, %c1 : i64
        func.call @sg_set(%sg, %i1, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c2 : i64
      } else {
        func.call @sg_set(%sg, %nout, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c1 : i64
      }
      %want = arith.addi %dstlen, %c1 : i64
      scf.yield %nout, %nin, %want : i64, i64, i64
    } else {
      scf.yield %c0, %c0, %c0 : i64, i64, i64
    }
    return %r#0, %r#1, %r#2 : i64, i64, i64
  }

  func.func @vcrypto_aead(%id: i64, %algo: i64, %op: i64, %iv: !llvm.ptr, %ivlen: i64, %aad: !llvm.ptr, %aadlen: i64, %src: !llvm.ptr, %srclen: i64, %dst: !llvm.ptr, %dstlen: i64, %taglen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c72 = layout.size @vcrypto_aead_data
    %einval = arith.constant -22 : i64
    %sg_esz = layout.size @sg
    %sg_bytes = arith.muli %c6, %sg_esz : i64
    %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %n:3 = func.call @aead_req(%req, %sg, %st, %id, %algo, %op, %iv, %ivlen, %aad, %aadlen, %src, %srclen, %dst, %dstlen, %taglen) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> (i64, i64, i64)
    %valid = arith.cmpi ne, %n#0, %c0 : i64
    %r = scf.if %valid -> (i64) {
      %dq = arith.constant true
      %c = func.call @call(%dq, %sg, %n#0, %n#1, %n#2) : (i1, !llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @data_status(%c, %st) : (i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Data queue completion of a batch request: the token is its waiter.
  func.func private @batch_done(%ctx: !llvm.ptr, %tok: i64, %len: i64) {
    %w = llvm.inttoptr %tok : i64 to !llvm.ptr
    func.call @vq_waiter_complete(%w, %len) : (!llvm.ptr, i64) -> ()
    return
  }

  // Rings the doorbell of every data queue with requests posted.
  func.func private @kick_all(%set: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nq = func.call @vqset_count(%set) : (!llvm.ptr) -> i64
    scf.for %k = %c0 to %nq step %c1 : i64 {
      %q = func.call @vqset_vq(%set, %k) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @vq_kick(%q) : (!llvm.ptr) -> ()
    }
    return
  }

  // Waits for the posted requests recs[lo, hi) and writes each job's
  // @aead_job::@status.  A request still pending at its 1 s deadline
  // recovers its queue as vq_call does (per-queue reset, else a device
  // reset), which completes it with -ETIMEDOUT.
  func.func private @batch_wait(%recs: !llvm.ptr, %jobs: !llvm.ptr, %lo: i64, %hi: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %tmo = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @vcrypto_batch_req
    %jsz = layout.size @aead_job
    scf.for %i = %lo to %hi step %c1 : i64 {
      %ro = arith.muli %i, %rsz : i64
      %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q = layout.load %rec, @vcrypto_batch_req::@vq : !llvm.ptr -> !llvm.ptr
      %posted = llvm.icmp "ne" %q, %null : !llvm.ptr
      scf.if %posted {
        %w = layout.addr %rec, @vcrypto_batch_req::@w : !llvm.ptr
        %expired = llvm.call @vq_wait_unstolen(%q, %w, %tmo) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.if %expired {
          %qr = llvm.call @vq_reset(%q) : (!llvm.ptr) -> i64
          %bad = arith.cmpi ne, %qr, %c0 : i64
          scf.if %bad {
            %gv = llvm.mlir.addressof @vc_dev : !llvm.ptr
            %dev = llvm.load %gv atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            %dr = llvm.call @virtio_reset(%dev) : (!llvm.ptr) -> i64
          }
        }
        %got = llvm.call @vq_waiter_result(%w) : (!llvm.ptr) -> i64
        %want = layout.load %rec, @vcrypto_batch_req::@want : !llvm.ptr -> i64
        %eio = arith.constant -5 : i64
        %failed = arith.cmpi slt, %got, %c0 : i64
        %exact = arith.cmpi eq, %got, %want : i64
        %bad = arith.select %failed, %got, %eio : i64
        %res = arith.select %exact, %c0, %bad : i64
        %st = layout.addr %rec, @vcrypto_batch_req::@st : !llvm.ptr
        %e = func.call @data_status(%res, %st) : (i64, !llvm.ptr) -> i64
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %e, %j, @aead_job::@status : i64, !llvm.ptr
      }
    }
    return
  }

  // n AEAD operations of one session, asynchronously: request i is posted
  // to data queue (q0 + i) mod n_queues (q0 the caller's own), each queue
  // kicked once, then all are awaited.  A full ring (-ENOSPC) or a queue
  // being reset (-EAGAIN) makes the caller kick, wait for everything
  // posted so far and post again.  Per job @status: 0, -EBADMSG (a tag
  // that does not verify) or another errno.  Returns 0, the first errno
  // other than -EBADMSG, -ENOMEM or -ENODEV.
  func.func @vcrypto_aead_batch(%id: i64, %algo: i64, %op: i64, %jobs: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %enodev = arith.constant -19 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %eagain = arith.constant -11 : i64
    %ebadmsg = arith.constant -74 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %rsz = layout.size @vcrypto_batch_req
    %jsz = layout.size @aead_job
    %vcu5 = llvm.mlir.addressof @vc_users : !llvm.ptr
    llvm.call @drv_enter(%vcu5) : (!llvm.ptr) -> ()
    %g = llvm.mlir.addressof @vc_dqs : !llvm.ptr
    %set = llvm.load %g atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %noset = llvm.icmp "eq" %set, %null : !llvm.ptr
    %all = arith.muli %n, %rsz : i64
    %recs = scf.if %noset -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      %x = llvm.call @alloc_zeroed(%all) : (i64) -> !llvm.ptr
      scf.yield %x : !llvm.ptr
    }
    %norec = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %fail = arith.select %noset, %enodev, %enomem : i64
    %r = scf.if %norec -> (i64) {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %fail, %j, @aead_job::@status : i64, !llvm.ptr
      }
      scf.yield %fail : i64
    } else {
      %nq = func.call @vqset_count(%set) : (!llvm.ptr) -> i64
      %q0 = func.call @vqset_index(%set) : (!llvm.ptr) -> i64
      %isenc = arith.cmpi eq, %op, %c1 : i64
      %lo = scf.for %i = %c0 to %n step %c1 iter_args(%lo = %c0) -> (i64) : i64 {
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ro = arith.muli %i, %rsz : i64
        %rec = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %nonce = layout.addr %j, @aead_job::@nonce : !llvm.ptr
        %aad = layout.load %j, @aead_job::@aad : !llvm.ptr -> !llvm.ptr
        %al = layout.load %j, @aead_job::@aad_len : !llvm.ptr -> i64
        %in = layout.load %j, @aead_job::@in : !llvm.ptr -> !llvm.ptr
        %len = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
        %out = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
        %sealed = arith.addi %len, %c16 : i64
        %opened = arith.subi %len, %c16 : i64
        %dlen = arith.select %isenc, %sealed, %opened : i64
        %req = layout.addr %rec, @vcrypto_batch_req::@req : !llvm.ptr
        %sg = layout.addr %rec, @vcrypto_batch_req::@sg : !llvm.ptr
        %st = layout.addr %rec, @vcrypto_batch_req::@st : !llvm.ptr
        %w = layout.addr %rec, @vcrypto_batch_req::@w : !llvm.ptr
        %nn:3 = func.call @aead_req(%req, %sg, %st, %id, %algo, %op, %nonce, %c12, %aad, %al, %in, %len, %out, %dlen, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> (i64, i64, i64)
        layout.store %nn#2, %rec, @vcrypto_batch_req::@want : i64, !llvm.ptr
        %k0 = arith.addi %q0, %i : i64
        %k = arith.remui %k0, %nq : i64
        %q = func.call @vqset_vq(%set, %k) : (!llvm.ptr, i64) -> !llvm.ptr
        %tok = llvm.ptrtoint %w : !llvm.ptr to i64
        %valid = arith.cmpi ne, %nn#0, %c0 : i64
        %res:2 = scf.if %valid -> (i64, i64) {
          func.call @vq_waiter_init(%w) : (!llvm.ptr) -> ()
          %s1 = func.call @vq_submit(%q, %sg, %nn#0, %nn#1, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
          %full = arith.cmpi eq, %s1, %enospc : i64
          %busy = arith.cmpi eq, %s1, %eagain : i64
          %retry = arith.ori %full, %busy : i1
          %x:2 = scf.if %retry -> (i64, i64) {
            func.call @kick_all(%set) : (!llvm.ptr) -> ()
            func.call @batch_wait(%recs, %jobs, %lo, %i) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
            %s2 = func.call @vq_submit(%q, %sg, %nn#0, %nn#1, %tok) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
            scf.yield %s2, %i : i64, i64
          } else {
            scf.yield %s1, %lo : i64, i64
          }
          scf.yield %x#0, %x#1 : i64, i64
        } else {
          scf.yield %einval, %lo : i64, i64
        }
        %ok = arith.cmpi eq, %res#0, %c0 : i64
        scf.if %ok {
          layout.store %q, %rec, @vcrypto_batch_req::@vq : !llvm.ptr, !llvm.ptr
        } else {
          layout.store %res#0, %j, @aead_job::@status : i64, !llvm.ptr
        }
        scf.yield %res#1 : i64
      }
      func.call @kick_all(%set) : (!llvm.ptr) -> ()
      func.call @batch_wait(%recs, %jobs, %lo, %n) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
      llvm.call @free(%recs) : (!llvm.ptr) -> ()
      %first = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
        %auth = arith.cmpi eq, %s, %ebadmsg : i64
        %none = arith.cmpi eq, %acc, %c0 : i64
        %err = arith.cmpi ne, %s, %c0 : i64
        %t = arith.constant true
        %nauth = arith.xori %auth, %t : i1
        %e1 = arith.andi %err, %nauth : i1
        %take = arith.andi %e1, %none : i1
        %a2 = arith.select %take, %s, %acc : i64
        scf.yield %a2 : i64
      }
      scf.yield %first : i64
    }
    %vcu6 = llvm.mlir.addressof @vc_users : !llvm.ptr
    llvm.call @drv_exit(%vcu6) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // HASH (0x100) / MAC (0x200) of len bytes into the outlen-byte digest:
  // @vcrypto_digest_data; readable request, [src]; writable out, status.
  func.func private @digest(%opcode: i64, %id: i64, %algo: i64, %src: !llvm.ptr, %len: i64, %out: !llvm.ptr, %outlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c72 = layout.size @vcrypto_digest_data
    %einval = arith.constant -22 : i64
    %sg_esz = layout.size @sg
    %sg_bytes = arith.muli %c4, %sg_esz : i64
    %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %valid = arith.cmpi ne, %outlen, %c0 : i64
    %r = scf.if %valid -> (i64) {
      func.call @op_header(%req, %c72, %opcode, %algo, %id) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %l32 = arith.trunci %len : i64 to i32
      layout.store %l32, %req, @vcrypto_digest_data::@src_data_len : i32, !llvm.ptr
      %o32 = arith.trunci %outlen : i64 to i32
      layout.store %o32, %req, @vcrypto_digest_data::@hash_result_len : i32, !llvm.ptr
      %unset = arith.constant -1 : i8
      llvm.store %unset, %st : i8, !llvm.ptr
      func.call @sg_set(%sg, %c0, %req, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %hassrc = arith.cmpi ne, %len, %c0 : i64
      %nout = scf.if %hassrc -> (i64) {
        func.call @sg_set(%sg, %c1, %src, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        scf.yield %c2 : i64
      } else {
        scf.yield %c1 : i64
      }
      func.call @sg_set(%sg, %nout, %out, %outlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %i1 = arith.addi %nout, %c1 : i64
      func.call @sg_set(%sg, %i1, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %want = arith.addi %outlen, %c1 : i64
      %dq = arith.constant true
      %c = func.call @call(%dq, %sg, %nout, %c2, %want) : (i1, !llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @data_status(%c, %st) : (i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vcrypto_hash(%id: i64, %algo: i64, %src: !llvm.ptr, %len: i64, %out: !llvm.ptr, %outlen: i64) -> i64 {
    %opcode = arith.constant 256 : i64
    %r = func.call @digest(%opcode, %id, %algo, %src, %len, %out, %outlen) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @vcrypto_mac(%id: i64, %algo: i64, %src: !llvm.ptr, %len: i64, %out: !llvm.ptr, %outlen: i64) -> i64 {
    %opcode = arith.constant 512 : i64
    %r = func.call @digest(%opcode, %id, %algo, %src, %len, %out, %outlen) : (i64, i64, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // AKCIPHER_ENCRYPT .. VERIFY (0x400 | op), @vcrypto_akcipher_data.
  // Readable request, src (and dst for VERIFY); writable dst (not for
  // VERIFY), status.
  func.func @vcrypto_akcipher(%id: i64, %algo: i64, %op: i64, %src: !llvm.ptr, %srclen: i64, %dst: !llvm.ptr, %dstlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c72 = layout.size @vcrypto_akcipher_data
    %einval = arith.constant -22 : i64
    %sg_esz = layout.size @sg
    %sg_bytes = arith.muli %c4, %sg_esz : i64
    %sg = llvm.alloca %sg_bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %req = llvm.alloca %c72 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %st = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    %opok = arith.cmpi ule, %op, %c3 : i64
    %snz = arith.cmpi ne, %srclen, %c0 : i64
    %dnz = arith.cmpi ne, %dstlen, %c0 : i64
    %v0 = arith.andi %opok, %snz : i1
    %valid = arith.andi %v0, %dnz : i1
    %r = scf.if %valid -> (i64) {
      %base = arith.constant 1024 : i64
      %opcode = arith.ori %base, %op : i64
      func.call @op_header(%req, %c72, %opcode, %algo, %id) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %s32 = arith.trunci %srclen : i64 to i32
      layout.store %s32, %req, @vcrypto_akcipher_data::@src_data_len : i32, !llvm.ptr
      %d32 = arith.trunci %dstlen : i64 to i32
      layout.store %d32, %req, @vcrypto_akcipher_data::@dst_data_len : i32, !llvm.ptr
      %unset = arith.constant -1 : i8
      llvm.store %unset, %st : i8, !llvm.ptr
      func.call @sg_set(%sg, %c0, %req, %c72) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c1, %src, %srclen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c2, %dst, %dstlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @sg_set(%sg, %c3, %st, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %verify = arith.cmpi eq, %op, %c3 : i64
      %nout = arith.select %verify, %c3, %c2 : i64
      %nin = arith.select %verify, %c1, %c2 : i64
      %dw = arith.addi %dstlen, %c1 : i64
      %want = arith.select %verify, %c1, %dw : i64
      %dq = arith.constant true
      %c = func.call @call(%dq, %sg, %nout, %nin, %want) : (i1, !llvm.ptr, i64, i64, i64) -> i64
      %e = func.call @data_status(%c, %st) : (i64, !llvm.ptr) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @vcrypto_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %gc = llvm.mlir.addressof @vc_claimed : !llvm.ptr
    %prev = llvm.atomicrmw xchg %gc, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %bound = arith.cmpi ne, %prev, %c0 : i64
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %o = llvm.call @virtio_open(%pci, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %ostatus = layout.offset @virtio_crypto_config::@status
        %status = llvm.call @virtio_cfg_read32(%dev, %ostatus) : (!llvm.ptr, i64) -> i64
        %ready = arith.andi %status, %c1 : i64
        %isready = arith.cmpi ne, %ready, %c0 : i64
        %ondq = layout.offset @virtio_crypto_config::@max_dataqueues
        %ndq = llvm.call @virtio_cfg_read32(%dev, %ondq) : (!llvm.ptr, i64) -> i64
        %hasdq = arith.cmpi ne, %ndq, %c0 : i64
        %usable = arith.andi %isready, %hasdq : i1
        %r2 = scf.if %usable -> (i64) {
          // Data queues 0 .. n - 1; the control queue follows all
          // max_dataqueues data queues.
          // Data queue completions only come from vcrypto_aead_batch
          // (vq_call requests complete their own waiters).
          %bcb = work.fn_addr @batch_done
          %dqs = func.call @vqset_new(%dev, %c0, %ndq, %bcb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %cq = llvm.call @vq_create(%dev, %ndq, %c0, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
          %dok = llvm.icmp "ne" %dqs, %null : !llvm.ptr
          %cok = llvm.icmp "ne" %cq, %null : !llvm.ptr
          %qok = arith.andi %dok, %cok : i1
          %r3 = scf.if %qok -> (i64) {
            %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
            %drv = arith.cmpi eq, %d, %c0 : i64
            scf.if %drv {
              %osv = layout.offset @virtio_crypto_config::@crypto_services
              %ocl = layout.offset @virtio_crypto_config::@cipher_algo_l
              %och = layout.offset @virtio_crypto_config::@cipher_algo_h
              %oae = layout.offset @virtio_crypto_config::@aead_algo
              %omk = layout.offset @virtio_crypto_config::@max_cipher_key_len
              %sv = llvm.call @virtio_cfg_read32(%dev, %osv) : (!llvm.ptr, i64) -> i64
              %cl = llvm.call @virtio_cfg_read32(%dev, %ocl) : (!llvm.ptr, i64) -> i64
              %ch = llvm.call @virtio_cfg_read32(%dev, %och) : (!llvm.ptr, i64) -> i64
              %ae = llvm.call @virtio_cfg_read32(%dev, %oae) : (!llvm.ptr, i64) -> i64
              %mk = llvm.call @virtio_cfg_read32(%dev, %omk) : (!llvm.ptr, i64) -> i64
              %oha = layout.offset @virtio_crypto_config::@hash_algo
              %oml = layout.offset @virtio_crypto_config::@mac_algo_l
              %omh = layout.offset @virtio_crypto_config::@mac_algo_h
              %oak = layout.offset @virtio_crypto_config::@akcipher_algo
              %oma = layout.offset @virtio_crypto_config::@max_auth_key_len
              %oms = layout.offset @virtio_crypto_config::@max_size
              %ha = llvm.call @virtio_cfg_read32(%dev, %oha) : (!llvm.ptr, i64) -> i64
              %ml = llvm.call @virtio_cfg_read32(%dev, %oml) : (!llvm.ptr, i64) -> i64
              %mh = llvm.call @virtio_cfg_read32(%dev, %omh) : (!llvm.ptr, i64) -> i64
              %ak = llvm.call @virtio_cfg_read32(%dev, %oak) : (!llvm.ptr, i64) -> i64
              %ma = llvm.call @virtio_cfg_read32(%dev, %oma) : (!llvm.ptr, i64) -> i64
              %ms = llvm.call @virtio_cfg_read64(%dev, %oms) : (!llvm.ptr, i64) -> i64
              %mhs = arith.shli %mh, %c32 : i64
              %mm = arith.ori %mhs, %ml : i64
              %g4 = llvm.mlir.addressof @vc_hash : !llvm.ptr
              llvm.store %ha, %g4 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g5 = llvm.mlir.addressof @vc_mac : !llvm.ptr
              llvm.store %mm, %g5 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g6 = llvm.mlir.addressof @vc_akcipher : !llvm.ptr
              llvm.store %ak, %g6 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g7 = llvm.mlir.addressof @vc_maxauth : !llvm.ptr
              llvm.store %ma, %g7 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g8 = llvm.mlir.addressof @vc_maxsize : !llvm.ptr
              llvm.store %ms, %g8 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %chs = arith.shli %ch, %c32 : i64
              %cm = arith.ori %chs, %cl : i64
              %g1 = llvm.mlir.addressof @vc_cipher : !llvm.ptr
              llvm.store %cm, %g1 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g2 = llvm.mlir.addressof @vc_aead : !llvm.ptr
              llvm.store %ae, %g2 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %g3 = llvm.mlir.addressof @vc_maxkey : !llvm.ptr
              llvm.store %mk, %g3 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %gv = llvm.mlir.addressof @vc_dev : !llvm.ptr
              llvm.store %dev, %gv atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %gd = llvm.mlir.addressof @vc_dqs : !llvm.ptr
              llvm.store %dqs, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %gq = llvm.mlir.addressof @vc_cq : !llvm.ptr
              llvm.store %cq, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
              %g0 = llvm.mlir.addressof @vc_services : !llvm.ptr
              llvm.store %sv, %g0 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
              %m = llvm.mlir.addressof @msg_ready : !llvm.ptr
              llvm.call @puts(%m) : (!llvm.ptr) -> ()
              llvm.call @puthex(%sv) : (i64) -> ()
              %nl = arith.constant 10 : i8
              llvm.call @putc(%nl) : (i8) -> ()
            }
            scf.yield %d : i64
          } else {
            scf.yield %enomem : i64
          }
          // Published only on success (DRIVER_OK accepted).
          %r3fail = arith.cmpi ne, %r3, %c0 : i64
          %unused = arith.andi %r3fail, %dok : i1
          scf.if %unused {
            llvm.call @free(%dqs) : (!llvm.ptr) -> ()
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %enodev : i64
        }
        %vfail = arith.cmpi ne, %r2, %c0 : i64
        scf.if %vfail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
        %m = llvm.mlir.addressof @msg_bad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
        %pos = arith.subi %c0, %rr : i64
        llvm.call @putu64(%pos) : (i64) -> ()
        %nl = arith.constant 10 : i8
        llvm.call @putc(%nl) : (i8) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Unbinds the bound device pci (closing it first): requests, published
  // configuration and queues go (callers arriving later get -ENODEV or see
  // no service), the callers inside a request are waited for (theirs end
  // with -EIO once the device is closed), the queue set is freed and the
  // claim dropped, so a device added later probes like the first.
  // Sessions die with the device.  -ENODEV when pci is not the bound
  // device.  O(1) plus the wait for the callers.
  func.func @vcrypto_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gv = llvm.mlir.addressof @vc_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gv, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %g0 = llvm.mlir.addressof @vc_services : !llvm.ptr
      llvm.store %c0, %g0 atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %gq = llvm.mlir.addressof @vc_cq : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gd = llvm.mlir.addressof @vc_dqs : !llvm.ptr
      %set = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      llvm.store %null, %gd atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @vc_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.call @free(%set) : (!llvm.ptr) -> ()
      llvm.store %null, %gv atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gc = llvm.mlir.addressof @vc_claimed : !llvm.ptr
      llvm.store %c0, %gc atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %m = llvm.mlir.addressof @msg_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
