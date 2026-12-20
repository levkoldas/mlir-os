// TLS 1.3 record protection (RFC 8446 §5) and error/alert mapping.
//
// Record header: type u8, legacy_record_version 0x0303, length u16, all
// big-endian (§5.1).  Protected records (§5.2) carry TLSInnerPlaintext =
// content || content_type || zeros as an AEAD ciphertext with additional
// data = the 5-byte record header and per-record nonce = iv XOR
// (0^32 || seq_be64) (§5.3); seq starts at 0 for every new key.
//
// AEAD state (@tls_aead, guest/layout/tls_record.mlir): suite (0 = no
// protection yet), seq, iv[12] and the keyed AEAD context (algo.aead_init:
// AES round keys and GHASH table, or the ChaCha20 key), built once per
// traffic key.
//   tls_aead_init(a, suite, traffic_secret) -> 0 | -22 (unknown suite) |
//       -12 (no memory for the context)
//   tls_aead_clear(a)                  free the context, wipe, back to no
//                                      protection (a zeroed state is valid)
//   tls_suite_aead(suite, key) -> AEAD context (algo.aead_init) for the
//       suite's key: TLS_AES_128_GCM_SHA256 (0x1301), TLS_AES_256_GCM_SHA384
//       (0x1302) or TLS_CHACHA20_POLY1305_SHA256 (0x1303); null when out of
//       memory.  Shared with QUIC packet protection.
//   tls_record_seal(a, type, in, len, out) -> record length | error
//       out receives header || protected payload: len + 22 bytes when
//       protected, len + 5 otherwise.  in may equal out + 5.
//       len > 2^14 -> TLS_E(record_overflow) (§5.1)
//   tls_record_seal_batch(a, type, in, len, out) -> bytes written | error
//       len <= TLS_BATCH_RECORDS (8) * 2^14: records of 2^14 bytes but the
//       last, back to back in out (len + 22 per record when protected);
//       their AEAD seals run as one batch through crypto/offload.mlir
//       (inline, as parallel tasks or on virtio-crypto, by its cost
//       model), all sealed before it returns, so out is sent in order.
//       in must not overlap out.
//   tls_record_open_batch(a, recs, n, lens, types) -> first failing index
//       | n.  recs: n <= TLS_BATCH_RECORDS (8) pointers to whole records
//       (header included; each complete as its header says), consecutive
//       in sequence-number order; each is opened in place (plaintext at
//       rec + 5).  lens[i] = plaintext length | error, types[i] = the real
//       content type.  The headers are checked in order and the batch
//       ends at the first that fails; the protected records before it are
//       opened as one AEAD batch (crypto/offload.mlir aead_open_batch:
//       inline multi-buffer, parallel tasks or the device by its cost
//       model), each verified on its own, so a record failing
//       authentication does not stop the others (its ciphertext stays
//       intact: the CPU paths check the tag before decrypting, and
//       in-place batches never go to the device).  A single record is the
//       n = 1 batch.  Errors: bad_record_mac (authentication),
//       record_overflow (ciphertext > 2^14 + 256 or plaintext > 2^14),
//       unexpected_message (protected record not of type application_data,
//       or an inner plaintext of only zeros), internal_error (a device
//       failure).
//   tls_record_hdr_len(hdr) -> payload length | TLS_E(record_overflow) /
//       TLS_E(decode_error) for a bad version byte pair
//
// Error codes (shared by the whole TLS stack):
//   TLS_E(alert)      = -(256 + alert)   local failure, alert to send
//   TLS_E_PEER(alert) = -(768 + alert)   fatal alert received from the peer
//   X.509 path errors -513..-521 (crypto/x509.mlir), negative errno values
//   tls_err_alert(err) -> the AlertDescription to send for err:
//       TLS_E(a) -> a; -514 -> certificate_expired (45); -516 -> unknown_ca
//       (48); -520 -> unsupported_certificate (43); other X.509 errors ->
//       bad_certificate (42); anything else -> internal_error (80)
// Seal/open are O(len); no secret-dependent branches beyond the AEADs'.
// A batch is O(len) work, spread over CPUs or the device per the model.
// Batch opening follows Linux kTLS RX (tls_sw_recvmsg decrypting the
// queued records of one read) with the per-record verdicts of WireGuard's
// parallel decryption; ordering stays with the caller, which delivers the
// results in sequence.
module {
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @ct_wipe(!llvm.ptr, i64)
  func.func private @tls13_traffic_keys(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @aead_seal_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @aead_open_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  func.func @tls_err_alert(%err: i64) -> i64 {
    %m256 = arith.constant -256 : i64
    %m511 = arith.constant -511 : i64
    %m513 = arith.constant -513 : i64
    %m514 = arith.constant -514 : i64
    %m516 = arith.constant -516 : i64
    %m520 = arith.constant -520 : i64
    %m521 = arith.constant -521 : i64
    %a42 = arith.constant 42 : i64
    %a43 = arith.constant 43 : i64
    %a45 = arith.constant 45 : i64
    %a48 = arith.constant 48 : i64
    %a80 = arith.constant 80 : i64
    %c256 = arith.constant 256 : i64
    %le = arith.cmpi sle, %err, %m256 : i64
    %ge = arith.cmpi sge, %err, %m511 : i64
    %tls = arith.andi %le, %ge : i1
    %neg = arith.subi %m256, %err : i64
    %xle = arith.cmpi sle, %err, %m513 : i64
    %xge = arith.cmpi sge, %err, %m521 : i64
    %x509 = arith.andi %xle, %xge : i1
    %is514 = arith.cmpi eq, %err, %m514 : i64
    %is516 = arith.cmpi eq, %err, %m516 : i64
    %is520 = arith.cmpi eq, %err, %m520 : i64
    %x0 = arith.select %is514, %a45, %a42 : i64
    %x1 = arith.select %is516, %a48, %x0 : i64
    %x2 = arith.select %is520, %a43, %x1 : i64
    %r0 = arith.select %x509, %x2, %a80 : i64
    %r = arith.select %tls, %neg, %r0 : i64
    return %r : i64
  }

  func.func @tls_aead_clear(%a: !llvm.ptr) {
    %ctx = layout.load %a, @tls_aead::@ctx : !llvm.ptr -> !llvm.ptr
    algo.aead_free %ctx
    %n = layout.size @tls_aead
    llvm.call @ct_wipe(%a, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @tls_suite_aead(%suite: i64, %key: !llvm.ptr) -> !llvm.ptr {
    %aes128 = arith.constant 4865 : i64
    %chacha = arith.constant 4867 : i64
    %is128 = arith.cmpi eq, %suite, %aes128 : i64
    %ischa = arith.cmpi eq, %suite, %chacha : i64
    %r = scf.if %is128 -> (!llvm.ptr) {
      %c = algo.aead_init aes128gcm %key
      scf.yield %c : !llvm.ptr
    } else {
      %r2 = scf.if %ischa -> (!llvm.ptr) {
        %c = algo.aead_init chacha20poly1305 %key
        scf.yield %c : !llvm.ptr
      } else {
        %c = algo.aead_init aes256gcm %key
        scf.yield %c : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @tls_aead_init(%a: !llvm.ptr, %suite: i64, %secret: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @tls_aead_clear(%a) : (!llvm.ptr) -> ()
    %key = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %iv = layout.addr %a, @tls_aead::@iv : !llvm.ptr
    %r = func.call @tls13_traffic_keys(%suite, %secret, %key, %iv) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi ne, %r, %c0 : i64
    cf.cond_br %bad, ^fail, ^keyed
  ^fail:
    llvm.call @ct_wipe(%key, %c32) : (!llvm.ptr, i64) -> ()
    return %einval : i64
  ^keyed:
    %ctx = func.call @tls_suite_aead(%suite, %key) : (i64, !llvm.ptr) -> !llvm.ptr
    llvm.call @ct_wipe(%key, %c32) : (!llvm.ptr, i64) -> ()
    %none = llvm.icmp "eq" %ctx, %null : !llvm.ptr
    cf.cond_br %none, ^oom, ^done
  ^oom:
    %n = layout.size @tls_aead
    llvm.call @ct_wipe(%a, %n) : (!llvm.ptr, i64) -> ()
    return %enomem : i64
  ^done:
    layout.store %ctx, %a, @tls_aead::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %suite, %a, @tls_aead::@suite : i64, !llvm.ptr
    layout.store %c0, %a, @tls_aead::@seq : i64, !llvm.ptr
    return %c0 : i64
  }

  // Per-record nonce into n[12]; advances the sequence number.
  func.func private @nonce(%a: !llvm.ptr, %n: !llvm.ptr) {
    %c4 = arith.constant 4 : i64
    %c12 = arith.constant 12 : i64
    %c1 = arith.constant 1 : i64
    %iv = layout.addr %a, @tls_aead::@iv : !llvm.ptr
    %m = llvm.call @memcpy(%n, %iv, %c12) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %seq = layout.load %a, @tls_aead::@seq : !llvm.ptr -> i64
    %sbe = llvm.intr.bswap(%seq) : (i64) -> i64
    %tail = llvm.getelementptr %n[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %t = llvm.load %tail {alignment = 1 : i64} : !llvm.ptr -> i64
    %x = arith.xori %t, %sbe : i64
    llvm.store %x, %tail {alignment = 1 : i64} : i64, !llvm.ptr
    %s1 = arith.addi %seq, %c1 : i64
    layout.store %s1, %a, @tls_aead::@seq : i64, !llvm.ptr
    return
  }

  func.func private @put_hdr(%out: !llvm.ptr, %type: i64, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %v3 = arith.constant 3 : i64
    %lb1 = llvm.getelementptr %out[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb1t = arith.trunci %type : i64 to i8
    llvm.store %lb1t, %lb1 : i8, !llvm.ptr
    %lb2 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb2t = arith.trunci %v3 : i64 to i8
    llvm.store %lb2t, %lb2 : i8, !llvm.ptr
    %lb3 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb3t = arith.trunci %v3 : i64 to i8
    llvm.store %lb3t, %lb3 : i8, !llvm.ptr
    %hi = arith.shrui %len, %c8 : i64
    %lb4 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb4t = arith.trunci %hi : i64 to i8
    llvm.store %lb4t, %lb4 : i8, !llvm.ptr
    %lb5 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb5t = arith.trunci %len : i64 to i8
    llvm.store %lb5t, %lb5 : i8, !llvm.ptr
    return
  }

  func.func @tls_record_seal(%a: !llvm.ptr, %type: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %c23 = arith.constant 23 : i64
    %max = arith.constant 16384 : i64
    %chacha = arith.constant 4867 : i64
    %eover = arith.constant -278 : i64
    %eint = arith.constant -336 : i64
    %big = arith.cmpi ugt, %len, %max : i64
    cf.cond_br %big, ^overflow, ^go
  ^overflow:
    return %eover : i64
  ^go:
    %body = llvm.getelementptr %out[5] : (!llvm.ptr) -> !llvm.ptr, i8
    %mv = llvm.call @memmove(%body, %in, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %suite = layout.load %a, @tls_aead::@suite : !llvm.ptr -> i64
    %plain = arith.cmpi eq, %suite, %c0 : i64
    cf.cond_br %plain, ^clear, ^protect
  ^clear:
    func.call @put_hdr(%out, %type, %len) : (!llvm.ptr, i64, i64) -> ()
    %tl = arith.addi %len, %c5 : i64
    return %tl : i64
  ^protect:
    %tpos = arith.addi %len, %c5 : i64
    %lb6 = llvm.getelementptr %out[%tpos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb6t = arith.trunci %type : i64 to i8
    llvm.store %lb6t, %lb6 : i8, !llvm.ptr
    %ilen = arith.addi %len, %c1 : i64
    %clen = arith.addi %len, %c17 : i64
    func.call @put_hdr(%out, %c23, %clen) : (!llvm.ptr, i64, i64) -> ()
    %n = llvm.alloca %c12 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @nonce(%a, %n) : (!llvm.ptr, !llvm.ptr) -> ()
    %ctx = layout.load %a, @tls_aead::@ctx : !llvm.ptr -> !llvm.ptr
    %ok = algo.aead_seal %ctx, %n, %out, %c5, %body, %ilen, %body
    %total = arith.addi %clen, %c5 : i64
    %res = arith.select %ok, %total, %eint : i64
    return %res : i64
  }

  func.func @tls_record_seal_batch(%a: !llvm.ptr, %type: i64, %in: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c17 = arith.constant 17 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %rec = arith.constant 16384 : i64
    %maxrec = arith.constant 8 : i64
    %eover = arith.constant -278 : i64
    %eint = arith.constant -336 : i64
    %max = arith.muli %rec, %maxrec : i64
    %big = arith.cmpi ugt, %len, %max : i64
    cf.cond_br %big, ^ret(%eover : i64), ^go
  ^go:
    %suite = layout.load %a, @tls_aead::@suite : !llvm.ptr -> i64
    %prot = arith.cmpi ne, %suite, %c0 : i64
    %jsz = layout.size @aead_job
    %jall = arith.muli %jsz, %maxrec : i64
    %jobs = llvm.alloca %jall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nr0 = arith.addi %len, %rec : i64
    %nr1 = arith.subi %nr0, %c1 : i64
    %nrec = arith.divui %nr1, %rec : i64
    %over = arith.select %prot, %c22, %c5 : i64
    %total = scf.for %r = %c0 to %nrec step %c1 iter_args(%pos = %c0) -> (i64) : i64 {
      %off = arith.muli %r, %rec : i64
      %left = arith.subi %len, %off : i64
      %l = arith.minui %left, %rec : i64
      %src = llvm.getelementptr %in[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hdr = llvm.getelementptr %out[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %body = llvm.getelementptr %hdr[5] : (!llvm.ptr) -> !llvm.ptr, i8
      %mv = llvm.call @memmove(%body, %src, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.if %prot {
        // TLSInnerPlaintext = content || type, sealed in place (§5.2).
        %tp = llvm.getelementptr %body[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %tb = arith.trunci %type : i64 to i8
        llvm.store %tb, %tp : i8, !llvm.ptr
        %clen = arith.addi %l, %c17 : i64
        func.call @put_hdr(%hdr, %c23, %clen) : (!llvm.ptr, i64, i64) -> ()
        %jo = arith.muli %r, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = layout.addr %j, @aead_job::@nonce : !llvm.ptr
        func.call @nonce(%a, %n) : (!llvm.ptr, !llvm.ptr) -> ()
        layout.store %hdr, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
        layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
        layout.store %body, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
        %ilen = arith.addi %l, %c1 : i64
        layout.store %ilen, %j, @aead_job::@len : i64, !llvm.ptr
        layout.store %body, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
      } else {
        func.call @put_hdr(%hdr, %type, %l) : (!llvm.ptr, i64, i64) -> ()
      }
      %step = arith.addi %l, %over : i64
      %p2 = arith.addi %pos, %step : i64
      scf.yield %p2 : i64
    }
    cf.cond_br %prot, ^seal, ^ret(%total : i64)
  ^seal:
    %ctx = layout.load %a, @tls_aead::@ctx : !llvm.ptr -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %b = func.call @aead_seal_batch(%ctx, %jobs, %nrec, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %b, %c0 : i64
    %res = arith.select %bad, %eint, %total : i64
    cf.br ^ret(%res : i64)
  ^ret(%v: i64):
    return %v : i64
  }

  func.func @tls_record_hdr_len(%hdr: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %max = arith.constant 16640 : i64
    %edec = arith.constant -306 : i64
    %eover = arith.constant -278 : i64
    %lb7 = llvm.getelementptr %hdr[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb7b = llvm.load %lb7 : !llvm.ptr -> i8
    %v0 = arith.extui %lb7b : i8 to i64
    %lb8 = llvm.getelementptr %hdr[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb8b = llvm.load %lb8 : !llvm.ptr -> i8
    %v1 = arith.extui %lb8b : i8 to i64
    %lb9 = llvm.getelementptr %hdr[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb9b = llvm.load %lb9 : !llvm.ptr -> i8
    %h = arith.extui %lb9b : i8 to i64
    %lb10 = llvm.getelementptr %hdr[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lb10b = llvm.load %lb10 : !llvm.ptr -> i8
    %l = arith.extui %lb10b : i8 to i64
    %hs = arith.shli %h, %c8 : i64
    %len = arith.ori %hs, %l : i64
    // legacy_record_version: 0x0301 (initial ClientHello) or 0x0303.
    %major = arith.cmpi eq, %v0, %c3 : i64
    %m1 = arith.cmpi eq, %v1, %c1 : i64
    %m3 = arith.cmpi eq, %v1, %c3 : i64
    %minor = arith.ori %m1, %m3 : i1
    %ver = arith.andi %major, %minor : i1
    %big = arith.cmpi ugt, %len, %max : i64
    %r0 = arith.select %big, %eover, %len : i64
    %r = arith.select %ver, %r0, %edec : i64
    return %r : i64
  }

  // Content type and length of an opened TLSInnerPlaintext of ilen bytes
  // at p: scans back over the zero padding to the type byte.  Returns
  // (length | error, type).
  func.func private @inner(%p: !llvm.ptr, %ilen: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 16384 : i64
    %eunexp = arith.constant -266 : i64
    %eover = arith.constant -278 : i64
    cf.br ^scan(%ilen : i64)
  ^scan(%k: i64):
    %empty = arith.cmpi eq, %k, %c0 : i64
    cf.cond_br %empty, ^ret(%eunexp, %c0 : i64, i64), ^look
  ^look:
    %k1 = arith.subi %k, %c1 : i64
    %q = llvm.getelementptr %p[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %b = arith.extui %v : i8 to i64
    %zero = arith.cmpi eq, %b, %c0 : i64
    cf.cond_br %zero, ^scan(%k1 : i64), ^found(%k1, %b : i64, i64)
  ^found(%clen: i64, %ct: i64):
    %cbig = arith.cmpi ugt, %clen, %max : i64
    %r = arith.select %cbig, %eover, %clen : i64
    cf.br ^ret(%r, %ct : i64, i64)
  ^ret(%res: i64, %t: i64):
    return %res, %t : i64, i64
  }

  func.func @tls_record_open_batch(%a: !llvm.ptr, %recs: !llvm.ptr, %n: i64, %lens: !llvm.ptr, %types: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %c23 = arith.constant 23 : i64
    %m1 = arith.constant -1 : i64
    %max = arith.constant 16384 : i64
    %eunexp = arith.constant -266 : i64
    %emac = arith.constant -276 : i64
    %eover = arith.constant -278 : i64
    %eint = arith.constant -336 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %maxrec = layout.constant @TLS_BATCH_RECORDS
    %jsz = layout.size @aead_job
    %jall = arith.muli %jsz, %maxrec : i64
    %jobs = llvm.alloca %jall x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %suite = layout.load %a, @tls_aead::@suite : !llvm.ptr -> i64
    %prot = arith.cmpi ne, %suite, %c0 : i64
    // Header checks in order; the batch ends before the first record
    // that fails them (its error is its result).
    %m = scf.while (%i = %c0) : (i64) -> i64 {
      %more = arith.cmpi ult, %i, %n : i64
      %ok = scf.if %more -> (i1) {
        %rp = llvm.getelementptr %recs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %rec = llvm.load %rp : !llvm.ptr -> !llvm.ptr
        %plen = func.call @tls_record_hdr_len(%rec) : (!llvm.ptr) -> i64
        %tb = llvm.load %rec : !llvm.ptr -> i8
        %type = arith.extui %tb : i8 to i64
        %body = llvm.getelementptr %rec[5] : (!llvm.ptr) -> !llvm.ptr, i8
        %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tp = llvm.getelementptr %types[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %hbad = arith.cmpi slt, %plen, %c0 : i64
        %isapp = arith.cmpi eq, %type, %c23 : i64
        %small = arith.cmpi ult, %plen, %c17 : i64
        %pbig = arith.cmpi ugt, %plen, %max : i64
        // Unprotected: the payload is the plaintext (at most 2^14).
        %e0 = arith.select %pbig, %eover, %plen : i64
        // Protected: application_data of at least the tag and type byte.
        %e1 = arith.select %small, %emac, %plen : i64
        %e2 = arith.select %isapp, %e1, %eunexp : i64
        %e3 = arith.select %prot, %e2, %e0 : i64
        %e = arith.select %hbad, %plen, %e3 : i64
        llvm.store %e, %lp : i64, !llvm.ptr
        llvm.store %type, %tp : i64, !llvm.ptr
        %good = arith.cmpi sge, %e, %c0 : i64
        %seal = arith.andi %good, %prot : i1
        scf.if %seal {
          %jo = arith.muli %i, %jsz : i64
          %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %np = layout.addr %j, @aead_job::@nonce : !llvm.ptr
          func.call @nonce(%a, %np) : (!llvm.ptr, !llvm.ptr) -> ()
          layout.store %rec, %j, @aead_job::@aad : !llvm.ptr, !llvm.ptr
          layout.store %c5, %j, @aead_job::@aad_len : i64, !llvm.ptr
          layout.store %body, %j, @aead_job::@in : !llvm.ptr, !llvm.ptr
          layout.store %plen, %j, @aead_job::@len : i64, !llvm.ptr
          layout.store %body, %j, @aead_job::@out : !llvm.ptr, !llvm.ptr
        }
        scf.yield %good : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %i1 = arith.addi %i, %c1 : i64
      scf.condition(%ok) %i1 : i64
    } do {
    ^bb0(%i: i64):
      scf.yield %i : i64
    }
    // The loop stops one past the first record failing its header check
    // (or past n): m - 1 records passed.
    %passed = arith.subi %m, %c1 : i64
    %some = arith.cmpi ne, %passed, %c0 : i64
    %open = arith.andi %some, %prot : i1
    scf.if %open {
      %ctx = layout.load %a, @tls_aead::@ctx : !llvm.ptr -> !llvm.ptr
      %ab = func.call @aead_open_batch(%ctx, %jobs, %passed, %null) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.for %i = %c0 to %passed step %c1 : i64 {
        %jo = arith.muli %i, %jsz : i64
        %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %st = layout.load %j, @aead_job::@status : !llvm.ptr -> i64
        %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tp = llvm.getelementptr %types[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %auth = arith.cmpi eq, %st, %c0 : i64
        scf.if %auth {
          %body = layout.load %j, @aead_job::@out : !llvm.ptr -> !llvm.ptr
          %plen = layout.load %j, @aead_job::@len : !llvm.ptr -> i64
          %ilen = arith.subi %plen, %c16 : i64
          %r:2 = func.call @inner(%body, %ilen) : (!llvm.ptr, i64) -> (i64, i64)
          llvm.store %r#0, %lp : i64, !llvm.ptr
          llvm.store %r#1, %tp : i64, !llvm.ptr
        } else {
          // -1: bad_record_mac; a device error: internal_error.
          %rej = arith.cmpi eq, %st, %m1 : i64
          %e = arith.select %rej, %emac, %eint : i64
          llvm.store %e, %lp : i64, !llvm.ptr
        }
      }
    }
    // The first record whose result is an error (results past the
    // failed header check are not set), else n.
    %seen0 = arith.addi %passed, %c1 : i64
    %seen = arith.minui %seen0, %n : i64
    %first = scf.for %i = %c0 to %seen step %c1 iter_args(%f = %n) -> (i64) : i64 {
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %bad = arith.cmpi slt, %l, %c0 : i64
      %unset = arith.cmpi eq, %f, %n : i64
      %take = arith.andi %bad, %unset : i1
      %f2 = arith.select %take, %i, %f : i64
      scf.yield %f2 : i64
    }
    return %first : i64
  }
}
