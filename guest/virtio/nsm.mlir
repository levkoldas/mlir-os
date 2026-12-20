// AWS Nitro Secure Module driver (virtio-nsm, device id 33): one request
// queue (0) carrying CBOR-encoded requests and responses.  Requests are
// built by the encoders below into a caller buffer; vnsm_call sends one
// and waits for its response.
//
//   nsm_probe(pci) -> 0|err              bind the first device; -EBUSY for
//                                        a second one
//   nsm_remove(pci) -> 0|-ENODEV         release the bound device pci
//       (device_remove, io/device.mlir): closed, unpublished (later calls
//       answer -ENODEV), the calls inside drained (-EIO on the closed
//       device), unbound so a later device binds; -ENODEV when pci is not
//       the bound device
//   vnsm_describe_nsm(out, cap) -> len|-1      "DescribeNSM" (text)
//   vnsm_get_random(out, cap) -> len|-1        "GetRandom" (text)
//   vnsm_describe_pcr(out, cap, idx) -> len|-1 {"DescribePCR": {"index": idx}}
//   vnsm_lock_pcr(out, cap, idx) -> len|-1     {"LockPCR": {"index": idx}}
//   vnsm_lock_pcrs(out, cap, n) -> len|-1      {"LockPCRs": {"range": n}}
//       -1 when the encoding does not fit cap.  The map encoders write
//       up to 2 + name + 2 + key + 9 bytes before checking cap.
//   vnsm_attestation(out, cap, user, ulen, nonce, nlen, pub, plen) -> len|-1
//       {"Attestation": {"user_data": u, "nonce": n, "public_key": p}}, each
//       a byte string or null (pointer null); nothing written beyond cap
//   vnsm_extend_pcr(out, cap, idx, data, dlen) -> len|-1
//       {"ExtendPCR": {"index": idx, "data": bytes}}; nothing written
//       beyond cap
//   vnsm_parse_bytes(buf, n, name, nlen, key, klen, out_p, out_len) -> 0|-1
//       {name: {..., key: bytes, ...}} (the inner map's other values
//       unsigned, negative, text, byte string or simple): *out_p = bytes,
//       *out_len = length.  Responses: Attestation -> "document" (the
//       COSE_Sign1 attestation document, RFC 9052 §4.2), ExtendPCR and
//       DescribePCR -> "data" (the PCR value)
//   vnsm_parse_getrandom(buf, n, out_p, out_len) -> 0|-1
//       {"GetRandom": {"random": bytes}}: *out_p = bytes, *out_len = length
//   vnsm_parse_error(buf, n, out_code) -> 0|-1
//       {"Error": name}: *out_code = 1 InvalidArgument, 2 InvalidIndex,
//       3 InvalidResponse, 4 ReadOnlyIndex, 5 InvalidOperation,
//       6 BufferTooSmall, 7 InputTooLarge, 8 InternalError
//   vnsm_call(req, rlen, resp, cap) -> response length | err
//       -ENODEV without a device, -EINVAL with cap < 12288
//
// Complexity: encoders and parsers O(n); vnsm_call one device round trip.
// Uses parse/cbor.mlir.  Request and response layouts: the AWS Nitro
// Enclaves NSM API (aws-nitro-enclaves-nsm-api, src/api/mod.rs Request and
// Response enums, serde CBOR: a unit variant is its name as text, a struct
// variant a one-entry map of its name to a map of its fields); QEMU's
// virtio-nsm accepts PCR indices below 256 and extends a PCR to
// SHA-384(PCR || data).
// Operator interface: the shell's `nsm` command (apps/cmd_dev.mlir).
module {
  llvm.mlir.global internal constant @vnsm_devbad("vnsm dev: BAD\0A\00")
  llvm.mlir.global internal constant @vnsm_s_desc("DescribeNSM")
  llvm.mlir.global internal constant @vnsm_s_random("GetRandom")
  llvm.mlir.global internal constant @vnsm_s_dpcr("DescribePCR")
  llvm.mlir.global internal constant @vnsm_s_lock("LockPCR")
  llvm.mlir.global internal constant @vnsm_s_locks("LockPCRs")
  llvm.mlir.global internal constant @vnsm_s_index("index")
  llvm.mlir.global internal constant @vnsm_s_range("range")
  llvm.mlir.global internal constant @vnsm_s_error("Error")
  llvm.mlir.global internal constant @vnsm_s_randkey("random")
  llvm.mlir.global internal constant @vnsm_s_attest("Attestation")
  llvm.mlir.global internal constant @vnsm_s_user("user_data")
  llvm.mlir.global internal constant @vnsm_s_nonce("nonce")
  llvm.mlir.global internal constant @vnsm_s_pubkey("public_key")
  llvm.mlir.global internal constant @vnsm_s_extend("ExtendPCR")
  llvm.mlir.global internal constant @vnsm_s_data("data")
  llvm.mlir.global internal constant @vnsm_e_arg("InvalidArgument")
  llvm.mlir.global internal constant @vnsm_e_index("InvalidIndex")
  llvm.mlir.global internal constant @vnsm_e_resp("InvalidResponse")
  llvm.mlir.global internal constant @vnsm_e_ro("ReadOnlyIndex")
  llvm.mlir.global internal constant @vnsm_e_op("InvalidOperation")
  llvm.mlir.global internal constant @vnsm_e_small("BufferTooSmall")
  llvm.mlir.global internal constant @vnsm_e_large("InputTooLarge")
  llvm.mlir.global internal constant @vnsm_e_internal("InternalError")
  llvm.mlir.global external @vnsm_q() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.mlir.global internal @vnsm_busy(dense<0> : tensor<7xi64>) {alignment = 16 : i64} : !llvm.array<7 x i64>
  // Callers inside vnsm_call (io/drvusers.mlir).
  llvm.mlir.global internal @vnsm_users(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @vnsm_gone("nsm: removed\0A\00")
  llvm.mlir.global internal @vnsm_dev() {alignment = 8 : i64} : !llvm.ptr {
    %0 = llvm.mlir.zero : !llvm.ptr
    llvm.return %0 : !llvm.ptr
  }
  llvm.func @puts(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @virtio_open(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @virtio_close(!llvm.ptr)
  llvm.func @drv_bound(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @drv_enter(!llvm.ptr)
  llvm.func @drv_exit(!llvm.ptr)
  llvm.func @drv_drain(!llvm.ptr)
  llvm.func @virtio_driver_ok(!llvm.ptr) -> i64
  llvm.func @vq_create(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @vq_submit(!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @virtio_reset(!llvm.ptr) -> i64
  func.func private @vq_request(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  func.func private @cbor_head(!llvm.ptr, i64, i64) -> i64
  func.func private @cbor_decode_head(!llvm.ptr, i64, !llvm.ptr) -> i64

  func.func @nsm_probe(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ebusy = arith.constant -16 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
    %old = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %old, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      scf.yield %ebusy : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %o = llvm.call @virtio_open(%pci, %c0, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %opened = arith.cmpi eq, %o, %c0 : i64
      %rr = scf.if %opened -> (i64) {
        %dev = llvm.load %out : !llvm.ptr -> !llvm.ptr
        %cb = work.fn_addr @vnsm_req_done
        %q = llvm.call @vq_create(%dev, %c0, %c0, %cb, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> !llvm.ptr
        %qok = llvm.icmp "ne" %q, %null : !llvm.ptr
        %r3 = scf.if %qok -> (i64) {
          %d = llvm.call @virtio_driver_ok(%dev) : (!llvm.ptr) -> i64
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %gd = llvm.mlir.addressof @vnsm_dev : !llvm.ptr
            llvm.store %dev, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
            llvm.store %q, %gq atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          }
          scf.yield %d : i64
        } else {
          scf.yield %enomem : i64
        }
        %fail = arith.cmpi ne, %r3, %c0 : i64
        scf.if %fail {
          llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %o : i64
      }
      %failed = arith.cmpi ne, %rr, %c0 : i64
      scf.if %failed {
        %m = llvm.mlir.addressof @vnsm_devbad : !llvm.ptr
        llvm.call @puts(%m) : (!llvm.ptr) -> ()
      }
      scf.yield %rr : i64
    }
    return %r : i64
  }

  // Text string item: head (major 3) then the bytes; len < 24.
  func.func private @vnsm_text(%out: !llvm.ptr, %cap: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %total = arith.addi %len, %c1 : i64
    %fits = arith.cmpi ule, %total, %cap : i64
    %r = scf.if %fits -> (i64) {
      %h = func.call @cbor_head(%out, %c3, %len) : (!llvm.ptr, i64, i64) -> i64
      %d = llvm.getelementptr %out[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%d, %s, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      scf.yield %total : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // {name: {key: idx}}: two one-entry maps, text name and key, unsigned idx.
  func.func private @vnsm_indexed(%out: !llvm.ptr, %cap: i64, %name: !llvm.ptr, %nlen: i64, %key: !llvm.ptr, %klen: i64, %idx: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %h1 = func.call @cbor_head(%out, %c5, %c1) : (!llvm.ptr, i64, i64) -> i64
    %p1 = llvm.getelementptr %out[%h1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h2 = func.call @cbor_head(%p1, %c3, %nlen) : (!llvm.ptr, i64, i64) -> i64
    %p2 = llvm.getelementptr %p1[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m1 = llvm.call @memcpy(%p2, %name, %nlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p3 = llvm.getelementptr %p2[%nlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h3 = func.call @cbor_head(%p3, %c5, %c1) : (!llvm.ptr, i64, i64) -> i64
    %p4 = llvm.getelementptr %p3[%h3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h4 = func.call @cbor_head(%p4, %c3, %klen) : (!llvm.ptr, i64, i64) -> i64
    %p5 = llvm.getelementptr %p4[%h4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m2 = llvm.call @memcpy(%p5, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %p6 = llvm.getelementptr %p5[%klen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %h5 = func.call @cbor_head(%p6, %c0, %idx) : (!llvm.ptr, i64, i64) -> i64
    %a = arith.addi %h1, %h2 : i64
    %b = arith.addi %a, %nlen : i64
    %c = arith.addi %b, %h3 : i64
    %d = arith.addi %c, %h4 : i64
    %e = arith.addi %d, %klen : i64
    %total = arith.addi %e, %h5 : i64
    %fits = arith.cmpi ule, %total, %cap : i64
    %r = arith.select %fits, %total, %cm1 : i64
    return %r : i64
  }

  func.func @vnsm_describe_nsm(%out: !llvm.ptr, %cap: i64) -> i64 {
    %s = llvm.mlir.addressof @vnsm_s_desc : !llvm.ptr
    %n = arith.constant 11 : i64
    %r = func.call @vnsm_text(%out, %cap, %s, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @vnsm_get_random(%out: !llvm.ptr, %cap: i64) -> i64 {
    %s = llvm.mlir.addressof @vnsm_s_random : !llvm.ptr
    %n = arith.constant 9 : i64
    %r = func.call @vnsm_text(%out, %cap, %s, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  func.func @vnsm_describe_pcr(%out: !llvm.ptr, %cap: i64, %idx: i64) -> i64 {
    %s = llvm.mlir.addressof @vnsm_s_dpcr : !llvm.ptr
    %k = llvm.mlir.addressof @vnsm_s_index : !llvm.ptr
    %n = arith.constant 11 : i64
    %kn = arith.constant 5 : i64
    %r = func.call @vnsm_indexed(%out, %cap, %s, %n, %k, %kn, %idx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @vnsm_lock_pcr(%out: !llvm.ptr, %cap: i64, %idx: i64) -> i64 {
    %s = llvm.mlir.addressof @vnsm_s_lock : !llvm.ptr
    %k = llvm.mlir.addressof @vnsm_s_index : !llvm.ptr
    %n = arith.constant 7 : i64
    %kn = arith.constant 5 : i64
    %r = func.call @vnsm_indexed(%out, %cap, %s, %n, %k, %kn, %idx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  func.func @vnsm_lock_pcrs(%out: !llvm.ptr, %cap: i64, %range: i64) -> i64 {
    %s = llvm.mlir.addressof @vnsm_s_locks : !llvm.ptr
    %k = llvm.mlir.addressof @vnsm_s_range : !llvm.ptr
    %n = arith.constant 8 : i64
    %kn = arith.constant 5 : i64
    %r = func.call @vnsm_indexed(%out, %cap, %s, %n, %k, %kn, %range) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }

  // Bytes of the shortest head carrying argument v (cbor_head's length).
  func.func private @vnsm_head_size(%v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c24 = arith.constant 24 : i64
    %c2p8 = arith.constant 256 : i64
    %c2p16 = arith.constant 65536 : i64
    %c2p32 = arith.constant 4294967296 : i64
    %l32 = arith.cmpi ult, %v, %c2p32 : i64
    %l16 = arith.cmpi ult, %v, %c2p16 : i64
    %l8 = arith.cmpi ult, %v, %c2p8 : i64
    %tiny = arith.cmpi ult, %v, %c24 : i64
    %a = arith.select %l32, %c5, %c9 : i64
    %b = arith.select %l16, %c3, %a : i64
    %c = arith.select %l8, %c2, %b : i64
    %r = arith.select %tiny, %c1, %c : i64
    return %r : i64
  }

  // Encoded size of a byte string of len bytes, or of null (p null).
  func.func private @vnsm_bstr_size(%p: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %p, %null : !llvm.ptr
    %h = func.call @vnsm_head_size(%len) : (i64) -> i64
    %b = arith.addi %h, %len : i64
    %r = arith.select %isnull, %c1, %b : i64
    return %r : i64
  }

  // Writes the item (major 2 byte string or 3 text) s[0, len), or null
  // (0xF6) for a null s; returns the bytes written.
  func.func private @vnsm_put_str(%out: !llvm.ptr, %major: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %isnull = llvm.icmp "eq" %s, %null : !llvm.ptr
    %r = scf.if %isnull -> (i64) {
      %f6 = arith.constant -10 : i8
      llvm.store %f6, %out : i8, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      %h = func.call @cbor_head(%out, %major, %len) : (!llvm.ptr, i64, i64) -> i64
      %d = llvm.getelementptr %out[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%d, %s, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t = arith.addi %h, %len : i64
      scf.yield %t : i64
    }
    return %r : i64
  }

  // {"Attestation": {"user_data": .., "nonce": .., "public_key": ..}}:
  // 1 + 12 + 1 + 10 + 6 + 11 bytes of heads and keys plus the three values.
  func.func @vnsm_attestation(%out: !llvm.ptr, %cap: i64, %user: !llvm.ptr, %ulen: i64, %nonce: !llvm.ptr, %nlen: i64, %pub: !llvm.ptr, %plen: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %fixed = arith.constant 41 : i64
    %su = func.call @vnsm_bstr_size(%user, %ulen) : (!llvm.ptr, i64) -> i64
    %sn = func.call @vnsm_bstr_size(%nonce, %nlen) : (!llvm.ptr, i64) -> i64
    %sp = func.call @vnsm_bstr_size(%pub, %plen) : (!llvm.ptr, i64) -> i64
    %t0 = arith.addi %fixed, %su : i64
    %t1 = arith.addi %t0, %sn : i64
    %total = arith.addi %t1, %sp : i64
    %fits = arith.cmpi ule, %total, %cap : i64
    %r = scf.if %fits -> (i64) {
      %name = llvm.mlir.addressof @vnsm_s_attest : !llvm.ptr
      %ku = llvm.mlir.addressof @vnsm_s_user : !llvm.ptr
      %kn = llvm.mlir.addressof @vnsm_s_nonce : !llvm.ptr
      %kp = llvm.mlir.addressof @vnsm_s_pubkey : !llvm.ptr
      %l11 = arith.constant 11 : i64
      %l9 = arith.constant 9 : i64
      %l10 = arith.constant 10 : i64
      %h1 = func.call @cbor_head(%out, %c5, %c1) : (!llvm.ptr, i64, i64) -> i64
      %p1 = llvm.getelementptr %out[%h1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w1 = func.call @vnsm_put_str(%p1, %c3, %name, %l11) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p2 = llvm.getelementptr %p1[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h2 = func.call @cbor_head(%p2, %c5, %c3) : (!llvm.ptr, i64, i64) -> i64
      %p3 = llvm.getelementptr %p2[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w3 = func.call @vnsm_put_str(%p3, %c3, %ku, %l9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p4 = llvm.getelementptr %p3[%w3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w4 = func.call @vnsm_put_str(%p4, %c2, %user, %ulen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p5 = llvm.getelementptr %p4[%w4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w5 = func.call @vnsm_put_str(%p5, %c3, %kn, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p6 = llvm.getelementptr %p5[%w5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w6 = func.call @vnsm_put_str(%p6, %c2, %nonce, %nlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p7 = llvm.getelementptr %p6[%w6] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w7 = func.call @vnsm_put_str(%p7, %c3, %kp, %l10) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p8 = llvm.getelementptr %p7[%w7] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w8 = func.call @vnsm_put_str(%p8, %c2, %pub, %plen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %total : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // {"ExtendPCR": {"index": idx, "data": bytes}}: 1 + 10 + 1 + 6 + 5 bytes
  // of heads and keys plus the index and the data.
  func.func @vnsm_extend_pcr(%out: !llvm.ptr, %cap: i64, %idx: i64, %data: !llvm.ptr, %dlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %cm1 = arith.constant -1 : i64
    %fixed = arith.constant 23 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nodata = llvm.icmp "eq" %data, %null : !llvm.ptr
    %si = func.call @vnsm_head_size(%idx) : (i64) -> i64
    %sd = func.call @vnsm_bstr_size(%data, %dlen) : (!llvm.ptr, i64) -> i64
    %t0 = arith.addi %fixed, %si : i64
    %total = arith.addi %t0, %sd : i64
    %fits0 = arith.cmpi ule, %total, %cap : i64
    %true = arith.constant true
    %hasdata = arith.xori %nodata, %true : i1
    %fits = arith.andi %fits0, %hasdata : i1
    %r = scf.if %fits -> (i64) {
      %name = llvm.mlir.addressof @vnsm_s_extend : !llvm.ptr
      %ki = llvm.mlir.addressof @vnsm_s_index : !llvm.ptr
      %kd = llvm.mlir.addressof @vnsm_s_data : !llvm.ptr
      %h1 = func.call @cbor_head(%out, %c5, %c1) : (!llvm.ptr, i64, i64) -> i64
      %p1 = llvm.getelementptr %out[%h1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w1 = func.call @vnsm_put_str(%p1, %c3, %name, %c9) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p2 = llvm.getelementptr %p1[%w1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %h2 = func.call @cbor_head(%p2, %c5, %c2) : (!llvm.ptr, i64, i64) -> i64
      %p3 = llvm.getelementptr %p2[%h2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w3 = func.call @vnsm_put_str(%p3, %c3, %ki, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p4 = llvm.getelementptr %p3[%w3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w4 = func.call @cbor_head(%p4, %c0, %idx) : (!llvm.ptr, i64, i64) -> i64
      %p5 = llvm.getelementptr %p4[%w4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w5 = func.call @vnsm_put_str(%p5, %c3, %kd, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %p6 = llvm.getelementptr %p5[%w5] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %w6 = func.call @vnsm_put_str(%p6, %c2, %data, %dlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %total : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // The CBOR head at p[0, n): (major type, argument, head length), the
  // length -1 when n is too short or the head reserved.
  func.func private @vnsm_head(%p: !llvm.ptr, %n: i64) -> (i64, i64, i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %o = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %hl = func.call @cbor_decode_head(%p, %n, %o) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %mp = llvm.getelementptr %o[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %major = llvm.load %o : !llvm.ptr -> i64
    %arg = llvm.load %mp : !llvm.ptr -> i64
    return %major, %arg, %hl : i64, i64, i64
  }

  // Bytes of the text item at p when it equals s[0, len), else -1.  The
  // whole CBOR argument is the length (a 261-byte key is not a 5-byte
  // one).
  func.func private @vnsm_key(%p: !llvm.ptr, %n: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %argmask = arith.constant 72057594037927935 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %h:3 = func.call @vnsm_head(%p, %n) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %valid = arith.cmpi sge, %h#2, %c0 : i64
    %text = arith.cmpi eq, %h#0, %c3 : i64
    %samelen = arith.cmpi eq, %h#1, %len : i64
    %hok = arith.cmpi sgt, %h#2, %c0 : i64
    %total = arith.addi %h#2, %len : i64
    %inside = arith.cmpi ule, %total, %n : i64
    %a = arith.andi %valid, %text : i1
    %b = arith.andi %a, %samelen : i1
    %c = arith.andi %b, %hok : i1
    %d = arith.andi %c, %inside : i1
    %r = scf.if %d -> (i64) {
      %q = llvm.getelementptr %p[%h#2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cmp = llvm.call @memcmp(%q, %s, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %cmp, %z32 : i32
      %v = arith.select %eq, %total, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Bytes of a one-entry map head at p followed by the text key s[0, len),
  // else -1.  The result is < n (the value follows).
  func.func private @vnsm_entry(%p: !llvm.ptr, %n: i64, %s: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c56 = arith.constant 56 : i64
    %argmask = arith.constant 72057594037927935 : i64
    %cm1 = arith.constant -1 : i64
    %h:3 = func.call @vnsm_head(%p, %n) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %valid = arith.cmpi sge, %h#2, %c0 : i64
    %map = arith.cmpi eq, %h#0, %c5 : i64
    %one = arith.cmpi eq, %h#1, %c1 : i64
    %hok = arith.cmpi sgt, %h#2, %c0 : i64
    %a = arith.andi %valid, %map : i1
    %b = arith.andi %a, %one : i1
    %c = arith.andi %b, %hok : i1
    %r = scf.if %c -> (i64) {
      %q = llvm.getelementptr %p[%h#2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rest = arith.subi %n, %h#2 : i64
      %k = func.call @vnsm_key(%q, %rest, %s, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %kok = arith.cmpi sgt, %k, %c0 : i64
      %total = arith.addi %h#2, %k : i64
      %more = arith.cmpi ult, %total, %n : i64
      %ok = arith.andi %kok, %more : i1
      %v = arith.select %ok, %total, %cm1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // Bytes of the scalar item at p (unsigned, negative, byte or text
  // string, or a simple value / float up to 4 bytes of argument), else -1.
  func.func private @vnsm_skip(%p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %argmask = arith.constant 72057594037927935 : i64
    %h:3 = func.call @vnsm_head(%p, %n) : (!llvm.ptr, i64) -> (i64, i64, i64)
    %valid = arith.cmpi sge, %h#2, %c0 : i64
    %hok = arith.cmpi sgt, %h#2, %c0 : i64
    %ok0 = arith.andi %valid, %hok : i1
    %isstr0 = arith.cmpi eq, %h#0, %c2 : i64
    %isstr1 = arith.cmpi eq, %h#0, %c3 : i64
    %isstr = arith.ori %isstr0, %isstr1 : i1
    %isnum = arith.cmpi ult, %h#0, %c2 : i64
    %issimple = arith.cmpi eq, %h#0, %c7 : i64
    %scalar0 = arith.ori %isnum, %issimple : i1
    %scalar = arith.ori %scalar0, %isstr : i1
    %payload = arith.select %isstr, %h#1, %c0 : i64
    %total = arith.addi %h#2, %payload : i64
    %inside = arith.cmpi ule, %total, %n : i64
    %a = arith.andi %ok0, %scalar : i1
    %b = arith.andi %a, %inside : i1
    %r = arith.select %b, %total, %cm1 : i64
    return %r : i64
  }

  func.func @vnsm_parse_bytes(%buf: !llvm.ptr, %n: i64, %name: !llvm.ptr, %nlen: i64, %key: !llvm.ptr, %klen: i64, %out_p: !llvm.ptr, %out_len: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %argmask = arith.constant 72057594037927935 : i64
    %e1 = func.call @vnsm_entry(%buf, %n, %name, %nlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok1 = arith.cmpi sgt, %e1, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      // The inner map's head.
      %p2 = llvm.getelementptr %buf[%e1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n2 = arith.subi %n, %e1 : i64
      %h:3 = func.call @vnsm_head(%p2, %n2) : (!llvm.ptr, i64) -> (i64, i64, i64)
      %valid = arith.cmpi sge, %h#2, %c0 : i64
      %ismap = arith.cmpi eq, %h#0, %c5 : i64
      %hok = arith.cmpi sgt, %h#2, %c0 : i64
      %m0 = arith.andi %valid, %ismap : i1
      %okmap = arith.andi %m0, %hok : i1
      %r2 = scf.if %okmap -> (i64) {
        // (offset of the next entry, entries left, result: -1 not found)
        %start = arith.addi %e1, %h#2 : i64
        %w:3 = scf.while (%off = %start, %left = %h#1, %res = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
          %more = arith.cmpi ugt, %left, %c0 : i64
          %pos = arith.cmpi sge, %off, %c0 : i64
          %none = arith.cmpi slt, %res, %c0 : i64
          %g0 = arith.andi %more, %pos : i1
          %go = arith.andi %g0, %none : i1
          scf.condition(%go) %off, %left, %res : i64, i64, i64
        } do {
        ^bb0(%off: i64, %left: i64, %res: i64):
          %kp = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %kn = arith.subi %n, %off : i64
          %ks = func.call @vnsm_skip(%kp, %kn) : (!llvm.ptr, i64) -> i64
          %kh:3 = func.call @vnsm_head(%kp, %kn) : (!llvm.ptr, i64) -> (i64, i64, i64)
          %ktext = arith.cmpi eq, %kh#0, %c3 : i64
          %kok0 = arith.cmpi sgt, %ks, %c0 : i64
          %kok = arith.andi %kok0, %ktext : i1
          %nx:2 = scf.if %kok -> (i64, i64) {
            %match = func.call @vnsm_key(%kp, %kn, %key, %klen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
            %voff = arith.addi %off, %ks : i64
            %vp = llvm.getelementptr %buf[%voff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %vn = arith.subi %n, %voff : i64
            %vs = func.call @vnsm_skip(%vp, %vn) : (!llvm.ptr, i64) -> i64
            %vok = arith.cmpi sgt, %vs, %c0 : i64
            %vh:3 = func.call @vnsm_head(%vp, %vn) : (!llvm.ptr, i64) -> (i64, i64, i64)
            %vbytes = arith.cmpi eq, %vh#0, %c2 : i64
            %found0 = arith.cmpi sgt, %match, %c0 : i64
            %f1 = arith.andi %found0, %vok : i1
            %found = arith.andi %f1, %vbytes : i1
            scf.if %found {
              %dp = llvm.getelementptr %vp[%vh#2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              llvm.store %dp, %out_p : !llvm.ptr, !llvm.ptr
              llvm.store %vh#1, %out_len : i64, !llvm.ptr
            }
            %next = arith.addi %voff, %vs : i64
            %nextok = arith.select %vok, %next, %cm1 : i64
            %res2 = arith.select %found, %c0, %res : i64
            scf.yield %nextok, %res2 : i64, i64
          } else {
            scf.yield %cm1, %res : i64, i64
          }
          %left2 = arith.subi %left, %c1 : i64
          scf.yield %nx#0, %left2, %nx#1 : i64, i64, i64
        }
        scf.yield %w#2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  func.func @vnsm_parse_getrandom(%buf: !llvm.ptr, %n: i64, %out_p: !llvm.ptr, %out_len: !llvm.ptr) -> i64 {
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %name = llvm.mlir.addressof @vnsm_s_random : !llvm.ptr
    %key = llvm.mlir.addressof @vnsm_s_randkey : !llvm.ptr
    %r = func.call @vnsm_parse_bytes(%buf, %n, %name, %c9, %key, %c6, %out_p, %out_len) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }

  // 1 when the text item at p is s[0, len).
  func.func private @vnsm_text_is(%p: !llvm.ptr, %n: i64, %s: !llvm.ptr, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %k = func.call @vnsm_key(%p, %n, %s, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %r = arith.cmpi sgt, %k, %c0 : i64
    return %r : i1
  }

  func.func @vnsm_parse_error(%buf: !llvm.ptr, %n: i64, %out_code: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %cm1 = arith.constant -1 : i64
    %name = llvm.mlir.addressof @vnsm_s_error : !llvm.ptr
    %e = func.call @vnsm_entry(%buf, %n, %name, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %e, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %p = llvm.getelementptr %buf[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = arith.subi %n, %e : i64
      %s1 = llvm.mlir.addressof @vnsm_e_arg : !llvm.ptr
      %s2 = llvm.mlir.addressof @vnsm_e_index : !llvm.ptr
      %s3 = llvm.mlir.addressof @vnsm_e_resp : !llvm.ptr
      %s4 = llvm.mlir.addressof @vnsm_e_ro : !llvm.ptr
      %s5 = llvm.mlir.addressof @vnsm_e_op : !llvm.ptr
      %s6 = llvm.mlir.addressof @vnsm_e_small : !llvm.ptr
      %s7 = llvm.mlir.addressof @vnsm_e_large : !llvm.ptr
      %s8 = llvm.mlir.addressof @vnsm_e_internal : !llvm.ptr
      %l12 = arith.constant 12 : i64
      %l13 = arith.constant 13 : i64
      %l14 = arith.constant 14 : i64
      %l15 = arith.constant 15 : i64
      %l16 = arith.constant 16 : i64
      %m1 = func.call @vnsm_text_is(%p, %m, %s1, %l15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m2 = func.call @vnsm_text_is(%p, %m, %s2, %l12) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m3 = func.call @vnsm_text_is(%p, %m, %s3, %l15) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m4 = func.call @vnsm_text_is(%p, %m, %s4, %l13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m5 = func.call @vnsm_text_is(%p, %m, %s5, %l16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m6 = func.call @vnsm_text_is(%p, %m, %s6, %l14) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m7 = func.call @vnsm_text_is(%p, %m, %s7, %l13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %m8 = func.call @vnsm_text_is(%p, %m, %s8, %l13) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
      %k1 = arith.constant 1 : i64
      %k2 = arith.constant 2 : i64
      %k3 = arith.constant 3 : i64
      %k4 = arith.constant 4 : i64
      %k6 = arith.constant 6 : i64
      %k7 = arith.constant 7 : i64
      %k8 = arith.constant 8 : i64
      %v1 = arith.select %m1, %k1, %c0 : i64
      %v2 = arith.select %m2, %k2, %v1 : i64
      %v3 = arith.select %m3, %k3, %v2 : i64
      %v4 = arith.select %m4, %k4, %v3 : i64
      %v5 = arith.select %m5, %c5, %v4 : i64
      %v6 = arith.select %m6, %k6, %v5 : i64
      %v7 = arith.select %m7, %k7, %v6 : i64
      %code = arith.select %m8, %k8, %v7 : i64
      %known = arith.cmpi ne, %code, %c0 : i64
      %rr = scf.if %known -> (i64) {
        llvm.store %code, %out_code : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }

  // The device takes a request as two separate chains: one device-readable
  // request buffer, then one device-writable response buffer (it pops them
  // as consecutive elements), so the request goes in asynchronously without
  // a kick and the response chain is the vq_request (whose kick publishes
  // both).  The vnsm_busy mutex (sync/mutex.mlir) keeps the pairs of
  // concurrent callers from interleaving.
  func.func private @vnsm_req_done(%ctx: !llvm.ptr, %token: i64, %len: i64) {
    return
  }
  func.func @vnsm_call(%req: !llvm.ptr, %rlen: i64, %resp: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %c12288 = arith.constant 12288 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gu = llvm.mlir.addressof @vnsm_users : !llvm.ptr
    llvm.call @drv_enter(%gu) : (!llvm.ptr) -> ()
    %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
    %q = llvm.load %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %hasq = llvm.icmp "ne" %q, %null : !llvm.ptr
    %big = arith.cmpi uge, %cap, %c12288 : i64
    %go = arith.andi %hasq, %big : i1
    %why = arith.select %hasq, %einval, %enodev : i64
    %r = scf.if %go -> (i64) {
      %gb = llvm.mlir.addressof @vnsm_busy : !llvm.ptr
      llvm.call @mutex_lock(%gb) : (!llvm.ptr) -> ()
      %sgb = layout.size @sg
      %sgv = llvm.alloca %sgb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @sg_set(%sgv, %c0, %req, %rlen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %s = llvm.call @vq_submit(%q, %sgv, %c1, %c0, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %sok = arith.cmpi eq, %s, %c0 : i64
      %rr = scf.if %sok -> (i64) {
        %tmo = arith.constant 1000000000 : i64
        %got = func.call @vq_request(%q, %null, %c0, %resp, %c12288, %c0, %tmo) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64) -> i64
        // vq_request's own timeout already reset the device; any other
        // failure left the request chain without its response partner.
        %etimedout = arith.constant -110 : i64
        %neg = arith.cmpi slt, %got, %c0 : i64
        %nottmo = arith.cmpi ne, %got, %etimedout : i64
        %orphan = arith.andi %neg, %nottmo : i1
        scf.if %orphan {
          %gd = llvm.mlir.addressof @vnsm_dev : !llvm.ptr
          %dev = llvm.load %gd atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
          %rs = llvm.call @virtio_reset(%dev) : (!llvm.ptr) -> i64
        }
        scf.yield %got : i64
      } else {
        scf.yield %s : i64
      }
      llvm.call @mutex_unlock(%gb) : (!llvm.ptr) -> ()
      scf.yield %rr : i64
    } else {
      scf.yield %why : i64
    }
    llvm.call @drv_exit(%gu) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @nsm_remove(%pci: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gd = llvm.mlir.addressof @vnsm_dev : !llvm.ptr
    %dev = llvm.call @drv_bound(%gd, %pci) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %mine = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %r = scf.if %mine -> (i64) {
      llvm.call @virtio_close(%dev) : (!llvm.ptr) -> ()
      %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
      llvm.store %null, %gq atomic seq_cst {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %gu = llvm.mlir.addressof @vnsm_users : !llvm.ptr
      llvm.call @drv_drain(%gu) : (!llvm.ptr) -> ()
      llvm.store %null, %gd atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %m = llvm.mlir.addressof @vnsm_gone : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      scf.yield %enodev : i64
    }
    return %r : i64
  }
}
