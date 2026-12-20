// vnsm encoders and response parsers against fixed CBOR images, then one
// GetRandom round trip when a device is bound.  Returns 0 (prints
// "vnsm: ok") or -1 (prints "vnsm: BAD").
//
// test_nsm_codec: the Attestation and ExtendPCR encoders against fixed CBOR
// images (and a cap one byte short), vnsm_parse_bytes on DescribePCR and
// ExtendPCR responses (skipping a boolean before the key).
// test_nsm_attest_extend (devices case, QEMU's virtio-nsm): an Attestation
// request returns a COSE_Sign1 document (CBOR array of 4, or tag 18);
// ExtendPCR of PCR 16 by "ring0" returns SHA-384(old || "ring0") and
// DescribePCR then reads that value; the shell's `nsm extend` and `nsm
// attest` print one line each.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @vnsm_call(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @vnsm_describe_nsm(!llvm.ptr, i64) -> i64
  func.func private @vnsm_describe_pcr(!llvm.ptr, i64, i64) -> i64
  func.func private @vnsm_get_random(!llvm.ptr, i64) -> i64
  func.func private @vnsm_lock_pcr(!llvm.ptr, i64, i64) -> i64
  func.func private @vnsm_lock_pcrs(!llvm.ptr, i64, i64) -> i64
  func.func private @vnsm_parse_error(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @vnsm_parse_getrandom(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @vnsm_attestation(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @vnsm_extend_pcr(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  func.func private @vnsm_parse_bytes(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @sha384_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.mlir.global external @vnsm_q() : !llvm.ptr
  llvm.mlir.global internal constant @vnsm_ok("vnsm: ok\0A\00")
  llvm.mlir.global internal constant @vnsm_bad("vnsm: BAD\0A\00")
  llvm.mlir.global internal constant @vnsm_devok("vnsm dev: ok\0A\00")
  llvm.mlir.global internal constant @vnsm_devbad("vnsm dev: BAD\0A\00")
  llvm.mlir.global internal constant @vnsm_ex_desc("kDescribeNSM")
  llvm.mlir.global internal constant @vnsm_ex_random("iGetRandom")
  llvm.mlir.global internal constant @vnsm_ex_dpcr("\A1kDescribePCR\A1eindex\07")
  llvm.mlir.global internal constant @vnsm_ex_lock("\A1gLockPCR\A1eindex\03")
  llvm.mlir.global internal constant @vnsm_ex_locks("\A1hLockPCRs\A1erange\09")
  llvm.mlir.global internal constant @vnsm_resp_random("\A1iGetRandom\A1frandomD\01\02\03\04")
  llvm.mlir.global internal constant @vnsm_resp_error("\A1eErroroInvalidArgument")
  llvm.mlir.global internal constant @vnsm_ex_attest("\A1kAttestation\A3iuser_data\F6enonceB\01\02jpublic_key\F6")
  llvm.mlir.global internal constant @vnsm_ex_extend("\A1iExtendPCR\A2eindex\10ddataBab")
  llvm.mlir.global internal constant @vnsm_resp_dpcr("\A1kDescribePCR\A2dlock\F4ddataA\AA")
  llvm.mlir.global internal constant @vnsm_resp_extend("\A1iExtendPCR\A1ddataB\01\02")
  // {"Error": "InternalError"} whose key head claims 261 bytes (79 01 05):
  // only the low byte of the length matches "Error".
  llvm.mlir.global internal constant @vnsm_resp_longkey("\A1\79\01\05Errorm\49nternalError")
  llvm.mlir.global internal constant @vnsm_k_attest("Attestation")
  llvm.mlir.global internal constant @vnsm_k_document("document")
  llvm.mlir.global internal constant @vnsm_k_dpcr("DescribePCR")
  llvm.mlir.global internal constant @vnsm_k_extend("ExtendPCR")
  llvm.mlir.global internal constant @vnsm_k_data("data")
  llvm.mlir.global internal constant @vnsm_nonce("\01\02")
  llvm.mlir.global internal constant @vnsm_ab("ab")
  llvm.mlir.global internal constant @vnsm_ring0("ring0")
  llvm.mlir.global internal constant @vnsm_nodev("no virtio-nsm\00")
  llvm.mlir.global internal constant @vnsm_l_extend("nsm extend 17 0x6162\00")
  llvm.mlir.global internal constant @vnsm_o_extend("pcr 17 \00")
  llvm.mlir.global internal constant @vnsm_l_attest("nsm attest 0102\00")
  llvm.mlir.global internal constant @vnsm_o_attest("attestation document \00")

  // Encoder check: len == want and the bytes equal ex[0, want).
  func.func private @enc(%acc: i64, %buf: !llvm.ptr, %len: i64, %ex: !llvm.ptr, %want: i64, %code: i64) -> i64 {
    %a = func.call @t_expect_eq(%acc, %len, %want, %code) : (i64, i64, i64, i64) -> i64
    %eq = func.call @t_memeq(%ex, %buf, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %b = func.call @t_expect(%a, %eq, %code) : (i64, i1, i64) -> i64
    return %b : i64
  }

  func.func @test_nsm_vnsm() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c17 = arith.constant 17 : i64
    %c18 = arith.constant 18 : i64
    %c21 = arith.constant 21 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c64 = arith.constant 64 : i64
    %c12288 = arith.constant 12288 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ex1 = llvm.mlir.addressof @vnsm_ex_desc : !llvm.ptr
    %l1 = func.call @vnsm_describe_nsm(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @enc(%c0, %buf, %l1, %ex1, %c12, %c1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ex2 = llvm.mlir.addressof @vnsm_ex_random : !llvm.ptr
    %l2 = func.call @vnsm_get_random(%buf, %c64) : (!llvm.ptr, i64) -> i64
    %k2 = arith.constant 2 : i64
    %a2 = func.call @enc(%a1, %buf, %l2, %ex2, %c10, %k2) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ex3 = llvm.mlir.addressof @vnsm_ex_dpcr : !llvm.ptr
    %l3 = func.call @vnsm_describe_pcr(%buf, %c64, %c7) : (!llvm.ptr, i64, i64) -> i64
    %a3 = func.call @enc(%a2, %buf, %l3, %ex3, %c21, %c3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ex4 = llvm.mlir.addressof @vnsm_ex_lock : !llvm.ptr
    %l4 = func.call @vnsm_lock_pcr(%buf, %c64, %c3) : (!llvm.ptr, i64, i64) -> i64
    %a4 = func.call @enc(%a3, %buf, %l4, %ex4, %c17, %c4) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %ex5 = llvm.mlir.addressof @vnsm_ex_locks : !llvm.ptr
    %l5 = func.call @vnsm_lock_pcrs(%buf, %c64, %c9) : (!llvm.ptr, i64, i64) -> i64
    %k5 = arith.constant 5 : i64
    %a5 = func.call @enc(%a4, %buf, %l5, %ex5, %c18, %k5) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64

    // {"GetRandom": {"random": h'01020304'}} and {"Error": "InvalidArgument"}.
    %rr = llvm.mlir.addressof @vnsm_resp_random : !llvm.ptr
    %outp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %outl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %g = func.call @vnsm_parse_getrandom(%rr, %c24, %outp, %outl) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %g, %c0, %k6) : (i64, i64, i64, i64) -> i64
    %rl = llvm.load %outl : !llvm.ptr -> i64
    %a7 = func.call @t_expect_eq(%a6, %rl, %c4, %c7) : (i64, i64, i64, i64) -> i64
    %rp = llvm.load %outp : !llvm.ptr -> !llvm.ptr
    %b8 = llvm.load %rp : !llvm.ptr -> i8
    %b = arith.extui %b8 : i8 to i64
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %b, %c1, %k8) : (i64, i64, i64, i64) -> i64
    %re = llvm.mlir.addressof @vnsm_resp_error : !llvm.ptr
    %code = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e = func.call @vnsm_parse_error(%re, %c23, %code) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %e, %c0, %c9) : (i64, i64, i64, i64) -> i64
    %cv = llvm.load %code : !llvm.ptr -> i64
    %a10 = func.call @t_expect_eq(%a9, %cv, %c1, %c10) : (i64, i64, i64, i64) -> i64
    %parsed = arith.cmpi eq, %a10, %c0 : i64

    // Device round trip, only with a bound device.
    %r = scf.if %parsed -> (i64) {
      %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
      %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %bound = llvm.icmp "ne" %q, %null : !llvm.ptr
      %dev = scf.if %bound -> (i64) {
        %req = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
        %resp = llvm.call @alloc_zeroed(%c12288) : (i64) -> !llvm.ptr
        %rlen = func.call @vnsm_get_random(%req, %c64) : (!llvm.ptr, i64) -> i64
        %got = func.call @vnsm_call(%req, %rlen, %resp, %c12288) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %answered = arith.cmpi sgt, %got, %c0 : i64
        %ok = scf.if %answered -> (i1) {
          %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
          %dl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %pr = func.call @vnsm_parse_getrandom(%resp, %got, %dp, %dl) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          %n = llvm.load %dl : !llvm.ptr -> i64
          %pok = arith.cmpi eq, %pr, %c0 : i64
          %some = arith.cmpi ugt, %n, %c0 : i64
          %v = arith.andi %pok, %some : i1
          scf.yield %v : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %s = scf.if %ok -> (i64) {
          %m = llvm.mlir.addressof @vnsm_devok : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        } else {
          %m = llvm.mlir.addressof @vnsm_devbad : !llvm.ptr
          llvm.call @puts(%m) : (!llvm.ptr) -> ()
          scf.yield %cm1 : i64
        }
        scf.yield %s : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %dev : i64
    } else {
      scf.yield %cm1 : i64
    }
    %pass = arith.cmpi eq, %r, %c0 : i64
    scf.if %pass {
      %m = llvm.mlir.addressof @vnsm_ok : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    } else {
      %m = llvm.mlir.addressof @vnsm_bad : !llvm.ptr
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
    }
    return %r : i64
  }

  // vnsm_parse_bytes(buf, n, name, key) -> (status, pointer, length).
  func.func private @field(%buf: !llvm.ptr, %n: i64, %name: !llvm.ptr, %nl: i64, %key: !llvm.ptr, %kl: i64) -> (i64, !llvm.ptr, i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %pl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %null, %pp : !llvm.ptr, !llvm.ptr
    llvm.store %c0, %pl : i64, !llvm.ptr
    %r = func.call @vnsm_parse_bytes(%buf, %n, %name, %nl, %key, %kl, %pp, %pl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %l = llvm.load %pl : !llvm.ptr -> i64
    return %r, %p, %l : i64, !llvm.ptr, i64
  }

  func.func @test_nsm_codec() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c11 = arith.constant 11 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c27 = arith.constant 27 : i64
    %c45 = arith.constant 45 : i64
    %c46 = arith.constant 46 : i64
    %c64 = arith.constant 64 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %nonce = llvm.mlir.addressof @vnsm_nonce : !llvm.ptr
    %l1 = func.call @vnsm_attestation(%buf, %c64, %null, %c0, %nonce, %c2, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %ex1 = llvm.mlir.addressof @vnsm_ex_attest : !llvm.ptr
    %a1 = func.call @enc(%c0, %buf, %l1, %ex1, %c46, %c1) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %l2 = func.call @vnsm_attestation(%buf, %c45, %null, %c0, %nonce, %c2, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %l2, %cm1, %c2) : (i64, i64, i64, i64) -> i64
    %ab = llvm.mlir.addressof @vnsm_ab : !llvm.ptr
    %l3 = func.call @vnsm_extend_pcr(%buf, %c64, %c16, %ab, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ex3 = llvm.mlir.addressof @vnsm_ex_extend : !llvm.ptr
    %k3 = arith.constant 3 : i64
    %a3 = func.call @enc(%a2, %buf, %l3, %ex3, %c27, %k3) : (i64, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
    %k26 = arith.constant 26 : i64
    %l4 = func.call @vnsm_extend_pcr(%buf, %k26, %c16, %ab, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %l4, %cm1, %c4) : (i64, i64, i64, i64) -> i64
    // {"DescribePCR": {"lock": false, "data": h'aa'}}
    %rd = llvm.mlir.addressof @vnsm_resp_dpcr : !llvm.ptr
    %kd = llvm.mlir.addressof @vnsm_k_dpcr : !llvm.ptr
    %kdata = llvm.mlir.addressof @vnsm_k_data : !llvm.ptr
    %f1:3 = func.call @field(%rd, %c27, %kd, %c11, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
    %k5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %f1#0, %c0, %k5) : (i64, i64, i64, i64) -> i64
    %k6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %f1#2, %c1, %k6) : (i64, i64, i64, i64) -> i64
    %b8 = llvm.load %f1#1 : !llvm.ptr -> i8
    %b = arith.extui %b8 : i8 to i64
    %xaa = arith.constant 170 : i64
    %k7 = arith.constant 7 : i64
    %a7 = func.call @t_expect_eq(%a6, %b, %xaa, %k7) : (i64, i64, i64, i64) -> i64
    // {"ExtendPCR": {"data": h'0102'}}, and a truncated copy.
    %re = llvm.mlir.addressof @vnsm_resp_extend : !llvm.ptr
    %ke = llvm.mlir.addressof @vnsm_k_extend : !llvm.ptr
    %k20 = arith.constant 20 : i64
    %f2:3 = func.call @field(%re, %k20, %ke, %c9, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
    %k8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %f2#0, %c0, %k8) : (i64, i64, i64, i64) -> i64
    %eq = func.call @t_memeq(%f2#1, %nonce, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a9 = func.call @t_expect(%a8, %eq, %c9) : (i64, i1, i64) -> i64
    %k19 = arith.constant 19 : i64
    %f3:3 = func.call @field(%re, %k19, %ke, %c9, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
    %k10 = arith.constant 10 : i64
    %a10 = func.call @t_expect_eq(%a9, %f3#0, %cm1, %k10) : (i64, i64, i64, i64) -> i64
    return %a10 : i64
  }

  // One request through vnsm_call: the response length (resp: 12 KiB).
  func.func private @nsm_req(%req: !llvm.ptr, %rl: i64, %resp: !llvm.ptr) -> i64 {
    %cap = arith.constant 12288 : i64
    %n = func.call @vnsm_call(%req, %rl, %resp, %cap) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %n : i64
  }

  // Shell line status 0 and output starting with `prefix` of plen bytes,
  // total length `len`.
  func.func private @shell_line(%acc: i64, %line: !llvm.ptr, %prefix: !llvm.ptr, %plen: i64, %len: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %cap = arith.constant 512 : i64
    %buf = llvm.call @alloc_zeroed(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a = func.call @t_expect_eq(%acc, %r#0, %c0, %code) : (i64, i64, i64, i64) -> i64
    %b = func.call @t_expect_eq(%a, %r#1, %len, %code) : (i64, i64, i64, i64) -> i64
    %eq = func.call @t_memeq(%buf, %prefix, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c = func.call @t_expect(%b, %eq, %code) : (i64, i1, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %c : i64
  }

  func.func @test_nsm_attest_extend() -> i64 attributes {test.cases = "devices"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c16 = arith.constant 16 : i64
    %c48 = arith.constant 48 : i64
    %c53 = arith.constant 53 : i64
    %c64 = arith.constant 64 : i64
    %c12288 = arith.constant 12288 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %gq = llvm.mlir.addressof @vnsm_q : !llvm.ptr
    %q = llvm.load %gq atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %bound = llvm.icmp "ne" %q, %null : !llvm.ptr
    %r = scf.if %bound -> (i64) {
      %req = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %resp = llvm.call @alloc_zeroed(%c12288) : (i64) -> !llvm.ptr
      %kdata = llvm.mlir.addressof @vnsm_k_data : !llvm.ptr
      // Attestation with a nonce: a COSE_Sign1 document.
      %nonce = llvm.mlir.addressof @vnsm_nonce : !llvm.ptr
      %l1 = func.call @vnsm_attestation(%req, %c64, %null, %c0, %nonce, %c2, %null, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %n1 = func.call @nsm_req(%req, %l1, %resp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ka = llvm.mlir.addressof @vnsm_k_attest : !llvm.ptr
      %kdoc = llvm.mlir.addressof @vnsm_k_document : !llvm.ptr
      %k8 = arith.constant 8 : i64
      %f1:3 = func.call @field(%resp, %n1, %ka, %c11, %kdoc, %k8) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %a1 = func.call @t_expect_eq(%c0, %f1#0, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %ok1 = arith.cmpi eq, %a1, %c0 : i64
      %first = scf.if %ok1 -> (i64) {
        %b8 = llvm.load %f1#1 : !llvm.ptr -> i8
        %b = arith.extui %b8 : i8 to i64
        scf.yield %b : i64
      } else {
        scf.yield %c0 : i64
      }
      %arr4 = arith.constant 132 : i64
      %tag18 = arith.constant 210 : i64
      %isarr = arith.cmpi eq, %first, %arr4 : i64
      %istag = arith.cmpi eq, %first, %tag18 : i64
      %cose = arith.ori %isarr, %istag : i1
      %a2 = func.call @t_expect(%a1, %cose, %c2) : (i64, i1, i64) -> i64
      // PCR 16 before, ExtendPCR by "ring0", and DescribePCR after.
      %l3 = func.call @vnsm_describe_pcr(%req, %c64, %c16) : (!llvm.ptr, i64, i64) -> i64
      %n3 = func.call @nsm_req(%req, %l3, %resp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %kd = llvm.mlir.addressof @vnsm_k_dpcr : !llvm.ptr
      %f3:3 = func.call @field(%resp, %n3, %kd, %c11, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %c3 = arith.constant 3 : i64
      %a3 = func.call @t_expect_eq(%a2, %f3#2, %c48, %c3) : (i64, i64, i64, i64) -> i64
      // old || "ring0", then its SHA-384.
      %cat = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      %ok3 = arith.cmpi eq, %a3, %c0 : i64
      scf.if %ok3 {
        %m1 = llvm.call @memcpy(%cat, %f3#1, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %ring0 = llvm.mlir.addressof @vnsm_ring0 : !llvm.ptr
      %tail = llvm.getelementptr %cat[%c48] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m2 = llvm.call @memcpy(%tail, %ring0, %c5) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %want = llvm.call @alloc_zeroed(%c48) : (i64) -> !llvm.ptr
      func.call @sha384_digest(%want, %cat, %c53) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      %l4 = func.call @vnsm_extend_pcr(%req, %c64, %c16, %ring0, %c5) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %n4 = func.call @nsm_req(%req, %l4, %resp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ke = llvm.mlir.addressof @vnsm_k_extend : !llvm.ptr
      %f4:3 = func.call @field(%resp, %n4, %ke, %c9, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %a4 = func.call @t_expect_eq(%a3, %f4#2, %c48, %c4) : (i64, i64, i64, i64) -> i64
      %ok4 = arith.cmpi eq, %a4, %c0 : i64
      %same4 = scf.if %ok4 -> (i1) {
        %e = func.call @t_memeq(%f4#1, %want, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %a5 = func.call @t_expect(%a4, %same4, %c5) : (i64, i1, i64) -> i64
      %l6 = func.call @vnsm_describe_pcr(%req, %c64, %c16) : (!llvm.ptr, i64, i64) -> i64
      %n6 = func.call @nsm_req(%req, %l6, %resp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %f6:3 = func.call @field(%resp, %n6, %kd, %c11, %kdata, %c4) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %c6 = arith.constant 6 : i64
      %a6 = func.call @t_expect_eq(%a5, %f6#2, %c48, %c6) : (i64, i64, i64, i64) -> i64
      %ok6 = arith.cmpi eq, %a6, %c0 : i64
      %same6 = scf.if %ok6 -> (i1) {
        %e = func.call @t_memeq(%f6#1, %want, %c48) : (!llvm.ptr, !llvm.ptr, i64) -> i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %c7 = arith.constant 7 : i64
      %a7 = func.call @t_expect(%a6, %same6, %c7) : (i64, i1, i64) -> i64
      // Shell: "pcr 17 " + 96 hex digits + newline; "attestation document
      // <n> bytes sha256 " + 64 hex digits + newline (n: the length of the
      // document above, whose request had the same size).
      %le = llvm.mlir.addressof @vnsm_l_extend : !llvm.ptr
      %oe = llvm.mlir.addressof @vnsm_o_extend : !llvm.ptr
      %c7b = arith.constant 7 : i64
      %c104 = arith.constant 104 : i64
      %a8 = func.call @shell_line(%a7, %le, %oe, %c7b, %c104, %k8) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %la = llvm.mlir.addressof @vnsm_l_attest : !llvm.ptr
      %oa = llvm.mlir.addressof @vnsm_o_attest : !llvm.ptr
      %c21 = arith.constant 21 : i64
      // 21 + digits(document length) + 14 + 64 + 1
      %c10 = arith.constant 10 : i64
      %c100 = arith.constant 100 : i64
      %dig:2 = scf.while (%v = %f1#2, %d = %c1) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi uge, %v, %c10 : i64
        scf.condition(%more) %v, %d : i64, i64
      } do {
      ^bb0(%v: i64, %d: i64):
        %v2 = arith.divui %v, %c10 : i64
        %d2 = arith.addi %d, %c1 : i64
        scf.yield %v2, %d2 : i64, i64
      }
      %alen = arith.addi %c100, %dig#1 : i64
      %a9 = func.call @shell_line(%a8, %la, %oa, %c21, %alen, %c9) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      llvm.call @free(%want) : (!llvm.ptr) -> ()
      llvm.call @free(%cat) : (!llvm.ptr) -> ()
      llvm.call @free(%req) : (!llvm.ptr) -> ()
      llvm.call @free(%resp) : (!llvm.ptr) -> ()
      scf.yield %a9 : i64
    } else {
      %why = llvm.mlir.addressof @vnsm_nodev : !llvm.ptr
      %s = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    return %r : i64
  }

  // A text key is compared with its whole CBOR length: the key head above
  // says 261 bytes, so it is not "Error" and the response does not parse
  // (before the fix only the low byte, 5, was compared and the error code
  // INTERNAL_ERROR was returned from the misparsed rest).
  func.func @test_nsm_long_key() -> i64 attributes {test.cases = "base", test.pure} {
    %c1 = arith.constant 1 : i64
    %c23 = arith.constant 23 : i64
    %cm1 = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %buf = llvm.mlir.addressof @vnsm_resp_longkey : !llvm.ptr
    %code = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %code : i64, !llvm.ptr
    %r = func.call @vnsm_parse_error(%buf, %c23, %code) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a = func.call @t_expect_eq(%c0, %r, %cm1, %c1) : (i64, i64, i64, i64) -> i64
    return %a : i64
  }
}
