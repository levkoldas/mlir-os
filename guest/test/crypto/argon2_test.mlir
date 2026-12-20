// BLAKE2b (crypto/blake2b.mlir) and Argon2id (crypto/argon2.mlir) tests.
//
// test_blake2b_vectors: RFC 7693 Appendix A (BLAKE2b-512 of "abc"), the
// BLAKE2b-512 of the empty string, and a 32-byte digest of 300 bytes
// (i mod 256) fed as 1 + 127 + 172 bytes and in one call (Python hashlib
// blake2b).  Failure code = the check.
//
// test_argon2id_rfc9106: the Argon2id test vector of RFC 9106 §5.3 (m = 32
// KiB, t = 3, p = 4, 32-byte password 01.., 16-byte salt 02.., secret
// 03 x 8, associated data 04 x 12) with the production cutoff, forced
// serial and forced parallel; a 100-byte tag (the chained H' path) for m =
// 64, t = 1, p = 2 (argon2-cffi 23.1, libargon2 20190702); and the -EINVAL
// cases.  Failure code = the check.
//
// test_argon2id_par_det: the parallel lane fill gives the serial fill's
// tag, both equal to argon2-cffi's, for m = 4100 KiB, t = 2, p = 3 (m' =
// 4092: lanes straddle the 2 MiB chunks, segments of 341 blocks use three
// address blocks) and m = 8192, t = 2, p = 4.  Password "correct horse
// battery staple", salt 00..0f, no secret or associated data.
//
// test_argon2id_bench: wall time (best of 3) of the serial and the
// parallel fill for t = 3, p = 4 and m = 32 KiB .. 64 MiB (the store's
// parameters, store/crypt.mlir; tag checked against argon2-cffi), printed
// as "bench: argon2id m <KiB> t 3 p 4 seg <blocks> serial <ns> parallel
// <ns> ns", from which @ARGON2_PAR_MIN is chosen; and the fork/join
// latency a slice pays on this machine: 16 rounds of the caller spawning 3
// workers into a group (as argon2id does per slice) and each worker and
// the caller spinning 1 ms; printed as "bench: argon2id forkjoin start
// min <ns> median <ns> max <ns>", the time from the spawn until the last
// worker started (vCPU wake-up and steal time under host load).
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @blake2b_init(!llvm.ptr, i64)
  func.func private @blake2b_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake2b_final(!llvm.ptr, !llvm.ptr)
  func.func private @blake2b(!llvm.ptr, i64, !llvm.ptr, i64)
  func.func private @argon2id(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: argon2id m \00")
  llvm.mlir.global internal constant @m_t(" KiB t 3 p 4 seg \00")
  llvm.mlir.global internal constant @m_ser(" serial \00")
  llvm.mlir.global internal constant @m_par(" parallel \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  llvm.mlir.global internal constant @m_fj("bench: argon2id forkjoin start min \00")
  llvm.mlir.global internal constant @m_med(" median \00")
  llvm.mlir.global internal constant @m_max(" max \00")
  llvm.mlir.global internal constant @b2_abc("abc") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b2_abc_md("\BA\80\A5\3F\98\1C\4D\0D\6A\27\97\B6\9F\12\F6\E9\4C\21\2F\14\68\5A\C4\B7\4B\12\BB\6F\DB\FF\A2\D1\7D\87\C5\39\2A\AB\79\2D\C2\52\D5\DE\45\33\CC\95\18\D3\8A\A8\DB\F1\92\5A\B9\23\86\ED\D4\00\99\23") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b2_empty_md("\78\6A\02\F7\42\01\59\03\C6\C6\FD\85\25\52\D2\72\91\2F\47\40\E1\58\47\61\8A\86\E2\17\F7\1F\54\19\D2\5E\10\31\AF\EE\58\53\13\89\64\44\93\4E\B0\4B\90\3A\68\5B\14\48\B7\55\D5\6F\70\1A\FE\9B\E2\CE") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @b2_300_md("\3A\48\6E\3F\E3\EE\41\48\53\00\02\69\AC\02\00\30\AE\EF\74\8C\B0\5C\D6\2B\A8\59\39\EC\29\8E\F2\5C") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_p("\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01\01") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_s("\02\02\02\02\02\02\02\02\02\02\02\02\02\02\02\02") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_k("\03\03\03\03\03\03\03\03") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_x("\04\04\04\04\04\04\04\04\04\04\04\04") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_tag("\0D\64\0D\F5\8D\78\76\6C\08\C0\37\A3\4A\8B\53\C9\D0\1E\F0\45\2D\75\B6\5E\B5\25\20\E9\6B\01\E6\59") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_t100("\66\16\40\01\BB\B3\C3\39\E3\3D\40\B0\31\AE\A1\FD\47\FF\0E\0C\F0\13\CE\C3\4F\AA\1F\FA\77\34\C6\A6\85\43\0A\6F\DC\2E\50\12\12\59\FC\20\AA\6E\2C\97\60\80\22\D0\05\4C\DD\23\C2\A6\CC\38\9D\1E\E8\2D\BB\F8\5C\60\73\2F\AC\C6\6F\F0\B0\78\63\D5\15\ED\3D\E1\41\FD\36\C2\EC\ED\9A\31\34\2A\70\60\79\96\3D\36\DF\74") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_pw("\63\6F\72\72\65\63\74\20\68\6F\72\73\65\20\62\61\74\74\65\72\79\20\73\74\61\70\6C\65") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_salt("\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_k4100("\66\FC\E2\3E\06\E1\E1\8B\C2\70\EC\D8\08\ED\8A\13\BC\3F\AB\03\1C\58\B4\D8\38\34\DC\29\DB\C6\AC\C9") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_k8192("\29\EA\D5\D5\51\BC\98\83\90\6F\34\91\1B\6C\72\2E\68\81\6C\55\51\EF\7D\08\D0\0C\D3\59\25\41\9D\79") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @a2_k65536("\85\3B\27\2A\44\DB\14\21\C0\29\62\66\9A\55\EB\09\94\F3\CA\B3\85\ED\1C\4C\79\25\3E\EE\19\BA\B4\9E") {addr_space = 0 : i32}

  func.func @test_blake2b_vectors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c172 = arith.constant 172 : i64
    %c255 = arith.constant 255 : i64
    %c300 = arith.constant 300 : i64
    %out = llvm.alloca %c64 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %abc = llvm.mlir.addressof @b2_abc : !llvm.ptr
    func.call @blake2b(%out, %c64, %abc, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %w1 = llvm.mlir.addressof @b2_abc_md : !llvm.ptr
    %e1 = func.call @t_memeq(%out, %w1, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    func.call @blake2b(%out, %c64, %abc, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %w2 = llvm.mlir.addressof @b2_empty_md : !llvm.ptr
    %e2 = func.call @t_memeq(%out, %w2, %c64) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a2 = func.call @t_expect(%a1, %e2, %c2) : (i64, i1, i64) -> i64
    %msg = llvm.alloca %c300 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c300 step %c1 : i64 {
      %v = arith.andi %i, %c255 : i64
      %v8 = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %msg[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %v8, %p : i8, !llvm.ptr
    }
    %csz = layout.size @blake2b_ctx
    %ctx = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @blake2b_init(%ctx, %c32) : (!llvm.ptr, i64) -> ()
    func.call @blake2b_update(%ctx, %msg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %m1 = llvm.getelementptr %msg[1] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @blake2b_update(%ctx, %m1, %c127) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %m128 = llvm.getelementptr %msg[128] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @blake2b_update(%ctx, %m128, %c172) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    func.call @blake2b_final(%ctx, %out) : (!llvm.ptr, !llvm.ptr) -> ()
    %w3 = llvm.mlir.addressof @b2_300_md : !llvm.ptr
    %e3 = func.call @t_memeq(%out, %w3, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    func.call @blake2b(%out, %c32, %msg, %c300) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %e4 = func.call @t_memeq(%out, %w3, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %a4 = func.call @t_expect(%a3, %e4, %c4) : (i64, i1, i64) -> i64
    return %a4 : i64
  }

  // The RFC 9106 §5.3 inputs with tag length T, m, t, p and par_min.
  func.func private @rfc(%out: !llvm.ptr, %T: i64, %m: i64, %t: i64, %p: i64, %pm: i64) -> i64 {
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %pw = llvm.mlir.addressof @a2_p : !llvm.ptr
    %s = llvm.mlir.addressof @a2_s : !llvm.ptr
    %k = llvm.mlir.addressof @a2_k : !llvm.ptr
    %x = llvm.mlir.addressof @a2_x : !llvm.ptr
    %r = func.call @argon2id(%out, %T, %pw, %c32, %s, %c16, %k, %c8, %x, %c12, %m, %t, %p, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // "correct horse battery staple", salt 00..0f, 32-byte tag.
  func.func private @horse(%out: !llvm.ptr, %m: i64, %t: i64, %p: i64, %pm: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pw = llvm.mlir.addressof @a2_pw : !llvm.ptr
    %s = llvm.mlir.addressof @a2_salt : !llvm.ptr
    %r = func.call @argon2id(%out, %c32, %pw, %c28, %s, %c16, %null, %c0, %null, %c0, %m, %t, %p, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    return %r : i64
  }

  // 1-3 RFC tag (production cutoff, serial, parallel); 4 100-byte tag;
  // 5-9 -EINVAL for T = 3, p = 0, m < 8p, t = 0, salt of 7 bytes.
  func.func @test_argon2id_rfc9106() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %never = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %out = llvm.alloca %c100 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %want = llvm.mlir.addressof @a2_tag : !llvm.ptr
    %pm = layout.constant @ARGON2_PAR_MIN
    %acc = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %is0 = arith.cmpi eq, %k, %c0 : i64
      %is1 = arith.cmpi eq, %k, %c1 : i64
      %pm1 = arith.select %is1, %never, %c0 : i64
      %pmk = arith.select %is0, %pm, %pm1 : i64
      %r = func.call @rfc(%out, %c32, %c32, %c3, %c4, %pmk) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %eq = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %rok = arith.cmpi eq, %r, %c0 : i64
      %ok = arith.andi %rok, %eq : i1
      %code = arith.addi %k, %c1 : i64
      %a2 = func.call @t_expect(%a, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    %pw = llvm.mlir.addressof @a2_pw : !llvm.ptr
    %s = llvm.mlir.addressof @a2_salt : !llvm.ptr
    %c28 = arith.constant 28 : i64
    %t100 = func.call @argon2id(%out, %c100, %pw, %c28, %s, %c16, %null, %c0, %null, %c0, %c64, %c1, %c2, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %w100 = llvm.mlir.addressof @a2_t100 : !llvm.ptr
    %e100 = func.call @t_memeq(%out, %w100, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %t100ok = arith.cmpi eq, %t100, %c0 : i64
    %ok100 = arith.andi %t100ok, %e100 : i1
    %a4 = func.call @t_expect(%acc, %ok100, %c4) : (i64, i1, i64) -> i64
    %v5 = func.call @rfc(%out, %c3, %c32, %c3, %c4, %pm) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c5 = arith.constant 5 : i64
    %a5 = func.call @t_expect_eq(%a4, %v5, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %v6 = func.call @rfc(%out, %c32, %c32, %c3, %c0, %pm) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c6 = arith.constant 6 : i64
    %a6 = func.call @t_expect_eq(%a5, %v6, %einval, %c6) : (i64, i64, i64, i64) -> i64
    %v7 = func.call @rfc(%out, %c32, %c31, %c3, %c4, %pm) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %v7, %einval, %c7) : (i64, i64, i64, i64) -> i64
    %v8 = func.call @rfc(%out, %c32, %c32, %c0, %c4, %pm) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c8 = arith.constant 8 : i64
    %a8 = func.call @t_expect_eq(%a7, %v8, %einval, %c8) : (i64, i64, i64, i64) -> i64
    %v9 = func.call @argon2id(%out, %c32, %pw, %c28, %s, %c7, %null, %c0, %null, %c0, %c64, %c1, %c2, %pm) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> i64
    %c9 = arith.constant 9 : i64
    %a9 = func.call @t_expect_eq(%a8, %v9, %einval, %c9) : (i64, i64, i64, i64) -> i64
    return %a9 : i64
  }

  // Serial and parallel fills of one configuration against the known tag:
  // code base + 1 serial status or tag, base + 2 parallel.
  func.func private @det(%acc: i64, %m: i64, %t: i64, %p: i64, %want: !llvm.ptr, %base: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %never = arith.constant -1 : i64
    %out = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %rs = func.call @horse(%out, %m, %t, %p, %never) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %es = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %rsok = arith.cmpi eq, %rs, %c0 : i64
    %oks = arith.andi %rsok, %es : i1
    %k1 = arith.addi %base, %c1 : i64
    %a1 = func.call @t_expect(%acc, %oks, %k1) : (i64, i1, i64) -> i64
    %rp = func.call @horse(%out, %m, %t, %p, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %ep = func.call @t_memeq(%out, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %rpok = arith.cmpi eq, %rp, %c0 : i64
    %okp = arith.andi %rpok, %ep : i1
    %k2 = arith.addi %base, %c2 : i64
    %a2 = func.call @t_expect(%a1, %okp, %k2) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  func.func @test_argon2id_par_det() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c4100 = arith.constant 4100 : i64
    %c8192 = arith.constant 8192 : i64
    %w1 = llvm.mlir.addressof @a2_k4100 : !llvm.ptr
    %w2 = llvm.mlir.addressof @a2_k8192 : !llvm.ptr
    %a1 = func.call @det(%c0, %c4100, %c2, %c3, %w1, %c0) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %a2 = func.call @det(%a1, %c8192, %c2, %c4, %w2, %c2) : (i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %a2 : i64
  }

  // Best of 3 wall times (ns) of a t = 3, p = 4 hash of m KiB with par_min
  // pm; the tag goes to out.  -1 when a run failed.
  func.func private @best3(%out: !llvm.ptr, %m: i64, %pm: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %neg = arith.constant -1 : i64
    %max = arith.constant 9223372036854775807 : i64
    %b:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%best = %max, %rc = %c0) -> (i64, i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %r = func.call @horse(%out, %m, %c3, %c4, %pm) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %nb = arith.minui %best, %d : i64
      %nr = arith.ori %rc, %r : i64
      scf.yield %nb, %nr : i64, i64
    }
    %bad = arith.cmpi ne, %b#1, %c0 : i64
    %res = arith.select %bad, %neg, %b#0 : i64
    return %res : i64
  }

  // Spins for 1 ms of monotonic time from t0.
  func.func private @spin_ms(%t0: i64) {
    %ms = arith.constant 1000000 : i64
    scf.while : () -> () {
      %t = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t, %t0 : i64
      %more = arith.cmpi slt, %d, %ms : i64
      scf.condition(%more)
    } do {
      scf.yield
    }
    return
  }

  // Fork/join probe worker: records its start time in *slot, spins 1 ms.
  func.func private @fj_worker(%slot: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = llvm.call @monotonic_ns() : () -> i64
    llvm.store %t, %slot : i64, !llvm.ptr
    func.call @spin_ms(%t) : (i64) -> ()
    return %c0 : i64
  }

  // Start latency (ns) of the last of 3 workers of one fork/join round.
  func.func private @fj_round(%slots: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %g = work.group_new
    scf.for %i = %c0 to %c3 step %c1 : i64 {
      %sp = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      work.group_spawn %g, @fj_worker(%sp) io
    }
    func.call @spin_ms(%t0) : (i64) -> ()
    work.group_wait %g
    %last = scf.for %i = %c0 to %c3 step %c1 iter_args(%m = %t0) -> (i64) : i64 {
      %sp = llvm.getelementptr %slots[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %sp : !llvm.ptr -> i64
      %m2 = arith.maxui %m, %v : i64
      scf.yield %m2 : i64
    }
    %d = arith.subi %last, %t0 : i64
    return %d : i64
  }

  // Prints min, median and max of 16 fork/join rounds' start latency.
  func.func private @fj_probe() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %slots = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lat = llvm.alloca %c16 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %d = func.call @fj_round(%slots) : (!llvm.ptr) -> i64
      // Insertion into the sorted prefix lat[0..i).
      %pos = scf.while (%j = %i) : (i64) -> i64 {
        %pos0 = arith.cmpi ugt, %j, %c0 : i64
        %go = scf.if %pos0 -> (i1) {
          %jm = arith.subi %j, %c1 : i64
          %pp = llvm.getelementptr %lat[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pv = llvm.load %pp : !llvm.ptr -> i64
          %gt = arith.cmpi ugt, %pv, %d : i64
          scf.yield %gt : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%go) %j : i64
      } do {
      ^bb0(%j: i64):
        %jm = arith.subi %j, %c1 : i64
        %pp = llvm.getelementptr %lat[%jm] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %pv = llvm.load %pp : !llvm.ptr -> i64
        %dp = llvm.getelementptr %lat[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %pv, %dp : i64, !llvm.ptr
        scf.yield %jm : i64
      }
      %dp = llvm.getelementptr %lat[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %d, %dp : i64, !llvm.ptr
    }
    %mn = llvm.load %lat : !llvm.ptr -> i64
    %mdp = llvm.getelementptr %lat[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %md = llvm.load %mdp : !llvm.ptr -> i64
    %mxp = llvm.getelementptr %lat[%c15] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %mx = llvm.load %mxp : !llvm.ptr -> i64
    %m1 = llvm.mlir.addressof @m_fj : !llvm.ptr
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mn) : (i64) -> ()
    %m2 = llvm.mlir.addressof @m_med : !llvm.ptr
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%md) : (i64) -> ()
    %m3 = llvm.mlir.addressof @m_max : !llvm.ptr
    llvm.call @puts(%m3) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mx) : (i64) -> ()
    %m4 = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%m4) : (!llvm.ptr) -> ()
    return
  }

  // Codes: 10 * size index + 1 a run failed, + 2 serial and parallel tags
  // differ; 100 the store parameters' tag differs from argon2-cffi's.
  func.func @test_argon2id_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %never = arith.constant -1 : i64
    %ts = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %tp = llvm.alloca %c32 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @fj_probe() : () -> ()
    // m = 32 KiB * 4^k: 32 KiB .. 32 MiB, then 64 MiB (k = 6).
    %acc = scf.for %k = %c0 to %c7 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %k2 = arith.muli %k, %c2 : i64
      %sh = arith.shli %c32, %k2 : i64
      %top = arith.cmpi eq, %k, %c6 : i64
      %m64 = arith.constant 65536 : i64
      %m = arith.select %top, %m64, %sh : i64
      %ns = func.call @best3(%ts, %m, %never) : (!llvm.ptr, i64, i64) -> i64
      %np = func.call @best3(%tp, %m, %c0) : (!llvm.ptr, i64, i64) -> i64
      %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
      llvm.call @puts(%mb) : (!llvm.ptr) -> ()
      llvm.call @putu64(%m) : (i64) -> ()
      %mt = llvm.mlir.addressof @m_t : !llvm.ptr
      llvm.call @puts(%mt) : (!llvm.ptr) -> ()
      %seg = arith.divui %m, %c16 : i64
      llvm.call @putu64(%seg) : (i64) -> ()
      %msr = llvm.mlir.addressof @m_ser : !llvm.ptr
      llvm.call @puts(%msr) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ns) : (i64) -> ()
      %mpa = llvm.mlir.addressof @m_par : !llvm.ptr
      llvm.call @puts(%mpa) : (!llvm.ptr) -> ()
      llvm.call @putu64(%np) : (i64) -> ()
      %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
      llvm.call @puts(%mn) : (!llvm.ptr) -> ()
      %f1 = arith.cmpi eq, %ns, %never : i64
      %f2 = arith.cmpi eq, %np, %never : i64
      %fail = arith.ori %f1, %f2 : i1
      %tru = arith.constant true
      %ran = arith.xori %fail, %tru : i1
      %k10 = arith.muli %k, %c10 : i64
      %code1 = arith.addi %k10, %c1 : i64
      %a1 = func.call @t_expect(%a, %ran, %code1) : (i64, i1, i64) -> i64
      %same = func.call @t_memeq(%ts, %tp, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %code2 = arith.addi %k10, %c2 : i64
      %a2 = func.call @t_expect(%a1, %same, %code2) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    }
    %want = llvm.mlir.addressof @a2_k65536 : !llvm.ptr
    %e = func.call @t_memeq(%tp, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %c100 = arith.constant 100 : i64
    %r = func.call @t_expect(%acc, %e, %c100) : (i64, i1, i64) -> i64
    return %r : i64
  }
}
