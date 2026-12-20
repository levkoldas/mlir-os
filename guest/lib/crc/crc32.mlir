// CRC-32/IEEE 802.3 (reflected polynomial 0xEDB88320, init and final XOR
// 0xFFFFFFFF; check value of "123456789" is 0xCBF43926) by PCLMULQDQ
// folding (crc32_pclmul, below) with slicing-by-8 (Kounavis & Berry, ISCC
// 2005) over the r0-gen tables @CRC32_IEEE_T for the last < 16 bytes, short
// inputs and CPUs without PCLMULQDQ, and the parallel CRC both CRC-32
// variants share.
//
//   crc32(seed, data, len) -> crc    zlib convention: seed 0 starts a CRC,
//                                    passing a previous result continues it;
//                                    parallel above the cutoff (below)
//   crc32_seq(seed, data, len) -> crc
//                                    the same on the calling CPU (algo.crc
//                                    in a continuation; each chunk of crc32)
//   crc32_slice8(tables, crc, data, len) -> crc
//                                    raw register update (no inversion) over
//                                    any reflected 8 x 256 slicing table set;
//                                    shared with the CRC-32C fallback
//   crc_combine(x2n, rpoly, crc1, crc2, len2) -> crc
//                                    CRC(A || B) from crc1 = CRC(A), crc2 =
//                                    CRC(B), len2 = |B| (finished CRCs)
//   crc_parallel(kernel, x2n, rpoly, seed, data, len, t) -> crc
//                                    `kernel` (a sequential CRC with crc32's
//                                    signature) over t chunks in parallel
//                                    (1 <= t <= MAX_CPUS)
//   crc_par_chunks(len) -> t         the chunks crc_parallel should use
//                                    here and now; t <= 1: the sequential
//                                    kernel pays off better
//
// Sequential: time O(n); from 64 bytes on, four 128-bit folds per 64
// bytes (two carry-less multiplications each), else one 64-bit load and 8
// table lookups per 8 bytes; space O(1) beyond the 8 KiB table.  Measured
// by test_codec_seq_bench (cache-resident 256 KiB passes, one CPU of a
// loaded host, xxh64 8.3 / 7.9 GB/s as the control): slicing-by-8 1.0
// GB/s, folding 16.9 GB/s.
//
// Parallel (CRC combination, zlib crc32_combine_gen / x2nmodp by M. Adler;
// the GF(2) form of the chunked CRC that Intel's and Linux's multi-stream
// folding use): CRC is linear over GF(2), so CRC(A || B) = x^(8|B|) *
// CRC(A) + CRC(B) mod P for finished CRCs.  crc_parallel splits the buffer
// into t chunks of equal 64-byte
// multiples, checksums them as one work.parallel_for (one stealable unit
// per chunk), then folds the seed and the chunk CRCs left to right, each
// step one x^(8 len) built from the r0-gen table x^(2^k) mod P
// (@CRC32_IEEE_X2N / @CRC32C_X2N) in O(log len) 32-step carry-less
// multiplications.  Work O(n + T log n), span O(n / T + T log n).
// crc32 / crc32c take that path with t = crc_par_chunks(len) = min(w,
// len / CRC_PAR_CHUNK) chunks from CRC_PAR_MIN = 1 MiB on, only where the
// caller may block (sched_may_block: a task, interrupts and preemption
// enabled) and with a parallel width w = sched_parallel_width() of at
// least 2 at call time (sched/width.mlir: the calling CPU plus the CPUs
// idle or searching for work, 1 while the host steals at least 20 % of the
// vCPUs' time); below, or anywhere else, the sequential kernel runs.
// Measured by test_crc_par_bench (guest/test/lib/crc/crc_par_test.mlir;
// CRC-32C with SSE4.2, best of 5, crc_parallel forced to 4 chunks) with
// 4 vCPUs pinned to host E-cores 16-19 running SCHED_RR (no steal; the
// host's 20 CPUs were never idle, so this is the quiet-host stand-in),
// 3 runs: sequential 3.5 GB/s; parallel 0.88x-0.92x at 128 KiB,
// 0.94x-0.95x at 256 KiB, 0.97x-1.04x at 512 KiB, 1.64x-1.98x from 1 MiB
// to 8 MiB whenever the other CPUs took their chunks (they did not, about
// 1.0x, in 1 of 3 runs at 1 MiB and 8 MiB and in all 3 at 4 MiB).  The
// 1 MiB cutoff is the first measured size with a gain.
module {
  llvm.mlir.global external constant @CRC32_IEEE_T() {addr_space = 0 : i32} : !llvm.array<2048 x i32>
  llvm.mlir.global external constant @CRC32_IEEE_X2N() {addr_space = 0 : i32} : !llvm.array<32 x i32>
  func.func private @sched_may_block() -> i1
  func.func private @sched_parallel_width() -> i64
  func.func private @cpu_features() -> i64

  func.func @crc32_slice8(%t: !llvm.ptr, %crc: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %b8 = arith.constant 8 : i32
    %m = arith.constant 255 : i64
    %m32 = arith.constant 255 : i32
    %z32 = arith.constant 0 : i32
    %nblk = arith.shrui %n, %c3 : i64
    %mid = scf.for %i = %c0 to %nblk step %c1 iter_args(%c = %crc) -> (i32) : i64 {
      %off = arith.shli %i, %c3 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %v = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> i64
      %cz = arith.extui %c : i32 to i64
      %x = arith.xori %v, %cz : i64
      // Byte j of %x indexes table 7 - j.
      %r = scf.for %j = %c0 to %c8 step %c1 iter_args(%acc = %z32) -> (i32) : i64 {
        %sh = arith.shli %j, %c3 : i64
        %xs = arith.shrui %x, %sh : i64
        %byte = arith.andi %xs, %m : i64
        %k = arith.subi %c7, %j : i64
        %kb = arith.shli %k, %c8 : i64
        %idx = arith.addi %kb, %byte : i64
        %tp = llvm.getelementptr %t[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %tv = llvm.load %tp : !llvm.ptr -> i32
        %a2 = arith.xori %acc, %tv : i32
        scf.yield %a2 : i32
      }
      scf.yield %r : i32
    }
    %done = arith.shli %nblk, %c3 : i64
    %res = scf.for %i = %done to %n step %c1 iter_args(%c = %mid) -> (i32) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %bz = arith.extui %b : i8 to i32
      %x = arith.xori %c, %bz : i32
      %lo = arith.andi %x, %m32 : i32
      %lo64 = arith.extui %lo : i32 to i64
      %tp = llvm.getelementptr %t[%lo64] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %tv = llvm.load %tp : !llvm.ptr -> i32
      %sh = arith.shrui %c, %b8 : i32
      %nc = arith.xori %tv, %sh : i32
      scf.yield %nc : i32
    }
    return %res : i32
  }

  // The carry-less product of the low 64-bit halves of a and b.
  func.func private @clmul64(%a: i128, %b: i128) -> i128 attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %imm = arith.constant 0 : i8
    %av = llvm.bitcast %a : i128 to vector<2xi64>
    %bv = llvm.bitcast %b : i128 to vector<2xi64>
    %pv = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%av, %bv, %imm) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %p = llvm.bitcast %pv : vector<2xi64> to i128
    return %p : i128
  }

  // x folded over 128 bits with (klo, khi): clmul(x.lo, klo) ^ clmul(x.hi, khi).
  func.func private @crc32_fold16(%x: vector<2xi64>, %k: vector<2xi64>) -> vector<2xi64> attributes {llvm.target_features = #llvm.target_features<["+pclmul"]>} {
    %i00 = arith.constant 0 : i8
    %i11 = arith.constant 17 : i8
    %a = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%x, %k, %i00) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %b = llvm.call_intrinsic "llvm.x86.pclmulqdq"(%x, %k, %i11) : (vector<2xi64>, vector<2xi64>, i8) -> vector<2xi64>
    %r = arith.xori %a, %b : vector<2xi64>
    return %r : vector<2xi64>
  }

  // Register update over p[0, n), n >= 64 and a multiple of 16, by
  // PCLMULQDQ folding (Gopal et al., "Fast CRC Computation for Generic
  // Polynomials Using PCLMULQDQ Instruction", Intel 2009; the constants of
  // Linux arch/x86/crypto/crc32-pclmul_asm.S for the reflected 0xEDB88320):
  // four 128-bit accumulators folded over 64 bytes per step with x^(4*128
  // +- 32) mod P, merged and folded over the remaining 16-byte blocks with
  // x^(128 +- 32) mod P, reduced 128 -> 64 -> 32 bits and by Barrett
  // reduction with mu = x^64 / P.
  func.func private @crc32_pclmul(%crc: i32, %p: !llvm.ptr, %n: i64) -> i32 attributes {llvm.target_features = #llvm.target_features<["+pclmul", "+sse4.1"]>} {
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %c64 = arith.constant 64 : i64
    %m64 = arith.constant -64 : i64
    %k12 = arith.constant dense<[5708721108, 7631803798]> : vector<2xi64>   // 0x154442bd4, 0x1c6e41596
    %k34 = arith.constant dense<[6259578832, 3433693342]> : vector<2xi64>   // 0x1751997d0, 0x0ccaa009e
    %k4 = arith.constant 3433693342 : i128
    %k5 = arith.constant 5969371428 : i128      // 0x163cd6124
    %mu = arith.constant 8439010881 : i128      // 0x1F7011641
    %poly = arith.constant 7976584769 : i128    // 0x1DB710641
    %lo32 = arith.constant 4294967295 : i128
    %s32 = arith.constant 32 : i128
    %s64 = arith.constant 64 : i128
    %p1 = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i8
    %p2 = llvm.getelementptr %p[32] : (!llvm.ptr) -> !llvm.ptr, i8
    %p3 = llvm.getelementptr %p[48] : (!llvm.ptr) -> !llvm.ptr, i8
    %x0a = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %x1 = llvm.load %p1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %x2 = llvm.load %p2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %x3 = llvm.load %p3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
    %cw = arith.extui %crc : i32 to i128
    %cv = llvm.bitcast %cw : i128 to vector<2xi64>
    %x0 = arith.xori %x0a, %cv : vector<2xi64>
    %n64 = arith.andi %n, %m64 : i64
    %f:4 = scf.for %i = %c64 to %n64 step %c64 iter_args(%a = %x0, %b = %x1, %c = %x2, %d = %x3)
        -> (vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>) : i64 {
      %q0 = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %q1 = llvm.getelementptr %q0[16] : (!llvm.ptr) -> !llvm.ptr, i8
      %q2 = llvm.getelementptr %q0[32] : (!llvm.ptr) -> !llvm.ptr, i8
      %q3 = llvm.getelementptr %q0[48] : (!llvm.ptr) -> !llvm.ptr, i8
      %y0 = llvm.load %q0 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %y1 = llvm.load %q1 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %y2 = llvm.load %q2 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %y3 = llvm.load %q3 {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %fa = func.call @crc32_fold16(%a, %k12) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %fb = func.call @crc32_fold16(%b, %k12) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %fc = func.call @crc32_fold16(%c, %k12) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %fd = func.call @crc32_fold16(%d, %k12) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %a1 = arith.xori %fa, %y0 : vector<2xi64>
      %b1 = arith.xori %fb, %y1 : vector<2xi64>
      %c1 = arith.xori %fc, %y2 : vector<2xi64>
      %d1 = arith.xori %fd, %y3 : vector<2xi64>
      scf.yield %a1, %b1, %c1, %d1 : vector<2xi64>, vector<2xi64>, vector<2xi64>, vector<2xi64>
    }
    %g0 = func.call @crc32_fold16(%f#0, %k34) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %h0 = arith.xori %g0, %f#1 : vector<2xi64>
    %g1 = func.call @crc32_fold16(%h0, %k34) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %h1 = arith.xori %g1, %f#2 : vector<2xi64>
    %g2 = func.call @crc32_fold16(%h1, %k34) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
    %h2 = arith.xori %g2, %f#3 : vector<2xi64>
    %acc = scf.for %i = %n64 to %n step %c16 iter_args(%a = %h2) -> (vector<2xi64>) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %y = llvm.load %q {alignment = 1 : i64} : !llvm.ptr -> vector<2xi64>
      %fa = func.call @crc32_fold16(%a, %k34) : (vector<2xi64>, vector<2xi64>) -> vector<2xi64>
      %a1 = arith.xori %fa, %y : vector<2xi64>
      scf.yield %a1 : vector<2xi64>
    }
    // 128 -> 64 bits: lo * x^(128-32) + hi; 96 -> 64: lo32 * x^(64-32) + rest.
    %w = llvm.bitcast %acc : vector<2xi64> to i128
    %hi = arith.shrui %w, %s64 : i128
    %t1 = func.call @clmul64(%w, %k4) : (i128, i128) -> i128
    %v1 = arith.xori %t1, %hi : i128
    %v1lo = arith.andi %v1, %lo32 : i128
    %v1hi = arith.shrui %v1, %s32 : i128
    %t2 = func.call @clmul64(%v1lo, %k5) : (i128, i128) -> i128
    %v2 = arith.xori %t2, %v1hi : i128
    // Barrett: q = floor(lo32 * mu / x^32), r = v2 + q * P, the CRC in bits 32..63.
    %v2lo = arith.andi %v2, %lo32 : i128
    %t3 = func.call @clmul64(%v2lo, %mu) : (i128, i128) -> i128
    %t3lo = arith.andi %t3, %lo32 : i128
    %t4 = func.call @clmul64(%t3lo, %poly) : (i128, i128) -> i128
    %v3 = arith.xori %t4, %v2 : i128
    %v3s = arith.shrui %v3, %s32 : i128
    %r = arith.trunci %v3s : i128 to i32
    return %r : i32
  }

  func.func private @crc32_use_pclmul() -> i1 {
    %bit = layout.constant @CPUF_PCLMUL
    %f = func.call @cpu_features() : () -> i64
    %m = arith.andi %f, %bit : i64
    %c0 = arith.constant 0 : i64
    %hw = arith.cmpi ne, %m, %c0 : i64
    return %hw : i1
  }

  func.func @crc32_seq(%seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %ones = arith.constant -1 : i32
    %c64 = arith.constant 64 : i64
    %m16 = arith.constant -16 : i64
    %t = llvm.mlir.addressof @CRC32_IEEE_T : !llvm.ptr
    %c = arith.xori %seed, %ones : i32
    %long = arith.cmpi uge, %n, %c64 : i64
    %hw = scf.if %long -> (i1) {
      %h = func.call @crc32_use_pclmul() : () -> i1
      scf.yield %h : i1
    } else {
      scf.yield %long : i1
    }
    %f:2 = scf.if %hw -> (i32, i64) {
      %n16 = arith.andi %n, %m16 : i64
      %v = func.call @crc32_pclmul(%c, %p, %n16) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v, %n16 : i32, i64
    } else {
      %z = arith.constant 0 : i64
      scf.yield %c, %z : i32, i64
    }
    %q = llvm.getelementptr %p[%f#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %rest = arith.subi %n, %f#1 : i64
    %r = func.call @crc32_slice8(%t, %f#0, %q, %rest) : (!llvm.ptr, i32, !llvm.ptr, i64) -> i32
    %fin = arith.xori %r, %ones : i32
    return %fin : i32
  }

  func.func @crc32(%seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %t = func.call @crc_par_chunks(%n) : (i64) -> i64
    %c1 = arith.constant 1 : i64
    %par = arith.cmpi ugt, %t, %c1 : i64
    %r = scf.if %par -> (i32) {
      %k = work.fn_addr @crc32_seq
      %x2n = llvm.mlir.addressof @CRC32_IEEE_X2N : !llvm.ptr
      %poly = arith.constant -306674912 : i32 // 0xEDB88320
      %v = func.call @crc_parallel(%k, %x2n, %poly, %seed, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32
      scf.yield %v : i32
    } else {
      %v = func.call @crc32_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    }
    return %r : i32
  }

  // a * b mod P over GF(2), reflected (bit 31 = x^0): zlib multmodp, all
  // 32 steps (no early exit, so no data-dependent branch).
  func.func private @crc_mulmod(%rpoly: i32, %a: i32, %b: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c31 = arith.constant 31 : i32
    %i0 = arith.constant 0 : i64
    %i1 = arith.constant 1 : i64
    %i32 = arith.constant 32 : i64
    %r:2 = scf.for %i = %i0 to %i32 step %i1 iter_args(%p = %c0, %bb = %b) -> (i32, i32) : i64 {
      %it = arith.trunci %i : i64 to i32
      %sh = arith.subi %c31, %it : i32
      %bit0 = arith.shrui %a, %sh : i32
      %bit = arith.andi %bit0, %c1 : i32
      %set = arith.cmpi ne, %bit, %c0 : i32
      %px = arith.xori %p, %bb : i32
      %pn = arith.select %set, %px, %p : i32
      %lsb0 = arith.andi %bb, %c1 : i32
      %lsb = arith.cmpi ne, %lsb0, %c0 : i32
      %half = arith.shrui %bb, %c1 : i32
      %red = arith.xori %half, %rpoly : i32
      %bn = arith.select %lsb, %red, %half : i32
      scf.yield %pn, %bn : i32, i32
    }
    return %r#0 : i32
  }

  func.func @crc_combine(%x2n: !llvm.ptr, %rpoly: i32, %crc1: i32, %crc2: i32, %len2: i64) -> i32 {
    // x^(8 len2) mod P: the product of x^(2^k) over the set bits k of
    // 8 len2 (zlib x2nmodp(len2, 3)), then times crc1.
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c31 = arith.constant 31 : i64
    %one = arith.constant -2147483648 : i32 // x^0
    %r:3 = scf.while (%n = %len2, %k = %c3, %p = %one) : (i64, i64, i32) -> (i64, i64, i32) {
      %more = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%more) %n, %k, %p : i64, i64, i32
    } do {
    ^bb0(%n: i64, %k: i64, %p: i32):
      %lo = arith.andi %n, %c1 : i64
      %odd = arith.cmpi ne, %lo, %c0 : i64
      %pm = scf.if %odd -> (i32) {
        %ki = arith.andi %k, %c31 : i64
        %ep = llvm.getelementptr %x2n[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %e = llvm.load %ep : !llvm.ptr -> i32
        %m = func.call @crc_mulmod(%rpoly, %e, %p) : (i32, i32, i32) -> i32
        scf.yield %m : i32
      } else {
        scf.yield %p : i32
      }
      %nn = arith.shrui %n, %c1 : i64
      %kn = arith.addi %k, %c1 : i64
      scf.yield %nn, %kn, %pm : i64, i64, i32
    }
    %x = func.call @crc_mulmod(%rpoly, %r#2, %crc1) : (i32, i32, i32) -> i32
    %f = arith.xori %x, %crc2 : i32
    return %f : i32
  }

  func.func @crc_par_chunks(%n: i64) -> i64 {
    %min = arith.constant 1048576 : i64 // CRC_PAR_MIN, 1 MiB
    %chunkmin = arith.constant 131072 : i64 // CRC_PAR_CHUNK, 128 KiB
    %c1 = arith.constant 1 : i64
    %big = arith.cmpi uge, %n, %min : i64
    %r = scf.if %big -> (i64) {
      %may = func.call @sched_may_block() : () -> i1
      %t = scf.if %may -> (i64) {
        %w = func.call @sched_parallel_width() : () -> i64
        %byn = arith.divui %n, %chunkmin : i64
        %maxc = layout.constant @MAX_CPUS
        %t0 = arith.minui %w, %byn : i64
        %t1 = arith.minui %t0, %maxc : i64
        scf.yield %t1 : i64
      } else {
        scf.yield %c1 : i64
      }
      scf.yield %t : i64
    } else {
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  func.func @crc_parallel(%kernel: !llvm.ptr, %x2n: !llvm.ptr, %rpoly: i32, %seed: i32, %p: !llvm.ptr, %n: i64, %t0: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %z32 = arith.constant 0 : i32
    %maxc = layout.constant @MAX_CPUS
    %t1 = arith.minui %t0, %maxc : i64
    %t = arith.maxui %t1, %c1 : i64
    %tm1 = arith.subi %t, %c1 : i64
    %nt = arith.addi %n, %tm1 : i64
    %per = arith.divui %nt, %t : i64
    %per63 = arith.addi %per, %c63 : i64
    %chunk = arith.andi %per63, %m64 : i64
    %crcs = llvm.alloca %maxc x i32 : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %t grain %c1 {
    ^bb0(%i: i64):
      %off = arith.muli %i, %chunk : i64
      %inr = arith.cmpi ult, %off, %n : i64
      %rem0 = arith.subi %n, %off : i64
      %rem = arith.select %inr, %rem0, %c0 : i64
      %len = arith.minui %chunk, %rem : i64
      %offc = arith.select %inr, %off, %c0 : i64
      %q = llvm.getelementptr %p[%offc] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.call %kernel(%z32, %q, %len) : !llvm.ptr, (i32, !llvm.ptr, i64) -> i32
      %slot = llvm.getelementptr %crcs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      llvm.store %c, %slot : i32, !llvm.ptr
      work.parallel_yield
    }
    %r = scf.for %i = %c0 to %t step %c1 iter_args(%acc = %seed) -> (i32) : i64 {
      %off = arith.muli %i, %chunk : i64
      %inr = arith.cmpi ult, %off, %n : i64
      %rem0 = arith.subi %n, %off : i64
      %rem = arith.select %inr, %rem0, %c0 : i64
      %len = arith.minui %chunk, %rem : i64
      %slot = llvm.getelementptr %crcs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %c = llvm.load %slot : !llvm.ptr -> i32
      %nacc = func.call @crc_combine(%x2n, %rpoly, %acc, %c, %len) : (!llvm.ptr, i32, i32, i32, i64) -> i32
      scf.yield %nacc : i32
    }
    return %r : i32
  }
}
