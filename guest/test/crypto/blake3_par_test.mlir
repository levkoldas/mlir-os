// Tests of BLAKE3's parallel tree (crypto/blake3: a top subtree of
// B3_PAR_MIN chunks or more hashed as a tree of tasks under
// sched_parallel_ok).  The
// reference is the input streamed through blake3_update in 1000-byte
// pieces, which never starts a subtree (no piece holds a chunk boundary
// plus a whole subtree), so it runs the chunk-by-chunk path the official
// vectors check; buffer byte i is mix64(i) & 0xff.
// test_blake3_par: blake3_digest (the fork decision of the moment) and
//   blake3_digest_seq equal the streamed reference over lengths around the
//   cutoff and deep trees (B3_PAR_MIN KiB - 1, B3_PAR_MIN KiB,
//   B3_PAR_MIN KiB + 1, 1 MiB + 777, 3 MiB + 13).  Failure: 1 + 2 * case
//   index (+1 for blake3_digest_seq); 100 on allocation failure.
// test_blake3_par_bench: best-of-5 time of blake3_digest_seq and
//   blake3_digest from 64 KiB to 8 MiB (doubling), printed as
//   "blake3_par n <bytes> seq_us <t> par_us <t> speedup% <100 seq/par>
//   steal <per mille of the vCPUs' wall time over both timings>"; the
//   cutoff B3_PAR_MIN in crypto/blake3 comes from these lines.  Fails only
//   on allocation failure (2).
module {
  func.func private @blake3_init(!llvm.ptr)
  func.func private @blake3_update(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_finalize(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_digest(!llvm.ptr, !llvm.ptr, i64)
  func.func private @blake3_digest_seq(!llvm.ptr, !llvm.ptr, i64)
  func.func private @mix64(i64) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal @b3_sink(0 : i8) {addr_space = 0 : i32} : i8
  llvm.mlir.global internal constant @m_n("blake3_par n \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_seq(" seq_us \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_par(" par_us \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_sp(" speedup% \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_st(" steal \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_nl("\0A\00") {addr_space = 0 : i32}

  // n bytes, byte i = mix64(i) & 0xff; null when out of memory.
  func.func private @buffer(%n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %b = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %b, %null : !llvm.ptr
    scf.if %bad {
    } else {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %h = func.call @mix64(%i) : (i64) -> i64
        %v = arith.trunci %h : i64 to i8
        %p = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %v, %p : i8, !llvm.ptr
      }
    }
    return %b : !llvm.ptr
  }

  // The 32-byte hash of p[0, n) streamed in 1000-byte pieces.
  func.func private @streamed(%out: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %c1000 = arith.constant 1000 : i64
    %c1896 = arith.constant 1896 : i64
    %h = llvm.alloca %c1896 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    func.call @blake3_init(%h) : (!llvm.ptr) -> ()
    scf.for %off = %c0 to %n step %c1000 : i64 {
      %left = arith.subi %n, %off : i64
      %k = arith.minui %left, %c1000 : i64
      %q = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      func.call @blake3_update(%h, %q, %k) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    }
    func.call @blake3_finalize(%h, %out, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @test_blake3_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c100 = arith.constant 100 : i64
    %z = arith.constant 0 : i32
    %min = arith.constant 262144 : i64 // B3_PAR_MIN * 1024
    %top = arith.constant 3145741 : i64 // 3 MiB + 13
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = func.call @buffer(%top) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %c100 : i64
    } else {
      %lens = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
      %l0 = arith.subi %min, %c1 : i64
      %l2 = arith.addi %min, %c1 : i64
      %l3 = arith.constant 1049353 : i64 // 1 MiB + 777
      %vals = llvm.mlir.undef : !llvm.array<5 x i64>
      %v0 = llvm.insertvalue %l0, %vals[0] : !llvm.array<5 x i64>
      %v1 = llvm.insertvalue %min, %v0[1] : !llvm.array<5 x i64>
      %v2 = llvm.insertvalue %l2, %v1[2] : !llvm.array<5 x i64>
      %v3 = llvm.insertvalue %l3, %v2[3] : !llvm.array<5 x i64>
      %v4 = llvm.insertvalue %top, %v3[4] : !llvm.array<5 x i64>
      llvm.store %v4, %lens : !llvm.array<5 x i64>, !llvm.ptr
      %want = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %got = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %seq = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
      %f = scf.for %k = %c0 to %c5 step %c1 iter_args(%fail = %c0) -> (i64) : i64 {
        %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = llvm.load %lp : !llvm.ptr -> i64
        func.call @streamed(%want, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @blake3_digest(%got, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @blake3_digest_seq(%seq, %buf, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %dp = llvm.call @memcmp(%got, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %ds = llvm.call @memcmp(%seq, %want, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> i32
        %okp = arith.cmpi eq, %dp, %z : i32
        %oks = arith.cmpi eq, %ds, %z : i32
        %k2 = arith.muli %k, %c2 : i64
        %ep = arith.addi %k2, %c1 : i64
        %es = arith.addi %k2, %c2 : i64
        %e1 = arith.select %oks, %c0, %es : i64
        %e = arith.select %okp, %e1, %ep : i64
        %first = arith.cmpi eq, %fail, %c0 : i64
        %nf = arith.select %first, %e, %fail : i64
        scf.yield %nf : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %f : i64
    }
    return %r : i64
  }

  // Host steal time of every CPU so far (0 without KVM steal time).
  func.func private @steal_all() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %s = scf.for %cpu = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %v = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
      %v0 = arith.maxsi %v, %c0 : i64
      %a = arith.addi %acc, %v0 : i64
      scf.yield %a : i64
    }
    return %s : i64
  }

  // Best of 5 times (ns) of blake3_digest_seq (%par false) or
  // blake3_digest over p[0, n).
  func.func private @time_b3(%par: i1, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %max = arith.constant 9223372036854775807 : i64
    %out = llvm.alloca %c32 x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %best = scf.for %i = %c0 to %c5 step %c1 iter_args(%b = %max) -> (i64) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      scf.if %par {
        func.call @blake3_digest(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      } else {
        func.call @blake3_digest_seq(%out, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %b, %d : i64
      scf.yield %b1 : i64
    }
    // The digest is stored, so neither call is dead code.
    %v = llvm.load %out : !llvm.ptr -> i8
    %sp = llvm.mlir.addressof @b3_sink : !llvm.ptr
    llvm.store volatile %v, %sp : i8, !llvm.ptr
    return %best : i64
  }

  func.func @test_blake3_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %lo = arith.constant 65536 : i64
    %top = arith.constant 8388608 : i64
    %false = arith.constant false
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = func.call @buffer(%top) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %c2 : i64
    } else {
      %fin = scf.while (%n = %lo) : (i64) -> i64 {
        %go = arith.cmpi ule, %n, %top : i64
        scf.condition(%go) %n : i64
      } do {
      ^bb0(%n: i64):
        %s0 = func.call @steal_all() : () -> i64
        %w0 = llvm.call @monotonic_ns() : () -> i64
        %ts = func.call @time_b3(%false, %buf, %n) : (i1, !llvm.ptr, i64) -> i64
        %tp = func.call @time_b3(%true, %buf, %n) : (i1, !llvm.ptr, i64) -> i64
        %s1 = func.call @steal_all() : () -> i64
        %w1 = llvm.call @monotonic_ns() : () -> i64
        %m0 = llvm.mlir.addressof @m_n : !llvm.ptr
        llvm.call @puts(%m0) : (!llvm.ptr) -> ()
        llvm.call @putu64(%n) : (i64) -> ()
        %m1 = llvm.mlir.addressof @m_seq : !llvm.ptr
        llvm.call @puts(%m1) : (!llvm.ptr) -> ()
        %us = arith.divui %ts, %c1000 : i64
        llvm.call @putu64(%us) : (i64) -> ()
        %m2 = llvm.mlir.addressof @m_par : !llvm.ptr
        llvm.call @puts(%m2) : (!llvm.ptr) -> ()
        %up = arith.divui %tp, %c1000 : i64
        llvm.call @putu64(%up) : (i64) -> ()
        %m3 = llvm.mlir.addressof @m_sp : !llvm.ptr
        llvm.call @puts(%m3) : (!llvm.ptr) -> ()
        %t100 = arith.muli %ts, %c100 : i64
        %tp1 = arith.maxui %tp, %c1 : i64
        %sp = arith.divui %t100, %tp1 : i64
        llvm.call @putu64(%sp) : (i64) -> ()
        %mst = llvm.mlir.addressof @m_st : !llvm.ptr
        llvm.call @puts(%mst) : (!llvm.ptr) -> ()
        %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %ncpu = llvm.load %cg : !llvm.ptr -> i64
        %dw = arith.subi %w1, %w0 : i64
        %wall = arith.muli %dw, %ncpu : i64
        %wall1 = arith.maxui %wall, %c1 : i64
        %ds = arith.subi %s1, %s0 : i64
        %ds1000 = arith.muli %ds, %c1000 : i64
        %pm = arith.divui %ds1000, %wall1 : i64
        llvm.call @putu64(%pm) : (i64) -> ()
        %mn = llvm.mlir.addressof @m_nl : !llvm.ptr
        llvm.call @puts(%mn) : (!llvm.ptr) -> ()
        %n2 = arith.muli %n, %c2 : i64
        scf.yield %n2 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
