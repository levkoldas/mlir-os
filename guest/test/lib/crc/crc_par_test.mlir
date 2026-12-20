// Tests of the parallel CRC (lib/crc/crc32: crc_combine, crc_parallel, the
// crc32 / crc32c entries above CRC_PAR_MIN).  The reference is the
// sequential kernel of the same variant (crc32_seq / crc32c_seq) over the
// same bytes; buffer byte i is mix64(i) & 0xff.
// test_crc_combine: for both polynomials and splits of a 9000-byte buffer
//   at 0, 1, 7, 64, 4096, 8999 and 9000 bytes, crc_combine(CRC(A), CRC(B),
//   |B|) equals CRC(A || B), and CRC(seed, A || B) equals
//   crc_combine(CRC(seed, A), CRC(B), |B|).  Failure: 1 + 2 * split index
//   (+1 for the seeded form), +100 for CRC-32C.
// test_crc_par: crc32 / crc32c (the chunk count of the moment,
//   crc_par_chunks) and crc_parallel with 3 chunks (whatever the CPUs'
//   load) over lengths around the cutoff and over uneven chunk splits
//   (1 MiB - 1, 1 MiB, 1 MiB + 1, 2 MiB + 7, 3 MiB + 13), unseeded
//   and seeded, equal the sequential kernel.  Failure: 1 + case index * 4
//   + form (0/1 crc32 unseeded/seeded, 2/3 crc32c) for the entry, the same
//   + 50 for crc_parallel.
// test_crc_par_bench: best-of-5 time of crc32c_seq, crc_parallel with 4
//   chunks and crc32c (the chunk count of the moment) from 128 KiB to
//   8 MiB (doubling), printed as "crc_par n <bytes> seq_us <t> par_us <t>
//   speedup% <100 seq/par> adaptive_us <t> aspeedup% <100 seq/adaptive>
//   steal <per mille of the vCPUs' wall time over the three timings>"; the
//   cutoffs in lib/crc/crc32 and sched/width.mlir come from these lines.
//   Fails only on allocation failure (2).
module {
  func.func private @crc32_seq(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32c_seq(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32(i32, !llvm.ptr, i64) -> i32
  func.func private @crc32c(i32, !llvm.ptr, i64) -> i32
  func.func private @crc_combine(!llvm.ptr, i32, i32, i32, i64) -> i32
  func.func private @crc_parallel(!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.mlir.global external @cpu_count() : i64
  func.func private @mix64(i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global external constant @CRC32_IEEE_X2N() {addr_space = 0 : i32} : !llvm.array<32 x i32>
  llvm.mlir.global external constant @CRC32C_X2N() {addr_space = 0 : i32} : !llvm.array<32 x i32>
  llvm.mlir.global internal @crc_sink(0 : i32) {addr_space = 0 : i32} : i32
  llvm.mlir.global internal constant @m_n("crc_par n \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_seq(" seq_us \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_par(" par_us \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_sp(" speedup% \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_nl("\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_ad(" adaptive_us \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_asp(" aspeedup% \00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @m_st(" steal \00") {addr_space = 0 : i32}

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

  // Sequential CRC of variant `c` (0 crc32, else crc32c).
  func.func private @seq(%c: i64, %seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %ieee = arith.cmpi eq, %c, %c0 : i64
    %r = scf.if %ieee -> (i32) {
      %v = func.call @crc32_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    } else {
      %v = func.call @crc32c_seq(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    }
    return %r : i32
  }

  // The algo.crc entry of variant `c`.
  func.func private @entry(%c: i64, %seed: i32, %p: !llvm.ptr, %n: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %ieee = arith.cmpi eq, %c, %c0 : i64
    %r = scf.if %ieee -> (i32) {
      %v = func.call @crc32(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    } else {
      %v = func.call @crc32c(%seed, %p, %n) : (i32, !llvm.ptr, i64) -> i32
      scf.yield %v : i32
    }
    return %r : i32
  }

  // crc_parallel of variant `c` with t chunks, whatever the CPUs' load.
  func.func private @par(%c: i64, %seed: i32, %p: !llvm.ptr, %n: i64, %t: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %ieee = arith.cmpi eq, %c, %c0 : i64
    %r = scf.if %ieee -> (i32) {
      %k = work.fn_addr @crc32_seq
      %x2n = llvm.mlir.addressof @CRC32_IEEE_X2N : !llvm.ptr
      %poly = arith.constant -306674912 : i32 // 0xEDB88320
      %v = func.call @crc_parallel(%k, %x2n, %poly, %seed, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32
      scf.yield %v : i32
    } else {
      %k = work.fn_addr @crc32c_seq
      %x2n = llvm.mlir.addressof @CRC32C_X2N : !llvm.ptr
      %poly = arith.constant -2097792136 : i32 // 0x82F63B78
      %v = func.call @crc_parallel(%k, %x2n, %poly, %seed, %p, %n, %t) : (!llvm.ptr, !llvm.ptr, i32, i32, !llvm.ptr, i64, i64) -> i32
      scf.yield %v : i32
    }
    return %r : i32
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

  // Stores the 7 values into a[0, 7).
  func.func private @put7(%a: !llvm.ptr, %v0: i64, %v1: i64, %v2: i64, %v3: i64, %v4: i64, %v5: i64, %v6: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %q0 = llvm.getelementptr %a[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v0, %q0 : i64, !llvm.ptr
    %q1 = llvm.getelementptr %a[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v1, %q1 : i64, !llvm.ptr
    %q2 = llvm.getelementptr %a[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v2, %q2 : i64, !llvm.ptr
    %q3 = llvm.getelementptr %a[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v3, %q3 : i64, !llvm.ptr
    %q4 = llvm.getelementptr %a[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v4, %q4 : i64, !llvm.ptr
    %q5 = llvm.getelementptr %a[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v5, %q5 : i64, !llvm.ptr
    %q6 = llvm.getelementptr %a[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v6, %q6 : i64, !llvm.ptr
    return
  }

  // First failing combine check of variant `c` over buf[0, 9000) (0: all
  // pass).
  func.func private @combine_variant(%c: i64, %buf: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c64 = arith.constant 64 : i64
    %c4096 = arith.constant 4096 : i64
    %c8999 = arith.constant 8999 : i64
    %n = arith.constant 9000 : i64
    %z32 = arith.constant 0 : i32
    %seed = arith.constant 305419896 : i32
    %ieee = arith.cmpi eq, %c, %c0 : i64
    %t1 = llvm.mlir.addressof @CRC32_IEEE_X2N : !llvm.ptr
    %t2 = llvm.mlir.addressof @CRC32C_X2N : !llvm.ptr
    %x2n = arith.select %ieee, %t1, %t2 : !llvm.ptr
    %p1 = arith.constant -306674912 : i32
    %p2 = arith.constant -2097792136 : i32
    %poly = arith.select %ieee, %p1, %p2 : i32
    %splits = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
    func.call @put7(%splits, %c0, %c1, %c7, %c64, %c4096, %c8999, %n) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
    %whole = func.call @seq(%c, %z32, %buf, %n) : (i64, i32, !llvm.ptr, i64) -> i32
    %wseed = func.call @seq(%c, %seed, %buf, %n) : (i64, i32, !llvm.ptr, i64) -> i32
    %r = scf.for %k = %c0 to %c7 step %c1 iter_args(%fail = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %splits[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %s = llvm.load %sp : !llvm.ptr -> i64
      %bp = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lb = arith.subi %n, %s : i64
      %ca = func.call @seq(%c, %z32, %buf, %s) : (i64, i32, !llvm.ptr, i64) -> i32
      %cb = func.call @seq(%c, %z32, %bp, %lb) : (i64, i32, !llvm.ptr, i64) -> i32
      %cab = func.call @crc_combine(%x2n, %poly, %ca, %cb, %lb) : (!llvm.ptr, i32, i32, i32, i64) -> i32
      %sa = func.call @seq(%c, %seed, %buf, %s) : (i64, i32, !llvm.ptr, i64) -> i32
      %sab = func.call @crc_combine(%x2n, %poly, %sa, %cb, %lb) : (!llvm.ptr, i32, i32, i32, i64) -> i32
      %ok1 = arith.cmpi eq, %cab, %whole : i32
      %ok2 = arith.cmpi eq, %sab, %wseed : i32
      %k2 = arith.muli %k, %c2 : i64
      %f1 = arith.addi %k2, %c1 : i64
      %f2 = arith.addi %k2, %c2 : i64
      %e2 = arith.select %ok2, %c0, %f2 : i64
      %e = arith.select %ok1, %e2, %f1 : i64
      %first = arith.cmpi eq, %fail, %c0 : i64
      %nf = arith.select %first, %e, %fail : i64
      scf.yield %nf : i64
    }
    return %r : i64
  }

  func.func @test_crc_combine() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %n = arith.constant 9000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = func.call @buffer(%n) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %c2 : i64
    } else {
      %a = func.call @combine_variant(%c0, %buf) : (i64, !llvm.ptr) -> i64
      %b = func.call @combine_variant(%c1, %buf) : (i64, !llvm.ptr) -> i64
      %b100 = arith.addi %b, %c100 : i64
      %bz = arith.cmpi eq, %b, %c0 : i64
      %bf = arith.select %bz, %c0, %b100 : i64
      %az = arith.cmpi eq, %a, %c0 : i64
      %f = arith.select %az, %bf, %a : i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %f : i64
    }
    return %r : i64
  }

  func.func @test_crc_par() -> i64 attributes {test.cases = "base", test.timeout_ms = 120000 : i64, test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %z32 = arith.constant 0 : i32
    %seed = arith.constant -559038737 : i32
    %half = arith.constant 1048576 : i64 // CRC_PAR_MIN
    %top = arith.constant 3145741 : i64 // 3 MiB + 13
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = func.call @buffer(%top) : (i64) -> !llvm.ptr
    %bad = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %bad -> (i64) {
      scf.yield %c2 : i64
    } else {
      %lens = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      %h1 = arith.subi %half, %c1 : i64
      %h2 = arith.addi %half, %c1 : i64
      %mib = arith.constant 2097159 : i64 // 2 MiB + 7
      func.call @put7(%lens, %h1, %half, %h2, %mib, %top, %top, %top) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> ()
      %cases = scf.for %k = %c0 to %c5 step %c1 iter_args(%fail = %c0) -> (i64) : i64 {
        %lp = llvm.getelementptr %lens[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = llvm.load %lp : !llvm.ptr -> i64
        %f = scf.for %form = %c0 to %c4 step %c1 iter_args(%ff = %fail) -> (i64) : i64 {
          %var = arith.divui %form, %c2 : i64
          %sb = arith.remui %form, %c2 : i64
          %seeded = arith.cmpi ne, %sb, %c0 : i64
          %s = arith.select %seeded, %seed, %z32 : i32
          %want = func.call @seq(%var, %s, %buf, %n) : (i64, i32, !llvm.ptr, i64) -> i32
          %got = func.call @entry(%var, %s, %buf, %n) : (i64, i32, !llvm.ptr, i64) -> i32
          %ok = arith.cmpi eq, %got, %want : i32
          %c3 = arith.constant 3 : i64
          %gotp = func.call @par(%var, %s, %buf, %n, %c3) : (i64, i32, !llvm.ptr, i64, i64) -> i32
          %okp = arith.cmpi eq, %gotp, %want : i32
          %k4 = arith.muli %k, %c4 : i64
          %kf = arith.addi %k4, %form : i64
          %code = arith.addi %kf, %c1 : i64
          %c50 = arith.constant 50 : i64
          %codep = arith.addi %code, %c50 : i64
          %ep = arith.select %okp, %c0, %codep : i64
          %e = arith.select %ok, %ep, %code : i64
          %first = arith.cmpi eq, %ff, %c0 : i64
          %nf = arith.select %first, %e, %ff : i64
          scf.yield %nf : i64
        }
        scf.yield %f : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %cases : i64
    }
    return %r : i64
  }

  // Best of 5 times (ns) over n bytes of p of crc32c_seq (mode 0),
  // crc_parallel with 4 chunks (1) or crc32c (2).
  func.func private @time_crc(%mode: i64, %p: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %z32 = arith.constant 0 : i32
    %max = arith.constant 9223372036854775807 : i64
    %best:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%b = %max, %sink = %z32) -> (i64, i32) : i64 {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %mi = arith.index_cast %mode : i64 to index
      %v = scf.index_switch %mi -> i32
      case 0 {
        %x = func.call @crc32c_seq(%z32, %p, %n) : (i32, !llvm.ptr, i64) -> i32
        scf.yield %x : i32
      }
      case 1 {
        %c4 = arith.constant 4 : i64
        %x = func.call @par(%c1, %z32, %p, %n, %c4) : (i64, i32, !llvm.ptr, i64, i64) -> i32
        scf.yield %x : i32
      }
      default {
        %x = func.call @crc32c(%z32, %p, %n) : (i32, !llvm.ptr, i64) -> i32
        scf.yield %x : i32
      }
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.subi %t1, %t0 : i64
      %b1 = arith.minsi %b, %d : i64
      %s1 = arith.xori %sink, %v : i32
      scf.yield %b1, %s1 : i64, i32
    }
    // The CRCs are stored, so neither call is dead code.
    %sp = llvm.mlir.addressof @crc_sink : !llvm.ptr
    llvm.store volatile %best#1, %sp : i32, !llvm.ptr
    return %best#0 : i64
  }

  func.func @test_crc_par_bench() -> i64 attributes {test.cases = "base", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %lo = arith.constant 131072 : i64
    %top = arith.constant 8388608 : i64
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
        %ts = func.call @time_crc(%c0, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
        %tp = func.call @time_crc(%c1, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
        %ta = func.call @time_crc(%c2, %buf, %n) : (i64, !llvm.ptr, i64) -> i64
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
        %ma = llvm.mlir.addressof @m_ad : !llvm.ptr
        llvm.call @puts(%ma) : (!llvm.ptr) -> ()
        %ua = arith.divui %ta, %c1000 : i64
        llvm.call @putu64(%ua) : (i64) -> ()
        %mas = llvm.mlir.addressof @m_asp : !llvm.ptr
        llvm.call @puts(%mas) : (!llvm.ptr) -> ()
        %ta1 = arith.maxui %ta, %c1 : i64
        %asp = arith.divui %t100, %ta1 : i64
        llvm.call @putu64(%asp) : (i64) -> ()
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
