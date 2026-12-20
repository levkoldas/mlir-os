// MSB-first (non-reflected) CRCs of width w <= 64: the GF(2) combination
// and the parallel driver shared by CRC-16/CCITT-FALSE (lib/crc/crc16) and
// CRC-64/ECMA-182 (lib/crc/crc64).
//
//   crc_msb_combine(x2n, poly, w, crc1, crc2, len2) -> crc
//                                    raw register of A || B from crc1 = the
//                                    raw register after A (any start value)
//                                    and crc2 = the raw register of B
//                                    started from 0, len2 = |B| < 2^61;
//                                    registers right-aligned in w bits
//   crc_msb_parallel(kernel, x2n, poly, w, reg, data, len, t) -> reg
//                                    `kernel(reg, data, len) -> reg` (a raw
//                                    sequential register update) over t
//                                    chunks in parallel (1 <= t <=
//                                    MAX_CPUS), folded from the start value
//                                    reg
//   crc_msb_chunks(len) -> t         the chunks crc_msb_parallel should use
//                                    here and now; t <= 1: the sequential
//                                    kernel pays off better
//
// Combination (zlib crc32_combine_gen / x2nmodp by M. Adler, here in the
// non-reflected bit order): a raw CRC register is linear over GF(2), so
// reg(r, A || B) = r x^(8|A|+8|B|) + ... = x^(8|B|) reg(r, A) + reg(0, B)
// mod P.  x^(8|B|) is the product of the r0-gen table entries x^(2^k) mod
// P (@CRC16_CCITT_X2N, @CRC64_ECMA_X2N; 64 entries, no wrap-around) over
// the set bits k of 8|B|, each product a w-step shift-and-add
// multiplication: O(w log len2) bit steps per combine.
//
// Parallel: the buffer is cut into t chunks of equal 64-byte multiples,
// one work.parallel_for iteration (stealable unit) each, every chunk's raw
// register started from 0; the registers are folded left to right from the
// start value.  Work O(n + t w log n), span O(n / t + t w log n).  The
// chunk count is min(w_p, len / CRC_MSB_PAR_CHUNK) with w_p =
// sched_parallel_width(), from CRC_MSB_PAR_MIN on and only where the
// caller may block (sched_may_block); else 1.
// Measured by test_crcmsb_par_bench (guest/test/lib/crc/crcmsb_test.mlir:
// each sequential kernel against crc_msb_parallel forced to 4 chunks,
// best of 3 per size; 4 vCPUs pinned to host E-cores 12-15 with every vCPU
// thread SCHED_RR priority 1; host load 33-37 on 20 CPUs and memory-bound,
// 56 GiB swapped, PSI memory full 22-27 %, 2026-12-18), 3 boots, speedup
// (100 seq / par) per boot.  CRC-64: 64 KiB 92 93 98; 128 KiB 104 154 77;
// 256 KiB 133 93 120; 512 KiB 147 80 137 (sequential about 650 MB/s).
// CRC-16: 64 KiB 97 96 92; 128 KiB 77 125 91; 256 KiB 104 153 78; 512
// KiB 12 151 203.  From 1 MiB on single samples ran 10-100x slow (host
// swap faults on the buffer), so the rule of guest/layout/libpar.mlir
// (smallest size with median >= 100 and every larger median >= 100) is
// applied to the sizes up to 512 KiB: CRC_MSB_PAR_MIN = 256 KiB for both
// (CRC-64 median 120, CRC-16 104; 512 KiB 137 / 151); 64 KiB chunks
// (CRC_MSB_PAR_CHUNK), the smallest piece that ran no slower than its
// share.
module {
  func.func private @sched_may_block() -> i1
  func.func private @sched_parallel_width() -> i64

  // a * b mod P over GF(2) for w-bit operands (bit w - 1 = x^(w-1)):
  // Horner over the bits of a, all w steps.
  func.func private @crc_msb_mulmod(%poly: i64, %w: i64, %a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %ones = arith.constant -1 : i64
    %sh = arith.subi %c64, %w : i64
    %mask = arith.shrui %ones, %sh : i64
    %wm1 = arith.subi %w, %c1 : i64
    %r = scf.for %k = %c0 to %w step %c1 iter_args(%p = %c0) -> (i64) : i64 {
      %top0 = arith.shrui %p, %wm1 : i64
      %top = arith.andi %top0, %c1 : i64
      %p2 = arith.shli %p, %c1 : i64
      %p3 = arith.andi %p2, %mask : i64
      %hi = arith.cmpi ne, %top, %c0 : i64
      %px = arith.xori %p3, %poly : i64
      %p4 = arith.select %hi, %px, %p3 : i64
      %bit = arith.subi %wm1, %k : i64
      %ab0 = arith.shrui %a, %bit : i64
      %ab = arith.andi %ab0, %c1 : i64
      %set = arith.cmpi ne, %ab, %c0 : i64
      %pb = arith.xori %p4, %b : i64
      %p5 = arith.select %set, %pb, %p4 : i64
      scf.yield %p5 : i64
    }
    return %r : i64
  }

  func.func @crc_msb_combine(%x2n: !llvm.ptr, %poly: i64, %w: i64, %crc1: i64, %crc2: i64, %len2: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c63 = arith.constant 63 : i64
    %r:3 = scf.while (%n = %len2, %k = %c3, %p = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%more) %n, %k, %p : i64, i64, i64
    } do {
    ^bb0(%n: i64, %k: i64, %p: i64):
      %lo = arith.andi %n, %c1 : i64
      %odd = arith.cmpi ne, %lo, %c0 : i64
      %pm = scf.if %odd -> (i64) {
        %ki = arith.andi %k, %c63 : i64
        %ep = llvm.getelementptr %x2n[%ki] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %m = func.call @crc_msb_mulmod(%poly, %w, %e, %p) : (i64, i64, i64, i64) -> i64
        scf.yield %m : i64
      } else {
        scf.yield %p : i64
      }
      %nn = arith.shrui %n, %c1 : i64
      %kn = arith.addi %k, %c1 : i64
      scf.yield %nn, %kn, %pm : i64, i64, i64
    }
    %x = func.call @crc_msb_mulmod(%poly, %w, %r#2, %crc1) : (i64, i64, i64, i64) -> i64
    %f = arith.xori %x, %crc2 : i64
    return %f : i64
  }

  func.func @crc_msb_chunks(%n: i64) -> i64 {
    %min = layout.constant @CRC_MSB_PAR_MIN
    %chunkmin = layout.constant @CRC_MSB_PAR_CHUNK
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

  func.func @crc_msb_parallel(%kernel: !llvm.ptr, %x2n: !llvm.ptr, %poly: i64, %w: i64, %reg: i64, %p: !llvm.ptr, %n: i64, %t0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %maxc = layout.constant @MAX_CPUS
    %t1 = arith.minui %t0, %maxc : i64
    %t = arith.maxui %t1, %c1 : i64
    %tm1 = arith.subi %t, %c1 : i64
    %nt = arith.addi %n, %tm1 : i64
    %per = arith.divui %nt, %t : i64
    %per63 = arith.addi %per, %c63 : i64
    %chunk = arith.andi %per63, %m64 : i64
    %regs = llvm.alloca %maxc x i64 : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %t grain %c1 {
    ^bb0(%i: i64):
      %off = arith.muli %i, %chunk : i64
      %inr = arith.cmpi ult, %off, %n : i64
      %rem0 = arith.subi %n, %off : i64
      %rem = arith.select %inr, %rem0, %c0 : i64
      %len = arith.minui %chunk, %rem : i64
      %offc = arith.select %inr, %off, %c0 : i64
      %q = llvm.getelementptr %p[%offc] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %c = llvm.call %kernel(%c0, %q, %len) : !llvm.ptr, (i64, !llvm.ptr, i64) -> i64
      %slot = llvm.getelementptr %regs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c, %slot : i64, !llvm.ptr
      work.parallel_yield
    }
    %r = scf.for %i = %c0 to %t step %c1 iter_args(%acc = %reg) -> (i64) : i64 {
      %off = arith.muli %i, %chunk : i64
      %inr = arith.cmpi ult, %off, %n : i64
      %rem0 = arith.subi %n, %off : i64
      %rem = arith.select %inr, %rem0, %c0 : i64
      %len = arith.minui %chunk, %rem : i64
      %slot = llvm.getelementptr %regs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %c = llvm.load %slot : !llvm.ptr -> i64
      %nacc = func.call @crc_msb_combine(%x2n, %poly, %w, %acc, %c, %len) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      scf.yield %nacc : i64
    }
    return %r : i64
  }
}
