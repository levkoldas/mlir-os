// Fletcher-16 checksum (J. G. Fletcher, "An Arithmetic Checksum for Serial
// Transmissions", IEEE Trans. Commun. 30(1), 1982; RFC 1146 appendix):
//
//   fletcher16(p, n) -> (s2 << 8) | s1
//     s1 = sum of the bytes d_0 .. d_{n-1}                  mod 255
//     s2 = sum of the running s1 = sum (n - i) d_i           mod 255
//
// Both sums are linear in the bytes, so the checksums of A and of B
// (|B| = m) combine in O(1) into the checksum of A then B:
//   s1 = s1A + s1B,   s2 = s2A + s2B + m s1A                 (mod 255)
// (the same identity as zlib's adler32_combine, with modulus 255 and no
// initial 1).  Inputs of at least @F16_PAR_MIN bytes are cut into
// @CHK_PIECE-byte pieces summed in parallel (work.parallel_for, one piece
// per iteration) and combined left to right; smaller inputs, and callers
// that may not block or find no parallel width (sched_parallel_ok), run the serial kernel alone, which is also each
// piece's kernel.  The serial kernel keeps both sums in 64 bits and
// reduces them once per 1 MiB block (s2 < 255 (2^20 + 1)^2 < 2^63).
//
// Measured (test_checksum_par_bench, serial = the same pieces one after
// another, method in guest/layout/libpar.mlir; speedup = serial / parallel
// time by input size, RR-pinned vCPUs, median of 3 boots): 64K 1.00 (one
// piece), 128K 1.57, 256K 1.87, 512K 2.37, 1M 2.64, 2M 3.40, 4M 3.71, 8M
// 3.85, 16M 3.84.  Crossover, the cutoff: 128 KiB, two pieces
// (@F16_PAR_MIN).
// Work O(n), span O(n / P + n / @CHK_PIECE); space O(n / @CHK_PIECE) for
// the per-piece sums on the parallel path, O(1) otherwise.
module {
  func.func private @sched_parallel_ok() -> i1
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)

  // (s1, s2) of [p, p + n), each reduced mod 255.
  func.func private @f16_run(%p: !llvm.ptr, %n: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %blk = arith.constant 1048576 : i64
    %nb0 = arith.addi %n, %blk : i64
    %nb1 = arith.subi %nb0, %c1 : i64
    %nb = arith.divui %nb1, %blk : i64
    %r:2 = scf.for %k = %c0 to %nb step %c1 iter_args(%a = %c0, %b = %c0) -> (i64, i64) : i64 {
      %lo = arith.muli %k, %blk : i64
      %hi0 = arith.addi %lo, %blk : i64
      %hi = arith.minui %hi0, %n : i64
      %s:2 = scf.for %i = %lo to %hi step %c1 iter_args(%x = %a, %y = %b) -> (i64, i64) : i64 {
        %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %v = llvm.load %q : !llvm.ptr -> i8
        %vz = arith.extui %v : i8 to i64
        %x1 = arith.addi %x, %vz : i64
        %y1 = arith.addi %y, %x1 : i64
        scf.yield %x1, %y1 : i64, i64
      }
      %am = arith.remui %s#0, %c255 : i64
      %bm = arith.remui %s#1, %c255 : i64
      scf.yield %am, %bm : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }

  // (s1, s2) of [p, p + n) from the parallel pieces; ok false when the
  // per-piece array could not be allocated (nothing computed).
  func.func private @f16_par(%p: !llvm.ptr, %n: i64) -> (i64, i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %piece = layout.constant @CHK_PIECE
    %np0 = arith.addi %n, %piece : i64
    %np1 = arith.subi %np0, %c1 : i64
    %np = arith.divui %np1, %piece : i64
    %bytes = arith.muli %np, %c16 : i64
    %sums = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = llvm.icmp "ne" %sums, %null : !llvm.ptr
    %r:2 = scf.if %ok -> (i64, i64) {
      work.parallel_for %c0 to %np grain %c1 {
      ^bb0(%i: i64):
        %lo = arith.muli %i, %piece : i64
        %hi0 = arith.addi %lo, %piece : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %q = llvm.getelementptr %p[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %s:2 = func.call @f16_run(%q, %len) : (!llvm.ptr, i64) -> (i64, i64)
        %two = arith.muli %i, %c16 : i64
        %sp = llvm.getelementptr %sums[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sp2 = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %s#0, %sp : i64, !llvm.ptr
        llvm.store %s#1, %sp2 : i64, !llvm.ptr
        work.parallel_yield
      }
      %t:2 = scf.for %i = %c0 to %np step %c1 iter_args(%a = %c0, %b = %c0) -> (i64, i64) : i64 {
        %lo = arith.muli %i, %piece : i64
        %hi0 = arith.addi %lo, %piece : i64
        %hi = arith.minui %hi0, %n : i64
        %len = arith.subi %hi, %lo : i64
        %two = arith.muli %i, %c16 : i64
        %sp = llvm.getelementptr %sums[%two] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %sp2 = llvm.getelementptr %sp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %s1 = llvm.load %sp : !llvm.ptr -> i64
        %s2 = llvm.load %sp2 : !llvm.ptr -> i64
        %lm = arith.remui %len, %c255 : i64
        %sh = arith.muli %lm, %a : i64
        %b1 = arith.addi %b, %s2 : i64
        %b2 = arith.addi %b1, %sh : i64
        %bm = arith.remui %b2, %c255 : i64
        %a1 = arith.addi %a, %s1 : i64
        %am = arith.remui %a1, %c255 : i64
        scf.yield %am, %bm : i64, i64
      }
      llvm.call @free(%sums) : (!llvm.ptr) -> ()
      scf.yield %t#0, %t#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    return %r#0, %r#1, %ok : i64, i64, i1
  }

  func.func @fletcher16(%p: !llvm.ptr, %n: i64) -> i16 {
    %c8 = arith.constant 8 : i64
    %min = layout.constant @F16_PAR_MIN
    %big = arith.cmpi uge, %n, %min : i64
    %par = scf.if %big -> (i1) {
      %m = func.call @sched_parallel_ok() : () -> i1
      scf.yield %m : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %pr:3 = scf.if %par -> (i64, i64, i1) {
      %x:3 = func.call @f16_par(%p, %n) : (!llvm.ptr, i64) -> (i64, i64, i1)
      scf.yield %x#0, %x#1, %x#2 : i64, i64, i1
    } else {
      %c0 = arith.constant 0 : i64
      %f = arith.constant false
      scf.yield %c0, %c0, %f : i64, i64, i1
    }
    %s:2 = scf.if %pr#2 -> (i64, i64) {
      scf.yield %pr#0, %pr#1 : i64, i64
    } else {
      %x:2 = func.call @f16_run(%p, %n) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %x#0, %x#1 : i64, i64
    }
    %hi = arith.shli %s#1, %c8 : i64
    %w = arith.ori %hi, %s#0 : i64
    %r = arith.trunci %w : i64 to i16
    return %r : i16
  }
}
