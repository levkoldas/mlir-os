// Substring search by the Two-Way algorithm (M. Crochemore, D. Perrin,
// "Two-way string-matching", JACM 38(3), 1991).  The needle is split at a
// critical factorization found from the maximal suffixes under both byte
// orders; the right part is matched left-to-right, then the left part
// right-to-left, with the period-memory shift when the needle is periodic.
//
// API:
//   twoway_search(hay, n, needle, m) -> i64
//       byte offset of the first occurrence of needle in hay, 0 if m == 0,
//       -1 if absent or m > n
//
// Only hay[0..n) and needle[0..m) are read: every byte load is guarded by
// its bound.
//
// Haystacks of at least @SEARCH_PAR_MIN bytes (needle at most a quarter
// of @SEARCH_CHUNK) are searched in @SEARCH_CHUNK-byte chunks by
// work.parallel_for: chunk k looks for occurrences starting in its chunk,
// reading m - 1 bytes into the next one, and lowers a shared best offset
// with an atomic unsigned min; a chunk starting at or after the best found
// so far is skipped.  The answer is the minimum, the first occurrence as
// in the serial scan, which smaller haystacks and callers that may not
// block run alone.  Measured (test_search_par_bench, no match, method in
// guest/layout/libpar.mlir; speedup = serial / parallel time by input size):
// 64K 1.05, 128K 1.00, 256K 0.92, 512K 1.02, 1M 1.14, 2M 1.67, 4M 0.98, 8M
// 1.04. Crossover, the cutoff: 64 KiB (@SEARCH_PAR_MIN).
// Complexity: O(n + m) time (at most 2n byte comparisons in the search
// phase; O(m) preprocessing per chunk on the parallel path), O(1) extra
// space.
module {
  llvm.func @sched_may_block() -> i1
  func.func private @ldb(%p: !llvm.ptr, %i: i64) -> i8 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %q : !llvm.ptr -> i8
    return %b : i8
  }

  // Maximal suffix of x[0..m) (m >= 1) under the byte order (rev = false)
  // or its reverse (rev = true).  Returns (ms, p): the suffix starts at
  // ms + 1 (ms is -1 for the whole needle) and p is its period.  All
  // indices read are < m.
  func.func private @tw_maxsuf(%x: !llvm.ptr, %m: i64, %rev: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %r:4 = scf.while (%ms = %cm1, %j = %c0, %k = %c1, %p = %c1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %jk = arith.addi %j, %k : i64
      %go = arith.cmpi ult, %jk, %m : i64
      scf.condition(%go) %ms, %j, %k, %p : i64, i64, i64, i64
    } do {
    ^bb0(%ms0: i64, %j0: i64, %k0: i64, %p0: i64):
      %ia = arith.addi %j0, %k0 : i64
      %ib = arith.addi %ms0, %k0 : i64
      %a = func.call @ldb(%x, %ia) : (!llvm.ptr, i64) -> i8
      %b = func.call @ldb(%x, %ib) : (!llvm.ptr, i64) -> i8
      %ult = arith.cmpi ult, %a, %b : i8
      %ugt = arith.cmpi ugt, %a, %b : i8
      %eq = arith.cmpi eq, %a, %b : i8
      // "less" extends the current suffix, "greater" restarts it.
      %less = arith.select %rev, %ugt, %ult : i1
      %nx:4 = scf.if %less -> (i64, i64, i64, i64) {
        %j1 = arith.addi %j0, %k0 : i64
        %p1 = arith.subi %j1, %ms0 : i64
        scf.yield %ms0, %j1, %c1, %p1 : i64, i64, i64, i64
      } else {
        %ny:4 = scf.if %eq -> (i64, i64, i64, i64) {
          %kp = arith.cmpi ne, %k0, %p0 : i64
          %k1 = arith.addi %k0, %c1 : i64
          %j2 = arith.addi %j0, %p0 : i64
          %nj = arith.select %kp, %j0, %j2 : i64
          %nk = arith.select %kp, %k1, %c1 : i64
          scf.yield %ms0, %nj, %nk, %p0 : i64, i64, i64, i64
        } else {
          %j3 = arith.addi %j0, %c1 : i64
          scf.yield %j0, %j3, %c1, %c1 : i64, i64, i64, i64
        }
        scf.yield %ny#0, %ny#1, %ny#2, %ny#3 : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
    }
    return %r#0, %r#3 : i64, i64
  }

  func.func private @tw_serial(%hay: !llvm.ptr, %n: i64, %needle: !llvm.ptr, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %empty = arith.cmpi eq, %m, %c0 : i64
    %toolong = arith.cmpi ugt, %m, %n : i64
    %res = scf.if %empty -> (i64) {
      scf.yield %c0 : i64
    } else {
      %res1 = scf.if %toolong -> (i64) {
        scf.yield %cm1 : i64
      } else {
        // Critical factorization: the later of the two maximal suffixes.
        %msf:2 = func.call @tw_maxsuf(%needle, %m, %false) : (!llvm.ptr, i64, i1) -> (i64, i64)
        %msr:2 = func.call @tw_maxsuf(%needle, %m, %true) : (!llvm.ptr, i64, i1) -> (i64, i64)
        %sf = arith.addi %msf#0, %c1 : i64
        %sr = arith.addi %msr#0, %c1 : i64
        %useF = arith.cmpi ugt, %sf, %sr : i64
        %suf = arith.select %useF, %sf, %sr : i64
        %per0 = arith.select %useF, %msf#1, %msr#1 : i64
        // Periodic iff needle[0..suf) == needle[per0..per0 + suf); the
        // period of the maximal suffix is at most its length, so
        // per0 + suf <= m.
        %pc:2 = scf.while (%i = %c0, %same = %true) : (i64, i1) -> (i64, i1) {
          %more = arith.cmpi ult, %i, %suf : i64
          %go = arith.andi %more, %same : i1
          scf.condition(%go) %i, %same : i64, i1
        } do {
        ^bb0(%i0: i64, %s0: i1):
          %ip = arith.addi %i0, %per0 : i64
          %a = func.call @ldb(%needle, %i0) : (!llvm.ptr, i64) -> i8
          %b = func.call @ldb(%needle, %ip) : (!llvm.ptr, i64) -> i8
          %e = arith.cmpi eq, %a, %b : i8
          %i1 = arith.addi %i0, %c1 : i64
          scf.yield %i1, %e : i64, i1
        }
        // Non-periodic: shift by max(suf, m - suf) + 1, no memory.
        %rlen = arith.subi %m, %suf : i64
        %mx = arith.maxui %suf, %rlen : i64
        %per1 = arith.addi %mx, %c1 : i64
        %per = arith.select %pc#1, %per0, %per1 : i64
        %last = arith.subi %n, %m : i64
        // (window start j, memory, result); result -2 = still searching.
        %cm2 = arith.constant -2 : i64
        %s:3 = scf.while (%j = %c0, %mem = %c0, %found = %cm2) : (i64, i64, i64) -> (i64, i64, i64) {
          %open = arith.cmpi eq, %found, %cm2 : i64
          scf.condition(%open) %j, %mem, %found : i64, i64, i64
        } do {
        ^bb0(%j0: i64, %mem0: i64, %f0: i64):
          %past = arith.cmpi ugt, %j0, %last : i64
          %nx:3 = scf.if %past -> (i64, i64, i64) {
            scf.yield %j0, %mem0, %cm1 : i64, i64, i64
          } else {
            // Right part, left to right from max(suf, mem).
            %i0 = arith.maxui %suf, %mem0 : i64
            %ir = scf.while (%i = %i0) : (i64) -> i64 {
              %inr = arith.cmpi ult, %i, %m : i64
              %match = scf.if %inr -> (i1) {
                %hj = arith.addi %i, %j0 : i64
                %a = func.call @ldb(%needle, %i) : (!llvm.ptr, i64) -> i8
                %b = func.call @ldb(%hay, %hj) : (!llvm.ptr, i64) -> i8
                %e = arith.cmpi eq, %a, %b : i8
                scf.yield %e : i1
              } else {
                scf.yield %false : i1
              }
              scf.condition(%match) %i : i64
            } do {
            ^bb0(%i1: i64):
              %i2 = arith.addi %i1, %c1 : i64
              scf.yield %i2 : i64
            }
            %rok = arith.cmpi uge, %ir, %m : i64
            %ny:3 = scf.if %rok -> (i64, i64, i64) {
              // Left part, right to left down to mem: t = remaining count,
              // compares needle[t - 1] while t > mem.
              %tl = scf.while (%t = %suf) : (i64) -> i64 {
                %above = arith.cmpi ugt, %t, %mem0 : i64
                %lmatch = scf.if %above -> (i1) {
                  %t1 = arith.subi %t, %c1 : i64
                  %hj = arith.addi %t1, %j0 : i64
                  %a = func.call @ldb(%needle, %t1) : (!llvm.ptr, i64) -> i8
                  %b = func.call @ldb(%hay, %hj) : (!llvm.ptr, i64) -> i8
                  %e = arith.cmpi eq, %a, %b : i8
                  scf.yield %e : i1
                } else {
                  scf.yield %false : i1
                }
                scf.condition(%lmatch) %t : i64
              } do {
              ^bb0(%t2: i64):
                %t3 = arith.subi %t2, %c1 : i64
                scf.yield %t3 : i64
              }
              %hit = arith.cmpi ule, %tl, %mem0 : i64
              %jn = arith.addi %j0, %per : i64
              %mp = arith.subi %m, %per : i64
              %mn = arith.select %pc#1, %mp, %c0 : i64
              %fr = arith.select %hit, %j0, %cm2 : i64
              scf.yield %jn, %mn, %fr : i64, i64, i64
            } else {
              %d = arith.subi %ir, %suf : i64
              %d1 = arith.addi %d, %c1 : i64
              %jm = arith.addi %j0, %d1 : i64
              scf.yield %jm, %c0, %cm2 : i64, i64, i64
            }
            scf.yield %ny#0, %ny#1, %ny#2 : i64, i64, i64
          }
          scf.yield %nx#0, %nx#1, %nx#2 : i64, i64, i64
        }
        scf.yield %s#2 : i64
      }
      scf.yield %res1 : i64
    }
    return %res : i64
  }

  func.func @twoway_search(%hay: !llvm.ptr, %n: i64, %needle: !llvm.ptr, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm1 = arith.constant -1 : i64
    %chunk = layout.constant @SEARCH_CHUNK
    %min = layout.constant @SEARCH_PAR_MIN
    %q = arith.shrui %chunk, %c2 : i64
    %big = arith.cmpi uge, %n, %min : i64
    %short = arith.cmpi ule, %m, %q : i64
    %nz = arith.cmpi ugt, %m, %c0 : i64
    %b0 = arith.andi %big, %short : i1
    %try = arith.andi %b0, %nz : i1
    %par = scf.if %try -> (i1) {
      %mb = llvm.call @sched_may_block() : () -> i1
      scf.yield %mb : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %r = scf.if %par -> (i64) {
      %best = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %cm1, %best : i64, !llvm.ptr
      %nc0 = arith.addi %n, %chunk : i64
      %nc1 = arith.subi %nc0, %c1 : i64
      %nch = arith.divui %nc1, %chunk : i64
      %mm1 = arith.subi %m, %c1 : i64
      work.parallel_for %c0 to %nch grain %c1 {
      ^bb0(%k: i64):
        %lo = arith.muli %k, %chunk : i64
        %cur = llvm.load %best atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %later = arith.cmpi uge, %lo, %cur : i64
        scf.if %later {
        } else {
          %hi0 = arith.addi %lo, %chunk : i64
          %hi1 = arith.addi %hi0, %mm1 : i64
          %hi = arith.minui %hi1, %n : i64
          %len = arith.subi %hi, %lo : i64
          %h = llvm.getelementptr %hay[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %at = func.call @tw_serial(%h, %len, %needle, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %found = arith.cmpi sge, %at, %c0 : i64
          scf.if %found {
            %abs = arith.addi %lo, %at : i64
            %o = llvm.atomicrmw umin %best, %abs monotonic : !llvm.ptr, i64
          }
        }
        work.parallel_yield
      }
      %b = llvm.load %best : !llvm.ptr -> i64
      scf.yield %b : i64
    } else {
      %x = func.call @tw_serial(%hay, %n, %needle, %m) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
}
