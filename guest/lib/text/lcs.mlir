// Shortest edit script between two sequences of i64 symbols through their
// longest common subsequence, by the classic dynamic program (R. A. Wagner,
// M. J. Fischer, JACM 21(1), 1974; the LCS/edit-script duality as used by
// diff, J. W. Hunt and M. D. McIlroy, "An Algorithm for Differential File
// Comparison", Bell Labs CSTR 41, 1976).
//
// Table L[i][j] = LCS length of a[i..na) and b[j..nb) (i32, suffix form),
// filled from the bottom-right; the script is then read forwards from
// (0, 0): equal heads are kept, otherwise the move that keeps the larger
// LCS is taken, deletions first on ties (so a changed block prints its old
// lines before its new ones).
//
// API:
//   lcs_script(a, na, b, nb, ops) -> n
//       ops[0..n) receives one byte per step: 0 keep (a[i] == b[j]), 1 delete
//       a[i], 2 insert b[j]; n = na + nb - LCS.  ops must hold na + nb bytes.
//       -7 (E2BIG) when (na + 1) * (nb + 1) > 2^22 cells, -12 (ENOMEM).
//
// Parallel fill: a table of at least @LCS_PAR_MIN cells is cut into
// @LCS_TILE x @LCS_TILE tiles; a cell needs only its right, lower and
// lower-right neighbours, so the tiles of one anti-diagonal ti + tj = d
// are independent once the diagonal d + 1 is done.  The diagonals run from
// the bottom-right corner up, each as one work.parallel_for over its tiles
// (the wavefront; cf. S. Maleki, M. Musuvathi, T. Mytkowicz, "Parallelizing
// Dynamic Programming through Rank Convergence", PPoPP 2014, whose tiled
// wavefront is their baseline).  Every cell gets the value the serial
// recurrence gives it, so the script is identical.  Smaller tables, and
// callers that may not block, fill the table as one tile.  Measured
// (test_lcs_par_bench, n = cells, method in guest/layout/libpar.mlir; speedup
// = serial / parallel time by input size): 81K 0.72, 186624 0.79, 419904
// 0.67, 944784 0.66, 2125764 1.02, 4190209 3.04. Crossover, the cutoff:
// 2125764 cells (1458 x 1458, @LCS_PAR_MIN).
//
// Complexity: O(na * nb) time, span O((na + nb) / T * T^2 + diagonals)
// with T = @LCS_TILE, (na + 1) * (nb + 1) * 4 bytes of heap.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sched_may_block() -> i1

  func.func private @cell(%t: !llvm.ptr, %w: i64, %i: i64, %j: i64) -> i32 {
    %r = arith.muli %i, %w : i64
    %o = arith.addi %r, %j : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    return %v : i32
  }

  func.func private @sym(%s: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %s[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  // Fills the cells of rows [i0, i1), columns [j0, j1) of the table,
  // rows from i1 - 1 down, columns from j1 - 1 down (the cells below and
  // to the right are done).
  func.func private @fill(%t: !llvm.ptr, %a: !llvm.ptr, %na: i64, %b: !llvm.ptr, %nb: i64,
                          %i0: i64, %i1: i64, %j0: i64, %j1: i64) {
    %c1 = arith.constant 1 : i64
    %z32 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %w = arith.addi %nb, %c1 : i64
    %ni = arith.subi %i1, %i0 : i64
    %nj = arith.subi %j1, %j0 : i64
    %c0 = arith.constant 0 : i64
    scf.for %ii = %c0 to %ni step %c1 : i64 {
      %i1m = arith.subi %i1, %c1 : i64
      %i = arith.subi %i1m, %ii : i64
      scf.for %jj = %c0 to %nj step %c1 : i64 {
        %j1m = arith.subi %j1, %c1 : i64
        %j = arith.subi %j1m, %jj : i64
        %edge_i = arith.cmpi eq, %i, %na : i64
        %edge_j = arith.cmpi eq, %j, %nb : i64
        %edge = arith.ori %edge_i, %edge_j : i1
        %v = scf.if %edge -> (i32) {
          scf.yield %z32 : i32
        } else {
          %ip = arith.addi %i, %c1 : i64
          %jp = arith.addi %j, %c1 : i64
          %sa = func.call @sym(%a, %i) : (!llvm.ptr, i64) -> i64
          %sb = func.call @sym(%b, %j) : (!llvm.ptr, i64) -> i64
          %same = arith.cmpi eq, %sa, %sb : i64
          %v2 = scf.if %same -> (i32) {
            %d = func.call @cell(%t, %w, %ip, %jp) : (!llvm.ptr, i64, i64, i64) -> i32
            %d1 = arith.addi %d, %one32 : i32
            scf.yield %d1 : i32
          } else {
            %down = func.call @cell(%t, %w, %ip, %j) : (!llvm.ptr, i64, i64, i64) -> i32
            %right = func.call @cell(%t, %w, %i, %jp) : (!llvm.ptr, i64, i64, i64) -> i32
            %m = arith.maxui %down, %right : i32
            scf.yield %m : i32
          }
          scf.yield %v2 : i32
        }
        %row = arith.muli %i, %w : i64
        %o = arith.addi %row, %j : i64
        %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %v, %p : i32, !llvm.ptr
      }
    }
    return
  }

  func.func @lcs_script(%a: !llvm.ptr, %na: i64, %b: !llvm.ptr, %nb: i64, %ops: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %z32 = arith.constant 0 : i32
    %one32 = arith.constant 1 : i32
    %maxcells = arith.constant 4194304 : i64
    %e2big = arith.constant -7 : i64
    %enomem = arith.constant -12 : i64
    %keep = arith.constant 0 : i8
    %del = arith.constant 1 : i8
    %ins = arith.constant 2 : i8
    %w = arith.addi %nb, %c1 : i64
    %h = arith.addi %na, %c1 : i64
    %toobig_a = arith.cmpi ugt, %h, %maxcells : i64
    %toobig_b = arith.cmpi ugt, %w, %maxcells : i64
    %toobig0 = arith.ori %toobig_a, %toobig_b : i1
    %cells = arith.muli %h, %w : i64
    %toobig1 = arith.cmpi ugt, %cells, %maxcells : i64
    %toobig = arith.ori %toobig0, %toobig1 : i1
    %r = scf.if %toobig -> (i64) {
      scf.yield %e2big : i64
    } else {
      %bytes = arith.muli %cells, %c4 : i64
      %t = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %oom = llvm.icmp "eq" %t, %null : !llvm.ptr
      %r2 = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %ncell = arith.muli %h, %w : i64
        %min = layout.constant @LCS_PAR_MIN
        %big = arith.cmpi uge, %ncell, %min : i64
        %par = scf.if %big -> (i1) {
          %mb = llvm.call @sched_may_block() : () -> i1
          scf.yield %mb : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.if %par {
          %tile = layout.constant @LCS_TILE
          %nti0 = arith.addi %h, %tile : i64
          %nti1 = arith.subi %nti0, %c1 : i64
          %nti = arith.divui %nti1, %tile : i64
          %ntj0 = arith.addi %w, %tile : i64
          %ntj1 = arith.subi %ntj0, %c1 : i64
          %ntj = arith.divui %ntj1, %tile : i64
          %nd0 = arith.addi %nti, %ntj : i64
          %nd = arith.subi %nd0, %c1 : i64
          scf.for %dd = %c0 to %nd step %c1 : i64 {
            // d from nd - 1 down to 0; tiles ti in [max(0, d - ntj + 1), min(d, nti - 1)].
            %nd1 = arith.subi %nd, %c1 : i64
            %d = arith.subi %nd1, %dd : i64
            %lo0 = arith.subi %d, %ntj : i64
            %lo1 = arith.addi %lo0, %c1 : i64
            %neg = arith.cmpi slt, %lo1, %c0 : i64
            %lo = arith.select %neg, %c0, %lo1 : i64
            %nti_m1 = arith.subi %nti, %c1 : i64
            %hi0 = arith.minsi %d, %nti_m1 : i64
            %hi = arith.addi %hi0, %c1 : i64
            work.parallel_for %lo to %hi grain %c1 {
            ^bb0(%ti: i64):
              %tj = arith.subi %d, %ti : i64
              %i0 = arith.muli %ti, %tile : i64
              %j0 = arith.muli %tj, %tile : i64
              %i1a = arith.addi %i0, %tile : i64
              %j1a = arith.addi %j0, %tile : i64
              %i1 = arith.minui %i1a, %h : i64
              %j1 = arith.minui %j1a, %w : i64
              func.call @fill(%t, %a, %na, %b, %nb, %i0, %i1, %j0, %j1) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
              work.parallel_yield
            }
          }
        } else {
          func.call @fill(%t, %a, %na, %b, %nb, %c0, %h, %c0, %w) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64) -> ()
        }
        // Walk forwards.
        %end:3 = scf.while (%i = %c0, %j = %c0, %k = %c0) : (i64, i64, i64) -> (i64, i64, i64) {
          %ma = arith.cmpi ult, %i, %na : i64
          %mb = arith.cmpi ult, %j, %nb : i64
          %more = arith.ori %ma, %mb : i1
          scf.condition(%more) %i, %j, %k : i64, i64, i64
        } do {
        ^bb0(%i: i64, %j: i64, %k: i64):
          %ma = arith.cmpi ult, %i, %na : i64
          %mb = arith.cmpi ult, %j, %nb : i64
          %both = arith.andi %ma, %mb : i1
          %same = scf.if %both -> (i1) {
            %sa = func.call @sym(%a, %i) : (!llvm.ptr, i64) -> i64
            %sb = func.call @sym(%b, %j) : (!llvm.ptr, i64) -> i64
            %e = arith.cmpi eq, %sa, %sb : i64
            scf.yield %e : i1
          } else {
            %f = arith.constant false
            scf.yield %f : i1
          }
          // Delete when b is exhausted or deleting keeps the LCS.
          %deletes = scf.if %both -> (i1) {
            %i1 = arith.addi %i, %c1 : i64
            %j1 = arith.addi %j, %c1 : i64
            %down = func.call @cell(%t, %w, %i1, %j) : (!llvm.ptr, i64, i64, i64) -> i32
            %right = func.call @cell(%t, %w, %i, %j1) : (!llvm.ptr, i64, i64, i64) -> i32
            %ge = arith.cmpi uge, %down, %right : i32
            scf.yield %ge : i1
          } else {
            scf.yield %ma : i1
          }
          %op0 = arith.select %deletes, %del, %ins : i8
          %op = arith.select %same, %keep, %op0 : i8
          %opp = llvm.getelementptr %ops[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          llvm.store %op, %opp : i8, !llvm.ptr
          %adv_i = arith.ori %same, %deletes : i1
          %tru = arith.constant true
          %not_del = arith.xori %deletes, %tru : i1
          %adv_j = arith.ori %same, %not_del : i1
          %di = arith.extui %adv_i : i1 to i64
          %dj = arith.extui %adv_j : i1 to i64
          %i2 = arith.addi %i, %di : i64
          %j2 = arith.addi %j, %dj : i64
          %k2 = arith.addi %k, %c1 : i64
          scf.yield %i2, %j2, %k2 : i64, i64, i64
        }
        llvm.call @free(%t) : (!llvm.ptr) -> ()
        scf.yield %end#2 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
