// render/rendergraph: the level schedule.  A diamond (passes 1 and 2
// after pass 0, pass 3 after both) runs 0, then 1 and 2 as one level, then
// 3 (three levels, starts 0, 1, 3, 4; pass 3 at level 2); with pass 0
// independent and a chain 3 -> 2 -> 1 -> 4 (4 also after 0) it runs 0 and
// 3 as level 0, then 2, 1, 4 (four levels: the chain is the critical
// path); kinds and arguments read back; a bad id is -EINVAL, a cycle
// -ELOOP; a 40-pass chain grows the arrays (40 levels, the last pass at
// level 39); reset reuses the graph.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @rg_new() -> !llvm.ptr
  llvm.func @rg_free(!llvm.ptr)
  llvm.func @rg_reset(!llvm.ptr)
  llvm.func @rg_add(!llvm.ptr, i64, i64) -> i64
  llvm.func @rg_dep(!llvm.ptr, i64, i64) -> i64
  llvm.func @rg_schedule(!llvm.ptr) -> i64
  llvm.func @rg_at(!llvm.ptr, i64) -> i64
  llvm.func @rg_pos(!llvm.ptr, i64) -> i64
  llvm.func @rg_levels(!llvm.ptr) -> i64
  llvm.func @rg_level_start(!llvm.ptr, i64) -> i64
  llvm.func @rg_kind(!llvm.ptr, i64) -> i64
  llvm.func @rg_arg(!llvm.ptr, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // The schedule as a base-10 number of the pass ids in order (n < 10).
  func.func private @order(%g: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %v = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.call @rg_at(%g, %i) : (!llvm.ptr, i64) -> i64
      %a10 = arith.muli %a, %c10 : i64
      %a1 = arith.addi %a10, %p : i64
      scf.yield %a1 : i64
    }
    return %v : i64
  }

  func.func @test_rendergraph() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c77 = arith.constant 77 : i64
    %einval = arith.constant -22 : i64
    %eloop = arith.constant -40 : i64
    %g = llvm.call @rg_new() : () -> !llvm.ptr
    // Diamond 0 -> {1, 2} -> 3.
    %p0 = llvm.call @rg_add(%g, %c7, %c77) : (!llvm.ptr, i64, i64) -> i64
    %p1 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %p2 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %p3 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %d0 = llvm.call @rg_dep(%g, %p0, %p1) : (!llvm.ptr, i64, i64) -> i64
    %d1 = llvm.call @rg_dep(%g, %p0, %p2) : (!llvm.ptr, i64, i64) -> i64
    %d2 = llvm.call @rg_dep(%g, %p1, %p3) : (!llvm.ptr, i64, i64) -> i64
    %d3 = llvm.call @rg_dep(%g, %p2, %p3) : (!llvm.ptr, i64, i64) -> i64
    %n1 = llvm.call @rg_schedule(%g) : (!llvm.ptr) -> i64
    %o1 = func.call @order(%g, %n1) : (!llvm.ptr, i64) -> i64
    %want1 = arith.constant 123 : i64
    %e1 = func.call @t_expect_eq(%c0, %n1, %c4, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = func.call @t_expect_eq(%e1, %o1, %want1, %c2) : (i64, i64, i64, i64) -> i64
    %pos3 = llvm.call @rg_pos(%g, %p3) : (!llvm.ptr, i64) -> i64
    %e3a = func.call @t_expect_eq(%e2, %pos3, %c2, %c3) : (i64, i64, i64, i64) -> i64
    // Levels {0}, {1, 2}, {3}: starts 0, 1, 3 and the end 4, encoded as
    // 10-based digits 0134.
    %nl1 = llvm.call @rg_levels(%g) : (!llvm.ptr) -> i64
    %ls0 = llvm.call @rg_level_start(%g, %c0) : (!llvm.ptr, i64) -> i64
    %ls1 = llvm.call @rg_level_start(%g, %c1) : (!llvm.ptr, i64) -> i64
    %ls2 = llvm.call @rg_level_start(%g, %c2) : (!llvm.ptr, i64) -> i64
    %ls3 = llvm.call @rg_level_start(%g, %c3) : (!llvm.ptr, i64) -> i64
    %l0a = arith.muli %ls0, %c10 : i64
    %l1a = arith.addi %l0a, %ls1 : i64
    %l1b = arith.muli %l1a, %c10 : i64
    %l2a = arith.addi %l1b, %ls2 : i64
    %l2b = arith.muli %l2a, %c10 : i64
    %lsv = arith.addi %l2b, %ls3 : i64
    %want_ls = arith.constant 134 : i64
    %e3b = func.call @t_expect_eq(%e3a, %nl1, %c3, %c3) : (i64, i64, i64, i64) -> i64
    %c13 = arith.constant 13 : i64
    %e3 = func.call @t_expect_eq(%e3b, %lsv, %want_ls, %c13) : (i64, i64, i64, i64) -> i64
    %k0 = llvm.call @rg_kind(%g, %p0) : (!llvm.ptr, i64) -> i64
    %a0 = llvm.call @rg_arg(%g, %p0) : (!llvm.ptr, i64) -> i64
    %e4 = func.call @t_expect_eq(%e3, %k0, %c7, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = func.call @t_expect_eq(%e4, %a0, %c77, %c5) : (i64, i64, i64, i64) -> i64
    // Reset: pass 0 independent, chain 3 -> 2 -> 1 -> 4, 0 before 4.
    llvm.call @rg_reset(%g) : (!llvm.ptr) -> ()
    %q0 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %q1 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %q2 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %q3 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %q4 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %f0 = llvm.call @rg_dep(%g, %q3, %q2) : (!llvm.ptr, i64, i64) -> i64
    %f1 = llvm.call @rg_dep(%g, %q2, %q1) : (!llvm.ptr, i64, i64) -> i64
    %f2 = llvm.call @rg_dep(%g, %q1, %q4) : (!llvm.ptr, i64, i64) -> i64
    %f3 = llvm.call @rg_dep(%g, %q0, %q4) : (!llvm.ptr, i64, i64) -> i64
    %n2 = llvm.call @rg_schedule(%g) : (!llvm.ptr) -> i64
    %o2 = func.call @order(%g, %n2) : (!llvm.ptr, i64) -> i64
    // Level 0: 0 and 3 (id order); 3 readies 2, then 1, then 4.
    %want2 = arith.constant 3214 : i64
    %e6 = func.call @t_expect_eq(%e5, %n2, %c5, %c6) : (i64, i64, i64, i64) -> i64
    %e7a = func.call @t_expect_eq(%e6, %o2, %want2, %c7) : (i64, i64, i64, i64) -> i64
    %nl2 = llvm.call @rg_levels(%g) : (!llvm.ptr) -> i64
    %pq4 = llvm.call @rg_pos(%g, %q4) : (!llvm.ptr, i64) -> i64
    %e7b = func.call @t_expect_eq(%e7a, %nl2, %c4, %c7) : (i64, i64, i64, i64) -> i64
    %e7 = func.call @t_expect_eq(%e7b, %pq4, %c3, %c7) : (i64, i64, i64, i64) -> i64
    // A bad id, then a two-pass cycle.
    %b0 = llvm.call @rg_dep(%g, %c5, %c0) : (!llvm.ptr, i64, i64) -> i64
    %e8 = func.call @t_expect_eq(%e7, %b0, %einval, %c8) : (i64, i64, i64, i64) -> i64
    llvm.call @rg_reset(%g) : (!llvm.ptr) -> ()
    %r0 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %r1 = llvm.call @rg_add(%g, %c1, %c0) : (!llvm.ptr, i64, i64) -> i64
    %h0 = llvm.call @rg_dep(%g, %r0, %r1) : (!llvm.ptr, i64, i64) -> i64
    %h1 = llvm.call @rg_dep(%g, %r1, %r0) : (!llvm.ptr, i64, i64) -> i64
    %n3 = llvm.call @rg_schedule(%g) : (!llvm.ptr) -> i64
    %e9 = func.call @t_expect_eq(%e8, %n3, %eloop, %c9) : (i64, i64, i64, i64) -> i64
    // Growth: 40 passes in a chain 0 -> 1 -> ... -> 39.
    llvm.call @rg_reset(%g) : (!llvm.ptr) -> ()
    %c40 = arith.constant 40 : i64
    %bad = scf.for %i = %c0 to %c40 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = llvm.call @rg_add(%g, %c1, %i) : (!llvm.ptr, i64, i64) -> i64
      %first = arith.cmpi eq, %i, %c0 : i64
      %d = scf.if %first -> (i64) {
        scf.yield %c0 : i64
      } else {
        %prev = arith.subi %i, %c1 : i64
        %r = llvm.call @rg_dep(%g, %prev, %p) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %r : i64
      }
      %ne = arith.cmpi ne, %p, %i : i64
      %ne2 = arith.cmpi ne, %d, %c0 : i64
      %b = arith.ori %ne, %ne2 : i1
      %b64 = arith.extui %b : i1 to i64
      %acc1 = arith.addi %acc, %b64 : i64
      scf.yield %acc1 : i64
    }
    %n4 = llvm.call @rg_schedule(%g) : (!llvm.ptr) -> i64
    %c39 = arith.constant 39 : i64
    %last = llvm.call @rg_at(%g, %c39) : (!llvm.ptr, i64) -> i64
    %e10 = func.call @t_expect_eq(%e9, %bad, %c0, %c10) : (i64, i64, i64, i64) -> i64
    %e11 = func.call @t_expect_eq(%e10, %n4, %c40, %c11) : (i64, i64, i64, i64) -> i64
    %e12a = func.call @t_expect_eq(%e11, %last, %c39, %c12) : (i64, i64, i64, i64) -> i64
    %nl4 = llvm.call @rg_levels(%g) : (!llvm.ptr) -> i64
    %pl = llvm.call @rg_pos(%g, %c39) : (!llvm.ptr, i64) -> i64
    %e12b = func.call @t_expect_eq(%e12a, %nl4, %c40, %c12) : (i64, i64, i64, i64) -> i64
    %e12 = func.call @t_expect_eq(%e12b, %pl, %c39, %c12) : (i64, i64, i64, i64) -> i64
    llvm.call @rg_free(%g) : (!llvm.ptr) -> ()
    return %e12 : i64
  }
}
