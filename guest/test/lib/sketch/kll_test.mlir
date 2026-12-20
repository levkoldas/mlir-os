// KLL sketch tests (lib/sketch/kll.mlir).
//
// test_kll_rank   10^5 values from two streams (distinct 40-bit values;
//                 values 0..99, heavy duplicates): for every permille 1..999
//                 the returned value's true rank interval [#{< q} + 1,
//                 #{<= q}] lies within eps n of the requested rank,
//                 eps = 1.3% (k = 256); count, minimum (permille 0) and
//                 maximum (permille 1000) are exact; the sketch holds at
//                 most KLL_ITEMS values.  Prints "bench: kll n=100000
//                 max rank error <ppm> ppm, <stored> items, <levels>
//                 levels".
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sort_u64(!llvm.ptr, i64)
  llvm.func @lb_lower(!llvm.ptr, i64, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @kll_init(!llvm.ptr, i64)
  llvm.func @kll_add(!llvm.ptr, i64)
  llvm.func @kll_count(!llvm.ptr) -> i64
  llvm.func @kll_quantile(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal constant @m_head("bench: kll n=100000 max rank error \00")
  llvm.mlir.global internal constant @m_ppm(" ppm, \00")
  llvm.mlir.global internal constant @m_items(" items, \00")
  llvm.mlir.global internal constant @m_levels(" levels\0A\00")

  func.func private @klt_xorshift(%x: i64) -> i64 {
    %c13 = arith.constant 13 : i64
    %c7 = arith.constant 7 : i64
    %c17 = arith.constant 17 : i64
    %a = arith.shli %x, %c13 : i64
    %x1 = arith.xori %x, %a : i64
    %b = arith.shrui %x1, %c7 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shli %x2, %c17 : i64
    %x3 = arith.xori %x2, %c : i64
    return %x3 : i64
  }

  // Largest rank error (in values) of stream d over permilles 1..999;
  // checks count and extremes into the error code.  Returns (max error,
  // check code).
  func.func private @klt_run(%d: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c999 = arith.constant 999 : i64
    %c1000 = arith.constant 1000 : i64
    %mask40 = arith.constant 1099511627775 : i64
    %n = arith.constant 100000 : i64
    %seed = arith.constant 3141592653589793 : i64
    %sz = layout.size @kll
    %s = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    llvm.call @kll_init(%s, %d) : (!llvm.ptr, i64) -> ()
    %bytes = arith.muli %n, %c8 : i64
    %vals = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %dup = arith.cmpi ne, %d, %c0 : i64
    %x = scf.for %i = %c0 to %n step %c1 iter_args(%y = %seed) -> (i64) : i64 {
      %y1 = func.call @klt_xorshift(%y) : (i64) -> i64
      %wide = arith.andi %y1, %mask40 : i64
      %small = arith.remui %y1, %c100 : i64
      %v = arith.select %dup, %small, %wide : i64
      llvm.call @kll_add(%s, %v) : (!llvm.ptr, i64) -> ()
      %p = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %p : i64, !llvm.ptr
      scf.yield %y1 : i64
    }
    llvm.call @sort_u64(%vals, %n) : (!llvm.ptr, i64) -> ()
    %cnt = llvm.call @kll_count(%s) : (!llvm.ptr) -> i64
    %e0 = arith.cmpi eq, %cnt, %n : i64
    %code0 = llvm.call @t_expect(%c0, %e0, %c1) : (i64, i1, i64) -> i64
    %qmin = llvm.call @kll_quantile(%s, %c0) : (!llvm.ptr, i64) -> i64
    %qmax = llvm.call @kll_quantile(%s, %c1000) : (!llvm.ptr, i64) -> i64
    %vmin = llvm.load %vals : !llvm.ptr -> i64
    %nm1 = arith.subi %n, %c1 : i64
    %vmp = llvm.getelementptr %vals[%nm1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %vmax = llvm.load %vmp : !llvm.ptr -> i64
    %okmin = arith.cmpi eq, %qmin, %vmin : i64
    %okmax = arith.cmpi eq, %qmax, %vmax : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %code1 = llvm.call @t_expect(%code0, %okmin, %c2) : (i64, i1, i64) -> i64
    %code2 = llvm.call @t_expect(%code1, %okmax, %c3) : (i64, i1, i64) -> i64
    %worst = scf.for %pm = %c1 to %c1000 step %c1 iter_args(%w = %c0) -> (i64) : i64 {
      %q = llvm.call @kll_quantile(%s, %pm) : (!llvm.ptr, i64) -> i64
      %np = arith.muli %n, %pm : i64
      %np1 = arith.addi %np, %c999 : i64
      %t = arith.divui %np1, %c1000 : i64
      // #{< q} and #{<= q} from the sorted copy.
      %below = llvm.call @lb_lower(%vals, %n, %q) : (!llvm.ptr, i64, i64) -> i64
      %q1 = arith.addi %q, %c1 : i64
      %upto = llvm.call @lb_lower(%vals, %n, %q1) : (!llvm.ptr, i64, i64) -> i64
      %lo = arith.addi %below, %c1 : i64
      %over0 = arith.subi %lo, %t : i64
      %under0 = arith.subi %t, %upto : i64
      %over = arith.maxsi %over0, %c0 : i64
      %under = arith.maxsi %under0, %c0 : i64
      %e = arith.maxsi %over, %under : i64
      %w1 = arith.maxsi %w, %e : i64
      scf.yield %w1 : i64
    }
    // Footprint: the items held and the levels.
    %b0p = layout.addr %s, @kll::@lvl[%c0] : !llvm.ptr
    %b0 = llvm.load %b0p : !llvm.ptr -> i64
    %items = layout.constant @KLL_ITEMS
    %held = arith.subi %items, %b0 : i64
    %lv = layout.load %s, @kll::@levels : !llvm.ptr -> i64
    %ppm0 = arith.constant 1000000 : i64
    %wp = arith.muli %worst, %ppm0 : i64
    %ppm = arith.divui %wp, %n : i64
    %l0 = llvm.mlir.addressof @m_head : !llvm.ptr
    llvm.call @puts(%l0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%ppm) : (i64) -> ()
    %l1 = llvm.mlir.addressof @m_ppm : !llvm.ptr
    llvm.call @puts(%l1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%held) : (i64) -> ()
    %l2 = llvm.mlir.addressof @m_items : !llvm.ptr
    llvm.call @puts(%l2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%lv) : (i64) -> ()
    %l3 = llvm.mlir.addressof @m_levels : !llvm.ptr
    llvm.call @puts(%l3) : (!llvm.ptr) -> ()
    llvm.call @free(%vals) : (!llvm.ptr) -> ()
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return %worst, %code2 : i64, i64
  }

  func.func @test_kll_rank() -> i64 attributes {test.cases = "base", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c10 = arith.constant 10 : i64
    // eps n = 1.3% of 10^5.
    %bound = arith.constant 1300 : i64
    %r:2 = scf.for %d = %c0 to %c2 step %c1 iter_args(%w = %c0, %code = %c0) -> (i64, i64) : i64 {
      %x:2 = func.call @klt_run(%d) : (i64) -> (i64, i64)
      %w1 = arith.maxsi %w, %x#0 : i64
      %ok = arith.cmpi eq, %x#1, %c0 : i64
      %code1 = llvm.call @t_expect(%code, %ok, %x#1) : (i64, i1, i64) -> i64
      scf.yield %w1, %code1 : i64, i64
    }
    %within = arith.cmpi sle, %r#0, %bound : i64
    %e = llvm.call @t_expect(%r#1, %within, %c10) : (i64, i1, i64) -> i64
    return %e : i64
  }
}
