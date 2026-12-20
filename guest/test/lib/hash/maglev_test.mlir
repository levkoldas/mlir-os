// Maglev lookup tables (lib/hash/maglev.mlir).
//
// test_maglev_prime: m = 65537 (the paper's table size) over 10 backends:
//   every entry names a backend, each backend owns 6553 or 6554 entries;
//   adding an 11th backend moves at most twice the ideal m / 11 entries
//   (Maglev's minimal disruption; a modulo table would move ~10/11 of
//   them), and the same seed gives the same table.
// test_maglev_args: m that is neither prime nor a power of two, n = 0 and
//   m < n are refused with -EINVAL.
module {
  llvm.func @maglev_fill(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_maglev_prime() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %m = arith.constant 65537 : i64
    %seed = arith.constant 7 : i64
    %bytes = arith.muli %m, %c2 : i64
    %t10 = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %t11 = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %again = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %cnt = llvm.call @alloc_zeroed(%c8) : (i64) -> !llvm.ptr
    %c88 = arith.constant 88 : i64
    %counts = llvm.call @alloc_zeroed(%c88) : (i64) -> !llvm.ptr
    %r0 = llvm.call @maglev_fill(%t10, %m, %c10, %seed) : (!llvm.ptr, i64, i64, i64) -> i64
    %r1 = llvm.call @maglev_fill(%t11, %m, %c11, %seed) : (!llvm.ptr, i64, i64, i64) -> i64
    %r2 = llvm.call @maglev_fill(%again, %m, %c10, %seed) : (!llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %c0, %c2) : (i64, i64, i64, i64) -> i64
    %c3 = arith.constant 3 : i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %c0, %c3) : (i64, i64, i64, i64) -> i64
    %res:3 = scf.for %i = %c0 to %m step %c1 iter_args(%bad = %c0, %moved = %c0, %diff = %c0) -> (i64, i64, i64) : i64 {
      %p = llvm.getelementptr %t10[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = llvm.load %p : !llvm.ptr -> i16
      %v = arith.extui %v16 : i16 to i64
      %q = llvm.getelementptr %t11[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %w16 = llvm.load %q : !llvm.ptr -> i16
      %w = arith.extui %w16 : i16 to i64
      %s = llvm.getelementptr %again[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %x16 = llvm.load %s : !llvm.ptr -> i16
      %x = arith.extui %x16 : i16 to i64
      %inr = arith.cmpi ult, %v, %c10 : i64
      %inr11 = arith.cmpi ult, %w, %c11 : i64
      %ok = arith.andi %inr, %inr11 : i1
      %b = arith.select %ok, %bad, %c1 : i64
      scf.if %inr {
        %cp = llvm.getelementptr %counts[%v] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %n = llvm.load %cp : !llvm.ptr -> i64
        %n1 = arith.addi %n, %c1 : i64
        llvm.store %n1, %cp : i64, !llvm.ptr
      }
      %mv = arith.cmpi ne, %v, %w : i64
      %mi = arith.extui %mv : i1 to i64
      %m2 = arith.addi %moved, %mi : i64
      %df = arith.cmpi ne, %v, %x : i64
      %di = arith.extui %df : i1 to i64
      %d2 = arith.addi %diff, %di : i64
      scf.yield %b, %m2, %d2 : i64, i64, i64
    }
    %c4 = arith.constant 4 : i64
    %a3 = func.call @t_expect_eq(%a2, %res#0, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %lo = arith.constant 6553 : i64
    %hi = arith.constant 6554 : i64
    %a4 = scf.for %b = %c0 to %c10 step %c1 iter_args(%acc = %a3) -> (i64) : i64 {
      %cp = llvm.getelementptr %counts[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %n = llvm.load %cp : !llvm.ptr -> i64
      %ge = arith.cmpi uge, %n, %lo : i64
      %le = arith.cmpi ule, %n, %hi : i64
      %okb = arith.andi %ge, %le : i1
      %c5 = arith.constant 5 : i64
      %y = func.call @t_expect(%acc, %okb, %c5) : (i64, i1, i64) -> i64
      scf.yield %y : i64
    }
    // Ideal disruption m / 11 = 5958 entries.
    %limit = arith.constant 11916 : i64
    %few = arith.cmpi ule, %res#1, %limit : i64
    %c6 = arith.constant 6 : i64
    %a5 = func.call @t_expect(%a4, %few, %c6) : (i64, i1, i64) -> i64
    %c7 = arith.constant 7 : i64
    %a6 = func.call @t_expect_eq(%a5, %res#2, %c0, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @free(%t10) : (!llvm.ptr) -> ()
    llvm.call @free(%t11) : (!llvm.ptr) -> ()
    llvm.call @free(%again) : (!llvm.ptr) -> ()
    llvm.call @free(%cnt) : (!llvm.ptr) -> ()
    llvm.call @free(%counts) : (!llvm.ptr) -> ()
    return %a6 : i64
  }

  func.func @test_maglev_args() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c100 = arith.constant 100 : i64
    %einval = arith.constant -22 : i64
    %c128 = arith.constant 128 : i64
    %t = llvm.alloca %c128 x i16 : (i64) -> !llvm.ptr
    %r0 = llvm.call @maglev_fill(%t, %c100, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a0 = func.call @t_expect_eq(%c0, %r0, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %r1 = llvm.call @maglev_fill(%t, %c128, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a1 = func.call @t_expect_eq(%a0, %r1, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %r2 = llvm.call @maglev_fill(%t, %c2, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a2 = func.call @t_expect_eq(%a1, %r2, %einval, %c3) : (i64, i64, i64, i64) -> i64
    // 128 entries, 1 backend: all 0.
    %r3 = llvm.call @maglev_fill(%t, %c128, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %r3, %c0, %c4) : (i64, i64, i64, i64) -> i64
    %a4 = scf.for %i = %c0 to %c128 step %c1 iter_args(%acc = %a3) -> (i64) : i64 {
      %p = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = llvm.load %p : !llvm.ptr -> i16
      %v = arith.extui %v16 : i16 to i64
      %c5 = arith.constant 5 : i64
      %y = func.call @t_expect_eq(%acc, %v, %c0, %c5) : (i64, i64, i64, i64) -> i64
      scf.yield %y : i64
    }
    return %a4 : i64
  }
}
