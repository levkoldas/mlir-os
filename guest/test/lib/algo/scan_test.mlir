// Prefix-sum tests.
//
// test_scan_known: 1..8 inclusive gives triangular numbers, exclusive the
//   shifted sequence; n = 0 leaves memory alone and returns 0.
// test_scan_random: 200 random arrays (length 0..5000, values with full
//   64-bit range so sums wrap) scanned both ways against a reference loop
//   over a copy.
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @scan_inclusive_i64(!llvm.ptr, i64) -> i64
  llvm.func @scan_exclusive_i64(!llvm.ptr, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func @test_scan_known() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c36 = arith.constant 36 : i64
    %c77 = arith.constant 77 : i64
    %t = arith.constant true
    %a = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    %b = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c8 step %c1 : i64 {
      %v = arith.addi %i, %c1 : i64
      %qa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %qa : i64, !llvm.ptr
      %qb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %v, %qb : i64, !llvm.ptr
    }
    %ta = llvm.call @scan_inclusive_i64(%a, %c8) : (!llvm.ptr, i64) -> i64
    %tb = llvm.call @scan_exclusive_i64(%b, %c8) : (!llvm.ptr, i64) -> i64
    // a[i] = (i+1)(i+2)/2, b[i] = i(i+1)/2
    %okv = scf.for %i = %c0 to %c8 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
      %i1 = arith.addi %i, %c1 : i64
      %i2 = arith.addi %i, %c2 : i64
      %m1 = arith.muli %i1, %i2 : i64
      %wa = arith.shrui %m1, %c1 : i64
      %m0 = arith.muli %i, %i1 : i64
      %wb = arith.shrui %m0, %c1 : i64
      %qa = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %va = llvm.load %qa : !llvm.ptr -> i64
      %qb = llvm.getelementptr %b[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %vb = llvm.load %qb : !llvm.ptr -> i64
      %ea = arith.cmpi eq, %va, %wa : i64
      %eb = arith.cmpi eq, %vb, %wb : i64
      %e = arith.andi %ea, %eb : i1
      %ok1 = arith.andi %ok, %e : i1
      scf.yield %ok1 : i1
    }
    llvm.store %c77, %a : i64, !llvm.ptr
    %z1 = llvm.call @scan_inclusive_i64(%a, %c0) : (!llvm.ptr, i64) -> i64
    %z2 = llvm.call @scan_exclusive_i64(%a, %c0) : (!llvm.ptr, i64) -> i64
    %a0 = llvm.load %a : !llvm.ptr -> i64
    %k1 = arith.cmpi eq, %ta, %c36 : i64
    %k2 = arith.cmpi eq, %tb, %c36 : i64
    %k4a = arith.cmpi eq, %z1, %c0 : i64
    %k4b = arith.cmpi eq, %z2, %c0 : i64
    %k4c = arith.cmpi eq, %a0, %c77 : i64
    %k4ab = arith.andi %k4a, %k4b : i1
    %k4 = arith.andi %k4ab, %k4c : i1
    %e1 = func.call @t_expect(%c0, %k1, %c1) : (i64, i1, i64) -> i64
    %e2 = func.call @t_expect(%e1, %k2, %c2) : (i64, i1, i64) -> i64
    %e3 = func.call @t_expect(%e2, %okv, %c3) : (i64, i1, i64) -> i64
    %e4 = func.call @t_expect(%e3, %k4, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  func.func private @xorshift(%x: i64) -> i64 {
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

  func.func @test_scan_random() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c5001 = arith.constant 5001 : i64
    %trials = arith.constant 200 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %c5001, %c8 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %inc = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %exc = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %src, %null : !llvm.ptr
    %n2 = llvm.icmp "eq" %inc, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %exc, %null : !llvm.ptr
    %o1 = arith.ori %n1, %n2 : i1
    %anynull = arith.ori %o1, %n3 : i1
    %r = scf.if %anynull -> (i64) {
      %e = arith.constant 100 : i64
      scf.yield %e : i64
    } else {
      %seed = arith.constant 1181783497276652981 : i64
      %res:2 = scf.for %k = %c0 to %trials step %c1 iter_args(%x = %seed, %err = %c0) -> (i64, i64) : i64 {
        %x1 = func.call @xorshift(%x) : (i64) -> i64
        %n = arith.remui %x1, %c5001 : i64
        %x2 = scf.for %i = %c0 to %n step %c1 iter_args(%y = %x1) -> (i64) : i64 {
          %yn = func.call @xorshift(%y) : (i64) -> i64
          %q = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %yn, %q : i64, !llvm.ptr
          scf.yield %yn : i64
        }
        %nb = arith.muli %n, %c8 : i64
        %d1 = llvm.call @memcpy(%inc, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %d2 = llvm.call @memcpy(%exc, %src, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %ti = llvm.call @scan_inclusive_i64(%inc, %n) : (!llvm.ptr, i64) -> i64
        %te = llvm.call @scan_exclusive_i64(%exc, %n) : (!llvm.ptr, i64) -> i64
        %t = arith.constant true
        %chk:2 = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0, %ok = %t) -> (i64, i1) : i64 {
          %qs = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %qs : !llvm.ptr -> i64
          %qe = llvm.getelementptr %exc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ve = llvm.load %qe : !llvm.ptr -> i64
          %acc1 = arith.addi %acc, %v : i64
          %qi = llvm.getelementptr %inc[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %vi = llvm.load %qi : !llvm.ptr -> i64
          %ee = arith.cmpi eq, %ve, %acc : i64
          %ei = arith.cmpi eq, %vi, %acc1 : i64
          %both = arith.andi %ee, %ei : i1
          %ok1 = arith.andi %ok, %both : i1
          scf.yield %acc1, %ok1 : i64, i1
        }
        %kt1 = arith.cmpi eq, %ti, %chk#0 : i64
        %kt2 = arith.cmpi eq, %te, %chk#0 : i64
        %kt = arith.andi %kt1, %kt2 : i1
        // Code: 4 * trial + 1 (elements) or + 2 (totals).
        %k4 = arith.muli %k, %c4 : i64
        %ce = arith.addi %k4, %c1 : i64
        %ct = arith.addi %k4, %c2 : i64
        %e1 = func.call @t_expect(%err, %chk#1, %ce) : (i64, i1, i64) -> i64
        %e2 = func.call @t_expect(%e1, %kt, %ct) : (i64, i1, i64) -> i64
        scf.yield %x2, %e2 : i64, i64
      }
      scf.yield %res#1 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%inc) : (!llvm.ptr) -> ()
    llvm.call @free(%exc) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
