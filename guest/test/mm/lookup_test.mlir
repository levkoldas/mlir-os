// O(1) allocator lookups (guest/mm/slab.mlir sc_for_size, guest/mm/phys.mlir
// phys_node_of).
//
// test_mm_lookups: sc_for_size(n) is the smallest class with sc_size >= n
// for every n in 1..2048; phys_node_of agrees with the SRAT
// (acpi_mem_node) on every 64 KiB step below phys_limit.  Then cycles per
// call, best of 5 rounds, printed as "bench: <op> <scan> -> <O(1)>
// cycles/call": sc_for_size against the linear class scan over 1..2048,
// phys_node_of against acpi_mem_node over 4096 page addresses.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @sc_size(i64) -> i64
  llvm.func @sc_for_size(i64) -> i64
  llvm.func @phys_node_of(i64) -> i64
  llvm.func @phys_limit() -> i64
  llvm.func @acpi_mem_node(i64) -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_sc("bench: sc_for_size \00")
  llvm.mlir.global internal constant @m_node("bench: phys_node_of \00")
  llvm.mlir.global internal constant @m_arrow(" -> \00")
  llvm.mlir.global internal constant @m_unit(" cycles/call\0A\00")

  // The former linear scan: smallest class with sc_size >= n.
  func.func private @ref_class(%n: i64) -> i64 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.while (%c = %c0) : (i64) -> i64 {
      %s = llvm.call @sc_size(%c) : (i64) -> i64
      %small = arith.cmpi ult, %s, %n : i64
      scf.condition(%small) %c : i64
    } do {
    ^bb0(%c: i64):
      %c2 = arith.addi %c, %c1 : i64
      scf.yield %c2 : i64
    }
    return %r : i64
  }

  func.func private @put_cents(%v: i64) {
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c48 = arith.constant 48 : i64
    %q = arith.divui %v, %c100 : i64
    %r = arith.remui %v, %c100 : i64
    llvm.call @putu64(%q) : (i64) -> ()
    %dot = arith.constant 46 : i8
    llvm.call @putc(%dot) : (i8) -> ()
    %t = arith.divui %r, %c10 : i64
    %o = arith.remui %r, %c10 : i64
    %t48 = arith.addi %t, %c48 : i64
    %o48 = arith.addi %o, %c48 : i64
    %t8 = arith.trunci %t48 : i64 to i8
    %o8 = arith.trunci %o48 : i64 to i8
    llvm.call @putc(%t8) : (i8) -> ()
    llvm.call @putc(%o8) : (i8) -> ()
    return
  }
  func.func private @report(%msg: !llvm.ptr, %ref: i64, %new: i64, %n: i64) {
    %c100 = arith.constant 100 : i64
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %r100 = arith.muli %ref, %c100 : i64
    %rc = arith.divui %r100, %n : i64
    func.call @put_cents(%rc) : (i64) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    llvm.call @puts(%ma) : (!llvm.ptr) -> ()
    %n100 = arith.muli %new, %c100 : i64
    %nc = arith.divui %n100, %n : i64
    func.call @put_cents(%nc) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return
  }

  func.func @test_mm_lookups() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c2049 = arith.constant 2049 : i64
    %max = arith.constant 9223372036854775807 : i64
    %r0 = scf.for %n = %c1 to %c2049 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %a = llvm.call @sc_for_size(%n) : (i64) -> i64
      %b = func.call @ref_class(%n) : (i64) -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %r = llvm.call @t_expect(%acc, %eq, %c1) : (i64, i1, i64) -> i64
      scf.yield %r : i64
    }
    %lim = llvm.call @phys_limit() : () -> i64
    %step = arith.constant 65536 : i64
    %r1 = scf.for %pa = %c0 to %lim step %step iter_args(%acc = %r0) -> (i64) : i64 {
      %a = llvm.call @phys_node_of(%pa) : (i64) -> i64
      %b = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
      %eq = arith.cmpi eq, %a, %b : i64
      %r = llvm.call @t_expect(%acc, %eq, %c2) : (i64, i1, i64) -> i64
      scf.yield %r : i64
    }
    // 4096 page addresses spread over the managed range.
    %npages = arith.constant 4096 : i64
    %c12 = arith.constant 12 : i64
    %limp = arith.shrui %lim, %c12 : i64
    %stride0 = arith.divui %limp, %npages : i64
    %stride1 = arith.maxui %stride0, %c1 : i64
    %pstride = arith.shli %stride1, %c12 : i64
    %t:5 = scf.for %i = %c0 to %c5 step %c1 iter_args(%s0 = %max, %s1 = %max, %n0 = %max, %n1 = %max, %chk = %c0) -> (i64, i64, i64, i64, i64) : i64 {
      %a0 = native.rdtsc
      %x0 = scf.for %n = %c1 to %c2049 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %v = func.call @ref_class(%n) : (i64) -> i64
        %s = arith.addi %acc, %v : i64
        scf.yield %s : i64
      }
      %a1 = native.rdtsc
      %x1 = scf.for %n = %c1 to %c2049 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %v = llvm.call @sc_for_size(%n) : (i64) -> i64
        %s = arith.addi %acc, %v : i64
        scf.yield %s : i64
      }
      %a2 = native.rdtsc
      %x2 = scf.for %k = %c0 to %npages step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %pa = arith.muli %k, %pstride : i64
        %v = llvm.call @acpi_mem_node(%pa) : (i64) -> i64
        %s = arith.addi %acc, %v : i64
        scf.yield %s : i64
      }
      %a3 = native.rdtsc
      %x3 = scf.for %k = %c0 to %npages step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %pa = arith.muli %k, %pstride : i64
        %v = llvm.call @phys_node_of(%pa) : (i64) -> i64
        %s = arith.addi %acc, %v : i64
        scf.yield %s : i64
      }
      %a4 = native.rdtsc
      %d0 = arith.subi %a1, %a0 : i64
      %d1 = arith.subi %a2, %a1 : i64
      %d2 = arith.subi %a3, %a2 : i64
      %d3 = arith.subi %a4, %a3 : i64
      %m0 = arith.minui %s0, %d0 : i64
      %m1 = arith.minui %s1, %d1 : i64
      %m2 = arith.minui %n0, %d2 : i64
      %m3 = arith.minui %n1, %d3 : i64
      // Both sides of each pair agree, so the differences sum to 0.
      %e0 = arith.subi %x0, %x1 : i64
      %e1 = arith.subi %x2, %x3 : i64
      %e = arith.ori %e0, %e1 : i64
      %chk1 = arith.ori %chk, %e : i64
      scf.yield %m0, %m1, %m2, %m3, %chk1 : i64, i64, i64, i64, i64
    }
    %same = arith.cmpi eq, %t#4, %c0 : i64
    %r2 = llvm.call @t_expect(%r1, %same, %c3) : (i64, i1, i64) -> i64
    %ms = llvm.mlir.addressof @m_sc : !llvm.ptr
    %c2048 = arith.constant 2048 : i64
    func.call @report(%ms, %t#0, %t#1, %c2048) : (!llvm.ptr, i64, i64, i64) -> ()
    %mn = llvm.mlir.addressof @m_node : !llvm.ptr
    func.call @report(%mn, %t#2, %t#3, %npages) : (!llvm.ptr, i64, i64, i64) -> ()
    return %r2 : i64
  }
}
