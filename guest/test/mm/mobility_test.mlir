// Mobility grouping (guest/mm/phys.mlir).
//
// test_phys_mobility: 64 unmovable and 64 movable single pages allocated
// alternately never share a 2 MiB pageblock (without grouping, alternate
// order-0 allocations split from one block sit side by side), and the
// pageblock census counts MOVABLE pageblocks once movable pages exist.
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @phys_alloc(i64, i64) -> !llvm.ptr
  llvm.func @phys_alloc_movable(i64, i64, i64) -> !llvm.ptr
  llvm.func @phys_free(!llvm.ptr)
  llvm.func @phys_stat(i64) -> i64

  func.func @test_phys_mobility() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c21 = arith.constant 21 : i64
    %n = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %u = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %m = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %allok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
      %a = llvm.call @phys_alloc(%c0, %c0) : (i64, i64) -> !llvm.ptr
      %b = llvm.call @phys_alloc_movable(%c0, %c0, %c0) : (i64, i64, i64) -> !llvm.ptr
      %up = llvm.getelementptr %u[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %mp = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %a, %up : !llvm.ptr, !llvm.ptr
      llvm.store %b, %mp : !llvm.ptr, !llvm.ptr
      %an = llvm.icmp "ne" %a, %z : !llvm.ptr
      %bn = llvm.icmp "ne" %b, %z : !llvm.ptr
      %both = arith.andi %an, %bn : i1
      %v = arith.select %both, %acc, %c0 : i64
      scf.yield %v : i64
    }
    %got = arith.cmpi eq, %allok, %c1 : i64
    %e1 = llvm.call @t_expect(%c0, %got, %c1) : (i64, i1, i64) -> i64
    // No pageblock holds both kinds.
    %true = arith.constant true
    %disjoint = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %true) -> (i1) : i64 {
      %up = llvm.getelementptr %u[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %a = llvm.load %up : !llvm.ptr -> !llvm.ptr
      %ai = llvm.ptrtoint %a : !llvm.ptr to i64
      %apb = arith.shrui %ai, %c21 : i64
      %row = scf.for %j = %c0 to %n step %c1 iter_args(%acc2 = %acc) -> (i1) : i64 {
        %mp = llvm.getelementptr %m[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %b = llvm.load %mp : !llvm.ptr -> !llvm.ptr
        %bi = llvm.ptrtoint %b : !llvm.ptr to i64
        %bpb = arith.shrui %bi, %c21 : i64
        %same = arith.cmpi eq, %apb, %bpb : i64
        %diff = arith.xori %same, %true : i1
        %r = arith.andi %acc2, %diff : i1
        scf.yield %r : i1
      }
      scf.yield %row : i1
    }
    %e2 = llvm.call @t_expect(%e1, %disjoint, %c2) : (i64, i1, i64) -> i64
    %movpb = llvm.call @phys_stat(%c2) : (i64) -> i64
    %some = arith.cmpi ugt, %movpb, %c0 : i64
    %e3 = llvm.call @t_expect(%e2, %some, %c3) : (i64, i1, i64) -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %up = llvm.getelementptr %u[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %mp = llvm.getelementptr %m[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %a = llvm.load %up : !llvm.ptr -> !llvm.ptr
      %b = llvm.load %mp : !llvm.ptr -> !llvm.ptr
      llvm.call @phys_free(%a) : (!llvm.ptr) -> ()
      llvm.call @phys_free(%b) : (!llvm.ptr) -> ()
    }
    return %e3 : i64
  }
}
