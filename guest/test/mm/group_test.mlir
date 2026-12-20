// Lifetime groups (mm/group.mlir) and asynchronous arenas (mm/aarena.mlir).
//
// test_grp_areas: 120 long-lived 40000-byte blocks allocated alternately
// with 120 request-temporary ones.  In the shared pool (alloc_var for both)
// freeing the temporaries leaves the shared pool at least 2 areas larger
// than before (the long-lived blocks pin them); with the long-lived blocks
// in GRP_ASSET the shared pool is back within one spare area of where it
// started and the asset group holds them in at most 4 areas.
// test_aa_plan: a plan of three buffers (1000 B live in steps 0-1, 3000 B in
// 1-2, 2000 B in 2-3) puts the first and the last at the same offset and
// needs fewer bytes than their sum; six tasks sharing a 2-instance plan
// never hold more than 2 instances at once (and some waited); an instance
// handed to a child is not handed out again before the child drops it; a
// blocked acquisition fails with -ECANCELED after aa_cancel.
module {
  llvm.mlir.global internal @inuse(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @maxuse(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dropped(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @plan(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @sizes(dense<[1000, 3000, 2000]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @from(dense<[0, 1, 2]> : tensor<3xi64>) : !llvm.array<3 x i64>
  llvm.mlir.global internal constant @to(dense<[1, 2, 3]> : tensor<3xi64>) : !llvm.array<3 x i64>
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @alloc_var(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @var_stat(i64) -> i64
  llvm.func @tlsf_stat(!llvm.ptr, i64) -> i64
  llvm.func @grp_alloc(i64, i64) -> !llvm.ptr
  llvm.func @grp_pool(i64) -> !llvm.ptr
  llvm.func @aa_plan_new(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @aa_acquire(!llvm.ptr) -> i64
  llvm.func @aa_buf(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @aa_drop(!llvm.ptr, i64)
  llvm.func @aa_cancel(!llvm.ptr)
  llvm.func @aa_plan_free(!llvm.ptr)
  llvm.func @aa_stat(!llvm.ptr, i64) -> i64
  llvm.func @sleep_ns(i64) -> i1

  // Allocates 120 long (group < 0: shared pool, else grp_alloc) and 120
  // temporary blocks alternately into keep/tmp, frees the temporaries and
  // returns the shared pool's areas then.
  func.func private @interleave(%group: i64, %keep: !llvm.ptr, %tmp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 120 : i64
    %sz = arith.constant 40000 : i64
    %shared = arith.cmpi slt, %group, %c0 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %a = scf.if %shared -> (!llvm.ptr) {
        %p = llvm.call @alloc_var(%sz) : (i64) -> !llvm.ptr
        scf.yield %p : !llvm.ptr
      } else {
        %p = llvm.call @grp_alloc(%group, %sz) : (i64, i64) -> !llvm.ptr
        scf.yield %p : !llvm.ptr
      }
      %t = llvm.call @alloc_var(%sz) : (i64) -> !llvm.ptr
      %kp = llvm.getelementptr %keep[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %tp = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %a, %kp : !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      %tp = llvm.getelementptr %tmp[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%t) : (!llvm.ptr) -> ()
    }
    %areas = llvm.call @var_stat(%c0) : (i64) -> i64
    return %areas : i64
  }

  func.func private @free_all(%keep: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 120 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %kp = llvm.getelementptr %keep[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %k = llvm.load %kp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%k) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @test_grp_areas() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %n = arith.constant 120 : i64
    %m1 = arith.constant -1 : i64
    %keep = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %tmp = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %v0 = llvm.call @var_stat(%c0) : (i64) -> i64
    %mixed = func.call @interleave(%m1, %keep, %tmp) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    func.call @free_all(%keep) : (!llvm.ptr) -> ()
    %pin = arith.addi %v0, %c2 : i64
    %k0 = arith.cmpi uge, %mixed, %pin : i64
    %a0 = func.call @t_expect(%c0, %k0, %c1) : (i64, i1, i64) -> i64
    %v1 = llvm.call @var_stat(%c0) : (i64) -> i64
    %asset = layout.constant @GRP_ASSET
    %grouped = func.call @interleave(%asset, %keep, %tmp) : (i64, !llvm.ptr, !llvm.ptr) -> i64
    %ap = llvm.call @grp_pool(%asset) : (i64) -> !llvm.ptr
    %ga = llvm.call @tlsf_stat(%ap, %c0) : (!llvm.ptr, i64) -> i64
    func.call @free_all(%keep) : (!llvm.ptr) -> ()
    %spare = arith.addi %v1, %c1 : i64
    %k1 = arith.cmpi ule, %grouped, %spare : i64
    %a1 = func.call @t_expect(%a0, %k1, %c2) : (i64, i1, i64) -> i64
    %k2 = arith.cmpi ule, %ga, %c4 : i64
    %a2 = func.call @t_expect(%a1, %k2, %c3) : (i64, i1, i64) -> i64
    return %a2 : i64
  }

  //===-- asynchronous arenas -----------------------------------------------===//

  func.func private @new_plan(%k: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %s = llvm.mlir.addressof @sizes : !llvm.ptr
    %f = llvm.mlir.addressof @from : !llvm.ptr
    %t = llvm.mlir.addressof @to : !llvm.ptr
    %p = llvm.call @aa_plan_new(%c3, %s, %f, %t, %k) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @user(%p: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 5000000 : i64
    %ug = llvm.mlir.addressof @inuse : !llvm.ptr
    %mg = llvm.mlir.addressof @maxuse : !llvm.ptr
    %i = llvm.call @aa_acquire(%p) : (!llvm.ptr) -> i64
    %u = llvm.atomicrmw add %ug, %c1 seq_cst : !llvm.ptr, i64
    %u1 = arith.addi %u, %c1 : i64
    %o = llvm.atomicrmw umax %mg, %u1 seq_cst : !llvm.ptr, i64
    %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
    %d = llvm.atomicrmw sub %ug, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @aa_drop(%p, %i) : (!llvm.ptr, i64) -> ()
    return %i : i64
  }

  // Holds an instance for 20 ms, then flags and drops it.
  func.func private @late_drop(%arg: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %ms = arith.constant 20000000 : i64
    %pg = llvm.mlir.addressof @plan : !llvm.ptr
    %p = llvm.load %pg : !llvm.ptr -> !llvm.ptr
    %inst = llvm.ptrtoint %arg : !llvm.ptr to i64
    %s = llvm.call @sleep_ns(%ms) : (i64) -> i1
    %dg = llvm.mlir.addressof @dropped : !llvm.ptr
    llvm.store %c1, %dg atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    llvm.call @aa_drop(%p, %inst) : (!llvm.ptr, i64) -> ()
    return %c1 : i64
  }

  func.func private @blocked(%p: !llvm.ptr) -> i64 {
    %r = llvm.call @aa_acquire(%p) : (!llvm.ptr) -> i64
    return %r : i64
  }

  func.func @test_aa_plan() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    // Offsets: buffers 0 and 2 share, the instance is below the sum.
    %p = func.call @new_plan(%c2) : (i64) -> !llvm.ptr
    %b0 = llvm.call @aa_buf(%p, %c0, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %b1 = llvm.call @aa_buf(%p, %c0, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %b2 = llvm.call @aa_buf(%p, %c0, %c2) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %share = llvm.icmp "eq" %b0, %b2 : !llvm.ptr
    %apart = llvm.icmp "ne" %b0, %b1 : !llvm.ptr
    %size = llvm.call @aa_stat(%p, %c0) : (!llvm.ptr, i64) -> i64
    %sum = llvm.call @aa_stat(%p, %c1) : (!llvm.ptr, i64) -> i64
    %less = arith.cmpi ult, %size, %sum : i64
    %s0 = arith.andi %share, %apart : i1
    %s1 = arith.andi %s0, %less : i1
    %a0 = func.call @t_expect(%c0, %s1, %c1) : (i64, i1, i64) -> i64
    // Six users, two instances.
    %ug = llvm.mlir.addressof @inuse : !llvm.ptr
    %mg = llvm.mlir.addressof @maxuse : !llvm.ptr
    llvm.store %c0, %ug : i64, !llvm.ptr
    llvm.store %c0, %mg : i64, !llvm.ptr
    %ts = llvm.alloca %c6 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %t = work.spawn @user(%p) batch
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %tp : !llvm.ptr, !llvm.ptr
    }
    scf.for %i = %c0 to %c6 step %c1 : i64 {
      %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %tp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %mx = llvm.load %mg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %peak = llvm.call @aa_stat(%p, %c2) : (!llvm.ptr, i64) -> i64
    %waits = llvm.call @aa_stat(%p, %c3) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi ule, %mx, %c2 : i64
    %k1 = arith.cmpi ule, %peak, %c2 : i64
    %k2 = arith.cmpi ugt, %waits, %c0 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %bound = arith.andi %k01, %k2 : i1
    %a1 = func.call @t_expect(%a0, %bound, %c2) : (i64, i1, i64) -> i64
    llvm.call @aa_plan_free(%p) : (!llvm.ptr) -> ()
    // A child keeps the only instance until it drops it.
    %q = func.call @new_plan(%c1) : (i64) -> !llvm.ptr
    %pg = llvm.mlir.addressof @plan : !llvm.ptr
    llvm.store %q, %pg : !llvm.ptr, !llvm.ptr
    %dg = llvm.mlir.addressof @dropped : !llvm.ptr
    llvm.store %c0, %dg : i64, !llvm.ptr
    %i0 = llvm.call @aa_acquire(%q) : (!llvm.ptr) -> i64
    %ia = llvm.inttoptr %i0 : i64 to !llvm.ptr
    %tc = work.spawn @late_drop(%ia) batch
    %i1 = llvm.call @aa_acquire(%q) : (!llvm.ptr) -> i64
    %dv = llvm.load %dg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %after = arith.cmpi eq, %dv, %c1 : i64
    %same = arith.cmpi eq, %i1, %i0 : i64
    %k3 = arith.andi %after, %same : i1
    %a2 = func.call @t_expect(%a1, %k3, %c3) : (i64, i1, i64) -> i64
    %rj = work.join %tc
    // Cancellation of a blocked acquisition (the instance is still held).
    %tb = work.spawn @blocked(%q) batch
    %ms = arith.constant 10000000 : i64
    %sl = llvm.call @sleep_ns(%ms) : (i64) -> i1
    llvm.call @aa_cancel(%q) : (!llvm.ptr) -> ()
    %rb = work.join %tb
    %ecanceled = arith.constant -125 : i64
    %k4 = arith.cmpi eq, %rb, %ecanceled : i64
    %a3 = func.call @t_expect(%a2, %k4, %c4) : (i64, i1, i64) -> i64
    llvm.call @aa_drop(%q, %i1) : (!llvm.ptr, i64) -> ()
    llvm.call @aa_plan_free(%q) : (!llvm.ptr) -> ()
    return %a3 : i64
  }
}
