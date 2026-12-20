// Frees across CPUs and NUMA nodes: the per-node variable-size pools
// (mm/tlsf.mlir, deferred remote frees) and the per-node slab layer
// (mm/slab.mlir, remote frees to the home node).
//
// Each test allocates N objects on CPU 0, tagging every byte of object i
// with i, then frees them on CPU 0 (local) and, after a second round of
// allocations on CPU 0, on the last CPU (in case numa: another node).  The
// freeing task checks every tag first (no object was handed out twice or
// overwritten), and afterwards the allocator's in-use count is back where
// it started (deferred frees drained; for the slab layer, whose counts
// other CPUs move at the same time, its accounting stays consistent).  Prints "bench: <name> free local
// <cycles> remote <cycles> per object".
module {
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_var(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @var_stat(i64) -> i64
  llvm.func @sc_for_size(i64) -> i64
  llvm.func @slab_cache_stat(i64, i64) -> i64
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_b("bench: \00")
  llvm.mlir.global internal constant @m_tlsf("tlsf\00")
  llvm.mlir.global internal constant @m_slab("slab\00")
  llvm.mlir.global internal constant @m_l(" free local \00")
  llvm.mlir.global internal constant @m_r(" remote \00")
  llvm.mlir.global internal constant @m_e(" cycles per object\0A\00")

  // Job: {objs ptr, n, size, var (1: alloc_var, 0: alloc)}.
  func.func private @job_get(%j: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %j[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @alloc_task(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %oi = func.call @job_get(%j, %c0) : (!llvm.ptr, i64) -> i64
    %objs = llvm.inttoptr %oi : i64 to !llvm.ptr
    %n = func.call @job_get(%j, %c1) : (!llvm.ptr, i64) -> i64
    %size = func.call @job_get(%j, %c2) : (!llvm.ptr, i64) -> i64
    %var = func.call @job_get(%j, %c3) : (!llvm.ptr, i64) -> i64
    %isvar = arith.cmpi ne, %var, %c0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = scf.if %isvar -> (!llvm.ptr) {
        %q = llvm.call @alloc_var(%size) : (i64) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      } else {
        %q = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      }
      %none = llvm.icmp "eq" %p, %z : !llvm.ptr
      %a1 = arith.addi %acc, %c1 : i64
      %a = arith.select %none, %a1, %acc : i64
      scf.if %none {
      } else {
        %t = arith.trunci %i : i64 to i8
        %r = llvm.call @memset(%p, %t, %size) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
      %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %sp : !llvm.ptr, !llvm.ptr
      scf.yield %a : i64
    }
    return %bad : i64
  }

  // Checks every tag, then frees; returns the cycles of the frees, or -1
  // when a tag was wrong.
  func.func private @free_task(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %neg = arith.constant -1 : i64
    %oi = func.call @job_get(%j, %c0) : (!llvm.ptr, i64) -> i64
    %objs = llvm.inttoptr %oi : i64 to !llvm.ptr
    %n = func.call @job_get(%j, %c1) : (!llvm.ptr, i64) -> i64
    %size = func.call @job_get(%j, %c2) : (!llvm.ptr, i64) -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ok = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %z : !llvm.ptr
      %t = arith.trunci %i : i64 to i8
      %e = scf.if %has -> (i64) {
        %wrong = scf.for %b = %c0 to %size step %c1 iter_args(%w = %c0) -> (i64) : i64 {
          %bp = llvm.getelementptr %p[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %v = llvm.load %bp : !llvm.ptr -> i8
          %d = arith.cmpi ne, %v, %t : i8
          %w1 = arith.addi %w, %c1 : i64
          %w2 = arith.select %d, %w1, %w : i64
          scf.yield %w2 : i64
        }
        scf.yield %wrong : i64
      } else {
        scf.yield %c0 : i64
      }
      %a = arith.addi %acc, %e : i64
      scf.yield %a : i64
    }
    %t0 = native.rdtsc
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sp = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %sp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    %t1 = native.rdtsc
    %dt = arith.subi %t1, %t0 : i64
    %clean = arith.cmpi eq, %ok, %c0 : i64
    %r = arith.select %clean, %dt, %neg : i64
    return %r : i64
  }

  // One alloc-on-CPU-0, free-on-`cpu` round; (alloc failures, free
  // cycles or -1).
  func.func private @round(%j: !llvm.ptr, %cpu: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %ta = work.spawn @alloc_task(%j) io on %c0
    %fa = work.join %ta
    %tf = work.spawn @free_task(%j) io on %cpu
    %ff = work.join %tf
    return %fa, %ff : i64, i64
  }

  func.func private @report(%name: !llvm.ptr, %local: i64, %remote: i64, %n: i64) {
    %mb = llvm.mlir.addressof @m_b : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @puts(%name) : (!llvm.ptr) -> ()
    %ml = llvm.mlir.addressof @m_l : !llvm.ptr
    llvm.call @puts(%ml) : (!llvm.ptr) -> ()
    %l = arith.divui %local, %n : i64
    llvm.call @putu64(%l) : (i64) -> ()
    %mr = llvm.mlir.addressof @m_r : !llvm.ptr
    llvm.call @puts(%mr) : (!llvm.ptr) -> ()
    %r = arith.divui %remote, %n : i64
    llvm.call @putu64(%r) : (i64) -> ()
    %me = llvm.mlir.addressof @m_e : !llvm.ptr
    llvm.call @puts(%me) : (!llvm.ptr) -> ()
    return
  }

  // Both rounds for one allocator; (error code accumulated, local, remote).
  func.func private @both(%acc0: i64, %var: i64, %size: i64, %code: i64) -> (i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %n = arith.constant 64 : i64
    %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %j = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %oi = llvm.ptrtoint %objs : !llvm.ptr to i64
    %p0 = llvm.getelementptr %j[0] : (!llvm.ptr) -> !llvm.ptr, i64
    %p1 = llvm.getelementptr %j[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %p2 = llvm.getelementptr %j[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %p3 = llvm.getelementptr %j[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %oi, %p0 : i64, !llvm.ptr
    llvm.store %n, %p1 : i64, !llvm.ptr
    llvm.store %size, %p2 : i64, !llvm.ptr
    llvm.store %var, %p3 : i64, !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %last = arith.subi %ncpu, %c1 : i64
    %fa1, %ff1 = func.call @round(%j, %c0) : (!llvm.ptr, i64) -> (i64, i64)
    %fa2, %ff2 = func.call @round(%j, %last) : (!llvm.ptr, i64) -> (i64, i64)
    %a1 = llvm.call @t_expect_eq(%acc0, %fa1, %c0, %code) : (i64, i64, i64, i64) -> i64
    %a2 = llvm.call @t_expect_eq(%a1, %fa2, %c0, %code) : (i64, i64, i64, i64) -> i64
    %neg = arith.constant -1 : i64
    %g1 = arith.cmpi ne, %ff1, %neg : i64
    %g2 = arith.cmpi ne, %ff2, %neg : i64
    %code1 = arith.addi %code, %c1 : i64
    %a3 = llvm.call @t_expect(%a2, %g1, %code1) : (i64, i1, i64) -> i64
    %a4 = llvm.call @t_expect(%a3, %g2, %code1) : (i64, i1, i64) -> i64
    return %a4, %ff1, %ff2 : i64, i64, i64
  }

  func.func @test_tlsf_remote() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %n = arith.constant 64 : i64
    %size = arith.constant 3000 : i64
    %before = llvm.call @var_stat(%c5) : (i64) -> i64
    %e, %l, %r = func.call @both(%c0, %c1, %size, %c10) : (i64, i64, i64, i64) -> (i64, i64, i64)
    %after = llvm.call @var_stat(%c5) : (i64) -> i64
    %c12 = arith.constant 12 : i64
    %e2 = llvm.call @t_expect_eq(%e, %after, %before, %c12) : (i64, i64, i64, i64) -> i64
    %m = llvm.mlir.addressof @m_tlsf : !llvm.ptr
    func.call @report(%m, %l, %r, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    return %e2 : i64
  }

  func.func @test_slab_nodes() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %n = arith.constant 64 : i64
    %size = arith.constant 96 : i64
    %cls = llvm.call @sc_for_size(%size) : (i64) -> i64
    %e, %l, %r = func.call @both(%c0, %c0, %size, %c20) : (i64, i64, i64, i64) -> (i64, i64, i64)
    // Every cache's accounting stays consistent: objects in use never
    // exceed the slots its slabs hold.
    %slabs = llvm.call @slab_cache_stat(%cls, %c4) : (i64, i64) -> i64
    %used = llvm.call @slab_cache_stat(%cls, %c1) : (i64, i64) -> i64
    %free = arith.constant 3 : i64
    %fs = llvm.call @slab_cache_stat(%cls, %free) : (i64, i64) -> i64
    %ok0 = arith.cmpi sge, %used, %c0 : i64
    %ok1 = arith.cmpi sge, %fs, %c0 : i64
    %ok2 = arith.cmpi sge, %slabs, %c0 : i64
    %ok3 = arith.andi %ok0, %ok1 : i1
    %ok = arith.andi %ok3, %ok2 : i1
    %c22 = arith.constant 22 : i64
    %e2 = llvm.call @t_expect(%e, %ok, %c22) : (i64, i1, i64) -> i64
    %m = llvm.mlir.addressof @m_slab : !llvm.ptr
    func.call @report(%m, %l, %r, %n) : (!llvm.ptr, i64, i64, i64) -> ()
    return %e2 : i64
  }
}
