// Per-CPU page cache (guest/mm/pagecache.mlir) under parallel load.
//
// test_pagecache_parallel: one batch task per CPU allocates and frees 4
// pages at a time, 50000 rounds, with preemption off (the task stays on
// its CPU and only touches that CPU's cache); every page_alloc must
// succeed.  Prints the mean over tasks as
// "bench: page cache <cpus> cpus <c> cycles/op" (op = one alloc or free).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @page_alloc() -> !llvm.ptr
  llvm.func @page_free(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.mlir.global internal constant @m_bench("bench: page cache \00")
  llvm.mlir.global internal constant @m_cpus(" cpus \00")
  llvm.mlir.global internal constant @m_unit(" cycles/op\0A\00")

  // Cycles for 50000 rounds of 4 allocs and 4 frees; -1 if an alloc failed.
  func.func private @worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %rounds = arith.constant 50000 : i64
    %m1 = arith.constant -1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %held = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %t0 = native.rdtsc
    %bad = scf.for %r = %c0 to %rounds step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %p = llvm.call @page_alloc() : () -> !llvm.ptr
        %slot = llvm.getelementptr %held[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
        %none = llvm.icmp "eq" %p, %z : !llvm.ptr
        %inc = arith.extui %none : i1 to i64
        %a1 = arith.addi %a, %inc : i64
        scf.yield %a1 : i64
      }
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %slot = llvm.getelementptr %held[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %some = llvm.icmp "ne" %p, %z : !llvm.ptr
        scf.if %some {
          llvm.call @page_free(%p) : (!llvm.ptr) -> ()
        }
      }
      scf.yield %b : i64
    }
    %t1 = native.rdtsc
    llvm.call @preempt_enable() : () -> ()
    %dt = arith.subi %t1, %t0 : i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    %r = arith.select %ok, %dt, %m1 : i64
    return %r : i64
  }

  func.func @test_pagecache_parallel() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %m1 = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tasks = llvm.alloca %c64 x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %t = work.spawn @worker(%z) batch
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %slot : !llvm.ptr, !llvm.ptr
    }
    %res:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sum = %c0, %bad = %c0) -> (i64, i64) : i64 {
      %slot = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %cy = work.join %t
      %fail = arith.cmpi eq, %cy, %m1 : i64
      %inc = arith.extui %fail : i1 to i64
      %b1 = arith.addi %bad, %inc : i64
      %s1 = arith.addi %sum, %cy : i64
      scf.yield %s1, %b1 : i64, i64
    }
    %ok = arith.cmpi eq, %res#1, %c0 : i64
    %r = llvm.call @t_expect(%c0, %ok, %c1) : (i64, i1, i64) -> i64
    // 50000 rounds x 8 operations per task.
    %ops = arith.constant 400000 : i64
    %tot = arith.muli %ops, %n : i64
    %per = arith.divui %res#0, %tot : i64
    %mb = llvm.mlir.addressof @m_bench : !llvm.ptr
    llvm.call @puts(%mb) : (!llvm.ptr) -> ()
    llvm.call @putu64(%n) : (i64) -> ()
    %mc = llvm.mlir.addressof @m_cpus : !llvm.ptr
    llvm.call @puts(%mc) : (!llvm.ptr) -> ()
    llvm.call @putu64(%per) : (i64) -> ()
    %mu = llvm.mlir.addressof @m_unit : !llvm.ptr
    llvm.call @puts(%mu) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
