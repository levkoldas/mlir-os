// Interrupt vector and interrupt count tests (io/msix.mlir, core/idt.mlir).
//
// test_irq_vector_concurrent: 16 parallel iterations each claim 8 vectors
//   on one CPU row at once (the lock-free CAS claim); all 128 vectors are
//   valid device vectors and pairwise distinct, and after they are freed
//   the row hands out its lowest vector again.  Prints
//   "irq: 128 concurrent allocations in <ns> ns".
// test_irq_count_percpu: one task pinned to every CPU allocates a vector
//   there, registers a counting handler and sends itself 200 IPIs on it,
//   all CPUs at once; each handler ran exactly 200 times and the per-CPU
//   interrupt counts summed by irq_count_get grew by at least 200 for each
//   CPU that used the vector number (other CPUs' devices may add more).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @m_alloc("irq: 128 concurrent allocations in \00")
  llvm.mlir.global internal constant @m_ns(" ns\0A\00")
  llvm.func @irq_vector_alloc(i64) -> i64
  llvm.func @irq_register(i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @irq_vector_free(i64, i64)
  llvm.func @irq_count_get(i64) -> i64
  llvm.func @cpu_id() -> i64
  llvm.func @cpu_apic_id(i64) -> i64
  llvm.func @lapic_ipi(i32, i32)
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  func.func @test_irq_vector_concurrent() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c64 = arith.constant 64 : i64
    %c240 = arith.constant 240 : i64
    %max = layout.constant @MAX_CPUS
    // The last row: no CPU of a test boot owns it, so no device uses it.
    %row = arith.subi %max, %c1 : i64
    %n = arith.constant 128 : i64
    %bytes = arith.muli %n, %c8 : i64
    %out = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    work.parallel_for %c0 to %c16 grain %c1 {
    ^bb0(%i: i64):
      scf.for %j = %c0 to %c8 step %c1 : i64 {
        %v = llvm.call @irq_vector_alloc(%row) : (i64) -> i64
        %b = arith.muli %i, %c8 : i64
        %k = arith.addi %b, %j : i64
        %p = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %v, %p : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %acc = scf.for %a = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %pa = llvm.getelementptr %out[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %va = llvm.load %pa : !llvm.ptr -> i64
      %lo = arith.cmpi uge, %va, %c64 : i64
      %hi = arith.cmpi ult, %va, %c240 : i64
      %ok = arith.andi %lo, %hi : i1
      %e1 = func.call @t_expect(%e, %ok, %c1) : (i64, i1, i64) -> i64
      %a1 = arith.addi %a, %c1 : i64
      %e2 = scf.for %b = %a1 to %n step %c1 iter_args(%f = %e1) -> (i64) : i64 {
        %pb = llvm.getelementptr %out[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %vb = llvm.load %pb : !llvm.ptr -> i64
        %ne = arith.cmpi ne, %va, %vb : i64
        %c2 = arith.constant 2 : i64
        %f1 = func.call @t_expect(%f, %ne, %c2) : (i64, i1, i64) -> i64
        scf.yield %f1 : i64
      }
      scf.yield %e2 : i64
    }
    scf.for %a = %c0 to %n step %c1 : i64 {
      %pa = llvm.getelementptr %out[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %va = llvm.load %pa : !llvm.ptr -> i64
      llvm.call @irq_vector_free(%row, %va) : (i64, i64) -> ()
    }
    %again = llvm.call @irq_vector_alloc(%row) : (i64) -> i64
    %c3 = arith.constant 3 : i64
    %acc2 = func.call @t_expect_eq(%acc, %again, %c64, %c3) : (i64, i64, i64, i64) -> i64
    llvm.call @irq_vector_free(%row, %again) : (i64, i64) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    %dt = arith.subi %t1, %t0 : i64
    %m = llvm.mlir.addressof @m_alloc : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    llvm.call @putu64(%dt) : (i64) -> ()
    %mn = llvm.mlir.addressof @m_ns : !llvm.ptr
    llvm.call @puts(%mn) : (!llvm.ptr) -> ()
    return %acc2 : i64
  }

  // Record of one pinned task, 8 words: cpu, vector, handler hits, count
  // growth, status.
  func.func private @hit(%rec: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %p = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o = llvm.atomicrmw add %p, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func private @ipi_task(%rec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = arith.constant 200 : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    llvm.store %cpu, %rec : i64, !llvm.ptr
    %v = llvm.call @irq_vector_alloc(%cpu) : (i64) -> i64
    %vp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %v, %vp : i64, !llvm.ptr
    %ok = arith.cmpi sge, %v, %c0 : i64
    scf.if %ok {
      %fn = work.fn_addr @hit
      %r = llvm.call @irq_register(%cpu, %v, %fn, %rec) : (i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %before = llvm.call @irq_count_get(%v) : (i64) -> i64
      %apic = llvm.call @cpu_apic_id(%cpu) : (i64) -> i64
      %a32 = arith.trunci %apic : i64 to i32
      %v32 = arith.trunci %v : i64 to i32
      %hp = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      scf.for %i = %c0 to %k step %c1 : i64 {
        llvm.call @lapic_ipi(%a32, %v32) : (i32, i32) -> ()
        %want = arith.addi %i, %c1 : i64
        scf.while : () -> () {
          %h = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %short = arith.cmpi ult, %h, %want : i64
          scf.condition(%short)
        } do {
          native.pause
          scf.yield
        }
      }
      %after = llvm.call @irq_count_get(%v) : (i64) -> i64
      %d = arith.subi %after, %before : i64
      %dp = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %d, %dp : i64, !llvm.ptr
      llvm.call @irq_vector_free(%cpu, %v) : (i64, i64) -> ()
    }
    return %c0 : i64
  }

  func.func @test_irq_count_percpu() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %k = arith.constant 200 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %bytes = arith.muli %n, %c64 : i64
    %recs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %hb = arith.muli %n, %c64 : i64
    %handles = llvm.call @alloc_zeroed(%hb) : (i64) -> !llvm.ptr
    scf.for %c = %c0 to %n step %c1 : i64 {
      %o = arith.muli %c, %c64 : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %t = work.spawn @ipi_task(%rec) interactive on %c
      %hp = llvm.getelementptr %handles[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %t, %hp : !llvm.ptr, !llvm.ptr
    }
    scf.for %c = %c0 to %n step %c1 : i64 {
      %hp = llvm.getelementptr %handles[%c] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %t = llvm.load %hp : !llvm.ptr -> !llvm.ptr
      %r = work.join %t
    }
    %acc = scf.for %c = %c0 to %n step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %o = arith.muli %c, %c64 : i64
      %rec = llvm.getelementptr %recs[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %cpu = llvm.load %rec : !llvm.ptr -> i64
      %c2 = arith.constant 2 : i64
      %e1 = func.call @t_expect_eq(%e, %cpu, %c, %c2) : (i64, i64, i64, i64) -> i64
      %vp = llvm.getelementptr %rec[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      %vok = arith.cmpi sge, %v, %c0 : i64
      %c3 = arith.constant 3 : i64
      %e2 = func.call @t_expect(%e1, %vok, %c3) : (i64, i1, i64) -> i64
      %hp = llvm.getelementptr %rec[2] : (!llvm.ptr) -> !llvm.ptr, i64
      %h = llvm.load %hp : !llvm.ptr -> i64
      %c4 = arith.constant 4 : i64
      %e3 = func.call @t_expect_eq(%e2, %h, %k, %c4) : (i64, i64, i64, i64) -> i64
      %dp = llvm.getelementptr %rec[3] : (!llvm.ptr) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %ge = arith.cmpi uge, %d, %k : i64
      %c5 = arith.constant 5 : i64
      %e4 = func.call @t_expect(%e3, %ge, %c5) : (i64, i1, i64) -> i64
      scf.yield %e4 : i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    llvm.call @free(%handles) : (!llvm.ptr) -> ()
    return %acc : i64
  }
}
