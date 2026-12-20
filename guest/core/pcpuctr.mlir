// Per-CPU event counters (spec §32.8): statistics bumped on hot paths by
// every CPU (packets, segments, errors) without a shared cache line.  Each
// CPU adds to its own 64-byte line and a reader sums the lines, the design
// of Linux's per-CPU SNMP MIBs (`this_cpu_inc` + `snmp_fold_field`,
// include/net/snmp.h) and of per-CPU counters in general (McKenney, "Is
// Parallel Programming Hard, And, If So, What Can You Do About It?",
// §5.2 "Statistical Counters": an update is O(1) and touches only the
// updater's line; a read is O(CPUs)).
//
// Block (guest/layout/pcpuctr.mlir): ceil(n / 8) groups of MAX_CPUS lines
// of 8 i64 counters, so counter f of CPU c is in group f / 8 at line c.
// Blocks come from the page allocator (a block is a whole multiple of 4 KiB,
// page aligned, so every line is 64-byte aligned) zero-filled.
//
// Update: the counter on the CPU the caller runs on, with one `lock add`.
// The CPU id is read from the per-CPU block, and a task preempted and
// migrated between that read and the add still adds atomically to the old
// CPU's line: the sum stays exact, only that one update loses locality.
// So an update is safe from any context (task, interrupt) without
// disabling preemption.  A global atomic counter instead moves its cache
// line to every updating CPU in turn (one coherence miss per update once
// two CPUs count); here each update hits the updater's own line.
// Measured (test_pcpu_ctr, 4 vCPUs pinned and SCHED_RR): 15 ns per update
// with 4 CPUs updating at once, against 180 ns for one global atomic.
//
// Read: the sum over the online CPUs as a work.parallel_reduce, whose
// runtime grain estimate runs it sequentially for the usual few dozen
// CPUs (one load each) and splits it only when that pays (sched/pfor.mlir).
// A sum taken while CPUs update is some value between the totals before
// and after the concurrent updates (each line is read atomically once), as
// for any statistical counter.
//
//   pcpu_ctr_bytes(n) -> bytes         size of a block of n counters, for
//                                      a block embedded at a 64-byte
//                                      aligned offset of a zeroed record
//   pcpu_ctr_new(n) -> block | null    n counters, zero (heap)
//   pcpu_ctr_free(block)
//   pcpu_ctr_once(slot, n) -> block    the block in *slot, created on first
//                                      use (CAS publication; a racing
//                                      creator frees its copy); panics when
//                                      memory runs out
//   pcpu_ctr_add(block, f, v)          counter f += v on this CPU
//   pcpu_ctr_sum(block, f) -> i64      counter f summed over CPUs
//   pcpu_ctr_fold(block, n, out)       out[f] = counter f summed, f < n:
//                                      one pass over the lines, groups
//                                      in parallel (work.parallel_for)
// Space: 4 KiB per 8 counters with MAX_CPUS = 64.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @r0_panic(!llvm.ptr, i64)
  llvm.mlir.global internal constant @msg_oom("pcpuctr: no memory for a counter block of n counters\00")

  // Address of counter f of CPU cpu.
  func.func private @slot(%c: !llvm.ptr, %f: i64, %cpu: i64) -> !llvm.ptr {
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %ncpu = layout.constant @MAX_CPUS
    %g = arith.shrui %f, %c3 : i64
    %lane = arith.andi %f, %c7 : i64
    %gl = arith.muli %g, %ncpu : i64
    %li = arith.addi %gl, %cpu : i64
    %line = layout.addr %c, @pcpu_ctr_line::@v[%lane] : !llvm.ptr
    %lsz = layout.size @pcpu_ctr_line
    %off = arith.muli %li, %lsz : i64
    %p = llvm.getelementptr %line[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Groups of a block of n counters.
  func.func private @groups(%n: i64) -> i64 {
    %lanes = layout.constant @PCPU_CTR_LANES
    %c1 = arith.constant 1 : i64
    %n1 = arith.addi %n, %lanes : i64
    %n2 = arith.subi %n1, %c1 : i64
    %g = arith.divui %n2, %lanes : i64
    return %g : i64
  }

  func.func @pcpu_ctr_bytes(%n: i64) -> i64 {
    %ncpu = layout.constant @MAX_CPUS
    %lsz = layout.size @pcpu_ctr_line
    %groups = func.call @groups(%n) : (i64) -> i64
    %lines = arith.muli %groups, %ncpu : i64
    %bytes = arith.muli %lines, %lsz : i64
    return %bytes : i64
  }

  func.func @pcpu_ctr_new(%n: i64) -> !llvm.ptr {
    %bytes = func.call @pcpu_ctr_bytes(%n) : (i64) -> i64
    %b = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    return %b : !llvm.ptr
  }

  func.func @pcpu_ctr_free(%c: !llvm.ptr) {
    llvm.call @free(%c) : (!llvm.ptr) -> ()
    return
  }

  func.func @pcpu_ctr_once(%slot: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %cur = llvm.load %slot atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %z : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %cur : !llvm.ptr
    } else {
      %b = func.call @pcpu_ctr_new(%n) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %b, %z : !llvm.ptr
      scf.if %none {
        %m = llvm.mlir.addressof @msg_oom : !llvm.ptr
        llvm.call @r0_panic(%m, %n) : (!llvm.ptr, i64) -> ()
      }
      %pair = llvm.cmpxchg %slot, %z, %b acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(ptr, i1)>
      %old = llvm.extractvalue %pair[0] : !llvm.struct<(ptr, i1)>
      %w = scf.if %won -> (!llvm.ptr) {
        scf.yield %b : !llvm.ptr
      } else {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        scf.yield %old : !llvm.ptr
      }
      scf.yield %w : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @pcpu_ctr_add(%c: !llvm.ptr, %f: i64, %v: i64) {
    %cp = work.percpu_ref @percpu::@cpu_id
    %cpu = llvm.load %cp : !llvm.ptr -> i64
    %p = func.call @slot(%c, %f, %cpu) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %o = llvm.atomicrmw add %p, %v monotonic : !llvm.ptr, i64
    return
  }

  func.func @pcpu_ctr_sum(%c: !llvm.ptr, %f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %ncp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %r = work.parallel_reduce addi %c0 to %ncpu {
    ^bb0(%cpu: i64):
      %p = func.call @slot(%c, %f, %cpu) : (!llvm.ptr, i64, i64) -> !llvm.ptr
      %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      work.reduce_yield %v
    }
    return %r : i64
  }

  func.func @pcpu_ctr_fold(%c: !llvm.ptr, %n: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lanes = layout.constant @PCPU_CTR_LANES
    %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %ncp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %ng = func.call @groups(%n) : (i64) -> i64
    work.parallel_for %c0 to %ng {
    ^bb0(%g: i64):
      %f0 = arith.muli %g, %lanes : i64
      %f1 = arith.addi %f0, %lanes : i64
      %fe = arith.minui %f1, %n : i64
      scf.for %f = %f0 to %fe step %c1 : i64 {
        %t = scf.for %cpu = %c0 to %ncpu step %c1 iter_args(%a = %c0) -> (i64) : i64 {
          %p = func.call @slot(%c, %f, %cpu) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          %a1 = arith.addi %a, %v : i64
          scf.yield %a1 : i64
        }
        %o = llvm.getelementptr %out[%f] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %t, %o {alignment = 8 : i64} : i64, !llvm.ptr
      }
      work.parallel_yield
    }
    return
  }
}
