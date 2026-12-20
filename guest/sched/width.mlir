// Parallel width at call time: how many CPUs a fork-join computation that
// starts now on the calling CPU can expect to run on, for the adaptive
// grain cutoffs of the parallel library kernels (lib/sort/ips4o.mlir,
// lib/crc/crc32.mlir; through sched_parallel_ok the size-cutoff kernels
// of guest/layout/libpar.mlir and mm/heap.mlir zero_bulk).  A fixed size cutoff decides only whether the work
// is large enough to amortise spawning; whether splitting pays also
// depends on whether other CPUs are free to take the pieces, and on
// whether the host runs the vCPUs at all: a vCPU the host keeps runnable
// but not running stalls every join that waits for its piece (each stall
// a host time slice, milliseconds), which turned IPS4o into 0.1x-0.2x of
// the sequential sort on an oversubscribed host.
//
//   sched_parallel_width() -> w >= 1
//       1 + the CPUs idle or searching for work in the guest (the per-node
//       counts of sched/idle.mlir, sched_node_stat keys 0 and 1), capped
//       at cpu_count; 1 while the VM's recent host steal ratio is at
//       least STEAL_PAR_MAX
//   sched_parallel_ok() -> i1
//       sched_may_block() and a width of at least 2: the gate of the
//       data-parallel library kernels above their size cutoffs
//
// Steal ratio: the KVM steal time of all vCPUs (core/clock.mlir
// kvm_steal_ns) over the wall time of a window of at least
// STEAL_WINDOW_NS, sampled by whichever caller first finds the window
// over (a CAS on the window start, so one caller per window pays the O(CPUs)
// read; everyone else reads the last ratio, O(1)).  Without KVM steal time
// the ratio is 0.  Cost: O(MAX_NODES) per call, plus O(CPUs) once per
// window.
//
// STEAL_PAR_MAX = 200 per mille: the kernels' parallel phases end in joins,
// so with T pieces a join waits whenever any of the T vCPUs is descheduled
// (each wait a host time slice, longer than the piece).  Measured with
// test_sort_par_bench (IPS4o split 4 ways against sort_u64, 128 Ki-4 Mi
// random keys, 4 vCPUs pinned to host E-cores 16-19 with PIN_CPUS; the
// steal ratio is the bench's own over its timings) on a host whose 20 CPUs
// were never idle (load 20-75), with the steal varied by the vCPU threads'
// host policy: all SCHED_RR (no steal), 3 or 2 of 4 SCHED_RR, nice -11,
// nice 0.  Speedup median (share of runs below 1x) by steal ratio:
// < 50 per mille 2.23x (0 %, 18 runs), 50-99 1.88x (14 %), 100-149 1.54x
// (14 %), 150-199 1.38x (21 %), 200-249 1.10x (27 %), 250-299 0.75x
// (50 %), 300-399 0.80x (70 %), >= 400 0.84x (60 %).  The parallel path
// stops paying from 200 per mille on; the forced-parallel CRC (whose
// pieces are short) showed no consistent dependence on the steal ratio.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @kvm_steal_ns(i64) -> i64
  func.func private @sched_node_stat(i64, i64) -> i64
  llvm.func @sched_may_block() -> i1

  // Window start (monotonic ns), the steal sum at it and the ratio of the
  // last completed window (per mille).
  llvm.mlir.global internal @pw_stamp(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @pw_steal(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @pw_ratio(0 : i64) {alignment = 8 : i64} : i64

  // Sum of every vCPU's steal time; -1 without KVM steal time (which is
  // all or nothing: kvm_steal_ns answers -1 for every CPU or for none).
  // A work.parallel_reduce over the CPUs, whose runtime grain keeps the
  // usual few dozen seqlock reads in the caller.
  func.func private @steal_sum() -> i64 {
    %c0 = arith.constant 0 : i64
    %v0 = llvm.call @kvm_steal_ns(%c0) : (i64) -> i64
    %none = arith.cmpi slt, %v0, %c0 : i64
    %s = scf.if %none -> (i64) {
      scf.yield %v0 : i64
    } else {
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %c1 = arith.constant 1 : i64
      %rest = work.parallel_reduce addi %c1 to %n {
      ^bb0(%cpu: i64):
        %v = llvm.call @kvm_steal_ns(%cpu) : (i64) -> i64
        work.reduce_yield %v
      }
      %t = arith.addi %v0, %rest : i64
      scf.yield %t : i64
    }
    return %s : i64
  }

  // The steal ratio (per mille) of the last completed window, starting a
  // new window when the current one is over.
  func.func private @steal_ratio() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1000 = arith.constant 1000 : i64
    %window = arith.constant 10000000 : i64 // STEAL_WINDOW_NS, 10 ms
    %gs = llvm.mlir.addressof @pw_stamp : !llvm.ptr
    %gt = llvm.mlir.addressof @pw_steal : !llvm.ptr
    %gr = llvm.mlir.addressof @pw_ratio : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %start = llvm.load %gs atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %age = arith.subi %now, %start : i64
    %over = arith.cmpi sge, %age, %window : i64
    scf.if %over {
      %pair = llvm.cmpxchg %gs, %start, %now acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
      %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
      scf.if %won {
        %sum = func.call @steal_sum() : () -> i64
        %have = arith.cmpi sge, %sum, %c0 : i64
        %prev = llvm.load %gt atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        llvm.store %sum, %gt atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
        // The first window (start 0) has no previous sample.
        %first = arith.cmpi eq, %start, %c0 : i64
        %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
        %n = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %wall = arith.muli %age, %n : i64
        %d = arith.subi %sum, %prev : i64
        %pos = arith.maxsi %d, %c0 : i64
        %num = arith.muli %pos, %c1000 : i64
        %wall1 = arith.maxsi %wall, %c1000 : i64
        %q = arith.divui %num, %wall1 : i64
        %r0 = arith.minui %q, %c1000 : i64
        %true = arith.constant true
        %later = arith.xori %first, %true : i1
        %valid = arith.andi %later, %have : i1
        %r = arith.select %valid, %r0, %c0 : i64
        llvm.store %r, %gr atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      }
    }
    %ratio = llvm.load %gr atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %ratio : i64
  }

  func.func @sched_parallel_width() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %max = arith.constant 200 : i64 // STEAL_PAR_MAX, per mille
    %ratio = func.call @steal_ratio() : () -> i64
    %stolen = arith.cmpi sge, %ratio, %max : i64
    %w = scf.if %stolen -> (i64) {
      scf.yield %c1 : i64
    } else {
      %nodes = layout.constant @MAX_NODES
      %free = scf.for %node = %c0 to %nodes step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %s = func.call @sched_node_stat(%node, %c0) : (i64, i64) -> i64
        %i = func.call @sched_node_stat(%node, %c1) : (i64, i64) -> i64
        %a1 = arith.addi %acc, %s : i64
        %a2 = arith.addi %a1, %i : i64
        scf.yield %a2 : i64
      }
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %n = llvm.load %cg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %w0 = arith.addi %free, %c1 : i64
      %w1 = arith.minui %w0, %n : i64
      %w2 = arith.maxui %w1, %c1 : i64
      scf.yield %w2 : i64
    }
    return %w : i64
  }

  // Whether a data-parallel kernel above its size cutoff should split now:
  // the caller may block (sched_may_block) and the parallel width is at
  // least 2.  The size cutoffs of guest/layout/libpar.mlir are measured
  // without host steal; this gate keeps the kernels sequential while the
  // host steals the vCPUs (where they measured 0.2x-0.7x) or no other CPU
  // is free.
  func.func @sched_parallel_ok() -> i1 {
    %two = arith.constant 2 : i64
    %m = llvm.call @sched_may_block() : () -> i1
    %ok = scf.if %m -> (i1) {
      %w = func.call @sched_parallel_width() : () -> i64
      %wide = arith.cmpi sge, %w, %two : i64
      scf.yield %wide : i1
    } else {
      scf.yield %m : i1
    }
    return %ok : i1
  }
}
