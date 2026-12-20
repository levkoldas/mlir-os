// Joint resource controller (spec 2.4, 33.1-33.2; 5.5 overload): a slow
// controller that weighs CPU, memory and I/O together and sets a small set
// of native limits that fast paths read with one load.
//
// Every RC_PERIOD_NS (100 ms) a batch task observes (@rc_obs)
//   CPU     the mean queue-delay EWMA of the online CPUs
//           (sched_cpu_stat 2) and the runnable tasks per CPU (queued plus
//           running, x 16);
//   memory  the pressure level (core/pressure.mlir);
// and resctl_step turns them into limits (@rc_state):
//   CPU level   2 overloaded (queue delay >= 4 ms or >= 3 runnable per
//               CPU), 1 loaded (>= 1 ms or >= 2 per CPU), else 0; it rises
//               one step after RC_UP (3) periods above and falls one step
//               after RC_DOWN (10) periods below, so a burst does not
//               flip it and a recovery is confirmed (hysteresis);
//   background  max(CPU level, 1 under medium or critical memory
//   level       pressure), resctl_level(): the audio meter's refresh slows
//               to 100 or 200 ms (render/meter.mlir, "reduce optional
//               animation"), the cleaner defers cold recompression to a
//               calmer pass ("batch background compression") and cleans
//               only below 5% free segments instead of 10% ("delay
//               cleaning within its free-space reserve",
//               store/cleaner.mlir, store/store_sb.mlir); input,
//               completions and foreground cleaning are untouched;
//   read-ahead  resctl_ra_shift() 1 halves the read-ahead window while
//               memory is under any pressure or the CPUs are overloaded
//               (io/readahead.mlir): prefetched data then mostly waits in
//               memory;
// The chunk cache's size is not set here: the store's joint controller
// (store/ctl.mlir, spec 15.6) owns it, sizing it by marginal utility with
// memory pressure as its gate.
// The decisions are pure arithmetic on the observations
// (resctl_step), so they are replayed by tests with chosen inputs.
//
//   resctl_start()                 the controller task (system_start)
//   resctl_level() -> 0..2         the background level (one load)
//   resctl_ra_shift() -> 0 | 1     the read-ahead shift (one load)
//   resctl_step(state, obs)        one period's decision
//   resctl_stat(k) -> value | -EINVAL   k = 0 CPU level, 1 background
//       level, 2 read-ahead shift, 3 periods
// Cost: O(CPUs) per period, nothing on the fast paths
// but a load.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @rc(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  // Published limits, read by the fast paths.
  llvm.mlir.global internal @rc_level(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @rc_ra(0 : i64) {alignment = 8 : i64} : i64
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @sched_cpu_load(i64) -> i64
  llvm.func @pressure_level() -> i64

  func.func @resctl_level() -> i64 {
    %g = llvm.mlir.addressof @rc_level : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @resctl_ra_shift() -> i64 {
    %g = llvm.mlir.addressof @rc_ra : !llvm.ptr
    %v = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  // Raw CPU level of one period (before hysteresis).
  func.func private @raw_cpu(%o: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c48 = arith.constant 48 : i64
    %ms1 = arith.constant 1000000 : i64
    %ms4 = arith.constant 4000000 : i64
    %q = layout.load %o, @rc_obs::@qdelay : !llvm.ptr -> i64
    %l = layout.load %o, @rc_obs::@load16 : !llvm.ptr -> i64
    %h0 = arith.cmpi sge, %q, %ms4 : i64
    %h1 = arith.cmpi sge, %l, %c48 : i64
    %hi = arith.ori %h0, %h1 : i1
    %m0 = arith.cmpi sge, %q, %ms1 : i64
    %m1 = arith.cmpi sge, %l, %c32 : i64
    %mid = arith.ori %m0, %m1 : i1
    %r0 = arith.select %mid, %c1, %c0 : i64
    %r = arith.select %hi, %c2, %r0 : i64
    return %r : i64
  }

  func.func @resctl_step(%s: !llvm.ptr, %o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %p = layout.load %s, @rc_state::@periods : !llvm.ptr -> i64
    %p1 = arith.addi %p, %c1 : i64
    layout.store %p1, %s, @rc_state::@periods : i64, !llvm.ptr
    // CPU level with hysteresis.
    %raw = func.call @raw_cpu(%o) : (!llvm.ptr) -> i64
    %lvl = layout.load %s, @rc_state::@cpu : !llvm.ptr -> i64
    %up = layout.load %s, @rc_state::@up : !llvm.ptr -> i64
    %down = layout.load %s, @rc_state::@down : !llvm.ptr -> i64
    %above = arith.cmpi sgt, %raw, %lvl : i64
    %below = arith.cmpi slt, %raw, %lvl : i64
    %up1 = arith.addi %up, %c1 : i64
    %down1 = arith.addi %down, %c1 : i64
    %nu0 = arith.select %above, %up1, %c0 : i64
    %nd0 = arith.select %below, %down1, %c0 : i64
    %kup = layout.constant @RC_UP
    %kdown = layout.constant @RC_DOWN
    %rise = arith.cmpi sge, %nu0, %kup : i64
    %fall = arith.cmpi sge, %nd0, %kdown : i64
    %lu = arith.addi %lvl, %c1 : i64
    %ld = arith.subi %lvl, %c1 : i64
    %l1 = arith.select %rise, %lu, %lvl : i64
    %l2 = arith.select %fall, %ld, %l1 : i64
    %nu = arith.select %rise, %c0, %nu0 : i64
    %nd = arith.select %fall, %c0, %nd0 : i64
    layout.store %l2, %s, @rc_state::@cpu : i64, !llvm.ptr
    layout.store %nu, %s, @rc_state::@up : i64, !llvm.ptr
    layout.store %nd, %s, @rc_state::@down : i64, !llvm.ptr
    // Background level and read-ahead.
    %mem = layout.load %o, @rc_obs::@mem : !llvm.ptr -> i64
    %memtight = arith.cmpi sge, %mem, %c2 : i64
    %mlvl = arith.select %memtight, %c1, %c0 : i64
    %bg = arith.maxsi %l2, %mlvl : i64
    layout.store %bg, %s, @rc_state::@level : i64, !llvm.ptr
    %anymem = arith.cmpi sge, %mem, %c1 : i64
    %over = arith.cmpi sge, %l2, %c2 : i64
    %rah = arith.ori %anymem, %over : i1
    %ra = arith.extui %rah : i1 to i64
    layout.store %ra, %s, @rc_state::@ra_shift : i64, !llvm.ptr
    return
  }

  // This period's observations.
  func.func private @observe(%o: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    // Per-CPU sums as reductions (the runtime's serial budget runs them
    // inline while the CPU count is small).
    %on = work.parallel_reduce addi %c0 to %n {
    ^bb0(%c: i64):
      %up = llvm.call @sched_cpu_online(%c) : (i64) -> i1
      %v = arith.extui %up : i1 to i64
      work.reduce_yield %v
    }
    %qs = work.parallel_reduce addi %c0 to %n {
    ^bb0(%c: i64):
      %up = llvm.call @sched_cpu_online(%c) : (i64) -> i1
      %v = scf.if %up -> (i64) {
        %q = llvm.call @sched_cpu_stat(%c, %c2) : (i64, i64) -> i64
        scf.yield %q : i64
      } else {
        scf.yield %c0 : i64
      }
      work.reduce_yield %v
    }
    %ld = work.parallel_reduce addi %c0 to %n {
    ^bb0(%c: i64):
      %up = llvm.call @sched_cpu_online(%c) : (i64) -> i1
      %v = scf.if %up -> (i64) {
        %l = llvm.call @sched_cpu_load(%c) : (i64) -> i64
        scf.yield %l : i64
      } else {
        scf.yield %c0 : i64
      }
      work.reduce_yield %v
    }
    %cpus = arith.maxsi %on, %c1 : i64
    %qd = arith.divui %qs, %cpus : i64
    %l16 = arith.muli %ld, %c16 : i64
    %load16 = arith.divui %l16, %cpus : i64
    layout.store %qd, %o, @rc_obs::@qdelay : i64, !llvm.ptr
    layout.store %load16, %o, @rc_obs::@load16 : i64, !llvm.ptr
    %mem = llvm.call @pressure_level() : () -> i64
    layout.store %mem, %o, @rc_obs::@mem : i64, !llvm.ptr
    return
  }

  func.func private @run(%unused: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %period = layout.constant @RC_PERIOD_NS
    %s = llvm.mlir.addressof @rc : !llvm.ptr
    %osz = layout.size @rc_obs
    %o = llvm.alloca %osz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lg = llvm.mlir.addressof @rc_level : !llvm.ptr
    %rg = llvm.mlir.addressof @rc_ra : !llvm.ptr
    %t = arith.constant true
    scf.while : () -> () {
      scf.condition(%t)
    } do {
      %x = llvm.call @sleep_ns(%period) : (i64) -> i1
      func.call @observe(%o) : (!llvm.ptr) -> ()
      func.call @resctl_step(%s, %o) : (!llvm.ptr, !llvm.ptr) -> ()
      %lv = layout.load %s, @rc_state::@level : !llvm.ptr -> i64
      %ra = layout.load %s, @rc_state::@ra_shift : !llvm.ptr -> i64
      llvm.store %lv, %lg atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.store %ra, %rg atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield
    }
    return %c0 : i64
  }

  func.func @resctl_start() {
    %null = llvm.mlir.zero : !llvm.ptr
    %fp = work.fn_addr @run
    %batch = arith.constant 2 : i32
    %t = llvm.call @sched_spawn(%fp, %null, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %null : !llvm.ptr
    scf.if %none {
    } else {
      llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @resctl_stat(%k: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %s = llvm.mlir.addressof @rc : !llvm.ptr
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %s, @rc_state::@cpu atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %v = func.call @resctl_level() : () -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = func.call @resctl_ra_shift() : () -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = layout.load %s, @rc_state::@periods atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
