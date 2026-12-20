// Memory-bandwidth-aware placement (spec 5.4 "memory-bandwidth-heavy
// compression or graphics work can interfere with network processing even
// on different cores, so queue-delay and bandwidth pressure should affect
// placement"; 28.3).
//
// Measurement.  The bulk paths report the bytes they stream
// (sched_membw_note, one gs-relative add with interrupts off): extent
// compression and
// decompression (store/extent.mlir: input plus output bytes), the frame
// tile pass (render/frame.mlir: 16 KiB of pixels per tile) and image
// scaling (media/scale.mlir: source plus destination bytes per band).  No
// clock is read per byte or per call.  At every charge of a task
// (sched/eevdf.mlir sched_charge: ticks and switches) the bytes noted on
// its CPU since the previous charge are added to it, and once it has run 1
// ms since its last sample its rate (bytes per microsecond) is folded into
// its EWMA @task::@membw (weight 1/4, seeded by the first sample while it
// is 0): one division per millisecond of CPU time.  Charges and placement happen at ticks, so a streaming task keeps
// its CPU's tick even when it runs alone (sched/idle.mlir tick_wanted:
// sched_membw_active, while bytes are uncharged, a sample holds bytes or
// its rate is nonzero), and a note restarts a stopped tick; a task that
// streams nothing stays tickless.  Hardware counters are not used: KVM on a hybrid host exposes no
// architectural PMU, and the bytes a codec streams are what its placement
// must spread.  The running task's rate is published per CPU
// (@percpu::@membw_run, at every switch and tick); a node's bandwidth load
// is the sum over its CPUs, read without locks (a hint, like the queue
// lengths of sched/distribute.mlir).
//
// Placement, on the tick's slow timescale (spec 32.2 "adjust affinity on a
// slower timescale").  A CPU whose running, unpinned, non-deadline task is
// heavy (rate >= MEMBW_HEAVY, 1 GB/s) moves it, at most once per
// MEMBW_MOVE_NS (50 ms) per task so placement does not oscillate, when
//   - another node's bandwidth load is lower by at least twice the task's
//     rate (the move narrows the imbalance) and has an idle CPU: to the
//     idle CPU of the least loaded such node nearest in steal order; or
//   - its SMT sibling runs a heavy task too and its node has a whole idle
//     core: there (two streams on one core's load/store units and L1/L2).
// The move is a push at the next switch: the tick claims the idle target
// (sched/idle.mlir sched_claim_idle_in: CAS idle -> searching, so no other
// waker takes it) and kicks it (a claimed CPU counts as searching until it
// runs, which keeps its node's publishers from waking others), marks the task (@task::@mig_to) and asks for a
// reschedule; schedule_from leaves it on no queue carrying its lag, and
// finish_switch places it on the target once its registers are saved
// (sched/task.mlir).  A task that blocks first just drops the mark.
//
//   sched_membw_note(bytes)        bytes streamed by the caller just now
//   sched_membw_active(cpu, cur) -> i1  cur (running on cpu, this CPU)
//                                  needs the tick for its measurement
//   sched_membw_charge(t, ns)      sched_charge: t ran ns more here
//   sched_membw_switch(next, idle) publishes the new running task's rate
//   sched_membw_tick(cpu, cur)     the tick's decision (interrupts off)
//   sched_node_bw(node) -> bytes/us  the node's bandwidth load
// Cost: note O(1) (plus a timer re-arm when the tick was stopped); charge
// O(1); tick O(1) unless the running task is
// heavy, then O(CPUs + nodes) for the node loads (one pass over the
// CPUs) and the target search.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal @node_push_ns(dense<0> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  llvm.func @clock_coarse_ns() -> i64
  llvm.func @steal_order(i64, i64) -> i64
  llvm.func @topology_level(i64, i64) -> i64
  llvm.func @sched_claim_idle_in(i64, i64, i1) -> i64
  llvm.func @sched_node_stat(i64, i64) -> i64
  func.func private @sched_cpu_node(i64) -> i64
  llvm.func @sched_kick(i64)
  llvm.func @sched_tick_restart(i64)
  llvm.func @cpu_id() -> i64

  func.func @sched_membw_note(%bytes: i64) {
    %fl = native.irq_save
    work.percpu_add @percpu::@membw_bytes, %bytes : i64
    %cpu = llvm.call @cpu_id() : () -> i64
    llvm.call @sched_tick_restart(%cpu) : (i64) -> ()
    native.irq_restore %fl
    return
  }

  // True while the task running on this CPU streams or was measured to
  // stream (sched/idle.mlir tick_wanted keeps the tick for it): bytes not
  // yet charged, a sample in progress with bytes, or a nonzero rate (it
  // decays to 0 within a few samples once the streaming stops).
  func.func @sched_membw_active(%cpu: i64, %cur: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %bp = work.percpu_ref_of %cpu, @percpu::@membw_bytes
    %sp = work.percpu_ref_of %cpu, @percpu::@membw_seen
    %b = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %seen = llvm.load %sp : !llvm.ptr -> i64
    %fresh = arith.cmpi ne, %b, %seen : i64
    %mb = layout.load %cur, @task::@mb_bytes : !llvm.ptr -> i64
    %bw = layout.load %cur, @task::@membw : !llvm.ptr -> i64
    %s0 = arith.cmpi ne, %mb, %c0 : i64
    %s1 = arith.cmpi ne, %bw, %c0 : i64
    %a = arith.ori %fresh, %s0 : i1
    %r = arith.ori %a, %s1 : i1
    return %r : i1
  }

  // Interrupts disabled (the charge paths).
  func.func @sched_membw_charge(%t: !llvm.ptr, %ns: i64) {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %k1000 = arith.constant 1000 : i64
    %ms1 = arith.constant 1000000 : i64
    %bp = work.percpu_ref @percpu::@membw_bytes
    %sp = work.percpu_ref @percpu::@membw_seen
    %b = llvm.load %bp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %seen = llvm.load %sp : !llvm.ptr -> i64
    llvm.store %b, %sp : i64, !llvm.ptr
    %delta = arith.subi %b, %seen : i64
    %mb = layout.load %t, @task::@mb_bytes : !llvm.ptr -> i64
    %mn = layout.load %t, @task::@mb_ns : !llvm.ptr -> i64
    %mb1 = arith.addi %mb, %delta : i64
    %mn1 = arith.addi %mn, %ns : i64
    %full = arith.cmpi sge, %mn1, %ms1 : i64
    scf.if %full {
      %us = arith.divui %mn1, %k1000 : i64
      %rate = arith.divui %mb1, %us : i64
      // (3 old + rate) / 4, seeded by the first sample (from 0 the EWMA
      // would need several samples to show a streamer); rounding down
      // lets a rate that dropped to zero reach zero.
      %old = layout.load %t, @task::@membw : !llvm.ptr -> i64
      %c3 = arith.constant 3 : i64
      %o3 = arith.muli %old, %c3 : i64
      %sum = arith.addi %o3, %rate : i64
      %avg = arith.divui %sum, %c4 : i64
      %fresh = arith.cmpi eq, %old, %c0 : i64
      %new = arith.select %fresh, %rate, %avg : i64
      layout.store %new, %t, @task::@membw atomic monotonic : i64, !llvm.ptr
      layout.store %c0, %t, @task::@mb_bytes : i64, !llvm.ptr
      layout.store %c0, %t, @task::@mb_ns : i64, !llvm.ptr
    } else {
      layout.store %mb1, %t, @task::@mb_bytes : i64, !llvm.ptr
      layout.store %mn1, %t, @task::@mb_ns : i64, !llvm.ptr
    }
    return
  }

  // next starts running here (the idle task: rate 0).
  func.func @sched_membw_switch(%next: !llvm.ptr, %isidle: i1) {
    %c0 = arith.constant 0 : i64
    %r = scf.if %isidle -> (i64) {
      scf.yield %c0 : i64
    } else {
      %v = layout.load %next, @task::@membw : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    %p = work.percpu_ref @percpu::@membw_run
    llvm.store %r, %p atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func private @run_rate(%cpu: i64) -> i64 {
    %p = work.percpu_ref_of %cpu, @percpu::@membw_run
    %v = llvm.load %p atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }


  func.func @sched_node_bw(%node: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %s = scf.for %c = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %nd = func.call @sched_cpu_node(%c) : (i64) -> i64
      %here = arith.cmpi eq, %nd, %node : i64
      %r = func.call @run_rate(%c) : (i64) -> i64
      %add = arith.select %here, %r, %c0 : i64
      %a1 = arith.addi %a, %add : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }

  // Every node's bandwidth load into loads[MAX_NODES], one pass over the
  // CPUs.
  func.func private @node_loads(%loads: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nodes = layout.constant @MAX_NODES
    scf.for %m = %c0 to %nodes step %c1 : i64 {
      %p = llvm.getelementptr %loads[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    scf.for %c = %c0 to %n step %c1 : i64 {
      %nd = func.call @sched_cpu_node(%c) : (i64) -> i64
      %r = func.call @run_rate(%c) : (i64) -> i64
      %p = llvm.getelementptr %loads[%nd] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %v1 = arith.addi %v, %r : i64
      llvm.store %v1, %p : i64, !llvm.ptr
    }
    return
  }

  // The least loaded node other than `mine` whose load (loads, from
  // node_loads) is at least 2 * bw below `myload` and that has an idle
  // CPU; -1 when none.  O(nodes).
  func.func private @cool_node(%mine: i64, %myload: i64, %bw: i64, %loads: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %neg = arith.constant -1 : i64
    %nodes = layout.constant @MAX_NODES
    %bw2 = arith.addi %bw, %bw : i64
    %r:2 = scf.for %m = %c0 to %nodes step %c1 iter_args(%best = %neg, %bl = %myload) -> (i64, i64) : i64 {
      %other = arith.cmpi ne, %m, %mine : i64
      %idle = llvm.call @sched_node_stat(%m, %c1) : (i64, i64) -> i64
      %hasidle = arith.cmpi sgt, %idle, %c0 : i64
      %cand = arith.andi %other, %hasidle : i1
      %res:2 = scf.if %cand -> (i64, i64) {
        %lp = llvm.getelementptr %loads[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %l = llvm.load %lp : !llvm.ptr -> i64
        %gap = arith.subi %myload, %l : i64
        %wide = arith.cmpi sge, %gap, %bw2 : i64
        %less = arith.cmpi slt, %l, %bl : i64
        %take = arith.andi %wide, %less : i1
        %nb = arith.select %take, %m, %best : i64
        %nl = arith.select %take, %l, %bl : i64
        scf.yield %nb, %nl : i64, i64
      } else {
        scf.yield %best, %bl : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    return %r#0 : i64
  }

  // Interrupts disabled, cur running on cpu (not the idle task).
  func.func @sched_membw_tick(%cpu: i64, %cur: !llvm.ptr) {
    %nodes = layout.constant @MAX_NODES
    %loads = llvm.alloca %nodes x i64 : (i64) -> !llvm.ptr
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %neg = arith.constant -1 : i64
    %true = arith.constant true
    %f = arith.constant false
    %bw = layout.load %cur, @task::@membw : !llvm.ptr -> i64
    %rp = work.percpu_ref @percpu::@membw_run
    llvm.store %bw, %rp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
    %heavyc = layout.constant @MEMBW_HEAVY
    %heavy = arith.cmpi sge, %bw, %heavyc : i64
    %pin = layout.load %cur, @task::@pin : !llvm.ptr -> i64
    %free = arith.cmpi eq, %pin, %c0 : i64
    %cls = layout.load %cur, @task::@class : !llvm.ptr -> i64
    %fair = arith.cmpi ne, %cls, %c3 : i64
    %mt = layout.load %cur, @task::@mig_to : !llvm.ptr -> i64
    %unmarked = arith.cmpi eq, %mt, %c0 : i64
    %now = llvm.call @clock_coarse_ns() : () -> i64
    %at = layout.load %cur, @task::@mig_at : !llvm.ptr -> i64
    %since = arith.subi %now, %at : i64
    %gap = layout.constant @MEMBW_MOVE_NS
    %rested = arith.cmpi sge, %since, %gap : i64
    %a0 = arith.andi %heavy, %free : i1
    %a1 = arith.andi %a0, %fair : i1
    %a2 = arith.andi %a1, %unmarked : i1
    %go = arith.andi %a2, %rested : i1
    scf.if %go {
      %mine = func.call @sched_cpu_node(%cpu) : (i64) -> i64
      %stamps = llvm.mlir.addressof @node_push_ns : !llvm.ptr
      %stamp = llvm.getelementptr %stamps[%mine] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %last = llvm.load %stamp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
      func.call @node_loads(%loads) : (!llvm.ptr) -> ()
      %mp = llvm.getelementptr %loads[%mine] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %myload = llvm.load %mp : !llvm.ptr -> i64
      %m = func.call @cool_node(%mine, %myload, %bw, %loads) : (i64, i64, i64, !llvm.ptr) -> i64
      %hasm = arith.cmpi ne, %m, %neg : i64
      %sample = arith.constant 1000000 : i64
      %elapsed = arith.subi %now, %last : i64
      %settled = arith.cmpi sge, %elapsed, %sample : i64
      %try = arith.andi %settled, %hasm : i1
      %push = scf.if %try -> (i1) {
        %pair = llvm.cmpxchg %stamp, %last, %now monotonic monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.yield %won : i1
      } else {
        scf.yield %f : i1
      }
      %t0 = scf.if %push -> (i64) {
        %x = llvm.call @sched_claim_idle_in(%cpu, %m, %f) : (i64, i64, i1) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %neg : i64
      }
      %none = arith.cmpi eq, %t0, %neg : i64
      %t = scf.if %none -> (i64) {
        // A heavy SMT sibling: a whole idle core of this node.
        %s = llvm.call @steal_order(%cpu, %c0) : (i64, i64) -> i64
        %hass = arith.cmpi ne, %s, %neg : i64
        %sib = scf.if %hass -> (i1) {
          %lvl = llvm.call @topology_level(%cpu, %s) : (i64, i64) -> i64
          %same = arith.cmpi eq, %lvl, %c0 : i64
          %sr = func.call @run_rate(%s) : (i64) -> i64
          %sh = arith.cmpi sge, %sr, %heavyc : i64
          %b = arith.andi %same, %sh : i1
          scf.yield %b : i1
        } else {
          scf.yield %f : i1
        }
        %y = scf.if %sib -> (i64) {
          %x = llvm.call @sched_claim_idle_in(%cpu, %mine, %true) : (i64, i64, i1) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %neg : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %t0 : i64
      }
      %found = arith.cmpi ne, %t, %neg : i64
      scf.if %found {
        // The claimed CPU counts as searching until it runs: wake it, so a
        // task that blocks before its push does not leave it counted.
        llvm.call @sched_kick(%t) : (i64) -> ()
        %t1 = arith.addi %t, %c1 : i64
        layout.store %t1, %cur, @task::@mig_to : i64, !llvm.ptr
        layout.store %now, %cur, @task::@mig_at : i64, !llvm.ptr
        %nr = work.percpu_ref @percpu::@need_resched
        llvm.store %c1, %nr : i64, !llvm.ptr
      }
    }
    return
  }
}
