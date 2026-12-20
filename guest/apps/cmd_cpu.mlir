// Shell command `cpu` (guest/apps/commands.txt).  `cpu online N` and
// `cpu offline N` bring CPU N online or take it offline
// (sched/hotplug.mlir).  Plain `cpu`: one line per CPU with its state and
// the time accounting of sched/account.mlir, interrupt and host steal time
// in milliseconds ("-" for steal without KVM steal time), the queue-delay
// EWMA in microseconds and the work-stealing counters (steals, items
// stolen, failed steals: idle searches that found no work, empty probes:
// listed deques a node-guided search found empty; sched/distribute.mlir)
// and the continuation frames allocated there (sched/continuation.mlir)
// and its busy and idle time in milliseconds since it entered the
// scheduler (task-clock time: sched_cpu_stat 9 and 8), then one line per
// NUMA node with its searching and idle CPUs
// (sched/idle.mlir), its CPUs with stealable deque work
// (sched/distribute.mlir) and its memory-bandwidth load
// in MB/s (sched/membw.mlir), the joint resource controller's state
// (core/resctl.mlir: CPU load level, background level, read-ahead shift),
// then the previous command line's job
// (sched/job.mlir): CPU time of it and everything it started, and its
// completed / announced useful units.
// O(CPUs) per call.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @s_head("  CPU STATE    IRQ ms STEAL ms QDELAY us   STEALS   STOLEN   FAILED    EMPTY   FRAMES    BUSY ms    IDLE ms\0A\00")
  llvm.mlir.global internal constant @s_on(" online \00")
  llvm.mlir.global internal constant @s_offl(" offline\00")
  llvm.mlir.global internal constant @w_online("online\00")
  llvm.mlir.global internal constant @w_offline("offline\00")
  llvm.mlir.global internal constant @s_fail("cpu\00")
  llvm.mlir.global external constant @sh_usage_cpu() : !llvm.array<0 x i8>
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sched_cpu_online(i64) -> i1
  llvm.func @sched_cpu_offline(i64) -> i64
  llvm.func @sched_cpu_online_up(i64) -> i64
  llvm.mlir.global internal constant @s_none("       -\00")
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @sh_last_job(!llvm.ptr) -> !llvm.ptr
  llvm.func @sched_job_stat(!llvm.ptr, i64) -> i64
  llvm.func @sh_putfrac(!llvm.ptr, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @s_job("last command: cpu \00")
  llvm.mlir.global external @acpi_numa_nodes() : i64
  llvm.func @sched_node_stat(i64, i64) -> i64
  llvm.mlir.global internal constant @s_node("node \00")
  llvm.mlir.global internal constant @s_srch(": searching \00")
  llvm.mlir.global internal constant @s_idle(", idle \00")
  llvm.mlir.global internal constant @s_work(", stealable \00")
  llvm.mlir.global internal constant @s_bw(", bandwidth \00")
  llvm.mlir.global internal constant @s_mbs(" MB/s\0A\00")
  llvm.func @resctl_stat(i64) -> i64
  llvm.mlir.global internal constant @s_rc0("resources: cpu level \00")
  llvm.mlir.global internal constant @s_rc1(", background level \00")
  llvm.mlir.global internal constant @s_rc2(", read-ahead shift \00")
  llvm.mlir.global internal constant @s_ms(" ms, units \00")

  // Milliseconds of `ns` right-aligned in `w` columns.
  func.func private @ms(%ctx: !llvm.ptr, %ns: i64, %w: i64) {
    %mega = arith.constant 1000000 : i64
    %sp = arith.constant 32 : i8
    %v = arith.divui %ns, %mega : i64
    %r = llvm.call @sh_putpad(%ctx, %v, %w, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
    return
  }

  func.func @sh_cmd_cpu(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %plain = arith.cmpi eq, %argc, %c1 : i64
    %r = scf.if %plain -> (i64) {
      %v = func.call @show(%ctx) : (!llvm.ptr) -> i64
      scf.yield %v : i64
    } else {
      %three = arith.cmpi eq, %argc, %c3 : i64
      %v = scf.if %three -> (i64) {
        %w = func.call @change(%ctx) : (!llvm.ptr) -> i64
        scf.yield %w : i64
      } else {
        %u = llvm.mlir.addressof @sh_usage_cpu : !llvm.ptr
        %w = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %w : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  // cpu online|offline N
  func.func private @change(%ctx: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c1a = arith.constant 1 : i64
    %on = llvm.mlir.addressof @w_online : !llvm.ptr
    %off = llvm.mlir.addressof @w_offline : !llvm.ptr
    %isup = llvm.call @sh_arg_is(%ctx, %c1, %on) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isdown = llvm.call @sh_arg_is(%ctx, %c1, %off) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %np = llvm.alloca %c1a x i64 : (i64) -> !llvm.ptr
    %a = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
    %pr = llvm.call @sh_parse_u64(%a, %al, %np) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %c0 = arith.constant 0 : i64
    %num = arith.cmpi eq, %pr, %c0 : i64
    %verb = arith.ori %isup, %isdown : i1
    %ok = arith.andi %verb, %num : i1
    %r = scf.if %ok -> (i64) {
      %cpu = llvm.load %np : !llvm.ptr -> i64
      %st = scf.if %isup -> (i64) {
        %v = llvm.call @sched_cpu_online_up(%cpu) : (i64) -> i64
        scf.yield %v : i64
      } else {
        %v = llvm.call @sched_cpu_offline(%cpu) : (i64) -> i64
        scf.yield %v : i64
      }
      %bad = arith.cmpi slt, %st, %c0 : i64
      %res = scf.if %bad -> (i64) {
        %m = llvm.mlir.addressof @s_fail : !llvm.ptr
        %f = llvm.call @sh_fail(%ctx, %m, %st) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %d = func.call @show(%ctx) : (!llvm.ptr) -> i64
        scf.yield %d : i64
      }
      scf.yield %res : i64
    } else {
      %u = llvm.mlir.addressof @sh_usage_cpu : !llvm.ptr
      %w = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %w : i64
    }
    return %r : i64
  }

  func.func private @show(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %c3b = arith.constant 3 : i64
    %sp = arith.constant 32 : i8
    %nl = arith.constant 10 : i8
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %h = llvm.mlir.addressof @s_head : !llvm.ptr
    %a = llvm.call @sh_puts(%ctx, %h) : (!llvm.ptr, !llvm.ptr) -> i64
    scf.for %cpu = %c0 to %n step %c1 : i64 {
      %b = llvm.call @sh_putpad(%ctx, %cpu, %c5, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %onl = llvm.call @sched_cpu_online(%cpu) : (i64) -> i1
      %son = llvm.mlir.addressof @s_on : !llvm.ptr
      %soff = llvm.mlir.addressof @s_offl : !llvm.ptr
      %sst = arith.select %onl, %son, %soff : !llvm.ptr
      %bb = llvm.call @sh_puts(%ctx, %sst) : (!llvm.ptr, !llvm.ptr) -> i64
      %irq = llvm.call @sched_cpu_stat(%cpu, %c0) : (i64, i64) -> i64
      func.call @ms(%ctx, %irq, %c9) : (!llvm.ptr, i64, i64) -> ()
      %st = llvm.call @sched_cpu_stat(%cpu, %c1) : (i64, i64) -> i64
      %nost = arith.cmpi slt, %st, %c0 : i64
      scf.if %nost {
        %s = llvm.mlir.addressof @s_none : !llvm.ptr
        %x = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
      } else {
        func.call @ms(%ctx, %st, %c9) : (!llvm.ptr, i64, i64) -> ()
      }
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c10 = arith.constant 10 : i64
      %c1000 = arith.constant 1000 : i64
      %qd = llvm.call @sched_cpu_stat(%cpu, %c2) : (i64, i64) -> i64
      %qus = arith.divui %qd, %c1000 : i64
      %f = llvm.call @sh_putpad(%ctx, %qus, %c10, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %sn = llvm.call @sched_cpu_stat(%cpu, %c3) : (i64, i64) -> i64
      %g = llvm.call @sh_putpad(%ctx, %sn, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %sk = llvm.call @sched_cpu_stat(%cpu, %c4) : (i64, i64) -> i64
      %h2 = llvm.call @sh_putpad(%ctx, %sk, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %c5f = arith.constant 5 : i64
      %sf = llvm.call @sched_cpu_stat(%cpu, %c5f) : (i64, i64) -> i64
      %h3 = llvm.call @sh_putpad(%ctx, %sf, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %c6e = arith.constant 6 : i64
      %se = llvm.call @sched_cpu_stat(%cpu, %c6e) : (i64, i64) -> i64
      %h4 = llvm.call @sh_putpad(%ctx, %se, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %c7f = arith.constant 7 : i64
      %fr = llvm.call @sched_cpu_stat(%cpu, %c7f) : (i64, i64) -> i64
      %h5 = llvm.call @sh_putpad(%ctx, %fr, %c9, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %c8k = arith.constant 8 : i64
      %c9k = arith.constant 9 : i64
      %c11 = arith.constant 11 : i64
      %busy = llvm.call @sched_cpu_stat(%cpu, %c9k) : (i64, i64) -> i64
      func.call @ms(%ctx, %busy, %c11) : (!llvm.ptr, i64, i64) -> ()
      %idle = llvm.call @sched_cpu_stat(%cpu, %c8k) : (i64, i64) -> i64
      func.call @ms(%ctx, %idle, %c11) : (!llvm.ptr, i64, i64) -> ()
      %e = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    %ng = llvm.mlir.addressof @acpi_numa_nodes : !llvm.ptr
    %nn0 = llvm.load %ng : !llvm.ptr -> i64
    %nn = arith.maxui %nn0, %c1 : i64
    scf.for %node = %c0 to %nn step %c1 : i64 {
      %c2 = arith.constant 2 : i64
      %s0 = llvm.mlir.addressof @s_node : !llvm.ptr
      %w0 = llvm.call @sh_puts(%ctx, %s0) : (!llvm.ptr, !llvm.ptr) -> i64
      %w1 = llvm.call @sh_putpad(%ctx, %node, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %s1 = llvm.mlir.addressof @s_srch : !llvm.ptr
      %w2 = llvm.call @sh_puts(%ctx, %s1) : (!llvm.ptr, !llvm.ptr) -> i64
      %vs = llvm.call @sched_node_stat(%node, %c0) : (i64, i64) -> i64
      %w3 = llvm.call @sh_putpad(%ctx, %vs, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %s2 = llvm.mlir.addressof @s_idle : !llvm.ptr
      %w4 = llvm.call @sh_puts(%ctx, %s2) : (!llvm.ptr, !llvm.ptr) -> i64
      %vi = llvm.call @sched_node_stat(%node, %c1) : (i64, i64) -> i64
      %w5 = llvm.call @sh_putpad(%ctx, %vi, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %sw = llvm.mlir.addressof @s_work : !llvm.ptr
      %w5a = llvm.call @sh_puts(%ctx, %sw) : (!llvm.ptr, !llvm.ptr) -> i64
      %c3w = arith.constant 3 : i64
      %vw = llvm.call @sched_node_stat(%node, %c3w) : (i64, i64) -> i64
      %w5b = llvm.call @sh_putpad(%ctx, %vw, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %s3 = llvm.mlir.addressof @s_bw : !llvm.ptr
      %w6 = llvm.call @sh_puts(%ctx, %s3) : (!llvm.ptr, !llvm.ptr) -> i64
      %vb = llvm.call @sched_node_stat(%node, %c2) : (i64, i64) -> i64
      %w7 = llvm.call @sh_putpad(%ctx, %vb, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %s4 = llvm.mlir.addressof @s_mbs : !llvm.ptr
      %w8 = llvm.call @sh_puts(%ctx, %s4) : (!llvm.ptr, !llvm.ptr) -> i64
    }
    %rcs = llvm.alloca %c3b x !llvm.ptr : (i64) -> !llvm.ptr
    %r0p = llvm.mlir.addressof @s_rc0 : !llvm.ptr
    %r1p = llvm.mlir.addressof @s_rc1 : !llvm.ptr
    %r2p = llvm.mlir.addressof @s_rc2 : !llvm.ptr
    llvm.store %r0p, %rcs : !llvm.ptr, !llvm.ptr
    %q1 = llvm.getelementptr %rcs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %r1p, %q1 : !llvm.ptr, !llvm.ptr
    %q2 = llvm.getelementptr %rcs[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %r2p, %q2 : !llvm.ptr, !llvm.ptr
    scf.for %k = %c0 to %c3b step %c1 : i64 {
      %lp = llvm.getelementptr %rcs[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %lab = llvm.load %lp : !llvm.ptr -> !llvm.ptr
      %w = llvm.call @sh_puts(%ctx, %lab) : (!llvm.ptr, !llvm.ptr) -> i64
      %v = llvm.call @resctl_stat(%k) : (i64) -> i64
      %w2 = llvm.call @sh_putpad(%ctx, %v, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
    }
    %wn = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    %job = llvm.call @sh_last_job(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %job, %z : !llvm.ptr
    scf.if %has {
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %mega = arith.constant 1000000 : i64
      %sj = llvm.mlir.addressof @s_job : !llvm.ptr
      %a1 = llvm.call @sh_puts(%ctx, %sj) : (!llvm.ptr, !llvm.ptr) -> i64
      %ns = llvm.call @sched_job_stat(%job, %c0) : (!llvm.ptr, i64) -> i64
      %a2 = llvm.call @sh_putfrac(%ctx, %ns, %mega, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
      %sm = llvm.mlir.addressof @s_ms : !llvm.ptr
      %a3 = llvm.call @sh_puts(%ctx, %sm) : (!llvm.ptr, !llvm.ptr) -> i64
      %d = llvm.call @sched_job_stat(%job, %c1) : (!llvm.ptr, i64) -> i64
      %a4 = llvm.call @sh_putpad(%ctx, %d, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %slash = arith.constant 47 : i8
      %a5 = llvm.call @sh_putc(%ctx, %slash) : (!llvm.ptr, i8) -> i64
      %pl = llvm.call @sched_job_stat(%job, %c2) : (!llvm.ptr, i64) -> i64
      %a6 = llvm.call @sh_putpad(%ctx, %pl, %c1, %sp) : (!llvm.ptr, i64, i64, i8) -> i64
      %a7 = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    }
    return %c0 : i64
  }
}
