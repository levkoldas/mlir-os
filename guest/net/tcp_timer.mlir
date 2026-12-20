// TCP timers and the TCP task (net/tcp_timer.mlir).
//
// Timers (spec §11.4) use the per-CPU timing wheel (sched/wheel.mlir) with
// one wheel node per TCB armed for the earliest of its deadlines:
// retransmission (RFC 6298; 200 ms minimum as in Linux, 1 s before the
// first sample, 60 s maximum, net/tcp_cc.mlir), delayed ACK (40 ms, at least every second
// segment is acknowledged at once, RFC 9293 §3.8.6.3 / RFC 5681 §4.2: at
// most 500 ms), keepalive (RFC 9293 §3.8.4; idle time set per socket, 75 s
// probe interval capped by the idle time, 9 unanswered probes abort),
// zero-window probe (persist; RTO-based, doubling, at most 60 s;
// zero-length segment at snd.una - 1), TLP and RACK reorder (tcp_out),
// TIME-WAIT (2 MSL with MSL = 30 s) and the FIN-WAIT-2 timeout of an
// orphaned connection (60 s).  A connection that times out (retransmission
// or keepalive) reports the last ICMP soft error it recorded instead of
// -ETIMEDOUT (RFC 1122 §4.2.3.9; net/tcp_in.mlir tcp_icmp_error).  The wheel callback runs in interrupt
// context and only queues the TCB for a TCP worker, which runs the expired
// deadlines under the TCB lock and re-arms the node.  Inserting and
// cancelling are O(1).
//
// TCP workers (spec §11.4): one per CPU online at tcp_init (CPUs that come
// up later share worker cpu mod n), each a task started near its CPU
// (work.spawn near: it prefers that CPU, an idle CPU may take it while it
// waits) with its own @tcp_worker_q: the event queue the wheel callbacks
// of its CPU fill (wheels are per CPU and a TCB's timer is armed on the
// CPU that last handled the connection, so the TCB is usually still warm
// there), and the loopback queue of the flows hashed to it (tcp_emit:
// a symmetric hash of both endpoints, so each connection's segments stay
// in order on one worker).  This is the structure of Linux's per-CPU
// timer softirqs and per-CPU `softnet_data` backlogs; it replaces one
// global TCP task with one interrupt-saving lock per event and per
// looped-back segment, which capped retransmission, delayed-ACK,
// keepalive and loopback processing at one CPU.  The queue locks are
// per worker, so producers on different CPUs never share one.  A TCB is
// on at most one queue (@tcp_conn::@queued, claimed by CAS).
module {
  llvm.mlir.global external @tcp_secret() : !llvm.array<6 x i64>
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @free(!llvm.ptr)
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @wheel_add(!llvm.ptr, i64) -> i64
  llvm.func @wheel_cancel(!llvm.ptr) -> i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_bytes(!llvm.ptr, i64)
  llvm.func @ip_output(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @ip_register_proto_sg(i64, !llvm.ptr) -> i64
  llvm.func @tcpo_send_ack(!llvm.ptr)
  llvm.func @tcpo_send_probe(!llvm.ptr, i64)
  llvm.func @tcpo_on_rto(!llvm.ptr, i64) -> i64
  llvm.func @tcpo_on_tlp(!llvm.ptr, i64)
  llvm.func @tcpo_on_reorder(!llvm.ptr, i64)
  llvm.func @tcpo_una_seq(!llvm.ptr) -> i64
  llvm.func @tcpo_nxt_seq(!llvm.ptr) -> i64
  llvm.func @tcpo_rto(!llvm.ptr) -> i64
  func.func private @tcp_state(!llvm.ptr) -> i64
  func.func private @tcp_count(i64)
  func.func private @tcp_ref_put(!llvm.ptr)
  func.func private @tcp_lock(!llvm.ptr)
  func.func private @tcp_q_pop(!llvm.ptr) -> !llvm.ptr
  func.func private @tcp_unlock_tx(!llvm.ptr)
  func.func private @tcp_set_closed(!llvm.ptr, i64)
  func.func private @tcp_finish(!llvm.ptr, i64)
  func.func private @tcp_input(!llvm.ptr)

  llvm.mlir.global internal @inited(0 : i64) {alignment = 8 : i64} : i64
  // MAX_CPUS @tcp_worker_q records (TCP_WORKER_Q_BYTES each) and the
  // number of workers.
  llvm.mlir.global internal @wqs() {alignment = 64 : i64} : !llvm.array<8192 x i8> {
    %z = llvm.mlir.zero : !llvm.array<8192 x i8>
    llvm.return %z : !llvm.array<8192 x i8>
  }
  llvm.mlir.global internal @nworkers(1 : i64) {alignment = 8 : i64} : i64

  //===-- timers ----------------------------------------------------------===//

  // Worker queue for key k (a CPU id or a flow hash): k mod workers.
  func.func @tcp_worker_q(%k: i64) -> !llvm.ptr {
    %g = llvm.mlir.addressof @nworkers : !llvm.ptr
    %n = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %i = arith.remui %k, %n : i64
    %sz = layout.constant @TCP_WORKER_Q_BYTES
    %o = arith.muli %i, %sz : i64
    %b = llvm.mlir.addressof @wqs : !llvm.ptr
    %p = llvm.getelementptr %b[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Wheel callback (interrupt context, on the CPU whose wheel held the
  // timer): hand the TCB to that CPU's worker, transferring the timer's
  // reference.
  func.func @tcp_timer_fire(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    layout.store %c0, %t, @tcp_conn::@armed atomic release : i64, !llvm.ptr
    %cp = work.percpu_ref @percpu::@cpu_id
    %cpu = llvm.load %cp : !llvm.ptr -> i64
    %wq = func.call @tcp_worker_q(%cpu) : (i64) -> !llvm.ptr
    func.call @evq_push(%wq, %t) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Queues t for worker wq, consuming one reference (kept by the queue
  // unless t is already queued on some worker, which holds its own).
  func.func private @evq_push(%wq: !llvm.ptr, %t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %qf = layout.addr %t, @tcp_conn::@queued : !llvm.ptr
    %x = llvm.cmpxchg %qf, %c0, %c1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    %fresh = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    scf.if %fresh {
      %q = layout.addr %wq, @tcp_worker_q::@evq : !llvm.ptr
      %fl = native.irq_save
      llvm.call @spin_lock(%q) : (!llvm.ptr) -> ()
      layout.store %null, %t, @tcp_conn::@ev_next : !llvm.ptr, !llvm.ptr
      %tail = layout.load %q, @tcp_queue::@tail : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
      scf.if %empty {
        layout.store %t, %q, @tcp_queue::@head : !llvm.ptr, !llvm.ptr
      } else {
        layout.store %t, %tail, @tcp_conn::@ev_next : !llvm.ptr, !llvm.ptr
      }
      layout.store %t, %q, @tcp_queue::@tail : !llvm.ptr, !llvm.ptr
      llvm.call @spin_unlock(%q) : (!llvm.ptr) -> ()
      native.irq_restore %fl
      %w = layout.addr %wq, @tcp_worker_q::@wq : !llvm.ptr
      work.wake %w, %c0
    } else {
      // The queue's reference keeps the count above zero; the worker that
      // pops t runs every deadline due by then.
      %rp = layout.addr %t, @tcp_conn::@refs : !llvm.ptr
      %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
    }
    return
  }

  func.func private @evq_pop(%wq: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %q = layout.addr %wq, @tcp_worker_q::@evq : !llvm.ptr
    %fl = native.irq_save
    llvm.call @spin_lock(%q) : (!llvm.ptr) -> ()
    %h = layout.load %q, @tcp_queue::@head : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %h, %null : !llvm.ptr
    scf.if %some {
      %next = layout.load %h, @tcp_conn::@ev_next : !llvm.ptr -> !llvm.ptr
      layout.store %next, %q, @tcp_queue::@head : !llvm.ptr, !llvm.ptr
      %none = llvm.icmp "eq" %next, %null : !llvm.ptr
      scf.if %none {
        layout.store %null, %q, @tcp_queue::@tail : !llvm.ptr, !llvm.ptr
      }
      layout.store %c0, %h, @tcp_conn::@queued atomic release : i64, !llvm.ptr
    }
    llvm.call @spin_unlock(%q) : (!llvm.ptr) -> ()
    native.irq_restore %fl
    return %h : !llvm.ptr
  }

  // Re-arms the wheel node for the earliest deadline (TCB lock held).
  func.func @tcp_timer_update(%t: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %ms = arith.constant 1000000 : i64
    %msm1 = arith.constant 999999 : i64
    %max = arith.constant -1 : i64
    %ndl = layout.constant @TCP_DEADLINES
    %due = layout.addr %t, @tcp_conn::@rto_due : !llvm.ptr
    %next = scf.for %i = %c0 to %ndl step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %dp = llvm.getelementptr %due[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %d = llvm.load %dp : !llvm.ptr -> i64
      %set = arith.cmpi ne, %d, %c0 : i64
      %none = arith.cmpi eq, %m, %c0 : i64
      %lt = arith.cmpi ult, %d, %m : i64
      %better = arith.ori %none, %lt : i1
      %take = arith.andi %set, %better : i1
      %r = arith.select %take, %d, %m : i64
      scf.yield %r : i64
    }
    %node = layout.addr %t, @tcp_conn::@node : !llvm.ptr
    %armed = layout.load %t, @tcp_conn::@armed atomic acquire : !llvm.ptr -> i64
    %isarmed = arith.cmpi ne, %armed, %c0 : i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %ahead = arith.subi %next, %now : i64
    %pos = arith.cmpi sgt, %ahead, %c0 : i64
    %a1 = arith.addi %ahead, %msm1 : i64
    %dms0 = arith.divsi %a1, %ms : i64
    %dms1 = arith.select %pos, %dms0, %c1 : i64
    %dms = arith.maxsi %dms1, %c1 : i64
    %want = arith.cmpi ne, %next, %c0 : i64
    %true = arith.constant true
    %nowant = arith.xori %want, %true : i1
    %rp = layout.addr %t, @tcp_conn::@refs : !llvm.ptr
    scf.if %nowant {
      scf.if %isarmed {
        %x = llvm.call @wheel_cancel(%node) : (!llvm.ptr) -> i64
        %took = arith.cmpi eq, %x, %c1 : i64
        scf.if %took {
          layout.store %c0, %t, @tcp_conn::@armed atomic release : i64, !llvm.ptr
          %o = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
        }
      }
    } else {
      scf.if %isarmed {
        %ad = layout.load %t, @tcp_conn::@armed_due : !llvm.ptr -> i64
        %later = arith.cmpi ugt, %ad, %next : i64
        scf.if %later {
          %x = llvm.call @wheel_cancel(%node) : (!llvm.ptr) -> i64
          %took = arith.cmpi eq, %x, %c1 : i64
          scf.if %took {
            %y = llvm.call @wheel_add(%node, %dms) : (!llvm.ptr, i64) -> i64
            layout.store %next, %t, @tcp_conn::@armed_due : i64, !llvm.ptr
          }
        }
      } else {
        %o = llvm.atomicrmw add %rp, %c1 acq_rel : !llvm.ptr, i64
        layout.store %c1, %t, @tcp_conn::@armed atomic release : i64, !llvm.ptr
        layout.store %next, %t, @tcp_conn::@armed_due : i64, !llvm.ptr
        %y = llvm.call @wheel_add(%node, %dms) : (!llvm.ptr, i64) -> i64
        %fail = arith.cmpi ne, %y, %c0 : i64
        scf.if %fail {
          layout.store %c0, %t, @tcp_conn::@armed atomic release : i64, !llvm.ptr
          %o2 = llvm.atomicrmw sub %rp, %c1 acq_rel : !llvm.ptr, i64
        }
      }
    }
    return
  }

  //===-- the TCP task ----------------------------------------------------===//

  // Expired deadlines of t (lock held).
  // Error of a connection that timed out: its ICMP soft error, else
  // -ETIMEDOUT.
  func.func private @timeout_err(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %etimedout = arith.constant -110 : i64
    %cold = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
    %se = layout.load %cold, @tcp_cold::@soft_err : !llvm.ptr -> i64
    %has = arith.cmpi ne, %se, %c0 : i64
    %e = arith.select %has, %se, %etimedout : i64
    return %e : i64
  }

  func.func private @run_timers(%t: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c13 = arith.constant 13 : i64
    %ms = arith.constant 1000000 : i64
    %ka_intvl = arith.constant 75000000000 : i64
    %maxp = arith.constant 60000000000 : i64
    %mask = arith.constant 4294967295 : i64
    %st0 = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
    %live0 = arith.cmpi ne, %st0, %c0 : i64
    scf.if %live0 {
      %rd = layout.load %t, @tcp_conn::@rto_due : !llvm.ptr -> i64
      %r1 = arith.cmpi ne, %rd, %c0 : i64
      %r2 = arith.cmpi sle, %rd, %now : i64
      %rto = arith.andi %r1, %r2 : i1
      scf.if %rto {
        %n = llvm.call @tcpo_on_rto(%t, %now) : (!llvm.ptr, i64) -> i64
        %st = func.call @tcp_state(%t) : (!llvm.ptr) -> i64
        %syns = arith.cmpi sle, %st, %c3 : i64
        %c6 = arith.constant 6 : i64
        %c15 = arith.constant 15 : i64
        %lim = arith.select %syns, %c6, %c15 : i64
        %over = arith.cmpi sgt, %n, %lim : i64
        scf.if %over {
          func.call @tcp_count(%c13) : (i64) -> ()
          %te = func.call @timeout_err(%t) : (!llvm.ptr) -> i64
          func.call @tcp_set_closed(%t, %te) : (!llvm.ptr, i64) -> ()
        }
      }
      %td = layout.load %t, @tcp_conn::@tlp_due : !llvm.ptr -> i64
      %t1 = arith.cmpi ne, %td, %c0 : i64
      %t2 = arith.cmpi sle, %td, %now : i64
      %tlp = arith.andi %t1, %t2 : i1
      scf.if %tlp {
        llvm.call @tcpo_on_tlp(%t, %now) : (!llvm.ptr, i64) -> ()
      }
      %od = layout.load %t, @tcp_conn::@reorder_due : !llvm.ptr -> i64
      %o1 = arith.cmpi ne, %od, %c0 : i64
      %o2 = arith.cmpi sle, %od, %now : i64
      %reo = arith.andi %o1, %o2 : i1
      scf.if %reo {
        llvm.call @tcpo_on_reorder(%t, %now) : (!llvm.ptr, i64) -> ()
      }
      %dd = layout.load %t, @tcp_conn::@delack_due : !llvm.ptr -> i64
      %d1 = arith.cmpi ne, %dd, %c0 : i64
      %d2 = arith.cmpi sle, %dd, %now : i64
      %da = arith.andi %d1, %d2 : i1
      scf.if %da {
        layout.store %c0, %t, @tcp_conn::@delack_due : i64, !llvm.ptr
        llvm.call @tcpo_send_ack(%t) : (!llvm.ptr) -> ()
      }
      %pd = layout.load %t, @tcp_conn::@persist_due : !llvm.ptr -> i64
      %p1 = arith.cmpi ne, %pd, %c0 : i64
      %p2 = arith.cmpi sle, %pd, %now : i64
      %per = arith.andi %p1, %p2 : i1
      scf.if %per {
        %una = llvm.call @tcpo_una_seq(%t) : (!llvm.ptr) -> i64
        %u0 = arith.addi %una, %mask : i64
        %u1 = arith.andi %u0, %mask : i64
        llvm.call @tcpo_send_probe(%t, %u1) : (!llvm.ptr, i64) -> ()
        %cold135 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %pc = layout.load %cold135, @tcp_cold::@persist_backoff : !llvm.ptr -> i64
        %pc1 = arith.addi %pc, %c1 : i64
        %c10 = arith.constant 10 : i64
        %pcc = arith.minui %pc1, %c10 : i64
        %cold136 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        layout.store %pcc, %cold136, @tcp_cold::@persist_backoff : i64, !llvm.ptr
        %prto = llvm.call @tcpo_rto(%t) : (!llvm.ptr) -> i64
        %b = arith.shli %prto, %pcc : i64
        %bb = arith.minui %b, %maxp : i64
        %x = arith.addi %now, %bb : i64
        layout.store %x, %t, @tcp_conn::@persist_due : i64, !llvm.ptr
      }
      %kd = layout.load %t, @tcp_conn::@ka_due : !llvm.ptr -> i64
      %k1 = arith.cmpi ne, %kd, %c0 : i64
      %k2 = arith.cmpi sle, %kd, %now : i64
      %ka = arith.andi %k1, %k2 : i1
      scf.if %ka {
        %cold137 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
        %idlems = layout.load %cold137, @tcp_cold::@ka_idle_ms : !llvm.ptr -> i64
        %idle = arith.muli %idlems, %ms : i64
        %last = layout.load %t, @tcp_conn::@last_rx : !llvm.ptr -> i64
        %since = arith.subi %now, %last : i64
        %quiet = arith.cmpi sge, %since, %idle : i64
        %off = arith.cmpi eq, %idlems, %c0 : i64
        scf.if %off {
          layout.store %c0, %t, @tcp_conn::@ka_due : i64, !llvm.ptr
        } else {
          scf.if %quiet {
            %cold138 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
            %probes = layout.load %cold138, @tcp_cold::@ka_probes : !llvm.ptr -> i64
            %c9 = arith.constant 9 : i64
            %dead = arith.cmpi sge, %probes, %c9 : i64
            scf.if %dead {
              func.call @tcp_count(%c13) : (i64) -> ()
              %ke = func.call @timeout_err(%t) : (!llvm.ptr) -> i64
              func.call @tcp_set_closed(%t, %ke) : (!llvm.ptr, i64) -> ()
            } else {
              %nx = llvm.call @tcpo_nxt_seq(%t) : (!llvm.ptr) -> i64
              %n0 = arith.addi %nx, %mask : i64
              %n1 = arith.andi %n0, %mask : i64
              llvm.call @tcpo_send_probe(%t, %n1) : (!llvm.ptr, i64) -> ()
              %pr1 = arith.addi %probes, %c1 : i64
              %cold139 = layout.load %t, @tcp_conn::@cold : !llvm.ptr -> !llvm.ptr
              layout.store %pr1, %cold139, @tcp_cold::@ka_probes : i64, !llvm.ptr
              %iv = arith.minui %ka_intvl, %idle : i64
              %x = arith.addi %now, %iv : i64
              layout.store %x, %t, @tcp_conn::@ka_due : i64, !llvm.ptr
            }
          } else {
            %x = arith.addi %last, %idle : i64
            layout.store %x, %t, @tcp_conn::@ka_due : i64, !llvm.ptr
          }
        }
      }
      %wd = layout.load %t, @tcp_conn::@tw_due : !llvm.ptr -> i64
      %w1 = arith.cmpi ne, %wd, %c0 : i64
      %w2 = arith.cmpi sle, %wd, %now : i64
      %tw = arith.andi %w1, %w2 : i1
      scf.if %tw {
        func.call @tcp_set_closed(%t, %c0) : (!llvm.ptr, i64) -> ()
      }
    }
    return
  }

  func.func private @tcp_worker(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c16 = arith.constant 16 : i64
    %c11 = arith.constant 11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %k = llvm.ptrtoint %arg : !llvm.ptr to i64
    %wq = func.call @tcp_worker_q(%k) : (i64) -> !llvm.ptr
    %w = layout.addr %wq, @tcp_worker_q::@wq : !llvm.ptr
    %lq = layout.addr %wq, @tcp_worker_q::@lpq : !llvm.ptr
    %true = arith.constant true
    scf.while : () -> () {
      scf.condition(%true)
    } do {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %n1 = scf.while (%n = %c0) : (i64) -> i64 {
        %t = func.call @evq_pop(%wq) : (!llvm.ptr) -> !llvm.ptr
        %some = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %some {
          func.call @tcp_lock(%t) : (!llvm.ptr) -> ()
          %now = llvm.call @monotonic_ns() : () -> i64
          func.call @run_timers(%t, %now) : (!llvm.ptr, i64) -> ()
          func.call @tcp_finish(%t, %now) : (!llvm.ptr, i64) -> ()
          func.call @tcp_unlock_tx(%t) : (!llvm.ptr) -> ()
          func.call @tcp_ref_put(%t) : (!llvm.ptr) -> ()
        }
        %c1 = arith.constant 1 : i64
        %n2 = arith.addi %n, %c1 : i64
        scf.condition(%some) %n2 : i64
      } do {
      ^bb0(%n: i64):
        scf.yield %n : i64
      }
      %n3 = scf.while (%n = %n1) : (i64) -> i64 {
        %node = func.call @tcp_q_pop(%lq) : (!llvm.ptr) -> !llvm.ptr
        %some = llvm.icmp "ne" %node, %null : !llvm.ptr
        scf.if %some {
          %pkt = layout.load %node, @tcp_lpnode::@pkt : !llvm.ptr -> !llvm.ptr
          %src = layout.addr %node, @tcp_lpnode::@src : !llvm.ptr
          %dst = layout.addr %node, @tcp_lpnode::@dst : !llvm.ptr
          %r = llvm.call @ip_output(%pkt, %src, %dst, %c6, %c16) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
          %bad = arith.cmpi slt, %r, %c0 : i64
          scf.if %bad {
            func.call @tcp_count(%c11) : (i64) -> ()
          }
          llvm.call @free(%node) : (!llvm.ptr) -> ()
        }
        %c1 = arith.constant 1 : i64
        %n2 = arith.addi %n, %c1 : i64
        scf.condition(%some) %n2 : i64
      } do {
      ^bb0(%n: i64):
        scf.yield %n : i64
      }
      // Two loop exits count one empty probe each.
      %c2 = arith.constant 2 : i64
      %idle = arith.cmpi sle, %n3, %c2 : i64
      scf.if %idle {
        %v = work.wait %w
      }
      scf.yield
    }
    return %c0 : i64
  }

  func.func @tcp_init() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %g = llvm.mlir.addressof @inited : !llvm.ptr
    %x = llvm.cmpxchg %g, %c0, %c1 acq_rel acquire : !llvm.ptr, i64
    %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
    scf.if %won {
      %s = llvm.mlir.addressof @tcp_secret : !llvm.ptr
      %c48 = arith.constant 48 : i64
      llvm.call @rng_bytes(%s, %c48) : (!llvm.ptr, i64) -> ()
      // One worker per online CPU (at most MAX_CPUS), each near its CPU.
      %ncp = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %nc = llvm.load %ncp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %maxc = layout.constant @MAX_CPUS
      %nc1 = arith.maxsi %nc, %c1 : i64
      %nw = arith.minsi %nc1, %maxc : i64
      scf.for %i = %c0 to %nw step %c1 : i64 {
        %wq = func.call @tcp_worker_q(%i) : (i64) -> !llvm.ptr
        %w = layout.addr %wq, @tcp_worker_q::@wq : !llvm.ptr
        llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
      }
      %ng = llvm.mlir.addressof @nworkers : !llvm.ptr
      llvm.store %nw, %ng atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.for %i = %c0 to %nw step %c1 : i64 {
        %arg = llvm.inttoptr %i : i64 to !llvm.ptr
        %task = work.spawn @tcp_worker(%arg) io near %i
      }
      %fip = work.fn_addr @tcp_input
      // Scatter/gather: segments may arrive as fragment chains (merged
      // receive buffers, reassembled datagrams); tcp_input reads them in
      // place.
      %r = llvm.call @ip_register_proto_sg(%c6, %fip) : (i64, !llvm.ptr) -> i64
      llvm.store %c2, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    } else {
      scf.while : () -> () {
        %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
        %busy = arith.cmpi ne, %v, %c2 : i64
        scf.condition(%busy)
      } do {
        native.pause
        scf.yield
      }
    }
    return
  }
}
