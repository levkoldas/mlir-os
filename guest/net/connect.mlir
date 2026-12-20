// Connecting to a host name over TCP with Happy Eyeballs Version 2
// (RFC 8305).
//
//   net_connect_name(name, namelen, port, timeout_ns) -> sock | err
//       name: an IPv4 / IPv6 literal (net/addrtext.mlir ipa_parse; then a
//       plain tcp_connect) or a DNS name.  timeout_ns bounds resolution
//       and every attempt (< 0: no bound).  Returns the connected socket
//       (net/socket.mlir) or: the DNS error when no address was found
//       (-ENOENT when both families are NXDOMAIN / NODATA), the error of
//       the last failed attempt when every address failed, -ETIMEDOUT at
//       the deadline, -ENOMEM.
//
// Algorithm (RFC 8305):
//   §3  The AAAA query is sent first, the A query right after (dns_query,
//       net/dns.mlir; both answers arrive through callbacks).  Connecting
//       starts once the AAAA answer is in (positive or not), or 50 ms (the
//       Resolution Delay) after the A answer if AAAA is still missing; an
//       AAAA answer arriving later adds its addresses to the candidates.
//   §4  Candidates are taken alternately by family starting with IPv6
//       (First Address Family Count 1), each family in answer order; a
//       family with nothing left gives its turn to the other.
//   §5  One attempt starts at a time; the next starts when the Connection
//       Attempt Delay of 250 ms has passed since the previous start, or at
//       once when no attempt is running (the previous one failed).  At most
//       HE_MAX_ATTEMPTS = 16 attempts.
//   §6  The first attempt to reach ESTABLISHED wins; every other attempt
//       is cancelled (its connection is aborted) and an established loser
//       is closed.
// Each attempt runs as a detached I/O task that owns its connection
// (tcpi_connect, then waits on the connection's wait object); the caller
// cancels it by setting @he_attempt::@cancel and signalling that wait
// object under the context lock while the connection is still registered
// there.  The caller blocks on the context's wait object, which the DNS
// callbacks and the attempts signal, with a timed wait for the next delay
// boundary.  The context (@he_ctx, guest/layout/dns.mlir) is reference
// counted: the caller, each DNS callback not yet run and each attempt
// task; the last reference frees it, so late callbacks and attempts never
// touch freed memory.
// Cost: O(attempts) per wake-up of the caller (at most 16 attempts and two
// answers of up to 8 addresses each).
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @net_timed_wait(!llvm.ptr, i64) -> i1
  llvm.func @sched_detach(!llvm.ptr)
  llvm.func @ipa_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ipa_copy(!llvm.ptr, !llvm.ptr)
  llvm.func @tcp_connect(!llvm.ptr, i64, i64) -> i64
  llvm.func @tcpi_connect(!llvm.ptr, i64) -> i64
  llvm.func @tcpi_state(!llvm.ptr) -> i64
  llvm.func @tcpi_error(!llvm.ptr) -> i64
  llvm.func @tcpi_wait(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @tcp_close(!llvm.ptr)
  func.func private @dns_query(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  func.func private @dns_slot_fill(!llvm.ptr, i64, !llvm.ptr, i64)

  // Drops one reference; the last frees the context.
  func.func private @he_release(%he: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %rp = layout.addr %he, @he_ctx::@refs : !llvm.ptr
    %old = llvm.atomicrmw sub %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %last = arith.cmpi eq, %old, %c1 : i64
    scf.if %last {
      llvm.call @free(%he) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func private @he_wake(%he: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %w = layout.addr %he, @he_ctx::@wait : !llvm.ptr
    work.wake %w, %c0
    return
  }

  // dns_query callback: the answer into its slot (@dns_slot::@grp is the
  // context), then wake the caller.
  func.func private @he_dns_cb(%sl: !llvm.ptr, %status: i64, %addrs: !llvm.ptr, %n: i64) {
    %he = layout.load %sl, @dns_slot::@grp : !llvm.ptr -> !llvm.ptr
    %lk = layout.addr %he, @he_ctx::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    func.call @dns_slot_fill(%sl, %status, %addrs, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    func.call @he_wake(%he) : (!llvm.ptr) -> ()
    func.call @he_release(%he) : (!llvm.ptr) -> ()
    return
  }

  // Connection attempt task.  Outcome states: 2 failed (@err), 3
  // established (@sock), 4 cancelled.
  func.func private @he_attempt(%att: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %erefused = arith.constant -111 : i64
    %etime = arith.constant -110 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %he = layout.load %att, @he_attempt::@he : !llvm.ptr -> !llvm.ptr
    %port = layout.load %he, @he_ctx::@port : !llvm.ptr -> i64
    %dl = layout.load %he, @he_ctx::@deadline : !llvm.ptr -> i64
    %lk = layout.addr %he, @he_ctx::@lock : !llvm.ptr
    %a = layout.addr %att, @he_attempt::@addr : !llvm.ptr
    %ti = llvm.call @tcpi_connect(%a, %port) : (!llvm.ptr, i64) -> i64
    %bad = arith.cmpi slt, %ti, %c0 : i64
    cf.cond_br %bad, ^final(%c2, %ti : i64, i64), ^register
  ^register:
    %t = llvm.inttoptr %ti : i64 to !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    layout.store %t, %att, @he_attempt::@tcb : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %w = llvm.call @tcpi_wait(%t, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    // (outcome, error): outcome 0 while connecting.
    %res:2 = scf.while (%o = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
      %open = arith.cmpi eq, %o, %c0 : i64
      scf.condition(%open) %o, %e : i64, i64
    } do {
    ^bb0(%o0: i64, %e0: i64):
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %cp = layout.addr %att, @he_attempt::@cancel : !llvm.ptr
      %cv = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %cancel = arith.cmpi ne, %cv, %c0 : i64
      %st = llvm.call @tcpi_state(%t) : (!llvm.ptr) -> i64
      %closed = arith.cmpi eq, %st, %c0 : i64
      %op0 = arith.cmpi eq, %st, %c2 : i64
      %op1 = arith.cmpi eq, %st, %c3 : i64
      %opening = arith.ori %op0, %op1 : i1
      %r:2 = scf.if %cancel -> (i64, i64) {
        scf.yield %c4, %c0 : i64, i64
      } else {
        %r1:2 = scf.if %closed -> (i64, i64) {
          %er = llvm.call @tcpi_error(%t) : (!llvm.ptr) -> i64
          %has = arith.cmpi ne, %er, %c0 : i64
          %ee = arith.select %has, %er, %erefused : i64
          scf.yield %c2, %ee : i64, i64
        } else {
          %r2:2 = scf.if %opening -> (i64, i64) {
            %woke = llvm.call @net_timed_wait(%w, %dl) : (!llvm.ptr, i64) -> i1
            %out = arith.select %woke, %c0, %c2 : i64
            %err = arith.select %woke, %c0, %etime : i64
            scf.yield %out, %err : i64, i64
          } else {
            scf.yield %c3, %c0 : i64, i64
          }
          scf.yield %r2#0, %r2#1 : i64, i64
        }
        scf.yield %r1#0, %r1#1 : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    // Unregister the connection; an established attempt cancelled
    // meanwhile closes its connection like the others.
    %fl2 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    layout.store %z, %att, @he_attempt::@tcb : !llvm.ptr, !llvm.ptr
    %cv2 = layout.load %att, @he_attempt::@cancel : !llvm.ptr -> i64
    %late = arith.cmpi ne, %cv2, %c0 : i64
    %won = arith.cmpi eq, %res#0, %c3 : i64
    %drop = arith.andi %won, %late : i1
    %outc = arith.select %drop, %c4, %res#0 : i64
    %keep = arith.cmpi eq, %outc, %c3 : i64
    scf.if %keep {
      layout.store %ti, %att, @he_attempt::@sock : i64, !llvm.ptr
    }
    layout.store %res#1, %att, @he_attempt::@err : i64, !llvm.ptr
    layout.store %outc, %att, @he_attempt::@state : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl2) : (!llvm.ptr, i64) -> ()
    %true = arith.constant true
    %close = arith.xori %keep, %true : i1
    scf.if %close {
      llvm.call @tcp_close(%t) : (!llvm.ptr) -> ()
    }
    cf.br ^done
  ^final(%state: i64, %err: i64):
    %fl3 = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    layout.store %err, %att, @he_attempt::@err : i64, !llvm.ptr
    layout.store %state, %att, @he_attempt::@state : i64, !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk, %fl3) : (!llvm.ptr, i64) -> ()
    cf.br ^done
  ^done:
    func.call @he_wake(%he) : (!llvm.ptr) -> ()
    func.call @he_release(%he) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // Starts attempt k at addr: 0 | -ENOMEM (attempt k marked failed).
  func.func private @he_start(%he: !llvm.ptr, %k: i64, %addr: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %att = layout.addr %he, @he_ctx::@att[%k] : !llvm.ptr
    layout.store %he, %att, @he_attempt::@he : !llvm.ptr, !llvm.ptr
    %aa = layout.addr %att, @he_attempt::@addr : !llvm.ptr
    llvm.call @ipa_copy(%aa, %addr) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c1, %att, @he_attempt::@state : i64, !llvm.ptr
    %rp = layout.addr %he, @he_ctx::@refs : !llvm.ptr
    %old = llvm.atomicrmw add %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
    %t = work.spawn @he_attempt(%att) io
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
      %old2 = llvm.atomicrmw sub %rp, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      %lk = layout.addr %he, @he_ctx::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      layout.store %enomem, %att, @he_attempt::@err : i64, !llvm.ptr
      layout.store %c2, %att, @he_attempt::@state : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    } else {
      llvm.call @sched_detach(%t) : (!llvm.ptr) -> ()
    }
    return
  }

  // Ends the race: every running attempt except `keep` is cancelled and
  // an established one closed.  keep = -1 keeps none.
  func.func private @he_cancel(%he: !llvm.ptr, %keep: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %he, @he_ctx::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %other = arith.cmpi ne, %i, %keep : i64
      scf.if %other {
        %att = layout.addr %he, @he_ctx::@att[%i] : !llvm.ptr
        %st = layout.load %att, @he_attempt::@state : !llvm.ptr -> i64
        %run = arith.cmpi eq, %st, %c1 : i64
        %est = arith.cmpi eq, %st, %c3 : i64
        scf.if %run {
          %cp = layout.addr %att, @he_attempt::@cancel : !llvm.ptr
          llvm.store %c1, %cp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
          %t = layout.load %att, @he_attempt::@tcb : !llvm.ptr -> !llvm.ptr
          %reg = llvm.icmp "ne" %t, %z : !llvm.ptr
          scf.if %reg {
            %w = llvm.call @tcpi_wait(%t, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
            work.wake %w, %c0
          }
        }
        scf.if %est {
          %s = layout.load %att, @he_attempt::@sock : !llvm.ptr -> i64
          %sp = llvm.inttoptr %s : i64 to !llvm.ptr
          llvm.call @tcp_close(%sp) : (!llvm.ptr) -> ()
          layout.store %c4, %att, @he_attempt::@state : i64, !llvm.ptr
        }
      }
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Failure status when nothing connected: the DNS outcome when no
  // address was ever tried, else the last failed attempt's error.
  func.func private @he_error(%he: !llvm.ptr, %n: i64, %st6: i64, %st4: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enoent = arith.constant -2 : i64
    %erefused = arith.constant -111 : i64
    %none = arith.cmpi eq, %n, %c0 : i64
    %r = scf.if %none -> (i64) {
      %n6 = arith.cmpi eq, %st6, %enoent : i64
      %n4 = arith.cmpi eq, %st4, %enoent : i64
      %both = arith.andi %n6, %n4 : i1
      %e6 = arith.cmpi slt, %st6, %c0 : i64
      %o6 = arith.xori %n6, %e6 : i1
      %first = arith.select %o6, %st6, %st4 : i64
      %fneg = arith.cmpi slt, %first, %c0 : i64
      %f2 = arith.select %fneg, %first, %enoent : i64
      %res = arith.select %both, %enoent, %f2 : i64
      scf.yield %res : i64
    } else {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %erefused) -> (i64) : i64 {
        %att = layout.addr %he, @he_ctx::@att[%i] : !llvm.ptr
        %st = layout.load %att, @he_attempt::@state : !llvm.ptr -> i64
        %failed = arith.cmpi eq, %st, %c2 : i64
        %er = layout.load %att, @he_attempt::@err : !llvm.ptr -> i64
        %nz = arith.cmpi ne, %er, %c0 : i64
        %take = arith.andi %failed, %nz : i1
        %v = arith.select %take, %er, %acc : i64
        scf.yield %v : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }

  func.func @net_connect_name(%name: !llvm.ptr, %namelen: i64, %port: i64, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c16 = arith.constant 16 : i64
    %c28 = arith.constant 28 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lit = llvm.alloca %c16 x i8 : (i64) -> !llvm.ptr
    %p = llvm.call @ipa_parse(%name, %namelen, %lit) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %isaddr = arith.cmpi eq, %p, %c0 : i64
    cf.cond_br %isaddr, ^direct, ^alloc
  ^direct:
    %s = llvm.call @tcp_connect(%lit, %port, %timeout) : (!llvm.ptr, i64, i64) -> i64
    cf.br ^ret(%s : i64)
  ^alloc:
    %sz = layout.size @he_ctx
    %he = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %nohe = llvm.icmp "eq" %he, %z : !llvm.ptr
    cf.cond_br %nohe, ^ret(%enomem : i64), ^resolve
  ^resolve:
    %w = layout.addr %he, @he_ctx::@wait : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    %now0 = llvm.call @monotonic_ns() : () -> i64
    %forever = arith.cmpi slt, %timeout, %c0 : i64
    %dl0 = arith.addi %now0, %timeout : i64
    %far = arith.constant 4611686018427387904 : i64
    %dl = arith.select %forever, %far, %dl0 : i64
    layout.store %port, %he, @he_ctx::@port : i64, !llvm.ptr
    layout.store %dl, %he, @he_ctx::@deadline : i64, !llvm.ptr
    // The caller plus one reference per DNS callback.
    layout.store %c3, %he, @he_ctx::@refs : i64, !llvm.ptr
    %s6 = layout.addr %he, @he_ctx::@slots[%c0] : !llvm.ptr
    %s4 = layout.addr %he, @he_ctx::@slots[%c1] : !llvm.ptr
    layout.store %he, %s6, @dns_slot::@grp : !llvm.ptr, !llvm.ptr
    layout.store %he, %s4, @dns_slot::@grp : !llvm.ptr, !llvm.ptr
    %cb = work.fn_addr @he_dns_cb
    %q6 = func.call @dns_query(%name, %namelen, %c28, %cb, %s6) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q6bad = arith.cmpi slt, %q6, %c0 : i64
    scf.if %q6bad {
      llvm.call %cb(%s6, %q6, %z, %c0) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %q4 = func.call @dns_query(%name, %namelen, %c1, %cb, %s4) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %q4bad = arith.cmpi slt, %q4, %c0 : i64
    scf.if %q4bad {
      llvm.call %cb(%s4, %q4, %z, %c0) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    }
    %cm1 = arith.constant -1 : i64
    cf.br ^loop(%c0, %c0, %c0, %cm1, %cm1, %c0 : i64, i64, i64, i64, i64, i64)
  // State: next6, next4 (candidates of each family taken), started
  // attempts, time of the last start (-1 none), time the A answer was
  // first seen (-1 not yet), whose turn (0 IPv6, 1 IPv4).
  ^loop(%n6: i64, %n4: i64, %started: i64, %last: i64, %aseen: i64, %turn: i64):
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %now = llvm.call @monotonic_ns() : () -> i64
    %lk = layout.addr %he, @he_ctx::@lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %d6 = layout.load %s6, @dns_slot::@done : !llvm.ptr -> i64
    %d4 = layout.load %s4, @dns_slot::@done : !llvm.ptr -> i64
    %st6 = layout.load %s6, @dns_slot::@status : !llvm.ptr -> i64
    %st4 = layout.load %s4, @dns_slot::@status : !llvm.ptr -> i64
    %k6 = layout.load %s6, @dns_slot::@n : !llvm.ptr -> i64
    %k4 = layout.load %s4, @dns_slot::@n : !llvm.ptr -> i64
    // (winner index or -1, running attempts)
    %sc:2 = scf.for %i = %c0 to %started step %c1 iter_args(%win = %cm1, %run = %c0) -> (i64, i64) : i64 {
      %att = layout.addr %he, @he_ctx::@att[%i] : !llvm.ptr
      %st = layout.load %att, @he_attempt::@state : !llvm.ptr -> i64
      %c3s = arith.constant 3 : i64
      %est = arith.cmpi eq, %st, %c3s : i64
      %nowin = arith.cmpi slt, %win, %c0 : i64
      %take = arith.andi %est, %nowin : i1
      %win1 = arith.select %take, %i, %win : i64
      %isrun = arith.cmpi eq, %st, %c1 : i64
      %ri = arith.extui %isrun : i1 to i64
      %run1 = arith.addi %run, %ri : i64
      scf.yield %win1, %run1 : i64, i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    %haswin = arith.cmpi sge, %sc#0, %c0 : i64
    cf.cond_br %haswin, ^win(%sc#0, %started : i64, i64), ^check
  ^check:
    %late = arith.cmpi sge, %now, %dl : i64
    %etime = arith.constant -110 : i64
    cf.cond_br %late, ^fail(%etime, %started : i64, i64), ^plan
  ^plan:
    %done6 = arith.cmpi ne, %d6, %c0 : i64
    %done4 = arith.cmpi ne, %d4, %c0 : i64
    %anew = arith.cmpi slt, %aseen, %c0 : i64
    %markA = arith.andi %done4, %anew : i1
    %aseen1 = arith.select %markA, %now, %aseen : i64
    %have6 = arith.cmpi slt, %n6, %k6 : i64
    %have4 = arith.cmpi slt, %n4, %k4 : i64
    %pending = arith.ori %have6, %have4 : i1
    // Resolution Delay (§3): 50 ms after the A answer without AAAA.
    %rdelay = arith.constant 50000000 : i64
    %rd_end = arith.addi %aseen1, %rdelay : i64
    %rd_over = arith.cmpi sge, %now, %rd_end : i64
    %a_ok = arith.andi %done4, %rd_over : i1
    %may = arith.ori %done6, %a_ok : i1
    // Connection Attempt Delay (§5): 250 ms, or none when idle.
    %cad = arith.constant 250000000 : i64
    %next_at = arith.addi %last, %cad : i64
    %idle = arith.cmpi eq, %sc#1, %c0 : i64
    %spaced = arith.cmpi sge, %now, %next_at : i64
    %due = arith.ori %idle, %spaced : i1
    %maxa = layout.constant @HE_MAX_ATTEMPTS
    %room = arith.cmpi slt, %started, %maxa : i64
    %g1 = arith.andi %may, %pending : i1
    %g2 = arith.andi %g1, %due : i1
    %go = arith.andi %g2, %room : i1
    cf.cond_br %go, ^start, ^idlecheck
  ^start:
    // §4 interleaving: IPv6 on its turn or when IPv4 has nothing left.
    %t6 = arith.cmpi eq, %turn, %c0 : i64
    %true = arith.constant true
    %no4 = arith.xori %have4, %true : i1
    %pref6 = arith.ori %t6, %no4 : i1
    %use6 = arith.andi %pref6, %have6 : i1
    %src = arith.select %use6, %s6, %s4 : !llvm.ptr
    %idx = arith.select %use6, %n6, %n4 : i64
    %base = layout.addr %src, @dns_slot::@addrs : !llvm.ptr
    %off = arith.muli %idx, %c16 : i64
    %ap = llvm.getelementptr %base[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    func.call @he_start(%he, %started, %ap) : (!llvm.ptr, i64, !llvm.ptr) -> ()
    %n6a = arith.addi %n6, %c1 : i64
    %n4a = arith.addi %n4, %c1 : i64
    %n6n = arith.select %use6, %n6a, %n6 : i64
    %n4n = arith.select %use6, %n4, %n4a : i64
    %turnn = arith.select %use6, %c1, %c0 : i64
    %started1 = arith.addi %started, %c1 : i64
    cf.br ^loop(%n6n, %n4n, %started1, %now, %aseen1, %turnn : i64, i64, i64, i64, i64, i64)
  ^idlecheck:
    // Nothing left to try and nothing running once both answers are in
    // (or the attempt budget is spent).
    %true2 = arith.constant true
    %both = arith.andi %done6, %done4 : i1
    %nopend = arith.xori %pending, %true2 : i1
    %over0 = arith.andi %both, %nopend : i1
    %over1 = arith.andi %over0, %idle : i1
    %full = arith.xori %room, %true2 : i1
    %over2 = arith.andi %full, %idle : i1
    %over = arith.ori %over1, %over2 : i1
    cf.cond_br %over, ^exhausted, ^sleep
  ^exhausted:
    %e = func.call @he_error(%he, %started, %st6, %st4) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^fail(%e, %started : i64, i64)
  ^sleep:
    // Next boundary: the deadline, the end of the Resolution Delay while
    // it runs, the next attempt slot while candidates wait.
    %nd6 = arith.xori %done6, %true2 : i1
    %rd_open = arith.xori %rd_over, %true2 : i1
    %inrd0 = arith.andi %done4, %nd6 : i1
    %inrd = arith.andi %inrd0, %rd_open : i1
    %b1 = arith.select %inrd, %rd_end, %dl : i64
    %b1m = arith.minsi %b1, %dl : i64
    %slot = arith.andi %pending, %may : i1
    %b2 = arith.minsi %b1m, %next_at : i64
    %wake_at = arith.select %slot, %b2, %b1m : i64
    %wk = llvm.call @net_timed_wait(%w, %wake_at) : (!llvm.ptr, i64) -> i1
    cf.br ^loop(%n6, %n4, %started, %last, %aseen1, %turn : i64, i64, i64, i64, i64, i64)
  ^win(%k: i64, %nst: i64):
    func.call @he_cancel(%he, %k, %nst) : (!llvm.ptr, i64, i64) -> ()
    %att = layout.addr %he, @he_ctx::@att[%k] : !llvm.ptr
    %sock = layout.load %att, @he_attempt::@sock : !llvm.ptr -> i64
    func.call @he_release(%he) : (!llvm.ptr) -> ()
    cf.br ^ret(%sock : i64)
  ^fail(%err: i64, %nst2: i64):
    func.call @he_cancel(%he, %cm1, %nst2) : (!llvm.ptr, i64, i64) -> ()
    func.call @he_release(%he) : (!llvm.ptr) -> ()
    cf.br ^ret(%err : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
