// System event bus (the desktop's notification centre, OSD and bar): a
// bounded multi-producer, multi-consumer broadcast ring of short events
// (layout @evbus_event, guest/layout/evbus.mlir: kind, sequence number,
// monotonic time, two i64 arguments, up to EVBUS_TEXT bytes of UTF-8
// text).  Every subscriber sees every event in posting order through its
// own cursor; nobody consumes an event for the others.
//
// Design (state of the art).  The ring is the LMAX Disruptor's (Thompson,
// Farley, Barker, Gee, Stewart, "Disruptor", 2011): one ring of
// EVBUS_RING (256) preallocated slots addressed by sequence number & 255,
// a claimed sequence per producer and a private sequence per consumer, so
// consumers never write shared state.  Unlike the Disruptor the producers
// never wait for slow consumers: as in Linux's lockless printk ring
// (kernel/printk/printk_ringbuffer.c, Ogness 2020: multi-writer,
// multi-reader, any context including NMI, readers detect overwritten
// records by their sequence number) and netlink broadcast (a listener
// whose queue overflows loses messages and learns it: ENOBUFS), the oldest
// events are overwritten and a lagging subscriber is told how many it
// lost.
//   Slots.  Each slot has a state word: seq << 1 for a complete event of
//   sequence seq, seq << 1 | 1 while it is written, 0 never written
//   (sequence numbers start at 1).  This is Vyukov's per-cell sequence
//   ("Bounded MPMC queue", 1024cores.net 2010) used as a per-slot seqlock
//   (Lameter 2005, with the fences of Boehm, "Can seqlocks get along with
//   programming language memory models?", MSPC 2012).
//   Posting (any context, interrupts included; never blocks): with
//   interrupts disabled, read the head h (the next sequence number); the
//   slot of h must hold the event of h - 256 complete (or be unused); a CAS
//   head h -> h + 1 claims h, the state goes to h << 1 | 1, a release
//   fence, the payload, then the state h << 1 (release).  A slot still
//   being written by the producer of h - 256 (a producer stalled across a
//   whole lap, i.e. its vCPU preempted by the host) is never shared: the
//   post fails with -EAGAIN and is counted (evbus_dropped), as
//   printk_ringbuffer's reservation fails when the descriptor at the head
//   is still reserved.  O(1): one CAS (retried only when another producer
//   claimed the same sequence), the copy of at most 184 bytes.
//   Reading (evbus_next): the slot of the cursor c holds c << 1 -> copy
//   the event, an acquire fence, re-read the state: unchanged, the copy is
//   the event of c; a state above c << 1 | 1 (overwritten, before or
//   during the copy) -> the subscriber lost events: it skips to the oldest
//   sequence still in the ring (head - 256) and adds the gap to its lost
//   count; anything else -> nothing new yet.  O(1) per event.
//   Blocking (eventcount, Vyukov "Eventcount" 2008; Linux wait_event):
//   a subscriber with nothing to read re-arms its own wait object, joins
//   the sleeper list (count updated with a sequentially consistent RMW),
//   re-checks its slot and only then blocks; a producer, after the
//   completing store and a full fence, reads the sleeper count and, when
//   it is not zero, wakes and unlists every sleeper under the list's lock
//   (Dekker: one of the two sees the other).  A post therefore costs O(1)
//   when nobody sleeps and one wake-up per sleeping subscriber otherwise:
//   every sleeping subscriber has a new event to read.  A timeout is an
//   exact timer on the subscriber's wait object (sched/wait.mlir
//   wait_deadline_arm).
//
// API (errors are negative errno values):
//   evbus_post(kind, a, b, text, tlen) -> seq (>= 1) | -EINVAL (tlen
//       outside 0..EVBUS_TEXT, or text null with tlen > 0) | -EAGAIN
//       (the slot is still being written a lap behind: dropped)
//       any context, never blocks; text is copied
//   evbus_subscribe() -> sub | null (no memory)    the subscriber reads
//       the events posted from now on
//   evbus_next(sub, out, timeout_ns) -> lost | -ETIMEDOUT | -EINVAL |
//       -ENOMEM
//       the next event into out (@evbus_event), returning how many events
//       the subscriber lost since the one it read before (out's seq is
//       that one's seq + 1 + lost); waits up to timeout_ns (0: does not
//       wait, < 0: waits without limit); -ETIMEDOUT when nothing arrived
//       in time, -ENOMEM when no timer could be armed for the timeout,
//       -EINVAL for a null sub or out.  Blocks the calling task (timeout
//       0 only from interrupt or continuation context); one task reads a
//       subscriber at a time
//   evbus_unsubscribe(sub)    frees it (null: nothing); not while a task
//       is inside evbus_next on it
//   evbus_dropped() -> posts refused with -EAGAIN since boot
//
// State: the head (own cache line), the ring of 256 x 192-byte slots (48
// KiB, @evbus_slot), the sleeper list with its lock and count, all static.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @monotonic_ns() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @il_push_back(!llvm.ptr, !llvm.ptr)
  llvm.func @il_pop(!llvm.ptr) -> !llvm.ptr
  llvm.func @il_remove(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @wait_wake(!llvm.ptr, i64)
  llvm.func @wait_block(!llvm.ptr) -> i64
  llvm.func @wait_deadline_arm(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @wait_deadline_disarm(!llvm.ptr) -> i1

  // Next sequence number to claim (element 0; the line is its own).
  llvm.mlir.global internal @head(dense<[1, 0, 0, 0, 0, 0, 0, 0]> : tensor<8xi64>) {alignment = 64 : i64} : !llvm.array<8 x i64>
  // EVBUS_RING @evbus_slot records.
  llvm.mlir.global internal @ring(dense<0> : tensor<6144xi64>) {alignment = 64 : i64} : !llvm.array<6144 x i64>
  // Sleeper list: lock, list head (@ilist_node of @evbus_sub), count.
  llvm.mlir.global internal @sleep_lock(0 : i64) {alignment = 64 : i64} : i64
  llvm.mlir.global internal @sleepers(dense<0> : tensor<2xi64>) {alignment = 8 : i64} : !llvm.array<2 x i64>
  llvm.mlir.global internal @nsleep(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @dropped(0 : i64) {alignment = 64 : i64} : i64

  func.func private @slot_of(%seq: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %n = layout.constant @EVBUS_RING
    %m = arith.subi %n, %c1 : i64
    %i = arith.andi %seq, %m : i64
    %sz = layout.size @evbus_slot
    %o = arith.muli %i, %sz : i64
    %g = llvm.mlir.addressof @ring : !llvm.ptr
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func private @load_head() -> i64 {
    %g = llvm.mlir.addressof @head : !llvm.ptr
    %h = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %h : i64
  }

  //===-- posting -----------------------------------------------------------===//

  // Claims the next sequence number and its slot (interrupts disabled):
  // the sequence, or 0 when the slot is still being written a lap behind.
  func.func private @claim() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.constant @EVBUS_RING
    %g = llvm.mlir.addressof @head : !llvm.ptr
    // (done, seq): seq 0 with done = dropped.
    %res:2 = scf.while (%go = %c1) : (i64) -> (i64, i64) {
      %h = func.call @load_head() : () -> i64
      %s = func.call @slot_of(%h) : (i64) -> !llvm.ptr
      %st = layout.load %s, @evbus_slot::@state atomic acquire : !llvm.ptr -> i64
      %prev = arith.subi %h, %n : i64
      %lapped = arith.cmpi sgt, %prev, %c0 : i64
      %pw = arith.shli %prev, %c1 : i64
      %want = arith.select %lapped, %pw, %c0 : i64
      %free = arith.cmpi eq, %st, %want : i64
      %out:2 = scf.if %free -> (i64, i64) {
        %h1 = arith.addi %h, %c1 : i64
        %x = llvm.cmpxchg %g, %h, %h1 acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
        %d = arith.extui %won : i1 to i64
        %v = arith.select %won, %h, %c0 : i64
        scf.yield %d, %v : i64, i64
      } else {
        // Busy only if the head is still h (else another producer moved
        // on and the slot is worth another look).
        %h2 = func.call @load_head() : () -> i64
        %same = arith.cmpi eq, %h2, %h : i64
        %d = arith.extui %same : i1 to i64
        scf.yield %d, %c0 : i64, i64
      }
      %again = arith.cmpi eq, %out#0, %c0 : i64
      scf.condition(%again) %out#0, %out#1 : i64, i64
    } do {
    ^bb0(%d: i64, %v: i64):
      scf.yield %c1 : i64
    }
    return %res#1 : i64
  }

  // Wakes and unlists every sleeping subscriber (after a completed post).
  func.func private @wake_sleepers() {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.fence seq_cst
    %gn = llvm.mlir.addressof @nsleep : !llvm.ptr
    %n = llvm.load %gn atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %lk = llvm.mlir.addressof @sleep_lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %l = llvm.mlir.addressof @sleepers : !llvm.ptr
      %noff = layout.offset @evbus_sub::@node
      %neg = arith.subi %c0, %noff : i64
      scf.while : () -> () {
        %nd = llvm.call @il_pop(%l) : (!llvm.ptr) -> !llvm.ptr
        %more = llvm.icmp "ne" %nd, %null : !llvm.ptr
        scf.if %more {
          %sub = llvm.getelementptr %nd[%neg] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %c0, %sub, @evbus_sub::@asleep : i64, !llvm.ptr
          %w = layout.addr %sub, @evbus_sub::@wait : !llvm.ptr
          llvm.call @wait_wake(%w, %c1) : (!llvm.ptr, i64) -> ()
        }
        scf.condition(%more)
      } do {
        scf.yield
      }
      llvm.store %c0, %gn atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @evbus_post(%kind: i64, %a: i64, %b: i64, %text: !llvm.ptr, %tlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %einval = arith.constant -22 : i64
    %eagain = arith.constant -11 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @EVBUS_TEXT
    %neg = arith.cmpi slt, %tlen, %c0 : i64
    %big = arith.cmpi sgt, %tlen, %max : i64
    %some = arith.cmpi sgt, %tlen, %c0 : i64
    %notext = llvm.icmp "eq" %text, %null : !llvm.ptr
    %hole = arith.andi %some, %notext : i1
    %b0 = arith.ori %neg, %big : i1
    %bad = arith.ori %b0, %hole : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %now = llvm.call @monotonic_ns() : () -> i64
      %fl = native.irq_save
      %seq = func.call @claim() : () -> i64
      %got = arith.cmpi ne, %seq, %c0 : i64
      scf.if %got {
        %s = func.call @slot_of(%seq) : (i64) -> !llvm.ptr
        %sw = arith.shli %seq, %c1 : i64
        %busy = arith.ori %sw, %c1 : i64
        layout.store %busy, %s, @evbus_slot::@state atomic monotonic : i64, !llvm.ptr
        llvm.fence release
        %e = layout.addr %s, @evbus_slot::@ev : !llvm.ptr
        layout.store %seq, %e, @evbus_event::@seq : i64, !llvm.ptr
        layout.store %now, %e, @evbus_event::@time : i64, !llvm.ptr
        layout.store %kind, %e, @evbus_event::@kind : i64, !llvm.ptr
        layout.store %a, %e, @evbus_event::@a : i64, !llvm.ptr
        layout.store %b, %e, @evbus_event::@b : i64, !llvm.ptr
        layout.store %tlen, %e, @evbus_event::@tlen : i64, !llvm.ptr
        scf.if %some {
          %tp = layout.addr %e, @evbus_event::@text : !llvm.ptr
          %x = llvm.call @memcpy(%tp, %text, %tlen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        layout.store %sw, %s, @evbus_slot::@state atomic release : i64, !llvm.ptr
      } else {
        %gd = llvm.mlir.addressof @dropped : !llvm.ptr
        %o = llvm.atomicrmw add %gd, %c1 monotonic : !llvm.ptr, i64
      }
      native.irq_restore %fl
      %v = scf.if %got -> (i64) {
        func.call @wake_sleepers() : () -> ()
        scf.yield %seq : i64
      } else {
        scf.yield %eagain : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @evbus_dropped() -> i64 {
    %gd = llvm.mlir.addressof @dropped : !llvm.ptr
    %v = llvm.load %gd atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }

  //===-- subscribers -------------------------------------------------------===//

  func.func @evbus_subscribe() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @evbus_sub
    %sub = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %sub, %null : !llvm.ptr
    scf.if %ok {
      %h = func.call @load_head() : () -> i64
      layout.store %h, %sub, @evbus_sub::@next : i64, !llvm.ptr
    }
    return %sub : !llvm.ptr
  }

  func.func @evbus_unsubscribe(%sub: !llvm.ptr) {
    llvm.call @free(%sub) : (!llvm.ptr) -> ()
    return
  }

  // The state of the cursor's slot: 0 nothing new, 1 the event is there,
  // 2 it was overwritten.
  func.func private @look(%c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %s = func.call @slot_of(%c) : (i64) -> !llvm.ptr
    %st = layout.load %s, @evbus_slot::@state atomic acquire : !llvm.ptr -> i64
    %cw = arith.shli %c, %c1 : i64
    %cb = arith.ori %cw, %c1 : i64
    %here = arith.cmpi eq, %st, %cw : i64
    %over = arith.cmpi sgt, %st, %cb : i64
    %v0 = arith.select %over, %c2, %c0 : i64
    %v = arith.select %here, %c1, %v0 : i64
    return %v : i64
  }

  // One attempt: the lost count (>= 0) with the event in out, or -1 when
  // nothing new is there yet (losses found on the way stay counted in
  // the subscriber).
  func.func private @try_read(%sub: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m1 = arith.constant -1 : i64
    %n = layout.constant @EVBUS_RING
    %esz = layout.size @evbus_event
    // Loop state: result (-2 while undecided).
    %m2 = arith.constant -2 : i64
    %r = scf.while (%res = %m2) : (i64) -> i64 {
      %undecided = arith.cmpi eq, %res, %m2 : i64
      scf.condition(%undecided) %res : i64
    } do {
    ^bb0(%u: i64):
      %c = layout.load %sub, @evbus_sub::@next : !llvm.ptr -> i64
      %s = func.call @slot_of(%c) : (i64) -> !llvm.ptr
      %st = layout.load %s, @evbus_slot::@state atomic acquire : !llvm.ptr -> i64
      %cw = arith.shli %c, %c1 : i64
      %cb = arith.ori %cw, %c1 : i64
      %here = arith.cmpi eq, %st, %cw : i64
      %over0 = arith.cmpi sgt, %st, %cb : i64
      // Copy, then confirm the slot still holds c.
      %kept = scf.if %here -> (i1) {
        %e = layout.addr %s, @evbus_slot::@ev : !llvm.ptr
        %x = llvm.call @memcpy(%out, %e, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        llvm.fence acquire
        %st2 = layout.load %s, @evbus_slot::@state atomic monotonic : !llvm.ptr -> i64
        %same = arith.cmpi eq, %st2, %st : i64
        scf.yield %same : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %torn = arith.xori %kept, %here : i1
      %over = arith.ori %over0, %torn : i1
      %next = scf.if %kept -> (i64) {
        %c1n = arith.addi %c, %c1 : i64
        layout.store %c1n, %sub, @evbus_sub::@next : i64, !llvm.ptr
        %lost = layout.load %sub, @evbus_sub::@lost : !llvm.ptr -> i64
        layout.store %c0, %sub, @evbus_sub::@lost : i64, !llvm.ptr
        scf.yield %lost : i64
      } else {
        %v = scf.if %over -> (i64) {
          // Overwritten: skip to the oldest event still in the ring.
          %h = func.call @load_head() : () -> i64
          %old = arith.subi %h, %n : i64
          %to = arith.maxsi %old, %c : i64
          %gap = arith.subi %to, %c : i64
          %lost = layout.load %sub, @evbus_sub::@lost : !llvm.ptr -> i64
          %l1 = arith.addi %lost, %gap : i64
          layout.store %l1, %sub, @evbus_sub::@lost : i64, !llvm.ptr
          layout.store %to, %sub, @evbus_sub::@next : i64, !llvm.ptr
          scf.yield %m2 : i64
        } else {
          scf.yield %m1 : i64
        }
        scf.yield %v : i64
      }
      scf.yield %next : i64
    }
    return %r : i64
  }

  // Takes sub off the sleeper list if a producer has not already.
  func.func private @unlist(%sub: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %lk = llvm.mlir.addressof @sleep_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %as = layout.load %sub, @evbus_sub::@asleep : !llvm.ptr -> i64
    %on = arith.cmpi ne, %as, %c0 : i64
    scf.if %on {
      %nd = layout.addr %sub, @evbus_sub::@node : !llvm.ptr
      llvm.call @il_remove(%nd) : (!llvm.ptr) -> ()
      layout.store %c0, %sub, @evbus_sub::@asleep : i64, !llvm.ptr
      %gn = llvm.mlir.addressof @nsleep : !llvm.ptr
      %m1 = arith.constant -1 : i64
      %o = llvm.atomicrmw add %gn, %m1 seq_cst : !llvm.ptr, i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return
  }

  // Sleeps until a post wakes sub or `deadline` (0: none) passes; 0, or
  // -ENOMEM when no timer could be armed.
  func.func private @sleep(%sub: !llvm.ptr, %deadline: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enomem = arith.constant -12 : i64
    %w = layout.addr %sub, @evbus_sub::@wait : !llvm.ptr
    llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
    %lk = llvm.mlir.addressof @sleep_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %l = llvm.mlir.addressof @sleepers : !llvm.ptr
    %nd = layout.addr %sub, @evbus_sub::@node : !llvm.ptr
    llvm.call @il_push_back(%l, %nd) : (!llvm.ptr, !llvm.ptr) -> ()
    layout.store %c1, %sub, @evbus_sub::@asleep : i64, !llvm.ptr
    %gn = llvm.mlir.addressof @nsleep : !llvm.ptr
    %o = llvm.atomicrmw add %gn, %c1 seq_cst : !llvm.ptr, i64
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    // Listed (seq_cst) before the re-check: a post completed meanwhile is
    // seen here, a later one sees the count.
    %c = layout.load %sub, @evbus_sub::@next : !llvm.ptr -> i64
    %st = func.call @look(%c) : (i64) -> i64
    %quiet = arith.cmpi eq, %st, %c0 : i64
    %r = scf.if %quiet -> (i64) {
      %timed = arith.cmpi ne, %deadline, %c0 : i64
      %v = scf.if %timed -> (i64) {
        %dl = layout.addr %sub, @evbus_sub::@dl : !llvm.ptr
        %a = llvm.call @wait_deadline_arm(%dl, %w, %deadline) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %armed = arith.cmpi eq, %a, %c0 : i64
        %c2 = arith.constant 2 : i64
        %notimer = arith.cmpi eq, %a, %c2 : i64
        scf.if %armed {
          %x = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
          %f = llvm.call @wait_deadline_disarm(%dl) : (!llvm.ptr) -> i1
        }
        %e = arith.select %notimer, %enomem, %c0 : i64
        scf.yield %e : i64
      } else {
        %x = llvm.call @wait_block(%w) : (!llvm.ptr) -> i64
        scf.yield %c0 : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    func.call @unlist(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @evbus_next(%sub: !llvm.ptr, %out: !llvm.ptr, %timeout: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nos = llvm.icmp "eq" %sub, %null : !llvm.ptr
    %noo = llvm.icmp "eq" %out, %null : !llvm.ptr
    %bad = arith.ori %nos, %noo : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %finite = arith.cmpi sge, %timeout, %c0 : i64
      %dl0 = arith.addi %t0, %timeout : i64
      // Deadline 0 stands for "none" in @sleep; a finite one is after t0.
      %deadline = arith.select %finite, %dl0, %c0 : i64
      // Loop result: -2 while undecided.
      %v = scf.while (%res = %m2) : (i64) -> i64 {
        %undecided = arith.cmpi eq, %res, %m2 : i64
        scf.condition(%undecided) %res : i64
      } do {
      ^bb0(%u: i64):
        %got = func.call @try_read(%sub, %out) : (!llvm.ptr, !llvm.ptr) -> i64
        %have = arith.cmpi sge, %got, %c0 : i64
        %nx = scf.if %have -> (i64) {
          scf.yield %got : i64
        } else {
          %now = llvm.call @monotonic_ns() : () -> i64
          %late = arith.cmpi sge, %now, %deadline : i64
          %over = arith.andi %finite, %late : i1
          %y = scf.if %over -> (i64) {
            scf.yield %etimedout : i64
          } else {
            %s = func.call @sleep(%sub, %deadline) : (!llvm.ptr, i64) -> i64
            %fail = arith.cmpi ne, %s, %c0 : i64
            %z = arith.select %fail, %s, %m2 : i64
            scf.yield %z : i64
          }
          scf.yield %y : i64
        }
        scf.yield %nx : i64
      }
      scf.yield %v : i64
    }
    return %r : i64
  }
}
