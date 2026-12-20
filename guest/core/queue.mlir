// Bounded ring queues of fixed-size elements (copied in and out); the
// capacity is a power of two.
//
// SPSC (@spsc): Lamport's single-producer single-consumer ring (Lamport,
// "Specifying concurrent program modules", TOPLAS 1983) with free-running
// head/tail counters on separate cache lines.  Each side keeps a cached copy
// of the other side's counter and re-reads it (acquire) only when the copy
// says the ring is full or empty (the cached-index refinement of Rigtorp's
// SPSCQueue and Folly's ProducerConsumerQueue), so a steady stream touches
// the shared line once per wrap rather than once per element.  Operations
// are batched with one publication per batch (a release store of the
// counter): the producer checks room (spsc_fits), copies any number of
// pieces (spsc_put, O(n) each) and publishes them at once (spsc_publish,
// O(1)); the consumer may look anywhere in what is queued before it takes
// (spsc_peek at an offset, O(n); spsc_pop_batch, O(n); spsc_skip, O(1)).
// The consumer side may move between threads when a lock serialises them
// (the lock's release/acquire orders the counter).
//
// MPSC (@mpsc): Vyukov's bounded MPMC queue ("Bounded MPMC queue",
// 1024cores.net, 2010) specialised to one consumer.  Every slot carries a
// sequence number: slot k is free for ticket t when seq == t (initially
// seq = k) and holds ticket t's element when seq == t + 1.  A producer
// claims ticket t = enq with one CAS once its slot's seq == t (seq < t:
// the ring is full), copies the element and publishes seq = t + 1
// (release); the consumer takes ticket deq when its slot's seq == deq + 1
// (acquire), copies it out and frees the slot for the next lap with seq =
// deq + capacity (release).  push O(1) expected (a CAS retries only when
// another producer won the same ticket), pop O(1), no per-slot state
// machine to probe.  A producer is not preempted between claiming and
// publishing (preemption is disabled around push), since the consumer
// cannot pass a claimed slot; push is safe from interrupt context.
//
//   spsc_create(cap, esize) -> q | null (cap not a power of two >= 2, or
//       no memory)
//   spsc_fits(q, n) -> i1         producer: room for n more elements
//   spsc_put(q, k, src, n)        producer: src[0, n) at queue position
//       k past the published elements (not visible yet)
//   spsc_publish(q, n)            producer: the next n put elements
//   spsc_peek(q, k, out, max) -> n   consumer: copy up to max elements
//       from queue position k on (k past the first queued element)
//       without taking them; n is 0 when fewer than k + 1 are queued
//   spsc_skip(q, max) -> n        consumer: take up to max queued elements
//       unread (pop_batch without the copy)
//   spsc_pop_batch(q, out, max) -> n (0 when empty)
//   spsc_count(q) -> elements queued (a snapshot)
//   mpsc_create(cap, esize) -> q | null   mpsc_destroy(q)
//   mpsc_push(q, e) -> 0 | -1 (full)     mpsc_pop(q, out) -> 0 | -1 (empty)
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()

  // True when cap is a power of two >= 2.
  func.func private @pow2(%cap: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m = arith.subi %cap, %c1 : i64
    %a = arith.andi %cap, %m : i64
    %p = arith.cmpi eq, %a, %c0 : i64
    %big = arith.cmpi uge, %cap, %c2 : i64
    %r = arith.andi %p, %big : i1
    return %r : i1
  }

  //===-- SPSC ------------------------------------------------------------===//

  func.func @spsc_create(%cap: i64, %esize: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @pow2(%cap) : (i64) -> i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %sz = layout.size @spsc
      %q = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %bytes = arith.muli %cap, %esize : i64
      %buf = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %nq = llvm.icmp "eq" %q, %null : !llvm.ptr
      %nb = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %bad = arith.ori %nq, %nb : i1
      %res = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%q) : (!llvm.ptr) -> ()
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        %m = arith.subi %cap, %c1 : i64
        layout.store %m, %q, @spsc::@mask : i64, !llvm.ptr
        layout.store %esize, %q, @spsc::@esize : i64, !llvm.ptr
        layout.store %buf, %q, @spsc::@buf : !llvm.ptr, !llvm.ptr
        scf.yield %q : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // Copies n elements between the ring (from counter value i on, wrapping)
  // and the flat array `flat`; `in` copies into the ring.
  func.func private @spsc_copy(%q: !llvm.ptr, %i: i64, %flat: !llvm.ptr, %n: i64, %in: i1) {
    %m = layout.load %q, @spsc::@mask : !llvm.ptr -> i64
    %es = layout.load %q, @spsc::@esize : !llvm.ptr -> i64
    %buf = layout.load %q, @spsc::@buf : !llvm.ptr -> !llvm.ptr
    %c1 = arith.constant 1 : i64
    %cap = arith.addi %m, %c1 : i64
    %k = arith.andi %i, %m : i64
    %room = arith.subi %cap, %k : i64
    %first = arith.minui %n, %room : i64
    %rest = arith.subi %n, %first : i64
    %ko = arith.muli %k, %es : i64
    %rp = llvm.getelementptr %buf[%ko] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b1 = arith.muli %first, %es : i64
    %b2 = arith.muli %rest, %es : i64
    %fp = llvm.getelementptr %flat[%b1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    scf.if %in {
      %x = llvm.call @memcpy(%rp, %flat, %b1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %y = llvm.call @memcpy(%buf, %fp, %b2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    } else {
      %x = llvm.call @memcpy(%flat, %rp, %b1) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %y = llvm.call @memcpy(%fp, %buf, %b2) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // Producer: whether n more elements fit (the cached tail is refreshed
  // only when it says they do not).
  func.func @spsc_fits(%q: !llvm.ptr, %n: i64) -> i1 {
    %c1 = arith.constant 1 : i64
    %head = layout.load %q, @spsc::@head : !llvm.ptr -> i64
    %m = layout.load %q, @spsc::@mask : !llvm.ptr -> i64
    %cap = arith.addi %m, %c1 : i64
    %tc = layout.load %q, @spsc::@tail_cache : !llvm.ptr -> i64
    %used0 = arith.subi %head, %tc : i64
    %free0 = arith.subi %cap, %used0 : i64
    %short = arith.cmpi ult, %free0, %n : i64
    %free = scf.if %short -> (i64) {
      %t = layout.load %q, @spsc::@tail atomic acquire : !llvm.ptr -> i64
      layout.store %t, %q, @spsc::@tail_cache : i64, !llvm.ptr
      %used = arith.subi %head, %t : i64
      %f = arith.subi %cap, %used : i64
      scf.yield %f : i64
    } else {
      scf.yield %free0 : i64
    }
    %fits = arith.cmpi ule, %n, %free : i64
    return %fits : i1
  }

  // Producer: copies n elements to positions head + k .. (unpublished; the
  // caller checked spsc_fits for k + n).
  func.func @spsc_put(%q: !llvm.ptr, %k: i64, %src: !llvm.ptr, %n: i64) {
    %true = arith.constant true
    %head = layout.load %q, @spsc::@head : !llvm.ptr -> i64
    %at = arith.addi %head, %k : i64
    func.call @spsc_copy(%q, %at, %src, %n, %true) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
    return
  }

  // Producer: makes the next n put elements visible (one release store).
  func.func @spsc_publish(%q: !llvm.ptr, %n: i64) {
    %head = layout.load %q, @spsc::@head : !llvm.ptr -> i64
    %h1 = arith.addi %head, %n : i64
    layout.store %h1, %q, @spsc::@head atomic release : i64, !llvm.ptr
    return
  }

  // Consumer: copies up to max queued elements from position k on to out
  // without taking them; returns how many.
  func.func @spsc_peek(%q: !llvm.ptr, %k: i64, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %false = arith.constant false
    %tail = layout.load %q, @spsc::@tail : !llvm.ptr -> i64
    %want = arith.addi %k, %max : i64
    %have = func.call @spsc_avail(%q, %tail, %want) : (!llvm.ptr, i64, i64) -> i64
    %past = arith.cmpi ugt, %have, %k : i64
    %rest = arith.subi %have, %k : i64
    %n0 = arith.minui %rest, %max : i64
    %n = arith.select %past, %n0, %c0 : i64
    %at = arith.addi %tail, %k : i64
    func.call @spsc_copy(%q, %at, %out, %n, %false) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
    return %n : i64
  }

  // Consumer: takes up to max queued elements without copying them;
  // returns how many.
  func.func @spsc_skip(%q: !llvm.ptr, %max: i64) -> i64 {
    %tail = layout.load %q, @spsc::@tail : !llvm.ptr -> i64
    %have = func.call @spsc_avail(%q, %tail, %max) : (!llvm.ptr, i64, i64) -> i64
    %n = arith.minui %have, %max : i64
    %t1 = arith.addi %tail, %n : i64
    layout.store %t1, %q, @spsc::@tail atomic release : i64, !llvm.ptr
    return %n : i64
  }

  // Consumer: elements queued after tail, re-reading head only when the
  // cached copy shows fewer than want.
  func.func private @spsc_avail(%q: !llvm.ptr, %tail: i64, %want: i64) -> i64 {
    %hc = layout.load %q, @spsc::@head_cache : !llvm.ptr -> i64
    %have0 = arith.subi %hc, %tail : i64
    %short = arith.cmpi ult, %have0, %want : i64
    %have = scf.if %short -> (i64) {
      %h = layout.load %q, @spsc::@head atomic acquire : !llvm.ptr -> i64
      layout.store %h, %q, @spsc::@head_cache : i64, !llvm.ptr
      %d = arith.subi %h, %tail : i64
      scf.yield %d : i64
    } else {
      scf.yield %have0 : i64
    }
    return %have : i64
  }

  func.func @spsc_pop_batch(%q: !llvm.ptr, %out: !llvm.ptr, %max: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %tail = layout.load %q, @spsc::@tail : !llvm.ptr -> i64
    %have = func.call @spsc_avail(%q, %tail, %max) : (!llvm.ptr, i64, i64) -> i64
    %n = arith.minui %have, %max : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    scf.if %some {
      %false = arith.constant false
      func.call @spsc_copy(%q, %tail, %out, %n, %false) : (!llvm.ptr, i64, !llvm.ptr, i64, i1) -> ()
      %t1 = arith.addi %tail, %n : i64
      layout.store %t1, %q, @spsc::@tail atomic release : i64, !llvm.ptr
    }
    return %n : i64
  }

  func.func @spsc_count(%q: !llvm.ptr) -> i64 {
    %tail = layout.load %q, @spsc::@tail atomic acquire : !llvm.ptr -> i64
    %head = layout.load %q, @spsc::@head atomic acquire : !llvm.ptr -> i64
    %n = arith.subi %head, %tail : i64
    return %n : i64
  }

  //===-- MPSC ------------------------------------------------------------===//

  func.func private @mpsc_slot_at(%q: !llvm.ptr, %t: i64) -> !llvm.ptr {
    %m = layout.load %q, @mpsc::@mask : !llvm.ptr -> i64
    %st = layout.load %q, @mpsc::@stride : !llvm.ptr -> i64
    %slots = layout.load %q, @mpsc::@slots : !llvm.ptr -> !llvm.ptr
    %k = arith.andi %t, %m : i64
    %o = arith.muli %k, %st : i64
    %p = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  func.func @mpsc_create(%cap: i64, %esize: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %m8 = arith.constant -8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ok = func.call @pow2(%cap) : (i64) -> i1
    %r = scf.if %ok -> (!llvm.ptr) {
      %sz = layout.size @mpsc
      %q = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %r0 = arith.addi %esize, %c7 : i64
      %r8 = arith.andi %r0, %m8 : i64
      %h = layout.size @mpsc_slot
      %st = arith.addi %r8, %h : i64
      %bytes = arith.muli %cap, %st : i64
      %slots = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %nq = llvm.icmp "eq" %q, %null : !llvm.ptr
      %ns = llvm.icmp "eq" %slots, %null : !llvm.ptr
      %bad = arith.ori %nq, %ns : i1
      %res = scf.if %bad -> (!llvm.ptr) {
        llvm.call @free(%q) : (!llvm.ptr) -> ()
        llvm.call @free(%slots) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      } else {
        %m = arith.subi %cap, %c1 : i64
        layout.store %m, %q, @mpsc::@mask : i64, !llvm.ptr
        layout.store %esize, %q, @mpsc::@esize : i64, !llvm.ptr
        layout.store %st, %q, @mpsc::@stride : i64, !llvm.ptr
        layout.store %slots, %q, @mpsc::@slots : !llvm.ptr, !llvm.ptr
        scf.for %k = %c0 to %cap step %c1 : i64 {
          %o = arith.muli %k, %st : i64
          %s = llvm.getelementptr %slots[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %k, %s, @mpsc_slot::@seq : i64, !llvm.ptr
        }
        scf.yield %q : !llvm.ptr
      }
      scf.yield %res : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // No push or pop may be running.
  func.func @mpsc_destroy(%q: !llvm.ptr) {
    %slots = layout.load %q, @mpsc::@slots : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%slots) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    return
  }

  func.func @mpsc_push(%q: !llvm.ptr, %e: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fail = arith.constant -1 : i64
    %ep = layout.addr %q, @mpsc::@enq : !llvm.ptr
    llvm.call @preempt_disable() : () -> ()
    %p0 = llvm.load %ep atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    // (ticket, state): state 0 retry, 1 claimed, 2 full.
    %fin:2 = scf.while (%pos = %p0, %st = %c0) : (i64, i64) -> (i64, i64) {
      %again = arith.cmpi eq, %st, %c0 : i64
      scf.condition(%again) %pos, %st : i64, i64
    } do {
    ^bb0(%pos: i64, %st0: i64):
      %slot = func.call @mpsc_slot_at(%q, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
      %seq = layout.load %slot, @mpsc_slot::@seq atomic acquire : !llvm.ptr -> i64
      %dif = arith.subi %seq, %pos : i64
      %free = arith.cmpi eq, %dif, %c0 : i64
      %full = arith.cmpi slt, %dif, %c0 : i64
      %next:2 = scf.if %free -> (i64, i64) {
        %p1 = arith.addi %pos, %c1 : i64
        %pair = llvm.cmpxchg %ep, %pos, %p1 monotonic monotonic : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %cur = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
        %np = arith.select %won, %pos, %cur : i64
        %ns = arith.select %won, %c1, %c0 : i64
        scf.yield %np, %ns : i64, i64
      } else {
        %c2 = arith.constant 2 : i64
        %reload = llvm.load %ep atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
        %np = arith.select %full, %pos, %reload : i64
        %ns = arith.select %full, %c2, %c0 : i64
        scf.yield %np, %ns : i64, i64
      }
      scf.yield %next#0, %next#1 : i64, i64
    }
    %claimed = arith.cmpi eq, %fin#1, %c1 : i64
    %r = scf.if %claimed -> (i64) {
      %slot = func.call @mpsc_slot_at(%q, %fin#0) : (!llvm.ptr, i64) -> !llvm.ptr
      %hsz = layout.size @mpsc_slot
      %d = llvm.getelementptr %slot[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %es = layout.load %q, @mpsc::@esize : !llvm.ptr -> i64
      %x = llvm.call @memcpy(%d, %e, %es) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %t1 = arith.addi %fin#0, %c1 : i64
      layout.store %t1, %slot, @mpsc_slot::@seq atomic release : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %fail : i64
    }
    llvm.call @preempt_enable() : () -> ()
    return %r : i64
  }

  func.func @mpsc_pop(%q: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fail = arith.constant -1 : i64
    %pos = layout.load %q, @mpsc::@deq : !llvm.ptr -> i64
    %slot = func.call @mpsc_slot_at(%q, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
    %seq = layout.load %slot, @mpsc_slot::@seq atomic acquire : !llvm.ptr -> i64
    %p1 = arith.addi %pos, %c1 : i64
    %ready = arith.cmpi eq, %seq, %p1 : i64
    %r = scf.if %ready -> (i64) {
      %hsz = layout.size @mpsc_slot
      %d = llvm.getelementptr %slot[%hsz] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %es = layout.load %q, @mpsc::@esize : !llvm.ptr -> i64
      %x = llvm.call @memcpy(%out, %d, %es) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %m = layout.load %q, @mpsc::@mask : !llvm.ptr -> i64
      %lap = arith.addi %pos, %m : i64
      %free = arith.addi %lap, %c1 : i64
      layout.store %free, %slot, @mpsc_slot::@seq atomic release : i64, !llvm.ptr
      layout.store %p1, %q, @mpsc::@deq : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      scf.yield %fail : i64
    }
    return %r : i64
  }
}
