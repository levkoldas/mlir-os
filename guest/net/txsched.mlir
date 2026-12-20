// TX packet scheduler, one instance per TX queue (spec §10.5).  Not
// internally synchronised: the caller holds its TX queue lock.
//
// Structure.  8 service classes (@pkt::@class, TXC_* in
// guest/layout/txsched.mlir) served by weighted Deficit Round Robin
// (M. Shreedhar, G. Varghese, "Efficient Fair Queueing using Deficit Round
// Robin", SIGCOMM 1995, fig. 2, in the dequeue-one-packet form of Linux
// sch_drr) with an optional token-bucket shaper per class (RFC 2697 §2
// token bucket: rate CIR, depth CBS).  Inside each class, FQ-CoDel
// (RFC 8290): TXS_CLASS_FLOWS = 128 flow queues per class (TXS_FLOWS =
// 1024 per instance), a packet's queue is mix64(flow_hash ^ perturbation)
// mod 128 (the perturbation is fixed per instance, RFC 8290 §4.1.1), new
// and old flow lists with a per-flow DRR quantum (§4.2), CoDel per flow
// queue (RFC 8289; core/qdelay.mlir, 5 ms / 100 ms, mtu 1514) and, on
// overflow, head drops from the fattest flow (§4.1.2), so one producer
// cannot occupy every slot of its class.  Departure times follow the
// Earliest-Departure-Time model of Linux sch_fq and Carousel (A. Saeed et
// al., "Carousel: Scalable Traffic Shaping at End Hosts", SIGCOMM 2017):
// @pkt::@tstamp on enqueue is the packet's earliest departure (0 or a past
// time = now) and the scheduler releases it within a tolerance.
//
// DRR over classes.  Backlogged classes form the ActiveList.  A class
// joining it gets deficit = quantum * weight.  txs_dequeue looks at the
// class at the head and the packet its FQ would send next: when the
// class deficit covers it, it sends that packet and keeps the head
// position (a class whose backlog reaches 0 leaves the list), otherwise
// it adds quantum * weight and moves the class to the tail.  Over any
// interval in which classes i, j stay backlogged, bytes_i / bytes_j ->
// weight_i / weight_j (S&V theorem 2).  CoDel can replace the chosen
// packet with the next one of its flow after the deficit test; that
// packet is still sent and may leave the deficit negative.
//
// FQ inside a class (RFC 8290 §4.2 dequeue).  A flow queue that gets a
// packet while idle joins the new-flow list with deficit = quantum (the
// instance quantum, normally one MTU).  The class picks the head of the
// new list, else of the old list; a picked flow with deficit <= 0 gets
// quantum more and moves to the old list's tail; an empty picked flow
// leaves (to the old list when it was new and old flows exist, so a sparse
// flow cannot keep the new-flow priority); otherwise its head is sent
// through CoDel and its deficit pays the length.  Sparse flows (less than
// a quantum per round) are therefore served before backlogged ones.
//
// Pacing (EDT).  A flow whose head departure time lies beyond now + slack
// is throttled: it leaves the lists and waits in a binary min-heap keyed
// by that time (the throttled-flow rb-tree of sch_fq).  txs_dequeue first
// releases every throttled flow whose time is <= now + slack to the old
// list, so departures within the tolerance leave in one batch; the TX
// queue arms one exact timer (sched/timer.mlir) for the earliest
// txs_next_ns.  A packet whose departure lies beyond now + horizon is
// refused (stat 4, sch_fq's horizon_drop).  CoDel's sojourn is measured
// from max(enqueue time, departure time), so pacing delay is not queueing
// delay.  Defaults: slack TXS_SLACK = 50 us, horizon 10 s.
//
// Shares and the shared reserve.  The byte limit L (1 MiB by default) is
// soft-partitioned: class c is guaranteed G_c = (L - L/4) * w_c / sum(w)
// and the remaining quarter is a shared reserve.  A packet is always
// accepted while the total backlog fits L, so any class may borrow the
// reserve and the guarantees of idle classes; when the total exceeds L
// the scheduler pushes out head packets of the fattest flow of the class
// with the largest excess over its guarantee (the arriving packet counted)
// until it fits again (sharing with minimum allocation: F. Kamoun,
// L. Kleinrock, IEEE Trans. Commun. 28(7), 1980, enforced by push-out).
// A class within its guarantee is therefore never a victim, and inside a
// class the fattest flow pays (RFC 8290 §4.1.2).  Dropped packets are
// freed (pkt_free) and counted (stat 3).
//
// Shaping.  A class with rate > 0 has a bucket of depth burst bytes, full
// at txs_set_class, refilled at rate bytes/s, kept in nanobytes (bytes *
// 10^9) so refill (elapsed_ns * rate) is exact.  The class is eligible
// while tokens >= min(len, burst) of the packet its FQ picked; sending
// takes len bytes of tokens, possibly going negative.  An ineligible class
// moves to the ActiveList tail without a deficit credit; when every active
// class is ineligible txs_dequeue returns null and txs_next_ns gives the
// earliest time one becomes eligible.
//
// Instance: @txs (guest/layout/txsched.mlir, 140416 bytes, alloc_zeroed).
// Packets (@pkt): next (queue link), len, tstamp (departure in, ready
// time = max(departure, enqueue time) while queued).
//
// API:
//   txs_create(quantum_bytes, perturbation) -> ts | null   quantum in
//       1..2^40; classes start with weight 1, unshaped
//   txs_destroy(ts)                           frees queued packets
//   txs_set_class(ts, class, weight, rate_bytes_per_s, burst_bytes)
//       -> 0 | -EINVAL   class 0..7, weight 1..65536, rate 0..2^40, and
//       for rate > 0 burst 1..2^33 bytes (refills the bucket)
//   txs_set_limit(ts, bytes)                  1..2^40 (clamped)
//   txs_set_pacing(ts, slack_ns, horizon_ns) -> 0 | -EINVAL   slack
//       0..10^9, horizon slack..2^40
//   txs_enqueue(ts, pkt, class, flow_hash, now_ns) -> 0 (taken; it or
//       other packets may have been pushed out) | -ENOBUFS (beyond the
//       horizon or longer than the limit; not taken) | -EINVAL (class)
//   txs_dequeue(ts, now_ns) -> pkt | null
//   txs_next_ns(ts, now_ns) -> -1 nothing backlogged, 0 a packet is
//       eligible now, else the earliest time a flow is released or a
//       shaped class becomes eligible
//   txs_backlog(ts) -> bytes
//   txs_stat(ts, k) -> 0 enqueued, 1 dequeued, 2 CoDel drops, 3 overflow
//       drops (push-out and over-long packets), 4 horizon drops
//   txs_codel(ts, class, count_out) -> flows of the class in CoDel's
//       dropping state, -EINVAL class out of range; *count_out = sum of
//       their codel_count
//
// Complexity: enqueue O(1) plus O(TXS_CLASS_FLOWS + classes) per pushed-
// out packet (fattest-flow scan, as fq_codel_drop); dequeue O(log
// TXS_FLOWS) per released or throttled flow plus O(classes * (1 + max_len
// / min quantum)) DRR visits and O(1) per CoDel step; next_ns O(classes +
// listed flows of active classes).  Space: 140416 bytes per instance.
module {
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @pkt_free(!llvm.ptr)
  llvm.func @codel_init(!llvm.ptr, i64, i64)
  llvm.func @codel_should_drop(!llvm.ptr, i64, i64, i64, i64) -> i1
  llvm.func @codel_dropping(!llvm.ptr) -> i1
  llvm.func @codel_count(!llvm.ptr) -> i64
  func.func private @mix64(i64) -> i64

  func.func private @cls(%ts: !llvm.ptr, %c: i64) -> !llvm.ptr {
    %p = layout.addr %ts, @txs::@cls[%c] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @flw(%ts: !llvm.ptr, %g: i64) -> !llvm.ptr {
    %p = layout.addr %ts, @txs::@flow[%g] : !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func private @stat_inc(%ts: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %v = layout.load %ts, @txs::@stats[%k] : !llvm.ptr -> i64
    %n = arith.addi %v, %c1 : i64
    layout.store %n, %ts, @txs::@stats[%k] : i64, !llvm.ptr
    return
  }

  //===-- flow lists ------------------------------------------------------===//

  // Appends flow g to list l.
  func.func private @lst_push(%ts: !llvm.ptr, %l: !llvm.ptr, %g: i64) {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %m1, %f, @txs_flow::@next : i64, !llvm.ptr
    %tail = layout.load %l, @txs_list::@tail : !llvm.ptr -> i64
    %empty = arith.cmpi slt, %tail, %c0 : i64
    scf.if %empty {
      layout.store %g, %l, @txs_list::@head : i64, !llvm.ptr
    } else {
      %tf = func.call @flw(%ts, %tail) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %g, %tf, @txs_flow::@next : i64, !llvm.ptr
    }
    layout.store %g, %l, @txs_list::@tail : i64, !llvm.ptr
    return
  }

  // Removes and returns the head of the non-empty list l.
  func.func private @lst_pop(%ts: !llvm.ptr, %l: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %h = layout.load %l, @txs_list::@head : !llvm.ptr -> i64
    %f = func.call @flw(%ts, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = layout.load %f, @txs_flow::@next : !llvm.ptr -> i64
    layout.store %n, %l, @txs_list::@head : i64, !llvm.ptr
    %none = arith.cmpi slt, %n, %c0 : i64
    scf.if %none {
      layout.store %m1, %l, @txs_list::@tail : i64, !llvm.ptr
    }
    return %h : i64
  }

  //===-- throttled-flow heap (keyed by @txs_flow::@tnext) ----------------===//

  func.func private @hp_key(%ts: !llvm.ptr, %i: i64) -> i64 {
    %g = layout.load %ts, @txs::@heap[%i] : !llvm.ptr -> i64
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    %k = layout.load %f, @txs_flow::@tnext : !llvm.ptr -> i64
    return %k : i64
  }

  func.func private @hp_put(%ts: !llvm.ptr, %i: i64, %g: i64) {
    layout.store %g, %ts, @txs::@heap[%i] : i64, !llvm.ptr
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %i, %f, @txs_flow::@hpos : i64, !llvm.ptr
    return
  }

  func.func private @hp_up(%ts: !llvm.ptr, %i0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %false = arith.constant false
    %g = layout.load %ts, @txs::@heap[%i0] : !llvm.ptr -> i64
    %key = func.call @hp_key(%ts, %i0) : (!llvm.ptr, i64) -> i64
    %fin = scf.while (%i = %i0) : (i64) -> i64 {
      %pos = arith.cmpi sgt, %i, %c0 : i64
      %up = scf.if %pos -> (i1) {
        %im1 = arith.subi %i, %c1 : i64
        %p = arith.shrui %im1, %c1 : i64
        %pk = func.call @hp_key(%ts, %p) : (!llvm.ptr, i64) -> i64
        %gt = arith.cmpi sgt, %pk, %key : i64
        scf.yield %gt : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%up) %i : i64
    } do {
    ^bb0(%i: i64):
      %im1 = arith.subi %i, %c1 : i64
      %p = arith.shrui %im1, %c1 : i64
      %pg = layout.load %ts, @txs::@heap[%p] : !llvm.ptr -> i64
      func.call @hp_put(%ts, %i, %pg) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %p : i64
    }
    func.call @hp_put(%ts, %fin, %g) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @hp_down(%ts: !llvm.ptr, %i0: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %n = layout.load %ts, @txs::@nthr : !llvm.ptr -> i64
    %g = layout.load %ts, @txs::@heap[%i0] : !llvm.ptr -> i64
    %key = func.call @hp_key(%ts, %i0) : (!llvm.ptr, i64) -> i64
    %fin:2 = scf.while (%i = %i0) : (i64) -> (i64, i64) {
      %l0 = arith.muli %i, %c2 : i64
      %l = arith.addi %l0, %c1 : i64
      %r = arith.addi %l, %c1 : i64
      %has = arith.cmpi slt, %l, %n : i64
      %res:2 = scf.if %has -> (i1, i64) {
        %hasr = arith.cmpi slt, %r, %n : i64
        %lk = func.call @hp_key(%ts, %l) : (!llvm.ptr, i64) -> i64
        %ch:2 = scf.if %hasr -> (i64, i64) {
          %rk = func.call @hp_key(%ts, %r) : (!llvm.ptr, i64) -> i64
          %rl = arith.cmpi slt, %rk, %lk : i64
          %cc = arith.select %rl, %r, %l : i64
          %ck = arith.select %rl, %rk, %lk : i64
          scf.yield %cc, %ck : i64, i64
        } else {
          scf.yield %l, %lk : i64, i64
        }
        %down = arith.cmpi slt, %ch#1, %key : i64
        scf.yield %down, %ch#0 : i1, i64
      } else {
        scf.yield %false, %l : i1, i64
      }
      scf.condition(%res#0) %i, %res#1 : i64, i64
    } do {
    ^bb0(%i: i64, %ch: i64):
      %cg = layout.load %ts, @txs::@heap[%ch] : !llvm.ptr -> i64
      func.call @hp_put(%ts, %i, %cg) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %ch : i64
    }
    func.call @hp_put(%ts, %fin#0, %g) : (!llvm.ptr, i64, i64) -> ()
    return
  }

  func.func private @hp_push(%ts: !llvm.ptr, %g: i64) {
    %c1 = arith.constant 1 : i64
    %n = layout.load %ts, @txs::@nthr : !llvm.ptr -> i64
    func.call @hp_put(%ts, %n, %g) : (!llvm.ptr, i64, i64) -> ()
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %ts, @txs::@nthr : i64, !llvm.ptr
    func.call @hp_up(%ts, %n) : (!llvm.ptr, i64) -> ()
    return
  }

  // Removes heap position pos.
  func.func private @hp_remove(%ts: !llvm.ptr, %pos: i64) {
    %c1 = arith.constant 1 : i64
    %n = layout.load %ts, @txs::@nthr : !llvm.ptr -> i64
    %last = arith.subi %n, %c1 : i64
    layout.store %last, %ts, @txs::@nthr : i64, !llvm.ptr
    %moved = arith.cmpi ne, %pos, %last : i64
    scf.if %moved {
      %lg = layout.load %ts, @txs::@heap[%last] : !llvm.ptr -> i64
      func.call @hp_put(%ts, %pos, %lg) : (!llvm.ptr, i64, i64) -> ()
      func.call @hp_down(%ts, %pos) : (!llvm.ptr, i64) -> ()
      %lf = func.call @flw(%ts, %lg) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = layout.load %lf, @txs_flow::@hpos : !llvm.ptr -> i64
      func.call @hp_up(%ts, %lp) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  //===-- ActiveList of classes -------------------------------------------===//

  func.func private @act_push(%ts: !llvm.ptr, %c: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %m1, %cl, @txs_class::@next : i64, !llvm.ptr
    layout.store %c1, %cl, @txs_class::@active : i64, !llvm.ptr
    %tail = layout.load %ts, @txs::@act_tail : !llvm.ptr -> i64
    %empty = arith.cmpi slt, %tail, %c0 : i64
    scf.if %empty {
      layout.store %c, %ts, @txs::@act_head : i64, !llvm.ptr
    } else {
      %tcl = func.call @cls(%ts, %tail) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c, %tcl, @txs_class::@next : i64, !llvm.ptr
    }
    layout.store %c, %ts, @txs::@act_tail : i64, !llvm.ptr
    %n = layout.load %ts, @txs::@nact : !llvm.ptr -> i64
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %ts, @txs::@nact : i64, !llvm.ptr
    return
  }

  func.func private @act_pop(%ts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %h = layout.load %ts, @txs::@act_head : !llvm.ptr -> i64
    %hcl = func.call @cls(%ts, %h) : (!llvm.ptr, i64) -> !llvm.ptr
    %next = layout.load %hcl, @txs_class::@next : !llvm.ptr -> i64
    layout.store %next, %ts, @txs::@act_head : i64, !llvm.ptr
    %none = arith.cmpi slt, %next, %c0 : i64
    scf.if %none {
      layout.store %m1, %ts, @txs::@act_tail : i64, !llvm.ptr
    }
    layout.store %c0, %hcl, @txs_class::@active : i64, !llvm.ptr
    %n = layout.load %ts, @txs::@nact : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %ts, @txs::@nact : i64, !llvm.ptr
    return %h : i64
  }

  func.func private @rotate(%ts: !llvm.ptr) {
    %h = func.call @act_pop(%ts) : (!llvm.ptr) -> i64
    func.call @act_push(%ts, %h) : (!llvm.ptr, i64) -> ()
    return
  }

  // quantum * weight of class block cl.
  func.func private @cls_quantum(%ts: !llvm.ptr, %cl: !llvm.ptr) -> i64 {
    %q = layout.load %ts, @txs::@quantum : !llvm.ptr -> i64
    %w = layout.load %cl, @txs_class::@weight : !llvm.ptr -> i64
    %r = arith.muli %q, %w : i64
    return %r : i64
  }

  // Puts class c on the ActiveList with a fresh deficit unless it is on it.
  func.func private @cls_activate(%ts: !llvm.ptr, %c: i64) {
    %c0 = arith.constant 0 : i64
    %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
    %a = layout.load %cl, @txs_class::@active : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %a, %c0 : i64
    scf.if %idle {
      %q = func.call @cls_quantum(%ts, %cl) : (!llvm.ptr, !llvm.ptr) -> i64
      layout.store %q, %cl, @txs_class::@deficit : i64, !llvm.ptr
      func.call @act_push(%ts, %c) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func private @class_of(%g: i64) -> i64 {
    %cf = layout.constant @TXS_CLASS_FLOWS
    %c = arith.divui %g, %cf : i64
    return %c : i64
  }

  //===-- token buckets ---------------------------------------------------===//

  // Tokens (nanobytes) of a shaped class at `now`, without storing them.
  func.func private @tokens_at(%cl: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rate = layout.load %cl, @txs_class::@rate : !llvm.ptr -> i64
    %burst = layout.load %cl, @txs_class::@burst : !llvm.ptr -> i64
    %tok = layout.load %cl, @txs_class::@tokens : !llvm.ptr -> i64
    %last = layout.load %cl, @txs_class::@last : !llvm.ptr -> i64
    %el = arith.subi %now, %last : i64
    %need = arith.subi %burst, %tok : i64
    %elpos = arith.cmpi sgt, %el, %c0 : i64
    %needpos = arith.cmpi sgt, %need, %c0 : i64
    %grow = arith.andi %elpos, %needpos : i1
    %r = scf.if %grow -> (i64) {
      %rm1 = arith.subi %rate, %c1 : i64
      %nr = arith.addi %need, %rm1 : i64
      %fill = arith.divui %nr, %rate : i64
      %full = arith.cmpi sge, %el, %fill : i64
      %add = arith.muli %el, %rate : i64
      %part = arith.addi %tok, %add : i64
      %v = arith.select %full, %burst, %part : i64
      scf.yield %v : i64
    } else {
      scf.yield %tok : i64
    }
    return %r : i64
  }

  func.func private @refill(%cl: !llvm.ptr, %now: i64) {
    %tok = func.call @tokens_at(%cl, %now) : (!llvm.ptr, i64) -> i64
    layout.store %tok, %cl, @txs_class::@tokens : i64, !llvm.ptr
    %last = layout.load %cl, @txs_class::@last : !llvm.ptr -> i64
    %later = arith.maxsi %last, %now : i64
    layout.store %later, %cl, @txs_class::@last : i64, !llvm.ptr
    return
  }

  // Eligibility threshold (nanobytes) for a packet of `len` bytes.
  func.func private @threshold(%cl: !llvm.ptr, %len: i64) -> i64 {
    %giga = arith.constant 1000000000 : i64
    %burst = layout.load %cl, @txs_class::@burst : !llvm.ptr -> i64
    %lnb = arith.muli %len, %giga : i64
    %t = arith.minsi %lnb, %burst : i64
    return %t : i64
  }

  // Earliest time >= now at which a packet of `len` bytes is eligible in
  // class cl (now when unshaped or the bucket suffices).
  func.func private @token_time(%cl: !llvm.ptr, %len: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %rate = layout.load %cl, @txs_class::@rate : !llvm.ptr -> i64
    %shaped = arith.cmpi ne, %rate, %c0 : i64
    %r = scf.if %shaped -> (i64) {
      %tok = func.call @tokens_at(%cl, %now) : (!llvm.ptr, i64) -> i64
      %thr = func.call @threshold(%cl, %len) : (!llvm.ptr, i64) -> i64
      %enough = arith.cmpi sge, %tok, %thr : i64
      %t = scf.if %enough -> (i64) {
        scf.yield %now : i64
      } else {
        %need = arith.subi %thr, %tok : i64
        %rm1 = arith.subi %rate, %c1 : i64
        %nr = arith.addi %need, %rm1 : i64
        %wait = arith.divui %nr, %rate : i64
        %at = arith.addi %now, %wait : i64
        scf.yield %at : i64
      }
      scf.yield %t : i64
    } else {
      scf.yield %now : i64
    }
    return %r : i64
  }

  //===-- flow queues -----------------------------------------------------===//

  // Unlinks the head packet of flow g and updates the byte counts.
  func.func private @flow_pop(%ts: !llvm.ptr, %g: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
    %next = layout.load %p, @pkt::@next : !llvm.ptr -> !llvm.ptr
    layout.store %next, %f, @txs_flow::@head : !llvm.ptr, !llvm.ptr
    %last = llvm.icmp "eq" %next, %null : !llvm.ptr
    scf.if %last {
      layout.store %null, %f, @txs_flow::@tail : !llvm.ptr, !llvm.ptr
    }
    layout.store %null, %p, @pkt::@next : !llvm.ptr, !llvm.ptr
    %len = layout.load %p, @pkt::@len : !llvm.ptr -> i64
    %fb = layout.load %f, @txs_flow::@bytes : !llvm.ptr -> i64
    %fb1 = arith.subi %fb, %len : i64
    layout.store %fb1, %f, @txs_flow::@bytes : i64, !llvm.ptr
    %c = func.call @class_of(%g) : (i64) -> i64
    %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
    %cb = layout.load %cl, @txs_class::@bytes : !llvm.ptr -> i64
    %cb1 = arith.subi %cb, %len : i64
    layout.store %cb1, %cl, @txs_class::@bytes : i64, !llvm.ptr
    %tb = layout.load %ts, @txs::@backlog : !llvm.ptr -> i64
    %tb1 = arith.subi %tb, %len : i64
    layout.store %tb1, %ts, @txs::@backlog : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  // An idle flow g that just got packets: the new-flow list when its head
  // may leave within the slack, else the throttled heap.
  func.func private @flow_activate(%ts: !llvm.ptr, %g: i64, %now: i64) {
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    %head = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
    %t = layout.load %head, @pkt::@tstamp : !llvm.ptr -> i64
    %slack = layout.load %ts, @txs::@slack : !llvm.ptr -> i64
    %lim = arith.addi %now, %slack : i64
    %late = arith.cmpi sgt, %t, %lim : i64
    scf.if %late {
      layout.store %t, %f, @txs_flow::@tnext : i64, !llvm.ptr
      layout.store %c3, %f, @txs_flow::@list : i64, !llvm.ptr
      func.call @hp_push(%ts, %g) : (!llvm.ptr, i64) -> ()
    } else {
      %q = layout.load %ts, @txs::@quantum : !llvm.ptr -> i64
      layout.store %q, %f, @txs_flow::@deficit : i64, !llvm.ptr
      layout.store %c1, %f, @txs_flow::@list : i64, !llvm.ptr
      %c = func.call @class_of(%g) : (i64) -> i64
      %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %nl = layout.addr %cl, @txs_class::@newf : !llvm.ptr
      func.call @lst_push(%ts, %nl, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @cls_activate(%ts, %c) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  // Moves every throttled flow due by now + slack to its class's old list.
  func.func private @release(%ts: !llvm.ptr, %now: i64) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %false = arith.constant false
    %slack = layout.load %ts, @txs::@slack : !llvm.ptr -> i64
    %lim = arith.addi %now, %slack : i64
    scf.while : () -> () {
      %n = layout.load %ts, @txs::@nthr : !llvm.ptr -> i64
      %any = arith.cmpi sgt, %n, %c0 : i64
      %due = scf.if %any -> (i1) {
        %k = func.call @hp_key(%ts, %c0) : (!llvm.ptr, i64) -> i64
        %d = arith.cmpi sle, %k, %lim : i64
        scf.yield %d : i1
      } else {
        scf.yield %false : i1
      }
      scf.condition(%due)
    } do {
      %g = layout.load %ts, @txs::@heap[%c0] : !llvm.ptr -> i64
      func.call @hp_remove(%ts, %c0) : (!llvm.ptr, i64) -> ()
      %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c2, %f, @txs_flow::@list : i64, !llvm.ptr
      %c = func.call @class_of(%g) : (i64) -> i64
      %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %ol = layout.addr %cl, @txs_class::@oldf : !llvm.ptr
      func.call @lst_push(%ts, %ol, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @cls_activate(%ts, %c) : (!llvm.ptr, i64) -> ()
      scf.yield
    }
    return
  }

  // RFC 8290 §4.2 flow selection in class c: the flow whose head packet is
  // sent next (left at the head of its list), or -1 when the class has no
  // eligible packet.  Empty, exhausted and not-yet-due flows are moved on
  // the way.
  func.func private @select(%ts: !llvm.ptr, %c: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m1 = arith.constant -1 : i64
    %m2 = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
    %newl = layout.addr %cl, @txs_class::@newf : !llvm.ptr
    %oldl = layout.addr %cl, @txs_class::@oldf : !llvm.ptr
    %q = layout.load %ts, @txs::@quantum : !llvm.ptr -> i64
    %slack = layout.load %ts, @txs::@slack : !llvm.ptr -> i64
    %lim = arith.addi %now, %slack : i64
    %res = scf.while (%r = %m2) : (i64) -> i64 {
      %go = arith.cmpi eq, %r, %m2 : i64
      scf.condition(%go) %r : i64
    } do {
    ^bb0(%r: i64):
      %nh = layout.load %newl, @txs_list::@head : !llvm.ptr -> i64
      %isnew = arith.cmpi sge, %nh, %c0 : i64
      %l = arith.select %isnew, %newl, %oldl : !llvm.ptr
      %g = layout.load %l, @txs_list::@head : !llvm.ptr -> i64
      %none = arith.cmpi slt, %g, %c0 : i64
      %nr = scf.if %none -> (i64) {
        scf.yield %m1 : i64
      } else {
        %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
        %head = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
        %empty = llvm.icmp "eq" %head, %null : !llvm.ptr
        %r1 = scf.if %empty -> (i64) {
          %x = func.call @lst_pop(%ts, %l) : (!llvm.ptr, !llvm.ptr) -> i64
          %oh = layout.load %oldl, @txs_list::@head : !llvm.ptr -> i64
          %olds = arith.cmpi sge, %oh, %c0 : i64
          %tomove = arith.andi %isnew, %olds : i1
          scf.if %tomove {
            func.call @lst_push(%ts, %oldl, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            layout.store %c2, %f, @txs_flow::@list : i64, !llvm.ptr
          } else {
            layout.store %c0, %f, @txs_flow::@list : i64, !llvm.ptr
          }
          scf.yield %m2 : i64
        } else {
          %d = layout.load %f, @txs_flow::@deficit : !llvm.ptr -> i64
          %poor = arith.cmpi sle, %d, %c0 : i64
          %r2 = scf.if %poor -> (i64) {
            %x = func.call @lst_pop(%ts, %l) : (!llvm.ptr, !llvm.ptr) -> i64
            func.call @lst_push(%ts, %oldl, %g) : (!llvm.ptr, !llvm.ptr, i64) -> ()
            layout.store %c2, %f, @txs_flow::@list : i64, !llvm.ptr
            // The only listed flow is picked again until its deficit is
            // positive: give it floor(-d / quantum) + 1 quanta at once
            // instead of one per pass.
            %nh2 = layout.load %newl, @txs_list::@head : !llvm.ptr -> i64
            %oh2 = layout.load %oldl, @txs_list::@head : !llvm.ptr -> i64
            %nonew = arith.cmpi slt, %nh2, %c0 : i64
            %first = arith.cmpi eq, %oh2, %g : i64
            %sole = arith.andi %nonew, %first : i1
            %c1s = arith.constant 1 : i64
            %neg = arith.subi %c0, %d : i64
            %kq = arith.divui %neg, %q : i64
            %kq1 = arith.addi %kq, %c1s : i64
            %k = arith.select %sole, %kq1, %c1s : i64
            %credit = arith.muli %k, %q : i64
            %d1 = arith.addi %d, %credit : i64
            layout.store %d1, %f, @txs_flow::@deficit : i64, !llvm.ptr
            scf.yield %m2 : i64
          } else {
            %t = layout.load %head, @pkt::@tstamp : !llvm.ptr -> i64
            %late = arith.cmpi sgt, %t, %lim : i64
            %r3 = scf.if %late -> (i64) {
              %x = func.call @lst_pop(%ts, %l) : (!llvm.ptr, !llvm.ptr) -> i64
              layout.store %t, %f, @txs_flow::@tnext : i64, !llvm.ptr
              layout.store %c3, %f, @txs_flow::@list : i64, !llvm.ptr
              func.call @hp_push(%ts, %g) : (!llvm.ptr, i64) -> ()
              scf.yield %m2 : i64
            } else {
              scf.yield %g : i64
            }
            scf.yield %r3 : i64
          }
          scf.yield %r2 : i64
        }
        scf.yield %r1 : i64
      }
      scf.yield %nr : i64
    }
    return %res : i64
  }

  // Removes head packets of flow g through CoDel; returns the packet to
  // send (CoDel drops need backlog > mtu, so one always remains).
  func.func private @codel_pop(%ts: !llvm.ptr, %g: i64, %now: i64) -> !llvm.ptr {
    %c2 = arith.constant 2 : i64
    %mtu = arith.constant 1514 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
    %cd = layout.addr %f, @txs_flow::@codel : !llvm.ptr
    %sent = scf.while (%cur = %null) : (!llvm.ptr) -> !llvm.ptr {
      %p = func.call @flow_pop(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %stamp = layout.load %p, @pkt::@tstamp : !llvm.ptr -> i64
      %soj = arith.subi %now, %stamp : i64
      %left = layout.load %f, @txs_flow::@bytes : !llvm.ptr -> i64
      %drop = llvm.call @codel_should_drop(%cd, %soj, %now, %left, %mtu) : (!llvm.ptr, i64, i64, i64, i64) -> i1
      scf.if %drop {
        llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
        func.call @stat_inc(%ts, %c2) : (!llvm.ptr, i64) -> ()
      }
      scf.condition(%drop) %p : !llvm.ptr
    } do {
    ^bb0(%dropped: !llvm.ptr):
      scf.yield %dropped : !llvm.ptr
    }
    return %sent : !llvm.ptr
  }

  // One DRR step on the ActiveList head.  Returns (consecutive ineligible
  // visits, sent packet or null, continue).
  func.func private @step(%ts: !llvm.ptr, %now: i64, %skips: i64) -> (i64, !llvm.ptr, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %true = arith.constant true
    %false = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %nact = layout.load %ts, @txs::@nact : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %nact, %c0 : i64
    %blocked = arith.cmpi sge, %skips, %nact : i64
    %stop = arith.ori %idle, %blocked : i1
    %r:3 = scf.if %stop -> (i64, !llvm.ptr, i1) {
      scf.yield %skips, %null, %false : i64, !llvm.ptr, i1
    } else {
      %c = layout.load %ts, @txs::@act_head : !llvm.ptr -> i64
      %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %g = func.call @select(%ts, %c, %now) : (!llvm.ptr, i64, i64) -> i64
      %none = arith.cmpi slt, %g, %c0 : i64
      %r0:3 = scf.if %none -> (i64, !llvm.ptr, i1) {
        %gone = func.call @act_pop(%ts) : (!llvm.ptr) -> i64
        scf.yield %skips, %null, %true : i64, !llvm.ptr, i1
      } else {
        %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
        %head = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
        %len = layout.load %head, @pkt::@len : !llvm.ptr -> i64
        %rate = layout.load %cl, @txs_class::@rate : !llvm.ptr -> i64
        %shaped = arith.cmpi ne, %rate, %c0 : i64
        %starved = scf.if %shaped -> (i1) {
          func.call @refill(%cl, %now) : (!llvm.ptr, i64) -> ()
          %tok = layout.load %cl, @txs_class::@tokens : !llvm.ptr -> i64
          %thr = func.call @threshold(%cl, %len) : (!llvm.ptr, i64) -> i64
          %short = arith.cmpi slt, %tok, %thr : i64
          scf.yield %short : i1
        } else {
          scf.yield %false : i1
        }
        %r1:3 = scf.if %starved -> (i64, !llvm.ptr, i1) {
          func.call @rotate(%ts) : (!llvm.ptr) -> ()
          %sk = arith.addi %skips, %c1 : i64
          scf.yield %sk, %null, %true : i64, !llvm.ptr, i1
        } else {
          %def = layout.load %cl, @txs_class::@deficit : !llvm.ptr -> i64
          %poor = arith.cmpi slt, %def, %len : i64
          %r2:3 = scf.if %poor -> (i64, !llvm.ptr, i1) {
            %q = func.call @cls_quantum(%ts, %cl) : (!llvm.ptr, !llvm.ptr) -> i64
            // Alone on the ActiveList, the rotation is a no-op and the
            // next steps would credit quantum after quantum to the same
            // head: credit ceil((len - deficit) / quantum) of them at once
            // (a 64 KB GSO packet with a 1514 B quantum: 1 step, not 43).
            %alone = arith.cmpi eq, %nact, %c1 : i64
            %need = arith.subi %len, %def : i64
            %qm1 = arith.subi %q, %c1 : i64
            %need1 = arith.addi %need, %qm1 : i64
            %kq = arith.divui %need1, %q : i64
            %k = arith.select %alone, %kq, %c1 : i64
            %credit = arith.muli %k, %q : i64
            %d1 = arith.addi %def, %credit : i64
            layout.store %d1, %cl, @txs_class::@deficit : i64, !llvm.ptr
            func.call @rotate(%ts) : (!llvm.ptr) -> ()
            scf.yield %c0, %null, %true : i64, !llvm.ptr, i1
          } else {
            %giga = arith.constant 1000000000 : i64
            %p = func.call @codel_pop(%ts, %g, %now) : (!llvm.ptr, i64, i64) -> !llvm.ptr
            %plen = layout.load %p, @pkt::@len : !llvm.ptr -> i64
            %cd = layout.load %cl, @txs_class::@deficit : !llvm.ptr -> i64
            %cd1 = arith.subi %cd, %plen : i64
            layout.store %cd1, %cl, @txs_class::@deficit : i64, !llvm.ptr
            %fd = layout.load %f, @txs_flow::@deficit : !llvm.ptr -> i64
            %fd1 = arith.subi %fd, %plen : i64
            layout.store %fd1, %f, @txs_flow::@deficit : i64, !llvm.ptr
            scf.if %shaped {
              %tok = layout.load %cl, @txs_class::@tokens : !llvm.ptr -> i64
              %cost = arith.muli %plen, %giga : i64
              %tok1 = arith.subi %tok, %cost : i64
              layout.store %tok1, %cl, @txs_class::@tokens : i64, !llvm.ptr
            }
            %cb = layout.load %cl, @txs_class::@bytes : !llvm.ptr -> i64
            %drained = arith.cmpi eq, %cb, %c0 : i64
            scf.if %drained {
              %gone = func.call @act_pop(%ts) : (!llvm.ptr) -> i64
            }
            func.call @stat_inc(%ts, %c1) : (!llvm.ptr, i64) -> ()
            scf.yield %c0, %p, %false : i64, !llvm.ptr, i1
          }
          scf.yield %r2#0, %r2#1, %r2#2 : i64, !llvm.ptr, i1
        }
        scf.yield %r1#0, %r1#1, %r1#2 : i64, !llvm.ptr, i1
      }
      scf.yield %r0#0, %r0#1, %r0#2 : i64, !llvm.ptr, i1
    }
    return %r#0, %r#1, %r#2 : i64, !llvm.ptr, i1
  }

  //===-- shares and push-out ---------------------------------------------===//

  // Guaranteed bytes of class c: (L - L/4) * w_c / sum(w).
  func.func private @share(%ts: !llvm.ptr, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %nc = layout.constant @TXS_CLASSES
    %lim = layout.load %ts, @txs::@limit : !llvm.ptr -> i64
    %sum = scf.for %i = %c0 to %nc step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %cl = func.call @cls(%ts, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %w = layout.load %cl, @txs_class::@weight : !llvm.ptr -> i64
      %s1 = arith.addi %s, %w : i64
      scf.yield %s1 : i64
    }
    %res = arith.shrui %lim, %c2 : i64
    %pool = arith.subi %lim, %res : i64
    %ccl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
    %wc = layout.load %ccl, @txs_class::@weight : !llvm.ptr -> i64
    %num = arith.muli %pool, %wc : i64
    %g = arith.divui %num, %sum : i64
    return %g : i64
  }

  // The backlogged class with the largest excess over its share.
  func.func private @victim_class(%ts: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %nc = layout.constant @TXS_CLASSES
    %min = arith.constant -9223372036854775808 : i64
    %best:2 = scf.for %c = %c0 to %nc step %c1 iter_args(%bc = %m1, %bx = %min) -> (i64, i64) : i64 {
      %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %cl, @txs_class::@bytes : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %b, %c0 : i64
      %r:2 = scf.if %has -> (i64, i64) {
        %g = func.call @share(%ts, %c) : (!llvm.ptr, i64) -> i64
        %x = arith.subi %b, %g : i64
        %more = arith.cmpi sgt, %x, %bx : i64
        %nc2 = arith.select %more, %c, %bc : i64
        %nx = arith.select %more, %x, %bx : i64
        scf.yield %nc2, %nx : i64, i64
      } else {
        scf.yield %bc, %bx : i64, i64
      }
      scf.yield %r#0, %r#1 : i64, i64
    }
    return %best#0 : i64
  }

  // The flow of class c holding the most bytes (RFC 8290 §4.1.2).
  func.func private @fattest(%ts: !llvm.ptr, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %cf = layout.constant @TXS_CLASS_FLOWS
    %base = arith.muli %c, %cf : i64
    %end = arith.addi %base, %cf : i64
    %best:2 = scf.for %g = %base to %end step %c1 iter_args(%bg = %m1, %bb = %c0) -> (i64, i64) : i64 {
      %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %f, @txs_flow::@bytes : !llvm.ptr -> i64
      %more = arith.cmpi sgt, %b, %bb : i64
      %ng = arith.select %more, %g, %bg : i64
      %nb = arith.select %more, %b, %bb : i64
      scf.yield %ng, %nb : i64, i64
    }
    return %best#0 : i64
  }

  // Pushes out packets until the backlog fits the limit.
  func.func private @overflow(%ts: !llvm.ptr) {
    %c3 = arith.constant 3 : i64
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.while : () -> () {
      %b = layout.load %ts, @txs::@backlog : !llvm.ptr -> i64
      %lim = layout.load %ts, @txs::@limit : !llvm.ptr -> i64
      %over = arith.cmpi sgt, %b, %lim : i64
      scf.condition(%over)
    } do {
      %c = func.call @victim_class(%ts) : (!llvm.ptr) -> i64
      %g = func.call @fattest(%ts, %c) : (!llvm.ptr, i64) -> i64
      %p = func.call @flow_pop(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @pkt_free(%p) : (!llvm.ptr) -> ()
      func.call @stat_inc(%ts, %c3) : (!llvm.ptr, i64) -> ()
      %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %h = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %h, %null : !llvm.ptr
      %l = layout.load %f, @txs_flow::@list : !llvm.ptr -> i64
      %thr = arith.cmpi eq, %l, %c3 : i64
      %gone = arith.andi %empty, %thr : i1
      scf.if %gone {
        %pos = layout.load %f, @txs_flow::@hpos : !llvm.ptr -> i64
        func.call @hp_remove(%ts, %pos) : (!llvm.ptr, i64) -> ()
        layout.store %c0, %f, @txs_flow::@list : i64, !llvm.ptr
      }
      scf.yield
    }
    return
  }

  //===-- API -------------------------------------------------------------===//

  func.func @txs_create(%quantum: i64, %perturb: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m1 = arith.constant -1 : i64
    %qmax = arith.constant 1099511627776 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %qpos = arith.cmpi sgt, %quantum, %c0 : i64
    %qsmall = arith.cmpi sle, %quantum, %qmax : i64
    %qok = arith.andi %qpos, %qsmall : i1
    %r = scf.if %qok -> (!llvm.ptr) {
      %size = layout.size @txs
      %ts = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %ts, %null : !llvm.ptr
      scf.if %ok {
        %mib = arith.constant 1048576 : i64
        %slack = arith.constant 50000 : i64
        %horizon = arith.constant 10000000000 : i64
        %target = arith.constant 5000000 : i64
        %ival = arith.constant 100000000 : i64
        %nc = layout.constant @TXS_CLASSES
        %nf = layout.constant @TXS_FLOWS
        layout.store %quantum, %ts, @txs::@quantum : i64, !llvm.ptr
        layout.store %mib, %ts, @txs::@limit : i64, !llvm.ptr
        layout.store %m1, %ts, @txs::@act_head : i64, !llvm.ptr
        layout.store %m1, %ts, @txs::@act_tail : i64, !llvm.ptr
        layout.store %perturb, %ts, @txs::@perturb : i64, !llvm.ptr
        layout.store %slack, %ts, @txs::@slack : i64, !llvm.ptr
        layout.store %horizon, %ts, @txs::@horizon : i64, !llvm.ptr
        scf.for %c = %c0 to %nc step %c1 : i64 {
          %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %c1, %cl, @txs_class::@weight : i64, !llvm.ptr
          %nl = layout.addr %cl, @txs_class::@newf : !llvm.ptr
          %ol = layout.addr %cl, @txs_class::@oldf : !llvm.ptr
          layout.store %m1, %nl, @txs_list::@head : i64, !llvm.ptr
          layout.store %m1, %nl, @txs_list::@tail : i64, !llvm.ptr
          layout.store %m1, %ol, @txs_list::@head : i64, !llvm.ptr
          layout.store %m1, %ol, @txs_list::@tail : i64, !llvm.ptr
        }
        scf.for %g = %c0 to %nf step %c1 : i64 {
          %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %m1, %f, @txs_flow::@next : i64, !llvm.ptr
          %cd = layout.addr %f, @txs_flow::@codel : !llvm.ptr
          llvm.call @codel_init(%cd, %target, %ival) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      scf.yield %ts : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @txs_destroy(%ts: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nf = layout.constant @TXS_FLOWS
    scf.for %g = %c0 to %nf step %c1 : i64 {
      %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %first = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
      %end = scf.while (%p = %first) : (!llvm.ptr) -> !llvm.ptr {
        %more = llvm.icmp "ne" %p, %null : !llvm.ptr
        scf.condition(%more) %p : !llvm.ptr
      } do {
      ^bb0(%q: !llvm.ptr):
        %next = layout.load %q, @pkt::@next : !llvm.ptr -> !llvm.ptr
        llvm.call @pkt_free(%q) : (!llvm.ptr) -> ()
        scf.yield %next : !llvm.ptr
      }
    }
    llvm.call @free(%ts) : (!llvm.ptr) -> ()
    return
  }

  func.func @txs_set_class(%ts: !llvm.ptr, %c: i64, %w: i64, %rate: i64, %burst: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @TXS_CLASSES
    %wmax = arith.constant 65536 : i64
    %bmax = arith.constant 8589934592 : i64
    %rmax = arith.constant 1099511627776 : i64
    %einval = arith.constant -22 : i64
    %cok = arith.cmpi ult, %c, %nc : i64
    %wlo = arith.cmpi sge, %w, %c1 : i64
    %whi = arith.cmpi sle, %w, %wmax : i64
    %rlo = arith.cmpi sge, %rate, %c0 : i64
    %rhi = arith.cmpi sle, %rate, %rmax : i64
    %rok = arith.andi %rlo, %rhi : i1
    %unshaped = arith.cmpi eq, %rate, %c0 : i64
    %blo = arith.cmpi sge, %burst, %c1 : i64
    %bhi = arith.cmpi sle, %burst, %bmax : i64
    %bok0 = arith.andi %blo, %bhi : i1
    %bok = arith.ori %unshaped, %bok0 : i1
    %a1 = arith.andi %cok, %wlo : i1
    %a2 = arith.andi %a1, %whi : i1
    %a3 = arith.andi %a2, %rok : i1
    %ok = arith.andi %a3, %bok : i1
    scf.if %ok {
      %giga = arith.constant 1000000000 : i64
      %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
      %bnb0 = arith.muli %burst, %giga : i64
      %bnb = arith.select %unshaped, %c0, %bnb0 : i64
      layout.store %w, %cl, @txs_class::@weight : i64, !llvm.ptr
      layout.store %rate, %cl, @txs_class::@rate : i64, !llvm.ptr
      layout.store %bnb, %cl, @txs_class::@burst : i64, !llvm.ptr
      layout.store %bnb, %cl, @txs_class::@tokens : i64, !llvm.ptr
      layout.store %c0, %cl, @txs_class::@last : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func @txs_set_limit(%ts: !llvm.ptr, %bytes: i64) {
    %c1 = arith.constant 1 : i64
    %lmax = arith.constant 1099511627776 : i64
    %a = arith.maxsi %bytes, %c1 : i64
    %b = arith.minsi %a, %lmax : i64
    layout.store %b, %ts, @txs::@limit : i64, !llvm.ptr
    return
  }

  func.func @txs_set_pacing(%ts: !llvm.ptr, %slack: i64, %horizon: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %smax = arith.constant 1000000000 : i64
    %hmax = arith.constant 1099511627776 : i64
    %einval = arith.constant -22 : i64
    %s0 = arith.cmpi sge, %slack, %c0 : i64
    %s1 = arith.cmpi sle, %slack, %smax : i64
    %h0 = arith.cmpi sge, %horizon, %slack : i64
    %h1 = arith.cmpi sle, %horizon, %hmax : i64
    %a = arith.andi %s0, %s1 : i1
    %b = arith.andi %h0, %h1 : i1
    %ok = arith.andi %a, %b : i1
    scf.if %ok {
      layout.store %slack, %ts, @txs::@slack : i64, !llvm.ptr
      layout.store %horizon, %ts, @txs::@horizon : i64, !llvm.ptr
    }
    %r = arith.select %ok, %c0, %einval : i64
    return %r : i64
  }

  func.func @txs_enqueue(%ts: !llvm.ptr, %p: !llvm.ptr, %c: i64, %flow: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %nc = layout.constant @TXS_CLASSES
    %einval = arith.constant -22 : i64
    %enobufs = arith.constant -105 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cok = arith.cmpi ult, %c, %nc : i64
    %r = scf.if %cok -> (i64) {
      %len = layout.load %p, @pkt::@len : !llvm.ptr -> i64
      %t0 = layout.load %p, @pkt::@tstamp : !llvm.ptr -> i64
      %t = arith.maxsi %t0, %now : i64
      %hz = layout.load %ts, @txs::@horizon : !llvm.ptr -> i64
      %hlim = arith.addi %now, %hz : i64
      %far = arith.cmpi sgt, %t, %hlim : i64
      %limit = layout.load %ts, @txs::@limit : !llvm.ptr -> i64
      %long = arith.cmpi sgt, %len, %limit : i64
      %r1 = scf.if %far -> (i64) {
        func.call @stat_inc(%ts, %c4) : (!llvm.ptr, i64) -> ()
        scf.yield %enobufs : i64
      } else {
        %r2 = scf.if %long -> (i64) {
          func.call @stat_inc(%ts, %c3) : (!llvm.ptr, i64) -> ()
          scf.yield %enobufs : i64
        } else {
          layout.store %t, %p, @pkt::@tstamp : i64, !llvm.ptr
          layout.store %null, %p, @pkt::@next : !llvm.ptr, !llvm.ptr
          %pert = layout.load %ts, @txs::@perturb : !llvm.ptr -> i64
          %x = arith.xori %flow, %pert : i64
          %h = func.call @mix64(%x) : (i64) -> i64
          %cf = layout.constant @TXS_CLASS_FLOWS
          %b = arith.remui %h, %cf : i64
          %base = arith.muli %c, %cf : i64
          %g = arith.addi %base, %b : i64
          %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
          %tail = layout.load %f, @txs_flow::@tail : !llvm.ptr -> !llvm.ptr
          %empty = llvm.icmp "eq" %tail, %null : !llvm.ptr
          scf.if %empty {
            layout.store %p, %f, @txs_flow::@head : !llvm.ptr, !llvm.ptr
          } else {
            layout.store %p, %tail, @pkt::@next : !llvm.ptr, !llvm.ptr
          }
          layout.store %p, %f, @txs_flow::@tail : !llvm.ptr, !llvm.ptr
          %fb = layout.load %f, @txs_flow::@bytes : !llvm.ptr -> i64
          %fb1 = arith.addi %fb, %len : i64
          layout.store %fb1, %f, @txs_flow::@bytes : i64, !llvm.ptr
          %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
          %cb = layout.load %cl, @txs_class::@bytes : !llvm.ptr -> i64
          %cb1 = arith.addi %cb, %len : i64
          layout.store %cb1, %cl, @txs_class::@bytes : i64, !llvm.ptr
          %tb = layout.load %ts, @txs::@backlog : !llvm.ptr -> i64
          %tb1 = arith.addi %tb, %len : i64
          layout.store %tb1, %ts, @txs::@backlog : i64, !llvm.ptr
          func.call @stat_inc(%ts, %c0) : (!llvm.ptr, i64) -> ()
          // An idle flow joins a list or the heap; a listed one (possibly
          // left empty in its list) makes sure its class is active.
          %l = layout.load %f, @txs_flow::@list : !llvm.ptr -> i64
          %idle = arith.cmpi eq, %l, %c0 : i64
          scf.if %idle {
            func.call @flow_activate(%ts, %g, %now) : (!llvm.ptr, i64, i64) -> ()
          } else {
            %listed = arith.cmpi ne, %l, %c3 : i64
            scf.if %listed {
              func.call @cls_activate(%ts, %c) : (!llvm.ptr, i64) -> ()
            }
          }
          func.call @overflow(%ts) : (!llvm.ptr) -> ()
          scf.yield %c0 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  func.func @txs_dequeue(%ts: !llvm.ptr, %now: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    func.call @release(%ts, %now) : (!llvm.ptr, i64) -> ()
    %res:3 = scf.while (%sk = %c0, %out = %null, %go = %true) : (i64, !llvm.ptr, i1) -> (i64, !llvm.ptr, i1) {
      scf.condition(%go) %sk, %out, %go : i64, !llvm.ptr, i1
    } do {
    ^bb0(%bsk: i64, %bout: !llvm.ptr, %bgo: i1):
      %st:3 = func.call @step(%ts, %now, %bsk) : (!llvm.ptr, i64, i64) -> (i64, !llvm.ptr, i1)
      scf.yield %st#0, %st#1, %st#2 : i64, !llvm.ptr, i1
    }
    return %res#1 : !llvm.ptr
  }

  // Earliest eligible time of the listed flows of list l in class cl
  // (-1 none): a head is due at max(its departure - slack, now) and, in a
  // shaped class, once the bucket covers it.
  func.func private @list_next(%ts: !llvm.ptr, %cl: !llvm.ptr, %l: !llvm.ptr, %now: i64, %best0: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %slack = layout.load %ts, @txs::@slack : !llvm.ptr -> i64
    %first = layout.load %l, @txs_list::@head : !llvm.ptr -> i64
    %res:2 = scf.while (%g = %first, %best = %best0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi sge, %g, %c0 : i64
      scf.condition(%more) %g, %best : i64, i64
    } do {
    ^bb0(%g: i64, %best: i64):
      %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
      %head = layout.load %f, @txs_flow::@head : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %head, %null : !llvm.ptr
      %nb = scf.if %has -> (i64) {
        %t = layout.load %head, @pkt::@tstamp : !llvm.ptr -> i64
        %len = layout.load %head, @pkt::@len : !llvm.ptr -> i64
        %td = arith.subi %t, %slack : i64
        %e0 = arith.maxsi %td, %now : i64
        %e = func.call @token_time(%cl, %len, %e0) : (!llvm.ptr, i64, i64) -> i64
        %unset = arith.cmpi slt, %best, %c0 : i64
        %lower = arith.minsi %best, %e : i64
        %v = arith.select %unset, %e, %lower : i64
        scf.yield %v : i64
      } else {
        scf.yield %best : i64
      }
      %next = layout.load %f, @txs_flow::@next : !llvm.ptr -> i64
      scf.yield %next, %nb : i64, i64
    }
    return %res#1 : i64
  }

  func.func @txs_next_ns(%ts: !llvm.ptr, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %bl = layout.load %ts, @txs::@backlog : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %bl, %c0 : i64
    %r = scf.if %empty -> (i64) {
      scf.yield %m1 : i64
    } else {
      %slack = layout.load %ts, @txs::@slack : !llvm.ptr -> i64
      %n = layout.load %ts, @txs::@nthr : !llvm.ptr -> i64
      %thr = arith.cmpi sgt, %n, %c0 : i64
      %b0 = scf.if %thr -> (i64) {
        %k = func.call @hp_key(%ts, %c0) : (!llvm.ptr, i64) -> i64
        %ks = arith.subi %k, %slack : i64
        scf.yield %ks : i64
      } else {
        scf.yield %m1 : i64
      }
      %first = layout.load %ts, @txs::@act_head : !llvm.ptr -> i64
      %res:2 = scf.while (%c = %first, %best = %b0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi sge, %c, %c0 : i64
        scf.condition(%more) %c, %best : i64, i64
      } do {
      ^bb0(%c: i64, %best: i64):
        %cl = func.call @cls(%ts, %c) : (!llvm.ptr, i64) -> !llvm.ptr
        %nl = layout.addr %cl, @txs_class::@newf : !llvm.ptr
        %ol = layout.addr %cl, @txs_class::@oldf : !llvm.ptr
        %b1 = func.call @list_next(%ts, %cl, %nl, %now, %best) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %b2 = func.call @list_next(%ts, %cl, %ol, %now, %b1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
        %next = layout.load %cl, @txs_class::@next : !llvm.ptr -> i64
        scf.yield %next, %b2 : i64, i64
      }
      %due = arith.cmpi sle, %res#1, %now : i64
      %v = arith.select %due, %c0, %res#1 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @txs_backlog(%ts: !llvm.ptr) -> i64 {
    %v = layout.load %ts, @txs::@backlog : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @txs_stat(%ts: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c5 = arith.constant 5 : i64
    %ok = arith.cmpi ult, %k, %c5 : i64
    %r = scf.if %ok -> (i64) {
      %v = layout.load %ts, @txs::@stats[%k] : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @txs_codel(%ts: !llvm.ptr, %c: i64, %count: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nc = layout.constant @TXS_CLASSES
    %einval = arith.constant -22 : i64
    %ok = arith.cmpi ult, %c, %nc : i64
    %r = scf.if %ok -> (i64) {
      %cf = layout.constant @TXS_CLASS_FLOWS
      %base = arith.muli %c, %cf : i64
      %end = arith.addi %base, %cf : i64
      %acc:2 = scf.for %g = %base to %end step %c1 iter_args(%nd = %c0, %sum = %c0) -> (i64, i64) : i64 {
        %f = func.call @flw(%ts, %g) : (!llvm.ptr, i64) -> !llvm.ptr
        %cd = layout.addr %f, @txs_flow::@codel : !llvm.ptr
        %d = llvm.call @codel_dropping(%cd) : (!llvm.ptr) -> i1
        %n = llvm.call @codel_count(%cd) : (!llvm.ptr) -> i64
        %di = arith.extui %d : i1 to i64
        %nd1 = arith.addi %nd, %di : i64
        %nn = arith.select %d, %n, %c0 : i64
        %s1 = arith.addi %sum, %nn : i64
        scf.yield %nd1, %s1 : i64, i64
      }
      llvm.store %acc#1, %count : i64, !llvm.ptr
      scf.yield %acc#0 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
