// System event bus (core/evbus.mlir).  Other producers may post at any
// time (devices, the network, the volume), so each test posts its own
// kinds (1000 and up) and skips events of other kinds; a skipped event's
// sequence number still counts in the order checks.
//
// test_evbus_basic: two subscribers each read three posted events, in
// order, with every field and the text intact and nothing lost; a further
// read with timeout 0 is -ETIMEDOUT; invalid arguments are -EINVAL.
// test_evbus_producers: four tasks on four CPUs post 50 events each at
// once to two subscribers: every subscriber gets all 200, each producer's
// in its posting order, sequence numbers strictly increasing, none lost.
// test_evbus_overflow: 266 posts to a subscriber that does not read: its
// next read reports at least 10 lost and returns the oldest event still
// in the ring (the 256th before the last post), then the rest in order
// without further losses, ending with the last post.
// test_evbus_irq: an exact timer's callback (interrupt context) posts an
// event 2 ms after a subscriber blocked waiting for it with a 1 s
// timeout: the subscriber wakes with that event, after the callback ran.
// test_evbus_timeout: a read with a 5 ms timeout and nothing posted
// returns -ETIMEDOUT after at least 5 ms.
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @evbus_post(i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @timer_init(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func @timer_add(!llvm.ptr, i64) -> i1
  llvm.func @timer_cancel(!llvm.ptr) -> i1
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @hello("hello, \E4\B8\96\E7\95\8C")
  llvm.mlir.global internal @irq_posted(0 : i64) {alignment = 8 : i64} : i64

  // The next event of kind >= 1000 (others are skipped): (result of the
  // last evbus_next, lost counted since `prev`'s event).  timeout per read.
  func.func private @next_mine(%sub: !llvm.ptr, %ev: !llvm.ptr, %timeout: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1000 = arith.constant 1000 : i64
    %m2 = arith.constant -2 : i64
    %res:2 = scf.while (%r = %m2, %lost = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi eq, %r, %m2 : i64
      scf.condition(%more) %r, %lost : i64, i64
    } do {
    ^bb0(%r0: i64, %l0: i64):
      %n = llvm.call @evbus_next(%sub, %ev, %timeout) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sge, %n, %c0 : i64
      %l1 = arith.select %got, %n, %c0 : i64
      %l2 = arith.addi %l0, %l1 : i64
      %k = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
      %mine = arith.cmpi sge, %k, %c1000 : i64
      %done0 = arith.andi %got, %mine : i1
      %fail = arith.cmpi slt, %n, %c0 : i64
      %done = arith.ori %done0, %fail : i1
      %r1 = arith.select %done, %n, %m2 : i64
      scf.yield %r1, %l2 : i64, i64
    }
    return %res#0, %res#1 : i64, i64
  }

  func.func @test_evbus_basic() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c13 = arith.constant 13 : i64
    %k0 = arith.constant 1000 : i64
    %m7 = arith.constant -7 : i64
    %einval = arith.constant -22 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %txt = llvm.mlir.addressof @hello : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %s1 = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %s2 = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %h1 = llvm.icmp "ne" %s1, %null : !llvm.ptr
    %h2 = llvm.icmp "ne" %s2, %null : !llvm.ptr
    %both = arith.andi %h1, %h2 : i1
    %a0 = func.call @t_expect(%c0, %both, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %both -> (i64) {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      // Three posts: kinds 1000..1002, a = i, b = -7 i, text = the first
      // 4 i + 1 bytes of "hello, 世界" (13 bytes).
      %seqs = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
      %a1 = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %a0) -> (i64) : i64 {
        %k = arith.addi %k0, %i : i64
        %b = arith.muli %i, %m7 : i64
        %l0 = arith.muli %i, %c6 : i64
        %l = arith.addi %l0, %c1 : i64
        %s = llvm.call @evbus_post(%k, %i, %b, %txt, %l) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        %sp = llvm.getelementptr %seqs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %s, %sp : i64, !llvm.ptr
        %pos = arith.cmpi sgt, %s, %c0 : i64
        %x = func.call @t_expect(%acc, %pos, %c2) : (i64, i1, i64) -> i64
        scf.yield %x : i64
      }
      %subs = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
      %sp1 = llvm.getelementptr %subs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %s1, %subs : !llvm.ptr, !llvm.ptr
      llvm.store %s2, %sp1 : !llvm.ptr, !llvm.ptr
      %a2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%accj = %a1) -> (i64) : i64 {
        %pj = llvm.getelementptr %subs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %sub = llvm.load %pj : !llvm.ptr -> !llvm.ptr
        %ai = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %accj) -> (i64) : i64 {
          %n:2 = func.call @next_mine(%sub, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %ok0 = arith.cmpi eq, %n#0, %c0 : i64
          %x0 = func.call @t_expect(%acc, %ok0, %c3) : (i64, i1, i64) -> i64
          %sp = llvm.getelementptr %seqs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %want = llvm.load %sp : !llvm.ptr -> i64
          %seq = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
          %kind = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
          %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
          %b = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
          %tl = layout.load %ev, @evbus_event::@tlen : !llvm.ptr -> i64
          %tm = layout.load %ev, @evbus_event::@time : !llvm.ptr -> i64
          %k = arith.addi %k0, %i : i64
          %wb = arith.muli %i, %m7 : i64
          %wl0 = arith.muli %i, %c6 : i64
          %wl = arith.addi %wl0, %c1 : i64
          %e1 = arith.cmpi eq, %seq, %want : i64
          %e2 = arith.cmpi eq, %kind, %k : i64
          %e3 = arith.cmpi eq, %a, %i : i64
          %e4 = arith.cmpi eq, %b, %wb : i64
          %e5 = arith.cmpi eq, %tl, %wl : i64
          %e6 = arith.cmpi sge, %tm, %t0 : i64
          %tp = layout.addr %ev, @evbus_event::@text : !llvm.ptr
          %cmp = llvm.call @memcmp(%tp, %txt, %wl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %z32 = arith.constant 0 : i32
          %e7 = arith.cmpi eq, %cmp, %z32 : i32
          %nolost = arith.cmpi eq, %n#1, %c0 : i64
          %x1 = func.call @t_expect(%x0, %e1, %c4) : (i64, i1, i64) -> i64
          %x2 = func.call @t_expect(%x1, %e2, %c5) : (i64, i1, i64) -> i64
          %f3 = arith.andi %e3, %e4 : i1
          %x3 = func.call @t_expect(%x2, %f3, %c6) : (i64, i1, i64) -> i64
          %f5 = arith.andi %e5, %e7 : i1
          %x4 = func.call @t_expect(%x3, %f5, %c7) : (i64, i1, i64) -> i64
          %f6 = arith.andi %e6, %nolost : i1
          %x5 = func.call @t_expect(%x4, %f6, %c8) : (i64, i1, i64) -> i64
          scf.yield %x5 : i64
        }
        scf.yield %ai : i64
      }
      %n3:2 = func.call @next_mine(%s1, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %empty = arith.cmpi eq, %n3#0, %etimedout : i64
      %c9 = arith.constant 9 : i64
      %a3 = func.call @t_expect(%a2, %empty, %c9) : (i64, i1, i64) -> i64
      // Invalid arguments.
      %big = arith.constant 137 : i64
      %e8 = llvm.call @evbus_post(%k0, %c0, %c0, %txt, %big) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %e9 = llvm.call @evbus_post(%k0, %c0, %c0, %null, %c1) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %e10 = llvm.call @evbus_next(%null, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %e11 = llvm.call @evbus_next(%s1, %null, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %i8 = arith.cmpi eq, %e8, %einval : i64
      %i9 = arith.cmpi eq, %e9, %einval : i64
      %i10 = arith.cmpi eq, %e10, %einval : i64
      %i11 = arith.cmpi eq, %e11, %einval : i64
      %j0 = arith.andi %i8, %i9 : i1
      %j1 = arith.andi %i10, %i11 : i1
      %j = arith.andi %j0, %j1 : i1
      %c10 = arith.constant 10 : i64
      %a4 = func.call @t_expect(%a3, %j, %c10) : (i64, i1, i64) -> i64
      scf.yield %a4 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%s1) : (!llvm.ptr) -> ()
    llvm.call @evbus_unsubscribe(%s2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Producer task: 50 events of kind 1100, a = its index, b = 0..49.
  func.func private @producer(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c50 = arith.constant 50 : i64
    %k = arith.constant 1100 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %me = llvm.ptrtoint %arg : !llvm.ptr to i64
    %bad = scf.for %i = %c0 to %c50 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %s = llvm.call @evbus_post(%k, %me, %i, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
      %neg = arith.cmpi slt, %s, %c0 : i64
      %inc = arith.extui %neg : i1 to i64
      %a = arith.addi %acc, %inc : i64
      scf.yield %a : i64
    }
    return %bad : i64
  }

  func.func @test_evbus_producers() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c50 = arith.constant 50 : i64
    %c200 = arith.constant 200 : i64
    %sec = arith.constant 1000000000 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %ncpu = llvm.load %cg : !llvm.ptr -> i64
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %s1 = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %s2 = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %h1 = llvm.icmp "ne" %s1, %null : !llvm.ptr
    %h2 = llvm.icmp "ne" %s2, %null : !llvm.ptr
    %both = arith.andi %h1, %h2 : i1
    %a0 = func.call @t_expect(%c0, %both, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %both -> (i64) {
      %hs = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
      scf.for %p = %c0 to %c4 step %c1 : i64 {
        %cpu = arith.remui %p, %ncpu : i64
        %arg = llvm.inttoptr %p : i64 to !llvm.ptr
        %t = work.spawn @producer(%arg) interactive on %cpu
        %hp = llvm.getelementptr %hs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %t, %hp : !llvm.ptr, !llvm.ptr
      }
      %fails = scf.for %p = %c0 to %c4 step %c1 iter_args(%f = %c0) -> (i64) : i64 {
        %hp = llvm.getelementptr %hs[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %t = llvm.load %hp : !llvm.ptr -> !llvm.ptr
        %v = work.join %t
        %f1 = arith.addi %f, %v : i64
        scf.yield %f1 : i64
      }
      %nofail = arith.cmpi eq, %fails, %c0 : i64
      %a1 = func.call @t_expect(%a0, %nofail, %c2) : (i64, i1, i64) -> i64
      %subs = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
      %sp1 = llvm.getelementptr %subs[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
      llvm.store %s1, %subs : !llvm.ptr, !llvm.ptr
      llvm.store %s2, %sp1 : !llvm.ptr, !llvm.ptr
      %nextb = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %a2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%accj = %a1) -> (i64) : i64 {
        %pj = llvm.getelementptr %subs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %sub = llvm.load %pj : !llvm.ptr -> !llvm.ptr
        scf.for %p = %c0 to %c4 step %c1 : i64 {
          %q = llvm.getelementptr %nextb[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %c0, %q : i64, !llvm.ptr
        }
        %res:2 = scf.for %i = %c0 to %c200 step %c1 iter_args(%acc = %accj, %last = %c0) -> (i64, i64) : i64 {
          %n:2 = func.call @next_mine(%sub, %ev, %sec) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
          %got = arith.cmpi eq, %n#0, %c0 : i64
          %nolost = arith.cmpi eq, %n#1, %c0 : i64
          %ok0 = arith.andi %got, %nolost : i1
          %x0 = func.call @t_expect(%acc, %ok0, %c3) : (i64, i1, i64) -> i64
          %seq = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
          %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
          %b = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
          %up = arith.cmpi sgt, %seq, %last : i64
          %x1 = func.call @t_expect(%x0, %up, %c4) : (i64, i1, i64) -> i64
          %inr = arith.cmpi ult, %a, %c4 : i64
          %ai = arith.select %inr, %a, %c0 : i64
          %q = llvm.getelementptr %nextb[%ai] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %want = llvm.load %q : !llvm.ptr -> i64
          %inorder = arith.cmpi eq, %b, %want : i64
          %okp = arith.andi %inr, %inorder : i1
          %x2 = func.call @t_expect(%x1, %okp, %c5) : (i64, i1, i64) -> i64
          %w1 = arith.addi %want, %c1 : i64
          llvm.store %w1, %q : i64, !llvm.ptr
          scf.yield %x2, %seq : i64, i64
        }
        // Every producer's 50 seen.
        %all = scf.for %p = %c0 to %c4 step %c1 iter_args(%ok = %res#0) -> (i64) : i64 {
          %q = llvm.getelementptr %nextb[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %v = llvm.load %q : !llvm.ptr -> i64
          %full = arith.cmpi eq, %v, %c50 : i64
          %x = func.call @t_expect(%ok, %full, %c6) : (i64, i1, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %all : i64
      }
      scf.yield %a2 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%s1) : (!llvm.ptr) -> ()
    llvm.call @evbus_unsubscribe(%s2) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_evbus_overflow() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c266 = arith.constant 266 : i64
    %k = arith.constant 1200 : i64
    %ring = layout.constant @EVBUS_RING
    %ring1 = arith.subi %ring, %c1 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %sub, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %lastseq = scf.for %i = %c0 to %c266 step %c1 iter_args(%l = %c0) -> (i64) : i64 {
        %s = llvm.call @evbus_post(%k, %i, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      %n = llvm.call @evbus_next(%sub, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %lost = arith.cmpi sge, %n, %c10 : i64
      %a1 = func.call @t_expect(%a0, %lost, %c2) : (i64, i1, i64) -> i64
      // The oldest event still in the ring: the 256th before the last
      // post (more recent only if someone else posted since).
      %seq = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
      %oldest = arith.subi %lastseq, %ring1 : i64
      %old = arith.cmpi sge, %seq, %oldest : i64
      %a2 = func.call @t_expect(%a1, %old, %c3) : (i64, i1, i64) -> i64
      // The rest: no losses, ending with the last post.
      %end:2 = scf.while (%acc = %a2, %prev = %seq) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi slt, %prev, %lastseq : i64
        %clean = arith.cmpi eq, %acc, %c0 : i64
        %go = arith.andi %more, %clean : i1
        scf.condition(%go) %acc, %prev : i64, i64
      } do {
      ^bb0(%acc: i64, %prev: i64):
        %m = llvm.call @evbus_next(%sub, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %m, %c0 : i64
        %s = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
        %p1 = arith.addi %prev, %c1 : i64
        %next = arith.cmpi eq, %s, %p1 : i64
        %both = arith.andi %ok, %next : i1
        %x = func.call @t_expect(%acc, %both, %c4) : (i64, i1, i64) -> i64
        scf.yield %x, %s : i64, i64
      }
      scf.yield %end#0 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Timer callback (interrupt context): posts kind 1300 with a = 77.
  func.func private @irq_post(%unused: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = arith.constant 1300 : i64
    %a = arith.constant 77 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = llvm.call @evbus_post(%k, %a, %c0, %null, %c0) : (i64, i64, i64, !llvm.ptr, i64) -> i64
    %g = llvm.mlir.addressof @irq_posted : !llvm.ptr
    llvm.store %s, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }

  func.func @test_evbus_irq() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %ms2 = arith.constant 2000000 : i64
    %sec = arith.constant 1000000000 : i64
    %k = arith.constant 1300 : i64
    %a77 = arith.constant 77 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @irq_posted : !llvm.ptr
    llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %sub, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %tsz = layout.size @timer
      %tm = llvm.alloca %tsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %fp = work.fn_addr @irq_post
      llvm.call @timer_init(%tm, %fp, %null) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %d = arith.addi %t0, %ms2 : i64
      %armed = llvm.call @timer_add(%tm, %d) : (!llvm.ptr, i64) -> i1
      %a1 = func.call @t_expect(%a0, %armed, %c2) : (i64, i1, i64) -> i64
      %n:2 = func.call @next_mine(%sub, %ev, %sec) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %x = llvm.call @timer_cancel(%tm) : (!llvm.ptr) -> i1
      %got = arith.cmpi eq, %n#0, %c0 : i64
      %kind = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
      %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
      %seq = layout.load %ev, @evbus_event::@seq : !llvm.ptr -> i64
      %e1 = arith.cmpi eq, %kind, %k : i64
      %e2 = arith.cmpi eq, %a, %a77 : i64
      %f = arith.andi %got, %e1 : i1
      %f2 = arith.andi %f, %e2 : i1
      %a2 = func.call @t_expect(%a1, %f2, %c3) : (i64, i1, i64) -> i64
      %posted = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %same = arith.cmpi eq, %posted, %seq : i64
      %a3 = func.call @t_expect(%a2, %same, %c4) : (i64, i1, i64) -> i64
      %tm1 = layout.load %ev, @evbus_event::@time : !llvm.ptr -> i64
      %late = arith.cmpi sge, %tm1, %d : i64
      %a4 = func.call @t_expect(%a3, %late, %c5) : (i64, i1, i64) -> i64
      scf.yield %a4 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_evbus_timeout() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ms5 = arith.constant 5000000 : i64
    %etimedout = arith.constant -110 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %sub, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %n:2 = func.call @next_mine(%sub, %ev, %ms5) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %to = arith.cmpi eq, %n#0, %etimedout : i64
      %a1 = func.call @t_expect(%a0, %to, %c2) : (i64, i1, i64) -> i64
      %dt = arith.subi %t1, %t0 : i64
      %waited = arith.cmpi sge, %dt, %ms5 : i64
      %a2 = func.call @t_expect(%a1, %waited, %c3) : (i64, i1, i64) -> i64
      scf.yield %a2 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
