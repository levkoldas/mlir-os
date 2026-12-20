// Magazines and depot (Bonwick and Adams, "Magazines and Vmem: Extending
// the Slab Allocator to Many CPUs and Arbitrary Resources", USENIX ATC
// 2001, sec. 3): a per-CPU cache of 8-byte "rounds" (objects, IOVA ranges)
// in front of a backing allocator.  Each CPU holds a loaded and a previous
// magazine of `rounds` slots (@mag_pair); the depot keeps full and empty
// magazines.  Allocation pops the loaded magazine, else swaps in a
// non-empty previous one, else exchanges the empty loaded magazine for a
// full one from the depot, else refills from the backing layer.  Free
// pushes symmetrically and hands a full previous magazine to the depot.
// With M rounds per magazine at most one depot exchange (one lock
// acquisition) happens per M operations, so the common path is O(1) and
// lock-free; refill and spill cost O(rounds moved).
//
// The backing layer is a set of callbacks stored in the @mag_depot
// (guest/layout/magazine.mlir) with two context words (ctx, arg):
//   refill(ctx, arg, out, n) -> got   up to n rounds into out[]
//   spill(ctx, arg, rounds, n)        return n rounds
//   mnew(ctx, arg) -> magazine | null memory of mag_bytes(rounds) bytes
//   mfree(ctx, arg, magazine)
// The depot is bounded by max_full full magazines (0: unbounded); a full
// magazine beyond it is spilled and reused.  Without a refill (refill_n 0)
// mag_get just misses and the caller allocates from the backing layer.
// When no magazine memory can be had, single rounds go straight through
// refill and spill.
//
// Callers keep interrupts disabled and own the @mag_pair exclusively
// (their CPU's pair, or its lock held); the depot has its own spinlock,
// never held across a callback.
//
//   mag_bytes(rounds) -> bytes
//   mag_depot_init(d, rounds, max_full, refill_n, ctx, arg, refill, spill,
//                  mnew, mfree)
//   mag_get(d, pair, out) -> i1      a round to *out, false on a miss
//   mag_put(d, pair, round)
//   mag_pair_drain(d, pair) -> n     spill and free both magazines
//   mag_depot_drain(d) -> n          spill and free every depot magazine
module {
  llvm.func @spin_lock(!llvm.ptr)
  llvm.func @spin_unlock(!llvm.ptr)

  func.func @mag_bytes(%rounds: i64) -> i64 {
    %h = layout.size @magazine
    %c8 = arith.constant 8 : i64
    %r = arith.muli %rounds, %c8 : i64
    %b = arith.addi %h, %r : i64
    return %b : i64
  }

  func.func @mag_depot_init(%d: !llvm.ptr, %rounds: i64, %max_full: i64, %refill_n: i64, %ctx: !llvm.ptr, %arg: i64, %refill: !llvm.ptr, %spill: !llvm.ptr, %mnew: !llvm.ptr, %mfree: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %c0w = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    layout.store %c0, %d, @mag_depot::@lock : i32, !llvm.ptr
    layout.store %rounds, %d, @mag_depot::@rounds : i64, !llvm.ptr
    layout.store %z, %d, @mag_depot::@full : !llvm.ptr, !llvm.ptr
    layout.store %z, %d, @mag_depot::@empty : !llvm.ptr, !llvm.ptr
    layout.store %c0w, %d, @mag_depot::@nfull : i64, !llvm.ptr
    layout.store %max_full, %d, @mag_depot::@max_full : i64, !llvm.ptr
    %rn = arith.minui %refill_n, %rounds : i64
    layout.store %rn, %d, @mag_depot::@refill_n : i64, !llvm.ptr
    layout.store %ctx, %d, @mag_depot::@ctx : !llvm.ptr, !llvm.ptr
    layout.store %arg, %d, @mag_depot::@arg : i64, !llvm.ptr
    layout.store %refill, %d, @mag_depot::@refill : !llvm.ptr, !llvm.ptr
    layout.store %spill, %d, @mag_depot::@spill : !llvm.ptr, !llvm.ptr
    layout.store %mnew, %d, @mag_depot::@mnew : !llvm.ptr, !llvm.ptr
    layout.store %mfree, %d, @mag_depot::@mfree : !llvm.ptr, !llvm.ptr
    return
  }

  //===-- magazines -------------------------------------------------------===//

  func.func private @slots(%m: !llvm.ptr) -> !llvm.ptr {
    %h = layout.size @magazine
    %p = llvm.getelementptr %m[%h] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Rounds in m; 0 for no magazine.
  func.func private @count(%m: !llvm.ptr) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %c0 = arith.constant 0 : i64
    %none = llvm.icmp "eq" %m, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %n = layout.load %m, @magazine::@count : !llvm.ptr -> i64
      scf.yield %n : i64
    }
    return %r : i64
  }
  func.func private @pop(%m: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %n = layout.load %m, @magazine::@count : !llvm.ptr -> i64
    %n1 = arith.subi %n, %c1 : i64
    layout.store %n1, %m, @magazine::@count : i64, !llvm.ptr
    %s = func.call @slots(%m) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %s[%n1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @push(%m: !llvm.ptr, %v: i64) {
    %c1 = arith.constant 1 : i64
    %n = layout.load %m, @magazine::@count : !llvm.ptr -> i64
    %s = func.call @slots(%m) : (!llvm.ptr) -> !llvm.ptr
    %p = llvm.getelementptr %s[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %p : i64, !llvm.ptr
    %n1 = arith.addi %n, %c1 : i64
    layout.store %n1, %m, @magazine::@count : i64, !llvm.ptr
    return
  }

  //===-- backing layer -----------------------------------------------------===//

  func.func private @refill(%d: !llvm.ptr, %out: !llvm.ptr, %n: i64) -> i64 {
    %ctx = layout.load %d, @mag_depot::@ctx : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %d, @mag_depot::@arg : !llvm.ptr -> i64
    %fn = layout.load %d, @mag_depot::@refill : !llvm.ptr -> !llvm.ptr
    %got = llvm.call %fn(%ctx, %arg, %out, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    return %got : i64
  }
  func.func private @spill(%d: !llvm.ptr, %items: !llvm.ptr, %n: i64) {
    %ctx = layout.load %d, @mag_depot::@ctx : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %d, @mag_depot::@arg : !llvm.ptr -> i64
    %fn = layout.load %d, @mag_depot::@spill : !llvm.ptr -> !llvm.ptr
    llvm.call %fn(%ctx, %arg, %items, %n) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    return
  }
  // Returns every round of m to the backing layer; m stays, empty.
  func.func private @spill_mag(%d: !llvm.ptr, %m: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = func.call @count(%m) : (!llvm.ptr) -> i64
    %has = arith.cmpi ne, %n, %c0 : i64
    scf.if %has {
      %s = func.call @slots(%m) : (!llvm.ptr) -> !llvm.ptr
      func.call @spill(%d, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      layout.store %c0, %m, @magazine::@count : i64, !llvm.ptr
    }
    return %n : i64
  }
  func.func private @mfree(%d: !llvm.ptr, %m: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %has {
      %ctx = layout.load %d, @mag_depot::@ctx : !llvm.ptr -> !llvm.ptr
      %arg = layout.load %d, @mag_depot::@arg : !llvm.ptr -> i64
      %fn = layout.load %d, @mag_depot::@mfree : !llvm.ptr -> !llvm.ptr
      llvm.call %fn(%ctx, %arg, %m) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr) -> ()
    }
    return
  }

  //===-- depot ---------------------------------------------------------------===//

  func.func private @depot_pop_empty(%d: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %m = layout.load %d, @mag_depot::@empty : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %have {
      %next = layout.load %m, @magazine::@next : !llvm.ptr -> !llvm.ptr
      layout.store %next, %d, @mag_depot::@empty : !llvm.ptr, !llvm.ptr
    }
    return %m : !llvm.ptr
  }

  func.func private @fresh(%d: !llvm.ptr, %empty: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %have = llvm.icmp "ne" %empty, %z : !llvm.ptr
    cf.cond_br %have, ^reuse, ^new
  ^reuse:
    return %empty : !llvm.ptr
  ^new:
    %ctx = layout.load %d, @mag_depot::@ctx : !llvm.ptr -> !llvm.ptr
    %arg = layout.load %d, @mag_depot::@arg : !llvm.ptr -> i64
    %fn = layout.load %d, @mag_depot::@mnew : !llvm.ptr -> !llvm.ptr
    %m = llvm.call %fn(%ctx, %arg) : !llvm.ptr, (!llvm.ptr, i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %m, %z : !llvm.ptr
    scf.if %got {
      %c0 = arith.constant 0 : i64
      layout.store %z, %m, @magazine::@next : !llvm.ptr, !llvm.ptr
      layout.store %c0, %m, @magazine::@count : i64, !llvm.ptr
    }
    return %m : !llvm.ptr
  }

  func.func private @mag_get_miss(%d: !llvm.ptr, %pair: !llvm.ptr, %l: !llvm.ptr, %out: !llvm.ptr) -> i1 attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %p = layout.load %pair, @mag_pair::@prev : !llvm.ptr -> !llvm.ptr
    %np = func.call @count(%p) : (!llvm.ptr) -> i64
    %hp = arith.cmpi ne, %np, %c0 : i64
    cf.cond_br %hp, ^swap, ^depot
  ^swap:
    layout.store %l, %pair, @mag_pair::@prev : !llvm.ptr, !llvm.ptr
    cf.br ^load(%p : !llvm.ptr)
  ^depot:
    %lk = layout.addr %d, @mag_depot::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %f = layout.load %d, @mag_depot::@full : !llvm.ptr -> !llvm.ptr
    %hf = llvm.icmp "ne" %f, %z : !llvm.ptr
    %hadl = llvm.icmp "ne" %l, %z : !llvm.ptr
    cf.cond_br %hf, ^exchange, ^backing
  ^exchange:
    %next = layout.load %f, @magazine::@next : !llvm.ptr -> !llvm.ptr
    layout.store %next, %d, @mag_depot::@full : !llvm.ptr, !llvm.ptr
    %nf = layout.load %d, @mag_depot::@nfull : !llvm.ptr -> i64
    %nf1 = arith.subi %nf, %c1 : i64
    layout.store %nf1, %d, @mag_depot::@nfull : i64, !llvm.ptr
    scf.if %hadl {
      %first = layout.load %d, @mag_depot::@empty : !llvm.ptr -> !llvm.ptr
      layout.store %first, %l, @magazine::@next : !llvm.ptr, !llvm.ptr
      layout.store %l, %d, @mag_depot::@empty : !llvm.ptr, !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.br ^load(%f : !llvm.ptr)
  ^backing:
    %rn = layout.load %d, @mag_depot::@refill_n : !llvm.ptr -> i64
    %canrefill = arith.cmpi ne, %rn, %c0 : i64
    %need = llvm.icmp "eq" %l, %z : !llvm.ptr
    %take = arith.andi %need, %canrefill : i1
    %empty = scf.if %take -> (!llvm.ptr) {
      %e = func.call @depot_pop_empty(%d) : (!llvm.ptr) -> !llvm.ptr
      scf.yield %e : !llvm.ptr
    } else {
      scf.yield %l : !llvm.ptr
    }
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    cf.cond_br %canrefill, ^refill, ^miss
  ^refill:
    %m = func.call @fresh(%d, %empty) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %have = llvm.icmp "ne" %m, %z : !llvm.ptr
    cf.cond_br %have, ^batch, ^single
  ^single:
    %one = func.call @refill(%d, %out, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %one, %c1 : i64
    return %ok : i1
  ^batch:
    layout.store %m, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    %s = func.call @slots(%m) : (!llvm.ptr) -> !llvm.ptr
    %got = func.call @refill(%d, %s, %rn) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    layout.store %got, %m, @magazine::@count : i64, !llvm.ptr
    %some = arith.cmpi ne, %got, %c0 : i64
    cf.cond_br %some, ^pop(%m : !llvm.ptr), ^miss
  ^miss:
    %false = arith.constant false
    return %false : i1
  ^load(%full: !llvm.ptr):
    layout.store %full, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    cf.br ^pop(%full : !llvm.ptr)
  ^pop(%loaded: !llvm.ptr):
    %v = func.call @pop(%loaded) : (!llvm.ptr) -> i64
    llvm.store %v, %out : i64, !llvm.ptr
    %true = arith.constant true
    return %true : i1
  }

  func.func @mag_get(%d: !llvm.ptr, %pair: !llvm.ptr, %out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %l = layout.load %pair, @mag_pair::@loaded : !llvm.ptr -> !llvm.ptr
    %n = func.call @count(%l) : (!llvm.ptr) -> i64
    %hit = arith.cmpi ne, %n, %c0 : i64
    cf.cond_br %hit, ^pop, ^miss
  ^pop:
    %v = func.call @pop(%l) : (!llvm.ptr) -> i64
    llvm.store %v, %out : i64, !llvm.ptr
    %true = arith.constant true
    return %true : i1
  ^miss:
    %ok = func.call @mag_get_miss(%d, %pair, %l, %out) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
    return %ok : i1
  }

  func.func private @mag_put_miss(%d: !llvm.ptr, %pair: !llvm.ptr, %l: !llvm.ptr, %v: i64) attributes {llvm.passthrough = ["noinline"]} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %p = layout.load %pair, @mag_pair::@prev : !llvm.ptr -> !llvm.ptr
    %hasp = llvm.icmp "ne" %p, %z : !llvm.ptr
    cf.cond_br %hasp, ^previous, ^depot
  ^previous:
    %np = layout.load %p, @magazine::@count : !llvm.ptr -> i64
    %empty = arith.cmpi eq, %np, %c0 : i64
    cf.cond_br %empty, ^load(%p : !llvm.ptr), ^depot
  ^depot:
    %lk = layout.addr %d, @mag_depot::@lock : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    cf.cond_br %hasp, ^offer, ^take
  ^offer:
    %nf = layout.load %d, @mag_depot::@nfull : !llvm.ptr -> i64
    %max = layout.load %d, @mag_depot::@max_full : !llvm.ptr -> i64
    %unb = arith.cmpi eq, %max, %c0 : i64
    %room0 = arith.cmpi ult, %nf, %max : i64
    %room = arith.ori %unb, %room0 : i1
    cf.cond_br %room, ^give, ^spill
  ^spill:
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %n = func.call @spill_mag(%d, %p) : (!llvm.ptr, !llvm.ptr) -> i64
    cf.br ^load(%p : !llvm.ptr)
  ^give:
    %first = layout.load %d, @mag_depot::@full : !llvm.ptr -> !llvm.ptr
    layout.store %first, %p, @magazine::@next : !llvm.ptr, !llvm.ptr
    layout.store %p, %d, @mag_depot::@full : !llvm.ptr, !llvm.ptr
    %nf1 = arith.addi %nf, %c1 : i64
    layout.store %nf1, %d, @mag_depot::@nfull : i64, !llvm.ptr
    cf.br ^take
  ^take:
    %e = func.call @depot_pop_empty(%d) : (!llvm.ptr) -> !llvm.ptr
    layout.store %l, %pair, @mag_pair::@prev : !llvm.ptr, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %m = func.call @fresh(%d, %e) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %hm = llvm.icmp "ne" %m, %z : !llvm.ptr
    cf.cond_br %hm, ^push(%m : !llvm.ptr), ^single
  ^single:
    layout.store %z, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    %one = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %v, %one : i64, !llvm.ptr
    func.call @spill(%d, %one, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  ^load(%reuse: !llvm.ptr):
    layout.store %l, %pair, @mag_pair::@prev : !llvm.ptr, !llvm.ptr
    cf.br ^push(%reuse : !llvm.ptr)
  ^push(%loaded: !llvm.ptr):
    layout.store %loaded, %pair, @mag_pair::@loaded : !llvm.ptr, !llvm.ptr
    func.call @push(%loaded, %v) : (!llvm.ptr, i64) -> ()
    return
  }

  func.func @mag_put_rounds(%d: !llvm.ptr, %pair: !llvm.ptr, %v: i64, %rounds: i64) {
    %z = llvm.mlir.zero : !llvm.ptr
    %l = layout.load %pair, @mag_pair::@loaded : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %l, %z : !llvm.ptr
    cf.cond_br %have, ^check, ^miss
  ^check:
    %n = layout.load %l, @magazine::@count : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %rounds : i64
    cf.cond_br %room, ^push, ^miss
  ^push:
    func.call @push(%l, %v) : (!llvm.ptr, i64) -> ()
    return
  ^miss:
    func.call @mag_put_miss(%d, %pair, %l, %v) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @mag_put(%d: !llvm.ptr, %pair: !llvm.ptr, %v: i64) {
    %rounds = layout.load %d, @mag_depot::@rounds : !llvm.ptr -> i64
    func.call @mag_put_rounds(%d, %pair, %v, %rounds) : (!llvm.ptr, !llvm.ptr, i64, i64) -> ()
    return
  }

  func.func @mag_pair_drain(%d: !llvm.ptr, %pair: !llvm.ptr) -> i64 {
    %z = llvm.mlir.zero : !llvm.ptr
    %lp = layout.addr %pair, @mag_pair::@loaded : !llvm.ptr
    %pp = layout.addr %pair, @mag_pair::@prev : !llvm.ptr
    %l = llvm.load %lp : !llvm.ptr -> !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    llvm.store %z, %lp : !llvm.ptr, !llvm.ptr
    llvm.store %z, %pp : !llvm.ptr, !llvm.ptr
    %a = func.call @spill_mag(%d, %l) : (!llvm.ptr, !llvm.ptr) -> i64
    %b = func.call @spill_mag(%d, %p) : (!llvm.ptr, !llvm.ptr) -> i64
    func.call @mfree(%d, %l) : (!llvm.ptr, !llvm.ptr) -> ()
    func.call @mfree(%d, %p) : (!llvm.ptr, !llvm.ptr) -> ()
    %n = arith.addi %a, %b : i64
    return %n : i64
  }

  func.func @mag_depot_drain(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %lk = layout.addr %d, @mag_depot::@lock : !llvm.ptr
    %fh = layout.addr %d, @mag_depot::@full : !llvm.ptr
    %eh = layout.addr %d, @mag_depot::@empty : !llvm.ptr
    llvm.call @spin_lock(%lk) : (!llvm.ptr) -> ()
    %full = llvm.load %fh : !llvm.ptr -> !llvm.ptr
    %empty = llvm.load %eh : !llvm.ptr -> !llvm.ptr
    llvm.store %z, %fh : !llvm.ptr, !llvm.ptr
    llvm.store %z, %eh : !llvm.ptr, !llvm.ptr
    layout.store %c0, %d, @mag_depot::@nfull : i64, !llvm.ptr
    llvm.call @spin_unlock(%lk) : (!llvm.ptr) -> ()
    %r:2 = scf.while (%m = %full, %acc = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %more = llvm.icmp "ne" %m, %z : !llvm.ptr
      scf.condition(%more) %m, %acc : !llvm.ptr, i64
    } do {
    ^bb0(%m: !llvm.ptr, %acc: i64):
      %next = layout.load %m, @magazine::@next : !llvm.ptr -> !llvm.ptr
      %n = func.call @spill_mag(%d, %m) : (!llvm.ptr, !llvm.ptr) -> i64
      func.call @mfree(%d, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = arith.addi %acc, %n : i64
      scf.yield %next, %a : !llvm.ptr, i64
    }
    %e = scf.while (%m = %empty) : (!llvm.ptr) -> !llvm.ptr {
      %more = llvm.icmp "ne" %m, %z : !llvm.ptr
      scf.condition(%more) %m : !llvm.ptr
    } do {
    ^bb0(%m: !llvm.ptr):
      %next = layout.load %m, @magazine::@next : !llvm.ptr -> !llvm.ptr
      func.call @mfree(%d, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %next : !llvm.ptr
    }
    return %r#1 : i64
  }
}
