// Parallel tracing collection tests on the scratch disk "r0store" (case
// store; without it the tests skip).
//
// test_store_gc_par: a random managed graph of 2048 objects on 4 shards:
//   16 objects reached from 4 ROOT collections, 1520 more each hung below
//   a random earlier one (a random tree) plus one random edge each (cycles,
//   back edges), and 512 objects in islands of 16 (a ring, a random inner
//   edge and an edge into the reachable part each) that nothing reachable
//   points to; every object is a member of a TRACED collection.  A serial
//   breadth-first search over the edge list is the reference mark.  Four
//   mutator tasks run through the collection: each repeatedly moves a
//   reachable object's tree edge to a new random parent (the new edge is
//   written through the barrier first, then the old one deleted, the
//   pattern that hides an object from a marker behind the barrier) and now
//   and then creates an object, links it from a reachable one and makes it
//   managed.  The cycle deletes exactly the islands (its count, every
//   island object gone with its own collection), keeps every reachable and
//   every new object and every moved edge, and marks between the reference
//   count and that plus the new objects.  Two more cycles without mutators,
//   one forced serial (no splitting) and one parallel, delete nothing and
//   mark exactly the reference count plus the new objects.
// test_store_gc_par_bench: unmanaged random graphs (a random tree plus one
//   random edge per object, 4 shards) of 128, 512, 2048 and 8192 objects
//   behind one ROOT collection each; prints the median cycle time of 5
//   rounds marked serially and with split sizes 16, 64 and 256, and checks
//   every cycle marks the whole graph.
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store gcpar test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("gcpar test: failed check \00")
  llvm.mlir.global internal constant @m_ops("store gcpar: mutator ops during the cycle \00")
  llvm.mlir.global internal constant @m_new(" objects created \00")
  llvm.mlir.global internal constant @m_cyc(" cycle us \00")
  llvm.mlir.global internal constant @m_del("store gcpar: deleted \00")
  llvm.mlir.global internal constant @m_mk(" marked \00")
  llvm.mlir.global internal constant @m_b0("store gc bench: cpus \00")
  llvm.mlir.global internal constant @m_b1(" objects \00")
  llvm.mlir.global internal constant @m_b2(" serial us \00")
  llvm.mlir.global internal constant @m_b3(" split16 us \00")
  llvm.mlir.global internal constant @m_b4(" split64 us \00")
  llvm.mlir.global internal constant @m_b5(" split256 us \00")
  llvm.mlir.global internal constant @m_nl("\0A\00")
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_yield()
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_del_locked(!llvm.ptr, i64, i64) -> i64
  llvm.func @coll_set_policy(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @store_trace_gc(!llvm.ptr, !llvm.ptr) -> i64

  // ---- helpers --------------------------------------------------------------
  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sto(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }
  func.func private @ldp(%p: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %v = func.call @ld(%p, %i) : (!llvm.ptr, i64) -> i64
    %q = llvm.inttoptr %v : i64 to !llvm.ptr
    return %q : !llvm.ptr
  }
  func.func private @stp(%p: !llvm.ptr, %i: i64, %v: !llvm.ptr) {
    %x = llvm.ptrtoint %v : !llvm.ptr to i64
    func.call @sto(%p, %i, %x) : (!llvm.ptr, i64, i64) -> ()
    return
  }
  // xorshift64* (Marsaglia; Vigna) on the state word at p: a value below m.
  func.func private @rnd(%p: !llvm.ptr, %m: i64) -> i64 {
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c25 = arith.constant 25 : i64
    %c27 = arith.constant 27 : i64
    %mul = arith.constant 2685821657736338717 : i64
    %x0 = llvm.load %p : !llvm.ptr -> i64
    %a = arith.shrui %x0, %c12 : i64
    %x1 = arith.xori %x0, %a : i64
    %b = arith.shli %x1, %c25 : i64
    %x2 = arith.xori %x1, %b : i64
    %c = arith.shrui %x2, %c27 : i64
    %x3 = arith.xori %x2, %c : i64
    llvm.store %x3, %p : i64, !llvm.ptr
    %y = arith.muli %x3, %mul : i64
    %h = arith.shrui %y, %c11 : i64
    %r = arith.remui %h, %m : i64
    return %r : i64
  }
  func.func private @shardp(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sh = layout.load %st, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    return %sh : !llvm.ptr
  }
  func.func private @gcst(%st: !llvm.ptr) -> !llvm.ptr {
    %r = layout.load %st, @store::@resid : !llvm.ptr -> !llvm.ptr
    %g = layout.addr %r, @resid::@gc : !llvm.ptr
    return %g : !llvm.ptr
  }
  // Keeps the maintenance task from starting cycles (the trigger compares
  // the change count, which each cycle resets, against @GC_TRIGGER).
  func.func private @hold(%st: !llvm.ptr) {
    %neg = arith.constant -1152921504606846976 : i64
    %g = func.call @gcst(%st) : (!llvm.ptr) -> !llvm.ptr
    layout.store %neg, %g, @gcstate::@dirty atomic monotonic : i64, !llvm.ptr
    return
  }
  func.func private @set_split(%st: !llvm.ptr, %v: i64) {
    %g = func.call @gcst(%st) : (!llvm.ptr) -> !llvm.ptr
    layout.store %v, %g, @gcstate::@split : i64, !llvm.ptr
    return
  }
  // store_trace_gc, waiting out a cycle the maintenance task may run.
  func.func private @gc_now(%st: !llvm.ptr, %res: !llvm.ptr) -> i64 {
    %ebusy = arith.constant -16 : i64
    %r = scf.while : () -> i64 {
      func.call @hold(%st) : (!llvm.ptr) -> ()
      %x = llvm.call @store_trace_gc(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
      %busy = arith.cmpi eq, %x, %ebusy : i64
      scf.if %busy {
        llvm.call @sched_yield() : () -> ()
      }
      scf.condition(%busy) %x : i64
    } do {
    ^bb0(%x: i64):
      scf.yield
    }
    func.call @hold(%st) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Fresh 4-shard volume into *out: (true, 0), else (false, skip or 1).
  func.func private @fresh(%out: !llvm.ptr) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r:2 = scf.if %none -> (i1, i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      %f = arith.constant false
      scf.yield %f, %skipped : i1, i64
    } else {
      %fr = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %fr, %c0 : i64
      %st = arith.select %ok, %c0, %c1 : i64
      scf.yield %ok, %st : i1, i64
    }
    return %r#0, %r#1 : i1, i64
  }
  func.func private @done(%st: !llvm.ptr, %acc: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %bad = arith.cmpi ne, %acc, %c0 : i64
    scf.if %bad {
      %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
      llvm.call @stt_say(%mf, %acc) : (!llvm.ptr, i64) -> ()
    }
    return %acc : i64
  }
  // Puts every edge e (source id sid[e] on shard ssh[e], key key[e],
  // target id tid[e]) of [0, ne), one parallel iteration per shard:
  // 0 | the first unexpected coll_put result.
  func.func private @put_edges(%st: !llvm.ptr, %ns: i64, %ne: i64, %sid: !llvm.ptr, %ssh: !llvm.ptr, %key: !llvm.ptr, %tid: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %eb = arith.muli %ns, %c8 : i64
    %errs = llvm.call @alloc_zeroed(%eb) : (i64) -> !llvm.ptr
    work.parallel_for %c0 to %ns grain %c1 {
    ^bb0(%s: i64):
      %e = scf.for %j = %c0 to %ne step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %sh = func.call @ld(%ssh, %j) : (!llvm.ptr, i64) -> i64
        %mine = arith.cmpi eq, %sh, %s : i64
        %a1 = scf.if %mine -> (i64) {
          %sv = func.call @ld(%sid, %j) : (!llvm.ptr, i64) -> i64
          %kv = func.call @ld(%key, %j) : (!llvm.ptr, i64) -> i64
          %tv = func.call @ld(%tid, %j) : (!llvm.ptr, i64) -> i64
          %p = llvm.call @coll_put(%st, %s, %sv, %kv, %tv) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %ok = arith.cmpi eq, %a, %c0 : i64
          %x = arith.select %ok, %p, %a : i64
          scf.yield %x : i64
        } else {
          scf.yield %a : i64
        }
        scf.yield %a1 : i64
      }
      func.call @sto(%errs, %s, %e) : (!llvm.ptr, i64, i64) -> ()
      work.parallel_yield
    }
    %r = scf.for %s = %c0 to %ns step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %e = func.call @ld(%errs, %s) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %a, %c0 : i64
      %x = arith.select %ok, %e, %a : i64
      scf.yield %x : i64
    }
    llvm.call @free(%errs) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Serial reference mark: breadth-first search over the nn-node graph of
  // edges (src[e], dst[e]) of [0, ne) from nodes [r0, r1); mark[v] = 1 for
  // every node reached.  Returns how many of nodes [0, lim) are marked.
  func.func private @ref_mark(%nn: i64, %ne: i64, %src: !llvm.ptr, %dst: !llvm.ptr, %r0: i64, %r1: i64, %mark: !llvm.ptr, %lim: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %n1 = arith.addi %nn, %c1 : i64
    %ob = arith.muli %n1, %c8 : i64
    %off = llvm.call @alloc_zeroed(%ob) : (i64) -> !llvm.ptr
    %ab = arith.muli %ne, %c8 : i64
    %adj = llvm.call @alloc(%ab) : (i64) -> !llvm.ptr
    %qb = arith.muli %nn, %c8 : i64
    %q = llvm.call @alloc(%qb) : (i64) -> !llvm.ptr
    // Compressed rows: degrees, prefix sums, fill (off[v] advances).
    scf.for %e = %c0 to %ne step %c1 : i64 {
      %s = func.call @ld(%src, %e) : (!llvm.ptr, i64) -> i64
      %s1 = arith.addi %s, %c1 : i64
      %d = func.call @ld(%off, %s1) : (!llvm.ptr, i64) -> i64
      %d1 = arith.addi %d, %c1 : i64
      func.call @sto(%off, %s1, %d1) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %v = %c0 to %nn step %c1 : i64 {
      %v1 = arith.addi %v, %c1 : i64
      %a = func.call @ld(%off, %v) : (!llvm.ptr, i64) -> i64
      %b = func.call @ld(%off, %v1) : (!llvm.ptr, i64) -> i64
      %s = arith.addi %a, %b : i64
      func.call @sto(%off, %v1, %s) : (!llvm.ptr, i64, i64) -> ()
    }
    scf.for %e = %c0 to %ne step %c1 : i64 {
      %s = func.call @ld(%src, %e) : (!llvm.ptr, i64) -> i64
      %t = func.call @ld(%dst, %e) : (!llvm.ptr, i64) -> i64
      %p = func.call @ld(%off, %s) : (!llvm.ptr, i64) -> i64
      func.call @sto(%adj, %p, %t) : (!llvm.ptr, i64, i64) -> ()
      %p1 = arith.addi %p, %c1 : i64
      func.call @sto(%off, %s, %p1) : (!llvm.ptr, i64, i64) -> ()
    }
    // off[v] is now the end of v's row and off[v - 1] its start.
    %qt0 = scf.for %v = %r0 to %r1 step %c1 iter_args(%t = %c0) -> (i64) : i64 {
      func.call @sto(%mark, %v, %c1) : (!llvm.ptr, i64, i64) -> ()
      func.call @sto(%q, %t, %v) : (!llvm.ptr, i64, i64) -> ()
      %t1 = arith.addi %t, %c1 : i64
      scf.yield %t1 : i64
    }
    %end:2 = scf.while (%h = %c0, %t = %qt0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %h, %t : i64
      scf.condition(%more) %h, %t : i64, i64
    } do {
    ^bb0(%h: i64, %t: i64):
      %v = func.call @ld(%q, %h) : (!llvm.ptr, i64) -> i64
      %first = arith.cmpi eq, %v, %c0 : i64
      %vm1 = arith.subi %v, %c1 : i64
      %lo = scf.if %first -> (i64) {
        scf.yield %c0 : i64
      } else {
        %x = func.call @ld(%off, %vm1) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %hi = func.call @ld(%off, %v) : (!llvm.ptr, i64) -> i64
      %t2 = scf.for %k = %lo to %hi step %c1 iter_args(%tt = %t) -> (i64) : i64 {
        %w = func.call @ld(%adj, %k) : (!llvm.ptr, i64) -> i64
        %mw = func.call @ld(%mark, %w) : (!llvm.ptr, i64) -> i64
        %new = arith.cmpi eq, %mw, %c0 : i64
        %t3 = scf.if %new -> (i64) {
          func.call @sto(%mark, %w, %c1) : (!llvm.ptr, i64, i64) -> ()
          func.call @sto(%q, %tt, %w) : (!llvm.ptr, i64, i64) -> ()
          %t4 = arith.addi %tt, %c1 : i64
          scf.yield %t4 : i64
        } else {
          scf.yield %tt : i64
        }
        scf.yield %t3 : i64
      }
      %h1 = arith.addi %h, %c1 : i64
      scf.yield %h1, %t2 : i64, i64
    }
    llvm.call @free(%off) : (!llvm.ptr) -> ()
    llvm.call @free(%adj) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    %n = scf.for %v = %c0 to %lim step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %m = func.call @ld(%mark, %v) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %m : i64
      scf.yield %a1 : i64
    }
    return %n : i64
  }

  // ---- mutators -------------------------------------------------------------
  // Shared context (i64 words): 0 store, 1 ids, 2 par, 3 pkey, 4 stop,
  // 5 NR, 6 RT, 7 TRACED collection base.  Mutator context: 0 shared, 1 m,
  // 2 rng state, 3 ops, 4 objects created, 5 their ids (256), 6 error,
  // 7 mutators, 8 payload buffer.
  func.func private @lda(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @sta(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return
  }
  // One mutation: 0 | a nonzero code.
  func.func private @mutate_once(%mx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %c256 = arith.constant 256 : i64
    %k41 = arith.constant 2199023255552 : i64
    %k42 = arith.constant 4398046511104 : i64
    %k43 = arith.constant 8796093022208 : i64
    %cx = func.call @ldp(%mx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %m = func.call @ld(%mx, %c1) : (!llvm.ptr, i64) -> i64
    %rs = llvm.getelementptr %mx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %nm = func.call @ld(%mx, %c7) : (!llvm.ptr, i64) -> i64
    %st = func.call @ldp(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %ids = func.call @ldp(%cx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %par = func.call @ldp(%cx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %pkey = func.call @ldp(%cx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %nr = func.call @ld(%cx, %c5) : (!llvm.ptr, i64) -> i64
    %rt = func.call @ld(%cx, %c6) : (!llvm.ptr, i64) -> i64
    %trc = func.call @ld(%cx, %c7) : (!llvm.ptr, i64) -> i64
    // y: a reachable object below the root targets with y % M = m (only
    // this mutator moves it); w: any reachable object before it, never one
    // of y's descendants (tree edges go from lower to higher indices).
    %span = arith.subi %nr, %rt : i64
    %r1 = func.call @rnd(%rs, %span) : (!llvm.ptr, i64) -> i64
    %y0 = arith.addi %rt, %r1 : i64
    %ym = arith.remui %y0, %nm : i64
    %yb = arith.subi %y0, %ym : i64
    %y = arith.addi %yb, %m : i64
    %w = func.call @rnd(%rs, %y) : (!llvm.ptr, i64) -> i64
    %ops = func.call @lda(%mx, %c3) : (!llvm.ptr, i64) -> i64
    %g0 = arith.muli %ops, %nm : i64
    %gen = arith.addi %g0, %m : i64
    %knew = arith.addi %k41, %gen : i64
    %idw = func.call @ld(%ids, %w) : (!llvm.ptr, i64) -> i64
    %idy = func.call @ld(%ids, %y) : (!llvm.ptr, i64) -> i64
    %sw = arith.shrui %idw, %c56 : i64
    // New parent edge through the barrier, then the old edge goes.
    %p1 = llvm.call @coll_put(%st, %sw, %idw, %knew, %idy) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %p = func.call @ld(%par, %y) : (!llvm.ptr, i64) -> i64
    %ok0 = func.call @ld(%pkey, %y) : (!llvm.ptr, i64) -> i64
    %idp = func.call @ld(%ids, %p) : (!llvm.ptr, i64) -> i64
    %sp = arith.shrui %idp, %c56 : i64
    %shp = func.call @shardp(%st, %sp) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.call @st_lock(%shp) : (!llvm.ptr) -> ()
    %d = llvm.call @coll_del_locked(%shp, %idp, %ok0) : (!llvm.ptr, i64, i64) -> i64
    llvm.call @st_unlock(%shp) : (!llvm.ptr) -> ()
    func.call @sto(%par, %y, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @sto(%pkey, %y, %knew) : (!llvm.ptr, i64, i64) -> ()
    %b1 = arith.cmpi ne, %p1, %c0 : i64
    %b2 = arith.cmpi ne, %d, %c0 : i64
    %e1 = arith.select %b1, %c1, %c0 : i64
    %e2 = arith.select %b2, %c2, %e1 : i64
    // Every 8th op: a new object, linked from w first, then managed.
    %low = arith.andi %ops, %c7 : i64
    %nn = func.call @ld(%mx, %c4) : (!llvm.ptr, i64) -> i64
    %eighth = arith.cmpi eq, %low, %c0 : i64
    %room = arith.cmpi ult, %nn, %c256 : i64
    %mk = arith.andi %eighth, %room : i1
    %e3 = scf.if %mk -> (i64) {
      %buf = func.call @ldp(%mx, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
      %nsh = arith.remui %m, %c4 : i64
      %x = llvm.call @obj_create(%st, %nsh, %buf, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %xok = arith.cmpi sge, %x, %c0 : i64
      %r = scf.if %xok -> (i64) {
        %ka = arith.addi %k43, %gen : i64
        %q1 = llvm.call @coll_put(%st, %sw, %idw, %ka, %x) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %kb = arith.addi %k42, %gen : i64
        %tc = arith.addi %trc, %nsh : i64
        %q2 = llvm.call @coll_put(%st, %nsh, %tc, %kb, %x) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %nl = func.call @ldp(%mx, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
        func.call @sto(%nl, %nn, %x) : (!llvm.ptr, i64, i64) -> ()
        %nn1 = arith.addi %nn, %c1 : i64
        func.call @sta(%mx, %c4, %nn1) : (!llvm.ptr, i64, i64) -> ()
        %qb = arith.ori %q1, %q2 : i64
        %qbad = arith.cmpi ne, %qb, %c0 : i64
        %c9 = arith.constant 9 : i64
        %v = arith.select %qbad, %c9, %e2 : i64
        scf.yield %v : i64
      } else {
        %c10 = arith.constant 10 : i64
        scf.yield %c10 : i64
      }
      scf.yield %r : i64
    } else {
      scf.yield %e2 : i64
    }
    %ops1 = arith.addi %ops, %c1 : i64
    func.call @sta(%mx, %c3, %ops1) : (!llvm.ptr, i64, i64) -> ()
    return %e3 : i64
  }
  // Mutates every 100 us (a deleted entry stays in its collection as
  // history, so unpaced churn would grow every scan) until stopped or after
  // 8192 ops.
  func.func private @mutator(%mx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %cap = arith.constant 8192 : i64
    %pace = arith.constant 100000 : i64
    %cx = func.call @ldp(%mx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = scf.while (%e = %c0) : (i64) -> i64 {
      %stop = func.call @lda(%cx, %c4) : (!llvm.ptr, i64) -> i64
      %ops = func.call @lda(%mx, %c3) : (!llvm.ptr, i64) -> i64
      %run = arith.cmpi eq, %stop, %c0 : i64
      %more = arith.cmpi ult, %ops, %cap : i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %go0 = arith.andi %run, %ok : i1
      %go = arith.andi %go0, %more : i1
      scf.condition(%go) %e : i64
    } do {
    ^bb0(%e1: i64):
      %x = func.call @mutate_once(%mx) : (!llvm.ptr) -> i64
      %w = llvm.call @sleep_ns(%pace) : (i64) -> i1
      scf.yield %x : i64
    }
    func.call @sto(%mx, %c6, %r) : (!llvm.ptr, i64, i64) -> ()
    return %r : i64
  }
  func.func private @sum_ops(%mxs: !llvm.ptr, %nm: i64, %w: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = scf.for %m = %c0 to %nm step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %mx = func.call @ldp(%mxs, %m) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @lda(%mx, %w) : (!llvm.ptr, i64) -> i64
      %a1 = arith.addi %a, %v : i64
      scf.yield %a1 : i64
    }
    return %s : i64
  }
  // Every mutator has done at least one op.
  func.func private @all_started(%mxs: !llvm.ptr, %nm: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %t = arith.constant true
    %s = scf.for %m = %c0 to %nm step %c1 iter_args(%a = %t) -> (i1) : i64 {
      %mx = func.call @ldp(%mxs, %m) : (!llvm.ptr, i64) -> !llvm.ptr
      %v = func.call @lda(%mx, %c3) : (!llvm.ptr, i64) -> i64
      %on = arith.cmpi ugt, %v, %c0 : i64
      %a1 = arith.andi %a, %on : i1
      scf.yield %a1 : i1
    }
    return %s : i1
  }

  // ---- test_store_gc_par ----------------------------------------------------
  // acc, or code unless obj_size(oid) says live (live) or -ENOENT (!live).
  func.func private @alive(%acc: i64, %st: !llvm.ptr, %oid: i64, %live: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %s = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %is = arith.cmpi sge, %s, %c0 : i64
    %gone = arith.cmpi eq, %s, %enoent : i64
    %ok = arith.select %live, %is, %gone : i1
    %r = llvm.call @t_expect(%acc, %ok, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }
  // Creates object j on shard j % 4 for j in [0, n), one parallel
  // iteration per shard: 0 | the first error.
  func.func private @create_all(%st: !llvm.ptr, %n: i64, %ids: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    work.parallel_for %c0 to %c4 grain %c1 {
    ^bb0(%s: i64):
      %buf = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
      scf.for %j = %s to %n step %c4 : i64 {
        llvm.store %j, %buf : i64, !llvm.ptr
        %x = llvm.call @obj_create(%st, %s, %buf, %c16) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        func.call @sto(%ids, %j, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      work.parallel_yield
    }
    %r = scf.for %j = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %x = func.call @ld(%ids, %j) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %ok = arith.cmpi eq, %a, %c0 : i64
      %both = arith.andi %bad, %ok : i1
      %a1 = arith.select %both, %x, %a : i64
      scf.yield %a1 : i64
    }
    return %r : i64
  }
  // Appends edge s -> d with key k (node numbers): the new count.
  func.func private @add3(%es: !llvm.ptr, %ed: !llvm.ptr, %ek: !llvm.ptr, %ne: i64, %s: i64, %d: i64, %k: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    func.call @sto(%es, %ne, %s) : (!llvm.ptr, i64, i64) -> ()
    func.call @sto(%ed, %ne, %d) : (!llvm.ptr, i64, i64) -> ()
    func.call @sto(%ek, %ne, %k) : (!llvm.ptr, i64, i64) -> ()
    %n1 = arith.addi %ne, %c1 : i64
    return %n1 : i64
  }
  // Random graph over objects [0, n) and roots [n, n + nroots): root
  // n + j % nroots -> j for j < rt; for rt <= j < nr a tree edge from a
  // random p < j (par[j] = p, key pkey[j] = j); one random edge into
  // [0, nr) from every j < nr (key 2^40); islands of 16 objects in [nr, n):
  // a ring (2^40), an edge into [0, nr) (2^40 + 1) and a random inner edge
  // (2^40 + 2) each.  Returns the edge count.
  func.func private @gen_graph(%rs: !llvm.ptr, %n: i64, %nr: i64, %rt: i64, %nroots: i64, %par: !llvm.ptr, %pkey: !llvm.ptr, %es: !llvm.ptr, %ed: !llvm.ptr, %ek: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %k40 = arith.constant 1099511627776 : i64
    %k41 = arith.addi %k40, %c1 : i64
    %k42 = arith.addi %k40, %c2 : i64
    %n0 = scf.for %j = %c0 to %rt step %c1 iter_args(%ne = %c0) -> (i64) : i64 {
      %rm = arith.remui %j, %nroots : i64
      %r = arith.addi %n, %rm : i64
      %x = func.call @add3(%es, %ed, %ek, %ne, %r, %j, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %n1 = scf.for %j = %rt to %nr step %c1 iter_args(%ne = %n0) -> (i64) : i64 {
      %p = func.call @rnd(%rs, %j) : (!llvm.ptr, i64) -> i64
      func.call @sto(%par, %j, %p) : (!llvm.ptr, i64, i64) -> ()
      func.call @sto(%pkey, %j, %j) : (!llvm.ptr, i64, i64) -> ()
      %x = func.call @add3(%es, %ed, %ek, %ne, %p, %j, %j) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %n2 = scf.for %j = %c0 to %nr step %c1 iter_args(%ne = %n1) -> (i64) : i64 {
      %d = func.call @rnd(%rs, %nr) : (!llvm.ptr, i64) -> i64
      %x = func.call @add3(%es, %ed, %ek, %ne, %j, %d, %k40) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %n3 = scf.for %j = %nr to %n step %c1 iter_args(%ne = %n2) -> (i64) : i64 {
      %o = arith.subi %j, %nr : i64
      %ob = arith.divui %o, %c16 : i64
      %ob16 = arith.muli %ob, %c16 : i64
      %b = arith.addi %nr, %ob16 : i64
      %jb = arith.subi %j, %b : i64
      %jb1 = arith.addi %jb, %c1 : i64
      %rg = arith.remui %jb1, %c16 : i64
      %ring = arith.addi %b, %rg : i64
      %x1 = func.call @add3(%es, %ed, %ek, %ne, %j, %ring, %k40) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %d = func.call @rnd(%rs, %nr) : (!llvm.ptr, i64) -> i64
      %x2 = func.call @add3(%es, %ed, %ek, %x1, %j, %d, %k41) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      %ri = func.call @rnd(%rs, %c16) : (!llvm.ptr, i64) -> i64
      %inner = arith.addi %b, %ri : i64
      %x3 = func.call @add3(%es, %ed, %ek, %x2, %j, %inner, %k42) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i64
      scf.yield %x3 : i64
    }
    return %n3 : i64
  }
  // Ids of the edges' ends: an object node's id from ids, root node n + r
  // is collection rootc + r on shard r.
  func.func private @edge_ids(%ne: i64, %es: !llvm.ptr, %ed: !llvm.ptr, %ids: !llvm.ptr, %n: i64, %rootc: i64, %sid: !llvm.ptr, %ssh: !llvm.ptr, %tid: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    scf.for %e = %c0 to %ne step %c1 : i64 {
      %s = func.call @ld(%es, %e) : (!llvm.ptr, i64) -> i64
      %d = func.call @ld(%ed, %e) : (!llvm.ptr, i64) -> i64
      %obj = arith.cmpi ult, %s, %n : i64
      %si:2 = scf.if %obj -> (i64, i64) {
        %x = func.call @ld(%ids, %s) : (!llvm.ptr, i64) -> i64
        %xs = arith.shrui %x, %c56 : i64
        scf.yield %x, %xs : i64, i64
      } else {
        %r = arith.subi %s, %n : i64
        %x = arith.addi %rootc, %r : i64
        scf.yield %x, %r : i64, i64
      }
      %t = func.call @ld(%ids, %d) : (!llvm.ptr, i64) -> i64
      func.call @sto(%sid, %e, %si#0) : (!llvm.ptr, i64, i64) -> ()
      func.call @sto(%ssh, %e, %si#1) : (!llvm.ptr, i64, i64) -> ()
      func.call @sto(%tid, %e, %t) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }
  func.func private @say2(%m1: !llvm.ptr, %v1: i64, %m2: !llvm.ptr, %v2: i64) {
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v1) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%v2) : (i64) -> ()
    return
  }

  func.func @test_store_gc_par() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %c256 = arith.constant 256 : i64
    %enoent = arith.constant -2 : i64
    %nobj = arith.constant 2048 : i64
    %nr = arith.constant 1536 : i64
    %rt = arith.constant 16 : i64
    %ns = arith.constant 4 : i64
    %nm = arith.constant 4 : i64
    %rootc = arith.constant 30464 : i64
    %trc = arith.constant 34816 : i64
    %k40 = arith.constant 1099511627776 : i64
    %serial = arith.constant 1099511627776 : i64
    %seed = arith.constant -7046029254386353131 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      func.call @hold(%st) : (!llvm.ptr) -> ()
      %res = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %rs = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %seed, %rs : i64, !llvm.ptr
      %nb = arith.muli %nobj, %c8 : i64
      %ids = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %par = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %pkey = llvm.call @alloc_zeroed(%nb) : (i64) -> !llvm.ptr
      %nnodes = arith.addi %nobj, %ns : i64
      %mb = arith.muli %nnodes, %c8 : i64
      %mark = llvm.call @alloc_zeroed(%mb) : (i64) -> !llvm.ptr
      %e3 = arith.muli %nobj, %c3 : i64
      %ecap = arith.addi %e3, %rt : i64
      %eb = arith.muli %ecap, %c8 : i64
      %es = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ed = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ek = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %sid = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ssh = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %tid = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      // Objects, policies, edges, managed memberships.
      %cr = func.call @create_all(%st, %nobj, %ids) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %q0 = llvm.call @t_expect_eq(%c0, %cr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %proot = layout.constant @CPOL_ROOT
      %ptraced = layout.constant @CPOL_TRACED
      %pe = scf.for %s = %c0 to %ns step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %rc = arith.addi %rootc, %s : i64
        %tc = arith.addi %trc, %s : i64
        %p1 = llvm.call @coll_set_policy(%st, %s, %rc, %proot) : (!llvm.ptr, i64, i64, i64) -> i64
        %p2 = llvm.call @coll_set_policy(%st, %s, %tc, %ptraced) : (!llvm.ptr, i64, i64, i64) -> i64
        %p12 = arith.ori %p1, %p2 : i64
        %first = arith.cmpi eq, %a, %c0 : i64
        %a1 = arith.select %first, %p12, %a : i64
        scf.yield %a1 : i64
      }
      %q1 = llvm.call @t_expect_eq(%q0, %pe, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %ne = func.call @gen_graph(%rs, %nobj, %nr, %rt, %ns, %par, %pkey, %es, %ed, %ek) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      func.call @edge_ids(%ne, %es, %ed, %ids, %nobj, %rootc, %sid, %ssh, %tid) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
      %pu = func.call @put_edges(%st, %ns, %ne, %sid, %ssh, %ek, %tid) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %q2 = llvm.call @t_expect_eq(%q1, %pu, %c0, %c3) : (i64, i64, i64, i64) -> i64
      // Memberships: object j in TRACED collection trc + j % 4 (key j).
      %mk = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      scf.for %j = %c0 to %nobj step %c1 : i64 {
        %s = arith.remui %j, %c4 : i64
        %tc = arith.addi %trc, %s : i64
        %x = func.call @ld(%ids, %j) : (!llvm.ptr, i64) -> i64
        func.call @sto(%sid, %j, %tc) : (!llvm.ptr, i64, i64) -> ()
        func.call @sto(%ssh, %j, %s) : (!llvm.ptr, i64, i64) -> ()
        func.call @sto(%mk, %j, %j) : (!llvm.ptr, i64, i64) -> ()
        func.call @sto(%tid, %j, %x) : (!llvm.ptr, i64, i64) -> ()
      }
      %pm = func.call @put_edges(%st, %ns, %nobj, %sid, %ssh, %mk, %tid) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %q3 = llvm.call @t_expect_eq(%q2, %pm, %c0, %c4) : (i64, i64, i64, i64) -> i64
      // Serial reference mark from the root nodes.
      %nreach = func.call @ref_mark(%nnodes, %ne, %es, %ed, %nobj, %nnodes, %mark, %nobj) : (i64, i64, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %q4 = llvm.call @t_expect_eq(%q3, %nreach, %nr, %c5) : (i64, i64, i64, i64) -> i64
      %nisl = arith.subi %nobj, %nreach : i64
      // Mutators.
      %c64 = arith.constant 64 : i64
      %cx = llvm.call @alloc_zeroed(%c64) : (i64) -> !llvm.ptr
      func.call @stp(%cx, %c0, %st) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @stp(%cx, %c1, %ids) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @stp(%cx, %c2, %par) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @stp(%cx, %c3, %pkey) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      func.call @sto(%cx, %c5, %nr) : (!llvm.ptr, i64, i64) -> ()
      %c6 = arith.constant 6 : i64
      %c7 = arith.constant 7 : i64
      func.call @sto(%cx, %c6, %rt) : (!llvm.ptr, i64, i64) -> ()
      func.call @sto(%cx, %c7, %trc) : (!llvm.ptr, i64, i64) -> ()
      %mtb = arith.muli %nm, %c8 : i64
      %mxs = llvm.call @alloc_zeroed(%mtb) : (i64) -> !llvm.ptr
      %tasks = llvm.call @alloc_zeroed(%mtb) : (i64) -> !llvm.ptr
      %c72 = arith.constant 72 : i64
      %c2048 = arith.constant 2048 : i64
      %prime = arith.constant 7919 : i64
      scf.for %m = %c0 to %nm step %c1 : i64 {
        %mx = llvm.call @alloc_zeroed(%c72) : (i64) -> !llvm.ptr
        func.call @stp(%mx, %c0, %cx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @sto(%mx, %c1, %m) : (!llvm.ptr, i64, i64) -> ()
        %sm = arith.muli %m, %prime : i64
        %sd = arith.addi %seed, %sm : i64
        %sd1 = arith.ori %sd, %c1 : i64
        func.call @sto(%mx, %c2, %sd1) : (!llvm.ptr, i64, i64) -> ()
        %nl = llvm.call @alloc(%c2048) : (i64) -> !llvm.ptr
        func.call @stp(%mx, %c5, %nl) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @sto(%mx, %c7, %nm) : (!llvm.ptr, i64, i64) -> ()
        %pb = llvm.call @alloc_zeroed(%c16) : (i64) -> !llvm.ptr
        func.call @stp(%mx, %c8, %pb) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @stp(%mxs, %m, %mx) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        %t = work.spawn @mutator(%mx) io
        func.call @stp(%tasks, %m, %t) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      }
      scf.while : () -> () {
        %all = func.call @all_started(%mxs, %nm) : (!llvm.ptr, i64) -> i1
        %t = arith.constant true
        %wait = arith.xori %all, %t : i1
        scf.condition(%wait)
      } do {
        llvm.call @sched_yield() : () -> ()
        scf.yield
      }
      %ops0 = func.call @sum_ops(%mxs, %nm, %c3) : (!llvm.ptr, i64, i64) -> i64
      %t0 = llvm.call @monotonic_ns() : () -> i64
      %g = func.call @gc_now(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
      %t1 = llvm.call @monotonic_ns() : () -> i64
      %ops1 = func.call @sum_ops(%mxs, %nm, %c3) : (!llvm.ptr, i64, i64) -> i64
      func.call @sta(%cx, %c4, %c1) : (!llvm.ptr, i64, i64) -> ()
      %merr = scf.for %m = %c0 to %nm step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %t = func.call @ldp(%tasks, %m) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = work.join %t
        %first = arith.cmpi eq, %a, %c0 : i64
        %aj = arith.select %first, %x, %a : i64
        scf.yield %aj : i64
      }
      %nnew = func.call @sum_ops(%mxs, %nm, %c4) : (!llvm.ptr, i64, i64) -> i64
      %marked = llvm.load %res : !llvm.ptr -> i64
      %dops = arith.subi %ops1, %ops0 : i64
      %mo = llvm.mlir.addressof @m_ops : !llvm.ptr
      %mn = llvm.mlir.addressof @m_new : !llvm.ptr
      func.call @say2(%mo, %dops, %mn, %nnew) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      %c1000 = arith.constant 1000 : i64
      %dt = arith.subi %t1, %t0 : i64
      %us = arith.divui %dt, %c1000 : i64
      %mc = llvm.mlir.addressof @m_cyc : !llvm.ptr
      %ml = llvm.mlir.addressof @m_nl : !llvm.ptr
      llvm.call @puts(%mc) : (!llvm.ptr) -> ()
      llvm.call @putu64(%us) : (i64) -> ()
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      %mdl = llvm.mlir.addressof @m_del : !llvm.ptr
      %mmk = llvm.mlir.addressof @m_mk : !llvm.ptr
      func.call @say2(%mdl, %g, %mmk, %marked) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      llvm.call @puts(%ml) : (!llvm.ptr) -> ()
      // Exactly the islands deleted; every mutator ran through the cycle.
      %c10 = arith.constant 10 : i64
      %b0 = llvm.call @t_expect_eq(%q4, %g, %nisl, %c10) : (i64, i64, i64, i64) -> i64
      %base = arith.addi %nreach, %ns : i64
      %top = arith.addi %base, %nnew : i64
      %lo_ok = arith.cmpi uge, %marked, %base : i64
      %hi_ok = arith.cmpi ule, %marked, %top : i64
      %in = arith.andi %lo_ok, %hi_ok : i1
      %c11 = arith.constant 11 : i64
      %b1 = llvm.call @t_expect(%b0, %in, %c11) : (i64, i1, i64) -> i64
      %ran = arith.cmpi ugt, %ops1, %ops0 : i64
      %c12 = arith.constant 12 : i64
      %b2 = llvm.call @t_expect(%b1, %ran, %c12) : (i64, i1, i64) -> i64
      %c13 = arith.constant 13 : i64
      %b3 = llvm.call @t_expect_eq(%b2, %merr, %c0, %c13) : (i64, i64, i64, i64) -> i64
      // Every object lives exactly when the reference mark reached it.
      %c14 = arith.constant 14 : i64
      %b4 = scf.for %j = %c0 to %nobj step %c1 iter_args(%a = %b3) -> (i64) : i64 {
        %x = func.call @ld(%ids, %j) : (!llvm.ptr, i64) -> i64
        %mj = func.call @ld(%mark, %j) : (!llvm.ptr, i64) -> i64
        %live = arith.cmpi ne, %mj, %c0 : i64
        %a1 = func.call @alive(%a, %st, %x, %live, %c14) : (i64, !llvm.ptr, i64, i1, i64) -> i64
        scf.yield %a1 : i64
      }
      // The islands' own collections went with them.
      %c15 = arith.constant 15 : i64
      %b5 = scf.for %j = %nr to %nobj step %c1 iter_args(%a = %b4) -> (i64) : i64 {
        %x = func.call @ld(%ids, %j) : (!llvm.ptr, i64) -> i64
        %xs = arith.shrui %x, %c56 : i64
        %gv = llvm.call @coll_get(%st, %xs, %x, %k40) : (!llvm.ptr, i64, i64, i64) -> i64
        %a1 = llvm.call @t_expect_eq(%a, %gv, %enoent, %c15) : (i64, i64, i64, i64) -> i64
        scf.yield %a1 : i64
      }
      // Every moved tree edge is in place.
      %c16b = arith.constant 16 : i64
      %b6 = scf.for %y = %rt to %nr step %c1 iter_args(%a = %b5) -> (i64) : i64 {
        %p = func.call @ld(%par, %y) : (!llvm.ptr, i64) -> i64
        %k = func.call @ld(%pkey, %y) : (!llvm.ptr, i64) -> i64
        %idp = func.call @ld(%ids, %p) : (!llvm.ptr, i64) -> i64
        %idy = func.call @ld(%ids, %y) : (!llvm.ptr, i64) -> i64
        %sp = arith.shrui %idp, %c56 : i64
        %gv = llvm.call @coll_get(%st, %sp, %idp, %k) : (!llvm.ptr, i64, i64, i64) -> i64
        %a1 = llvm.call @t_expect_eq(%a, %gv, %idy, %c16b) : (i64, i64, i64, i64) -> i64
        scf.yield %a1 : i64
      }
      // Every object a mutator created lives.
      %c17 = arith.constant 17 : i64
      %t_ = arith.constant true
      %b7 = scf.for %m = %c0 to %nm step %c1 iter_args(%a = %b6) -> (i64) : i64 {
        %mx = func.call @ldp(%mxs, %m) : (!llvm.ptr, i64) -> !llvm.ptr
        %cnt = func.call @ld(%mx, %c4) : (!llvm.ptr, i64) -> i64
        %nl = func.call @ldp(%mx, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
        %a2 = scf.for %k = %c0 to %cnt step %c1 iter_args(%aa = %a) -> (i64) : i64 {
          %x = func.call @ld(%nl, %k) : (!llvm.ptr, i64) -> i64
          %a3 = func.call @alive(%aa, %st, %x, %t_, %c17) : (i64, !llvm.ptr, i64, i1, i64) -> i64
          scf.yield %a3 : i64
        }
        scf.yield %a2 : i64
      }
      // Quiescent: a serial and a parallel cycle mark the same, exactly
      // the reference plus the new objects, and delete nothing.
      func.call @set_split(%st, %serial) : (!llvm.ptr, i64) -> ()
      %g2 = func.call @gc_now(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
      %m2 = llvm.load %res : !llvm.ptr -> i64
      func.call @set_split(%st, %c0) : (!llvm.ptr, i64) -> ()
      %g3 = func.call @gc_now(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
      %m3 = llvm.load %res : !llvm.ptr -> i64
      %c18 = arith.constant 18 : i64
      %c19 = arith.constant 19 : i64
      %c20 = arith.constant 20 : i64
      %c21 = arith.constant 21 : i64
      %b8 = llvm.call @t_expect_eq(%b7, %g2, %c0, %c18) : (i64, i64, i64, i64) -> i64
      %b9 = llvm.call @t_expect_eq(%b8, %m2, %top, %c19) : (i64, i64, i64, i64) -> i64
      %b10 = llvm.call @t_expect_eq(%b9, %g3, %c0, %c20) : (i64, i64, i64, i64) -> i64
      %b11 = llvm.call @t_expect_eq(%b10, %m3, %m2, %c21) : (i64, i64, i64, i64) -> i64
      scf.for %m = %c0 to %nm step %c1 : i64 {
        %mx = func.call @ldp(%mxs, %m) : (!llvm.ptr, i64) -> !llvm.ptr
        %nl = func.call @ldp(%mx, %c5) : (!llvm.ptr, i64) -> !llvm.ptr
        %pb = func.call @ldp(%mx, %c8) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @free(%nl) : (!llvm.ptr) -> ()
        llvm.call @free(%pb) : (!llvm.ptr) -> ()
        llvm.call @free(%mx) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%mxs) : (!llvm.ptr) -> ()
      llvm.call @free(%tasks) : (!llvm.ptr) -> ()
      llvm.call @free(%cx) : (!llvm.ptr) -> ()
      llvm.call @free(%mk) : (!llvm.ptr) -> ()
      llvm.call @free(%ids) : (!llvm.ptr) -> ()
      llvm.call @free(%par) : (!llvm.ptr) -> ()
      llvm.call @free(%pkey) : (!llvm.ptr) -> ()
      llvm.call @free(%mark) : (!llvm.ptr) -> ()
      llvm.call @free(%es) : (!llvm.ptr) -> ()
      llvm.call @free(%ed) : (!llvm.ptr) -> ()
      llvm.call @free(%ek) : (!llvm.ptr) -> ()
      llvm.call @free(%sid) : (!llvm.ptr) -> ()
      llvm.call @free(%ssh) : (!llvm.ptr) -> ()
      llvm.call @free(%tid) : (!llvm.ptr) -> ()
      %fin = func.call @done(%st, %b11) : (!llvm.ptr, i64) -> i64
      scf.yield %fin : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }

  // ---- test_store_gc_par_bench ----------------------------------------------
  // Median of the 5 values at p (sorted in place).
  func.func private @median5(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    scf.for %i = %c1 to %c5 step %c1 : i64 {
      scf.for %j = %c0 to %i step %c1 : i64 {
        %a = func.call @ld(%p, %j) : (!llvm.ptr, i64) -> i64
        %b = func.call @ld(%p, %i) : (!llvm.ptr, i64) -> i64
        %gt = arith.cmpi ugt, %a, %b : i64
        scf.if %gt {
          func.call @sto(%p, %j, %b) : (!llvm.ptr, i64, i64) -> ()
          func.call @sto(%p, %i, %a) : (!llvm.ptr, i64, i64) -> ()
        }
      }
    }
    %m = func.call @ld(%p, %c2) : (!llvm.ptr, i64) -> i64
    return %m : i64
  }
  func.func @test_store_gc_par_bench() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 900000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c40 = arith.constant 40 : i64
    %c56 = arith.constant 56 : i64
    %c128 = arith.constant 128 : i64
    %c1000 = arith.constant 1000 : i64
    %nmax = arith.constant 8192 : i64
    %serial = arith.constant 1099511627776 : i64
    %rootb = arith.constant 39168 : i64
    %seed = arith.constant 6364136223846793005 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %ok, %st0 = func.call @fresh(%out) : (!llvm.ptr) -> (i1, i64)
    %r = scf.if %ok -> (i64) {
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      func.call @hold(%st) : (!llvm.ptr) -> ()
      %res = llvm.alloca %c1 x !llvm.array<2 x i64> : (i64) -> !llvm.ptr
      %rs = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %seed, %rs : i64, !llvm.ptr
      %nb = arith.muli %nmax, %c8 : i64
      %ids = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %par = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %pkey = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
      %e2 = arith.muli %nmax, %c2 : i64
      %ecap = arith.addi %e2, %c16 : i64
      %eb = arith.muli %ecap, %c8 : i64
      %es = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ed = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ek = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %sid = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %ssh = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %tid = llvm.call @alloc(%eb) : (i64) -> !llvm.ptr
      %c160 = arith.constant 160 : i64
      %times = llvm.call @alloc(%c160) : (i64) -> !llvm.ptr
      %cg = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %cpus = llvm.load %cg : !llvm.ptr -> i64
      %mb0 = llvm.mlir.addressof @m_b0 : !llvm.ptr
      %mb1 = llvm.mlir.addressof @m_b1 : !llvm.ptr
      %mb2 = llvm.mlir.addressof @m_b2 : !llvm.ptr
      %mb3 = llvm.mlir.addressof @m_b3 : !llvm.ptr
      %mb4 = llvm.mlir.addressof @m_b4 : !llvm.ptr
      %mb5 = llvm.mlir.addressof @m_b5 : !llvm.ptr
      %mnl = llvm.mlir.addressof @m_nl : !llvm.ptr
      %proot = layout.constant @CPOL_ROOT
      %pnone = layout.constant @CPOL_NONE
      %acc = scf.for %k = %c0 to %c4 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %k2 = arith.muli %k, %c2 : i64
        %n = arith.shli %c128, %k2 : i64
        %kb = arith.shli %k, %c20 : i64
        %b40 = arith.shli %c1, %c40 : i64
        %base = arith.addi %b40, %kb : i64
        scf.for %j = %c0 to %n step %c1 : i64 {
          %s = arith.remui %j, %c4 : i64
          %hi = arith.shli %s, %c56 : i64
          %lo = arith.addi %base, %j : i64
          %id = arith.ori %hi, %lo : i64
          func.call @sto(%ids, %j, %id) : (!llvm.ptr, i64, i64) -> ()
        }
        %rootc = arith.addi %rootb, %k : i64
        %ne = func.call @gen_graph(%rs, %n, %n, %c4, %c1, %par, %pkey, %es, %ed, %ek) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        func.call @edge_ids(%ne, %es, %ed, %ids, %n, %rootc, %sid, %ssh, %tid) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        %pu = func.call @put_edges(%st, %c4, %ne, %sid, %ssh, %ek, %tid) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %ps = llvm.call @coll_set_policy(%st, %c0, %rootc, %proot) : (!llvm.ptr, i64, i64, i64) -> i64
        %c30 = arith.constant 30 : i64
        %a1 = llvm.call @t_expect_eq(%a, %pu, %c0, %c30) : (i64, i64, i64, i64) -> i64
        %c31 = arith.constant 31 : i64
        %a2 = llvm.call @t_expect_eq(%a1, %ps, %c0, %c31) : (i64, i64, i64, i64) -> i64
        %want = arith.addi %n, %c1 : i64
        // Rounds interleave the four variants: serial, split 16, 64, 256.
        %a3 = scf.for %rd = %c0 to %c5 step %c1 iter_args(%b = %a2) -> (i64) : i64 {
          %b4 = scf.for %v = %c0 to %c4 step %c1 iter_args(%bb = %b) -> (i64) : i64 {
            %isser = arith.cmpi eq, %v, %c0 : i64
            %v1 = arith.subi %v, %c1 : i64
            %sh2 = arith.muli %v1, %c2 : i64
            %sp = arith.shli %c16, %sh2 : i64
            %split = arith.select %isser, %serial, %sp : i64
            func.call @set_split(%st, %split) : (!llvm.ptr, i64) -> ()
            %t0 = llvm.call @monotonic_ns() : () -> i64
            %g = func.call @gc_now(%st, %res) : (!llvm.ptr, !llvm.ptr) -> i64
            %t1 = llvm.call @monotonic_ns() : () -> i64
            %dt = arith.subi %t1, %t0 : i64
            %vi = arith.muli %v, %c5 : i64
            %slot = arith.addi %vi, %rd : i64
            func.call @sto(%times, %slot, %dt) : (!llvm.ptr, i64, i64) -> ()
            %mk = llvm.load %res : !llvm.ptr -> i64
            %c32 = arith.constant 32 : i64
            %c33 = arith.constant 33 : i64
            %x1 = llvm.call @t_expect_eq(%bb, %g, %c0, %c32) : (i64, i64, i64, i64) -> i64
            %x2 = llvm.call @t_expect_eq(%x1, %mk, %want, %c33) : (i64, i64, i64, i64) -> i64
            scf.yield %x2 : i64
          }
          scf.yield %b4 : i64
        }
        %t5 = llvm.getelementptr %times[5] : (!llvm.ptr) -> !llvm.ptr, i64
        %t10 = llvm.getelementptr %times[10] : (!llvm.ptr) -> !llvm.ptr, i64
        %t15 = llvm.getelementptr %times[15] : (!llvm.ptr) -> !llvm.ptr, i64
        %m0 = func.call @median5(%times) : (!llvm.ptr) -> i64
        %m1 = func.call @median5(%t5) : (!llvm.ptr) -> i64
        %m2 = func.call @median5(%t10) : (!llvm.ptr) -> i64
        %m3 = func.call @median5(%t15) : (!llvm.ptr) -> i64
        %u0 = arith.divui %m0, %c1000 : i64
        %u1 = arith.divui %m1, %c1000 : i64
        %u2 = arith.divui %m2, %c1000 : i64
        %u3 = arith.divui %m3, %c1000 : i64
        func.call @say2(%mb0, %cpus, %mb1, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        func.call @say2(%mb2, %u0, %mb3, %u1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        func.call @say2(%mb4, %u2, %mb5, %u3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
        llvm.call @puts(%mnl) : (!llvm.ptr) -> ()
        %pn = llvm.call @coll_set_policy(%st, %c0, %rootc, %pnone) : (!llvm.ptr, i64, i64, i64) -> i64
        %c34 = arith.constant 34 : i64
        %a4 = llvm.call @t_expect_eq(%a3, %pn, %c0, %c34) : (i64, i64, i64, i64) -> i64
        scf.yield %a4 : i64
      }
      func.call @set_split(%st, %c0) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%times) : (!llvm.ptr) -> ()
      llvm.call @free(%ids) : (!llvm.ptr) -> ()
      llvm.call @free(%par) : (!llvm.ptr) -> ()
      llvm.call @free(%pkey) : (!llvm.ptr) -> ()
      llvm.call @free(%es) : (!llvm.ptr) -> ()
      llvm.call @free(%ed) : (!llvm.ptr) -> ()
      llvm.call @free(%ek) : (!llvm.ptr) -> ()
      llvm.call @free(%sid) : (!llvm.ptr) -> ()
      llvm.call @free(%ssh) : (!llvm.ptr) -> ()
      llvm.call @free(%tid) : (!llvm.ptr) -> ()
      %fin = func.call @done(%st, %acc) : (!llvm.ptr, i64) -> i64
      scf.yield %fin : i64
    } else {
      scf.yield %st0 : i64
    }
    return %r : i64
  }
}
