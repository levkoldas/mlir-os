// Typed slab caches and per-cache accounting (guest/mm/slab.mlir).
//
// test_slab_typed: the task and TCP connection caches' strides are their
// types' sizes rounded to 64 bytes; a TCP connection slab is the smallest
// buddy block (4 KiB .. 32 KiB) whose unused tail is at most an eighth of
// it, so slab bytes are slabs times that size and free slots plus objects
// out are slabs times its object count; objects are 64-byte
// aligned, zeroed by slab_zalloc, and free() returns them to their cache:
// the in-use count goes up by two and back down by two, and free slots
// plus objects out of the slab layer fill the slabs exactly.
//
// Free-list hardening (verify case slab-guard, one boot per test; both
// panic by design).  Each takes two objects of the TCP connection cache
// (unused in those boots) that share a slab, keeps y so the slab stays,
// and prints "slab guard: object <x>":
// test_slab_guard_link frees x into its slab's free list and then
// overwrites its first 8 bytes, as an overflow from the object before it
// or a write after free would; the allocations that follow reach x and
// must panic naming x (corrupted free-list link).
// test_slab_guard_double_free frees x into its slab, where it heads the
// free list, and frees it again; the second free must panic naming x
// (double free).  Returning at all fails the test.
module {
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @slab_alloc(i64) -> !llvm.ptr
  llvm.func @slab_zalloc(i64) -> !llvm.ptr
  llvm.func @slab_free(!llvm.ptr, i64)
  llvm.func @slab_reclaim()
  llvm.func @slab_cache_stat(i64, i64) -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @preempt_disable()
  llvm.func @preempt_enable()
  llvm.func @puts(!llvm.ptr)
  llvm.func @puthex(i64)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_geo("slab test: tcp_conn slabs \00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @m_guard("slab guard: object \00")

  func.func private @inuse_all(%c: i64) -> i64 {
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %u = llvm.call @slab_cache_stat(%c, %k1) : (i64, i64) -> i64
    %m = llvm.call @slab_cache_stat(%c, %k2) : (i64, i64) -> i64
    %s = arith.addi %u, %m : i64
    return %s : i64
  }

  func.func private @inuse(%c: i64) -> i64 {
    %k1 = arith.constant 1 : i64
    %u = llvm.call @slab_cache_stat(%c, %k1) : (i64, i64) -> i64
    return %u : i64
  }

  // Stride of a typed cache for `bytes`: rounded up to 64.
  func.func private @stride(%bytes: i64) -> i64 {
    %c63 = arith.constant 63 : i64
    %m = arith.constant -64 : i64
    %r0 = arith.addi %bytes, %c63 : i64
    %r = arith.andi %r0, %m : i64
    return %r : i64
  }

  // Slab bytes for stride s: 4096 << o for the smallest o <= 3 wasting at
  // most an eighth (64-byte header included in the waste).
  func.func private @slab_bytes(%s: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %page = arith.constant 4096 : i64
    %hdr = arith.constant 64 : i64
    %r = scf.for %o = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %b = arith.shli %page, %o : i64
      %room = arith.subi %b, %hdr : i64
      %n = arith.divui %room, %s : i64
      %u = arith.muli %n, %s : i64
      %w = arith.subi %b, %u : i64
      %e = arith.shrui %b, %c3 : i64
      %ok = arith.cmpi ule, %w, %e : i64
      %last = arith.cmpi eq, %o, %c3 : i64
      %take0 = arith.ori %ok, %last : i1
      %open = arith.cmpi eq, %acc, %c0 : i64
      %take = arith.andi %take0, %open : i1
      %v = arith.select %take, %b, %acc : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  func.func @test_slab_typed() -> i64 {
    %c0 = arith.constant 0 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c63 = arith.constant 63 : i64
    %c1 = arith.constant 1 : i64
    %task = layout.constant @SLAB_TASK
    %tcp = layout.constant @SLAB_TCP_CONN
    %ts = llvm.call @slab_cache_stat(%task, %c0) : (i64, i64) -> i64
    %tsz = layout.size @task
    %want_ts = func.call @stride(%tsz) : (i64) -> i64
    %e1 = llvm.call @t_expect_eq(%c0, %ts, %want_ts, %c1) : (i64, i64, i64, i64) -> i64
    %cs = llvm.call @slab_cache_stat(%tcp, %c0) : (i64, i64) -> i64
    %csz = layout.size @tcp_conn
    %want_cs = func.call @stride(%csz) : (i64) -> i64
    %c2 = arith.constant 2 : i64
    %e2 = llvm.call @t_expect_eq(%e1, %cs, %want_cs, %c2) : (i64, i64, i64, i64) -> i64
    %sb = func.call @slab_bytes(%want_cs) : (i64) -> i64
    %hdr64 = arith.constant 64 : i64
    %room = arith.subi %sb, %hdr64 : i64
    %perslab = arith.divui %room, %want_cs : i64
    %before = func.call @inuse(%tcp) : (i64) -> i64
    %p = llvm.call @slab_zalloc(%tcp) : (i64) -> !llvm.ptr
    %q = llvm.call @slab_alloc(%tcp) : (i64) -> !llvm.ptr
    %pi = llvm.ptrtoint %p : !llvm.ptr to i64
    %qi = llvm.ptrtoint %q : !llvm.ptr to i64
    %pz = arith.cmpi ne, %pi, %c0 : i64
    %qz = arith.cmpi ne, %qi, %c0 : i64
    %both = arith.andi %pz, %qz : i1
    %c3 = arith.constant 3 : i64
    %e3 = llvm.call @t_expect(%e2, %both, %c3) : (i64, i1, i64) -> i64
    %pa = arith.andi %pi, %c63 : i64
    %qa = arith.andi %qi, %c63 : i64
    %al = arith.ori %pa, %qa : i64
    %e4 = llvm.call @t_expect_eq(%e3, %al, %c0, %c4) : (i64, i64, i64, i64) -> i64
    // slab_zalloc cleared the whole stride.
    %last0 = arith.constant 8 : i64
    %last = arith.subi %csz, %last0 : i64
    %lp = llvm.getelementptr %p[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %lv = llvm.load %lp : !llvm.ptr -> i64
    %e5 = llvm.call @t_expect_eq(%e4, %lv, %c0, %c5) : (i64, i64, i64, i64) -> i64
    %during = func.call @inuse_all(%tcp) : (i64) -> i64
    %used = func.call @inuse(%tcp) : (i64) -> i64
    %two = arith.constant 2 : i64
    %grew = arith.subi %used, %before : i64
    %c6 = arith.constant 6 : i64
    %e6 = llvm.call @t_expect_eq(%e5, %grew, %two, %c6) : (i64, i64, i64, i64) -> i64
    // Three slots and 4096 slab bytes per slab (sampled until the slab
    // count is stable across the reads: other tasks use this cache too).
    %k3 = arith.constant 3 : i64
    %page = arith.constant 4096 : i64
    %ok78:2 = scf.while (%try = %c0, %res = %c0) : (i64, i64) -> (i64, i64) {
      %lim = arith.constant 100 : i64
      %more = arith.cmpi ult, %try, %lim : i64
      %open = arith.cmpi eq, %res, %c0 : i64
      %go = arith.andi %more, %open : i1
      scf.condition(%go) %try, %res : i64, i64
    } do {
    ^bb0(%try: i64, %res: i64):
      %s1 = llvm.call @slab_cache_stat(%tcp, %c4) : (i64, i64) -> i64
      %bytes = llvm.call @slab_cache_stat(%tcp, %c5) : (i64, i64) -> i64
      %fs = llvm.call @slab_cache_stat(%tcp, %k3) : (i64, i64) -> i64
      %out = func.call @inuse_all(%tcp) : (i64) -> i64
      %s2 = llvm.call @slab_cache_stat(%tcp, %c4) : (i64, i64) -> i64
      %stable = arith.cmpi eq, %s1, %s2 : i64
      %per = arith.muli %s1, %sb : i64
      %b_ok = arith.cmpi eq, %bytes, %per : i64
      %cap = arith.muli %s1, %perslab : i64
      %held = arith.addi %fs, %out : i64
      %h_ok = arith.cmpi eq, %held, %cap : i64
      %c7 = arith.constant 7 : i64
      %c8 = arith.constant 8 : i64
      %code = arith.select %b_ok, %c8, %c7 : i64
      %allok = arith.andi %b_ok, %h_ok : i1
      // 1: passed; a failing code only once the reads were stable.
      %pass = arith.constant 1 : i64
      %v0 = arith.select %allok, %pass, %code : i64
      %v = arith.select %stable, %v0, %c0 : i64
      %t1 = arith.addi %try, %c1 : i64
      scf.yield %t1, %v : i64, i64
    }
    %pass = arith.constant 1 : i64
    %passed = arith.cmpi eq, %ok78#1, %pass : i64
    %fcode = arith.constant 7 : i64
    %code78 = arith.select %passed, %c0, %ok78#1 : i64
    %unstable = arith.cmpi eq, %ok78#1, %c0 : i64
    %code2 = arith.select %unstable, %fcode, %code78 : i64
    %e8 = llvm.call @t_expect_eq(%e6, %code2, %c0, %code2) : (i64, i64, i64, i64) -> i64
    // On a failure: slabs, slab bytes, free slots and objects out.
    %bad = arith.cmpi ne, %code2, %c0 : i64
    scf.if %bad {
      %m = llvm.mlir.addressof @m_geo : !llvm.ptr
      %sp = llvm.mlir.addressof @m_sp : !llvm.ptr
      %d1 = llvm.call @slab_cache_stat(%tcp, %c4) : (i64, i64) -> i64
      %d2 = llvm.call @slab_cache_stat(%tcp, %c5) : (i64, i64) -> i64
      %d3 = llvm.call @slab_cache_stat(%tcp, %k3) : (i64, i64) -> i64
      %d4 = func.call @inuse_all(%tcp) : (i64) -> i64
      llvm.call @puts(%m) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d1) : (i64) -> ()
      llvm.call @puts(%sp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d2) : (i64) -> ()
      llvm.call @puts(%sp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d3) : (i64) -> ()
      llvm.call @puts(%sp) : (!llvm.ptr) -> ()
      llvm.call @putu64(%d4) : (i64) -> ()
      %nl = arith.constant 10 : i8
      llvm.call @putc(%nl) : (i8) -> ()
    }
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    llvm.call @free(%q) : (!llvm.ptr) -> ()
    %after = func.call @inuse(%tcp) : (i64) -> i64
    %c9 = arith.constant 9 : i64
    %e9 = llvm.call @t_expect_eq(%e8, %after, %before, %c9) : (i64, i64, i64, i64) -> i64
    return %e9 : i64
  }

  func.func @test_slab_recycle() -> i64 attributes {test.cases = "base,numa"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = arith.constant 63 : i64
    %size = arith.constant 128 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    %fl = native.irq_save
    llvm.call @slab_reclaim() : () -> ()
    %c3 = arith.constant 3 : i64
    %failed = scf.for %step = %c1 to %c3 step %c1 iter_args(%bad = %c0) -> (i64) : i64 {
      %errors = scf.for %i = %c0 to %n step %step iter_args(%err = %bad) -> (i64) : i64 {
        %p = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
        %slot = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %p, %slot : !llvm.ptr, !llvm.ptr
        %has = llvm.icmp "ne" %p, %z : !llvm.ptr
        scf.if %has {
          llvm.store %i, %p : i64, !llvm.ptr
        }
        %v = arith.select %has, %err, %c1 : i64
        scf.yield %v : i64
      }
      %first = arith.cmpi eq, %step, %c1 : i64
      scf.if %first {
        scf.for %i = %c0 to %n step %c2 : i64 {
          %slot = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
          llvm.call @free(%p) : (!llvm.ptr) -> ()
        }
        llvm.call @slab_reclaim() : () -> ()
      }
      scf.yield %errors : i64
    }
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %failed) -> (i64) : i64 {
      %slot = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %p, %z : !llvm.ptr
      %err = scf.if %has -> (i64) {
        %tag = llvm.load %p : !llvm.ptr -> i64
        %ok = arith.cmpi eq, %tag, %i : i64
        %v = arith.select %ok, %acc, %c2 : i64
        scf.yield %v : i64
      } else {
        scf.yield %c1 : i64
      }
      llvm.call @free(%p) : (!llvm.ptr) -> ()
      scf.yield %err : i64
    }
    llvm.call @slab_reclaim() : () -> ()
    native.irq_restore %fl
    return %bad : i64
  }

  // Takes 16 objects of the TCP connection cache and keeps two that share
  // a slab, x to out[0] and y to out[1]; frees the others and returns this
  // CPU's magazines to the slab layer.  False when no two share a slab
  // (out[0] = out[1] then, the only object kept).
  func.func private @guard_pair(%out: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.constant 16 : i64
    %neg1 = arith.constant -1 : i64
    %tcp = layout.constant @SLAB_TCP_CONN
    %csz = layout.size @tcp_conn
    %st = func.call @stride(%csz) : (i64) -> i64
    %sb = func.call @slab_bytes(%st) : (i64) -> i64
    %m0 = arith.subi %sb, %c1 : i64
    %mask = arith.xori %m0, %neg1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %objs = llvm.alloca %n x !llvm.ptr : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %p = llvm.call @slab_alloc(%tcp) : (i64) -> !llvm.ptr
      %sl = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %sl : !llvm.ptr, !llvm.ptr
    }
    // The first pair a < b of objects in one slab, as a * n + b; n * n
    // when none (magazines hand objects out in no particular slab order).
    %nn = arith.muli %n, %n : i64
    %pr = scf.for %a = %c0 to %n step %c1 iter_args(%acc = %nn) -> (i64) : i64 {
      %sa = llvm.getelementptr %objs[%a] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %pa = llvm.load %sa : !llvm.ptr -> !llvm.ptr
      %ai = llvm.ptrtoint %pa : !llvm.ptr to i64
      %as = arith.andi %ai, %mask : i64
      %anz = arith.cmpi ne, %ai, %c0 : i64
      %r = scf.for %b = %c0 to %n step %c1 iter_args(%acc2 = %acc) -> (i64) : i64 {
        %sbp = llvm.getelementptr %objs[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %pb = llvm.load %sbp : !llvm.ptr -> !llvm.ptr
        %bi = llvm.ptrtoint %pb : !llvm.ptr to i64
        %bs = arith.andi %bi, %mask : i64
        %lt = arith.cmpi ult, %a, %b : i64
        %same = arith.cmpi eq, %as, %bs : i64
        %open = arith.cmpi eq, %acc2, %nn : i64
        %t0 = arith.andi %lt, %same : i1
        %t1 = arith.andi %t0, %open : i1
        %take = arith.andi %t1, %anz : i1
        %an = arith.muli %a, %n : i64
        %code = arith.addi %an, %b : i64
        %v = arith.select %take, %code, %acc2 : i64
        scf.yield %v : i64
      }
      scf.yield %r : i64
    }
    %found = arith.cmpi ult, %pr, %nn : i64
    %qa = arith.divui %pr, %n : i64
    %qb = arith.remui %pr, %n : i64
    %ia = arith.select %found, %qa, %c0 : i64
    %ib = arith.select %found, %qb, %c0 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sl = llvm.getelementptr %objs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %sl : !llvm.ptr -> !llvm.ptr
      %ka = arith.cmpi eq, %i, %ia : i64
      %kb = arith.cmpi eq, %i, %ib : i64
      %null = llvm.icmp "eq" %p, %z : !llvm.ptr
      %k0 = arith.ori %ka, %kb : i1
      %skip = arith.ori %k0, %null : i1
      scf.if %skip {
      } else {
        llvm.call @slab_free(%p, %tcp) : (!llvm.ptr, i64) -> ()
      }
    }
    %xsl = llvm.getelementptr %objs[%ia] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %x = llvm.load %xsl : !llvm.ptr -> !llvm.ptr
    %ysl = llvm.getelementptr %objs[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %y = llvm.load %ysl : !llvm.ptr -> !llvm.ptr
    llvm.store %x, %out : !llvm.ptr, !llvm.ptr
    %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %y, %o1 : !llvm.ptr, !llvm.ptr
    llvm.call @slab_reclaim() : () -> ()
    return %found : i1
  }

  // "slab guard: object <x>" (the panic writes it out before its report).
  func.func private @guard_print(%x: !llvm.ptr) {
    %m = llvm.mlir.addressof @m_guard : !llvm.ptr
    llvm.call @puts(%m) : (!llvm.ptr) -> ()
    %xi = llvm.ptrtoint %x : !llvm.ptr to i64
    llvm.call @puthex(%xi) : (i64) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    return
  }

  func.func @test_slab_guard_link() -> i64 attributes {test.cases = "slab-guard"} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %tcp = layout.constant @SLAB_TCP_CONN
    %pair = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %found = func.call @guard_pair(%pair) : (!llvm.ptr) -> i1
    %x = llvm.load %pair : !llvm.ptr -> !llvm.ptr
    cf.cond_br %found, ^corrupt, ^nopair
  ^nopair:
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^corrupt:
    // x alone in this CPU's magazines, then into its slab's free list.
    llvm.call @preempt_disable() : () -> ()
    llvm.call @slab_free(%x, %tcp) : (!llvm.ptr, i64) -> ()
    llvm.call @slab_reclaim() : () -> ()
    llvm.call @preempt_enable() : () -> ()
    func.call @guard_print(%x) : (!llvm.ptr) -> ()
    %junk = arith.constant 4702111234474983745 : i64
    llvm.store %junk, %x : i64, !llvm.ptr
    // Allocate until x is reached: every free object of the cache is taken
    // before a new slab.  Past an undetected corruption the heap cannot be
    // trusted, so nothing is freed on that (failing) path.
    %c0 = arith.constant 0 : i64
    %lim = arith.constant 4096 : i64
    scf.for %i = %c0 to %lim step %c1 : i64 {
      %p = llvm.call @slab_alloc(%tcp) : (i64) -> !llvm.ptr
    }
    return %c2 : i64
  }

  func.func @test_slab_guard_double_free() -> i64 attributes {test.cases = "slab-guard"} {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %tcp = layout.constant @SLAB_TCP_CONN
    %pair = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %found = func.call @guard_pair(%pair) : (!llvm.ptr) -> i1
    %x = llvm.load %pair : !llvm.ptr -> !llvm.ptr
    cf.cond_br %found, ^twice, ^nopair
  ^nopair:
    llvm.call @free(%x) : (!llvm.ptr) -> ()
    return %c1 : i64
  ^twice:
    func.call @guard_print(%x) : (!llvm.ptr) -> ()
    llvm.call @preempt_disable() : () -> ()
    llvm.call @slab_free(%x, %tcp) : (!llvm.ptr, i64) -> ()
    llvm.call @slab_reclaim() : () -> ()
    llvm.call @slab_free(%x, %tcp) : (!llvm.ptr, i64) -> ()
    llvm.call @slab_reclaim() : () -> ()
    llvm.call @preempt_enable() : () -> ()
    return %c2 : i64
  }
}
