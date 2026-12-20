// Joint storage controller (spec §15.6): a slow feedback loop, run by the
// store's maintenance task (store/store_sb.mlir: st_ctl_tick every 20 ms;
// the first tick after mount takes the baseline, then a step runs at the
// first tick at least @CTL_PERIOD_NS, 1 s, of monotonic time after the
// last, however long the maintenance work between ticks took), that sets
// four coupled knobs from measured behaviour instead of fixed constants:
//   1. chunk cache capacity (cache_set_capacity) by marginal utility.  The
//      cache's ghost rings (store/cache.mlir) hold the last capacity
//      evicted keys of each shard, so ghost hits are the hits a cache twice
//      as large would add: one point of the miss-ratio curve, as SHARDS
//      samples it (Waldspurger, Park, Garthwaite, Ahmad, "Efficient MRC
//      Construction with SHARDS", FAST 2015) and as ARC's ghost lists
//      steer it (Megiddo, Modha, FAST 2003).  The gain of growing is ghost
//      hits x miss latency (device read + decode per load, measured by
//      store/extent.mlir); hill climbing (the adaptive W-TinyLFU climber of
//      Einziger, Eytan, Friedman, Manes, "Adaptive Software Cache
//      Management", Middleware 2018) grows the capacity by 1/4 after two
//      steps whose gain exceeds 1% of wall time while there is no memory
//      pressure, and returns 1/8 toward the first step's capacity after
//      eight steps with a gain below 0.1%; at most 8x that floor.  Steps
//      without device loads measure nothing and leave it alone;
//   2. compression parallelism (st_compress_width, read by compressing
//      code: the cleaner's recompression passes, store/cleaner.mlir, and
//      the parallel chunk encoder) from CPU pressure: the run-queue delay
//      summed over CPUs per CPU and second (the scheduler's qdelay, the
//      PSI "some" signal of Linux): halved above 25%, one more (up to the
//      CPU count) below 5%;
//   3. the store device's read-ahead window limit (blk_set_ra_max) from
//      read-ahead effectiveness: halved when fewer than 1/4 of the
//      prefetches were hit, doubled (up to the read-ahead buffer) above
//      3/4, judged once at least 8 prefetches happened;
//   4. the device's queue depth limit (blk_set_depth) by Little's law
//      (spec §15.4): twice the commands in flight that the measured
//      command rate R and per-load device latency L imply (R x L), at
//      least 4, at most the queue's command slots.
// Every step stores its inputs and decisions in @store::@ctl
// (guest/layout/hint.mlir @store_ctl).
//
//   st_ctl_tick(st)                   maintenance tick
//   st_compress_width(st) -> 1..CPUs  parallel compression width
//   st_ctl_stat(st, k) -> 0 steps, 1 cache capacity set (chunks), 2
//       compression width, 3 read-ahead limit (sectors), 4 queue depth,
//       5 miss latency (ns per load), 6 ghost gain (ns per step), 7 CPU
//       pressure (permille) | -EINVAL
// Complexity: a tick O(1); a step O(CPUs) plus the cache resize when the
// capacity changes (O(entries)).
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.func @monotonic_ns() -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @cache_set_capacity(i64) -> i64
  llvm.func @cache_tick(i64) -> i64
  llvm.func @extent_stat(i64) -> i64
  llvm.func @sched_cpu_stat(i64, i64) -> i64
  llvm.func @pressure_level() -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_set_ra_max(!llvm.ptr, i64) -> i64
  llvm.func @blk_set_depth(!llvm.ptr, i64) -> i64

  func.func private @ncpus() -> i64 {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @cpu_count : !llvm.ptr
    %n = llvm.load %g : !llvm.ptr -> i64
    %r = arith.maxui %n, %c1 : i64
    return %r : i64
  }
  // Run-queue delay summed over every CPU (ns).
  func.func private @qdelay_sum() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %n = func.call @ncpus() : () -> i64
    %s = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.call @sched_cpu_stat(%i, %c2) : (i64, i64) -> i64
      %pos = arith.cmpi sgt, %q, %c0 : i64
      %v = arith.select %pos, %q, %c0 : i64
      %a = arith.addi %acc, %v : i64
      scf.yield %a : i64
    }
    return %s : i64
  }
  // b - a, 0 when the counter went backwards (a reset).
  func.func private @delta(%b: i64, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %up = arith.cmpi uge, %b, %a : i64
    %d = arith.subi %b, %a : i64
    %r = arith.select %up, %d, %c0 : i64
    return %r : i64
  }

  // 1. Cache capacity by ghost-hit marginal utility.
  func.func private @step_cache(%c: !llvm.ptr, %dt: i64, %dg: i64, %dl: i64, %dn: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %cm1 = arith.constant -1 : i64
    %cm8 = arith.constant -8 : i64
    %loaded = arith.cmpi ne, %dl, %c0 : i64
    scf.if %loaded {
      %lat = arith.divui %dn, %dl : i64
      layout.store %lat, %c, @store_ctl::@lat : i64, !llvm.ptr
      %gain = arith.muli %dg, %lat : i64
      layout.store %gain, %c, @store_ctl::@gain : i64, !llvm.ptr
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      %floor = layout.load %c, @store_ctl::@floor : !llvm.ptr -> i64
      %pl = llvm.call @pressure_level() : () -> i64
      %calm = arith.cmpi eq, %pl, %c0 : i64
      %g100 = arith.muli %gain, %c100 : i64
      %g1000 = arith.muli %gain, %c1000 : i64
      %max = arith.muli %floor, %c8 : i64
      %room = arith.cmpi ult, %cap, %max : i64
      %worth = arith.cmpi ugt, %g100, %dt : i64
      %w0 = arith.andi %worth, %calm : i1
      %up = arith.andi %w0, %room : i1
      %idle = arith.cmpi ult, %g1000, %dt : i64
      %above = arith.cmpi ugt, %cap, %floor : i64
      %down = arith.andi %idle, %above : i1
      // Streak: > 0 steps voting grow, < 0 steps voting shrink.
      %st = layout.load %c, @store_ctl::@streak : !llvm.ptr -> i64
      %pos = arith.cmpi sgt, %st, %c0 : i64
      %neg = arith.cmpi slt, %st, %c0 : i64
      %sp = arith.addi %st, %c1 : i64
      %sn = arith.subi %st, %c1 : i64
      %gs = arith.select %pos, %sp, %c1 : i64
      %ss2 = arith.select %neg, %sn, %cm1 : i64
      %s1 = arith.select %down, %ss2, %c0 : i64
      %s2 = arith.select %up, %gs, %s1 : i64
      %grow = arith.cmpi sge, %s2, %c2 : i64
      %shrink = arith.cmpi sle, %s2, %cm8 : i64
      %q4 = arith.divui %cap, %c4 : i64
      %bigger0 = arith.addi %cap, %q4 : i64
      %bigger = arith.minui %bigger0, %max : i64
      %c7cap = arith.muli %cap, %c7 : i64
      %s8 = arith.divui %c7cap, %c8 : i64
      %smaller = arith.maxui %s8, %floor : i64
      %t1 = arith.select %shrink, %smaller, %cap : i64
      %target = arith.select %grow, %bigger, %t1 : i64
      %act = arith.ori %grow, %shrink : i1
      %s3 = arith.select %act, %c0, %s2 : i64
      layout.store %s3, %c, @store_ctl::@streak : i64, !llvm.ptr
      %change = arith.cmpi ne, %target, %cap : i64
      scf.if %change {
        %r = llvm.call @cache_set_capacity(%target) : (i64) -> i64
        %ok = arith.cmpi eq, %r, %c0 : i64
        scf.if %ok {
          layout.store %target, %c, @store_ctl::@target : i64, !llvm.ptr
        }
      }
    }
    return
  }

  // 2. Compression width from CPU pressure.
  func.func private @step_width(%c: !llvm.ptr, %dt: i64, %dq: i64) {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c50 = arith.constant 50 : i64
    %c250 = arith.constant 250 : i64
    %c1000 = arith.constant 1000 : i64
    %n = func.call @ncpus() : () -> i64
    %den = arith.muli %dt, %n : i64
    %q1000 = arith.muli %dq, %c1000 : i64
    %cpu = arith.divui %q1000, %den : i64
    layout.store %cpu, %c, @store_ctl::@cpu : i64, !llvm.ptr
    %w = layout.load %c, @store_ctl::@width : !llvm.ptr -> i64
    %busy = arith.cmpi ugt, %cpu, %c250 : i64
    %free = arith.cmpi ult, %cpu, %c50 : i64
    %half0 = arith.divui %w, %c2 : i64
    %half = arith.maxui %half0, %c1 : i64
    %more0 = arith.addi %w, %c1 : i64
    %more = arith.minui %more0, %n : i64
    %w1 = arith.select %free, %more, %w : i64
    %w2 = arith.select %busy, %half, %w1 : i64
    layout.store %w2, %c, @store_ctl::@width atomic monotonic : i64, !llvm.ptr
    return
  }

  // 3-4. Read-ahead limit and queue depth of the store device.
  func.func private @step_dev(%c: !llvm.ptr, %dev: !llvm.ptr, %dt: i64, %dl: i64, %dn: i64, %dc: i64, %drh: i64, %drp: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %enough = arith.cmpi uge, %drp, %c8 : i64
    scf.if %enough {
      %ra = layout.load %c, @store_ctl::@ra_max : !llvm.ptr -> i64
      %h4 = arith.muli %drh, %c4 : i64
      %p3 = arith.muli %drp, %c3 : i64
      %waste = arith.cmpi ult, %h4, %drp : i64
      %good = arith.cmpi uge, %h4, %p3 : i64
      %half = arith.divui %ra, %c2 : i64
      %dbl = arith.muli %ra, %c2 : i64
      %r1 = arith.select %good, %dbl, %ra : i64
      %r2 = arith.select %waste, %half, %r1 : i64
      %set = llvm.call @blk_set_ra_max(%dev, %r2) : (!llvm.ptr, i64) -> i64
      layout.store %set, %c, @store_ctl::@ra_max : i64, !llvm.ptr
    }
    %l = arith.cmpi ne, %dl, %c0 : i64
    %k = arith.cmpi ne, %dc, %c0 : i64
    %both = arith.andi %l, %k : i1
    scf.if %both {
      // In flight = R x L = (dc / dt) x (dn / dl); twice that, rounded up.
      %lat = arith.divui %dn, %dl : i64
      %work = arith.muli %dc, %lat : i64
      %dtm1 = arith.subi %dt, %c1 : i64
      %wr = arith.addi %work, %dtm1 : i64
      %fl = arith.divui %wr, %dt : i64
      %d2 = arith.muli %fl, %c2 : i64
      %d = arith.maxui %d2, %c4 : i64
      %set = llvm.call @blk_set_depth(%dev, %d) : (!llvm.ptr, i64) -> i64
      layout.store %set, %c, @store_ctl::@depth : i64, !llvm.ptr
    }
    return
  }

  func.func private @ctl_step(%s: !llvm.ptr, %c: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %big = arith.constant 4611686018427387904 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %now = llvm.call @monotonic_ns() : () -> i64
    %dev = layout.load %s, @store::@dev : !llvm.ptr -> !llvm.ptr
    %hasdev = llvm.icmp "ne" %dev, %null : !llvm.ptr
    %g = llvm.call @cache_stat(%c11) : (i64) -> i64
    %ld = llvm.call @extent_stat(%c0) : (i64) -> i64
    %dn = llvm.call @extent_stat(%c2) : (i64) -> i64
    %q = func.call @qdelay_sum() : () -> i64
    %cm:3 = scf.if %hasdev -> (i64, i64, i64) {
      %a = llvm.call @blk_stat(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %b = llvm.call @blk_stat(%dev, %c3) : (!llvm.ptr, i64) -> i64
      %d = llvm.call @blk_stat(%dev, %c4) : (!llvm.ptr, i64) -> i64
      scf.yield %a, %b, %d : i64, i64, i64
    } else {
      scf.yield %c0, %c0, %c0 : i64, i64, i64
    }
    %last = layout.load %c, @store_ctl::@t_last : !llvm.ptr -> i64
    %first = arith.cmpi eq, %last, %c0 : i64
    scf.if %first {
      // Initial knobs: what the devices and the cache start with.
      %cap = llvm.call @cache_stat(%c6) : (i64) -> i64
      layout.store %cap, %c, @store_ctl::@floor : i64, !llvm.ptr
      layout.store %cap, %c, @store_ctl::@target : i64, !llvm.ptr
      %n = func.call @ncpus() : () -> i64
      layout.store %n, %c, @store_ctl::@width atomic monotonic : i64, !llvm.ptr
      scf.if %hasdev {
        %ra = llvm.call @blk_set_ra_max(%dev, %big) : (!llvm.ptr, i64) -> i64
        layout.store %ra, %c, @store_ctl::@ra_max : i64, !llvm.ptr
        %dp = llvm.call @blk_set_depth(%dev, %big) : (!llvm.ptr, i64) -> i64
        layout.store %dp, %c, @store_ctl::@depth : i64, !llvm.ptr
      }
    } else {
      %dt0 = arith.subi %now, %last : i64
      %dt = arith.maxui %dt0, %c1 : i64
      %pg = layout.load %c, @store_ctl::@ghits : !llvm.ptr -> i64
      %pl = layout.load %c, @store_ctl::@loads : !llvm.ptr -> i64
      %pn = layout.load %c, @store_ctl::@dev_ns : !llvm.ptr -> i64
      %pq = layout.load %c, @store_ctl::@qdelay : !llvm.ptr -> i64
      %pc = layout.load %c, @store_ctl::@cmds : !llvm.ptr -> i64
      %ph = layout.load %c, @store_ctl::@ra_hits : !llvm.ptr -> i64
      %pp = layout.load %c, @store_ctl::@ra_pf : !llvm.ptr -> i64
      %dg = func.call @delta(%g, %pg) : (i64, i64) -> i64
      %dl = func.call @delta(%ld, %pl) : (i64, i64) -> i64
      %ddn = func.call @delta(%dn, %pn) : (i64, i64) -> i64
      %dq = func.call @delta(%q, %pq) : (i64, i64) -> i64
      %dc = func.call @delta(%cm#0, %pc) : (i64, i64) -> i64
      %drh = func.call @delta(%cm#1, %ph) : (i64, i64) -> i64
      %drp = func.call @delta(%cm#2, %pp) : (i64, i64) -> i64
      func.call @step_cache(%c, %dt, %dg, %dl, %ddn) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      func.call @step_width(%c, %dt, %dq) : (!llvm.ptr, i64, i64) -> ()
      scf.if %hasdev {
        func.call @step_dev(%c, %dev, %dt, %dl, %ddn, %dc, %drh, %drp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i64) -> ()
      }
      %sp = layout.load %c, @store_ctl::@steps : !llvm.ptr -> i64
      %sp1 = arith.addi %sp, %c1 : i64
      layout.store %sp1, %c, @store_ctl::@steps : i64, !llvm.ptr
    }
    layout.store %g, %c, @store_ctl::@ghits : i64, !llvm.ptr
    layout.store %ld, %c, @store_ctl::@loads : i64, !llvm.ptr
    layout.store %dn, %c, @store_ctl::@dev_ns : i64, !llvm.ptr
    layout.store %q, %c, @store_ctl::@qdelay : i64, !llvm.ptr
    layout.store %cm#0, %c, @store_ctl::@cmds : i64, !llvm.ptr
    layout.store %cm#1, %c, @store_ctl::@ra_hits : i64, !llvm.ptr
    layout.store %cm#2, %c, @store_ctl::@ra_pf : i64, !llvm.ptr
    layout.store %now, %c, @store_ctl::@t_last : i64, !llvm.ptr
    // Pins that ended.
    %x = llvm.call @cache_tick(%now) : (i64) -> i64
    return
  }

  func.func @st_ctl_tick(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %kp = layout.constant @CTL_PERIOD_NS
    %c = layout.addr %s, @store::@ctl : !llvm.ptr
    %last = layout.load %c, @store_ctl::@t_last : !llvm.ptr -> i64
    %now = llvm.call @monotonic_ns() : () -> i64
    %el = arith.subi %now, %last : i64
    %first = arith.cmpi eq, %last, %c0 : i64
    %late = arith.cmpi uge, %el, %kp : i64
    %due = arith.ori %first, %late : i1
    scf.if %due {
      func.call @ctl_step(%s, %c) : (!llvm.ptr, !llvm.ptr) -> ()
    }
    return
  }

  func.func @st_compress_width(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c = layout.addr %s, @store::@ctl : !llvm.ptr
    %w = layout.load %c, @store_ctl::@width atomic monotonic : !llvm.ptr -> i64
    %unset = arith.cmpi eq, %w, %c0 : i64
    %r = scf.if %unset -> (i64) {
      %n = func.call @ncpus() : () -> i64
      scf.yield %n : i64
    } else {
      scf.yield %w : i64
    }
    return %r : i64
  }

  func.func @st_ctl_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c7 = arith.constant 7 : i64
    %einval = arith.constant -22 : i64
    %c = layout.addr %s, @store::@ctl : !llvm.ptr
    %ok = arith.cmpi ule, %k, %c7 : i64
    %r = scf.if %ok -> (i64) {
      %ki = arith.index_cast %k : i64 to index
      %v = scf.index_switch %ki -> i64
      case 0 {
        %x = layout.load %c, @store_ctl::@steps : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 1 {
        %x = layout.load %c, @store_ctl::@target : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 2 {
        %x = func.call @st_compress_width(%s) : (!llvm.ptr) -> i64
        scf.yield %x : i64
      }
      case 3 {
        %x = layout.load %c, @store_ctl::@ra_max : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 4 {
        %x = layout.load %c, @store_ctl::@depth : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 5 {
        %x = layout.load %c, @store_ctl::@lat : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      case 6 {
        %x = layout.load %c, @store_ctl::@gain : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      default {
        %x = layout.load %c, @store_ctl::@cpu : !llvm.ptr -> i64
        scf.yield %x : i64
      }
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
