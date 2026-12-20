// Memory pressure (spec 7.5): pressure level from the page allocator's free
// count against the RAM in the PVH memory map, and a registry of shrinkers
// that give memory back (the virtio balloon's deflate-on-OOM, caches).
//
// Levels: 0 none (free >= total/8), 1 low (free >= total/16), 2 medium
// (free >= total/32), 3 critical.  The first registration starts the
// monitor task (batch class): every 100 ms it computes the level and, at
// medium or above, calls every shrinker with it.  The shrinkers of one
// reclaim round run in parallel (Linux runs them one after another under
// shrink_slab): the live slots are copied under the registry lock and run
// as one `blocking` work.parallel_for (I/O class), so a balloon deflate
// waiting on its device, a mesh compaction and the cache trims overlap and
// the round takes as long as its slowest shrinker.  The fork is eager
// (sched/pfor.mlir, blocking loops), not lazy splitting: shrinkers block
// (device waits, sleeps), and a lazily split range keeps the iterations
// next to the running one with the blocked worker, so adjacent shrinkers
// ran one after another.  Cost: O(MAX_SHRINKERS) to copy plus one task
// per live shrinker beyond the first.  They still meet on the page
// allocator's per-node locks when they free.
//
//   pressure_total_pages() -> RAM pages (memory map type 1 entries)
//   pressure_level_for(free, total) -> level      pure
//   pressure_level() -> level of the running system
//   pressure_register(fn, ctx) -> 0|-ENOSPC        fn(ctx, level) -> pages
//       released; at most 8 shrinkers
//   pressure_unregister(fn, ctx) -> 0|-ENOENT     removes that shrinker (a
//       driver letting its device go, virtio/balloon.mlir); a call the
//       monitor already started may still be running: its owner waits for
//       it
//   pressure_reclaim(level) -> pages released by all shrinkers
//   pressure_events() -> reclaim rounds run by the monitor
module {
  // MAX_SHRINKERS @shrinker slots.
  llvm.mlir.global internal @shrinkers() {alignment = 8 : i64} : !llvm.array<16 x ptr> {
    %0 = llvm.mlir.zero : !llvm.array<16 x ptr>
    llvm.return %0 : !llvm.array<16 x ptr>
  }
  llvm.mlir.global internal @reg_lock(0 : i32) {alignment = 4 : i64} : i32
  llvm.mlir.global internal @total_pages(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @monitor(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal @events(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external @boot_memmap() : i64
  llvm.mlir.global external @boot_memmap_entries() : i64
  llvm.func @phys_free_pages() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @sched_spawn(!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
  llvm.func @sleep_ns(i64) -> i1

  func.func @pressure_total_pages() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %g = llvm.mlir.addressof @total_pages : !llvm.ptr
    %cached = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %have = arith.cmpi ne, %cached, %c0 : i64
    %r = scf.if %have -> (i64) {
      scf.yield %cached : i64
    } else {
      %mmg = llvm.mlir.addressof @boot_memmap : !llvm.ptr
      %mm = llvm.load %mmg : !llvm.ptr -> i64
      %neg = llvm.mlir.addressof @boot_memmap_entries : !llvm.ptr
      %ne = llvm.load %neg : !llvm.ptr -> i64
      // Entries {u64 base, u64 size, u32 type, u32 reserved}.
      %bytes = scf.for %i = %c0 to %ne step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %mesz_o = layout.size @memmap_entry
      %o = arith.muli %i, %mesz_o : i64
        %ea = arith.addi %mm, %o : i64
        %ep = llvm.inttoptr %ea : i64 to !llvm.ptr
        %sp = layout.addr %ep, @memmap_entry::@size : !llvm.ptr
        %size = llvm.load %sp {alignment = 1 : i64} : !llvm.ptr -> i64
        %tp = layout.addr %ep, @memmap_entry::@type : !llvm.ptr
        %type = llvm.load %tp {alignment = 1 : i64} : !llvm.ptr -> i32
        %one32 = arith.constant 1 : i32
        %ram = arith.cmpi eq, %type, %one32 : i32
        %add = arith.select %ram, %size, %c0 : i64
        %s = arith.addi %acc, %add : i64
        scf.yield %s : i64
      }
      %pages = arith.shrui %bytes, %c12 : i64
      llvm.store %pages, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.yield %pages : i64
    }
    return %r : i64
  }

  func.func @pressure_level_for(%free: i64, %total: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %t8 = arith.shrui %total, %c3 : i64
    %t16 = arith.shrui %total, %c4 : i64
    %t32 = arith.shrui %total, %c5 : i64
    %a = arith.cmpi uge, %free, %t8 : i64
    %b = arith.cmpi uge, %free, %t16 : i64
    %c = arith.cmpi uge, %free, %t32 : i64
    %l3 = arith.select %c, %c2, %c3 : i64
    %l2 = arith.select %b, %c1, %l3 : i64
    %l1 = arith.select %a, %c0, %l2 : i64
    return %l1 : i64
  }

  func.func @pressure_level() -> i64 {
    %free = llvm.call @phys_free_pages() : () -> i64
    %total = func.call @pressure_total_pages() : () -> i64
    %l = func.call @pressure_level_for(%free, %total) : (i64, i64) -> i64
    return %l : i64
  }

  func.func private @slot(%i: i64) -> !llvm.ptr {
    %sz = layout.size @shrinker
    %g = llvm.mlir.addressof @shrinkers : !llvm.ptr
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %g[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Monitor task: reclaim at medium pressure or above, every 100 ms.
  func.func private @monitor_run(%arg: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %period = arith.constant 100000000 : i64
    %true = arith.constant true
    scf.while : () -> () {
      %l = func.call @pressure_level() : () -> i64
      %high = arith.cmpi sge, %l, %c2 : i64
      scf.if %high {
        %n = func.call @pressure_reclaim(%l) : (i64) -> i64
        %ge = llvm.mlir.addressof @events : !llvm.ptr
        %old = llvm.atomicrmw add %ge, %c1 acq_rel {alignment = 8 : i64} : !llvm.ptr, i64
      }
      %s = llvm.call @sleep_ns(%period) : (i64) -> i1
      scf.condition(%true)
    } do {
      scf.yield
    }
    return %c0 : i64
  }

  func.func @pressure_register(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nmax = layout.constant @MAX_SHRINKERS
    %neg = arith.constant -1 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lk1 = llvm.mlir.addressof @reg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk1) : (!llvm.ptr) -> i64
    %free = scf.for %i = %c0 to %nmax step %c1 iter_args(%acc = %neg) -> (i64) : i64 {
      %p = func.call @slot(%i) : (i64) -> !llvm.ptr
      %f = layout.load %p, @shrinker::@fn : !llvm.ptr -> !llvm.ptr
      %empty = llvm.icmp "eq" %f, %null : !llvm.ptr
      %first = arith.cmpi slt, %acc, %c0 : i64
      %take = arith.andi %empty, %first : i1
      %x = arith.select %take, %i, %acc : i64
      scf.yield %x : i64
    }
    %found = arith.cmpi sge, %free, %c0 : i64
    scf.if %found {
      %p = func.call @slot(%free) : (i64) -> !llvm.ptr
      %cp = layout.addr %p, @shrinker::@ctx : !llvm.ptr
      llvm.store %ctx, %cp : !llvm.ptr, !llvm.ptr
      layout.store %fn, %p, @shrinker::@fn atomic release : !llvm.ptr, !llvm.ptr
    }
    %gm = llvm.mlir.addressof @monitor : !llvm.ptr
    %started = llvm.load %gm : !llvm.ptr -> i64
    %fresh = arith.cmpi eq, %started, %c0 : i64
    %spawn = arith.andi %found, %fresh : i1
    scf.if %spawn {
      llvm.store %c1, %gm : i64, !llvm.ptr
    }
    %lk4 = llvm.mlir.addressof @reg_lock : !llvm.ptr
    llvm.call @spin_unlock_irqrestore(%lk4, %fl) : (!llvm.ptr, i64) -> ()
    scf.if %spawn {
      %mp = work.fn_addr @monitor_run
      %batch = arith.constant 2 : i32
      %t = llvm.call @sched_spawn(%mp, %null, %batch) : (!llvm.ptr, !llvm.ptr, i32) -> !llvm.ptr
    }
    %r = arith.select %found, %c0, %enospc : i64
    return %r : i64
  }

  func.func @pressure_unregister(%fn: !llvm.ptr, %ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nmax = layout.constant @MAX_SHRINKERS
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %lk = llvm.mlir.addressof @reg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %found = scf.for %i = %c0 to %nmax step %c1 iter_args(%acc = %enoent) -> (i64) : i64 {
      %p = func.call @slot(%i) : (i64) -> !llvm.ptr
      %f = layout.load %p, @shrinker::@fn : !llvm.ptr -> !llvm.ptr
      %cp = layout.addr %p, @shrinker::@ctx : !llvm.ptr
      %c = llvm.load %cp : !llvm.ptr -> !llvm.ptr
      %samef = llvm.icmp "eq" %f, %fn : !llvm.ptr
      %samec = llvm.icmp "eq" %c, %ctx : !llvm.ptr
      %first = arith.cmpi ne, %acc, %c0 : i64
      %m0 = arith.andi %samef, %samec : i1
      %hit = arith.andi %m0, %first : i1
      scf.if %hit {
        layout.store %null, %p, @shrinker::@fn atomic release : !llvm.ptr, !llvm.ptr
      }
      %x = arith.select %hit, %c0, %acc : i64
      scf.yield %x : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    return %found : i64
  }

  // One shrinker call of a reclaim round; records the pages it released
  // in its job.
  func.func private @shrink_job_run(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = layout.load %j, @shrink_job::@fn : !llvm.ptr -> !llvm.ptr
    %c = layout.load %j, @shrink_job::@ctx : !llvm.ptr -> !llvm.ptr
    %lv = layout.load %j, @shrink_job::@level : !llvm.ptr -> i64
    %got = llvm.call %f(%c, %lv) : !llvm.ptr, (!llvm.ptr, i64) -> i64
    %pos = arith.maxsi %got, %c0 : i64
    layout.store %pos, %j, @shrink_job::@released : i64, !llvm.ptr
    return %c0 : i64
  }

  // Shrinkers run without the registry lock (they may block): the live
  // slots are copied under it into jobs on this stack, then run as one
  // blocking work.parallel_for (eager workers, this task among them).
  func.func @pressure_reclaim(%level: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nmax = layout.constant @MAX_SHRINKERS
    %null = llvm.mlir.zero : !llvm.ptr
    %jsz = layout.size @shrink_job
    %bytes = arith.muli %nmax, %jsz : i64
    %jobs = llvm.alloca %bytes x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lk = llvm.mlir.addressof @reg_lock : !llvm.ptr
    %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
    %k = scf.for %i = %c0 to %nmax step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %p = func.call @slot(%i) : (i64) -> !llvm.ptr
      %f = layout.load %p, @shrinker::@fn : !llvm.ptr -> !llvm.ptr
      %c = layout.load %p, @shrinker::@ctx : !llvm.ptr -> !llvm.ptr
      %live = llvm.icmp "ne" %f, %null : !llvm.ptr
      %next = scf.if %live -> (i64) {
        %off = arith.muli %acc, %jsz : i64
        %j = llvm.getelementptr %jobs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %f, %j, @shrink_job::@fn : !llvm.ptr, !llvm.ptr
        layout.store %c, %j, @shrink_job::@ctx : !llvm.ptr, !llvm.ptr
        layout.store %level, %j, @shrink_job::@level : i64, !llvm.ptr
        layout.store %c0, %j, @shrink_job::@released : i64, !llvm.ptr
        %a1 = arith.addi %acc, %c1 : i64
        scf.yield %a1 : i64
      } else {
        scf.yield %acc : i64
      }
      scf.yield %next : i64
    }
    llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    work.parallel_for %c0 to %k grain %c1 class io blocking {
    ^bb0(%i: i64):
      %off = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = func.call @shrink_job_run(%j) : (!llvm.ptr) -> i64
      work.parallel_yield
    }
    %total = scf.for %i = %c0 to %k step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %off = arith.muli %i, %jsz : i64
      %j = llvm.getelementptr %jobs[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %n = layout.load %j, @shrink_job::@released : !llvm.ptr -> i64
      %s = arith.addi %acc, %n : i64
      scf.yield %s : i64
    }
    return %total : i64
  }

  func.func @pressure_events() -> i64 {
    %ge = llvm.mlir.addressof @events : !llvm.ptr
    %n = llvm.load %ge atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    return %n : i64
  }
}
