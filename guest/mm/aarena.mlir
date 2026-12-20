// Asynchronous arenas (spec 1.4, 33.3, 33.5): planned scratch whose
// lifetime is a piece of asynchronous work, not a lexical scope.
//
// The task arenas of mm/arena.mlir belong to one task and are released
// to a mark by that task.  Work that fans out (tile children, device
// requests, a writer that drains results in order) needs scratch that
// outlives the task that set it up and is released by whichever party
// finishes last, with a bound on how many such pieces run at once.
//
// A plan describes one piece's buffers: n buffers with sizes and live
// intervals [from, to] over the piece's steps.  Buffers whose intervals
// are disjoint share bytes: offsets come from greedy-by-size placement
// (each buffer, largest first, at the lowest 64-byte aligned offset that
// overlaps no already placed buffer whose interval intersects its own;
// Y. Pisarchyk and J. Lee, "Efficient Memory Management for Deep Neural
// Net Inference", arXiv:2001.03288, 2020, the strategy of TensorFlow
// Lite's arena planner), O(n^2) at plan time.  The plan owns K
// instances of that size in one allocation (spec 33.5: K reusable plan
// instances bound pipeline concurrency without making it serial).
//
// Lifetime: aa_acquire takes a free instance, blocking while all K are in
// use (backpressure on the producer: the scarce resource is memory); the
// instance then belongs to the asynchronous work, not to the acquiring
// task: whichever task finishes with it (aa_drop, from any task) returns
// it and wakes a blocked acquirer.  aa_cancel fails waiting and later
// acquisitions with -ECANCELED (job cancellation) while instances in use
// stay valid until they are dropped.  The free set is one atomic
// word (bit i: instance i), so acquire and drop take no lock.
//
// Costs: aa_acquire / aa_drop O(1) plus a block; memory K x the
// planned size, against K x the sum of the buffer sizes unplanned
// (aa_stat 0 and 1).
//
//   aa_plan_new(n, sizes, from, to, k) -> plan | null    i64 arrays of n
//       (1..AA_MAX_BUFS), k in 1..AA_MAX_INST; null for bad arguments or
//       no memory
//   aa_acquire(plan) -> instance | -ECANCELED
//   aa_buf(plan, inst, i) -> buffer i of the instance
//   aa_drop(plan, inst)        returns the instance
//   aa_cancel(plan)
//   aa_plan_free(plan)         every instance returned
//   aa_stat(plan, k) -> 0 bytes per instance, 1 sum of buffer sizes,
//       2 most instances in use at once, 3 acquisitions that waited
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)

  func.func private @ld(%a: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %a[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func @aa_plan_new(%n: i64, %sizes: !llvm.ptr, %from: !llvm.ptr, %to: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %m64 = arith.constant -64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %maxb = layout.constant @AA_MAX_BUFS
    %maxk = layout.constant @AA_MAX_INST
    %nb0 = arith.cmpi ult, %n, %c1 : i64
    %nb1 = arith.cmpi ugt, %n, %maxb : i64
    %kb0 = arith.cmpi ult, %k, %c1 : i64
    %kb1 = arith.cmpi ugt, %k, %maxk : i64
    %b0 = arith.ori %nb0, %nb1 : i1
    %b1 = arith.ori %kb0, %kb1 : i1
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^ret(%z : !llvm.ptr), ^alloc
  ^alloc:
    %psz = layout.size @aa_plan
    %p = llvm.call @alloc_zeroed(%psz) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %p, %z : !llvm.ptr
    cf.cond_br %oom, ^ret(%z : !llvm.ptr), ^place
  ^place:
    // Greedy by size: repeatedly the largest unplaced buffer, at the
    // lowest aligned offset clear of every placed, overlapping buffer.
    %placed = llvm.alloca %n x i64 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pp = llvm.getelementptr %placed[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %pp : i64, !llvm.ptr
    }
    %total = scf.for %round = %c0 to %n step %c1 iter_args(%top = %c0) -> (i64) : i64 {
      // The largest unplaced buffer (ties: lowest index).
      %pick:2 = scf.for %i = %c0 to %n step %c1 iter_args(%bi = %c0, %bs = %c0) -> (i64, i64) : i64 {
        %pl = func.call @ld(%placed, %i) : (!llvm.ptr, i64) -> i64
        %free = arith.cmpi eq, %pl, %c0 : i64
        %s = func.call @ld(%sizes, %i) : (!llvm.ptr, i64) -> i64
        %s1 = arith.addi %s, %c1 : i64
        %larger = arith.cmpi ugt, %s1, %bs : i64
        %take = arith.andi %free, %larger : i1
        %nbi = arith.select %take, %i, %bi : i64
        %nbs = arith.select %take, %s1, %bs : i64
        scf.yield %nbi, %nbs : i64, i64
      }
      %bsz0 = func.call @ld(%sizes, %pick#0) : (!llvm.ptr, i64) -> i64
      %bsz1 = arith.addi %bsz0, %c63 : i64
      %bsz = arith.andi %bsz1, %m64 : i64
      %bf = func.call @ld(%from, %pick#0) : (!llvm.ptr, i64) -> i64
      %bt = func.call @ld(%to, %pick#0) : (!llvm.ptr, i64) -> i64
      // Lowest offset: retry from the end of every conflicting buffer
      // until a pass finds none (at most n passes).
      %off = scf.while (%o = %c0, %moved = %c1) : (i64, i64) -> i64 {
        %again = arith.cmpi ne, %moved, %c0 : i64
        scf.condition(%again) %o : i64
      } do {
      ^bb0(%o: i64):
        %r:2 = scf.for %j = %c0 to %n step %c1 iter_args(%oo = %o, %mv = %c0) -> (i64, i64) : i64 {
          %pl = func.call @ld(%placed, %j) : (!llvm.ptr, i64) -> i64
          %isp = arith.cmpi ne, %pl, %c0 : i64
          %jf = func.call @ld(%from, %j) : (!llvm.ptr, i64) -> i64
          %jt = func.call @ld(%to, %j) : (!llvm.ptr, i64) -> i64
          %t0 = arith.cmpi ule, %jf, %bt : i64
          %t1 = arith.cmpi ule, %bf, %jt : i64
          %live = arith.andi %t0, %t1 : i1
          %jo = layout.load %p, @aa_plan::@off[%j] : !llvm.ptr -> i64
          %jl = layout.load %p, @aa_plan::@len[%j] : !llvm.ptr -> i64
          %je = arith.addi %jo, %jl : i64
          %oe = arith.addi %oo, %bsz : i64
          %s0 = arith.cmpi ult, %jo, %oe : i64
          %s1 = arith.cmpi ult, %oo, %je : i64
          %space = arith.andi %s0, %s1 : i1
          %c0x = arith.andi %isp, %live : i1
          %clash = arith.andi %c0x, %space : i1
          %no = arith.select %clash, %je, %oo : i64
          %nm = arith.select %clash, %c1, %mv : i64
          scf.yield %no, %nm : i64, i64
        }
        scf.yield %r#0, %r#1 : i64, i64
      }
      layout.store %off, %p, @aa_plan::@off[%pick#0] : i64, !llvm.ptr
      layout.store %bsz, %p, @aa_plan::@len[%pick#0] : i64, !llvm.ptr
      %pb = llvm.getelementptr %placed[%pick#0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c1, %pb : i64, !llvm.ptr
      %end = arith.addi %off, %bsz : i64
      %ntop = arith.maxui %top, %end : i64
      scf.yield %ntop : i64
    }
    %isz = arith.maxui %total, %c1 : i64
    %all = arith.muli %isz, %k : i64
    %base = llvm.call @alloc(%all) : (i64) -> !llvm.ptr
    %boom = llvm.icmp "eq" %base, %z : !llvm.ptr
    cf.cond_br %boom, ^nomem(%p : !llvm.ptr), ^fill(%isz, %base : i64, !llvm.ptr)
  ^nomem(%pf: !llvm.ptr):
    llvm.call @free(%pf) : (!llvm.ptr) -> ()
    cf.br ^ret(%z : !llvm.ptr)
  ^fill(%sz: i64, %bp: !llvm.ptr):
    layout.store %n, %p, @aa_plan::@nbufs : i64, !llvm.ptr
    layout.store %k, %p, @aa_plan::@k : i64, !llvm.ptr
    layout.store %sz, %p, @aa_plan::@size : i64, !llvm.ptr
    layout.store %bp, %p, @aa_plan::@base : !llvm.ptr, !llvm.ptr
    %one = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %full = arith.cmpi eq, %k, %c64 : i64
    %sh = arith.shli %one, %k : i64
    %m = arith.subi %sh, %one : i64
    %ones = arith.constant -1 : i64
    %mask = arith.select %full, %ones, %m : i64
    layout.store %mask, %p, @aa_plan::@free : i64, !llvm.ptr
    %w = layout.addr %p, @aa_plan::@space : !llvm.ptr
    llvm.call @wait_init(%w) : (!llvm.ptr) -> ()
    cf.br ^ret(%p : !llvm.ptr)
  ^ret(%r: !llvm.ptr):
    return %r : !llvm.ptr
  }

  // Takes a free instance: its index, or -1 when none is free.
  func.func private @take(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %none = arith.constant -1 : i64
    %true = arith.constant true
    %fp = layout.addr %p, @aa_plan::@free : !llvm.ptr
    %m0 = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
    %r:2 = scf.while (%m = %m0) : (i64) -> (i64, i64) {
      %empty = arith.cmpi eq, %m, %c0 : i64
      %res:2 = scf.if %empty -> (i1, i64) {
        %f = arith.constant false
        scf.yield %f, %none : i1, i64
      } else {
        %i = math.cttz %m : i64
        %bit = arith.shli %c1, %i : i64
        %nb = arith.xori %bit, %none : i64
        %nm = arith.andi %m, %nb : i64
        %pair = llvm.cmpxchg %fp, %m, %nm acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, i64
        %ok = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        %cur = llvm.extractvalue %pair[0] : !llvm.struct<(i64, i1)>
        %lost = arith.xori %ok, %true : i1
        %out = arith.select %ok, %i, %cur : i64
        scf.yield %lost, %out : i1, i64
      }
      scf.condition(%res#0) %res#1, %res#1 : i64, i64
    } do {
    ^bb0(%cur: i64, %unused: i64):
      scf.yield %cur : i64
    }
    return %r#0 : i64
  }

  func.func @aa_acquire(%p: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %none = arith.constant -1 : i64
    %ecanceled = arith.constant -125 : i64
    %w = layout.addr %p, @aa_plan::@space : !llvm.ptr
    %first = func.call @take(%p) : (!llvm.ptr) -> i64
    %got0 = arith.cmpi sge, %first, %c0 : i64
    %r = scf.if %got0 -> (i64) {
      scf.yield %first : i64
    } else {
      %wp = layout.addr %p, @aa_plan::@waits : !llvm.ptr
      %o = llvm.atomicrmw add %wp, %c1 monotonic : !llvm.ptr, i64
      // Re-arm, re-check, then block: a drop between the check and the
      // block signals the re-armed object.  Blocked acquirers queue on the
      // gate mutex, so the object has one waiter and a re-arm never erases
      // another waiter's signal.
      %gate = layout.addr %p, @aa_plan::@gate : !llvm.ptr
      llvm.call @mutex_lock(%gate) : (!llvm.ptr) -> ()
      %res = scf.while (%i = %none) : (i64) -> i64 {
        %cx = layout.load %p, @aa_plan::@cancelled atomic acquire : !llvm.ptr -> i64
        %cancel = arith.cmpi ne, %cx, %c0 : i64
        %have = arith.cmpi sge, %i, %c0 : i64
        %stop = arith.ori %cancel, %have : i1
        %out = arith.select %have, %i, %ecanceled : i64
        %true = arith.constant true
        %go = arith.xori %stop, %true : i1
        scf.condition(%go) %out : i64
      } do {
      ^bb0(%unused: i64):
        llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
        %t = func.call @take(%p) : (!llvm.ptr) -> i64
        %miss = arith.cmpi slt, %t, %c0 : i64
        %cx = layout.load %p, @aa_plan::@cancelled atomic acquire : !llvm.ptr -> i64
        %live = arith.cmpi eq, %cx, %c0 : i64
        %block = arith.andi %miss, %live : i1
        scf.if %block {
          %v = work.wait %w
        }
        scf.yield %t : i64
      }
      llvm.call @mutex_unlock(%gate) : (!llvm.ptr) -> ()
      scf.yield %res : i64
    }
    %ok = arith.cmpi sge, %r, %c0 : i64
    scf.if %ok {
      // Peak: k minus the free count.
      %fp = layout.addr %p, @aa_plan::@free : !llvm.ptr
      %m = llvm.load %fp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %nf = math.ctpop %m : i64
      %k = layout.load %p, @aa_plan::@k : !llvm.ptr -> i64
      %used = arith.subi %k, %nf : i64
      %pk = layout.addr %p, @aa_plan::@peak : !llvm.ptr
      %old = llvm.atomicrmw umax %pk, %used monotonic : !llvm.ptr, i64
    }
    return %r : i64
  }

  func.func @aa_buf(%p: !llvm.ptr, %inst: i64, %i: i64) -> !llvm.ptr {
    %base = layout.load %p, @aa_plan::@base : !llvm.ptr -> !llvm.ptr
    %sz = layout.load %p, @aa_plan::@size : !llvm.ptr -> i64
    %o = layout.load %p, @aa_plan::@off[%i] : !llvm.ptr -> i64
    %io = arith.muli %inst, %sz : i64
    %t = arith.addi %io, %o : i64
    %b = llvm.getelementptr %base[%t] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %b : !llvm.ptr
  }

  func.func @aa_drop(%p: !llvm.ptr, %inst: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %fp = layout.addr %p, @aa_plan::@free : !llvm.ptr
    %bit = arith.shli %c1, %inst : i64
    %m = llvm.atomicrmw _or %fp, %bit acq_rel : !llvm.ptr, i64
    %w = layout.addr %p, @aa_plan::@space : !llvm.ptr
    work.wake %w, %c0
    return
  }

  func.func @aa_cancel(%p: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    layout.store %c1, %p, @aa_plan::@cancelled atomic release : i64, !llvm.ptr
    %w = layout.addr %p, @aa_plan::@space : !llvm.ptr
    work.wake %w, %c0
    return
  }

  func.func @aa_plan_free(%p: !llvm.ptr) {
    %base = layout.load %p, @aa_plan::@base : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%base) : (!llvm.ptr) -> ()
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }

  func.func @aa_stat(%p: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i64
    case 0 {
      %v = layout.load %p, @aa_plan::@size : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    case 1 {
      %n = layout.load %p, @aa_plan::@nbufs : !llvm.ptr -> i64
      %s = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %l = layout.load %p, @aa_plan::@len[%i] : !llvm.ptr -> i64
        %a1 = arith.addi %a, %l : i64
        scf.yield %a1 : i64
      }
      scf.yield %s : i64
    }
    case 2 {
      %v = layout.load %p, @aa_plan::@peak atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    default {
      %v = layout.load %p, @aa_plan::@waits atomic monotonic : !llvm.ptr -> i64
      scf.yield %v : i64
    }
    return %r : i64
  }
}
