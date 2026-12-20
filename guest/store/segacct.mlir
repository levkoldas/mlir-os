// Segment accounting (spec §14.4, §41.9): approximate cost-benefit victim
// bins maintained incrementally, so the cleaner picks victims without
// scanning the segment table.
//
// Victim bins.  A sealed, non-residual segment with free bytes f = 4 MiB -
// live (0 < f) sits in bin 4 floor(log2 f) + (the two bits of f below its
// leading one): four bins per octave of free space, @SEG_BINS in all.  Each
// bin is a pairing heap (Fredman, Sedgewick, Sleator, Tarjan, "The pairing
// heap: a new form of self-adjusting heap", Algorithmica 1986; two-pass
// merging) of its segments ordered by newest write time, threaded through
// the segment table entries (@seg::@hchild/@hnext/@hprev), so the root is
// the bin's oldest segment.  st_seg_note re-files a segment whenever its
// state, live count, write time or residual flag changes (the segment lock
// held), which moves it between bins only when f crosses a bin boundary.
//
// Selection (st_seg_victims) scores the root of every non-empty bin with
// the exact cost-benefit score (1 - u) a / (1 + u) (Rosenblum and
// Ousterhout, LFS, TOCS 1992; integer form f x age / (4 MiB + live), age
// in ms + 1) and takes the best, repeatedly, removing each victim from its
// bin.  This is the age-threshold binning idea of F2FS ATGC (age-based
// victim selection with grouped candidates, Linux 5.10) and of the bucketed
// victim selection in "Lazy-Merging/Sharded" log cleaners, with a provable
// bound: within a bin the root is the oldest segment and f varies by at
// most a factor r = 5/4, so for the exact best segment x* in bin b (v = its
// f / 4 MiB <= 1) the root of b scores at least (2 - v) / (2r - v) >=
// 1 / (2r - 1) = 2/3 of x*'s score; the pick is at least that root's.
//
//   st_seg_note(st, seg, moved)   re-file seg (segment lock held); moved:
//       its write time changed (re-inserted even within its bin)
//   st_seg_victims(st, now, out, k) -> n   up to k victims best-first into
//       out[] {segment, score} (@pair); each leaves its bin until noted
//       again (the cleaner notes its victims after the pass)
//   st_segacct_init(st) -> 0 | -ENOMEM   (st_create) and
//   st_segacct_rebuild(st)   files every segment afresh (mount, after the
//       states are recomputed); st_segacct_free(st) (st_destroy)
//   st_segacct_stat(st, k) -> 0 segments in victim bins | -EINVAL
// Free-space summary: @segacct::@free_bytes, the free bytes of every
// binned segment as filed (@seg::@bin bits 8 and up), read without the
// lock by store/segalloc.mlir and the maintenance task.
//
// Dirty queue.  The write and free hot paths (st_acct_add, acct_sub in
// store/store_log.mlir) change @seg::@live and @seg::@wtime with atomic
// read-modify-writes and take no lock; instead of re-filing the segment
// they call st_seg_dirty, which links it into a lock-free queue
// (@store::@seg_dq, a Treiber push of segment + 1 through @seg::@dq; a
// segment already queued is not pushed again, so a run of appends to one
// segment touches the shared head once).  The segment-lock holder drains
// the whole queue with one exchange (st_seg_drain: clear each entry's
// link, then re-file it with moved set) before it picks victims, so the
// bins are exact whenever they are used.  Re-filing may lag a change;
// it never misses one: an update after the drain cleared the link pushes
// the segment again.  The heap order stays valid in between because only
// open segments (never binned) gain write time.  Push O(1) amortised
// (lock-free, one CAS on the head per segment and drain); drain O(queued
// segments x note).
//   st_seg_dirty(st, seg)   queue seg for re-filing (any context, no lock)
//   st_seg_drain(st)        re-file every queued segment (segment lock held)
//   st_seg_refresh(st)      st_seg_drain under the segment lock (readers of
//       the bin counts and free-space summary: store_stat, the maintenance
//       task)
// Complexity: a note O(1) when the bin is unchanged, else O(log n)
// amortised (pairing-heap delete; a sealed segment's free bytes only grow,
// so it changes bin at most @SEG_BINS times); victim selection O(@SEG_BINS
// x k); rebuild O(n).  Space: 32 bytes per segment (in its table entry)
// plus @SEG_BINS words.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_seg_lock(!llvm.ptr)
  llvm.func @st_seg_unlock(!llvm.ptr)

  func.func private @roots(%s: !llvm.ptr) -> !llvm.ptr {
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %r = layout.load %a, @segacct::@roots : !llvm.ptr -> !llvm.ptr
    return %r : !llvm.ptr
  }
  func.func private @root_at(%roots: !llvm.ptr, %b: i64) -> !llvm.ptr {
    %p = llvm.getelementptr %roots[%b] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }
  func.func private @wt(%s: !llvm.ptr, %i: i64) -> i64 {
    %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = layout.load %e, @seg::@wtime atomic monotonic : !llvm.ptr -> i64
    return %w : i64
  }

  // ---- pairing heap over segment indices (-1 nil), min newest write time --
  // Melds two roots (their sibling links are -1).
  func.func private @meld(%s: !llvm.ptr, %a: i64, %b: i64) -> i64 {
    %nil = arith.constant -1 : i64
    %na = arith.cmpi eq, %a, %nil : i64
    %nb = arith.cmpi eq, %b, %nil : i64
    %r = scf.if %na -> (i64) {
      scf.yield %b : i64
    } else {
      %y = scf.if %nb -> (i64) {
        scf.yield %a : i64
      } else {
        %wa = func.call @wt(%s, %a) : (!llvm.ptr, i64) -> i64
        %wb = func.call @wt(%s, %b) : (!llvm.ptr, i64) -> i64
        %bfirst = arith.cmpi ult, %wb, %wa : i64
        %top = arith.select %bfirst, %b, %a : i64
        %sub = arith.select %bfirst, %a, %b : i64
        %et = llvm.call @st_seg_ent(%s, %top) : (!llvm.ptr, i64) -> !llvm.ptr
        %es = llvm.call @st_seg_ent(%s, %sub) : (!llvm.ptr, i64) -> !llvm.ptr
        %ch = layout.load %et, @seg::@hchild : !llvm.ptr -> i64
        layout.store %ch, %es, @seg::@hnext : i64, !llvm.ptr
        layout.store %top, %es, @seg::@hprev : i64, !llvm.ptr
        %has = arith.cmpi ne, %ch, %nil : i64
        scf.if %has {
          %ec = llvm.call @st_seg_ent(%s, %ch) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %sub, %ec, @seg::@hprev : i64, !llvm.ptr
        }
        layout.store %sub, %et, @seg::@hchild : i64, !llvm.ptr
        scf.yield %top : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }
  // Two-pass merge of a sibling list starting at first: one root.
  func.func private @merge_pairs(%s: !llvm.ptr, %first: i64) -> i64 {
    %nil = arith.constant -1 : i64
    // Pass 1: meld pairs left to right, stacking the results (hnext).
    %st:2 = scf.while (%x = %first, %stack = %nil) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %x, %nil : i64
      scf.condition(%more) %x, %stack : i64, i64
    } do {
    ^bb0(%x2: i64, %s2: i64):
      %ex = llvm.call @st_seg_ent(%s, %x2) : (!llvm.ptr, i64) -> !llvm.ptr
      %y = layout.load %ex, @seg::@hnext : !llvm.ptr -> i64
      %single = arith.cmpi eq, %y, %nil : i64
      %o:2 = scf.if %single -> (i64, i64) {
        layout.store %nil, %ex, @seg::@hprev : i64, !llvm.ptr
        layout.store %s2, %ex, @seg::@hnext : i64, !llvm.ptr
        scf.yield %nil, %x2 : i64, i64
      } else {
        %ey = llvm.call @st_seg_ent(%s, %y) : (!llvm.ptr, i64) -> !llvm.ptr
        %z = layout.load %ey, @seg::@hnext : !llvm.ptr -> i64
        layout.store %nil, %ex, @seg::@hnext : i64, !llvm.ptr
        layout.store %nil, %ex, @seg::@hprev : i64, !llvm.ptr
        layout.store %nil, %ey, @seg::@hnext : i64, !llvm.ptr
        layout.store %nil, %ey, @seg::@hprev : i64, !llvm.ptr
        %m = func.call @meld(%s, %x2, %y) : (!llvm.ptr, i64, i64) -> i64
        %em = llvm.call @st_seg_ent(%s, %m) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %s2, %em, @seg::@hnext : i64, !llvm.ptr
        scf.yield %z, %m : i64, i64
      }
      scf.yield %o#0, %o#1 : i64, i64
    }
    // Pass 2: meld the stacked roots right to left.
    %r:2 = scf.while (%t = %st#1, %acc = %nil) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ne, %t, %nil : i64
      scf.condition(%more) %t, %acc : i64, i64
    } do {
    ^bb0(%t2: i64, %a2: i64):
      %et = llvm.call @st_seg_ent(%s, %t2) : (!llvm.ptr, i64) -> !llvm.ptr
      %nx = layout.load %et, @seg::@hnext : !llvm.ptr -> i64
      layout.store %nil, %et, @seg::@hnext : i64, !llvm.ptr
      layout.store %nil, %et, @seg::@hprev : i64, !llvm.ptr
      %m = func.call @meld(%s, %a2, %t2) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %nx, %m : i64, i64
    }
    return %r#1 : i64
  }
  // The merged children of i (detached from i), or -1.
  func.func private @take_children(%s: !llvm.ptr, %ei: !llvm.ptr) -> i64 {
    %nil = arith.constant -1 : i64
    %ch = layout.load %ei, @seg::@hchild : !llvm.ptr -> i64
    layout.store %nil, %ei, @seg::@hchild : i64, !llvm.ptr
    %has = arith.cmpi ne, %ch, %nil : i64
    %r = scf.if %has -> (i64) {
      %ec = llvm.call @st_seg_ent(%s, %ch) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %nil, %ec, @seg::@hprev : i64, !llvm.ptr
      %m = func.call @merge_pairs(%s, %ch) : (!llvm.ptr, i64) -> i64
      scf.yield %m : i64
    } else {
      scf.yield %nil : i64
    }
    return %r : i64
  }
  func.func private @heap_insert(%s: !llvm.ptr, %b: i64, %i: i64) {
    %nil = arith.constant -1 : i64
    %ei = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %nil, %ei, @seg::@hchild : i64, !llvm.ptr
    layout.store %nil, %ei, @seg::@hnext : i64, !llvm.ptr
    layout.store %nil, %ei, @seg::@hprev : i64, !llvm.ptr
    %roots = func.call @roots(%s) : (!llvm.ptr) -> !llvm.ptr
    %rp = func.call @root_at(%roots, %b) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.load %rp : !llvm.ptr -> i64
    %m = func.call @meld(%s, %r, %i) : (!llvm.ptr, i64, i64) -> i64
    llvm.store %m, %rp : i64, !llvm.ptr
    return
  }
  func.func private @heap_remove(%s: !llvm.ptr, %b: i64, %i: i64) {
    %nil = arith.constant -1 : i64
    %roots = func.call @roots(%s) : (!llvm.ptr) -> !llvm.ptr
    %rp = func.call @root_at(%roots, %b) : (!llvm.ptr, i64) -> !llvm.ptr
    %r = llvm.load %rp : !llvm.ptr -> i64
    %ei = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %isroot = arith.cmpi eq, %r, %i : i64
    scf.if %isroot {
      %sub = func.call @take_children(%s, %ei) : (!llvm.ptr, !llvm.ptr) -> i64
      llvm.store %sub, %rp : i64, !llvm.ptr
    } else {
      %p = layout.load %ei, @seg::@hprev : !llvm.ptr -> i64
      %n = layout.load %ei, @seg::@hnext : !llvm.ptr -> i64
      %ep = llvm.call @st_seg_ent(%s, %p) : (!llvm.ptr, i64) -> !llvm.ptr
      %pc = layout.load %ep, @seg::@hchild : !llvm.ptr -> i64
      %first = arith.cmpi eq, %pc, %i : i64
      scf.if %first {
        layout.store %n, %ep, @seg::@hchild : i64, !llvm.ptr
      } else {
        layout.store %n, %ep, @seg::@hnext : i64, !llvm.ptr
      }
      %hasn = arith.cmpi ne, %n, %nil : i64
      scf.if %hasn {
        %en = llvm.call @st_seg_ent(%s, %n) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %p, %en, @seg::@hprev : i64, !llvm.ptr
      }
      layout.store %nil, %ei, @seg::@hnext : i64, !llvm.ptr
      layout.store %nil, %ei, @seg::@hprev : i64, !llvm.ptr
      %sub = func.call @take_children(%s, %ei) : (!llvm.ptr, !llvm.ptr) -> i64
      %r2 = llvm.load %rp : !llvm.ptr -> i64
      %m = func.call @meld(%s, %r2, %sub) : (!llvm.ptr, i64, i64) -> i64
      llvm.store %m, %rp : i64, !llvm.ptr
    }
    return
  }

  // ---- filing ----------------------------------------------------------------
  // Bin of f > 0 free bytes.
  func.func private @bin_of(%f: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c63 = arith.constant 63 : i64
    %lz = math.ctlz %f : i64
    %e = arith.subi %c63, %lz : i64
    %big = arith.cmpi uge, %e, %c2 : i64
    %sh = arith.subi %e, %c2 : i64
    %shs = arith.select %big, %sh, %c0 : i64
    %t = arith.shrui %f, %shs : i64
    %m0 = arith.andi %t, %c3 : i64
    %m = arith.select %big, %m0, %c0 : i64
    %e4 = arith.muli %e, %c4 : i64
    %b = arith.addi %e4, %m : i64
    return %b : i64
  }
  // Cost-benefit score of segment i at time now (the cleaner's integer form).
  func.func private @score(%s: !llvm.ptr, %i: i64, %now: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %ms = arith.constant 1000000 : i64
    %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %live = layout.load %e, @seg::@live atomic monotonic : !llvm.ptr -> i64
    %mt = layout.load %e, @seg::@wtime atomic monotonic : !llvm.ptr -> i64
    %late = arith.cmpi ugt, %now, %mt : i64
    %d = arith.subi %now, %mt : i64
    %dd = arith.select %late, %d, %c0 : i64
    %agems = arith.divui %dd, %ms : i64
    %age = arith.addi %agems, %c1 : i64
    %free = arith.subi %seg, %live : i64
    %num = arith.muli %free, %age : i64
    %den = arith.addi %seg, %live : i64
    %r = arith.divui %num, %den : i64
    return %r : i64
  }

  func.func @st_seg_note(%s: !llvm.ptr, %i: i64, %moved: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %seg = layout.constant @STORE_SEG_BYTES
    %kbm = layout.constant @SEGB_BIN_MASK
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %up = llvm.icmp "ne" %a, %null : !llvm.ptr
    scf.if %up {
      %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %state = layout.load %e, @seg::@state : !llvm.ptr -> i64
      %live = layout.load %e, @seg::@live atomic monotonic : !llvm.ptr -> i64
      %res = layout.load %e, @seg::@residual : !llvm.ptr -> i64
      %old = layout.load %e, @seg::@bin : !llvm.ptr -> i64
      %ob = arith.andi %old, %kbm : i64
      %sealed = arith.cmpi eq, %state, %c3 : i64
      %notres = arith.cmpi eq, %res, %c0 : i64
      %notfull = arith.cmpi ult, %live, %seg : i64
      %e1 = arith.andi %sealed, %notres : i1
      %elig = arith.andi %e1, %notfull : i1
      %free = arith.subi %seg, %live : i64
      %nb = scf.if %elig -> (i64) {
        %b = func.call @bin_of(%free) : (i64) -> i64
        %b1 = arith.addi %b, %c1 : i64
        scf.yield %b1 : i64
      } else {
        scf.yield %c0 : i64
      }
      %differ = arith.cmpi ne, %ob, %nb : i64
      %refile = arith.ori %differ, %moved : i1
      %wasin = arith.cmpi ne, %ob, %c0 : i64
      %isin = arith.cmpi ne, %nb, %c0 : i64
      %out = arith.andi %wasin, %refile : i1
      %in = arith.andi %isin, %refile : i1
      scf.if %out {
        %b0 = arith.subi %ob, %c1 : i64
        func.call @heap_remove(%s, %b0, %i) : (!llvm.ptr, i64, i64) -> ()
      }
      scf.if %in {
        %b0 = arith.subi %nb, %c1 : i64
        func.call @heap_insert(%s, %b0, %i) : (!llvm.ptr, i64, i64) -> ()
      }
      %win = arith.extui %wasin : i1 to i64
      %iin = arith.extui %isin : i1 to i64
      %dn = arith.subi %iin, %win : i64
      %bn = layout.load %a, @segacct::@binned : !llvm.ptr -> i64
      %bn1 = arith.addi %bn, %dn : i64
      layout.store %bn1, %a, @segacct::@binned : i64, !llvm.ptr
      // Free-space summary: the free bytes each binned segment was filed
      // with (@seg::@bin bits 8 and up).
      %c8 = arith.constant 8 : i64
      %ofree = arith.shrui %old, %c8 : i64
      %ofb = arith.select %wasin, %ofree, %c0 : i64
      %nfb = arith.select %isin, %free, %c0 : i64
      %fb = layout.load %a, @segacct::@free_bytes : !llvm.ptr -> i64
      %fb1 = arith.subi %fb, %ofb : i64
      %fb2 = arith.addi %fb1, %nfb : i64
      layout.store %fb2, %a, @segacct::@free_bytes atomic monotonic : i64, !llvm.ptr
      %nfs = arith.shli %nfb, %c8 : i64
      %nw = arith.ori %nfs, %nb : i64
      layout.store %nw, %e, @seg::@bin : i64, !llvm.ptr
    }
    return
  }

  func.func @st_seg_dirty(%s: !llvm.ptr, %i: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %lp = layout.addr %e, @seg::@dq : !llvm.ptr
    %cur = llvm.load %lp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %idle = arith.cmpi eq, %cur, %c0 : i64
    scf.if %idle {
      %x = llvm.cmpxchg %lp, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
      %mine = llvm.extractvalue %x[1] : !llvm.struct<(i64, i1)>
      scf.if %mine {
        %hp = layout.addr %s, @store::@seg_dq : !llvm.ptr
        %i1 = arith.addi %i, %c1 : i64
        scf.while : () -> () {
          %h = llvm.load %hp atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
          // Link: 1 = last, else the next segment + 2 (head h is next + 1).
          %empty = arith.cmpi eq, %h, %c0 : i64
          %h1 = arith.addi %h, %c1 : i64
          %link = arith.select %empty, %c1, %h1 : i64
          llvm.store %link, %lp atomic monotonic {alignment = 8 : i64} : i64, !llvm.ptr
          %y = llvm.cmpxchg %hp, %h, %i1 release monotonic : !llvm.ptr, i64
          %ok = llvm.extractvalue %y[1] : !llvm.struct<(i64, i1)>
          %t = arith.constant true
          %again = arith.xori %ok, %t : i1
          scf.condition(%again)
        } do {
          scf.yield
        }
      }
    }
    return
  }
  func.func @st_seg_drain(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %hp = layout.addr %s, @store::@seg_dq : !llvm.ptr
    %h = llvm.atomicrmw xchg %hp, %c0 acquire : !llvm.ptr, i64
    %e0 = scf.while (%n = %h) : (i64) -> i64 {
      %more = arith.cmpi ne, %n, %c0 : i64
      scf.condition(%more) %n : i64
    } do {
    ^bb0(%n: i64):
      %i = arith.subi %n, %c1 : i64
      %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %lp = layout.addr %e, @seg::@dq : !llvm.ptr
      %link = llvm.load %lp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      llvm.store %c0, %lp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
      func.call @st_seg_note(%s, %i, %t) : (!llvm.ptr, i64, i1) -> ()
      %last = arith.cmpi eq, %link, %c1 : i64
      %nx = arith.subi %link, %c1 : i64
      %next = arith.select %last, %c0, %nx : i64
      scf.yield %next : i64
    }
    return
  }

  func.func @st_seg_refresh(%s: !llvm.ptr) {
    llvm.call @st_seg_lock(%s) : (!llvm.ptr) -> ()
    func.call @st_seg_drain(%s) : (!llvm.ptr) -> ()
    llvm.call @st_seg_unlock(%s) : (!llvm.ptr) -> ()
    return
  }

  func.func @st_seg_victims(%s: !llvm.ptr, %now: i64, %out: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    func.call @st_seg_drain(%s) : (!llvm.ptr) -> ()
    %nil = arith.constant -1 : i64
    %nb = layout.constant @SEG_BINS
    %kbm = layout.constant @SEGB_BIN_MASK
    %roots = func.call @roots(%s) : (!llvm.ptr) -> !llvm.ptr
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %n = scf.for %j = %c0 to %k step %c1 iter_args(%got = %c0) -> (i64) : i64 {
      %more = arith.cmpi eq, %got, %j : i64
      %g2 = scf.if %more -> (i64) {
        %best:3 = scf.for %b = %c0 to %nb step %c1 iter_args(%bs = %nil, %bv = %c0, %bb = %nil) -> (i64, i64, i64) : i64 {
          %rp = func.call @root_at(%roots, %b) : (!llvm.ptr, i64) -> !llvm.ptr
          %r = llvm.load %rp : !llvm.ptr -> i64
          %has = arith.cmpi ne, %r, %nil : i64
          %o:3 = scf.if %has -> (i64, i64, i64) {
            %sc = func.call @score(%s, %r, %now) : (!llvm.ptr, i64, i64) -> i64
            %none = arith.cmpi eq, %bs, %nil : i64
            %better = arith.cmpi ugt, %sc, %bv : i64
            %take = arith.ori %none, %better : i1
            %ns = arith.select %take, %r, %bs : i64
            %nv = arith.select %take, %sc, %bv : i64
            %nbb = arith.select %take, %b, %bb : i64
            scf.yield %ns, %nv, %nbb : i64, i64, i64
          } else {
            scf.yield %bs, %bv, %bb : i64, i64, i64
          }
          scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
        }
        %found = arith.cmpi ne, %best#0, %nil : i64
        %pos = arith.cmpi ugt, %best#1, %c0 : i64
        %use = arith.andi %found, %pos : i1
        %g3 = scf.if %use -> (i64) {
          func.call @heap_remove(%s, %best#2, %best#0) : (!llvm.ptr, i64, i64) -> ()
          %e = llvm.call @st_seg_ent(%s, %best#0) : (!llvm.ptr, i64) -> !llvm.ptr
          %old = layout.load %e, @seg::@bin : !llvm.ptr -> i64
          %c8 = arith.constant 8 : i64
          %ofree = arith.shrui %old, %c8 : i64
          %fb = layout.load %a, @segacct::@free_bytes : !llvm.ptr -> i64
          %fb1 = arith.subi %fb, %ofree : i64
          layout.store %fb1, %a, @segacct::@free_bytes atomic monotonic : i64, !llvm.ptr
          layout.store %c0, %e, @seg::@bin : i64, !llvm.ptr
          %bn = layout.load %a, @segacct::@binned : !llvm.ptr -> i64
          %bn1 = arith.subi %bn, %c1 : i64
          layout.store %bn1, %a, @segacct::@binned : i64, !llvm.ptr
          %tp = llvm.getelementptr %out[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
          layout.store %best#0, %tp, @pair::@a : i64, !llvm.ptr
          layout.store %best#1, %tp, @pair::@b : i64, !llvm.ptr
          %g4 = arith.addi %got, %c1 : i64
          scf.yield %g4 : i64
        } else {
          scf.yield %got : i64
        }
        scf.yield %g3 : i64
      } else {
        scf.yield %got : i64
      }
      scf.yield %g2 : i64
    }
    return %n : i64
  }

  func.func @st_segacct_rebuild(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %nil = arith.constant -1 : i64
    %f = arith.constant false
    %nb = layout.constant @SEG_BINS
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %roots = layout.load %a, @segacct::@roots : !llvm.ptr -> !llvm.ptr
    scf.for %b = %c0 to %nb step %c1 : i64 {
      %rp = func.call @root_at(%roots, %b) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %nil, %rp : i64, !llvm.ptr
    }
    layout.store %c0, %a, @segacct::@binned : i64, !llvm.ptr
    layout.store %c0, %a, @segacct::@free_bytes : i64, !llvm.ptr
    %n = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %e = llvm.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      layout.store %c0, %e, @seg::@bin : i64, !llvm.ptr
      layout.store %nil, %e, @seg::@hchild : i64, !llvm.ptr
      layout.store %nil, %e, @seg::@hnext : i64, !llvm.ptr
      layout.store %nil, %e, @seg::@hprev : i64, !llvm.ptr
    }
    scf.for %i = %c0 to %n step %c1 : i64 {
      func.call @st_seg_note(%s, %i, %f) : (!llvm.ptr, i64, i1) -> ()
    }
    return
  }

  func.func @st_segacct_init(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %nb = layout.constant @SEG_BINS
    %asz = layout.size @segacct
    %a = llvm.call @alloc(%asz) : (i64) -> !llvm.ptr
    %rb = arith.muli %nb, %c8 : i64
    %roots = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %na = llvm.icmp "eq" %a, %null : !llvm.ptr
    %nr = llvm.icmp "eq" %roots, %null : !llvm.ptr
    %bad = arith.ori %na, %nr : i1
    %r = scf.if %bad -> (i64) {
      scf.if %na {
      } else {
        llvm.call @free(%a) : (!llvm.ptr) -> ()
      }
      scf.if %nr {
      } else {
        llvm.call @free(%roots) : (!llvm.ptr) -> ()
      }
      scf.yield %enomem : i64
    } else {
      layout.store %roots, %a, @segacct::@roots : !llvm.ptr, !llvm.ptr
      layout.store %a, %s, @store::@segacct : !llvm.ptr, !llvm.ptr
      func.call @st_segacct_rebuild(%s) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @st_segacct_free(%s: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %a, %null : !llvm.ptr
    scf.if %has {
      %roots = layout.load %a, @segacct::@roots : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%roots) : (!llvm.ptr) -> ()
      llvm.call @free(%a) : (!llvm.ptr) -> ()
      layout.store %null, %s, @store::@segacct : !llvm.ptr, !llvm.ptr
    }
    return
  }

  func.func @st_segacct_stat(%s: !llvm.ptr, %k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %a = layout.load %s, @store::@segacct : !llvm.ptr -> !llvm.ptr
    %ok = arith.cmpi eq, %k, %c0 : i64
    %r = scf.if %ok -> (i64) {
      func.call @st_seg_refresh(%s) : (!llvm.ptr) -> ()
      %v = layout.load %a, @segacct::@binned : !llvm.ptr -> i64
      scf.yield %v : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
}
