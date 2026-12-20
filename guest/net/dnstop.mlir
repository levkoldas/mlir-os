// Hierarchical heavy hitters of the resolver's query names: which domains
// this machine asks about most, at every level of the name hierarchy
// (shell `net dns --top`).
//
// Choice of consumer.  A Count-Min sketch answers "how often" for an
// unbounded key set in fixed memory with one-sided error, which is what a
// resolver's top-domains view needs (the Pi-hole-style question "what is
// this host looking up?", including names the blocklist refuses): the set
// of names is open-ended, an exact table would grow with every distinct
// name, and an overestimate by at most eps of the traffic does not change
// which domains are heavy.  Counting every suffix of a name that starts at
// a label (www.example.com, example.com, com) makes the summary
// hierarchical, so a domain whose traffic is spread over many hosts still
// surfaces (G. Cormode, F. Korn, S. Muthukrishnan, D. Srivastava, "Finding
// Hierarchical Heavy Hitters in Streaming Data", ACM TKDD 1(4), 2008).
//
// Structure (@dnstop, guest/layout/dns.mlir; created on the first query):
//   * a Count-Min sketch with conservative update (lib/sketch/cms.mlir;
//     eps = 0.2%, delta = 1%: 2048 x 5 counters, 80 KiB) over SipHash
//     values of the lower-cased suffixes, keyed with rng_u64 at creation;
//   * DNSTOP_K = 16 candidates {hash, estimate, name} and a hash map
//     (lib/container/hashmap.mlir) from suffix hash to candidate: the
//     Count-Min "heap" of heavy hitters (Cormode & Muthukrishnan 2005,
//     section 6.1): a counted suffix that is not a candidate replaces the
//     candidate with the smallest estimate when its own estimate is larger.
// Per question dnstop_record counts the DNSTOP_LEVELS = 8 shortest suffixes
// (all of them for names of up to 8 labels) and looks the suffixes up in
// the candidate map in one hm_get_batch: they are independent keys known
// at once, so their probes overlap.
//
// Error: every estimate is >= the true count, and exceeds it by more than
// 0.2% of the suffixes counted with probability <= 1%.  A suffix whose
// true share exceeds the smallest candidate's estimate is a candidate.
//
// API (name, len: as given to dns_query, one trailing dot ignored):
//   dnstop_record(name, len)        counts one question (net/dns.mlir
//       dns_query, every valid name, blocked ones included); a question
//       that arrives when the state cannot be allocated is counted as
//       untracked
//   dnstop_snapshot(out, totals) -> n   the n <= DNSTOP_K candidates into
//       out (@dnstop_cand records) by descending current estimate;
//       totals[0] = questions counted, totals[1] = untracked questions
// A spin lock (irqsave) serialises both.  Complexity: dnstop_record
// O(len + 8 (d + 1) + K) with d = 5 Count-Min rows; dnstop_snapshot
// O(K^2 + K d).  Space: 80 KiB sketch, 4.5 KiB state, the 16-entry map.
module {
  llvm.mlir.global internal @dnstop_state() {alignment = 8 : i64} : !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.return %z : !llvm.ptr
  }
  llvm.mlir.global internal @dnstop_untracked(0 : i64) {alignment = 8 : i64} : i64

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @rng_u64() -> i64
  llvm.func @spin_lock_irqsave(!llvm.ptr) -> i64
  llvm.func @spin_unlock_irqrestore(!llvm.ptr, i64)
  llvm.func @cms_new(i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @cms_free(!llvm.ptr)
  llvm.func @cms_hash(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @cms_add(!llvm.ptr, i64, i64) -> i64
  llvm.func @cms_estimate(!llvm.ptr, i64) -> i64
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @hm_del(!llvm.ptr, i64) -> i64
  llvm.func @hm_get_batch(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64

  // The state, created on first use; null when out of memory.
  func.func private @state() -> !llvm.ptr {
    %null = llvm.mlir.zero : !llvm.ptr
    %g = llvm.mlir.addressof @dnstop_state : !llvm.ptr
    %cur = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %cur, %null : !llvm.ptr
    %r = scf.if %have -> (!llvm.ptr) {
      scf.yield %cur : !llvm.ptr
    } else {
      %sz = layout.size @dnstop
      %eps = layout.constant @DNSTOP_EPS_PPM
      %delta = layout.constant @DNSTOP_DELTA_PPM
      %k = layout.constant @DNSTOP_K
      %k0 = llvm.call @rng_u64() : () -> i64
      %k1 = llvm.call @rng_u64() : () -> i64
      %st = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %cms = llvm.call @cms_new(%eps, %delta, %k0, %k1) : (i64, i64, i64, i64) -> !llvm.ptr
      %ix = llvm.call @hm_create(%k) : (i64) -> !llvm.ptr
      %a = llvm.icmp "ne" %st, %null : !llvm.ptr
      %b = llvm.icmp "ne" %cms, %null : !llvm.ptr
      %c = llvm.icmp "ne" %ix, %null : !llvm.ptr
      %ab = arith.andi %a, %b : i1
      %all = arith.andi %ab, %c : i1
      %r2 = scf.if %all -> (!llvm.ptr) {
        layout.store %cms, %st, @dnstop::@cms : !llvm.ptr, !llvm.ptr
        layout.store %ix, %st, @dnstop::@index : !llvm.ptr, !llvm.ptr
        %x = llvm.cmpxchg %g, %null, %st acq_rel acquire {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        %won = llvm.extractvalue %x[1] : !llvm.struct<(ptr, i1)>
        %old = llvm.extractvalue %x[0] : !llvm.struct<(ptr, i1)>
        %r3 = scf.if %won -> (!llvm.ptr) {
          scf.yield %st : !llvm.ptr
        } else {
          llvm.call @cms_free(%cms) : (!llvm.ptr) -> ()
          llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
          llvm.call @free(%st) : (!llvm.ptr) -> ()
          scf.yield %old : !llvm.ptr
        }
        scf.yield %r3 : !llvm.ptr
      } else {
        llvm.call @cms_free(%cms) : (!llvm.ptr) -> ()
        llvm.call @hm_destroy(%ix) : (!llvm.ptr) -> ()
        llvm.call @free(%st) : (!llvm.ptr) -> ()
        scf.yield %null : !llvm.ptr
      }
      scf.yield %r2 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func private @untracked() {
    %c1 = arith.constant 1 : i64
    %g = llvm.mlir.addressof @dnstop_untracked : !llvm.ptr
    %o = llvm.atomicrmw add %g, %c1 monotonic : !llvm.ptr, i64
    return
  }

  func.func private @cand(%st: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %p = layout.addr %st, @dnstop::@cand[%i] : !llvm.ptr
    return %p : !llvm.ptr
  }

  // Candidate slot i := {h, est, name bytes [src, src + len)}.
  func.func private @fill(%st: !llvm.ptr, %i: i64, %h: i64, %est: i64, %src: !llvm.ptr, %len: i64) {
    %c = func.call @cand(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    layout.store %h, %c, @dnstop_cand::@hash : i64, !llvm.ptr
    layout.store %est, %c, @dnstop_cand::@est : i64, !llvm.ptr
    layout.store %len, %c, @dnstop_cand::@len : i64, !llvm.ptr
    %np = layout.addr %c, @dnstop_cand::@name : !llvm.ptr
    %x = llvm.call @memcpy(%np, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    return
  }

  // A counted suffix that is not a candidate: takes a free slot, else the
  // slot of the smallest estimate when est is larger.  The map insertion
  // comes first, so its allocation failure changes nothing (the question
  // counts as untracked).  Lock held.
  func.func private @offer(%st: !llvm.ptr, %h: i64, %est: i64, %src: !llvm.ptr, %len: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %k = layout.constant @DNSTOP_K
    %ix = layout.load %st, @dnstop::@index : !llvm.ptr -> !llvm.ptr
    %n = layout.load %st, @dnstop::@n : !llvm.ptr -> i64
    %room = arith.cmpi ult, %n, %k : i64
    scf.if %room {
      %p = llvm.call @hm_put(%ix, %h, %n) : (!llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %p, %c0 : i64
      scf.if %ok {
        func.call @fill(%st, %n, %h, %est, %src, %len) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %st, @dnstop::@n : i64, !llvm.ptr
      } else {
        func.call @untracked() : () -> ()
      }
    } else {
      %imax = arith.constant -1 : i64
      %mn:2 = scf.for %i = %c0 to %k step %c1 iter_args(%bi = %c0, %be = %imax) -> (i64, i64) : i64 {
        %c = func.call @cand(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %e = layout.load %c, @dnstop_cand::@est : !llvm.ptr -> i64
        %lt = arith.cmpi ult, %e, %be : i64
        %ni = arith.select %lt, %i, %bi : i64
        %ne = arith.select %lt, %e, %be : i64
        scf.yield %ni, %ne : i64, i64
      }
      %bigger = arith.cmpi ugt, %est, %mn#1 : i64
      scf.if %bigger {
        %p = llvm.call @hm_put(%ix, %h, %mn#0) : (!llvm.ptr, i64, i64) -> i64
        %ok = arith.cmpi eq, %p, %c0 : i64
        scf.if %ok {
          %c = func.call @cand(%st, %mn#0) : (!llvm.ptr, i64) -> !llvm.ptr
          %oh = layout.load %c, @dnstop_cand::@hash : !llvm.ptr -> i64
          %d = llvm.call @hm_del(%ix, %oh) : (!llvm.ptr, i64) -> i64
          func.call @fill(%st, %mn#0, %h, %est, %src, %len) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> ()
        } else {
          func.call @untracked() : () -> ()
        }
      }
    }
    return
  }

  func.func @dnstop_record(%name: !llvm.ptr, %n0: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c46 = arith.constant 46 : i64
    %c65 = arith.constant 65 : i64
    %c90 = arith.constant 90 : i64
    %c32 = arith.constant 32 : i8
    %c253 = arith.constant 253 : i64
    %c256 = arith.constant 256 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = llvm.alloca %c256 x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %lv = layout.constant @DNSTOP_LEVELS
    %starts = llvm.alloca %lv x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %hs = llvm.alloca %lv x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ests = llvm.alloca %lv x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %slots = llvm.alloca %lv x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // One trailing dot is not part of the name.
    %some = arith.cmpi ugt, %n0, %c0 : i64
    %li = arith.subi %n0, %c1 : i64
    %lc = scf.if %some -> (i64) {
      %p = llvm.getelementptr %name[%li] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    %dot = arith.cmpi eq, %lc, %c46 : i64
    %n = arith.select %dot, %li, %n0 : i64
    %nz = arith.cmpi ugt, %n, %c0 : i64
    %short = arith.cmpi ule, %n, %c253 : i64
    %valid = arith.andi %nz, %short : i1
    %st = scf.if %valid -> (!llvm.ptr) {
      %s = func.call @state() : () -> !llvm.ptr
      scf.yield %s : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    %have = llvm.icmp "ne" %st, %null : !llvm.ptr
    %lost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %drop = arith.andi %valid, %lost : i1
    scf.if %drop {
      func.call @untracked() : () -> ()
    }
    scf.if %have {
      // Lower case (RFC 4343) copy.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %p = llvm.getelementptr %name[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %w = arith.extui %b : i8 to i64
        %ge = arith.cmpi uge, %w, %c65 : i64
        %le = arith.cmpi ule, %w, %c90 : i64
        %up = arith.andi %ge, %le : i1
        %lb = arith.ori %b, %c32 : i8
        %o = arith.select %up, %lb, %b : i8
        %q = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %o, %q : i8, !llvm.ptr
      }
      // Suffix starts after each dot from the right, then the whole name:
      // the shortest DNSTOP_LEVELS suffixes.
      %m0 = scf.for %t = %c0 to %n step %c1 iter_args(%m = %c0) -> (i64) : i64 {
        %i0 = arith.subi %n, %c1 : i64
        %i = arith.subi %i0, %t : i64
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %w = arith.extui %b : i8 to i64
        %isdot = arith.cmpi eq, %w, %c46 : i64
        %room = arith.cmpi ult, %m, %lv : i64
        %take = arith.andi %isdot, %room : i1
        %m1 = scf.if %take -> (i64) {
          %s = arith.addi %i, %c1 : i64
          %sp = llvm.getelementptr %starts[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %s, %sp : i64, !llvm.ptr
          %mm = arith.addi %m, %c1 : i64
          scf.yield %mm : i64
        } else {
          scf.yield %m : i64
        }
        scf.yield %m1 : i64
      }
      %room = arith.cmpi ult, %m0, %lv : i64
      %m = scf.if %room -> (i64) {
        %sp = llvm.getelementptr %starts[%m0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %c0, %sp : i64, !llvm.ptr
        %mm = arith.addi %m0, %c1 : i64
        scf.yield %mm : i64
      } else {
        scf.yield %m0 : i64
      }
      %cms = layout.load %st, @dnstop::@cms : !llvm.ptr -> !llvm.ptr
      scf.for %j = %c0 to %m step %c1 : i64 {
        %sp = llvm.getelementptr %starts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %s = llvm.load %sp : !llvm.ptr -> i64
        %src = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %len = arith.subi %n, %s : i64
        %h = llvm.call @cms_hash(%cms, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %h, %hp : i64, !llvm.ptr
      }
      %lk = layout.addr %st, @dnstop::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %q = layout.load %st, @dnstop::@queries : !llvm.ptr -> i64
      %q1 = arith.addi %q, %c1 : i64
      layout.store %q1, %st, @dnstop::@queries : i64, !llvm.ptr
      scf.for %j = %c0 to %m step %c1 : i64 {
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %e = llvm.call @cms_add(%cms, %h, %c1) : (!llvm.ptr, i64, i64) -> i64
        %ep = llvm.getelementptr %ests[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %e, %ep : i64, !llvm.ptr
      }
      %ix = layout.load %st, @dnstop::@index : !llvm.ptr -> !llvm.ptr
      %mask = llvm.call @hm_get_batch(%ix, %hs, %m, %slots) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.for %j = %c0 to %m step %c1 : i64 {
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %ep = llvm.getelementptr %ests[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %ep : !llvm.ptr -> i64
        %sh = arith.shrui %mask, %j : i64
        %bit = arith.andi %sh, %c1 : i64
        %tracked = arith.cmpi ne, %bit, %c0 : i64
        scf.if %tracked {
          %slp = llvm.getelementptr %slots[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %slot = llvm.load %slp : !llvm.ptr -> i64
          %c = func.call @cand(%st, %slot) : (!llvm.ptr, i64) -> !llvm.ptr
          layout.store %e, %c, @dnstop_cand::@est : i64, !llvm.ptr
        } else {
          %sp = llvm.getelementptr %starts[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %s = llvm.load %sp : !llvm.ptr -> i64
          %src = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %len = arith.subi %n, %s : i64
          func.call @offer(%st, %h, %e, %src, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> ()
        }
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
    }
    return
  }

  func.func @dnstop_snapshot(%out: !llvm.ptr, %totals: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = layout.size @dnstop_cand
    %tmp = llvm.alloca %csz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @dnstop_untracked : !llvm.ptr
    %u = llvm.load %g atomic monotonic {alignment = 8 : i64} : !llvm.ptr -> i64
    %t1 = llvm.getelementptr %totals[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %u, %t1 : i64, !llvm.ptr
    %sg = llvm.mlir.addressof @dnstop_state : !llvm.ptr
    %st = llvm.load %sg atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %st, %null : !llvm.ptr
    %r = scf.if %have -> (i64) {
      %lk = layout.addr %st, @dnstop::@lock : !llvm.ptr
      %fl = llvm.call @spin_lock_irqsave(%lk) : (!llvm.ptr) -> i64
      %q = layout.load %st, @dnstop::@queries : !llvm.ptr -> i64
      llvm.store %q, %totals : i64, !llvm.ptr
      %n = layout.load %st, @dnstop::@n : !llvm.ptr -> i64
      %cms = layout.load %st, @dnstop::@cms : !llvm.ptr -> !llvm.ptr
      scf.for %i = %c0 to %n step %c1 : i64 {
        %c = func.call @cand(%st, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %o = arith.muli %i, %csz : i64
        %d = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %x = llvm.call @memcpy(%d, %c, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %h = layout.load %c, @dnstop_cand::@hash : !llvm.ptr -> i64
        %e = llvm.call @cms_estimate(%cms, %h) : (!llvm.ptr, i64) -> i64
        layout.store %e, %d, @dnstop_cand::@est : i64, !llvm.ptr
      }
      llvm.call @spin_unlock_irqrestore(%lk, %fl) : (!llvm.ptr, i64) -> ()
      // Selection sort by descending estimate (n <= DNSTOP_K).
      scf.for %i = %c0 to %n step %c1 : i64 {
        %oi = arith.muli %i, %csz : i64
        %pi = llvm.getelementptr %out[%oi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %i1 = arith.addi %i, %c1 : i64
        %best = scf.for %j = %i1 to %n step %c1 iter_args(%bj = %i) -> (i64) : i64 {
          %oj = arith.muli %j, %csz : i64
          %pj = llvm.getelementptr %out[%oj] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ej = layout.load %pj, @dnstop_cand::@est : !llvm.ptr -> i64
          %ob = arith.muli %bj, %csz : i64
          %pb = llvm.getelementptr %out[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %eb = layout.load %pb, @dnstop_cand::@est : !llvm.ptr -> i64
          %gt = arith.cmpi ugt, %ej, %eb : i64
          %nb = arith.select %gt, %j, %bj : i64
          scf.yield %nb : i64
        }
        %swap = arith.cmpi ne, %best, %i : i64
        scf.if %swap {
          %ob = arith.muli %best, %csz : i64
          %pb = llvm.getelementptr %out[%ob] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %x0 = llvm.call @memcpy(%tmp, %pi, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %x1 = llvm.call @memcpy(%pi, %pb, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %x2 = llvm.call @memcpy(%pb, %tmp, %csz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
      }
      scf.yield %n : i64
    } else {
      llvm.store %c0, %totals : i64, !llvm.ptr
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
