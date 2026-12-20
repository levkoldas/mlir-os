// Deduplication fingerprint pre-check (store/store_log.mlir st_fp_find,
// @shard::@fpf, lib/container/bloom.mlir) on the scratch disk "r0store"
// (store case).  Without the disk the test skips.
//
// test_store_fp_bloom: on a fresh one-shard volume 16384 @FP_IDX entries
//   (fingerprint mix64(i), extent id 2^40 + i) go into the index tree.
//   Benchmark (shard locked per 1024 lookups; ns per lookup), comparing
//   the plain index descent st_fp_find used before (bpt_first_ge on
//   (@FP_IDX, fp, 0)) with st_fp_find now:
//     warm: before the remount (index nodes dirty, so resident), 65536
//       absent fingerprints each way;
//     cold, two rounds after a synced remount (a first_ge descent unloads
//       the nodes it faulted in, so every descent reads its path from the
//       device): 1024 absent fingerprints by the descent, 65536 by
//       st_fp_find, 1024 present ones each way, and the filter's false
//       positives over the 65536 absent ones;
//   printed as "fpbloom: n 16384 warm|cold miss tree <ns> filter <ns>
//   [hit tree <ns> filter <ns> fpr_ppm <ppm>]".  Every absent lookup
//   returns 0 and every present one its id on both paths; fpr <= 1%.
//   The mount-built filter holds every entry (n = 16384, sized for 32768,
//   all 16384 fingerprints answer maybe) and st_fp_find returns the ids
//   of a 1024-entry sample.  Rebuild: with the filter's sizing forced to
//   its present count, writing an object (100000 bytes, two indexed
//   extents) rebuilds it at the first one: a new filter sized for twice
//   the 16385 entries then indexed (16386 keys after the second) that
//   still holds all 16384 earlier fingerprints (sample found through
//   st_fp_find); writing the same bytes again deduplicates both chunks.
//   The fake entries are deleted again before the unmount.
module {
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("fpbloom test: failed check \00")
  llvm.mlir.global internal constant @m_b0("fpbloom: n \00")
  llvm.mlir.global internal constant @m_b1(" miss tree \00")
  llvm.mlir.global internal constant @m_b2(" filter \00")
  llvm.mlir.global internal constant @m_b3(" hit tree \00")
  llvm.mlir.global internal constant @m_b4(" fpr_ppm \00")
  llvm.mlir.global internal constant @m_warm(" warm\00")
  llvm.mlir.global internal constant @m_cold(" cold\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)
  llvm.func @putc(i8)
  llvm.func @monotonic_ns() -> i64
  llvm.func @mix64(i64) -> i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_fp_find(!llvm.ptr, i64) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bloom_maybe(!llvm.ptr, i64) -> i1

  // Fingerprint and extent id of fake entry i; absent fingerprint j
  // (mix64 is a bijection, so the two sets are disjoint).
  func.func private @fp_of(%i: i64) -> i64 {
    %h = llvm.call @mix64(%i) : (i64) -> i64
    return %h : i64
  }
  func.func private @eid_of(%i: i64) -> i64 {
    %base = arith.constant 1099511627776 : i64
    %e = arith.addi %base, %i : i64
    return %e : i64
  }
  func.func private @absent_fp(%j: i64) -> i64 {
    %off = arith.constant 4294967296 : i64
    %x = arith.addi %j, %off : i64
    %h = llvm.call @mix64(%x) : (i64) -> i64
    return %h : i64
  }

  func.func private @mk(%st: !llvm.ptr, %size: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %c0, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }

  // Inserts (put) or deletes the fake entries 0..n-1 under the shard lock.
  func.func private @fake_entries(%sh: !llvm.ptr, %n: i64, %put: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kfi = layout.constant @FP_IDX
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %fp = func.call @fp_of(%i) : (i64) -> i64
      %e = func.call @eid_of(%i) : (i64) -> i64
      %x = scf.if %put -> (i64) {
        %y = llvm.call @sidx_put_locked(%sh, %kfi, %fp, %e) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = llvm.call @sidx_del_locked(%sh, %kfi, %fp, %e) : (!llvm.ptr, i64, i64, i64) -> i64
        scf.yield %y : i64
      }
      %neg = arith.cmpi slt, %x, %c0 : i64
      %ne = arith.extui %neg : i1 to i64
      %b1 = arith.addi %b, %ne : i64
      scf.yield %b1 : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  // Fake entries 0..n-1 whose st_fp_find answer is not their extent id.
  func.func private @wrong_hits(%sh: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %fp = func.call @fp_of(%i) : (i64) -> i64
      %e = func.call @eid_of(%i) : (i64) -> i64
      %got = llvm.call @st_fp_find(%sh, %fp) : (!llvm.ptr, i64) -> i64
      %ne = arith.cmpi ne, %got, %e : i64
      %w = arith.extui %ne : i1 to i64
      %b1 = arith.addi %b, %w : i64
      scf.yield %b1 : i64
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %bad : i64
  }

  // The lookup before the filter: one index descent; extent id or 0.
  func.func private @tree_find(%t: !llvm.ptr, %fp: i64, %k: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kfi = layout.constant @FP_IDX
    %g = llvm.call @bpt_first_ge(%t, %kfi, %fp, %c0, %k, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %k0 = llvm.load %k : !llvm.ptr -> i64
    %p1 = llvm.getelementptr %k[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %k1 = llvm.load %p1 : !llvm.ptr -> i64
    %p2 = llvm.getelementptr %k[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %k2 = llvm.load %p2 : !llvm.ptr -> i64
    %got = arith.cmpi eq, %g, %c1 : i64
    %e0 = arith.cmpi eq, %k0, %kfi : i64
    %e1 = arith.cmpi eq, %k1, %fp : i64
    %e01 = arith.andi %e0, %e1 : i1
    %hit = arith.andi %got, %e01 : i1
    %r = arith.select %hit, %k2, %c0 : i64
    return %r : i64
  }

  // n lookups of fingerprint i (absent: absent_fp(i), else fp_of(i)) by
  // the plain descent (filter false) or st_fp_find, the shard locked per
  // 1024 lookups.  Returns (ns per lookup, sum of the answers).
  func.func private @bench(%sh: !llvm.ptr, %n: i64, %absent: i1, %filter: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %batch = arith.constant 1024 : i64
    %ti = layout.constant @TREE_SIDX
    %t = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %k = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %sum = scf.for %b = %c0 to %n step %batch iter_args(%s = %c0) -> (i64) : i64 {
      %e0 = arith.addi %b, %batch : i64
      %e = arith.minui %e0, %n : i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %s2 = scf.for %i = %b to %e step %c1 iter_args(%a = %s) -> (i64) : i64 {
        %fp = scf.if %absent -> (i64) {
          %x = func.call @absent_fp(%i) : (i64) -> i64
          scf.yield %x : i64
        } else {
          %x = func.call @fp_of(%i) : (i64) -> i64
          scf.yield %x : i64
        }
        %r = scf.if %filter -> (i64) {
          %x = llvm.call @st_fp_find(%sh, %fp) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = func.call @tree_find(%t, %fp, %k) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        }
        %a1 = arith.addi %a, %r : i64
        scf.yield %a1 : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %s2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %dt = arith.subi %t1, %t0 : i64
    %ns = arith.divui %dt, %n : i64
    return %ns, %sum : i64, i64
  }

  // Absent fingerprints 0..n-1 the filter lets through, in ppm.
  func.func private @fpr_ppm(%f: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mill = arith.constant 1000000 : i64
    %fp = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %x = func.call @absent_fp(%i) : (i64) -> i64
      %y = llvm.call @bloom_maybe(%f, %x) : (!llvm.ptr, i64) -> i1
      %ye = arith.extui %y : i1 to i64
      %a1 = arith.addi %a, %ye : i64
      scf.yield %a1 : i64
    }
    %m = arith.muli %fp, %mill : i64
    %ppm = arith.divui %m, %n : i64
    return %ppm : i64
  }

  // Present fingerprints 0..n-1 the filter does not hold.
  func.func private @missing(%f: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %m = scf.for %i = %c0 to %n step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %x = func.call @fp_of(%i) : (i64) -> i64
      %y = llvm.call @bloom_maybe(%f, %x) : (!llvm.ptr, i64) -> i1
      %ye = arith.extui %y : i1 to i64
      %no = arith.subi %c1, %ye : i64
      %a1 = arith.addi %a, %no : i64
      scf.yield %a1 : i64
    }
    return %m : i64
  }

  // Sum of the fake extent ids 2^40 + i over i < n.
  func.func private @id_sum(%n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %base = func.call @eid_of(%c0) : (i64) -> i64
    %nb = arith.muli %n, %base : i64
    %nm1 = arith.subi %n, %c1 : i64
    %tri0 = arith.muli %n, %nm1 : i64
    %tri = arith.shrui %tri0, %c1 : i64
    %s = arith.addi %nb, %tri : i64
    return %s : i64
  }

  // One benchmark round: ntree absent fingerprints by the plain descent,
  // nfilt by st_fp_find; with hits also nhit present ones both ways and
  // the filter's false positives over the nfilt absent ones.  Prints
  // "fpbloom: n <nkeys><tag> miss tree <ns> filter <ns>[ hit tree <ns>
  // filter <ns> fpr_ppm <ppm>]".  1 when every absent lookup answered 0
  // and every present one its id on both paths, and fpr <= 1%.
  func.func private @round(%sh: !llvm.ptr, %nkeys: i64, %tag: !llvm.ptr, %ntree: i64, %nfilt: i64, %nhit: i64, %hits: i1) -> i1 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %f = arith.constant false
    %nl = arith.constant 10 : i8
    %m0 = llvm.mlir.addressof @m_b0 : !llvm.ptr
    %m1 = llvm.mlir.addressof @m_b1 : !llvm.ptr
    %m2 = llvm.mlir.addressof @m_b2 : !llvm.ptr
    %m3 = llvm.mlir.addressof @m_b3 : !llvm.ptr
    %m4 = llvm.mlir.addressof @m_b4 : !llvm.ptr
    %mt:2 = func.call @bench(%sh, %ntree, %t, %f) : (!llvm.ptr, i64, i1, i1) -> (i64, i64)
    %mf:2 = func.call @bench(%sh, %nfilt, %t, %t) : (!llvm.ptr, i64, i1, i1) -> (i64, i64)
    llvm.call @puts(%m0) : (!llvm.ptr) -> ()
    llvm.call @putu64(%nkeys) : (i64) -> ()
    llvm.call @puts(%tag) : (!llvm.ptr) -> ()
    llvm.call @puts(%m1) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mt#0) : (i64) -> ()
    llvm.call @puts(%m2) : (!llvm.ptr) -> ()
    llvm.call @putu64(%mf#0) : (i64) -> ()
    %q1 = arith.cmpi eq, %mt#1, %c0 : i64
    %q2 = arith.cmpi eq, %mf#1, %c0 : i64
    %qm = arith.andi %q1, %q2 : i1
    %qh = scf.if %hits -> (i1) {
      %ht:2 = func.call @bench(%sh, %nhit, %f, %f) : (!llvm.ptr, i64, i1, i1) -> (i64, i64)
      %hf:2 = func.call @bench(%sh, %nhit, %f, %t) : (!llvm.ptr, i64, i1, i1) -> (i64, i64)
      %flt = layout.load %sh, @shard::@fpf : !llvm.ptr -> !llvm.ptr
      %ppm = func.call @fpr_ppm(%flt, %nfilt) : (!llvm.ptr, i64) -> i64
      llvm.call @puts(%m3) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ht#0) : (i64) -> ()
      llvm.call @puts(%m2) : (!llvm.ptr) -> ()
      llvm.call @putu64(%hf#0) : (i64) -> ()
      llvm.call @puts(%m4) : (!llvm.ptr) -> ()
      llvm.call @putu64(%ppm) : (i64) -> ()
      %want = func.call @id_sum(%nhit) : (i64) -> i64
      %q3 = arith.cmpi eq, %ht#1, %want : i64
      %q4 = arith.cmpi eq, %hf#1, %want : i64
      %maxppm = arith.constant 10000 : i64
      %q5 = arith.cmpi ule, %ppm, %maxppm : i64
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q34, %q5 : i1
      scf.yield %q : i1
    } else {
      scf.yield %t : i1
    }
    llvm.call @putc(%nl) : (i8) -> ()
    %r = arith.andi %qm, %qh : i1
    return %r : i1
  }

  func.func @test_store_fp_bloom() -> i64 attributes {test.cases = "store", test.timeout_ms = 300000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c90 = arith.constant 90 : i64
    %c100000 = arith.constant 100000 : i64
    %nkeys = arith.constant 16384 : i64
    %nmiss = arith.constant 65536 : i64
    %nsample = arith.constant 1024 : i64
    %t = arith.constant true
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %none = llvm.icmp "eq" %dev, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      // A fresh volume mounts with an empty filter.
      %f0 = layout.load %sh, @shard::@fpf : !llvm.ptr -> !llvm.ptr
      %has0 = llvm.icmp "ne" %f0, %null : !llvm.ptr
      %fr0 = arith.cmpi eq, %fr, %c0 : i64
      %q0 = arith.andi %has0, %fr0 : i1
      %a0 = llvm.call @t_expect(%c0, %q0, %c1) : (i64, i1, i64) -> i64
      %pb = func.call @fake_entries(%sh, %nkeys, %t) : (!llvm.ptr, i64, i1) -> i64
      // Warm: the new index nodes are dirty, hence resident; the filter
      // (built empty at mount, the entries bypassed it) answers absent.
      %mw = llvm.mlir.addressof @m_warm : !llvm.ptr
      %okw = func.call @round(%sh, %nkeys, %mw, %nmiss, %nmiss, %c0, %f) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> i1
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %sh2 = layout.load %st2, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      // Mount built the filter from the index: every entry in it.
      %flt = layout.load %sh2, @shard::@fpf : !llvm.ptr -> !llvm.ptr
      %fn = layout.load %flt, @bloom::@n : !llvm.ptr -> i64
      %fc = layout.load %flt, @bloom::@cap : !llvm.ptr -> i64
      %two = arith.addi %nkeys, %nkeys : i64
      %w1 = arith.cmpi eq, %pb, %c0 : i64
      %w2 = arith.cmpi eq, %rm, %c0 : i64
      %w3 = arith.cmpi eq, %fn, %nkeys : i64
      %w4 = arith.cmpi eq, %fc, %two : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w34 = arith.andi %w3, %w4 : i1
      %w = arith.andi %w12, %w34 : i1
      %a1 = llvm.call @t_expect(%a0, %w, %c2) : (i64, i1, i64) -> i64
      %ms = func.call @missing(%flt, %nkeys) : (!llvm.ptr, i64) -> i64
      %wh = func.call @wrong_hits(%sh2, %nsample) : (!llvm.ptr, i64) -> i64
      %nofn0 = arith.cmpi eq, %wh, %c0 : i64
      %nofn1 = arith.cmpi eq, %ms, %c0 : i64
      %nofn = arith.andi %nofn0, %nofn1 : i1
      %a2 = llvm.call @t_expect(%a1, %nofn, %c3) : (i64, i1, i64) -> i64
      // Cold: a first_ge descent unloads the nodes it faulted in, so each
      // one reads its path from the device (as st_fp_find did for every
      // chunk of a mounted volume).
      %mc = llvm.mlir.addressof @m_cold : !llvm.ptr
      %ok1 = func.call @round(%sh2, %nkeys, %mc, %nsample, %nmiss, %nsample, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> i1
      %ok2 = func.call @round(%sh2, %nkeys, %mc, %nsample, %nmiss, %nsample, %t) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i1) -> i1
      %ok12 = arith.andi %ok1, %ok2 : i1
      %ok = arith.andi %ok12, %okw : i1
      %a3 = llvm.call @t_expect(%a2, %ok, %c4) : (i64, i1, i64) -> i64
      // Rebuild: sizing forced to the present count, the next indexed
      // extent finds the filter full.
      layout.store %fn, %flt, @bloom::@cap : i64, !llvm.ptr
      %x = func.call @mk(%st2, %c100000, %c90) : (!llvm.ptr, i64, i64) -> i64
      %flt2 = layout.load %sh2, @shard::@fpf : !llvm.ptr -> !llvm.ptr
      %rebuilt = llvm.icmp "ne" %flt2, %flt : !llvm.ptr
      %has2 = llvm.icmp "ne" %flt2, %null : !llvm.ptr
      %v0 = arith.andi %rebuilt, %has2 : i1
      %v = scf.if %v0 -> (i1) {
        %n2 = layout.load %flt2, @bloom::@n : !llvm.ptr -> i64
        %cap2 = layout.load %flt2, @bloom::@cap : !llvm.ptr -> i64
        %want = arith.addi %nkeys, %c2 : i64
        %built = arith.addi %nkeys, %c1 : i64
        %wantc = arith.addi %built, %built : i64
        %u1 = arith.cmpi eq, %n2, %want : i64
        %u2 = arith.cmpi eq, %cap2, %wantc : i64
        %u3 = arith.cmpi sgt, %x, %c0 : i64
        %u12 = arith.andi %u1, %u2 : i1
        %u = arith.andi %u12, %u3 : i1
        scf.yield %u : i1
      } else {
        scf.yield %f : i1
      }
      %a4 = llvm.call @t_expect(%a3, %v, %c5) : (i64, i1, i64) -> i64
      %wh2 = func.call @wrong_hits(%sh2, %nsample) : (!llvm.ptr, i64) -> i64
      %ms2 = scf.if %has2 -> (i64) {
        %x2 = func.call @missing(%flt2, %nkeys) : (!llvm.ptr, i64) -> i64
        scf.yield %x2 : i64
      } else {
        scf.yield %nkeys : i64
      }
      %kept0 = arith.cmpi eq, %wh2, %c0 : i64
      %kept1 = arith.cmpi eq, %ms2, %c0 : i64
      %kept = arith.andi %kept0, %kept1 : i1
      %a5 = llvm.call @t_expect(%a4, %kept, %c6) : (i64, i1, i64) -> i64
      %d0 = llvm.call @store_stat(%st2, %c4) : (!llvm.ptr, i64) -> i64
      %y = func.call @mk(%st2, %c100000, %c90) : (!llvm.ptr, i64, i64) -> i64
      %d1 = llvm.call @store_stat(%st2, %c4) : (!llvm.ptr, i64) -> i64
      %dd = arith.subi %d1, %d0 : i64
      %ddok = arith.cmpi eq, %dd, %c2 : i64
      %yok = arith.cmpi sgt, %y, %c0 : i64
      %dq = arith.andi %ddok, %yok : i1
      %a6 = llvm.call @t_expect(%a5, %dq, %c7) : (i64, i1, i64) -> i64
      %pd = func.call @fake_entries(%sh2, %nkeys, %f) : (!llvm.ptr, i64, i1) -> i64
      %pdok = arith.cmpi eq, %pd, %c0 : i64
      %a7 = llvm.call @t_expect(%a6, %pdok, %c8) : (i64, i1, i64) -> i64
      %um = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %umok = arith.cmpi eq, %um, %c0 : i64
      %a8 = llvm.call @t_expect(%a7, %umok, %c9) : (i64, i1, i64) -> i64
      %bad = arith.cmpi ne, %a8, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a8) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a8 : i64
    }
    return %r : i64
  }
}
