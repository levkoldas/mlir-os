// Growable u64 -> u64 hash map: a Swiss table (M. Kulukundis, "Designing a
// Fast, Efficient, Cache-friendly Hash Table, Step by Step", CppCon 2017;
// Abseil's raw_hash_set) with F14-style 16-slot groups (N. Bronson, X. Shi,
// "Open-sourcing F14 for faster, more memory-efficient hash tables", 2019)
// and incremental resizing.  Keys are hashed with the shared mix64
// finaliser; every u64 is a valid key or value (0 and -1 included).
//
// Table (one block from alloc, layout @hm in guest/layout/hashmap.mlir):
// groups of 272 bytes, each its 16 control bytes, then the 16 keys, then
// the 16 values (key j at byte 16 + 8 j, its value 128 bytes further), so
// a probe's control bytes and candidate keys share a page (one TLB miss
// per group) and mostly the control bytes' line and the next one; a value
// is loaded only for a matching key.  A control byte is EMPTY (0x80),
// DELETED (0xFE, a tombstone) or FULL: the low 7 bits of the key's hash
// (h2).  The remaining bits h1 = h >> 7 choose the home group; probing visits
// groups h1, h1 + 1, h1 + 3, h1 + 6, ... (triangular numbers mod the
// power-of-two group count, which visit every group).  In each group one
// SSE2 compare of the 16 control bytes with h2 (vector<16xi8> == splat,
// bitcast to i16, i.e. pcmpeqb + pmovmskb) yields the candidate slots;
// only those keys are compared, a false candidate has probability 2^-7 per
// full slot.  A probe ends at a group holding an EMPTY byte.  Deletion
// writes EMPTY when the slot's group still has an EMPTY byte (no probe ever
// passed that group, so none needs it) and DELETED otherwise.
//
// Load and growth: at most 7/8 of the slots are FULL or DELETED.  An insert
// that would exceed it either doubles the table, when the live entries
// exceed 25/32 of the slots, or else purges the tombstones in place
// (Abseil's threshold; the in-place rebuild of Abseil's
// DropDeletesWithoutResize and hashbrown's rehash_in_place): a map that
// never holds more than the capacity it was created with never allocates
// after hm_create, so callers with a bounded key set (lru_map, sieve, the
// store cache's ghost map) cannot see hm_put fail.  The purge is O(slots)
// once at least 3/32 of the slots became tombstones since the last one,
// amortised O(1) per deletion.  Doubling is incremental: the old table
// stays readable and every later put and del moves HM_MIGRATE (2) of its
// groups into the new one, marking the moved slots DELETED in the old
// table, which is freed after its last group.  Each key lives in exactly
// one table; lookups probe the current table, then the old one while a
// migration is in progress; updates of a key still in the old table change
// it there; inserts go to the current table.  The new table cannot fill
// before the old one is drained (it receives at most 7/16 of its slots
// from the old table plus one insert per op for old groups / 2 ops, below
// its 7/8 limit), so no operation rehashes
// more than 2 groups (32 entries); were it ever full, the next insert
// would first finish the migration.
//
// Batched lookups (hm_get_batch): the hashes of up to HM_BATCH (8) keys are
// computed first and the home control group of each (in both tables during
// a migration) is prefetched; a second pass matches each home group and
// prefetches the slot of its first candidate; a third pass probes.  The
// independent cache misses of a batch overlap (memory-level parallelism,
// as in group prefetching for hash joins: S. Chen, A. Ailamaki, P. Gibbons,
// T. Mowry, "Improving Hash Join Performance through Prefetching", ICDE
// 2004).
//
// API (every operation takes the instance first):
//   hm_create(cap) -> ptr        room for >= cap live entries: while it
//                                holds at most cap, no operation
//                                allocates; null when allocation fails
//   hm_destroy(m)                frees the tables and the instance
//   hm_put(m, key, val) -> i64   0 inserted, 1 updated, -1 alloc failure
//                                of a doubling (map unchanged)
//   hm_get(m, key, out) -> i64   1 found (value stored to *out when out is
//                                non-null), 0 absent
//   hm_get_batch(m, keys, n, vals) -> mask
//                                looks up keys[0, n), n <= 64: bit i of the
//                                result set when keys[i] is present, with
//                                its value in vals[i] (vals[i] untouched
//                                otherwise)
//   hm_del(m, key) -> i64        1 removed, 0 absent
//
// Complexity: get/put/del expected O(1) probes at load <= 7/8, each probe
// one 16-byte compare; put/del additionally move at most 32 entries of a
// doubling (no O(n) pause for growth); a put that purges tombstones in
// place is O(slots), amortised O(1) over the deletions that made them;
// hm_get_batch O(n).  Space: 64-byte instance + 17 bytes per slot, slots
// <= 2.6 * live entries after doubling (two tables during a migration).
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @mix64(i64) -> i64

  // Group gi of table t (16 control bytes, 16 keys, 16 values).
  func.func private @hm_gptr(%t: !llvm.ptr, %gi: i64) -> !llvm.ptr {
    %c272 = arith.constant 272 : i64
    %o = arith.muli %gi, %c272 : i64
    %p = llvm.getelementptr %t[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // Control byte of slot s of table t.
  func.func private @hm_cptr(%t: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %gi = arith.shrui %s, %c4 : i64
    %j = arith.andi %s, %c15 : i64
    %gp = func.call @hm_gptr(%t, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
    %p = llvm.getelementptr %gp[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }

  // The key of slot s of table t; its value is 16 words further.
  func.func private @hm_keyp(%t: !llvm.ptr, %s: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %gi = arith.shrui %s, %c4 : i64
    %j = arith.andi %s, %c15 : i64
    %gp = func.call @hm_gptr(%t, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
    %w = arith.addi %j, %c2 : i64
    %p = llvm.getelementptr %gp[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    return %p : !llvm.ptr
  }

  // Control bytes of group gi.
  func.func private @hm_group(%t: !llvm.ptr, %gi: i64) -> vector<16xi8> {
    %p = func.call @hm_gptr(%t, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
    %v = llvm.load %p {alignment = 16 : i64} : !llvm.ptr -> vector<16xi8>
    return %v : vector<16xi8>
  }

  // Bit mask of the control bytes equal to b.
  func.func private @hm_eq(%v: vector<16xi8>, %b: i8) -> i64 {
    %s = vector.broadcast %b : i8 to vector<16xi8>
    %e = arith.cmpi eq, %v, %s : vector<16xi8>
    %m = llvm.bitcast %e : vector<16xi1> to i16
    %r = arith.extui %m : i16 to i64
    return %r : i64
  }

  // Bit mask of the EMPTY or DELETED control bytes (top bit set).
  func.func private @hm_free_mask(%v: vector<16xi8>) -> i64 {
    %z = arith.constant dense<0> : vector<16xi8>
    %e = arith.cmpi slt, %v, %z : vector<16xi8>
    %m = llvm.bitcast %e : vector<16xi1> to i16
    %r = arith.extui %m : i16 to i64
    return %r : i64
  }

  // Home group of hash h in a table of g groups, and h's control byte.
  func.func private @hm_home(%h: i64, %g: i64) -> (i64, i8) {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %mask = arith.subi %g, %c1 : i64
    %h1 = arith.shrui %h, %c7 : i64
    %g0 = arith.andi %h1, %mask : i64
    %h2 = arith.andi %h, %c127 : i64
    %tag = arith.trunci %h2 : i64 to i8
    return %g0, %tag : i64, i8
  }

  // The slot among the candidates m (bits) of group gi whose key is key,
  // or -1.
  func.func private @hm_scan(%t: !llvm.ptr, %gi: i64, %m: i64, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %base = arith.shli %gi, %c4 : i64
    %r:2 = scf.while (%mm = %m, %res = %cm1) : (i64, i64) -> (i64, i64) {
      %left = arith.cmpi ne, %mm, %c0 : i64
      %none = arith.cmpi slt, %res, %c0 : i64
      %more = arith.andi %left, %none : i1
      scf.condition(%more) %mm, %res : i64, i64
    } do {
    ^bb0(%bm: i64, %br: i64):
      %j = math.cttz %bm : i64
      %s = arith.addi %base, %j : i64
      %p = func.call @hm_keyp(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = llvm.load %p : !llvm.ptr -> i64
      %eq = arith.cmpi eq, %k, %key : i64
      %res2 = arith.select %eq, %s, %cm1 : i64
      %bm1 = arith.subi %bm, %c1 : i64
      %rest = arith.andi %bm, %bm1 : i64
      scf.yield %rest, %res2 : i64, i64
    }
    return %r#1 : i64
  }

  // Slot of key (hash h) in table t of g groups, or -1, and whether the
  // last group probed (the slot's group on a hit) holds an EMPTY byte.
  func.func private @hm_tfind(%t: !llvm.ptr, %g: i64, %key: i64, %h: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %empty = arith.constant -128 : i8
    %true = arith.constant true
    %mask = arith.subi %g, %c1 : i64
    %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
    %r:4 = scf.while (%gi = %home#0, %step = %c1) : (i64, i64) -> (i64, i64, i64, i1) {
      %v = func.call @hm_group(%t, %gi) : (!llvm.ptr, i64) -> vector<16xi8>
      %m = func.call @hm_eq(%v, %home#1) : (vector<16xi8>, i8) -> i64
      %hit = func.call @hm_scan(%t, %gi, %m, %key) : (!llvm.ptr, i64, i64, i64) -> i64
      %em = func.call @hm_eq(%v, %empty) : (vector<16xi8>, i8) -> i64
      %found = arith.cmpi sge, %hit, %c0 : i64
      %end = arith.cmpi ne, %em, %c0 : i64
      %stop = arith.ori %found, %end : i1
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %gi, %step, %hit, %end : i64, i64, i64, i1
    } do {
    ^bb0(%bg: i64, %bs: i64, %bh: i64, %be: i1):
      %ng0 = arith.addi %bg, %bs : i64
      %ng = arith.andi %ng0, %mask : i64
      %ns = arith.addi %bs, %c1 : i64
      scf.yield %ng, %ns : i64, i64
    }
    return %r#2, %r#3 : i64, i1
  }

  // Pair of key (hash h) in the current table, else in the table being
  // migrated; null when absent.
  func.func private @hm_lookup(%self: !llvm.ptr, %key: i64, %h: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
    %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
    %s:2 = func.call @hm_tfind(%t, %g, %key, %h) : (!llvm.ptr, i64, i64, i64) -> (i64, i1)
    %in = arith.cmpi sge, %s#0, %c0 : i64
    %r = scf.if %in -> (!llvm.ptr) {
      %p = func.call @hm_keyp(%t, %s#0) : (!llvm.ptr, i64) -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      %o = layout.load %self, @hm::@old : !llvm.ptr -> !llvm.ptr
      %mig = llvm.icmp "ne" %o, %null : !llvm.ptr
      %q = scf.if %mig -> (!llvm.ptr) {
        %og = layout.load %self, @hm::@old_groups : !llvm.ptr -> i64
        %os:2 = func.call @hm_tfind(%o, %og, %key, %h) : (!llvm.ptr, i64, i64, i64) -> (i64, i1)
        %oin = arith.cmpi sge, %os#0, %c0 : i64
        %qq = scf.if %oin -> (!llvm.ptr) {
          %p = func.call @hm_keyp(%o, %os#0) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %p : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        scf.yield %qq : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %q : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  // The first EMPTY or DELETED slot of hash h's probe sequence in table t
  // of g groups (one must exist).
  func.func private @hm_tfree(%t: !llvm.ptr, %g: i64, %h: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %mask = arith.subi %g, %c1 : i64
    %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
    %r:3 = scf.while (%gi = %home#0, %step = %c1) : (i64, i64) -> (i64, i64, i64) {
      %v = func.call @hm_group(%t, %gi) : (!llvm.ptr, i64) -> vector<16xi8>
      %fm = func.call @hm_free_mask(%v) : (vector<16xi8>) -> i64
      %none = arith.cmpi eq, %fm, %c0 : i64
      scf.condition(%none) %gi, %step, %fm : i64, i64, i64
    } do {
    ^bb0(%bg: i64, %bs: i64, %bf: i64):
      %ng0 = arith.addi %bg, %bs : i64
      %ng = arith.andi %ng0, %mask : i64
      %ns = arith.addi %bs, %c1 : i64
      scf.yield %ng, %ns : i64, i64
    }
    %j = math.cttz %r#2 : i64
    %base = arith.shli %r#0, %c4 : i64
    %s = arith.addi %base, %j : i64
    return %s : i64
  }

  // Stores an absent key into table t of g groups (which has a free slot)
  // at the first EMPTY or DELETED slot of its probe sequence; returns 1
  // when that slot was EMPTY (one more used slot), else 0.
  func.func private @hm_tput(%t: !llvm.ptr, %g: i64, %h: i64, %key: i64, %val: i64) -> i64 {
    %empty = arith.constant -128 : i8
    %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
    %s = func.call @hm_tfree(%t, %g, %h) : (!llvm.ptr, i64, i64) -> i64
    %cp = func.call @hm_cptr(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %old = llvm.load %cp : !llvm.ptr -> i8
    %was = arith.cmpi eq, %old, %empty : i8
    llvm.store %home#1, %cp : i8, !llvm.ptr
    %p = func.call @hm_keyp(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %key, %p : i64, !llvm.ptr
    %vp = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %val, %vp : i64, !llvm.ptr
    %r1 = arith.extui %was : i1 to i64
    return %r1 : i64
  }

  // Frees slot s of table t: EMPTY when its group (already loaded by the
  // probe that found s: has_empty) holds an EMPTY byte, else DELETED.  With
  // aligned 16-slot groups this is Abseil's "was never full" test made
  // exact: a probe passes a group only while it has no EMPTY byte, and a
  // group without one never regains one before a rebuild, so no probe
  // sequence of a live key has passed a group that still holds an EMPTY.
  // One byte store; returns 1 when the slot became EMPTY.
  func.func private @hm_terase(%t: !llvm.ptr, %s: i64, %has_empty: i1) -> i64 {
    %empty = arith.constant -128 : i8
    %deleted = arith.constant -2 : i8
    %b = arith.select %has_empty, %empty, %deleted : i8
    %cp = func.call @hm_cptr(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %b, %cp : i8, !llvm.ptr
    %r = arith.extui %has_empty : i1 to i64
    return %r : i64
  }

  // A table of g groups with every slot EMPTY, or null.
  func.func private @hm_talloc(%g: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c272 = arith.constant 272 : i64
    %empty = arith.constant dense<-128> : vector<16xi8>
    %null = llvm.mlir.zero : !llvm.ptr
    %bytes = arith.muli %g, %c272 : i64
    %t = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %ok {
      scf.for %gi = %c0 to %g step %c1 : i64 {
        %gp = func.call @hm_gptr(%t, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %empty, %gp {alignment = 16 : i64} : vector<16xi8>, !llvm.ptr
      }
    }
    return %t : !llvm.ptr
  }

  // Moves up to n groups of the table being migrated into the current
  // table (the moved slots become DELETED in the old one); frees the old
  // table after its last group.  No-op without a migration.
  func.func private @hm_migrate(%self: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c65535 = arith.constant 65535 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %o = layout.load %self, @hm::@old : !llvm.ptr -> !llvm.ptr
    %mig = llvm.icmp "ne" %o, %null : !llvm.ptr
    scf.if %mig {
      %og = layout.load %self, @hm::@old_groups : !llvm.ptr -> i64
      %cur = layout.load %self, @hm::@cursor : !llvm.ptr -> i64
      %end0 = arith.addi %cur, %n : i64
      %end = arith.minui %end0, %og : i64
      %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
      %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
      %u0 = layout.load %self, @hm::@used : !llvm.ptr -> i64
      %dsplat = arith.constant dense<-2> : vector<16xi8>
      %zero = arith.constant dense<0> : vector<16xi8>
      %used = scf.for %gi = %cur to %end step %c1 iter_args(%u = %u0) -> (i64) : i64 {
        %v = func.call @hm_group(%o, %gi) : (!llvm.ptr, i64) -> vector<16xi8>
        %fm = func.call @hm_free_mask(%v) : (vector<16xi8>) -> i64
        %full = arith.xori %fm, %c65535 : i64
        %base = arith.shli %gi, %c4 : i64
        %r:2 = scf.while (%mm = %full, %uu = %u) : (i64, i64) -> (i64, i64) {
          %left = arith.cmpi ne, %mm, %c0 : i64
          scf.condition(%left) %mm, %uu : i64, i64
        } do {
        ^bb0(%bm: i64, %bu: i64):
          %j = math.cttz %bm : i64
          %s = arith.addi %base, %j : i64
          %p = func.call @hm_keyp(%o, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          %k = llvm.load %p : !llvm.ptr -> i64
          %vp = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
          %val = llvm.load %vp : !llvm.ptr -> i64
          %h = llvm.call @mix64(%k) : (i64) -> i64
          %add = func.call @hm_tput(%t, %g, %h, %k, %val) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %bu1 = arith.addi %bu, %add : i64
          %bm1 = arith.subi %bm, %c1 : i64
          %rest = arith.andi %bm, %bm1 : i64
          scf.yield %rest, %bu1 : i64, i64
        }
        %isfull = arith.cmpi sge, %v, %zero : vector<16xi8>
        %nv = arith.select %isfull, %dsplat, %v : vector<16xi1>, vector<16xi8>
        %gp = func.call @hm_gptr(%o, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.store %nv, %gp {alignment = 16 : i64} : vector<16xi8>, !llvm.ptr
        scf.yield %r#1 : i64
      }
      layout.store %used, %self, @hm::@used : i64, !llvm.ptr
      %done = arith.cmpi eq, %end, %og : i64
      scf.if %done {
        llvm.call @free(%o) : (!llvm.ptr) -> ()
        layout.store %null, %self, @hm::@old : !llvm.ptr, !llvm.ptr
        layout.store %c0, %self, @hm::@old_groups : i64, !llvm.ptr
        layout.store %c0, %self, @hm::@cursor : i64, !llvm.ptr
      } else {
        layout.store %end, %self, @hm::@cursor : i64, !llvm.ptr
      }
    }
    return
  }

  // Rebuilds table t of g groups in place without its tombstones (Abseil's
  // DropDeletesWithoutResize, hashbrown's rehash_in_place): every FULL
  // byte becomes DELETED ("to place") and every DELETED one EMPTY; then
  // each slot still marked is placed at the first free slot of its probe
  // sequence.  That slot's group is the marked slot's own group or one
  // probed before it (the marked slot itself is free): in its own group
  // the entry stays; into an EMPTY slot it moves; a slot still marked is
  // swapped with it and the swapped-in entry is placed next.  Every step
  // finalises one entry, so O(slots) overall, and nothing is allocated.
  func.func private @hm_rehash_inplace(%t: !llvm.ptr, %g: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c127 = arith.constant 127 : i64
    %empty = arith.constant -128 : i8
    %deleted = arith.constant -2 : i8
    %esplat = arith.constant dense<-128> : vector<16xi8>
    %dsplat = arith.constant dense<-2> : vector<16xi8>
    %zero = arith.constant dense<0> : vector<16xi8>
    scf.for %gi = %c0 to %g step %c1 : i64 {
      %v = func.call @hm_group(%t, %gi) : (!llvm.ptr, i64) -> vector<16xi8>
      %isfull = arith.cmpi sge, %v, %zero : vector<16xi8>
      %nv = arith.select %isfull, %dsplat, %esplat : vector<16xi1>, vector<16xi8>
      %gp = func.call @hm_gptr(%t, %gi) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.store %nv, %gp {alignment = 16 : i64} : vector<16xi8>, !llvm.ptr
    }
    %n = arith.shli %g, %c4 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %ip = func.call @hm_cptr(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kp = func.call @hm_keyp(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %vp = llvm.getelementptr %kp[16] : (!llvm.ptr) -> !llvm.ptr, i64
      %gi = arith.shrui %i, %c4 : i64
      %steps = scf.while (%k = %c0) : (i64) -> i64 {
        %b = llvm.load %ip : !llvm.ptr -> i8
        %pending = arith.cmpi eq, %b, %deleted : i8
        scf.condition(%pending) %k : i64
      } do {
      ^bb0(%k: i64):
        %key = llvm.load %kp : !llvm.ptr -> i64
        %val = llvm.load %vp : !llvm.ptr -> i64
        %h = llvm.call @mix64(%key) : (i64) -> i64
        %h2 = arith.andi %h, %c127 : i64
        %tag = arith.trunci %h2 : i64 to i8
        %s = func.call @hm_tfree(%t, %g, %h) : (!llvm.ptr, i64, i64) -> i64
        %sg = arith.shrui %s, %c4 : i64
        %same = arith.cmpi eq, %sg, %gi : i64
        scf.if %same {
          llvm.store %tag, %ip : i8, !llvm.ptr
        } else {
          %sp = func.call @hm_cptr(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          %sb = llvm.load %sp : !llvm.ptr -> i8
          llvm.store %tag, %sp : i8, !llvm.ptr
          %skp = func.call @hm_keyp(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          %svp = llvm.getelementptr %skp[16] : (!llvm.ptr) -> !llvm.ptr, i64
          %free = arith.cmpi eq, %sb, %empty : i8
          scf.if %free {
            llvm.store %empty, %ip : i8, !llvm.ptr
          } else {
            %k2 = llvm.load %skp : !llvm.ptr -> i64
            %v2 = llvm.load %svp : !llvm.ptr -> i64
            llvm.store %k2, %kp : i64, !llvm.ptr
            llvm.store %v2, %vp : i64, !llvm.ptr
          }
          llvm.store %key, %skp : i64, !llvm.ptr
          llvm.store %val, %svp : i64, !llvm.ptr
        }
        %k1 = arith.addi %k, %c1 : i64
        scf.yield %k1 : i64
      }
    }
    return
  }

  // Room for one more used slot in the current table.  At the 7/8 limit:
  // finishes a migration in progress (never needed in practice, see the
  // header) and, if still full, starts migrating into a new table of twice
  // the groups when the live entries exceed 25/32 of the slots, else
  // purges the tombstones in place.  0 ok, -1 allocation failure (map
  // unchanged); a map that does not grow never allocates.
  func.func private @hm_reserve(%self: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c14 = arith.constant 14 : i64
    %c25 = arith.constant 25 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
    %limit = arith.muli %g, %c14 : i64
    %u = layout.load %self, @hm::@used : !llvm.ptr -> i64
    %u1 = arith.addi %u, %c1 : i64
    %full = arith.cmpi ugt, %u1, %limit : i64
    %r = scf.if %full -> (i64) {
      %og = layout.load %self, @hm::@old_groups : !llvm.ptr -> i64
      func.call @hm_migrate(%self, %og) : (!llvm.ptr, i64) -> ()
      %u2 = layout.load %self, @hm::@used : !llvm.ptr -> i64
      %u21 = arith.addi %u2, %c1 : i64
      %still = arith.cmpi ugt, %u21, %limit : i64
      %r2 = scf.if %still -> (i64) {
        %len = layout.load %self, @hm::@len : !llvm.ptr -> i64
        %len1 = arith.addi %len, %c1 : i64
        %l2 = arith.muli %len1, %c2 : i64
        %g25 = arith.muli %g, %c25 : i64
        %grow = arith.cmpi ugt, %l2, %g25 : i64
        %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
        %r3 = scf.if %grow -> (i64) {
          %ng = arith.muli %g, %c2 : i64
          %nt = func.call @hm_talloc(%ng) : (i64) -> !llvm.ptr
          %ok = llvm.icmp "ne" %nt, %null : !llvm.ptr
          %r4 = scf.if %ok -> (i64) {
            layout.store %t, %self, @hm::@old : !llvm.ptr, !llvm.ptr
            layout.store %g, %self, @hm::@old_groups : i64, !llvm.ptr
            layout.store %c0, %self, @hm::@cursor : i64, !llvm.ptr
            layout.store %nt, %self, @hm::@tab : !llvm.ptr, !llvm.ptr
            layout.store %ng, %self, @hm::@groups : i64, !llvm.ptr
            layout.store %c0, %self, @hm::@used : i64, !llvm.ptr
            scf.yield %c0 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %r4 : i64
        } else {
          // No migration is left: len counts the current table only.
          func.call @hm_rehash_inplace(%t, %g) : (!llvm.ptr, i64) -> ()
          layout.store %len, %self, @hm::@used : i64, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  func.func @hm_create(%cap: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c25 = arith.constant 25 : i64
    %limit = arith.constant 1125899906842624 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %huge = arith.cmpi sgt, %cap, %limit : i64
    %r = scf.if %huge -> (!llvm.ptr) {
      scf.yield %null : !llvm.ptr
    } else {
      // Smallest power-of-two group count g with 25/32 * 16 g >= cap.
      %want = arith.maxsi %cap, %c0 : i64
      %want2 = arith.muli %want, %c2 : i64
      %groups = scf.while (%g = %c1) : (i64) -> i64 {
        %room = arith.muli %g, %c25 : i64
        %small = arith.cmpi slt, %room, %want2 : i64
        scf.condition(%small) %g : i64
      } do {
      ^bb0(%bg: i64):
        %ng = arith.muli %bg, %c2 : i64
        scf.yield %ng : i64
      }
      %sz = layout.size @hm
      %self = llvm.call @alloc(%sz) : (i64) -> !llvm.ptr
      %sok = llvm.icmp "ne" %self, %null : !llvm.ptr
      %m = scf.if %sok -> (!llvm.ptr) {
        %t = func.call @hm_talloc(%groups) : (i64) -> !llvm.ptr
        %tok = llvm.icmp "ne" %t, %null : !llvm.ptr
        %mm = scf.if %tok -> (!llvm.ptr) {
          layout.store %t, %self, @hm::@tab : !llvm.ptr, !llvm.ptr
          layout.store %groups, %self, @hm::@groups : i64, !llvm.ptr
          layout.store %c0, %self, @hm::@used : i64, !llvm.ptr
          layout.store %c0, %self, @hm::@len : i64, !llvm.ptr
          layout.store %null, %self, @hm::@old : !llvm.ptr, !llvm.ptr
          layout.store %c0, %self, @hm::@old_groups : i64, !llvm.ptr
          layout.store %c0, %self, @hm::@cursor : i64, !llvm.ptr
          scf.yield %self : !llvm.ptr
        } else {
          llvm.call @free(%self) : (!llvm.ptr) -> ()
          scf.yield %null : !llvm.ptr
        }
        scf.yield %mm : !llvm.ptr
      } else {
        scf.yield %null : !llvm.ptr
      }
      scf.yield %m : !llvm.ptr
    }
    return %r : !llvm.ptr
  }

  func.func @hm_destroy(%self: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %live = llvm.icmp "ne" %self, %null : !llvm.ptr
    scf.if %live {
      %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
      %o = layout.load %self, @hm::@old : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%t) : (!llvm.ptr) -> ()
      llvm.call @free(%o) : (!llvm.ptr) -> ()
      llvm.call @free(%self) : (!llvm.ptr) -> ()
    }
    return
  }

  func.func @hm_get(%self: !llvm.ptr, %key: i64, %out: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %p = func.call @hm_lookup(%self, %key, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %p, %null : !llvm.ptr
    %want = llvm.icmp "ne" %out, %null : !llvm.ptr
    %store = arith.andi %found, %want : i1
    scf.if %store {
      %vp = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
      %v = llvm.load %vp : !llvm.ptr -> i64
      llvm.store %v, %out : i64, !llvm.ptr
    }
    %r = arith.extui %found : i1 to i64
    return %r : i64
  }

  // Prefetches (read, high locality) the line at p.
  func.func private @hm_prefetch(%p: !llvm.ptr) {
    "llvm.intr.prefetch"(%p) <{rw = 0 : i32, hint = 3 : i32, cache = 1 : i32}> : (!llvm.ptr) -> ()
    return
  }

  // Prefetches the home control group of hash h in table t of g groups.
  func.func private @hm_prefetch_home(%t: !llvm.ptr, %g: i64, %h: i64) {
    %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
    %p = func.call @hm_gptr(%t, %home#0) : (!llvm.ptr, i64) -> !llvm.ptr
    func.call @hm_prefetch(%p) : (!llvm.ptr) -> ()
    return
  }

  // Prefetches the line after the control bytes of the home group of hash
  // h.  Inserts take the lowest free slot of a group (cttz), so at the
  // load factors the map keeps most keys sit in its first slots: key j
  // starts 16 + 8 j bytes into the group, so the first keys share the
  // control bytes' line and the next eight or so the following line.  An
  // erase expects to find its key, so the probable key line is requested
  // with the control line instead of after the tag match.
  func.func private @hm_prefetch_group(%t: !llvm.ptr, %g: i64, %h: i64) {
    %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
    %p = func.call @hm_gptr(%t, %home#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %p1 = llvm.getelementptr %p[64] : (!llvm.ptr) -> !llvm.ptr, i8
    func.call @hm_prefetch(%p1) : (!llvm.ptr) -> ()
    return
  }

  func.func @hm_get_batch(%self: !llvm.ptr, %keys: !llvm.ptr, %n0: i64, %vals: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %bn = layout.constant @HM_BATCH
    %n = arith.minui %n0, %c64 : i64
    %hs = llvm.alloca %bn x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
    %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
    %o = layout.load %self, @hm::@old : !llvm.ptr -> !llvm.ptr
    %og = layout.load %self, @hm::@old_groups : !llvm.ptr -> i64
    %mig = llvm.icmp "ne" %o, %null : !llvm.ptr
    %mask = scf.for %b = %c0 to %n step %bn iter_args(%acc = %c0) -> (i64) : i64 {
      %rest = arith.subi %n, %b : i64
      %cnt = arith.minui %rest, %bn : i64
      // Hash every key, prefetch its home groups.
      scf.for %j = %c0 to %cnt step %c1 : i64 {
        %i = arith.addi %b, %j : i64
        %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %h = llvm.call @mix64(%k) : (i64) -> i64
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %h, %hp : i64, !llvm.ptr
        func.call @hm_prefetch_home(%t, %g, %h) : (!llvm.ptr, i64, i64) -> ()
        scf.if %mig {
          func.call @hm_prefetch_home(%o, %og, %h) : (!llvm.ptr, i64, i64) -> ()
        }
      }
      // Match each home group, prefetch the first candidate's key.
      scf.for %j = %c0 to %cnt step %c1 : i64 {
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %home:2 = func.call @hm_home(%h, %g) : (i64, i64) -> (i64, i8)
        %v = func.call @hm_group(%t, %home#0) : (!llvm.ptr, i64) -> vector<16xi8>
        %m = func.call @hm_eq(%v, %home#1) : (vector<16xi8>, i8) -> i64
        %any = arith.cmpi ne, %m, %c0 : i64
        scf.if %any {
          %jj = math.cttz %m : i64
          %base = arith.shli %home#0, %c4 : i64
          %s = arith.addi %base, %jj : i64
          %p = func.call @hm_keyp(%t, %s) : (!llvm.ptr, i64) -> !llvm.ptr
          func.call @hm_prefetch(%p) : (!llvm.ptr) -> ()
        }
      }
      // Probe.
      %bm = scf.for %j = %c0 to %cnt step %c1 iter_args(%a = %acc) -> (i64) : i64 {
        %i = arith.addi %b, %j : i64
        %kp = llvm.getelementptr %keys[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %kp : !llvm.ptr -> i64
        %hp = llvm.getelementptr %hs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %h = llvm.load %hp : !llvm.ptr -> i64
        %p = func.call @hm_lookup(%self, %k, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %found = llvm.icmp "ne" %p, %null : !llvm.ptr
        %a2 = scf.if %found -> (i64) {
          %vp = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
          %v = llvm.load %vp : !llvm.ptr -> i64
          %op = llvm.getelementptr %vals[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %v, %op : i64, !llvm.ptr
          %bit = arith.shli %c1, %i : i64
          %a1 = arith.ori %a, %bit : i64
          scf.yield %a1 : i64
        } else {
          scf.yield %a : i64
        }
        scf.yield %a2 : i64
      }
      scf.yield %bm : i64
    }
    return %mask : i64
  }

  func.func @hm_put(%self: !llvm.ptr, %key: i64, %val: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %p = func.call @hm_lookup(%self, %key, %h) : (!llvm.ptr, i64, i64) -> !llvm.ptr
    %found = llvm.icmp "ne" %p, %null : !llvm.ptr
    %r = scf.if %found -> (i64) {
      %vp = llvm.getelementptr %p[16] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %val, %vp : i64, !llvm.ptr
      scf.yield %c1 : i64
    } else {
      %rr = func.call @hm_reserve(%self) : (!llvm.ptr) -> i64
      %ok = arith.cmpi eq, %rr, %c0 : i64
      %ins = scf.if %ok -> (i64) {
        %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
        %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
        %add = func.call @hm_tput(%t, %g, %h, %key, %val) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %u = layout.load %self, @hm::@used : !llvm.ptr -> i64
        %u1 = arith.addi %u, %add : i64
        layout.store %u1, %self, @hm::@used : i64, !llvm.ptr
        %len = layout.load %self, @hm::@len : !llvm.ptr -> i64
        %len1 = arith.addi %len, %c1 : i64
        layout.store %len1, %self, @hm::@len : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %ins : i64
    }
    %step = layout.constant @HM_MIGRATE
    func.call @hm_migrate(%self, %step) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }

  func.func @hm_del(%self: !llvm.ptr, %key: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.call @mix64(%key) : (i64) -> i64
    %t = layout.load %self, @hm::@tab : !llvm.ptr -> !llvm.ptr
    %g = layout.load %self, @hm::@groups : !llvm.ptr -> i64
    func.call @hm_prefetch_group(%t, %g, %h) : (!llvm.ptr, i64, i64) -> ()
    %s:2 = func.call @hm_tfind(%t, %g, %key, %h) : (!llvm.ptr, i64, i64, i64) -> (i64, i1)
    %in = arith.cmpi sge, %s#0, %c0 : i64
    %r = scf.if %in -> (i64) {
      %e = func.call @hm_terase(%t, %s#0, %s#1) : (!llvm.ptr, i64, i1) -> i64
      scf.if %s#1 {
        %u = layout.load %self, @hm::@used : !llvm.ptr -> i64
        %u1 = arith.subi %u, %e : i64
        layout.store %u1, %self, @hm::@used : i64, !llvm.ptr
      }
      scf.yield %c1 : i64
    } else {
      %o = layout.load %self, @hm::@old : !llvm.ptr -> !llvm.ptr
      %mig = llvm.icmp "ne" %o, %null : !llvm.ptr
      %rr = scf.if %mig -> (i64) {
        %og = layout.load %self, @hm::@old_groups : !llvm.ptr -> i64
        %os:2 = func.call @hm_tfind(%o, %og, %key, %h) : (!llvm.ptr, i64, i64, i64) -> (i64, i1)
        %oin = arith.cmpi sge, %os#0, %c0 : i64
        scf.if %oin {
          %e = func.call @hm_terase(%o, %os#0, %os#1) : (!llvm.ptr, i64, i1) -> i64
        }
        %x = arith.extui %oin : i1 to i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %rr : i64
    }
    %len = layout.load %self, @hm::@len : !llvm.ptr -> i64
    %len1 = arith.subi %len, %r : i64
    layout.store %len1, %self, @hm::@len : i64, !llvm.ptr
    %step = layout.constant @HM_MIGRATE
    func.call @hm_migrate(%self, %step) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }
}
