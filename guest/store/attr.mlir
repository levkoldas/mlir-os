// Object attributes (spec §12.1): typed key -> value pairs attached to a
// store object (string, integer or decimal values), stored compactly and
// indexed for lookup by value.
//
// Storage (every structure is ordinary store state, so attributes are
// durable, crash-consistent and seen by shard snapshots like objects):
//   key dictionary  one object on shard 0 (collection @ATTR_COLL, key 0)
//                   holding every key ever used as varint length + bytes in
//                   id order; keys are interned to dense ids (dictionary
//                   encoding, Abadi et al., SIGMOD 2006; resident while
//                   mounted, see Concurrency), so each blob stores a small
//                   id instead of the key bytes.
//   blob            per object with attributes, an object on the same
//                   shard named by collection @ATTR_COLL (key = object id):
//     varint count, then per attribute in ascending key id
//       varint key id - previous key id (delta coding of the sorted ids)
//       u8 kind (@ATTR_STR / @ATTR_INT / @ATTR_DEC)
//       string: varint length, bytes; integer: zigzag varint
//       (lib/compress/varint.mlir); decimal: nothing here
//     then, when there are decimals, their column: u8 E (the largest
//     scale), u8 k, and per vector of up to 64 values an exception bitmap
//     and zigzag varints of the ALP encoding (lib/compress/alp.mlir; A.
//     Afroozeh, L. Kuffo, P. Boncz, "ALP: Adaptive Lossless floating-Point
//     Compression", SIGMOD 2024) of the values as integers num * 10^(E -
//     scale): those divisible by 10^k are stored divided by it, the rest
//     verbatim.  k is the exponent in 0..E giving the fewest bytes (ALP's
//     exponent/factor search, over all values instead of a sample).
//     Decimals are canonical (no trailing zero digit), so decoding divides
//     back and strips the zeros the common scale added.
//   index           secondary indexes (store/collection.mlir) per key:
//                   @ATTR_IDX_NUM | key id over numbers, the secondary key
//                   the IEEE-754 double of the value with its bits mapped
//                   to unsigned order (sign set: all bits flipped, else the
//                   sign bit set; a range is scanned 8 doubles wider on
//                   each side, since the key of a value with more than 53
//                   significant bits is rounded twice); @ATTR_IDX_STR |
//                   key id over strings,
//                   the secondary key xxh64 of the bytes.  Candidates are
//                   checked against the exact value (decimal comparison in
//                   128-bit integers, byte comparison), so rounding and
//                   hash collisions never produce wrong matches.
// Every update (blob replaced by a new object, collection entry, index
// entries, dictionary append) is one transaction (store/txn.mlir): two-
// phase across shards when the object is not on shard 0 and the key is
// new.
//
// Concurrency (no module lock; lock order: blob stripe -> append lock ->
// the transaction's commit queues and shard locks):
//   dictionary  resident per mounted volume (@attr_dict at @store::@attr,
//               read from the dictionary object on first use, published
//               by CAS).  Keys by content in an insert-only open-
//               addressing table (xxh64, linear probing, load <= 1/2)
//               whose slots are stored with release, so a lookup never
//               locks or writes; a full table is replaced by one twice
//               the size (release store), the old one kept until unmount
//               (all of them together smaller than the current one).  Ids
//               to keys through a directory of chunks of 16 << c entries
//               (Dechev, Pirkelbauer, Stroustrup, "Lock-free dynamically
//               resizable arrays", OPODIS 2006; one writer, so no CAS).
//               lib/container/lfhash.mlir is not used: its members are
//               unique u64 keys (byte keys would need collision chains),
//               each set owns a reclamation domain that is never freed
//               (one per mount) and at most CR_MAX_RECORDS readers may hold
//               records at once; a table with one writer and no removals
//               needs no reclamation at all.
//               A key new to the volume is added under the append lock (a
//               sleeping mutex, sync/mutex.mlir), held across the
//               transaction that appends it to the dictionary object
//               together with the first blob that uses it.  Its id is the
//               count of keys, so ids stay positions in the dictionary
//               object (the on-disk format is unchanged); the entry, its
//               directory chunk and table room are allocated before the
//               commit and published only after it succeeded (directory
//               slot, table slot, then the count with release).  So a key
//               is found only once it is durable, a transaction using a
//               found key always follows the one that persisted it, and a
//               failed creation leaves nothing behind (a commit that fails
//               after installing its updates fails the volume,
//               st_set_failed, so its id is never handed out again).  A task missing the
//               same key meanwhile waits on the append lock and finds it.
//   blobs       the read-modify-write of one object's blob and index
//               entries is serialised by one of @ATTR_STRIPES sleeping
//               mutexes, chosen by Fibonacci hashing of the object id
//               (lock striping); the commit takes only the transaction's
//               shard locks.  Updates of different objects run in parallel
//               up to their shards' commit queues.
//   reads       attr_scan and attr_find take no attribute lock: the key
//               lookup is lock-free, blobs and indexes are read through
//               the store's own reader protocols.  A blob naming an id at
//               or above the published count comes from a creation between
//               its commit and its publication: the reader waits for the
//               append lock once.
//
// API (st = mounted store, oid an object id; key (ptr, klen) 1..64 bytes;
// val = @attr_val; errors negative errno):
//   attr_set(st, oid, key, klen, val) -> 0 | -ENOENT (no object) |
//       -EINVAL (bad key or value) | -ERANGE (a decimal does not fit the
//       blob's common scale in 64 bits) | -EFBIG (blob over 64 KiB) | err
//   attr_del(st, oid, key, klen) -> 0 | -ENOENT | err
//   attr_scan(st, oid, snap, key, klen, cb, cx) -> attributes reported |
//       err: cb(cx, kptr, klen, val) -> i64 for each attribute of oid in
//       key id order (only `key` when key is non-null: -ENOENT when it is
//       absent); snap 0 reads the live state, else a shard snapshot of the
//       object's shard.  A nonzero cb result stops the scan.
//   attr_find(st, key, klen, lo, hi, cb, cx) -> objects reported | err:
//       cb(cx, oid, val) -> i64 for every object whose attribute `key`
//       equals lo (hi null; lo null: any value) or, for numbers, lies in
//       [lo, hi]; by shard, then index order; -EINVAL for a range whose
//       bounds are not both numbers (or hi without lo)
//   attr_select(st, preds, npred, out) -> objects | err: the objects
//       matching a query in disjunctive normal form: npred @attr_pred
//       records, the predicates of one alternative ANDed, alternatives
//       (alt = 1 starts one) ORed; *out receives the result as a Roaring
//       bitmap (lib/container/roaring.mlir; ids are shard << 56 | seq, so
//       64-bit keys), which the caller frees with roaring_free.  Each
//       predicate's ids (attr_find) are sorted with algo.sort
//       (IPS4o for large sets), bulk-built into a bitmap and run-optimized
//       (ids of one shard are mostly consecutive).  From @ATTR_SELECT_PAR
//       predicates on they are evaluated as parallel tasks (one
//       work.parallel_for iteration each, the bitmap into its own slot).
//       Bitmaps are combined by a parallel pairwise reduction: each level
//       orders its bitmaps by cardinality and combines neighbours (the
//       smallest with the next smallest, and so on; the odd largest one
//       goes up unchanged), its pairs as parallel tasks from
//       @ATTR_PAIR_PAR pairs on; an alternative's AND stops at an empty
//       bitmap.  The alternatives are ANDed in parallel, then ORed the same
//       way.  No lock is held: an update during the select may be seen by
//       some predicates only.
//       Measured (test_store_attr_par_bench, 512 objects, a build with
//       @ATTR_SELECT_PAR 1, 4 vCPUs pinned to host E-cores 12-15 with
//       every vCPU thread SCHED_RR, so the host never preempts them;
//       serial reference / parallel, median of 9 rounds per boot, 3
//       boots): 1 predicate 0.96, 0.99, 0.98 (one task, nothing to
//       split); 2 broad 1.16, 0.98, 1.07; 4 broad 1.38, 0.98, 1.35; 8
//       broad in 2 alternatives 1.45, 1.48, 1.43; 2 selective 1.08, 1.05,
//       1.13; 4 selective 1.23, 1.10, 1.24.  Crossover, @ATTR_SELECT_PAR:
//       2 predicates.  (The earlier figures, 8 predicates 52 ms parallel
//       against 14 ms serial, came from a host at load ~100 on 20 cores:
//       its vCPU steal stalled every join, not the index scans.)  The
//       select test draws queries of 1 to 12 predicates, so both paths
//       run and are checked against the serial reference.
//   attr_delete_object(st, oid) -> 0 | -ENOENT | err: deletes the object
//       together with its attributes (blob, collection and index entries)
//       in one transaction
//   st_attr_free(st): frees the volume's resident dictionary (store/
//       store_sb.mlir st_destroy)
// Strings and keys passed to callbacks are valid during the call only.
// Complexity: set/del O(k + B + log n) for a key of k bytes and B blob
// bytes (decode, re-encode with the O(E * D) factor search over D
// decimals) plus one transaction; a new key adds O(1) amortised (table
// growth O(K) for K keys, once per doubling); scan O(k + B); find O(k +
// log n + m (B + log n)) for m index candidates; the first use per mount
// reads the dictionary, O(K).  select: find per predicate, O(m) to sort
// its m ids (radix or parallel samplesort) and build its bitmap, and
// O(containers) per AND/OR; span: the slowest predicate plus
// ceil(log2 p) combine levels for p predicates.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.func @mutex_lock(!llvm.ptr)
  llvm.func @mutex_unlock(!llvm.ptr)
  llvm.func @vi_encode(i64, !llvm.ptr) -> i64
  llvm.func @vi_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @vi_senc(i64, !llvm.ptr) -> i64
  llvm.func @vi_sdec(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @alp_encode(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alp_decode(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snap_read(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @snap_coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_delete(!llvm.ptr, i64) -> i64
  llvm.func @txn_coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_coll_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_sidx_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_sidx_del(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_abort(!llvm.ptr)
  llvm.func @roaring_from_sorted(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @roaring_optimize(!llvm.ptr) -> i64
  llvm.func @roaring_and(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_or(!llvm.ptr, !llvm.ptr) -> !llvm.ptr
  llvm.func @roaring_cardinality(!llvm.ptr) -> i64
  llvm.func @roaring_free(!llvm.ptr)

  // ---- small helpers -----------------------------------------------------
  func.func private @free_opt(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %some = llvm.icmp "ne" %p, %z : !llvm.ptr
    scf.if %some {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @pow10(%k: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %r = scf.for %i = %c0 to %k step %c1 iter_args(%p = %c1) -> (i64) : i64 {
      %q = arith.muli %p, %c10 : i64
      scf.yield %q : i64
    }
    return %r : i64
  }
  // Entry i of an @attr_val array.
  func.func private @ent(%ents: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %sz = layout.size @attr_val
    %o = arith.muli %i, %sz : i64
    %p = llvm.getelementptr %ents[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func private @is_num(%v: !llvm.ptr) -> i1 {
    %k = layout.load %v, @attr_val::@kind : !llvm.ptr -> i64
    %s = layout.constant @ATTR_STR
    %r = arith.cmpi ne, %k, %s : i64
    return %r : i1
  }
  // Scale of a number (0 for integers).
  func.func private @scale_of(%v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %k = layout.load %v, @attr_val::@kind : !llvm.ptr -> i64
    %d = layout.constant @ATTR_DEC
    %isd = arith.cmpi eq, %k, %d : i64
    %s = layout.load %v, @attr_val::@scale : !llvm.ptr -> i64
    %r = arith.select %isd, %s, %c0 : i64
    return %r : i64
  }
  // Strips trailing zero digits of a decimal (canonical form).
  func.func private @canon(%v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %m0 = layout.load %v, @attr_val::@num : !llvm.ptr -> i64
    %s0 = layout.load %v, @attr_val::@scale : !llvm.ptr -> i64
    %res:2 = scf.while (%m = %m0, %s = %s0) : (i64, i64) -> (i64, i64) {
      %pos = arith.cmpi sgt, %s, %c0 : i64
      %rem = arith.remsi %m, %c10 : i64
      %z = arith.cmpi eq, %rem, %c0 : i64
      %go = arith.andi %pos, %z : i1
      scf.condition(%go) %m, %s : i64, i64
    } do {
    ^bb0(%m2: i64, %s2: i64):
      %q = arith.divsi %m2, %c10 : i64
      %s3 = arith.subi %s2, %c1 : i64
      scf.yield %q, %s3 : i64, i64
    }
    layout.store %res#0, %v, @attr_val::@num : i64, !llvm.ptr
    layout.store %res#1, %v, @attr_val::@scale : i64, !llvm.ptr
    return
  }
  // m * 10^d as i128.
  func.func private @wide(%m: i64, %d: i64) -> i128 {
    %p = func.call @pow10(%d) : (i64) -> i64
    %a = arith.extsi %m : i64 to i128
    %b = arith.extsi %p : i64 to i128
    %r = arith.muli %a, %b : i128
    return %r : i128
  }
  // Sign of a - b for numbers a, b (exact decimal comparison).
  func.func private @num_cmp(%a: !llvm.ptr, %b: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %ma = layout.load %a, @attr_val::@num : !llvm.ptr -> i64
    %mb = layout.load %b, @attr_val::@num : !llvm.ptr -> i64
    %sa = func.call @scale_of(%a) : (!llvm.ptr) -> i64
    %sb = func.call @scale_of(%b) : (!llvm.ptr) -> i64
    %s = arith.maxsi %sa, %sb : i64
    %da = arith.subi %s, %sa : i64
    %db = arith.subi %s, %sb : i64
    %wa = func.call @wide(%ma, %da) : (i64, i64) -> i128
    %wb = func.call @wide(%mb, %db) : (i64, i64) -> i128
    %lt = arith.cmpi slt, %wa, %wb : i128
    %gt = arith.cmpi sgt, %wa, %wb : i128
    %r0 = arith.select %gt, %c1, %c0 : i64
    %r = arith.select %lt, %cm1, %r0 : i64
    return %r : i64
  }
  // Index (id, secondary key) of value v under key id kid.
  func.func private @index_key(%kid: i64, %v: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %num = func.call @is_num(%v) : (!llvm.ptr) -> i1
    %bn = layout.constant @ATTR_IDX_NUM
    %bs = layout.constant @ATTR_IDX_STR
    %base = arith.select %num, %bn, %bs : i64
    %idx = arith.ori %base, %kid : i64
    %sk = scf.if %num -> (i64) {
      %m = layout.load %v, @attr_val::@num : !llvm.ptr -> i64
      %s = func.call @scale_of(%v) : (!llvm.ptr) -> i64
      %p = func.call @pow10(%s) : (i64) -> i64
      %fm = arith.sitofp %m : i64 to f64
      %fp = arith.sitofp %p : i64 to f64
      %f = arith.divf %fm, %fp : f64
      %bits = arith.bitcast %f : f64 to i64
      %neg = arith.cmpi slt, %bits, %c0 : i64
      %ones = arith.constant -1 : i64
      %flip = arith.xori %bits, %ones : i64
      %sign = arith.constant -9223372036854775808 : i64
      %set = arith.ori %bits, %sign : i64
      %o = arith.select %neg, %flip, %set : i64
      scf.yield %o : i64
    } else {
      %p = layout.load %v, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
      %n = layout.load %v, @attr_val::@len : !llvm.ptr -> i64
      %h = llvm.call @xxh64(%p, %n, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %h : i64
    }
    return %idx, %sk : i64, i64
  }
  // v equals lo (hi null), or v and lo, hi are numbers with lo <= v <= hi.
  func.func private @matches(%v: !llvm.ptr, %lo: !llvm.ptr, %hi: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %z32 = arith.constant 0 : i32
    %z = llvm.mlir.zero : !llvm.ptr
    %vn = func.call @is_num(%v) : (!llvm.ptr) -> i1
    %ln = func.call @is_num(%lo) : (!llvm.ptr) -> i1
    %same = arith.cmpi eq, %vn, %ln : i1
    %r = scf.if %same -> (i1) {
      %r2 = scf.if %vn -> (i1) {
        %nohi = llvm.icmp "eq" %hi, %z : !llvm.ptr
        %top = llvm.select %nohi, %lo, %hi : i1, !llvm.ptr
        %a = func.call @num_cmp(%v, %lo) : (!llvm.ptr, !llvm.ptr) -> i64
        %b = func.call @num_cmp(%v, %top) : (!llvm.ptr, !llvm.ptr) -> i64
        %ge = arith.cmpi sge, %a, %c0 : i64
        %le = arith.cmpi sle, %b, %c0 : i64
        %in = arith.andi %ge, %le : i1
        scf.yield %in : i1
      } else {
        %la = layout.load %v, @attr_val::@len : !llvm.ptr -> i64
        %lb = layout.load %lo, @attr_val::@len : !llvm.ptr -> i64
        %eqlen = arith.cmpi eq, %la, %lb : i64
        %eq = scf.if %eqlen -> (i1) {
          %pa = layout.load %v, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
          %pb = layout.load %lo, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
          %c = llvm.call @memcmp(%pa, %pb, %la) : (!llvm.ptr, !llvm.ptr, i64) -> i32
          %e = arith.cmpi eq, %c, %z32 : i32
          scf.yield %e : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.yield %eq : i1
      }
      scf.yield %r2 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  // ---- cursor (@attr_cur) ---------------------------------------------------
  func.func private @cur_init(%c: !llvm.ptr, %buf: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %buf, %c, @attr_cur::@buf : !llvm.ptr, !llvm.ptr
    layout.store %n, %c, @attr_cur::@n : i64, !llvm.ptr
    layout.store %c0, %c, @attr_cur::@pos : i64, !llvm.ptr
    layout.store %c0, %c, @attr_cur::@err : i64, !llvm.ptr
    return
  }
  func.func private @cur_fail(%c: !llvm.ptr) {
    %ebadmsg = arith.constant -74 : i64
    layout.store %ebadmsg, %c, @attr_cur::@err : i64, !llvm.ptr
    return
  }
  func.func private @cur_ok(%c: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %e = layout.load %c, @attr_cur::@err : !llvm.ptr -> i64
    %r = arith.cmpi eq, %e, %c0 : i64
    return %r : i1
  }
  func.func private @cur_here(%c: !llvm.ptr) -> !llvm.ptr {
    %b = layout.load %c, @attr_cur::@buf : !llvm.ptr -> !llvm.ptr
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = llvm.getelementptr %b[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // A varint (zigzag when signed); 0 and the error set when malformed.
  func.func private @rd_varint(%c: !llvm.ptr, %signed: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %c, @attr_cur::@n : !llvm.ptr -> i64
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = func.call @cur_here(%c) : (!llvm.ptr) -> !llvm.ptr
    %left = arith.subi %n, %pos : i64
    %up = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %v = scf.if %signed -> (i64) {
      %x = llvm.call @vi_sdec(%p, %left, %up) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @vi_decode(%p, %left, %up) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %u = llvm.load %up : !llvm.ptr -> i64
    %bad = arith.cmpi eq, %u, %c0 : i64
    scf.if %bad {
      func.call @cur_fail(%c) : (!llvm.ptr) -> ()
    }
    %np = arith.addi %pos, %u : i64
    layout.store %np, %c, @attr_cur::@pos : i64, !llvm.ptr
    %r = arith.select %bad, %c0, %v : i64
    return %r : i64
  }
  // Pointer to the next len bytes (skipped); the error set when short.
  func.func private @rd_bytes(%c: !llvm.ptr, %len: i64) -> !llvm.ptr {
    %n = layout.load %c, @attr_cur::@n : !llvm.ptr -> i64
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = func.call @cur_here(%c) : (!llvm.ptr) -> !llvm.ptr
    %left = arith.subi %n, %pos : i64
    %short = arith.cmpi ugt, %len, %left : i64
    scf.if %short {
      func.call @cur_fail(%c) : (!llvm.ptr) -> ()
    } else {
      %np = arith.addi %pos, %len : i64
      layout.store %np, %c, @attr_cur::@pos : i64, !llvm.ptr
    }
    return %p : !llvm.ptr
  }
  func.func private @rd_byte(%c: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %p = func.call @rd_bytes(%c, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %ok = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %b = llvm.load %p : !llvm.ptr -> i8
      %v = arith.extui %b : i8 to i64
      scf.yield %v : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Writers: the buffer is sized by the caller (blob_bound).
  func.func private @wr_varint(%c: !llvm.ptr, %v: i64, %signed: i1) {
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = func.call @cur_here(%c) : (!llvm.ptr) -> !llvm.ptr
    %n = scf.if %signed -> (i64) {
      %x = llvm.call @vi_senc(%v, %p) : (i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @vi_encode(%v, %p) : (i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %np = arith.addi %pos, %n : i64
    layout.store %np, %c, @attr_cur::@pos : i64, !llvm.ptr
    return
  }
  func.func private @wr_bytes(%c: !llvm.ptr, %src: !llvm.ptr, %len: i64) {
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = func.call @cur_here(%c) : (!llvm.ptr) -> !llvm.ptr
    %m = llvm.call @memcpy(%p, %src, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %np = arith.addi %pos, %len : i64
    layout.store %np, %c, @attr_cur::@pos : i64, !llvm.ptr
    return
  }
  func.func private @wr_byte(%c: !llvm.ptr, %v: i64) {
    %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
    %p = func.call @cur_here(%c) : (!llvm.ptr) -> !llvm.ptr
    %b = arith.trunci %v : i64 to i8
    llvm.store %b, %p : i8, !llvm.ptr
    %c1 = arith.constant 1 : i64
    %np = arith.addi %pos, %c1 : i64
    layout.store %np, %c, @attr_cur::@pos : i64, !llvm.ptr
    return
  }
  // Bytes of the zigzag varint of v.
  func.func private @svarint_size(%v: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c63 = arith.constant 63 : i64
    %c64 = arith.constant 64 : i64
    %s = arith.shrsi %v, %c63 : i64
    %d = arith.shli %v, %c1 : i64
    %u = arith.xori %d, %s : i64
    %u1 = arith.ori %u, %c1 : i64
    %lz = math.ctlz %u1 : i64
    %bits = arith.subi %c64, %lz : i64
    %b6 = arith.addi %bits, %c6 : i64
    %r = arith.divui %b6, %c7 : i64
    return %r : i64
  }

  // ---- blob codec -------------------------------------------------------------
  // Decodes blob (b, n) into a fresh @attr_val array with room for one more
  // entry (*entsout, caller frees); strings point into b.  Count | -EBADMSG
  // | -ENOMEM.
  func.func private @blob_decode(%b: !llvm.ptr, %n: i64, %entsout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %t = arith.constant true
    %f = arith.constant false
    %ebadmsg = arith.constant -74 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kstr = layout.constant @ATTR_STR
    %kint = layout.constant @ATTR_INT
    %kdec = layout.constant @ATTR_DEC
    %smax = layout.constant @ATTR_SCALE_MAX
    llvm.store %z, %entsout : !llvm.ptr, !llvm.ptr
    %cs = layout.size @attr_cur
    %c = llvm.alloca %cs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @cur_init(%c, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cnt0 = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
    %ok0 = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
    %fits = arith.cmpi ule, %cnt0, %n : i64
    %go = arith.andi %ok0, %fits : i1
    %r = scf.if %go -> (i64) {
      %vs = layout.size @attr_val
      %cnt1 = arith.addi %cnt0, %c1 : i64
      %bytes = arith.muli %cnt1, %vs : i64
      %ents = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %ents, %z : !llvm.ptr
      %r2 = scf.if %none -> (i64) {
        scf.yield %enomem : i64
      } else {
        llvm.store %ents, %entsout : !llvm.ptr, !llvm.ptr
        // Entries; decimals get their ordinal in num for now.
        %st:2 = scf.for %i = %c0 to %cnt0 step %c1 iter_args(%prev = %c0, %nd = %c0) -> (i64, i64) : i64 {
          %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %dk = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
          %key = arith.addi %prev, %dk : i64
          %kind = func.call @rd_byte(%c) : (!llvm.ptr) -> i64
          layout.store %key, %e, @attr_val::@key : i64, !llvm.ptr
          layout.store %kind, %e, @attr_val::@kind : i64, !llvm.ptr
          layout.store %c0, %e, @attr_val::@num : i64, !llvm.ptr
          layout.store %c0, %e, @attr_val::@scale : i64, !llvm.ptr
          layout.store %c0, %e, @attr_val::@len : i64, !llvm.ptr
          layout.store %z, %e, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
          %isstr = arith.cmpi eq, %kind, %kstr : i64
          %isint = arith.cmpi eq, %kind, %kint : i64
          %isdec = arith.cmpi eq, %kind, %kdec : i64
          scf.if %isstr {
            %len = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
            %p = func.call @rd_bytes(%c, %len) : (!llvm.ptr, i64) -> !llvm.ptr
            layout.store %len, %e, @attr_val::@len : i64, !llvm.ptr
            layout.store %p, %e, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
          }
          scf.if %isint {
            %v = func.call @rd_varint(%c, %t) : (!llvm.ptr, i1) -> i64
            layout.store %v, %e, @attr_val::@num : i64, !llvm.ptr
          }
          scf.if %isdec {
            layout.store %nd, %e, @attr_val::@num : i64, !llvm.ptr
          }
          %known0 = arith.ori %isstr, %isint : i1
          %known = arith.ori %known0, %isdec : i1
          %badk = arith.xori %known, %t : i1
          scf.if %badk {
            func.call @cur_fail(%c) : (!llvm.ptr) -> ()
          }
          %nd1 = arith.addi %nd, %c1 : i64
          %nd2 = arith.select %isdec, %nd1, %nd : i64
          scf.yield %key, %nd2 : i64, i64
        }
        %nd = arith.addi %st#1, %c0 : i64
        %hasdec = arith.cmpi ugt, %nd, %c0 : i64
        %okent = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
        %docol = arith.andi %hasdec, %okent : i1
        scf.if %docol {
          %ee = func.call @rd_byte(%c) : (!llvm.ptr) -> i64
          %k = func.call @rd_byte(%c) : (!llvm.ptr) -> i64
          %okE = arith.cmpi ule, %ee, %smax : i64
          %okk = arith.cmpi ule, %k, %ee : i64
          %okek = arith.andi %okE, %okk : i1
          %okc = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
          %goc = arith.andi %okek, %okc : i1
          scf.if %goc {
            %fct = func.call @pow10(%k) : (i64) -> i64
            %vb = arith.muli %nd, %c8 : i64
            %vals = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
            %novals = llvm.icmp "eq" %vals, %z : !llvm.ptr
            scf.if %novals {
              func.call @cur_fail(%c) : (!llvm.ptr) -> ()
            } else {
              %enc = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
              scf.for %j = %c0 to %nd step %c64 : i64 {
                %left = arith.subi %nd, %j : i64
                %vn = arith.minui %left, %c64 : i64
                %bmb0 = arith.addi %vn, %c7 : i64
                %bmb = arith.divui %bmb0, %c8 : i64
                %bm = func.call @rd_bytes(%c, %bmb) : (!llvm.ptr, i64) -> !llvm.ptr
                scf.for %q = %c0 to %vn step %c1 : i64 {
                  %v = func.call @rd_varint(%c, %t) : (!llvm.ptr, i1) -> i64
                  %ep = llvm.getelementptr %enc[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  llvm.store %v, %ep : i64, !llvm.ptr
                }
                %okv = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
                scf.if %okv {
                  %out = llvm.getelementptr %vals[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  %d = llvm.call @alp_decode(%enc, %bm, %vn, %fct, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
                }
              }
              %okall = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
              scf.if %okall {
                scf.for %i = %c0 to %cnt0 step %c1 : i64 {
                  %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
                  %kind = layout.load %e, @attr_val::@kind : !llvm.ptr -> i64
                  %isdec = arith.cmpi eq, %kind, %kdec : i64
                  scf.if %isdec {
                    %ord = layout.load %e, @attr_val::@num : !llvm.ptr -> i64
                    %vp = llvm.getelementptr %vals[%ord] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                    %v = llvm.load %vp : !llvm.ptr -> i64
                    layout.store %v, %e, @attr_val::@num : i64, !llvm.ptr
                    layout.store %ee, %e, @attr_val::@scale : i64, !llvm.ptr
                    func.call @canon(%e) : (!llvm.ptr) -> ()
                  }
                }
              }
              llvm.call @free(%vals) : (!llvm.ptr) -> ()
            }
          } else {
            func.call @cur_fail(%c) : (!llvm.ptr) -> ()
          }
        }
        %okfin = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
        %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
        %all = arith.cmpi eq, %pos, %n : i64
        %good = arith.andi %okfin, %all : i1
        %x = arith.select %good, %cnt0, %ebadmsg : i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %ebadmsg : i64
    }
    return %r : i64
  }

  // Encodes cnt entries (ascending keys) into a fresh buffer (*bufout,
  // caller frees).  Length | -ERANGE | -ENOMEM.
  func.func private @blob_encode(%ents: !llvm.ptr, %cnt: i64, %bufout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c21 = arith.constant 21 : i64
    %c64 = arith.constant 64 : i64
    %c63 = arith.constant 63 : i64
    %t = arith.constant true
    %f = arith.constant false
    %erange = arith.constant -34 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kstr = layout.constant @ATTR_STR
    %kdec = layout.constant @ATTR_DEC
    llvm.store %z, %bufout : !llvm.ptr, !llvm.ptr
    // Size bound, decimal count and common scale.
    %sum:3 = scf.for %i = %c0 to %cnt step %c1 iter_args(%b = %c12, %nd = %c0, %ee = %c0) -> (i64, i64, i64) : i64 {
      %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %e, @attr_val::@kind : !llvm.ptr -> i64
      %isstr = arith.cmpi eq, %kind, %kstr : i64
      %isdec = arith.cmpi eq, %kind, %kdec : i64
      %len = layout.load %e, @attr_val::@len : !llvm.ptr -> i64
      %l = arith.select %isstr, %len, %c0 : i64
      %b1 = arith.addi %b, %c21 : i64
      %b2 = arith.addi %b1, %l : i64
      %b3 = arith.addi %b2, %c10 : i64
      %b4 = arith.select %isdec, %b3, %b2 : i64
      %nd1 = arith.addi %nd, %c1 : i64
      %nd2 = arith.select %isdec, %nd1, %nd : i64
      %s = layout.load %e, @attr_val::@scale : !llvm.ptr -> i64
      %ms = arith.maxsi %ee, %s : i64
      %ee2 = arith.select %isdec, %ms, %ee : i64
      scf.yield %b4, %nd2, %ee2 : i64, i64, i64
    }
    %nd = arith.addi %sum#1, %c0 : i64
    %ee = arith.addi %sum#2, %c0 : i64
    %nvec0 = arith.addi %nd, %c63 : i64
    %nvec = arith.divui %nvec0, %c64 : i64
    %bmb = arith.muli %nvec, %c8 : i64
    %bound = arith.addi %sum#0, %bmb : i64
    %buf = llvm.call @alloc(%bound) : (i64) -> !llvm.ptr
    %vb0 = arith.muli %nd, %c8 : i64
    %vb = arith.maxui %vb0, %c8 : i64
    %vals = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
    %nv = llvm.icmp "eq" %vals, %z : !llvm.ptr
    %nomem = arith.ori %nb, %nv : i1
    %r = scf.if %nomem -> (i64) {
      func.call @free_opt(%buf) : (!llvm.ptr) -> ()
      func.call @free_opt(%vals) : (!llvm.ptr) -> ()
      scf.yield %enomem : i64
    } else {
      %cs = layout.size @attr_cur
      %c = llvm.alloca %cs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      func.call @cur_init(%c, %buf, %bound) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @wr_varint(%c, %cnt, %f) : (!llvm.ptr, i64, i1) -> ()
      // Entries; decimals scaled to E into vals (in entry order).
      %res:3 = scf.for %i = %c0 to %cnt step %c1 iter_args(%prev = %c0, %d = %c0, %err = %c0) -> (i64, i64, i64) : i64 {
        %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %key = layout.load %e, @attr_val::@key : !llvm.ptr -> i64
        %kind = layout.load %e, @attr_val::@kind : !llvm.ptr -> i64
        %dk = arith.subi %key, %prev : i64
        func.call @wr_varint(%c, %dk, %f) : (!llvm.ptr, i64, i1) -> ()
        func.call @wr_byte(%c, %kind) : (!llvm.ptr, i64) -> ()
        %isstr = arith.cmpi eq, %kind, %kstr : i64
        %isdec = arith.cmpi eq, %kind, %kdec : i64
        %num = layout.load %e, @attr_val::@num : !llvm.ptr -> i64
        %x:2 = scf.if %isstr -> (i64, i64) {
          %len = layout.load %e, @attr_val::@len : !llvm.ptr -> i64
          %p = layout.load %e, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
          func.call @wr_varint(%c, %len, %f) : (!llvm.ptr, i64, i1) -> ()
          func.call @wr_bytes(%c, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          scf.yield %d, %err : i64, i64
        } else {
          %y:2 = scf.if %isdec -> (i64, i64) {
            %s = layout.load %e, @attr_val::@scale : !llvm.ptr -> i64
            %up = arith.subi %ee, %s : i64
            %w = func.call @wide(%num, %up) : (i64, i64) -> i128
            %lo = arith.constant -9223372036854775808 : i128
            %hi = arith.constant 9223372036854775807 : i128
            %inlo = arith.cmpi sge, %w, %lo : i128
            %inhi = arith.cmpi sle, %w, %hi : i128
            %in = arith.andi %inlo, %inhi : i1
            %v = arith.trunci %w : i128 to i64
            %vp = llvm.getelementptr %vals[%d] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %v, %vp : i64, !llvm.ptr
            %d1 = arith.addi %d, %c1 : i64
            %e2 = arith.select %in, %err, %erange : i64
            scf.yield %d1, %e2 : i64, i64
          } else {
            func.call @wr_varint(%c, %num, %t) : (!llvm.ptr, i64, i1) -> ()
            scf.yield %d, %err : i64, i64
          }
          scf.yield %y#0, %y#1 : i64, i64
        }
        scf.yield %key, %x#0, %x#1 : i64, i64, i64
      }
      %okv = arith.cmpi eq, %res#2, %c0 : i64
      %hasdec = arith.cmpi ugt, %nd, %c0 : i64
      %col = arith.andi %okv, %hasdec : i1
      scf.if %col {
        // Factor exponent k with the fewest bytes (first minimum).
        %ep1 = arith.addi %ee, %c1 : i64
        %best:2 = scf.for %k = %c0 to %ep1 step %c1 iter_args(%bk = %c0, %bc = %c0) -> (i64, i64) : i64 {
          %fct = func.call @pow10(%k) : (i64) -> i64
          %cost = scf.for %q = %c0 to %nd step %c1 iter_args(%a = %c0) -> (i64) : i64 {
            %vp = llvm.getelementptr %vals[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v = llvm.load %vp : !llvm.ptr -> i64
            %rem = arith.remsi %v, %fct : i64
            %div = arith.cmpi eq, %rem, %c0 : i64
            %qv = arith.divsi %v, %fct : i64
            %sv = arith.select %div, %qv, %v : i64
            %sz = func.call @svarint_size(%sv) : (i64) -> i64
            %a2 = arith.addi %a, %sz : i64
            scf.yield %a2 : i64
          }
          %first = arith.cmpi eq, %k, %c0 : i64
          %better = arith.cmpi ult, %cost, %bc : i64
          %take = arith.ori %first, %better : i1
          %nk = arith.select %take, %k, %bk : i64
          %nc = arith.select %take, %cost, %bc : i64
          scf.yield %nk, %nc : i64, i64
        }
        func.call @wr_byte(%c, %ee) : (!llvm.ptr, i64) -> ()
        func.call @wr_byte(%c, %best#0) : (!llvm.ptr, i64) -> ()
        %fct = func.call @pow10(%best#0) : (i64) -> i64
        %enc = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
        %bm = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        scf.for %j = %c0 to %nd step %c64 : i64 {
          %left = arith.subi %nd, %j : i64
          %vn = arith.minui %left, %c64 : i64
          llvm.store %c0, %bm : i64, !llvm.ptr
          %src = llvm.getelementptr %vals[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %x = llvm.call @alp_encode(%src, %vn, %fct, %enc, %bm) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %bmb0 = arith.addi %vn, %c7 : i64
          %bmn = arith.divui %bmb0, %c8 : i64
          func.call @wr_bytes(%c, %bm, %bmn) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          scf.for %q = %c0 to %vn step %c1 : i64 {
            %ep = llvm.getelementptr %enc[%q] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %v = llvm.load %ep : !llvm.ptr -> i64
            func.call @wr_varint(%c, %v, %t) : (!llvm.ptr, i64, i1) -> ()
          }
        }
      }
      llvm.call @free(%vals) : (!llvm.ptr) -> ()
      %r2 = scf.if %okv -> (i64) {
        llvm.store %buf, %bufout : !llvm.ptr, !llvm.ptr
        %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
        scf.yield %pos : i64
      } else {
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %res#2 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- resident key dictionary ----------------------------------------------
  func.func private @key_hash(%key: !llvm.ptr, %klen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %h = llvm.call @xxh64(%key, %klen, %c0) : (!llvm.ptr, i64, i64) -> i64
    return %h : i64
  }
  // Slot i of table t.
  func.func private @slot(%t: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %c8 = arith.constant 8 : i64
    %hdr = layout.size @attr_tab
    %o = arith.muli %i, %c8 : i64
    %o2 = arith.addi %o, %hdr : i64
    %p = llvm.getelementptr %t[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  // Entry e is (key, klen), whose hash is h.
  func.func private @key_is(%e: !llvm.ptr, %h: i64, %key: !llvm.ptr, %klen: i64) -> i1 {
    %z32 = arith.constant 0 : i32
    %eh = layout.load %e, @attr_key::@hash : !llvm.ptr -> i64
    %el = layout.load %e, @attr_key::@len : !llvm.ptr -> i64
    %a = arith.cmpi eq, %eh, %h : i64
    %b = arith.cmpi eq, %el, %klen : i64
    %ab = arith.andi %a, %b : i1
    %r = scf.if %ab -> (i1) {
      %kb = layout.addr %e, @attr_key::@bytes : !llvm.ptr
      %c = llvm.call @memcmp(%kb, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // The published entry of (key, klen) | null.  No lock, no writes: the
  // table and its slots are loaded with acquire (published with release,
  // entries complete before), and probing ends at the first free slot.
  func.func private @lookup(%d: !llvm.ptr, %key: !llvm.ptr, %klen: i64) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %t1 = arith.constant true
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %tp = layout.addr %d, @attr_dict::@tab : !llvm.ptr
    %t = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      scf.yield %z : !llvm.ptr
    } else {
      %h = func.call @key_hash(%key, %klen) : (!llvm.ptr, i64) -> i64
      %mask = layout.load %t, @attr_tab::@mask : !llvm.ptr -> i64
      %i0 = arith.andi %h, %mask : i64
      // (slot, entry found, done)
      %res:3 = scf.while (%i = %i0, %hit = %z, %done = %f) : (i64, !llvm.ptr, i1) -> (i64, !llvm.ptr, i1) {
        %more = arith.xori %done, %t1 : i1
        scf.condition(%more) %i, %hit, %done : i64, !llvm.ptr, i1
      } do {
      ^bb0(%i2: i64, %h2: !llvm.ptr, %d2: i1):
        %sp = func.call @slot(%t, %i2) : (!llvm.ptr, i64) -> !llvm.ptr
        %e = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
        %empty = llvm.icmp "eq" %e, %z : !llvm.ptr
        %match = scf.if %empty -> (i1) {
          scf.yield %f : i1
        } else {
          %m = func.call @key_is(%e, %h, %key, %klen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i1
          scf.yield %m : i1
        }
        %stop = arith.ori %empty, %match : i1
        %hit2 = llvm.select %match, %e, %z : i1, !llvm.ptr
        %n = arith.addi %i2, %c1 : i64
        %n2 = arith.andi %n, %mask : i64
        scf.yield %n2, %hit2, %stop : i64, !llvm.ptr, i1
      }
      scf.yield %res#1 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Inserts e into t, which has room (the one writer).
  func.func private @tab_put(%t: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %h = layout.load %e, @attr_key::@hash : !llvm.ptr -> i64
    %mask = layout.load %t, @attr_tab::@mask : !llvm.ptr -> i64
    %i0 = arith.andi %h, %mask : i64
    %free = scf.while (%i = %i0) : (i64) -> i64 {
      %sp = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %taken = llvm.icmp "ne" %x, %z : !llvm.ptr
      scf.condition(%taken) %i : i64
    } do {
    ^bb0(%i2: i64):
      %n = arith.addi %i2, %c1 : i64
      %n2 = arith.andi %n, %mask : i64
      scf.yield %n2 : i64
    }
    %sp = func.call @slot(%t, %free) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %e, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %u = layout.load %t, @attr_tab::@used : !llvm.ptr -> i64
    %u1 = arith.addi %u, %c1 : i64
    layout.store %u1, %t, @attr_tab::@used : i64, !llvm.ptr
    return
  }
  // Room in the table for one more key (the writer): a table whose load
  // would pass 1/2 is replaced by one twice the size (64 slots first),
  // filled and then published with release.  0 | -ENOMEM.
  func.func private @tab_room(%d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %t1 = arith.constant true
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %tp = layout.addr %d, @attr_dict::@tab : !llvm.ptr
    %t = llvm.load %tp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    %cap:2 = scf.if %none -> (i1, i64) {
      scf.yield %t1, %c64 : i1, i64
    } else {
      %mask = layout.load %t, @attr_tab::@mask : !llvm.ptr -> i64
      %used = layout.load %t, @attr_tab::@used : !llvm.ptr -> i64
      %n = arith.addi %mask, %c1 : i64
      %u1 = arith.addi %used, %c1 : i64
      %u2 = arith.muli %u1, %c2 : i64
      %full = arith.cmpi ugt, %u2, %n : i64
      %n2 = arith.muli %n, %c2 : i64
      scf.yield %full, %n2 : i1, i64
    }
    %r = scf.if %cap#0 -> (i64) {
      %hdr = layout.size @attr_tab
      %sb = arith.muli %cap#1, %c8 : i64
      %sz = arith.addi %hdr, %sb : i64
      %nt = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
      %bad = llvm.icmp "eq" %nt, %z : !llvm.ptr
      %x = scf.if %bad -> (i64) {
        scf.yield %enomem : i64
      } else {
        %m1 = arith.subi %cap#1, %c1 : i64
        layout.store %m1, %nt, @attr_tab::@mask : i64, !llvm.ptr
        layout.store %t, %nt, @attr_tab::@prev : !llvm.ptr, !llvm.ptr
        scf.if %none {
        } else {
          %om = layout.load %t, @attr_tab::@mask : !llvm.ptr -> i64
          %on = arith.addi %om, %c1 : i64
          scf.for %i = %c0 to %on step %c1 : i64 {
            %sp = func.call @slot(%t, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %e = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
            %some = llvm.icmp "ne" %e, %z : !llvm.ptr
            scf.if %some {
              func.call @tab_put(%nt, %e) : (!llvm.ptr, !llvm.ptr) -> ()
            }
          }
        }
        llvm.store %nt, %tp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // Directory chunk and index of key id: chunk c holds the ids
  // [16 (2^c - 1), 16 (2^(c+1) - 1)).
  func.func private @chunk_of(%id: i64) -> (i64, i64) {
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %c63 = arith.constant 63 : i64
    %u = arith.addi %id, %c16 : i64
    %q = arith.shrui %u, %c4 : i64
    %lz = math.ctlz %q : i64
    %c = arith.subi %c63, %lz : i64
    %base = arith.shli %c16, %c : i64
    %off = arith.subi %u, %base : i64
    return %c, %off : i64, i64
  }
  // The directory slot of id (its chunk allocated).
  func.func private @id_slot(%d: !llvm.ptr, %id: i64) -> !llvm.ptr {
    %ch:2 = func.call @chunk_of(%id) : (i64) -> (i64, i64)
    %cp = layout.addr %d, @attr_dict::@chunks[%ch#0] : !llvm.ptr
    %chunk = llvm.load %cp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %p = llvm.getelementptr %chunk[%ch#1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    return %p : !llvm.ptr
  }
  // The chunk of id allocated (the writer).  0 | -ENOMEM | -EOVERFLOW.
  func.func private @chunk_room(%d: !llvm.ptr, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %enomem = arith.constant -12 : i64
    %eoverflow = arith.constant -75 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %max = layout.constant @ATTR_CHUNKS
    %ch:2 = func.call @chunk_of(%id) : (i64) -> (i64, i64)
    %in = arith.cmpi ult, %ch#0, %max : i64
    %r = scf.if %in -> (i64) {
      %cp = layout.addr %d, @attr_dict::@chunks[%ch#0] : !llvm.ptr
      %chunk = llvm.load %cp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %none = llvm.icmp "eq" %chunk, %z : !llvm.ptr
      %x = scf.if %none -> (i64) {
        %n = arith.shli %c16, %ch#0 : i64
        %b = arith.muli %n, %c8 : i64
        %nc = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
        %bad = llvm.icmp "eq" %nc, %z : !llvm.ptr
        %y = scf.if %bad -> (i64) {
          scf.yield %enomem : i64
        } else {
          llvm.store %nc, %cp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %eoverflow : i64
    }
    return %r : i64
  }
  // A fresh entry of (key, klen) with id | null.
  func.func private @key_new(%key: !llvm.ptr, %klen: i64, %id: i64) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = layout.size @attr_key
    %e = llvm.call @alloc_zeroed(%sz) : (i64) -> !llvm.ptr
    %ok = llvm.icmp "ne" %e, %z : !llvm.ptr
    scf.if %ok {
      %h = func.call @key_hash(%key, %klen) : (!llvm.ptr, i64) -> i64
      layout.store %id, %e, @attr_key::@id : i64, !llvm.ptr
      layout.store %klen, %e, @attr_key::@len : i64, !llvm.ptr
      layout.store %h, %e, @attr_key::@hash : i64, !llvm.ptr
      %kb = layout.addr %e, @attr_key::@bytes : !llvm.ptr
      %m = llvm.call @memcpy(%kb, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return %e : !llvm.ptr
  }
  // Publishes entry e, its chunk and table room made (the writer): its
  // directory slot, its table slot, then the count with release, so a
  // reader that sees an id below the count sees its entry.
  func.func private @key_publish(%d: !llvm.ptr, %e: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %id = layout.load %e, @attr_key::@id : !llvm.ptr -> i64
    %sp = func.call @id_slot(%d, %id) : (!llvm.ptr, i64) -> !llvm.ptr
    llvm.store %e, %sp atomic release {alignment = 8 : i64} : !llvm.ptr, !llvm.ptr
    %t = layout.load %d, @attr_dict::@tab : !llvm.ptr -> !llvm.ptr
    func.call @tab_put(%t, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    %n = arith.addi %id, %c1 : i64
    layout.store %n, %d, @attr_dict::@count atomic release : i64, !llvm.ptr
    return
  }
  // Key bytes of id kid (*lenout) | null (no such key).  An id below the
  // published count needs no lock; a blob naming a higher one was
  // committed by a creation not yet published, which holds the append
  // lock until it is: taking that lock once settles it.
  func.func private @key_bytes(%d: !llvm.ptr, %kid: i64, %lenout: !llvm.ptr) -> !llvm.ptr {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %d, @attr_dict::@count atomic acquire : !llvm.ptr -> i64
    %known = arith.cmpi ult, %kid, %n : i64
    %n2 = scf.if %known -> (i64) {
      scf.yield %n : i64
    } else {
      %am = layout.addr %d, @attr_dict::@append : !llvm.ptr
      llvm.call @mutex_lock(%am) : (!llvm.ptr) -> ()
      %x = layout.load %d, @attr_dict::@count atomic acquire : !llvm.ptr -> i64
      llvm.call @mutex_unlock(%am) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    %ok = arith.cmpi ult, %kid, %n2 : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %sp = func.call @id_slot(%d, %kid) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %l = layout.load %e, @attr_key::@len : !llvm.ptr -> i64
      llvm.store %l, %lenout : i64, !llvm.ptr
      %kb = layout.addr %e, @attr_key::@bytes : !llvm.ptr
      scf.yield %kb : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // Frees dictionary d (no task uses it any more).
  func.func private @dict_free(%d: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %n = layout.load %d, @attr_dict::@count : !llvm.ptr -> i64
    scf.for %id = %c0 to %n step %c1 : i64 {
      %sp = func.call @id_slot(%d, %id) : (!llvm.ptr, i64) -> !llvm.ptr
      %e = llvm.load %sp {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%e) : (!llvm.ptr) -> ()
    }
    %nc = layout.constant @ATTR_CHUNKS
    scf.for %c = %c0 to %nc step %c1 : i64 {
      %chunk = layout.load %d, @attr_dict::@chunks[%c] : !llvm.ptr -> !llvm.ptr
      func.call @free_opt(%chunk) : (!llvm.ptr) -> ()
    }
    %t0 = layout.load %d, @attr_dict::@tab : !llvm.ptr -> !llvm.ptr
    %fin = scf.while (%t = %t0) : (!llvm.ptr) -> !llvm.ptr {
      %some = llvm.icmp "ne" %t, %z : !llvm.ptr
      scf.condition(%some) %t : !llvm.ptr
    } do {
    ^bb0(%t2: !llvm.ptr):
      %prev = layout.load %t2, @attr_tab::@prev : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%t2) : (!llvm.ptr) -> ()
      scf.yield %prev : !llvm.ptr
    }
    llvm.call @free(%d) : (!llvm.ptr) -> ()
    return
  }
  // Adds key (p, len) of the dictionary object as the next id (building
  // d, no other task sees it).  0 | -EBADMSG (bad length or a repeated
  // key) | -ENOMEM.
  func.func private @dict_add(%d: !llvm.ptr, %p: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ebadmsg = arith.constant -74 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kmax = layout.constant @ATTR_KEY_MAX
    %l1 = arith.cmpi ugt, %len, %c0 : i64
    %l2 = arith.cmpi ule, %len, %kmax : i64
    %lok = arith.andi %l1, %l2 : i1
    %r = scf.if %lok -> (i64) {
      %old = func.call @lookup(%d, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %dup = llvm.icmp "ne" %old, %z : !llvm.ptr
      %x = scf.if %dup -> (i64) {
        scf.yield %ebadmsg : i64
      } else {
        %id = layout.load %d, @attr_dict::@count : !llvm.ptr -> i64
        %a = func.call @chunk_room(%d, %id) : (!llvm.ptr, i64) -> i64
        %b = func.call @tab_room(%d) : (!llvm.ptr) -> i64
        %ab = arith.minsi %a, %b : i64
        %roomok = arith.cmpi eq, %ab, %c0 : i64
        %y = scf.if %roomok -> (i64) {
          %e = func.call @key_new(%p, %len, %id) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %none = llvm.icmp "eq" %e, %z : !llvm.ptr
          %w = scf.if %none -> (i64) {
            scf.yield %enomem : i64
          } else {
            func.call @key_publish(%d, %e) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.yield %c0 : i64
          }
          scf.yield %w : i64
        } else {
          scf.yield %ab : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %ebadmsg : i64
    }
    return %r : i64
  }
  // Reads the dictionary object into a fresh @attr_dict (*out).  0 | err.
  func.func private @dict_build(%st: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %enoent = arith.constant -2 : i64
    %eio = arith.constant -5 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %coll = layout.constant @ATTR_COLL
    %dsz0 = layout.size @attr_dict
    %d = llvm.call @alloc_zeroed(%dsz0) : (i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %z : !llvm.ptr
    %r = scf.if %nod -> (i64) {
      scf.yield %enomem : i64
    } else {
      %doid = llvm.call @coll_get(%st, %c0, %coll, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %none = arith.cmpi eq, %doid, %enoent : i64
      %bad = arith.cmpi slt, %doid, %c0 : i64
      %r1 = scf.if %none -> (i64) {
        scf.yield %c0 : i64
      } else {
        %r2 = scf.if %bad -> (i64) {
          scf.yield %doid : i64
        } else {
          %sz = llvm.call @obj_size(%st, %doid) : (!llvm.ptr, i64) -> i64
          %szbad = arith.cmpi slt, %sz, %c0 : i64
          %r3 = scf.if %szbad -> (i64) {
            scf.yield %sz : i64
          } else {
            %n = arith.maxui %sz, %c1 : i64
            %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
            %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
            %r4 = scf.if %nb -> (i64) {
              scf.yield %enomem : i64
            } else {
              %rd = llvm.call @obj_read(%st, %doid, %c0, %buf, %sz) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
              %full = arith.cmpi eq, %rd, %sz : i64
              %r5 = scf.if %full -> (i64) {
                %cs = layout.size @attr_cur
                %c = llvm.alloca %cs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
                func.call @cur_init(%c, %buf, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> ()
                %ie = scf.while (%e = %c0) : (i64) -> i64 {
                  %pos = layout.load %c, @attr_cur::@pos : !llvm.ptr -> i64
                  %more = arith.cmpi ult, %pos, %sz : i64
                  %ok = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
                  %ok2 = arith.cmpi eq, %e, %c0 : i64
                  %g0 = arith.andi %more, %ok : i1
                  %go = arith.andi %g0, %ok2 : i1
                  scf.condition(%go) %e : i64
                } do {
                ^bb0(%e2: i64):
                  %len = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
                  %p = func.call @rd_bytes(%c, %len) : (!llvm.ptr, i64) -> !llvm.ptr
                  %ok = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
                  %e3 = scf.if %ok -> (i64) {
                    %x = func.call @dict_add(%d, %p, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
                    scf.yield %x : i64
                  } else {
                    scf.yield %c0 : i64
                  }
                  scf.yield %e3 : i64
                }
                %cerr = layout.load %c, @attr_cur::@err : !llvm.ptr -> i64
                %e4 = arith.minsi %ie, %cerr : i64
                %okd = arith.cmpi eq, %e4, %c0 : i64
                scf.if %okd {
                  layout.store %doid, %d, @attr_dict::@doid : i64, !llvm.ptr
                  layout.store %sz, %d, @attr_dict::@dsz : i64, !llvm.ptr
                }
                scf.yield %e4 : i64
              } else {
                %neg = arith.cmpi slt, %rd, %c0 : i64
                %x = arith.select %neg, %rd, %eio : i64
                scf.yield %x : i64
              }
              llvm.call @free(%buf) : (!llvm.ptr) -> ()
              scf.yield %r5 : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      %ok = arith.cmpi eq, %r1, %c0 : i64
      scf.if %ok {
        llvm.store %d, %out : !llvm.ptr, !llvm.ptr
      } else {
        func.call @dict_free(%d) : (!llvm.ptr) -> ()
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  // The volume's dictionary, read on first use and published by CAS (a
  // losing builder frees its copy): (d, 0) | (null, err).
  func.func private @dict_of(%st: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %dp = layout.addr %st, @store::@attr : !llvm.ptr
    %d = llvm.load %dp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
    %have = llvm.icmp "ne" %d, %z : !llvm.ptr
    %r:2 = scf.if %have -> (!llvm.ptr, i64) {
      scf.yield %d, %c0 : !llvm.ptr, i64
    } else {
      %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %b = func.call @dict_build(%st, %slot) : (!llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %b, %c0 : i64
      %x:2 = scf.if %ok -> (!llvm.ptr, i64) {
        %nd = llvm.load %slot : !llvm.ptr -> !llvm.ptr
        %old = llvm.cmpxchg %dp, %z, %nd acq_rel acquire : !llvm.ptr, !llvm.ptr
        %prev = llvm.extractvalue %old[0] : !llvm.struct<(ptr, i1)>
        %won = llvm.extractvalue %old[1] : !llvm.struct<(ptr, i1)>
        %y = scf.if %won -> (!llvm.ptr) {
          scf.yield %nd : !llvm.ptr
        } else {
          func.call @dict_free(%nd) : (!llvm.ptr) -> ()
          scf.yield %prev : !llvm.ptr
        }
        scf.yield %y, %c0 : !llvm.ptr, i64
      } else {
        scf.yield %z, %b : !llvm.ptr, i64
      }
      scf.yield %x#0, %x#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // Frees the volume's resident dictionary (store_sb.mlir st_destroy: no
  // attribute operation runs any more).
  func.func @st_attr_free(%st: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %d = layout.load %st, @store::@attr : !llvm.ptr -> !llvm.ptr
    %some = llvm.icmp "ne" %d, %z : !llvm.ptr
    scf.if %some {
      func.call @dict_free(%d) : (!llvm.ptr) -> ()
      layout.store %z, %st, @store::@attr : !llvm.ptr, !llvm.ptr
    }
    return
  }
  // The mutex serialising the blob updates of object oid: Fibonacci
  // hashing of the id onto the @ATTR_STRIPES stripes.
  func.func private @stripe(%d: !llvm.ptr, %oid: i64) -> !llvm.ptr {
    %c64 = arith.constant 64 : i64
    %phi = arith.constant -7046029254386353131 : i64
    %ns = layout.constant @ATTR_STRIPES
    %bits = math.cttz %ns : i64
    %sh = arith.subi %c64, %bits : i64
    %h = arith.muli %oid, %phi : i64
    %i = arith.shrui %h, %sh : i64
    %m = layout.addr %d, @attr_dict::@stripes[%i] : !llvm.ptr
    return %m : !llvm.ptr
  }

  // ---- loading --------------------------------------------------------------
  // The attributes of oid, live (snap 0) or at a shard snapshot: the blob
  // object id (*boidout, 0: none), its bytes (*bufout) and the decoded
  // entries (*entsout, room for one more), all freed by the caller.
  // Count | err.
  // Reads oid's blob (live, or as of snapshot snap) into a fresh
  // ATTR_BLOB_MAX buffer (*bufout, caller frees; null when there is none):
  // its length | -ENOENT (no blob: the object has no attributes) | err.
  func.func private @read_blob(%st: !llvm.ptr, %snap: i64, %oid: i64, %boidout: !llvm.ptr, %bufout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %coll = layout.constant @ATTR_COLL
    %max = layout.constant @ATTR_BLOB_MAX
    llvm.store %c0, %boidout : i64, !llvm.ptr
    llvm.store %z, %bufout : !llvm.ptr, !llvm.ptr
    %live = arith.cmpi eq, %snap, %c0 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %boid = scf.if %live -> (i64) {
      %x = llvm.call @coll_get(%st, %shard, %coll, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @snap_coll_get(%st, %snap, %coll, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    }
    %bad = arith.cmpi slt, %boid, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %boid : i64
    } else {
      llvm.store %boid, %boidout : i64, !llvm.ptr
      %buf = llvm.call @alloc(%max) : (i64) -> !llvm.ptr
      llvm.store %buf, %bufout : !llvm.ptr, !llvm.ptr
      %nb = llvm.icmp "eq" %buf, %z : !llvm.ptr
      %r3 = scf.if %nb -> (i64) {
        scf.yield %enomem : i64
      } else {
        %n = scf.if %live -> (i64) {
          %x = llvm.call @obj_read(%st, %boid, %c0, %buf, %max) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @snap_read(%st, %snap, %boid, %c0, %buf, %max) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %n : i64
      }
      scf.yield %r3 : i64
    }
    return %r : i64
  }

  func.func private @load_attrs(%st: !llvm.ptr, %snap: i64, %oid: i64, %boidout: !llvm.ptr, %bufout: !llvm.ptr, %entsout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    llvm.store %z, %entsout : !llvm.ptr, !llvm.ptr
    %n = func.call @read_blob(%st, %snap, %oid, %boidout, %bufout) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %none = arith.cmpi eq, %n, %enoent : i64
    %bad = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %none -> (i64) {
      // No blob: an empty set with room for one entry.
      %vs = layout.size @attr_val
      %ents = llvm.call @alloc(%vs) : (i64) -> !llvm.ptr
      llvm.store %ents, %entsout : !llvm.ptr, !llvm.ptr
      %ne = llvm.icmp "eq" %ents, %z : !llvm.ptr
      %x = arith.select %ne, %enomem, %c0 : i64
      scf.yield %x : i64
    } else {
      %r2 = scf.if %bad -> (i64) {
        scf.yield %n : i64
      } else {
        %buf = llvm.load %bufout : !llvm.ptr -> !llvm.ptr
        %cnt = func.call @blob_decode(%buf, %n, %entsout) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %cnt : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // data.encoded_match attr_blob (ring0-lower-library): evaluates the
  // value predicate of attr_find on entry kid of blob (b, n) in its
  // encoded form.  Walks the entries summing the key deltas and skipping
  // payloads by their encoded lengths (no allocation, nothing else
  // decoded); the entry's string is compared in place (length, then
  // bytes), its integer decoded alone.  1 match (the entry in out, a
  // string pointing into b) | 0 no match or no such key | 2 a decimal (in
  // the ALP column: decode the blob) | -EBADMSG.  lo null: any value; hi
  // null: equality (see @matches).
  func.func @attr_blob_match(%b: !llvm.ptr, %n: i64, %kid: i64, %lo: !llvm.ptr, %hi: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %t = arith.constant true
    %f = arith.constant false
    %ebadmsg = arith.constant -74 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %kstr = layout.constant @ATTR_STR
    %kint = layout.constant @ATTR_INT
    %kdec = layout.constant @ATTR_DEC
    %anyv = llvm.icmp "eq" %lo, %z : !llvm.ptr
    %cs = layout.size @attr_cur
    %c = llvm.alloca %cs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @cur_init(%c, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %cnt = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
    // (entry, previous key, result: -1 still looking)
    %cm1 = arith.constant -1 : i64
    %res:3 = scf.while (%i = %c0, %prev = %c0, %r = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %i, %cnt : i64
      %looking = arith.cmpi eq, %r, %cm1 : i64
      %ok = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
      %g0 = arith.andi %more, %looking : i1
      %go = arith.andi %g0, %ok : i1
      scf.condition(%go) %i, %prev, %r : i64, i64, i64
    } do {
    ^bb0(%i2: i64, %p2: i64, %r2: i64):
      %dk = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
      %key = arith.addi %p2, %dk : i64
      %kind = func.call @rd_byte(%c) : (!llvm.ptr) -> i64
      %isstr = arith.cmpi eq, %kind, %kstr : i64
      %isint = arith.cmpi eq, %kind, %kint : i64
      %isdec = arith.cmpi eq, %kind, %kdec : i64
      %hit = arith.cmpi eq, %key, %kid : i64
      %past = arith.cmpi ugt, %key, %kid : i64
      // The payload: read (it is skipped either way), compared on a hit.
      %slen = scf.if %isstr -> (i64) {
        %l = func.call @rd_varint(%c, %f) : (!llvm.ptr, i1) -> i64
        scf.yield %l : i64
      } else {
        scf.yield %c0 : i64
      }
      %sp = scf.if %isstr -> (!llvm.ptr) {
        %q = func.call @rd_bytes(%c, %slen) : (!llvm.ptr, i64) -> !llvm.ptr
        scf.yield %q : !llvm.ptr
      } else {
        scf.yield %z : !llvm.ptr
      }
      %ival = scf.if %isint -> (i64) {
        %v = func.call @rd_varint(%c, %t) : (!llvm.ptr, i1) -> i64
        scf.yield %v : i64
      } else {
        scf.yield %c0 : i64
      }
      %known0 = arith.ori %isstr, %isint : i1
      %known = arith.ori %known0, %isdec : i1
      %badk = arith.xori %known, %t : i1
      scf.if %badk {
        func.call @cur_fail(%c) : (!llvm.ptr) -> ()
      }
      %r3 = scf.if %hit -> (i64) {
        %m = scf.if %isdec -> (i64) {
          scf.yield %c2 : i64
        } else {
          layout.store %key, %out, @attr_val::@key : i64, !llvm.ptr
          layout.store %kind, %out, @attr_val::@kind : i64, !llvm.ptr
          layout.store %ival, %out, @attr_val::@num : i64, !llvm.ptr
          layout.store %c0, %out, @attr_val::@scale : i64, !llvm.ptr
          layout.store %slen, %out, @attr_val::@len : i64, !llvm.ptr
          layout.store %sp, %out, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
          %y = scf.if %anyv -> (i1) {
            scf.yield %t : i1
          } else {
            %x = func.call @matches(%out, %lo, %hi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
            scf.yield %x : i1
          }
          %yi = arith.extui %y : i1 to i64
          scf.yield %yi : i64
        }
        scf.yield %m : i64
      } else {
        %stop = arith.select %past, %c0, %cm1 : i64
        scf.yield %stop : i64
      }
      %i3 = arith.addi %i2, %c1 : i64
      scf.yield %i3, %key, %r3 : i64, i64, i64
    }
    %ok = func.call @cur_ok(%c) : (!llvm.ptr) -> i1
    %found = arith.cmpi sge, %res#2, %c0 : i64
    %r0 = arith.select %found, %res#2, %c0 : i64
    %r = arith.select %ok, %r0, %ebadmsg : i64
    return %r : i64
  }
  func.func private @free_loaded(%bufp: !llvm.ptr, %entsp: !llvm.ptr) {
    %b = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %e = llvm.load %entsp : !llvm.ptr -> !llvm.ptr
    func.call @free_opt(%b) : (!llvm.ptr) -> ()
    func.call @free_opt(%e) : (!llvm.ptr) -> ()
    return
  }
  // Index of key id kid among cnt ascending entries, or -(insertion
  // point) - 1 (binary search).
  func.func private @find_key(%ents: !llvm.ptr, %cnt: i64, %kid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %res:3 = scf.while (%lo = %c0, %hi = %cnt, %hit = %cm1) : (i64, i64, i64) -> (i64, i64, i64) {
      %open = arith.cmpi ult, %lo, %hi : i64
      %nohit = arith.cmpi slt, %hit, %c0 : i64
      %go = arith.andi %open, %nohit : i1
      scf.condition(%go) %lo, %hi, %hit : i64, i64, i64
    } do {
    ^bb0(%lo2: i64, %hi2: i64, %h2: i64):
      %sum = arith.addi %lo2, %hi2 : i64
      %mid = arith.shrui %sum, %c1 : i64
      %e = func.call @ent(%ents, %mid) : (!llvm.ptr, i64) -> !llvm.ptr
      %k = layout.load %e, @attr_val::@key : !llvm.ptr -> i64
      %lt = arith.cmpi ult, %k, %kid : i64
      %eq = arith.cmpi eq, %k, %kid : i64
      %m1 = arith.addi %mid, %c1 : i64
      %nlo = arith.select %lt, %m1, %lo2 : i64
      %nhi0 = arith.select %lt, %hi2, %mid : i64
      %nh = arith.select %eq, %mid, %h2 : i64
      scf.yield %nlo, %nhi0, %nh : i64, i64, i64
    }
    %found = arith.cmpi sge, %res#2, %c0 : i64
    %ins = arith.subi %cm1, %res#0 : i64
    %r = arith.select %found, %res#2, %ins : i64
    return %r : i64
  }

  // ---- updates (the object's stripe held) ---------------------------------------
  // Adds the blob of cnt entries for oid to txn t (replacing old blob boid,
  // or removing the blob and its collection entry when cnt is 0).  0 | err.
  func.func private @stage_blob(%t: !llvm.ptr, %oid: i64, %boid: i64, %ents: !llvm.ptr, %cnt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %efbig = arith.constant -27 : i64
    %coll = layout.constant @ATTR_COLL
    %max = layout.constant @ATTR_BLOB_MAX
    %shard = arith.shrui %oid, %c56 : i64
    %hadblob = arith.cmpi ne, %boid, %c0 : i64
    %e0 = scf.if %hadblob -> (i64) {
      %x = llvm.call @txn_delete(%t, %boid) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %empty = arith.cmpi eq, %cnt, %c0 : i64
    %e1 = scf.if %empty -> (i64) {
      %x = llvm.call @txn_coll_del(%t, %shard, %coll, %oid) : (!llvm.ptr, i64, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %bp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %len = func.call @blob_encode(%ents, %cnt, %bp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %okl = arith.cmpi sge, %len, %c0 : i64
      %x = scf.if %okl -> (i64) {
        %buf = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %big = arith.cmpi ugt, %len, %max : i64
        %y = scf.if %big -> (i64) {
          scf.yield %efbig : i64
        } else {
          %nb = llvm.call @txn_create(%t, %shard, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %okn = arith.cmpi sge, %nb, %c0 : i64
          %w = scf.if %okn -> (i64) {
            %p = llvm.call @txn_coll_put(%t, %shard, %coll, %oid, %nb) : (!llvm.ptr, i64, i64, i64, i64) -> i64
            scf.yield %p : i64
          } else {
            scf.yield %nb : i64
          }
          scf.yield %w : i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      } else {
        scf.yield %len : i64
      }
      scf.yield %x : i64
    }
    %r = arith.minsi %e0, %e1 : i64
    return %r : i64
  }
  // Commits t when err is 0, else aborts it.  The result.
  func.func private @finish(%t: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %x = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      llvm.call @txn_abort(%t) : (!llvm.ptr) -> ()
      scf.yield %err : i64
    }
    return %r : i64
  }

  // Valid key and value; the value copied into nv in canonical form.
  func.func private @check_val(%klen: i64, %val: !llvm.ptr, %nv: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %vs = layout.size @attr_val
    %kmax = layout.constant @ATTR_KEY_MAX
    %smax = layout.constant @ATTR_STR_MAX
    %scmax = layout.constant @ATTR_SCALE_MAX
    %kstr = layout.constant @ATTR_STR
    %kdec = layout.constant @ATTR_DEC
    %m = llvm.call @memcpy(%nv, %val, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %kind = layout.load %nv, @attr_val::@kind : !llvm.ptr -> i64
    %len = layout.load %nv, @attr_val::@len : !llvm.ptr -> i64
    %sc = layout.load %nv, @attr_val::@scale : !llvm.ptr -> i64
    %k1 = arith.cmpi ugt, %klen, %c0 : i64
    %k2 = arith.cmpi ule, %klen, %kmax : i64
    %kok = arith.andi %k1, %k2 : i1
    %okkind = arith.cmpi ule, %kind, %kdec : i64
    %isstr = arith.cmpi eq, %kind, %kstr : i64
    %isdec = arith.cmpi eq, %kind, %kdec : i64
    %lenok = arith.cmpi ule, %len, %smax : i64
    %t = arith.constant true
    %strok = arith.select %isstr, %lenok, %t : i1
    %s0 = arith.cmpi sge, %sc, %c0 : i64
    %s1 = arith.cmpi sle, %sc, %scmax : i64
    %scok0 = arith.andi %s0, %s1 : i1
    %decok = arith.select %isdec, %scok0, %t : i1
    %a = arith.andi %kok, %okkind : i1
    %b = arith.andi %strok, %decok : i1
    %ok = arith.andi %a, %b : i1
    scf.if %isdec {
      func.call @canon(%nv) : (!llvm.ptr) -> ()
    }
    return %ok : i1
  }

  // Stages the append of (key, klen) to the dictionary object in t (the
  // object and its collection entry created on first use): new[0] = the
  // object's id, new[1] = the bytes appended.  Append lock held.
  // 0 | err.
  func.func private @stage_key(%t: !llvm.ptr, %d: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %new: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c80 = arith.constant 80 : i64
    %coll = layout.constant @ATTR_COLL
    %ent = llvm.alloca %c80 x i8 : (i64) -> !llvm.ptr
    %hl = llvm.call @vi_encode(%klen, %ent) : (i64, !llvm.ptr) -> i64
    %kd = llvm.getelementptr %ent[%hl] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %m = llvm.call @memcpy(%kd, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %elen = arith.addi %hl, %klen : i64
    %doid = layout.load %d, @attr_dict::@doid : !llvm.ptr -> i64
    %dsz = layout.load %d, @attr_dict::@dsz : !llvm.ptr -> i64
    %hasd = arith.cmpi ne, %doid, %c0 : i64
    %x:2 = scf.if %hasd -> (i64, i64) {
      %y = llvm.call @txn_write(%t, %doid, %dsz, %ent, %elen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %y, %doid : i64, i64
    } else {
      %nd = llvm.call @txn_create(%t, %c0, %ent, %elen) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %nd, %c0 : i64
      %y = scf.if %ok -> (i64) {
        %p = llvm.call @txn_coll_put(%t, %c0, %coll, %c0, %nd) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        scf.yield %p : i64
      } else {
        scf.yield %nd : i64
      }
      scf.yield %y, %nd : i64, i64
    }
    llvm.store %x#1, %new : i64, !llvm.ptr
    %n1 = llvm.getelementptr %new[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %elen, %n1 : i64, !llvm.ptr
    return %x#0 : i64
  }
  // After the commit of a new key: the dictionary object's id and size
  // advanced, then entry e published.  Append lock held.
  func.func private @key_commit(%d: !llvm.ptr, %e: !llvm.ptr, %new: !llvm.ptr) {
    %doid = llvm.load %new : !llvm.ptr -> i64
    %n1 = llvm.getelementptr %new[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %elen = llvm.load %n1 : !llvm.ptr -> i64
    %dsz = layout.load %d, @attr_dict::@dsz : !llvm.ptr -> i64
    %dsz2 = arith.addi %dsz, %elen : i64
    layout.store %doid, %d, @attr_dict::@doid : i64, !llvm.ptr
    layout.store %dsz2, %d, @attr_dict::@dsz : i64, !llvm.ptr
    func.call @key_publish(%d, %e) : (!llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // Sets nv (canonical, with key id kid) on oid in one transaction: the
  // old value leaves the index, the new one enters it, the blob is
  // replaced, and a new key (isnew) is appended to the dictionary (new:
  // see stage_key).  Stripe held.  0 | err.
  func.func private @update(%st: !llvm.ptr, %d: !llvm.ptr, %oid: i64, %kid: i64, %isnew: i1, %key: !llvm.ptr, %klen: i64, %nv: !llvm.ptr, %new: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %vs = layout.size @attr_val
    layout.store %kid, %nv, @attr_val::@key : i64, !llvm.ptr
    %boidp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %entsp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %cnt = func.call @load_attrs(%st, %c0, %oid, %boidp, %bufp, %entsp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %cbad = arith.cmpi slt, %cnt, %c0 : i64
    %r = scf.if %cbad -> (i64) {
      scf.yield %cnt : i64
    } else {
      %boid = llvm.load %boidp : !llvm.ptr -> i64
      %ents = llvm.load %entsp : !llvm.ptr -> !llvm.ptr
      %shard = arith.shrui %oid, %c56 : i64
      %t = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      %not = llvm.icmp "eq" %t, %z : !llvm.ptr
      %r5 = scf.if %not -> (i64) {
        scf.yield %enomem : i64
      } else {
        %pos = func.call @find_key(%ents, %cnt, %kid) : (!llvm.ptr, i64, i64) -> i64
        %found = arith.cmpi sge, %pos, %c0 : i64
        // The old value leaves the index; the new one replaces it.
        %e0:2 = scf.if %found -> (i64, i64) {
          %old = func.call @ent(%ents, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
          %ik:2 = func.call @index_key(%kid, %old) : (i64, !llvm.ptr) -> (i64, i64)
          %x = llvm.call @txn_sidx_del(%t, %shard, %ik#0, %ik#1, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
          %m = llvm.call @memcpy(%old, %nv, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          scf.yield %x, %cnt : i64, i64
        } else {
          %cm1 = arith.constant -1 : i64
          %ins = arith.subi %cm1, %pos : i64
          %at = func.call @ent(%ents, %ins) : (!llvm.ptr, i64) -> !llvm.ptr
          %next = llvm.getelementptr %at[%vs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %tail = arith.subi %cnt, %ins : i64
          %tb = arith.muli %tail, %vs : i64
          %mv = llvm.call @memmove(%next, %at, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %m = llvm.call @memcpy(%at, %nv, %vs) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %c2 = arith.addi %cnt, %c1 : i64
          scf.yield %c0, %c2 : i64, i64
        }
        %ik:2 = func.call @index_key(%kid, %nv) : (i64, !llvm.ptr) -> (i64, i64)
        %e1 = llvm.call @txn_sidx_put(%t, %shard, %ik#0, %ik#1, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %e2 = scf.if %isnew -> (i64) {
          %x = func.call @stage_key(%t, %d, %key, %klen, %new) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %e3 = func.call @stage_blob(%t, %oid, %boid, %ents, %e0#1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        %ea = arith.minsi %e0#0, %e1 : i64
        %eb = arith.minsi %e2, %e3 : i64
        %err = arith.minsi %ea, %eb : i64
        %x = func.call @finish(%t, %err) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      scf.yield %r5 : i64
    }
    func.call @free_loaded(%bufp, %entsp) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r : i64
  }

  // attr_set on dictionary d with oid's stripe held.  The key's id: its
  // published entry, else (append lock taken) the entry another task
  // published meanwhile, else a new key: the next id, its entry, chunk
  // and table room ready before the commit and published after it, the
  // append lock held throughout.
  func.func private @set_locked(%st: !llvm.ptr, %d: !llvm.ptr, %oid: i64, %key: !llvm.ptr, %klen: i64, %nv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %t1 = arith.constant true
    %f = arith.constant false
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %noobj = arith.cmpi slt, %sz, %c0 : i64
    %r = scf.if %noobj -> (i64) {
      scf.yield %sz : i64
    } else {
      %am = layout.addr %d, @attr_dict::@append : !llvm.ptr
      %e0 = func.call @lookup(%d, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %known = llvm.icmp "ne" %e0, %z : !llvm.ptr
      %ek:2 = scf.if %known -> (!llvm.ptr, i1) {
        scf.yield %e0, %f : !llvm.ptr, i1
      } else {
        llvm.call @mutex_lock(%am) : (!llvm.ptr) -> ()
        %e1 = func.call @lookup(%d, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %found = llvm.icmp "ne" %e1, %z : !llvm.ptr
        scf.if %found {
          llvm.call @mutex_unlock(%am) : (!llvm.ptr) -> ()
        }
        %fresh = arith.xori %found, %t1 : i1
        scf.yield %e1, %fresh : !llvm.ptr, i1
      }
      %ne:2 = scf.if %ek#1 -> (!llvm.ptr, i64) {
        %id = layout.load %d, @attr_dict::@count : !llvm.ptr -> i64
        %a = func.call @chunk_room(%d, %id) : (!llvm.ptr, i64) -> i64
        %b = func.call @tab_room(%d) : (!llvm.ptr) -> i64
        %ab = arith.minsi %a, %b : i64
        %roomok = arith.cmpi eq, %ab, %c0 : i64
        %y:2 = scf.if %roomok -> (!llvm.ptr, i64) {
          %e = func.call @key_new(%key, %klen, %id) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %none = llvm.icmp "eq" %e, %z : !llvm.ptr
          %err = arith.select %none, %enomem, %c0 : i64
          scf.yield %e, %err : !llvm.ptr, i64
        } else {
          scf.yield %z, %ab : !llvm.ptr, i64
        }
        scf.yield %y#0, %y#1 : !llvm.ptr, i64
      } else {
        scf.yield %ek#0, %c0 : !llvm.ptr, i64
      }
      %new = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %perr = arith.cmpi ne, %ne#1, %c0 : i64
      %r1 = scf.if %perr -> (i64) {
        scf.yield %ne#1 : i64
      } else {
        %kid = layout.load %ne#0, @attr_key::@id : !llvm.ptr -> i64
        %x = func.call @update(%st, %d, %oid, %kid, %ek#1, %key, %klen, %nv, %new) : (!llvm.ptr, !llvm.ptr, i64, i64, i1, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      }
      scf.if %ek#1 {
        %okc = arith.cmpi eq, %r1, %c0 : i64
        scf.if %okc {
          func.call @key_commit(%d, %ne#0, %new) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        } else {
          func.call @free_opt(%ne#0) : (!llvm.ptr) -> ()
        }
        llvm.call @mutex_unlock(%am) : (!llvm.ptr) -> ()
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  func.func @attr_set(%st: !llvm.ptr, %oid: i64, %key: !llvm.ptr, %klen: i64, %val: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %vs = layout.size @attr_val
    %nv = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ok = func.call @check_val(%klen, %val, %nv) : (i64, !llvm.ptr, !llvm.ptr) -> i1
    %r = scf.if %ok -> (i64) {
      %dd:2 = func.call @dict_of(%st) : (!llvm.ptr) -> (!llvm.ptr, i64)
      %bad = arith.cmpi slt, %dd#1, %c0 : i64
      %x = scf.if %bad -> (i64) {
        scf.yield %dd#1 : i64
      } else {
        %m = func.call @stripe(%dd#0, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
        llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
        %y = func.call @set_locked(%st, %dd#0, %oid, %key, %klen, %nv) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }

  // Removes the attributes of oid listed in ents from the index (txn t);
  // the first error | 0.
  func.func private @unindex_all(%t: !llvm.ptr, %oid: i64, %ents: !llvm.ptr, %cnt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %r = scf.for %i = %c0 to %cnt step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kid = layout.load %e, @attr_val::@key : !llvm.ptr -> i64
      %ik:2 = func.call @index_key(%kid, %e) : (i64, !llvm.ptr) -> (i64, i64)
      %x = llvm.call @txn_sidx_del(%t, %shard, %ik#0, %ik#1, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %e2 = arith.minsi %err, %x : i64
      scf.yield %e2 : i64
    }
    return %r : i64
  }

  // Deletes key kid (del) or every attribute and the object itself
  // (whole) of oid.  Stripe held.
  func.func private @remove_locked(%st: !llvm.ptr, %oid: i64, %kid: i64, %whole: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %vs = layout.size @attr_val
    %sz = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
    %noobj = arith.cmpi slt, %sz, %c0 : i64
    %boidp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %entsp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %z, %bufp : !llvm.ptr, !llvm.ptr
    llvm.store %z, %entsp : !llvm.ptr, !llvm.ptr
    %r = scf.if %noobj -> (i64) {
      scf.yield %sz : i64
    } else {
      %cnt = func.call @load_attrs(%st, %c0, %oid, %boidp, %bufp, %entsp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %cbad = arith.cmpi slt, %cnt, %c0 : i64
      %r2 = scf.if %cbad -> (i64) {
        scf.yield %cnt : i64
      } else {
        %boid = llvm.load %boidp : !llvm.ptr -> i64
        %ents = llvm.load %entsp : !llvm.ptr -> !llvm.ptr
        %pos = scf.if %whole -> (i64) {
          scf.yield %c0 : i64
        } else {
          %x = func.call @find_key(%ents, %cnt, %kid) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %x : i64
        }
        %found = arith.cmpi sge, %pos, %c0 : i64
        %r3 = scf.if %found -> (i64) {
          %t = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
          %not = llvm.icmp "eq" %t, %z : !llvm.ptr
          %r4 = scf.if %not -> (i64) {
            scf.yield %enomem : i64
          } else {
            %err = scf.if %whole -> (i64) {
              %a = func.call @unindex_all(%t, %oid, %ents, %cnt) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              %hadblob = arith.cmpi ne, %boid, %c0 : i64
              %b = scf.if %hadblob -> (i64) {
                %x = func.call @stage_blob(%t, %oid, %boid, %ents, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
                scf.yield %x : i64
              } else {
                scf.yield %c0 : i64
              }
              %d = llvm.call @txn_delete(%t, %oid) : (!llvm.ptr, i64) -> i64
              %ab = arith.minsi %a, %b : i64
              %abd = arith.minsi %ab, %d : i64
              scf.yield %abd : i64
            } else {
              %e = func.call @ent(%ents, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
              %a = func.call @unindex_all(%t, %oid, %e, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              %next = llvm.getelementptr %e[%vs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %p1 = arith.addi %pos, %c1 : i64
              %tail = arith.subi %cnt, %p1 : i64
              %tb = arith.muli %tail, %vs : i64
              %mv = llvm.call @memmove(%e, %next, %tb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %n1 = arith.subi %cnt, %c1 : i64
              %b = func.call @stage_blob(%t, %oid, %boid, %ents, %n1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
              %ab = arith.minsi %a, %b : i64
              scf.yield %ab : i64
            }
            %x = func.call @finish(%t, %err) : (!llvm.ptr, i64) -> i64
            scf.yield %x : i64
          }
          scf.yield %r4 : i64
        } else {
          scf.yield %enoent : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    func.call @free_loaded(%bufp, %entsp) : (!llvm.ptr, !llvm.ptr) -> ()
    return %r : i64
  }

  // Id of (key, klen) in the volume's dictionary (*dout = d) | -ENOENT |
  // err.
  func.func private @key_id(%st: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %dout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enoent = arith.constant -2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %dd:2 = func.call @dict_of(%st) : (!llvm.ptr) -> (!llvm.ptr, i64)
    llvm.store %dd#0, %dout : !llvm.ptr, !llvm.ptr
    %bad = arith.cmpi slt, %dd#1, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %dd#1 : i64
    } else {
      %e = func.call @lookup(%dd#0, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %none = llvm.icmp "eq" %e, %z : !llvm.ptr
      %x = scf.if %none -> (i64) {
        scf.yield %enoent : i64
      } else {
        %id = layout.load %e, @attr_key::@id : !llvm.ptr -> i64
        scf.yield %id : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func @attr_del(%st: !llvm.ptr, %oid: i64, %key: !llvm.ptr, %klen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %kid = func.call @key_id(%st, %key, %klen, %dp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sge, %kid, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %d = llvm.load %dp : !llvm.ptr -> !llvm.ptr
      %m = func.call @stripe(%d, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
      %y = func.call @remove_locked(%st, %oid, %kid, %f) : (!llvm.ptr, i64, i64, i1) -> i64
      llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
      scf.yield %y : i64
    } else {
      scf.yield %kid : i64
    }
    return %r : i64
  }

  func.func @attr_delete_object(%st: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %dd:2 = func.call @dict_of(%st) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %bad = arith.cmpi slt, %dd#1, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %dd#1 : i64
    } else {
      %m = func.call @stripe(%dd#0, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
      llvm.call @mutex_lock(%m) : (!llvm.ptr) -> ()
      %y = func.call @remove_locked(%st, %oid, %c0, %t) : (!llvm.ptr, i64, i64, i1) -> i64
      llvm.call @mutex_unlock(%m) : (!llvm.ptr) -> ()
      scf.yield %y : i64
    }
    return %r : i64
  }

  // ---- reads (no attribute lock) ----------------------------------------------
  func.func @attr_scan(%st: !llvm.ptr, %oid: i64, %snap: i64, %key: !llvm.ptr, %klen: i64, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %ebadmsg = arith.constant -74 : i64
    %t = arith.constant true
    %f = arith.constant false
    %z = llvm.mlir.zero : !llvm.ptr
    %all = llvm.icmp "eq" %key, %z : !llvm.ptr
    %live = arith.cmpi eq, %snap, %c0 : i64
    %ss = arith.shrui %snap, %c56 : i64
    %os = arith.shrui %oid, %c56 : i64
    %sameshard = arith.cmpi eq, %ss, %os : i64
    %snapok = arith.ori %live, %sameshard : i1
    %dd:2 = func.call @dict_of(%st) : (!llvm.ptr) -> (!llvm.ptr, i64)
    %dbad = arith.cmpi slt, %dd#1, %c0 : i64
    %r = scf.if %dbad -> (i64) {
      scf.yield %dd#1 : i64
    } else {
      // A live read of something that is no object fails; snapshot reads
      // find their blob through the snapshot.
      %sz = scf.if %live -> (i64) {
        %x = llvm.call @obj_size(%st, %oid) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %kid = scf.if %all -> (i64) {
        scf.yield %c0 : i64
      } else {
        %e = func.call @lookup(%dd#0, %key, %klen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %none = llvm.icmp "eq" %e, %z : !llvm.ptr
        %x = scf.if %none -> (i64) {
          scf.yield %enoent : i64
        } else {
          %id = layout.load %e, @attr_key::@id : !llvm.ptr -> i64
          scf.yield %id : i64
        }
        scf.yield %x : i64
      }
      %e1 = arith.minsi %sz, %kid : i64
      %e2 = arith.select %snapok, %e1, %einval : i64
      %bad = arith.cmpi slt, %e2, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        scf.yield %e2 : i64
      } else {
        %boidp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
        %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %entsp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %cnt = func.call @load_attrs(%st, %snap, %oid, %boidp, %bufp, %entsp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %cbad = arith.cmpi slt, %cnt, %c0 : i64
        %r3 = scf.if %cbad -> (i64) {
          scf.yield %cnt : i64
        } else {
          %ents = llvm.load %entsp : !llvm.ptr -> !llvm.ptr
          %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          // (reported, stop, a key id without a key)
          %res:3 = scf.for %i = %c0 to %cnt step %c1 iter_args(%n = %c0, %stop = %c0, %broken = %f) -> (i64, i64, i1) : i64 {
            %e = func.call @ent(%ents, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %k = layout.load %e, @attr_val::@key : !llvm.ptr -> i64
            %want0 = arith.cmpi eq, %k, %kid : i64
            %want1 = arith.ori %all, %want0 : i1
            %running = arith.cmpi eq, %stop, %c0 : i64
            %want = arith.andi %want1, %running : i1
            %o:3 = scf.if %want -> (i64, i64, i1) {
              %kp = func.call @key_bytes(%dd#0, %k, %lp) : (!llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
              %nok = llvm.icmp "eq" %kp, %z : !llvm.ptr
              %y:3 = scf.if %nok -> (i64, i64, i1) {
                scf.yield %n, %c1, %t : i64, i64, i1
              } else {
                %kl = llvm.load %lp : !llvm.ptr -> i64
                %s = llvm.call %cb(%cx, %kp, %kl, %e) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
                %n1 = arith.addi %n, %c1 : i64
                scf.yield %n1, %s, %broken : i64, i64, i1
              }
              scf.yield %y#0, %y#1, %y#2 : i64, i64, i1
            } else {
              scf.yield %n, %stop, %broken : i64, i64, i1
            }
            scf.yield %o#0, %o#1, %o#2 : i64, i64, i1
          }
          %none = arith.cmpi eq, %res#0, %c0 : i64
          %notall = arith.xori %all, %t : i1
          %keymiss = arith.andi %none, %notall : i1
          %x = arith.select %keymiss, %enoent, %res#0 : i64
          %x2 = arith.select %res#2, %ebadmsg, %x : i64
          scf.yield %x2 : i64
        }
        func.call @free_loaded(%bufp, %entsp) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Reports the objects of one shard whose index entries in [slo, shi] of
  // index idx carry a matching value of key kid.  (reported, stop | err).
  func.func private @find_shard(%st: !llvm.ptr, %shard: i64, %idx: i64, %kid: i64, %slo: i64, %shi: i64, %lo: !llvm.ptr, %hi: !llvm.ptr, %cb: !llvm.ptr, %cx: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %enoent = arith.constant -2 : i64
    %vsz = layout.size @attr_val
    %val = llvm.alloca %vsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c64 = arith.constant 64 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %anyv = llvm.icmp "eq" %lo, %z : !llvm.ptr
    %sk = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %oids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %boidp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %entsp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    // (next skey, next oid, reported, status: 1 more, 0 done, 2 stopped by
    // the callback, < 0 error)
    %res:4 = scf.while (%k = %slo, %o = %c0, %n = %c0, %s = %c1) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %go = arith.cmpi eq, %s, %c1 : i64
      scf.condition(%go) %k, %o, %n, %s : i64, i64, i64, i64
    } do {
    ^bb0(%k2: i64, %o2: i64, %n2: i64, %s2: i64):
      %m = llvm.call @sidx_scan(%st, %shard, %idx, %k2, %o2, %shi, %sk, %oids, %c64) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %mbad = arith.cmpi slt, %m, %c0 : i64
      %out:4 = scf.if %mbad -> (i64, i64, i64, i64) {
        scf.yield %k2, %o2, %n2, %m : i64, i64, i64, i64
      } else {
        %step:2 = scf.for %i = %c0 to %m step %c1 iter_args(%nn = %n2, %st2 = %c0) -> (i64, i64) : i64 {
          %running = arith.cmpi eq, %st2, %c0 : i64
          %r:2 = scf.if %running -> (i64, i64) {
            %op = llvm.getelementptr %oids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %oid = llvm.load %op : !llvm.ptr -> i64
            // Evaluated on the encoded blob; only a decimal entry (ALP
            // column) needs the blob decoded.
            llvm.store %z, %entsp : !llvm.ptr, !llvm.ptr
            %nb = func.call @read_blob(%st, %c0, %oid, %boidp, %bufp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
            %noblob = arith.cmpi eq, %nb, %enoent : i64
            %nbad = arith.cmpi slt, %nb, %c0 : i64
            %rr:2 = scf.if %noblob -> (i64, i64) {
              scf.yield %nn, %c0 : i64, i64
            } else {
              %rb:2 = scf.if %nbad -> (i64, i64) {
                scf.yield %nn, %nb : i64, i64
              } else {
                %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
                %em = data.encoded_match attr_blob %buf, %nb key %kid in %lo, %hi into %val
                %embad = arith.cmpi slt, %em, %c0 : i64
                %edec = arith.cmpi eq, %em, %c2 : i64
                %ehit = arith.cmpi eq, %em, %c1 : i64
                %e, %mt, %merr = scf.if %edec -> (!llvm.ptr, i1, i64) {
                  %cnt = func.call @blob_decode(%buf, %nb, %entsp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
                  %cok = arith.cmpi sge, %cnt, %c0 : i64
                  %q:3 = scf.if %cok -> (!llvm.ptr, i1, i64) {
                    %ents = llvm.load %entsp : !llvm.ptr -> !llvm.ptr
                    %pos = func.call @find_key(%ents, %cnt, %kid) : (!llvm.ptr, i64, i64) -> i64
                    %ed = func.call @ent(%ents, %pos) : (!llvm.ptr, i64) -> !llvm.ptr
                    %y = scf.if %anyv -> (i1) {
                      %tt = arith.constant true
                      scf.yield %tt : i1
                    } else {
                      %x = func.call @matches(%ed, %lo, %hi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i1
                      scf.yield %x : i1
                    }
                    scf.yield %ed, %y, %c0 : !llvm.ptr, i1, i64
                  } else {
                    %ff = arith.constant false
                    scf.yield %val, %ff, %cnt : !llvm.ptr, i1, i64
                  }
                  scf.yield %q#0, %q#1, %q#2 : !llvm.ptr, i1, i64
                } else {
                  %eme = arith.select %embad, %em, %c0 : i64
                  scf.yield %val, %ehit, %eme : !llvm.ptr, i1, i64
                }
                %w:2 = scf.if %mt -> (i64, i64) {
                  // A callback's stop becomes 2 (1 means "next batch").
                  %s = llvm.call %cb(%cx, %oid, %e) : !llvm.ptr, (!llvm.ptr, i64, !llvm.ptr) -> i64
                  %stop = arith.cmpi ne, %s, %c0 : i64
                  %sv = arith.select %stop, %c2, %c0 : i64
                  %n3 = arith.addi %nn, %c1 : i64
                  scf.yield %n3, %sv : i64, i64
                } else {
                  scf.yield %nn, %merr : i64, i64
                }
                scf.yield %w#0, %w#1 : i64, i64
              }
              scf.yield %rb#0, %rb#1 : i64, i64
            }
            func.call @free_loaded(%bufp, %entsp) : (!llvm.ptr, !llvm.ptr) -> ()
            scf.yield %rr#0, %rr#1 : i64, i64
          } else {
            scf.yield %nn, %st2 : i64, i64
          }
          scf.yield %r#0, %r#1 : i64, i64
        }
        // A full batch continues after its last entry.
        %full = arith.cmpi eq, %m, %c64 : i64
        %c63 = arith.constant 63 : i64
        %lk = llvm.getelementptr %sk[%c63] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %lo2 = llvm.getelementptr %oids[%c63] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %nk = llvm.load %lk : !llvm.ptr -> i64
        %no0 = llvm.load %lo2 : !llvm.ptr -> i64
        %no = arith.addi %no0, %c1 : i64
        %stopped = arith.cmpi ne, %step#1, %c0 : i64
        %more = arith.select %full, %c1, %c0 : i64
        %s3 = arith.select %stopped, %step#1, %more : i64
        scf.yield %nk, %no, %step#0, %s3 : i64, i64, i64, i64
      }
      scf.yield %out#0, %out#1, %out#2, %out#3 : i64, i64, i64, i64
    }
    return %res#2, %res#3 : i64, i64
  }

  func.func @attr_find(%st: !llvm.ptr, %key: !llvm.ptr, %klen: i64, %lo: !llvm.ptr, %hi: !llvm.ptr, %cb: !llvm.ptr, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cmax = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %anyv = llvm.icmp "eq" %lo, %z : !llvm.ptr
    %hashi = llvm.icmp "ne" %hi, %z : !llvm.ptr
    // A range needs two numbers (a bound without lo is no range).
    %t1 = arith.constant true
    %rangebad = scf.if %hashi -> (i1) {
      %r0 = scf.if %anyv -> (i1) {
        scf.yield %t1 : i1
      } else {
        %a = func.call @is_num(%lo) : (!llvm.ptr) -> i1
        %b = func.call @is_num(%hi) : (!llvm.ptr) -> i1
        %ab = arith.andi %a, %b : i1
        %nab = arith.xori %ab, %t1 : i1
        scf.yield %nab : i1
      }
      scf.yield %r0 : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    %dp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %r = scf.if %rangebad -> (i64) {
      scf.yield %einval : i64
    } else {
      %kid = func.call @key_id(%st, %key, %klen, %dp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %nokey = arith.cmpi eq, %kid, %enoent : i64
      %kbad = arith.cmpi slt, %kid, %c0 : i64
      %r2 = scf.if %nokey -> (i64) {
        scf.yield %c0 : i64
      } else {
        %r3 = scf.if %kbad -> (i64) {
          scf.yield %kid : i64
        } else {
          // The index ranges to scan: both indexes for any value, else
          // the value's own.
          %top = llvm.select %hashi, %hi, %lo : i1, !llvm.ptr
          %ilo:2 = scf.if %anyv -> (i64, i64) {
            %bn = layout.constant @ATTR_IDX_NUM
            %i = arith.ori %bn, %kid : i64
            scf.yield %i, %c0 : i64, i64
          } else {
            %x:2 = func.call @index_key(%kid, %lo) : (i64, !llvm.ptr) -> (i64, i64)
            scf.yield %x#0, %x#1 : i64, i64
          }
          %shi = scf.if %anyv -> (i64) {
            scf.yield %cmax : i64
          } else {
            %x:2 = func.call @index_key(%kid, %top) : (i64, !llvm.ptr) -> (i64, i64)
            scf.yield %x#1 : i64
          }
          // A range scans 8 doubles further on each side: a secondary key
          // is fl(fl(num) / 10^scale), within 3 doubles of the exactly
          // rounded value when num needs more than 53 bits, so a value
          // just above lo can map below lo's key (and one just below hi
          // above hi's); the exact comparison drops the extra candidates.
          %c8 = arith.constant 8 : i64
          %lo8 = arith.subi %ilo#1, %c8 : i64
          %lfits = arith.cmpi uge, %ilo#1, %c8 : i64
          %wlo = arith.select %lfits, %lo8, %c0 : i64
          %hi8 = arith.addi %shi, %c8 : i64
          %hfits = arith.cmpi ugt, %hi8, %shi : i64
          %whi = arith.select %hfits, %hi8, %cmax : i64
          %slo2 = arith.select %hashi, %wlo, %ilo#1 : i64
          %shi2 = arith.select %hashi, %whi, %shi : i64
          %bs = layout.constant @ATTR_IDX_STR
          %sidx = arith.ori %bs, %kid : i64
          %npass = arith.select %anyv, %c2, %c1 : i64
          %ns = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
          %res:2 = scf.for %pass = %c0 to %npass step %c1 iter_args(%n = %c0, %s = %c0) -> (i64, i64) : i64 {
            %second = arith.cmpi eq, %pass, %c1 : i64
            %idx = arith.select %second, %sidx, %ilo#0 : i64
            %q:2 = scf.for %sh = %c0 to %ns step %c1 iter_args(%n2 = %n, %s2 = %s) -> (i64, i64) : i64 {
              %running = arith.cmpi eq, %s2, %c0 : i64
              %w:2 = scf.if %running -> (i64, i64) {
                %y:2 = func.call @find_shard(%st, %sh, %idx, %kid, %slo2, %shi2, %lo, %hi, %cb, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i64)
                %n3 = arith.addi %n2, %y#0 : i64
                scf.yield %n3, %y#1 : i64, i64
              } else {
                scf.yield %n2, %s2 : i64, i64
              }
              scf.yield %w#0, %w#1 : i64, i64
            }
            scf.yield %q#0, %q#1 : i64, i64
          }
          %err = arith.cmpi slt, %res#1, %c0 : i64
          %x = arith.select %err, %res#1, %res#0 : i64
          scf.yield %x : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // attr_find callback of attr_select: appends oid to cx (@attr_ids),
  // doubling its room; stops with err = -ENOMEM when that fails.
  func.func private @collect_id(%cx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ids = layout.load %cx, @attr_ids::@ids : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @attr_ids::@n : !llvm.ptr -> i64
    %cap = layout.load %cx, @attr_ids::@cap : !llvm.ptr -> i64
    %full = arith.cmpi eq, %n, %cap : i64
    %buf = scf.if %full -> (!llvm.ptr) {
      %twice = arith.muli %cap, %c2 : i64
      %ncap = arith.maxui %twice, %c64 : i64
      %bytes = arith.muli %ncap, %c8 : i64
      %nb = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
      %ok = llvm.icmp "ne" %nb, %null : !llvm.ptr
      scf.if %ok {
        %old = arith.muli %n, %c8 : i64
        %cp = llvm.call @memcpy(%nb, %ids, %old) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        func.call @free_opt(%ids) : (!llvm.ptr) -> ()
        layout.store %nb, %cx, @attr_ids::@ids : !llvm.ptr, !llvm.ptr
        layout.store %ncap, %cx, @attr_ids::@cap : i64, !llvm.ptr
      }
      scf.yield %nb : !llvm.ptr
    } else {
      scf.yield %ids : !llvm.ptr
    }
    %ok = llvm.icmp "ne" %buf, %null : !llvm.ptr
    %r = scf.if %ok -> (i64) {
      %p = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %oid, %p : i64, !llvm.ptr
      %n1 = arith.addi %n, %c1 : i64
      layout.store %n1, %cx, @attr_ids::@n : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      layout.store %enomem, %cx, @attr_ids::@err : i64, !llvm.ptr
      scf.yield %c1 : i64
    }
    return %r : i64
  }

  // The bitmap of the objects matching predicate p into *out.  0 | err.
  func.func private @pred_bitmap(%st: !llvm.ptr, %p: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %key = layout.load %p, @attr_pred::@key : !llvm.ptr -> !llvm.ptr
    %kl = layout.load %p, @attr_pred::@klen : !llvm.ptr -> i64
    %lo = layout.load %p, @attr_pred::@lo : !llvm.ptr -> !llvm.ptr
    %hi = layout.load %p, @attr_pred::@hi : !llvm.ptr -> !llvm.ptr
    %isz = layout.size @attr_ids
    %cx = llvm.alloca %isz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %null, %cx, @attr_ids::@ids : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @attr_ids::@n : i64, !llvm.ptr
    layout.store %c0, %cx, @attr_ids::@cap : i64, !llvm.ptr
    layout.store %c0, %cx, @attr_ids::@err : i64, !llvm.ptr
    %cb = work.fn_addr @collect_id
    %f = func.call @attr_find(%st, %key, %kl, %lo, %hi, %cb, %cx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %ce = layout.load %cx, @attr_ids::@err : !llvm.ptr -> i64
    %ids = layout.load %cx, @attr_ids::@ids : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @attr_ids::@n : !llvm.ptr -> i64
    %ferr = arith.cmpi slt, %f, %c0 : i64
    %cerr = arith.cmpi ne, %ce, %c0 : i64
    %e0 = arith.select %cerr, %ce, %c0 : i64
    %e1 = arith.select %ferr, %f, %e0 : i64
    %bad = arith.cmpi ne, %e1, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e1 : i64
    } else {
      algo.sort %ids, %n
      %bm = llvm.call @roaring_from_sorted(%ids, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %nobm = llvm.icmp "eq" %bm, %null : !llvm.ptr
      %r2 = scf.if %nobm -> (i64) {
        scf.yield %enomem : i64
      } else {
        %o = llvm.call @roaring_optimize(%bm) : (!llvm.ptr) -> i64
        %oerr = arith.cmpi ne, %o, %c0 : i64
        scf.if %oerr {
          llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
        } else {
          llvm.store %bm, %out : !llvm.ptr, !llvm.ptr
        }
        scf.yield %o : i64
      }
      scf.yield %r2 : i64
    }
    func.call @free_opt(%ids) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // Pair j of a reduction level: nxt[j] = bms[ord 2j] AND / OR bms[ord
  // 2j + 1] (ord: cardinality << 8 | index, ascending), null without
  // memory.
  func.func private @pair(%bms: !llvm.ptr, %ord: !llvm.ptr, %nxt: !llvm.ptr, %j: i64, %and: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %j2 = arith.addi %j, %j : i64
    %j3 = arith.addi %j2, %c1 : i64
    %oa = llvm.getelementptr %ord[%j2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ob = llvm.getelementptr %ord[%j3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ka = llvm.load %oa : !llvm.ptr -> i64
    %kb = llvm.load %ob : !llvm.ptr -> i64
    %ia = arith.andi %ka, %c255 : i64
    %ib = arith.andi %kb, %c255 : i64
    %pa = llvm.getelementptr %bms[%ia] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %pb = llvm.getelementptr %bms[%ib] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %a = llvm.load %pa : !llvm.ptr -> !llvm.ptr
    %b = llvm.load %pb : !llvm.ptr -> !llvm.ptr
    %isand = arith.cmpi ne, %and, %c0 : i64
    %x = scf.if %isand -> (!llvm.ptr) {
      %y = llvm.call @roaring_and(%a, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %y : !llvm.ptr
    } else {
      %y = llvm.call @roaring_or(%a, %b) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
      scf.yield %y : !llvm.ptr
    }
    %np = llvm.getelementptr %nxt[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %x, %np : !llvm.ptr, !llvm.ptr
    return
  }
  // Frees the non-null bitmaps of bms[0, n).
  func.func private @free_bms(%bms: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %bm = llvm.load %bp : !llvm.ptr -> !llvm.ptr
      %some = llvm.icmp "ne" %bm, %null : !llvm.ptr
      scf.if %some {
        llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
      }
      llvm.store %null, %bp : !llvm.ptr, !llvm.ptr
    }
    return
  }
  // AND (and != 0) or OR of the bitmaps bms[0, n), 1 <= n <= 16, which
  // are consumed (freed, or the result): a pairwise reduction whose levels
  // order the bitmaps by cardinality (algo.sort over card << 8 |
  // index) and combine neighbours, from @ATTR_PAIR_PAR pairs on as
  // parallel tasks; an odd largest one goes up as it is.  An AND stops at
  // an empty bitmap, which is the result.  (result, 0) | (null, err).
  func.func private @combine(%bms: !llvm.ptr, %n: i64, %and: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ppar = layout.constant @ATTR_PAIR_PAR
    %ord = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %nxt = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
    %isand = arith.cmpi ne, %and, %c0 : i64
    // (bitmaps left, status: 0 combining, 1 an AND met an empty bitmap,
    // < 0 error)
    %fin:2 = scf.while (%m = %n, %s = %c0) : (i64, i64) -> (i64, i64) {
      %many = arith.cmpi ugt, %m, %c1 : i64
      %going = arith.cmpi eq, %s, %c0 : i64
      %go = arith.andi %many, %going : i1
      scf.condition(%go) %m, %s : i64, i64
    } do {
    ^bb0(%m2: i64, %s2: i64):
      scf.for %i = %c0 to %m2 step %c1 : i64 {
        %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %bm = llvm.load %bp : !llvm.ptr -> !llvm.ptr
        %card = llvm.call @roaring_cardinality(%bm) : (!llvm.ptr) -> i64
        %ck = arith.shli %card, %c8 : i64
        %k = arith.ori %ck, %i : i64
        %op = llvm.getelementptr %ord[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %k, %op : i64, !llvm.ptr
      }
      algo.sort %ord, %m2
      %first = llvm.load %ord : !llvm.ptr -> i64
      %fi = arith.andi %first, %c255 : i64
      %fcard = arith.shrui %first, %c8 : i64
      %empty = arith.cmpi eq, %fcard, %c0 : i64
      %stop = arith.andi %isand, %empty : i1
      %res:2 = scf.if %stop -> (i64, i64) {
        // The empty bitmap is the result; the others go.
        %fp = llvm.getelementptr %bms[%fi] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %e = llvm.load %fp : !llvm.ptr -> !llvm.ptr
        llvm.store %null, %fp : !llvm.ptr, !llvm.ptr
        func.call @free_bms(%bms, %m2) : (!llvm.ptr, i64) -> ()
        llvm.store %e, %bms : !llvm.ptr, !llvm.ptr
        scf.yield %c1, %c1 : i64, i64
      } else {
        %p = arith.shrui %m2, %c1 : i64
        %several = arith.cmpi uge, %p, %ppar : i64
        scf.if %several {
          work.parallel_for %c0 to %p grain %c1 {
          ^bb0(%j: i64):
            func.call @pair(%bms, %ord, %nxt, %j, %and) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
            work.parallel_yield
          }
        } else {
          scf.for %j = %c0 to %p step %c1 : i64 {
            func.call @pair(%bms, %ord, %nxt, %j, %and) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          }
        }
        // The odd largest one carried; the operands freed.
        %odd = arith.andi %m2, %c1 : i64
        %hasodd = arith.cmpi ne, %odd, %c0 : i64
        %lastk = arith.subi %m2, %c1 : i64
        %lp = llvm.getelementptr %ord[%lastk] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %lk = llvm.load %lp : !llvm.ptr -> i64
        %li = arith.andi %lk, %c255 : i64
        %lbp = llvm.getelementptr %bms[%li] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %last = llvm.load %lbp : !llvm.ptr -> !llvm.ptr
        %carried = llvm.select %hasodd, %last, %null : i1, !llvm.ptr
        scf.if %hasodd {
          llvm.store %null, %lbp : !llvm.ptr, !llvm.ptr
        }
        func.call @free_bms(%bms, %m2) : (!llvm.ptr, i64) -> ()
        %lost = scf.for %j = %c0 to %p step %c1 iter_args(%b = %c0) -> (i64) : i64 {
          %np = llvm.getelementptr %nxt[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %x = llvm.load %np : !llvm.ptr -> !llvm.ptr
          %bp = llvm.getelementptr %bms[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          llvm.store %x, %bp : !llvm.ptr, !llvm.ptr
          %nox = llvm.icmp "eq" %x, %null : !llvm.ptr
          %one = arith.extui %nox : i1 to i64
          %b2 = arith.addi %b, %one : i64
          scf.yield %b2 : i64
        }
        %cp = llvm.getelementptr %bms[%p] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        scf.if %hasodd {
          llvm.store %carried, %cp : !llvm.ptr, !llvm.ptr
        }
        %m3 = arith.addi %p, %odd : i64
        %failed = arith.cmpi ne, %lost, %c0 : i64
        %s3 = scf.if %failed -> (i64) {
          func.call @free_bms(%bms, %m3) : (!llvm.ptr, i64) -> ()
          scf.yield %enomem : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %m3, %s3 : i64, i64
      }
      scf.yield %res#0, %res#1 : i64, i64
    }
    %ok = arith.cmpi sge, %fin#1, %c0 : i64
    %r:2 = scf.if %ok -> (!llvm.ptr, i64) {
      %b0 = llvm.load %bms : !llvm.ptr -> !llvm.ptr
      scf.yield %b0, %c0 : !llvm.ptr, i64
    } else {
      scf.yield %null, %fin#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }
  // The AND of alternative k (predicates [bnd[k], bnd[k + 1]) of bms)
  // into alts[k], its status into aerr[k].
  func.func private @alt_and(%bms: !llvm.ptr, %bnd: !llvm.ptr, %alts: !llvm.ptr, %aerr: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %k1 = arith.addi %k, %c1 : i64
    %bp = llvm.getelementptr %bnd[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %ep = llvm.getelementptr %bnd[%k1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %b = llvm.load %bp : !llvm.ptr -> i64
    %e = llvm.load %ep : !llvm.ptr -> i64
    %n = arith.subi %e, %b : i64
    %sub = llvm.getelementptr %bms[%b] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %x:2 = func.call @combine(%sub, %n, %c1) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
    %ap = llvm.getelementptr %alts[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    llvm.store %x#0, %ap : !llvm.ptr, !llvm.ptr
    %rp = llvm.getelementptr %aerr[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %x#1, %rp : i64, !llvm.ptr
    return
  }
  // The first nonzero of v[0, n) | 0.
  func.func private @first_err(%v: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %v[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %e = llvm.load %p : !llvm.ptr -> i64
      %none = arith.cmpi eq, %err, %c0 : i64
      %e2 = arith.select %none, %e, %err : i64
      scf.yield %e2 : i64
    }
    return %r : i64
  }

  func.func @attr_select(%st: !llvm.ptr, %preds: !llvm.ptr, %npred: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c17 = arith.constant 17 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %psz = layout.size @attr_pred
    %qpar = layout.constant @ATTR_SELECT_PAR
    %none = arith.cmpi eq, %npred, %c0 : i64
    %many = arith.cmpi ugt, %npred, %c16 : i64
    %bad = arith.ori %none, %many : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %bms = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
      %errs = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
      %bnd = llvm.alloca %c17 x i64 : (i64) -> !llvm.ptr
      %alts = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
      %aerr = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %npred step %c1 : i64 {
        %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %null, %bp : !llvm.ptr, !llvm.ptr
      }
      // 1. Every predicate's bitmap into its slot (status in errs).
      %par = arith.cmpi uge, %npred, %qpar : i64
      scf.if %par {
        work.parallel_for %c0 to %npred grain %c1 {
        ^bb0(%i: i64):
          %off = arith.muli %i, %psz : i64
          %p = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %x = func.call @pred_bitmap(%st, %p, %bp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %ep : i64, !llvm.ptr
          work.parallel_yield
        }
      } else {
        scf.for %i = %c0 to %npred step %c1 : i64 {
          %off = arith.muli %i, %psz : i64
          %p = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bp = llvm.getelementptr %bms[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
          %x = func.call @pred_bitmap(%st, %p, %bp) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %x, %ep : i64, !llvm.ptr
        }
      }
      %err = func.call @first_err(%errs, %npred) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        // 2. Alternative k is predicates [bnd[k], bnd[k + 1]).
        %nalt = scf.for %i = %c0 to %npred step %c1 iter_args(%k = %c0) -> (i64) : i64 {
          %off = arith.muli %i, %psz : i64
          %p = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %alt = layout.load %p, @attr_pred::@alt : !llvm.ptr -> i64
          %marked = arith.cmpi ne, %alt, %c0 : i64
          %first = arith.cmpi eq, %i, %c0 : i64
          %starts = arith.ori %marked, %first : i1
          scf.if %starts {
            %kp = llvm.getelementptr %bnd[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %i, %kp : i64, !llvm.ptr
          }
          %inc = arith.extui %starts : i1 to i64
          %k2 = arith.addi %k, %inc : i64
          scf.yield %k2 : i64
        }
        %ep = llvm.getelementptr %bnd[%nalt] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %npred, %ep : i64, !llvm.ptr
        // 3. Each alternative's AND, alternatives as parallel tasks.
        %several = arith.cmpi ugt, %nalt, %c1 : i64
        scf.if %several {
          work.parallel_for %c0 to %nalt grain %c1 {
          ^bb0(%k: i64):
            func.call @alt_and(%bms, %bnd, %alts, %aerr, %k) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
            work.parallel_yield
          }
        } else {
          func.call @alt_and(%bms, %bnd, %alts, %aerr, %c0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
        }
        %aer = func.call @first_err(%aerr, %nalt) : (!llvm.ptr, i64) -> i64
        %aok = arith.cmpi eq, %aer, %c0 : i64
        %r3 = scf.if %aok -> (i64) {
          // 4. Their OR.
          %u:2 = func.call @combine(%alts, %nalt, %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64)
          %uok = arith.cmpi eq, %u#1, %c0 : i64
          %x = scf.if %uok -> (i64) {
            llvm.store %u#0, %out : !llvm.ptr, !llvm.ptr
            %n = llvm.call @roaring_cardinality(%u#0) : (!llvm.ptr) -> i64
            scf.yield %n : i64
          } else {
            scf.yield %u#1 : i64
          }
          scf.yield %x : i64
        } else {
          func.call @free_bms(%alts, %nalt) : (!llvm.ptr, i64) -> ()
          scf.yield %aer : i64
        }
        scf.yield %r3 : i64
      } else {
        func.call @free_bms(%bms, %npred) : (!llvm.ptr, i64) -> ()
        scf.yield %err : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
}
