// Zstandard dictionaries for cold extents (spec §14.1, §14.3): shared,
// immutable dictionaries trained in the background and named by id from the
// extent descriptors that use them.
//
// Training.  store_dict_train samples up to @DICT_SAMPLES extents of the
// volume (their decoded bytes, at most @DICT_SAMPLE_BYTES of each, delta
// and pinned extents skipped), trains a formatted RFC 8878 dictionary of at
// most @DICT_CAP bytes with lib/compress/zdict.mlir (fastCover, after
// Liao, Petri, Moffat, Wirth, "Effective Construction of Relative
// Lempel-Ziv Dictionaries", WWW 2016) and stores it as a pinned extent of
// shard 0 (@EXT_PINNED: never recompressed, so reading a dictionary never
// needs a dictionary; sealed like any extent on an encrypted volume).  The
// registry is collection @DICT_COLL of shard 0: key = dictionary id
// 1..@DICT_MAX -> extent id, written in the same lock hold as the extent
// and made durable by a commit of shard 0; the newest id is the current
// dictionary.  The maintenance task (store/store_sb.mlir) trains the first
// dictionary once the cleaner has recompressed @DICT_TRIGGER cold extents,
// so training stays off every latency-sensitive path; one attempt per mount
// (a later period tries again only after -ENOMEM).  An extent whose
// registration fails drops its reference again.
//
// Use.  The cleaner recompresses a cold extent with the dictionary most
// similar to it (store/codec.mlir st_dict_pick: the current one unless an
// older one shares more sketch features; codec 3, the id in codec bits
// 16-31; store/cleaner.mlir) and keeps the result only when it is smaller.  Reads find the dictionary by id
// (st_dict_get: a RAM table loaded on first use from the registry) and
// decode with zstd_decompress_dict.  Dictionaries are never deleted, so a
// dictionary lives as long as any chunk naming it; at most @DICT_MAX
// (16 x 16 KiB) exist, after which training stops and the newest stays
// current.
//
// API (st = mounted store):
//   store_dict_sample(st, samples, sizes) -> kept samples | err: the
//       sampling step of store_dict_train (below), alone
//   store_dict_train(st) -> new dictionary id | -ENODATA (too few samples) |
//       -ENOSPC (@DICT_MAX reached) | -EACCES (encrypted volume locked) | err
//   store_dict_current(st) -> current id | 0 none | err
// Store-internal:
//   st_dict_get(st, id, lenp) -> dictionary bytes (RAM, owned by the store) |
//       null; *lenp = length
//   st_dict_pending(st) -> i1             the training trigger is due
//   st_dict_maint(st)                     maintenance-task training trigger
//   st_dict_free(st)                      unmount
// Sampling runs in parallel: one task per shard scans its extent table in
// batches of @DICT_SCAN_BATCH records per shard-lock hold, each batch
// resuming after the last extent id of the previous one (the batched load
// of store/names.mlir), so training never holds a shard lock for a whole
// table; the first @DICT_SAMPLES candidates in shard order are kept (the
// choice of one serial scan), their prefixes decoded by parallel tasks
// into fixed slots j x @DICT_SAMPLE_BYTES and packed for zdict_train by a
// serial pass over the prefix sums of their sizes.
// Complexity: sampling O(S x samples) records scanned (S shards, in
// parallel, O(log n) per batch to resume) and O(samples x sample bytes)
// decoding over P CPUs; zdict_train O(n) d-mer counting over the n
// sample bytes, then ten (d, k) candidates built and trial-compressed in
// parallel; one registry lookup and one extent read the first time an id
// is used.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memmove(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_add(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_ext_ref(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_commit(!llvm.ptr, i64) -> i64
  llvm.func @st_crypt_on(!llvm.ptr) -> i1
  llvm.func @st_seal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @extent_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @coll_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_get(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @coll_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @zdict_train(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64

  // The RAM table: @DICT_MAX + 1 {ptr, len} slots indexed by id, allocated
  // on first use (store field @dicts).
  func.func private @table(%s: !llvm.ptr) -> !llvm.ptr {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t0 = layout.load %s, @store::@dicts atomic acquire : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t0, %null : !llvm.ptr
    %r = scf.if %none -> (!llvm.ptr) {
      %km = layout.constant @DICT_MAX
      %n = arith.addi %km, %c1 : i64
      %b = arith.muli %n, %c16 : i64
      %t = llvm.call @alloc_zeroed(%b) : (i64) -> !llvm.ptr
      %slot = layout.addr %s, @store::@dicts : !llvm.ptr
      %res = llvm.cmpxchg %slot, %null, %t acq_rel acquire : !llvm.ptr, !llvm.ptr
      %won = llvm.extractvalue %res[1] : !llvm.struct<(ptr, i1)>
      %cur = llvm.extractvalue %res[0] : !llvm.struct<(ptr, i1)>
      %x = scf.if %won -> (!llvm.ptr) {
        scf.yield %t : !llvm.ptr
      } else {
        %tn = llvm.icmp "ne" %t, %null : !llvm.ptr
        scf.if %tn {
          llvm.call @free(%t) : (!llvm.ptr) -> ()
        }
        scf.yield %cur : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %t0 : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func @st_dict_free(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = layout.load %s, @store::@dicts : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %t, %null : !llvm.ptr
    scf.if %has {
      %km = layout.constant @DICT_MAX
      %n = arith.addi %km, %c1 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %e = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
        %p = llvm.load %e : !llvm.ptr -> !llvm.ptr
        %hp = llvm.icmp "ne" %p, %null : !llvm.ptr
        scf.if %hp {
          llvm.call @free(%p) : (!llvm.ptr) -> ()
        }
      }
      llvm.call @free(%t) : (!llvm.ptr) -> ()
    }
    return
  }
  // Dictionary `id` (1..@DICT_MAX): from the RAM table, else read from its
  // registry extent and kept.  null when absent or unreadable.
  func.func @st_dict_get(%s: !llvm.ptr, %id: i64, %lenp: !llvm.ptr) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %km = layout.constant @DICT_MAX
    %lo = arith.cmpi uge, %id, %c1 : i64
    %hi = arith.cmpi ule, %id, %km : i64
    %valid = arith.andi %lo, %hi : i1
    %t = func.call @table(%s) : (!llvm.ptr) -> !llvm.ptr
    %tok = llvm.icmp "ne" %t, %null : !llvm.ptr
    %go = arith.andi %valid, %tok : i1
    %r = scf.if %go -> (!llvm.ptr) {
      %e = llvm.getelementptr %t[%id] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<2 x i64>
      %p = llvm.load %e atomic acquire {alignment = 8 : i64} : !llvm.ptr -> !llvm.ptr
      %lp = llvm.getelementptr %e[8] : (!llvm.ptr) -> !llvm.ptr, i8
      %have = llvm.icmp "ne" %p, %null : !llvm.ptr
      %x = scf.if %have -> (!llvm.ptr) {
        %l = llvm.load %lp : !llvm.ptr -> i64
        llvm.store %l, %lenp : i64, !llvm.ptr
        scf.yield %p : !llvm.ptr
      } else {
        %kc = layout.constant @DICT_COLL
        %eid = llvm.call @coll_get(%s, %c0, %kc, %id) : (!llvm.ptr, i64, i64, i64) -> i64
        %found = arith.cmpi sgt, %eid, %c0 : i64
        %y = scf.if %found -> (!llvm.ptr) {
          %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
          %esz = layout.size @extent
          %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
          llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
          %g = llvm.call @st_ext_get(%sh0, %eid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
          %gok = arith.cmpi sgt, %g, %c0 : i64
          %z = scf.if %gok -> (!llvm.ptr) {
            %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
            %ll = arith.shrui %sl, %c32 : i64
            %buf = llvm.call @alloc(%ll) : (i64) -> !llvm.ptr
            %bn = llvm.icmp "eq" %buf, %null : !llvm.ptr
            %w = scf.if %bn -> (!llvm.ptr) {
              scf.yield %null : !llvm.ptr
            } else {
              %n = llvm.call @extent_load(%s, %c0, %eid, %d, %buf) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
              %nok = arith.cmpi eq, %n, %ll : i64
              %v = scf.if %nok -> (!llvm.ptr) {
                llvm.store %ll, %lp : i64, !llvm.ptr
                %res = llvm.cmpxchg %e, %null, %buf acq_rel acquire : !llvm.ptr, !llvm.ptr
                %won = llvm.extractvalue %res[1] : !llvm.struct<(ptr, i1)>
                %cur = llvm.extractvalue %res[0] : !llvm.struct<(ptr, i1)>
                %q = scf.if %won -> (!llvm.ptr) {
                  scf.yield %buf : !llvm.ptr
                } else {
                  llvm.call @free(%buf) : (!llvm.ptr) -> ()
                  scf.yield %cur : !llvm.ptr
                }
                llvm.store %ll, %lenp : i64, !llvm.ptr
                scf.yield %q : !llvm.ptr
              } else {
                llvm.call @free(%buf) : (!llvm.ptr) -> ()
                scf.yield %null : !llvm.ptr
              }
              scf.yield %v : !llvm.ptr
            }
            scf.yield %w : !llvm.ptr
          } else {
            scf.yield %null : !llvm.ptr
          }
          llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
          scf.yield %z : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        scf.yield %y : !llvm.ptr
      }
      scf.yield %x : !llvm.ptr
    } else {
      scf.yield %null : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  // The newest registered id (0: none).
  func.func @store_dict_current(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %km = layout.constant @DICT_MAX
    %kc = layout.constant @DICT_COLL
    %keys = llvm.alloca %km x i64 : (i64) -> !llvm.ptr
    %oids = llvm.alloca %km x i64 : (i64) -> !llvm.ptr
    %n = llvm.call @coll_scan(%s, %c0, %kc, %c1, %km, %c0, %keys, %oids, %km) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %some = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %l = arith.subi %n, %c1 : i64
      %p = llvm.getelementptr %keys[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %p : !llvm.ptr -> i64
      scf.yield %k : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }
  // Sample collection: extent-table scan into a @dict_cx of up to cap
  // extents that may carry data (not delta, not pinned), stopping after
  // @dict_cx::@batch records (the lock hold's batch; @last is the last
  // extent id seen, where the next batch resumes).
  func.func private @cb_sample(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %cx, @dict_cx::@n : !llvm.ptr -> i64
    %cap = layout.load %cx, @dict_cx::@cap : !llvm.ptr -> i64
    %seen = layout.load %cx, @dict_cx::@seen : !llvm.ptr -> i64
    %batch = layout.load %cx, @dict_cx::@batch : !llvm.ptr -> i64
    %eid = layout.load %k, @okey::@k0 : !llvm.ptr -> i64
    %cc = layout.load %v, @extent::@codec : !llvm.ptr -> i64
    %kd = layout.constant @EXT_DELTA
    %kp = layout.constant @EXT_PINNED
    %kdp = arith.ori %kd, %kp : i64
    %fl = arith.andi %cc, %kdp : i64
    %plain = arith.cmpi eq, %fl, %c0 : i64
    %room = arith.cmpi ult, %n, %cap : i64
    %take = arith.andi %plain, %room : i1
    %n1 = scf.if %take -> (i64) {
      %vec = layout.load %cx, @dict_cx::@vec : !llvm.ptr -> !llvm.ptr
      %esz = layout.size @victim_ext
      %o = arith.muli %n, %esz : i64
      %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %eid, %e, @victim_ext::@eid : i64, !llvm.ptr
      %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      %dsz = layout.size @extent
      %m = llvm.call @memcpy(%dd, %v, %dsz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %x = arith.addi %n, %c1 : i64
      layout.store %x, %cx, @dict_cx::@n : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %n : i64
    }
    %seen1 = arith.addi %seen, %c1 : i64
    layout.store %seen1, %cx, @dict_cx::@seen : i64, !llvm.ptr
    layout.store %eid, %cx, @dict_cx::@last : i64, !llvm.ptr
    %full = arith.cmpi uge, %n1, %cap : i64
    %done = arith.cmpi uge, %seen1, %batch : i64
    %stop = arith.ori %full, %done : i1
    %r = arith.extui %stop : i1 to i64
    return %r : i64
  }
  // Shard i's first @DICT_SAMPLES sample candidates in extent order into
  // vec (@victim_ext each, the shard in the descriptor's @refs word):
  // batches of @DICT_SCAN_BATCH extent records per lock hold, each
  // resuming after the last id the previous one saw (as names.mlir loads
  // a directory), so training never holds a shard lock for a whole-tree
  // scan.  The candidates found (or an error).
  func.func private @shard_samples(%s: !llvm.ptr, %i: i64, %vec: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %true = arith.constant true
    %ksm = layout.constant @DICT_SAMPLES
    %kb = layout.constant @DICT_SCAN_BATCH
    %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
    %ke = layout.constant @TREE_EXT
    %t = layout.addr %sh, @shard::@trees[%ke] : !llvm.ptr
    %cxsz = layout.size @dict_cx
    %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    layout.store %vec, %cx, @dict_cx::@vec : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @dict_cx::@n : i64, !llvm.ptr
    layout.store %ksm, %cx, @dict_cx::@cap : i64, !llvm.ptr
    layout.store %kb, %cx, @dict_cx::@batch : i64, !llvm.ptr
    %fp = work.fn_addr @cb_sample
    // (next extent id, error, more)
    %r:3 = scf.while (%lo = %c0, %err = %c0, %more = %true) : (i64, i64, i1) -> (i64, i64, i1) {
      scf.condition(%more) %lo, %err, %more : i64, i64, i1
    } do {
    ^bb0(%lo: i64, %e0: i64, %m0: i1):
      layout.store %c0, %cx, @dict_cx::@seen : i64, !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %x = llvm.call @bpt_scan(%t, %lo, %c0, %c0, %cmax, %cmax, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %n = layout.load %cx, @dict_cx::@n : !llvm.ptr -> i64
      %seen = layout.load %cx, @dict_cx::@seen : !llvm.ptr -> i64
      %last = layout.load %cx, @dict_cx::@last : !llvm.ptr -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %room = arith.cmpi ult, %n, %ksm : i64
      %batchfull = arith.cmpi uge, %seen, %kb : i64
      %notlast = arith.cmpi ne, %last, %cmax : i64
      %go0 = arith.andi %room, %batchfull : i1
      %go1 = arith.andi %go0, %notlast : i1
      %nbad = arith.xori %bad, %true : i1
      %go = arith.andi %go1, %nbad : i1
      %next = arith.addi %last, %c1 : i64
      %e1 = arith.select %bad, %x, %c0 : i64
      scf.yield %next, %e1, %go : i64, i64, i1
    }
    %n = layout.load %cx, @dict_cx::@n : !llvm.ptr -> i64
    %vsz = layout.size @victim_ext
    scf.for %j = %c0 to %n step %c1 : i64 {
      %o = arith.muli %j, %vsz : i64
      %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
      layout.store %i, %dd, @extent::@refs : i64, !llvm.ptr
    }
    %failed = arith.cmpi slt, %r#1, %c0 : i64
    %res = arith.select %failed, %r#1, %n : i64
    return %res : i64
  }
  // Decodes sample j's prefix (at most @DICT_SAMPLE_BYTES) into its fixed
  // slot j x @DICT_SAMPLE_BYTES of samples; the bytes kept (0: unreadable
  // or shorter than 8 bytes, not a sample).
  func.func private @decode_sample(%s: !llvm.ptr, %vec: !llvm.ptr, %j: i64, %samples: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %chmax = layout.constant @CHUNK_MAX
    %ksb = layout.constant @DICT_SAMPLE_BYTES
    %vsz = layout.size @victim_ext
    %o = arith.muli %j, %vsz : i64
    %e = llvm.getelementptr %vec[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %eid = layout.load %e, @victim_ext::@eid : !llvm.ptr -> i64
    %dd = layout.addr %e, @victim_ext::@desc : !llvm.ptr
    %shard = layout.load %dd, @extent::@refs : !llvm.ptr -> i64
    %chunk = llvm.call @alloc(%chmax) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %chunk, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %c0 : i64
    } else {
      %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %l = llvm.call @extent_load(%s, %shard, %eid, %dd, %chunk) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
      %got = arith.cmpi sge, %l, %c8 : i64
      %take0 = arith.minui %l, %ksb : i64
      %take = arith.select %got, %take0, %c0 : i64
      scf.if %got {
        %so = arith.muli %j, %ksb : i64
        %dst = llvm.getelementptr %samples[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%dst, %chunk, %take) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      llvm.call @free(%chunk) : (!llvm.ptr) -> ()
      scf.yield %take : i64
    }
    return %r : i64
  }
  // Samples every shard for training: one scan task per shard
  // (shard_samples) fills its own vector; the first @DICT_SAMPLES
  // candidates in shard order are kept (the serial scan's choice); their
  // prefixes are decoded as parallel tasks into fixed slots of `samples`
  // (decode_sample; grain @DICT_DECODE_GRAIN samples) and packed to the
  // front by one serial pass over the sizes' prefix sums, the kept sizes
  // in `sizes`.  samples: @DICT_SAMPLES x @DICT_SAMPLE_BYTES bytes, sizes:
  // @DICT_SAMPLES words.  Kept samples | err.
  func.func @store_dict_sample(%s: !llvm.ptr, %samples: !llvm.ptr, %sizes: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ksm = layout.constant @DICT_SAMPLES
    %ksb = layout.constant @DICT_SAMPLE_BYTES
    %vsz = layout.size @victim_ext
    %ns = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %per = arith.muli %ksm, %vsz : i64
    %vb = arith.muli %ns, %per : i64
    %vecs = llvm.call @alloc(%vb) : (i64) -> !llvm.ptr
    %nb = arith.muli %ns, %c8 : i64
    %counts = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %n1 = llvm.icmp "eq" %vecs, %null : !llvm.ptr
    %n3 = llvm.icmp "eq" %counts, %null : !llvm.ptr
    %nomem = arith.ori %n1, %n3 : i1
    %r = scf.if %nomem -> (i64) {
      scf.yield %enomem : i64
    } else {
      work.parallel_for %c0 to %ns grain %c1 {
      ^bb0(%i: i64):
        %vo = arith.muli %i, %per : i64
        %v = llvm.getelementptr %vecs[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %k = func.call @shard_samples(%s, %i, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %cp = llvm.getelementptr %counts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %k, %cp : i64, !llvm.ptr
        work.parallel_yield
      }
      // The first @DICT_SAMPLES candidates in shard order, gathered at
      // the front of the vectors (shard 0's are in place).
      %g:2 = scf.for %i = %c0 to %ns step %c1 iter_args(%n = %c0, %err = %c0) -> (i64, i64) : i64 {
        %cp = llvm.getelementptr %counts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %k = llvm.load %cp : !llvm.ptr -> i64
        %bad = arith.cmpi slt, %k, %c0 : i64
        %kk = arith.select %bad, %c0, %k : i64
        %room = arith.subi %ksm, %n : i64
        %take = arith.minui %kk, %room : i64
        %some = arith.cmpi ne, %take, %c0 : i64
        %moved = arith.cmpi ne, %i, %c0 : i64
        %mv = arith.andi %some, %moved : i1
        scf.if %mv {
          %vo = arith.muli %i, %per : i64
          %src = llvm.getelementptr %vecs[%vo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %do = arith.muli %n, %vsz : i64
          %dst = llvm.getelementptr %vecs[%do] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bytes = arith.muli %take, %vsz : i64
          %m = llvm.call @memmove(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %nk = arith.addi %n, %take : i64
        %none = arith.cmpi eq, %err, %c0 : i64
        %e2 = arith.select %bad, %k, %c0 : i64
        %err2 = arith.select %none, %e2, %err : i64
        scf.yield %nk, %err2 : i64, i64
      }
      %scanok = arith.cmpi eq, %g#1, %c0 : i64
      %r3 = scf.if %scanok -> (i64) {
        %nsmp = arith.addi %g#0, %c0 : i64
        %grain = layout.constant @DICT_DECODE_GRAIN
        work.parallel_for %c0 to %nsmp grain %grain {
        ^bb0(%j: i64):
          %l = func.call @decode_sample(%s, %vecs, %j, %samples) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          %sp = llvm.getelementptr %sizes[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %l, %sp : i64, !llvm.ptr
          work.parallel_yield
        }
        // Pack: sample j moves down to the prefix sum of the kept sizes
        // before it (never above its own slot).
        %fill:2 = scf.for %j = %c0 to %nsmp step %c1 iter_args(%k = %c0, %off = %c0) -> (i64, i64) : i64 {
          %sp = llvm.getelementptr %sizes[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %l = llvm.load %sp : !llvm.ptr -> i64
          %kept = arith.cmpi ne, %l, %c0 : i64
          %res:2 = scf.if %kept -> (i64, i64) {
            %so = arith.muli %j, %ksb : i64
            %src = llvm.getelementptr %samples[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %dst = llvm.getelementptr %samples[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %m = llvm.call @memmove(%dst, %src, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            %kp = llvm.getelementptr %sizes[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %l, %kp : i64, !llvm.ptr
            %k1 = arith.addi %k, %c1 : i64
            %o1 = arith.addi %off, %l : i64
            scf.yield %k1, %o1 : i64, i64
          } else {
            scf.yield %k, %off : i64, i64
          }
          scf.yield %res#0, %res#1 : i64, i64
        }
        scf.yield %fill#0 : i64
      } else {
        scf.yield %g#1 : i64
      }
      scf.yield %r3 : i64
    }
    func.call @free_opt(%vecs) : (!llvm.ptr) -> ()
    func.call @free_opt(%counts) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // Trains a dictionary from store_dict_sample's samples and registers it.
  func.func @store_dict_train(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %enodata = arith.constant -61 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ksm = layout.constant @DICT_SAMPLES
    %ksb = layout.constant @DICT_SAMPLE_BYTES
    %kcap = layout.constant @DICT_CAP
    %km = layout.constant @DICT_MAX
    %cur = func.call @store_dict_current(%s) : (!llvm.ptr) -> i64
    %curbad = arith.cmpi slt, %cur, %c0 : i64
    %full = arith.cmpi uge, %cur, %km : i64
    %r = scf.if %curbad -> (i64) {
      scf.yield %cur : i64
    } else {
      %r1 = scf.if %full -> (i64) {
        scf.yield %enospc : i64
      } else {
        %sb = arith.muli %ksm, %ksb : i64
        %samples = llvm.call @alloc(%sb) : (i64) -> !llvm.ptr
        %sizes = llvm.alloca %ksm x i64 : (i64) -> !llvm.ptr
        %dict = llvm.call @alloc(%kcap) : (i64) -> !llvm.ptr
        %n2 = llvm.icmp "eq" %samples, %null : !llvm.ptr
        %n4 = llvm.icmp "eq" %dict, %null : !llvm.ptr
        %nomem = arith.ori %n2, %n4 : i1
        %r2 = scf.if %nomem -> (i64) {
          scf.yield %enomem : i64
        } else {
          %nk = func.call @store_dict_sample(%s, %samples, %sizes) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %bad = arith.cmpi slt, %nk, %c0 : i64
          %r3 = scf.if %bad -> (i64) {
            scf.yield %nk : i64
          } else {
            %enough = arith.cmpi uge, %nk, %c4 : i64
            %r4 = scf.if %enough -> (i64) {
              %id = arith.addi %cur, %c1 : i64
              %dl = llvm.call @zdict_train(%samples, %sizes, %nk, %dict, %kcap, %id) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
              %dok = arith.cmpi sgt, %dl, %c0 : i64
              %r5 = scf.if %dok -> (i64) {
                %y = func.call @register(%s, %id, %dict, %dl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                scf.yield %y : i64
              } else {
                scf.yield %dl : i64
              }
              scf.yield %r5 : i64
            } else {
              scf.yield %enodata : i64
            }
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        func.call @free_opt(%samples) : (!llvm.ptr) -> ()
        func.call @free_opt(%dict) : (!llvm.ptr) -> ()
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  func.func private @free_opt(%p: !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %h = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %h {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  // Stores dictionary bytes as a pinned extent of shard 0 and registers it
  // under id, then commits shard 0.  id | err.
  func.func private @register(%s: !llvm.ptr, %id: i64, %dict: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %enomem = arith.constant -12 : i64
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %ov = layout.constant @SEAL_OVERHEAD
    %on = llvm.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
    %bsz = arith.addi %len, %ov : i64
    %buf = llvm.call @alloc(%bsz) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %buf, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %ks = layout.constant @EXT_SEALED
      %kp = layout.constant @EXT_PINNED
      %st:2 = scf.if %on -> (i64, i64) {
        %n = llvm.call @st_seal(%s, %dict, %len, %buf) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
        %fl = arith.ori %kp, %ks : i64
        scf.yield %n, %fl : i64, i64
      } else {
        %m = llvm.call @memcpy(%buf, %dict, %len) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        scf.yield %len, %kp : i64, i64
      }
      %sok = arith.cmpi sgt, %st#0, %c0 : i64
      %x = scf.if %sok -> (i64) {
        %c = algo.crc crc32c %z32, %buf, %st#0
        %crc = arith.extui %c : i32 to i64
        %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
        %esz = layout.size @extent
        %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
        %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
        %hi = arith.shli %len, %c32 : i64
        %sizes = arith.ori %st#0, %hi : i64
        %ch = arith.shli %crc, %c32 : i64
        %cw = arith.ori %st#1, %ch : i64
        %khot = layout.constant @PLACE_HOT
        llvm.call @st_lock(%sh0) : (!llvm.ptr) -> ()
        %a = llvm.call @st_append(%sh0, %khot, %buf, %st#0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %aok = arith.cmpi sgt, %a, %c0 : i64
        %y = scf.if %aok -> (i64) {
          layout.store %a, %d, @extent::@lba : i64, !llvm.ptr
          layout.store %sizes, %d, @extent::@sizes : i64, !llvm.ptr
          layout.store %cw, %d, @extent::@codec : i64, !llvm.ptr
          layout.store %c1, %d, @extent::@refs : i64, !llvm.ptr
          layout.store %now, %d, @extent::@birth : i64, !llvm.ptr
          layout.store %c0, %d, @extent::@fp[%c0] : i64, !llvm.ptr
          layout.store %c0, %d, @extent::@fp[%c1] : i64, !llvm.ptr
          layout.store %c0, %d, @extent::@mirror : i64, !llvm.ptr
          %eid = llvm.call @st_ext_add(%sh0, %d) : (!llvm.ptr, !llvm.ptr) -> i64
          %eok = arith.cmpi sgt, %eid, %c0 : i64
          %z = scf.if %eok -> (i64) {
            %kc = layout.constant @DICT_COLL
            %p = llvm.call @coll_put_locked(%sh0, %kc, %id, %eid) : (!llvm.ptr, i64, i64, i64) -> i64
            // Unregistered, the extent would hold its reference forever.
            %pbad = arith.cmpi slt, %p, %c0 : i64
            scf.if %pbad {
              %cm1 = arith.constant -1 : i64
              %u = llvm.call @st_ext_ref(%sh0, %eid, %cm1) : (!llvm.ptr, i64, i64) -> i64
            }
            scf.yield %p : i64
          } else {
            scf.yield %eid : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %a : i64
        }
        llvm.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
        %yok = arith.cmpi sge, %y, %c0 : i64
        %w = scf.if %yok -> (i64) {
          %cm = llvm.call @st_commit(%s, %c0) : (!llvm.ptr, i64) -> i64
          %cok = arith.cmpi eq, %cm, %c0 : i64
          %v = arith.select %cok, %id, %cm : i64
          scf.yield %v : i64
        } else {
          scf.yield %y : i64
        }
        scf.yield %w : i64
      } else {
        scf.yield %st#0 : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Maintenance-task trigger: the first dictionary once @DICT_TRIGGER cold
  // extents were recompressed (and the key is available on an encrypted
  // volume).
  func.func @st_dict_pending(%s: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %kt = layout.constant @DICT_TRIGGER
    %rc = layout.load %s, @store::@recompressed atomic acquire : !llvm.ptr -> i64
    %done = layout.load %s, @store::@dict_tried atomic acquire : !llvm.ptr -> i64
    %due0 = arith.cmpi uge, %rc, %kt : i64
    %fresh = arith.cmpi eq, %done, %c0 : i64
    %due = arith.andi %due0, %fresh : i1
    return %due : i1
  }
  func.func @st_dict_maint(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %due = func.call @st_dict_pending(%s) : (!llvm.ptr) -> i1
    scf.if %due {
      %c1 = arith.constant 1 : i64
      layout.store %c1, %s, @store::@dict_tried atomic release : i64, !llvm.ptr
      %cur = func.call @store_dict_current(%s) : (!llvm.ptr) -> i64
      %none = arith.cmpi eq, %cur, %c0 : i64
      scf.if %none {
        %x = func.call @store_dict_train(%s) : (!llvm.ptr) -> i64
        // Out of memory is transient: a later period tries again.  Other
        // failures (too few samples, a locked volume) keep the trigger
        // spent, as a success does.
        %enomem = arith.constant -12 : i64
        %oom = arith.cmpi eq, %x, %enomem : i64
        scf.if %oom {
          layout.store %c0, %s, @store::@dict_tried atomic release : i64, !llvm.ptr
        }
      }
    }
    return
  }
}
