// Store objects (spec §12.1-12.4, §13.5, §14.1-14.3): byte objects made of
// 64 KiB logical chunks, each an independently compressed extent.
//
// Identity: object id = shard << 56 | seq, seq from the shard's persisted
// monotonic counter (never reused).  Object tree (per shard, CoW B+tree,
// 32-byte values); every entry is a version whose last key word is its
// death epoch, 2^64 - 1 for the live version (store/snapshot.mlir):
//   (oid, 0, death)      head  {size, mtime, kind 0, birth epoch}
//   (oid, c + 1, death)  chunk c {base extent id, delta extent id, logical
//                        length | delta length << 32, birth epoch}
// Snapshot records share the id space (head kind 1 or 2, see
// store/snapshot.mlir); they are read-only and not objects.
// Chunks never written read as zeros; a write past the end extends the
// object.
//
// Write path: obj_write prepares every affected chunk outside the shard
// lock (reads the old chunk, applies the new bytes, compresses with the
// shard's codec choice, store/codec.mlir st_codec_encode, fingerprints;
// several chunks as parallel chunk tasks, prepare_all), then installs all
// chunks under one lock
// hold after checking that none changed meanwhile (optimistic concurrency:
// a conflict re-prepares).  The new extents are appended to the shard's
// log segment.  A replaced version that a snapshot still sees (sv_keep)
// stays as a history entry with its extent references; otherwise its
// extents lose a reference.  A write that finds no free segment runs a
// foreground cleaner pass and retries while that makes progress.
// Durability comes with the next shard commit (store_commit / store_sync).
//
// Deduplication (spec §13.5): a new full chunk whose BLAKE3-128 fingerprint
// matches an indexed extent of the same logical length, and whose decoded
// bytes compare equal (memcmp), shares that extent (refcount + 1) instead
// of storing a copy.  The candidate lookup (st_fp_find) first asks the
// shard's blocked Bloom filter of indexed fingerprints, so a unique chunk
// (the common case) usually skips the index-tree descent.
//
// Small overwrites (spec §14.3): a write of fewer than 512 bytes inside the
// existing bytes of a chunk appends a delta record {u32 offset, u32 length,
// bytes} to the chunk's delta extent (stored raw, copied forward) instead of
// rewriting the compressed chunk; the chain is bounded at 2048 delta bytes,
// beyond which the chunk is rewritten whole.  A delta extent records its
// object in its descriptor (@EXT_DELTA, @extent::@fp[1]); when the cleaner finds it in
// a victim segment it merges the live chunk using it (obj_merge_chunk)
// unless a snapshot still sees the chunk version (merging would only
// duplicate the shared bytes).
//
// Clones share every extent of the source (refcounts + 1); a later write
// to either allocates new chunks only for what it changes.  The source may
// be an object or an object snapshot (the clone starts from that version).
// Range clones (obj_clone_range, the reflink/FICLONERANGE operation) share
// every chunk the range covers whole when source and destination offsets
// agree modulo 64 KiB, and copy only the unaligned head and tail.  Across
// shards the destination gets foreign descriptors: its own extent ids
// naming the same durable bytes (the source shard commits first), which
// add to the segment's live count and enter the destination shard's
// summary of that segment, so either shard frees, relocates or snapshots
// its references independently (the cleaner gives each shard its own copy
// when it relocates them).
//
// Typed columns (classes @ASSET_COL_I64/@ASSET_COL_F64, store/tcol.mlir)
// and tables (@ASSET_COL_I64 with k > 1 columns per row in the kind word,
// store/tcoltab.mlir): every write, append and cut is a whole number of
// values (8 bytes) or rows (8 k bytes), -EINVAL otherwise; a column chunk
// is encoded with the typed codec (tcol_encode, a table chunk
// tcol_tab_encode, codec @CODEC_TCOL, raw when not smaller) instead of the
// cost model.  A column chunk takes a delta record only as its bounded
// mutable tail: an append of under 512 bytes at the end of the last chunk
// that leaves the chunk partial (store/tcoltab.mlir); any other write, an
// append that fills the chunk and a delta merge rewrite and encode it
// whole.  A column chunk shares (deduplicates) only an extent of the same
// codec, and range clones share chunks only between objects of the same
// class (a scan reads a shared extent of another column layout decoded).
//
// Truncation and append are prepared writes with plan flags
// (@OBJW_TRUNC, @OBJW_EXPECT): a truncation rewrites the chunk the cut
// falls in (bytes before the cut) and drops later chunk versions in the
// same lock hold that installs the new head; an append applies only while
// the object still has the size it was prepared for, so concurrent appends
// serialise without a lock across the preparation.
//
// API (errors negative errno, including a tree node that cannot be read
// (store/bptree.mlir); reads and writes may block on I/O; a
// snapshot id passed where an object is expected gives -EINVAL, a write to
// one -EROFS):
//   obj_create(st, shard, data, len) -> id | err
//   obj_write(st, id, off, data, len) -> len | err   (-ENOENT, -EINVAL)
//   obj_read(st, id, off, buf, len) -> bytes read (clamped to the size)
//   obj_size(st, id) -> size | -ENOENT
//   obj_next(st, from, idout) -> 0 (idout = smallest live object id >=
//       from) | -ENOENT (none) | err; ids ascend by shard, then sequence,
//       so from = previous id + 1 walks every object.  O(log N) per call
//       plus O(log N) per skipped snapshot record or deleted object that
//       snapshots retain.
//   obj_delete(st, id) -> 0 | -ENOENT
//   obj_clone(st, id) -> new id (same shard) | err
//   obj_clone_to(st, id, shard) -> new id on shard sharing id's extents | err
//   obj_clone_range(st, src, soff, dst, doff, len) -> 0 | -EINVAL (range
//       past src's end) | err
//   obj_truncate(st, id, size) -> 0 | err   (-ENOENT, -EROFS)
//   obj_append(st, id, data, len) -> new size | err
//   obj_read_view(st, id, off, hint, pp, refp) -> bytes | err   a
//       zero-copy view from off to the end of its chunk (*pp), held by the
//       reference *refp (cache_release); hint @HINTW_NOCACHE: a streaming
//       read that does not fill the chunk cache (spec §14.2 streaming
//       decode); the object's application hints apply as well
//   obj_head_view(st, rec, off, hint, pp, refp) -> bytes | err   the same
//       through a pinned resident head (store/heads.mlir obj_head_pin):
//       size and chunk shift read from the record, no head lookup;
//       -ENOENT once the object is deleted
//   obj_prefetch(st, id, first, n) -> chunks loaded | err   loads chunks
//       [first, first + n) into the chunk cache (store/hint.mlir's
//       background prefetch of hinted objects)
//   obj_snapshot_read(st, snap, off, buf, len) -> bytes read from an
//       object snapshot | -ENOENT | -EINVAL (not an object snapshot)
//   obj_snapshot_size(st, snap) -> size | err
//   snap_read(st, snap, id, off, buf, len) -> bytes of object id as of a
//       snapshot (a shard snapshot of its shard, or an object snapshot of
//       id) | -ENOENT (no snapshot, or id absent then) | -EINVAL
//   obj_merge_chunk(st, id, chunk) -> 0 | err   rewrite a chunk without deltas
//   obj_col_chunks(st, id, head, arrp) -> chunks | err   a typed column's
//       live head and chunk records (store/tcol.mlir scans)
//   obj_create_table(st, shard, k, data, len) -> id | err   a typed table of
//       k = 2..16 i64 columns holding len bytes of rows
//   obj_chunk_load(st, shard, pc, buf) -> 0 | err   one such chunk record
//       decoded with its delta records (a column's appended tail)
// Transaction building blocks (store/txn.mlir; "locked" = shard lock held):
//   objw_prepare(st, id, off, data, len, create, nodelta, out) -> 0 | err
//   objw_readahead(plan)                    reads the nodes objw_check and
//                                           objw_apply will touch with the
//                                           shard lock dropped (not locked)
//   objw_check(plan) -> 0 | -EAGAIN | err   validate + append data (locked)
//   objw_unappend(plan)                     undo objw_check's appends (locked)
//   objw_apply(plan) -> 0 | err             install (locked, after check)
//   objw_free(plan)
//   obj_delete_locked(sh, id) -> 0 | -ENOENT | -EINVAL
//   obj_exists_locked(sh, id) -> 0 | -ENOENT | -EINVAL
// Complexity: a write of n bytes touches ceil(n / 64 KiB) + 1 chunks, each
// O(64 KiB) codec work plus O(log N) tree updates; reads at a snapshot
// cost the same as live reads.  Truncation: one chunk of codec work plus
// O(c log N) for the c dropped chunks.  A range clone of n bytes: O(n /
// 64 KiB log N) tree updates for the shared chunks plus the copy of at most
// two partial chunks (O(n) when the offsets are not congruent).
module {
  llvm.func @ext_composite(!llvm.ptr) -> i1
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.func @ext_inline_set(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_put(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @bpt_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @bpt_first_ge(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sv_get(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @st_pager_init(!llvm.ptr)
  llvm.func @st_pager_begin(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @st_pager_end(!llvm.ptr)
  llvm.func @st_pager_missed(!llvm.ptr) -> i1
  llvm.func @st_pager_fill(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_pager_free(!llvm.ptr)
  llvm.func @st_paged(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_shard_ver(!llvm.ptr) -> i64
  llvm.func @sv_keep(!llvm.ptr, i64, i64) -> i1
  llvm.func @sv_epoch(!llvm.ptr) -> i64
  llvm.func @snap_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @snap_epoch_for(!llvm.ptr, i64, i64) -> i64
  llvm.func @extent_load_ref(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @st_hint_word(!llvm.ptr, i64) -> i64
  llvm.func @st_prefetch(!llvm.ptr, i64, i64, i64)
  llvm.func @cache_ref_alloc(i64) -> !llvm.ptr
  llvm.func @st_lag_note(!llvm.ptr, i64, i1, i64, i64)
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @cache_put_ref(i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_failed(!llvm.ptr) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @st_rd_enter(!llvm.ptr) -> i64
  llvm.func @st_rd_exit(!llvm.ptr, i64)
  llvm.func @st_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_free(!llvm.ptr, i64, i64)
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_ext_add(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_ext_ref(!llvm.ptr, i64, i64) -> i64
  llvm.func @st_fp_find(!llvm.ptr, i64) -> i64
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @st_codec_encode(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @tcol_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @tcol_tab_encode(!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @tcol_stats_of(!llvm.ptr) -> !llvm.ptr
  llvm.func @tcol_bump(!llvm.ptr, i64)
  llvm.func @sched_current() -> !llvm.ptr
  llvm.func @st_fp(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @extent_load(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @extent_read(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @extent_load_nocache(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @cleaner_pass(!llvm.ptr) -> i64
  llvm.func @st_acct_add(!llvm.ptr, i64, i64, i64)
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @st_crypt_on(!llvm.ptr) -> i1
  llvm.func @st_seal(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_mirror_on(!llvm.ptr) -> i1
  llvm.func @sidx_put_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sidx_del_locked(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_seg_of(i64) -> i64
  llvm.func @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_seg_base(i64) -> i64
  llvm.func @st_origin_drop_locked(!llvm.ptr, i64) -> i64
  llvm.func @st_asset_drop_locked(!llvm.ptr, i64) -> i64
  llvm.func @st_head_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_head_put(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_head_del(!llvm.ptr, i64) -> i64
  llvm.func @st_set_failed(!llvm.ptr, i64)
  llvm.func @obj_head_pin(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @obj_head_unpin(!llvm.ptr, !llvm.ptr)
  llvm.func @obj_head_size(!llvm.ptr) -> i64
  llvm.func @st_head_note(!llvm.ptr, i64, i64, !llvm.ptr) -> i1
  llvm.func @st_reserve_direct(!llvm.ptr, i64) -> i64
  llvm.func @cache_get(i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_cache_key(!llvm.ptr, i64, i64) -> i64
  llvm.func @extent_unpack(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @st_read(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @st_img_ptr(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @st_dev_io(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64

  // ---- helpers ----------------------------------------------------------------
  func.func private @free_opt(%p: !llvm.ptr) {
    %z = llvm.mlir.zero : !llvm.ptr
    %n = llvm.icmp "eq" %p, %z : !llvm.ptr
    scf.if %n {
    } else {
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    return
  }
  func.func private @crc(%p: !llvm.ptr, %n: i64) -> i64 {
    %z = arith.constant 0 : i32
    %c = algo.crc crc32c %z, %p, %n
    %r = arith.extui %c : i32 to i64
    return %r : i64
  }
  // The shard of an object id, or null when the shard does not exist.
  func.func private @shard_of(%s: !llvm.ptr, %oid: i64) -> !llvm.ptr {
    %c56 = arith.constant 56 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %shard = arith.shrui %oid, %c56 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (!llvm.ptr) {
      %p = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      scf.yield %p : !llvm.ptr
    } else {
      scf.yield %z : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func private @otree(%sh: !llvm.ptr) -> !llvm.ptr {
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    return %t : !llvm.ptr
  }
  // Applies delta records {@delta_hdr, bytes} to a chunk image.
  func.func private @apply_delta(%cb: !llvm.ptr, %d: !llvm.ptr, %dlen: i64) {
    %c0 = arith.constant 0 : i64
    %c8 = layout.size @delta_hdr
    %end = scf.while (%i = %c0) : (i64) -> i64 {
      %i8 = arith.addi %i, %c8 : i64
      %more = arith.cmpi ule, %i8, %dlen : i64
      scf.condition(%more) %i : i64
    } do {
    ^bb0(%j: i64):
      %h = llvm.getelementptr %d[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %o32 = layout.load %h, @delta_hdr::@off : !llvm.ptr -> i32
      %o = arith.extui %o32 : i32 to i64
      %n32 = layout.load %h, @delta_hdr::@len : !llvm.ptr -> i32
      %n = arith.extui %n32 : i32 to i64
      %j8 = arith.addi %j, %c8 : i64
      %dst = llvm.getelementptr %cb[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %src = llvm.getelementptr %d[%j8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %nx = arith.addi %j8, %n : i64
      scf.yield %nx : i64
    }
    return
  }
  // Chunk value lens: logical length (bits 0-31) | delta length << 32
  // (bits 32-47) | delta chain depth << 48.
  func.func private @v_llen(%v: !llvm.ptr) -> i64 {
    %m32 = arith.constant 4294967295 : i64
    %w = layout.load %v, @chunk_val::@lens : !llvm.ptr -> i64
    %r = arith.andi %w, %m32 : i64
    return %r : i64
  }
  func.func private @v_dlen(%v: !llvm.ptr) -> i64 {
    %c32 = arith.constant 32 : i64
    %m16 = arith.constant 65535 : i64
    %w = layout.load %v, @chunk_val::@lens : !llvm.ptr -> i64
    %d = arith.shrui %w, %c32 : i64
    %r = arith.andi %d, %m16 : i64
    return %r : i64
  }
  // Delta chain depth: records in the chunk's delta extent (bits 48-63).
  func.func private @v_ddepth(%v: !llvm.ptr) -> i64 {
    %c48 = arith.constant 48 : i64
    %w = layout.load %v, @chunk_val::@lens : !llvm.ptr -> i64
    %r = arith.shrui %w, %c48 : i64
    return %r : i64
  }
  // Bumps shard statistic k.
  func.func private @stat_inc(%sh: !llvm.ptr, %k: i64) {
    %c1 = arith.constant 1 : i64
    %a = layout.addr %sh, @shard::@stats[%k] : !llvm.ptr
    %o = llvm.atomicrmw add %a, %c1 monotonic : !llvm.ptr, i64
    return
  }
  // Decodes a chunk (base extent plus its delta records) into cb (csz
  // bytes, the object's chunk size; zero beyond the logical length) from its
  // @pc chunk record.  put false: a streaming load that does not fill the
  // chunk cache.
  func.func private @load_chunk(%s: !llvm.ptr, %shard: i64, %pc: !llvm.ptr, %cb: !llvm.ptr, %put: i1, %csz: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %z8 = arith.constant 0 : i8
    %enomem = arith.constant -12 : i64
    %m = llvm.call @memset(%cb, %z8, %csz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %pv = layout.addr %pc, @pc::@val : !llvm.ptr
    %base = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %pv, @chunk_val::@delta : !llvm.ptr -> i64
    %dlen = func.call @v_dlen(%pv) : (!llvm.ptr) -> i64
    %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
    %l = scf.if %put -> (i64) {
      %x = llvm.call @extent_load(%s, %shard, %base, %bd, %cb) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @extent_load_nocache(%s, %shard, %base, %bd, %cb) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %ok = arith.cmpi sge, %l, %c0 : i64
    %hasd = arith.cmpi ne, %delta, %c0 : i64
    %go = arith.andi %ok, %hasd : i1
    %r = scf.if %go -> (i64) {
      %dt = llvm.call @alloc(%dlen) : (i64) -> !llvm.ptr
      %zp = llvm.mlir.zero : !llvm.ptr
      %nod = llvm.icmp "eq" %dt, %zp : !llvm.ptr
      %r2 = scf.if %nod -> (i64) {
        scf.yield %enomem : i64
      } else {
        %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
        %dl = llvm.call @extent_load(%s, %shard, %delta, %dd, %dt) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %dok = arith.cmpi sge, %dl, %c0 : i64
        scf.if %dok {
          func.call @apply_delta(%cb, %dt, %dlen) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        llvm.call @free(%dt) : (!llvm.ptr) -> ()
        %rr = arith.select %dok, %c0, %dl : i64
        scf.yield %rr : i64
      }
      scf.yield %r2 : i64
    } else {
      %rr = arith.select %ok, %c0, %l : i64
      scf.yield %rr : i64
    }
    return %r : i64
  }
  // Copies the descriptors of a chunk value's extents into the chunk
  // record (shard lock held).  0 | -errno (an extent-tree node unreadable).
  func.func private @get_descs(%sh: !llvm.ptr, %pc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %pv = layout.addr %pc, @pc::@val : !llvm.ptr
    %base = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %pv, @chunk_val::@delta : !llvm.ptr -> i64
    %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
    %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
    %hb = arith.cmpi ne, %base, %c0 : i64
    %gb = scf.if %hb -> (i64) {
      %g = llvm.call @st_ext_get(%sh, %base, %bd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %c0 : i64
    }
    %hd = arith.cmpi ne, %delta, %c0 : i64
    %gd = scf.if %hd -> (i64) {
      %g = llvm.call @st_ext_get(%sh, %delta, %dd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %c0 : i64
    }
    %e = arith.minsi %gb, %gd : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = arith.select %bad, %e, %c0 : i64
    return %r : i64
  }

  // ---- prepared writes ------------------------------------------------------
  // Plan: @objw_plan; chunk records: @pc array.
  func.func private @pc_at(%plan: !llvm.ptr, %i: i64) -> !llvm.ptr {
    %arr = layout.load %plan, @objw_plan::@chunks : !llvm.ptr -> !llvm.ptr
    %pcsz = layout.size @pc
    %o = arith.muli %i, %pcsz : i64
    %p = llvm.getelementptr %arr[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %p : !llvm.ptr
  }
  func.func @objw_free(%plan: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    %arr = layout.load %plan, @objw_plan::@chunks : !llvm.ptr -> !llvm.ptr
    %zp = llvm.mlir.zero : !llvm.ptr
    %has = llvm.icmp "eq" %arr, %zp : !llvm.ptr
    scf.if %has {
    } else {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %b = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
        func.call @free_opt(%b) : (!llvm.ptr) -> ()
      }
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%plan) : (!llvm.ptr) -> ()
    return
  }
  // Builds the new content of one chunk (outside the shard lock).  A
  // truncation (@OBJW_TRUNC) leaves a chunk that does not exist or already
  // ends at or before the cut untouched (kind 0); otherwise it rewrites the
  // chunk's bytes before the cut whole (never as a delta).
  func.func private @prepare_chunk(%plan: !llvm.ptr, %pc: !llvm.ptr, %buf: !llvm.ptr, %nodelta: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %ktr = layout.constant @OBJW_TRUNC
    %fl = layout.load %plan, @objw_plan::@flags : !llvm.ptr -> i64
    %tb = arith.andi %fl, %ktr : i64
    %trunc = arith.cmpi ne, %tb, %c0 : i64
    %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
    %hadv = arith.cmpi ne, %had, %c0 : i64
    %pcv = layout.addr %pc, @pc::@val : !llvm.ptr
    %oldl = func.call @v_llen(%pcv) : (!llvm.ptr) -> i64
    %off = layout.load %plan, @objw_plan::@off : !llvm.ptr -> i64
    %c = layout.load %pc, @pc::@chunk : !llvm.ptr -> i64
    %csh = layout.load %plan, @objw_plan::@cshift : !llvm.ptr -> i64
    %cbase = arith.shli %c, %csh : i64
    %cut = arith.subi %off, %cbase : i64
    %short = arith.cmpi ule, %oldl, %cut : i64
    %t = arith.constant true
    %nohad = arith.xori %hadv, %t : i1
    %untouched = arith.ori %nohad, %short : i1
    %noop = arith.andi %trunc, %untouched : i1
    %r = scf.if %noop -> (i64) {
      layout.store %c0, %pc, @pc::@kind : i64, !llvm.ptr
      layout.store %c0, %pc, @pc::@wlen : i64, !llvm.ptr
      scf.yield %c0 : i64
    } else {
      %nd = arith.ori %nodelta, %trunc : i1
      %x = func.call @prepare_chunk_full(%plan, %pc, %buf, %nd, %trunc) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1, i1) -> i64
      // An encrypted volume seals every new extent (store/crypt.mlir).
      %s = layout.load %plan, @objw_plan::@st : !llvm.ptr -> !llvm.ptr
      %xok = arith.cmpi eq, %x, %c0 : i64
      %on = llvm.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
      %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
      %c1k = arith.constant 1 : i64
      %c2k = arith.constant 2 : i64
      %k1 = arith.cmpi eq, %kind, %c1k : i64
      %k2 = arith.cmpi eq, %kind, %c2k : i64
      %writes = arith.ori %k1, %k2 : i1
      %g0 = arith.andi %xok, %on : i1
      %go = arith.andi %g0, %writes : i1
      %y = scf.if %go -> (i64) {
        %z = func.call @seal_pc(%s, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %z : i64
      } else {
        scf.yield %x : i64
      }
      scf.yield %y : i64
    }
    return %r : i64
  }
  // Replaces the chunk record's stored bytes by their sealed form.
  func.func private @seal_pc(%s: !llvm.ptr, %pc: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %ov = layout.constant @SEAL_OVERHEAD
    %b = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
    %sl = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
    %n0 = arith.addi %sl, %ov : i64
    // Whole 4 KiB blocks: a direct write (objw_direct) writes them.
    %c4095s = arith.constant 4095 : i64
    %cm4096s = arith.constant -4096 : i64
    %n0u = arith.addi %n0, %c4095s : i64
    %n0a = arith.andi %n0u, %cm4096s : i64
    %nb = llvm.call @alloc(%n0a) : (i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %nb, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %n = llvm.call @st_seal(%s, %b, %sl, %nb) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %bad = arith.cmpi slt, %n, %c0 : i64
      %x = scf.if %bad -> (i64) {
        llvm.call @free(%nb) : (!llvm.ptr) -> ()
        scf.yield %n : i64
      } else {
        llvm.call @free(%b) : (!llvm.ptr) -> ()
        layout.store %nb, %pc, @pc::@buf : !llvm.ptr, !llvm.ptr
        layout.store %n, %pc, @pc::@slen : i64, !llvm.ptr
        %cd = layout.load %pc, @pc::@codec : !llvm.ptr -> i64
        %ks = layout.constant @EXT_SEALED
        %cd2 = arith.ori %cd, %ks : i64
        layout.store %cd2, %pc, @pc::@codec : i64, !llvm.ptr
        %cr = func.call @crc(%nb, %n) : (!llvm.ptr, i64) -> i64
        layout.store %cr, %pc, @pc::@crc : i64, !llvm.ptr
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func private @prepare_chunk_full(%plan: !llvm.ptr, %pc: !llvm.ptr, %buf: !llvm.ptr, %nodelta0: i1, %trunc: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    // A typed column or table (store/tcol.mlir, store/tcoltab.mlir) takes
    // a delta record only for an append at the end of its last chunk that
    // leaves the chunk partial (the bounded mutable tail of an immutable
    // typed group); any other write rewrites and encodes the chunk whole.
    %ctype = layout.load %plan, @objw_plan::@ctype : !llvm.ptr -> i64
    %col = arith.cmpi ne, %ctype, %c0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c512 = arith.constant 512 : i64
    %c2048 = arith.constant 2048 : i64
    %enomem = arith.constant -12 : i64
    %csh = layout.load %plan, @objw_plan::@cshift : !llvm.ptr -> i64
    %csz = arith.shli %c1, %csh : i64
    %s = layout.load %plan, @objw_plan::@st : !llvm.ptr -> !llvm.ptr
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %off = layout.load %plan, @objw_plan::@off : !llvm.ptr -> i64
    %len = layout.load %plan, @objw_plan::@len : !llvm.ptr -> i64
    %shard = layout.load %plan, @objw_plan::@shard_idx : !llvm.ptr -> i64
    %c = layout.load %pc, @pc::@chunk : !llvm.ptr -> i64
    %cbase = arith.shli %c, %csh : i64
    %end = arith.addi %off, %len : i64
    %lo0 = arith.maxui %off, %cbase : i64
    %cend = arith.addi %cbase, %csz : i64
    %hi0 = arith.minui %end, %cend : i64
    %lo = arith.subi %lo0, %cbase : i64
    %hi = arith.subi %hi0, %cbase : i64
    %n = arith.subi %hi, %lo : i64
    %srcoff = arith.subi %lo0, %off : i64
    %src = llvm.getelementptr %buf[%srcoff] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %n, %pc, @pc::@wlen : i64, !llvm.ptr
    %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
    %hadv = arith.cmpi ne, %had, %c0 : i64
    %pcv = layout.addr %pc, @pc::@val : !llvm.ptr
    %oldl0 = func.call @v_llen(%pcv) : (!llvm.ptr) -> i64
    %oldl = arith.select %hadv, %oldl0, %c0 : i64
    %pfl = layout.load %plan, @objw_plan::@flags : !llvm.ptr -> i64
    %kexp = layout.constant @OBJW_EXPECT
    %pfe = arith.andi %pfl, %kexp : i64
    %isapp = arith.cmpi ne, %pfe, %c0 : i64
    %atend = arith.cmpi eq, %lo, %oldl : i64
    %stays = arith.cmpi ult, %hi, %csz : i64
    %ca0 = arith.andi %col, %isapp : i1
    %ca1 = arith.andi %atend, %stays : i1
    %colapp = arith.andi %ca0, %ca1 : i1
    %tcx = arith.constant true
    %notapp = arith.xori %colapp, %tcx : i1
    %colrw = arith.andi %col, %notapp : i1
    %nodelta = arith.ori %nodelta0, %colrw : i1
    %dlen0 = func.call @v_dlen(%pcv) : (!llvm.ptr) -> i64
    %dlen = arith.select %hadv, %dlen0, %c0 : i64
    %small = arith.cmpi ult, %n, %c512 : i64
    %inside0 = arith.cmpi ule, %hi, %oldl : i64
    %inside = arith.ori %inside0, %colapp : i1
    %nd0 = arith.addi %dlen, %c8 : i64
    %nd = arith.addi %nd0, %n : i64
    %bounded0 = arith.cmpi ule, %nd, %c2048 : i64
    // An inline chunk is rewritten whole: it costs no device write.
    %imax0 = layout.constant @INLINE_MAX
    %bigold = arith.cmpi ugt, %oldl, %imax0 : i64
    %bounded = arith.andi %bounded0, %bigold : i1
    %t = arith.constant true
    %maydelta = arith.xori %nodelta, %t : i1
    %u1 = arith.andi %hadv, %maydelta : i1
    %u2 = arith.andi %small, %inside : i1
    %u3 = arith.andi %u1, %u2 : i1
    %ucand = arith.andi %u3, %bounded : i1
    // Overwrite representation by expected rewrite/read frequency (spec
    // §14.3): the object's decayed read and write counts (store/heads.mlir
    // st_head_note).  A read-hot object (reads >= 4 (writes + 1)) never
    // takes a delta, since every read would apply it; a chain is also
    // limited to @DELTA_DEPTH_MAX records besides its 2048 bytes.  A
    // write-hot object (writes >= 4 (reads + 1)) whose chunk is rewritten
    // whole stores it raw, without a compression attempt: the bytes will be
    // replaced again soon, and the cleaner recompresses what stays cold.
    %rf = layout.load %plan, @objw_plan::@rfreq : !llvm.ptr -> i64
    %wf = layout.load %plan, @objw_plan::@wfreq : !llvm.ptr -> i64
    %c4f = arith.constant 4 : i64
    %wf1 = arith.addi %wf, %c1 : i64
    %rf1 = arith.addi %rf, %c1 : i64
    %wf4 = arith.muli %wf1, %c4f : i64
    %rf4 = arith.muli %rf1, %c4f : i64
    %readhot = arith.cmpi uge, %rf, %wf4 : i64
    %writehot = arith.cmpi uge, %wf, %rf4 : i64
    %depth0 = func.call @v_ddepth(%pcv) : (!llvm.ptr) -> i64
    %depth = arith.select %hadv, %depth0, %c0 : i64
    %dmax = layout.constant @DELTA_DEPTH_MAX
    %deep = arith.cmpi uge, %depth, %dmax : i64
    %notrh = arith.xori %readhot, %t : i1
    %notdeep = arith.xori %deep, %t : i1
    %pol = arith.andi %notrh, %notdeep : i1
    %usedelta = arith.andi %ucand, %pol : i1
    %refused = arith.xori %pol, %t : i1
    %counted = arith.andi %ucand, %refused : i1
    scf.if %counted {
      %kdd = layout.constant @SHST_DELTA_DEPTH
      %kdr = layout.constant @SHST_DELTA_READHOT
      %ks = arith.select %deep, %kdd, %kdr : i64
      func.call @stat_inc(%sh, %ks) : (!llvm.ptr, i64) -> ()
    }
    %rawrw0 = arith.andi %writehot, %hadv : i1
    %tcolx = arith.constant true
    %notcol = arith.xori %col, %tcolx : i1
    %rawrw = arith.andi %rawrw0, %notcol : i1
    layout.store %depth, %pc, @pc::@ddepth : i64, !llvm.ptr
    %r = scf.if %usedelta -> (i64) {
      %db = llvm.call @alloc(%nd) : (i64) -> !llvm.ptr
      %nodb_z = llvm.mlir.zero : !llvm.ptr
      %nodb = llvm.icmp "eq" %db, %nodb_z : !llvm.ptr
      %r2 = scf.if %nodb -> (i64) {
        scf.yield %enomem : i64
      } else {
        layout.store %db, %pc, @pc::@buf : !llvm.ptr, !llvm.ptr
        %delta_v = layout.addr %pc, @pc::@val : !llvm.ptr
        %delta = layout.load %delta_v, @chunk_val::@delta : !llvm.ptr -> i64
        %hasd = arith.cmpi ne, %delta, %c0 : i64
        %lr = scf.if %hasd -> (i64) {
          %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
          %l = llvm.call @extent_load(%s, %shard, %delta, %dd, %db) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          %lok = arith.cmpi sge, %l, %c0 : i64
          %lr2 = arith.select %lok, %c0, %l : i64
          scf.yield %lr2 : i64
        } else {
          scf.yield %c0 : i64
        }
        %lok2 = arith.cmpi eq, %lr, %c0 : i64
        scf.if %lok2 {
          %dh = llvm.getelementptr %db[%dlen] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %lo32 = arith.trunci %lo : i64 to i32
          layout.store %lo32, %dh, @delta_hdr::@off : i32, !llvm.ptr
          %n32 = arith.trunci %n : i64 to i32
          layout.store %n32, %dh, @delta_hdr::@len : i32, !llvm.ptr
          %dst = llvm.getelementptr %db[%nd0] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          layout.store %c2, %pc, @pc::@kind : i64, !llvm.ptr
          layout.store %nd, %pc, @pc::@slen : i64, !llvm.ptr
          layout.store %c0, %pc, @pc::@codec : i64, !llvm.ptr
          %cr = func.call @crc(%db, %nd) : (!llvm.ptr, i64) -> i64
          layout.store %cr, %pc, @pc::@crc : i64, !llvm.ptr
          // An appended column tail extends the chunk.
          %newl = arith.maxui %oldl, %hi : i64
          layout.store %newl, %pc, @pc::@llen : i64, !llvm.ptr
          layout.store %c0, %pc, @pc::@fp0 : i64, !llvm.ptr
          layout.store %c0, %pc, @pc::@fp1 : i64, !llvm.ptr
          layout.store %nd, %pc, @pc::@dlen : i64, !llvm.ptr
          scf.if %colapp {
            %cs = llvm.call @tcol_stats_of(%s) : (!llvm.ptr) -> !llvm.ptr
            %nocs = llvm.icmp "eq" %cs, %nodb_z : !llvm.ptr
            scf.if %nocs {
            } else {
              %c4t = arith.constant 4 : i64
              llvm.call @tcol_bump(%cs, %c4t) : (!llvm.ptr, i64) -> ()
            }
          }
        }
        scf.yield %lr : i64
      }
      scf.yield %r2 : i64
    } else {
      %cb = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
      %out = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
      %b1_z = llvm.mlir.zero : !llvm.ptr
      %b1 = llvm.icmp "eq" %cb, %b1_z : !llvm.ptr
      %b2_z = llvm.mlir.zero : !llvm.ptr
      %b2 = llvm.icmp "eq" %out, %b2_z : !llvm.ptr
      %bad = arith.ori %b1, %b2 : i1
      %r2 = scf.if %bad -> (i64) {
        func.call @free_opt(%cb) : (!llvm.ptr) -> ()
        func.call @free_opt(%out) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %lr = scf.if %hadv -> (i64) {
          %tp = arith.constant true
          %l = func.call @load_chunk(%s, %shard, %pc, %cb, %tp, %csz) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1, i64) -> i64
          scf.yield %l : i64
        } else {
          %z8 = arith.constant 0 : i8
          %m = llvm.call @memset(%cb, %z8, %csz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
          scf.yield %c0 : i64
        }
        %lok = arith.cmpi eq, %lr, %c0 : i64
        %r3 = scf.if %lok -> (i64) {
          %dst = llvm.getelementptr %cb[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %m = llvm.call @memcpy(%dst, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          %nlx = arith.maxui %oldl, %hi : i64
          %nl = arith.select %trunc, %hi, %nlx : i64
          // Tiny chunks become inline extents (no device bytes); never on
          // an encrypted volume, whose descriptors are plaintext metadata.
          %imax = layout.constant @INLINE_MAX
          %tinyl = arith.cmpi ule, %nl, %imax : i64
          %cron = llvm.call @st_crypt_on(%s) : (!llvm.ptr) -> i1
          %tru = arith.constant true
          %ncr = arith.xori %cron, %tru : i1
          %tiny = arith.andi %tinyl, %ncr : i1
          %gres2 = scf.if %tiny -> (i64) {
            llvm.call @free(%out) : (!llvm.ptr) -> ()
            %ib = llvm.call @alloc(%imax) : (i64) -> !llvm.ptr
            %ibz = llvm.mlir.zero : !llvm.ptr
            %noib = llvm.icmp "eq" %ib, %ibz : !llvm.ptr
            %ir = scf.if %noib -> (i64) {
              scf.yield %enomem : i64
            } else {
              %mi = llvm.call @memcpy(%ib, %cb, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %c4k = arith.constant 4 : i64
              layout.store %c4k, %pc, @pc::@kind : i64, !llvm.ptr
              layout.store %ib, %pc, @pc::@buf : !llvm.ptr, !llvm.ptr
              layout.store %nl, %pc, @pc::@slen : i64, !llvm.ptr
              %kin = layout.constant @EXT_INLINE
              layout.store %kin, %pc, @pc::@codec : i64, !llvm.ptr
              %icr = func.call @crc(%ib, %nl) : (!llvm.ptr, i64) -> i64
              layout.store %icr, %pc, @pc::@crc : i64, !llvm.ptr
              layout.store %nl, %pc, @pc::@llen : i64, !llvm.ptr
              layout.store %c0, %pc, @pc::@dlen : i64, !llvm.ptr
              layout.store %c0, %pc, @pc::@fp0 : i64, !llvm.ptr
              layout.store %c0, %pc, @pc::@fp1 : i64, !llvm.ptr
              scf.yield %c0 : i64
            }
            scf.yield %ir : i64
          } else {
          %f = arith.constant false
          %codecp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          %encl = scf.if %rawrw -> (i64) {
            %mr = llvm.call @memcpy(%out, %cb, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.store %c0, %codecp : i64, !llvm.ptr
            %krw = layout.constant @SHST_RAW_REWRITE
            func.call @stat_inc(%sh, %krw) : (!llvm.ptr, i64) -> ()
            scf.yield %nl : i64
          } else {
            // A column or table chunk takes the typed codec (raw when that
            // is not smaller), any other chunk the cost model's choice.
            %x = scf.if %col -> (i64) {
              %c255t = arith.constant 255 : i64
              %cty = arith.andi %ctype, %c255t : i64
              %ktab = layout.constant @TCOL_TAB
              %istab = arith.cmpi eq, %cty, %ktab : i64
              %y = scf.if %istab -> (i64) {
                %e2 = llvm.call @tcol_tab_encode(%s, %cb, %nl, %ctype, %c, %out, %nl) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
                scf.yield %e2 : i64
              } else {
                %e2 = llvm.call @tcol_encode(%cb, %nl, %ctype, %out, %nl) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
                scf.yield %e2 : i64
              }
              %kept = arith.cmpi sgt, %y, %c0 : i64
              %z = scf.if %kept -> (i64) {
                %kt = layout.constant @CODEC_TCOL
                llvm.store %kt, %codecp : i64, !llvm.ptr
                scf.yield %y : i64
              } else {
                %mr = llvm.call @memcpy(%out, %cb, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                llvm.store %c0, %codecp : i64, !llvm.ptr
                scf.yield %nl : i64
              }
              scf.yield %z : i64
            } else {
              %y = llvm.call @st_codec_encode(%sh, %cb, %nl, %out, %codecp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
              scf.yield %y : i64
            }
            scf.yield %x : i64
          }
          %encc = llvm.load %codecp : !llvm.ptr -> i64
          %fpp = layout.addr %pc, @pc::@fp0 : !llvm.ptr
          // Keyed while the volume is encrypted (store/crypt.mlir st_fp);
          // a locked volume fails the write here (-EACCES).
          %fpe = llvm.call @st_fp(%s, %cb, %nl, %fpp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
          layout.store %nl, %pc, @pc::@llen : i64, !llvm.ptr
          layout.store %c0, %pc, @pc::@dlen : i64, !llvm.ptr
          // Deduplication candidate: same fingerprint and length, then a
          // byte comparison of the decoded chunks.
          %fp0 = layout.load %pc, @pc::@fp0 : !llvm.ptr -> i64
          %fp1 = layout.load %pc, @pc::@fp1 : !llvm.ptr -> i64
          %cdsz = layout.size @extent
          %cd = llvm.alloca %cdsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
          %dcx = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
          %got, %cand = func.call @dedup_paged(%sh, %fp0, %cd, %dcx) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
          %found = arith.cmpi sgt, %got, %c0 : i64
          %gotbad = arith.cmpi slt, %got, %c0 : i64
          %gres0 = arith.select %gotbad, %got, %c0 : i64
          %fpbad = arith.cmpi slt, %fpe, %c0 : i64
          %gres = arith.select %fpbad, %fpe, %gres0 : i64
          %sl = layout.load %cd, @extent::@sizes : !llvm.ptr -> i64
          %cl = arith.shrui %sl, %c32 : i64
          %cfp1 = layout.load %cd, @extent::@fp[%c1] : !llvm.ptr -> i64
          %samel = arith.cmpi eq, %cl, %nl : i64
          %samefp = arith.cmpi eq, %cfp1, %fp1 : i64
          %s1 = arith.andi %found, %samel : i1
          %maybe0 = arith.andi %s1, %samefp : i1
          // A column chunk shares only an extent of its own codec, so its
          // scans keep the encoded form.
          %ccw = layout.load %cd, @extent::@codec : !llvm.ptr -> i64
          %kcm = layout.constant @EXT_CODEC_MASK
          %ccid = arith.andi %ccw, %kcm : i64
          %encid = arith.andi %encc, %kcm : i64
          %samec = arith.cmpi eq, %ccid, %encid : i64
          %codecok = arith.ori %notcol, %samec : i1
          %maybe = arith.andi %maybe0, %codecok : i1
          %dup = scf.if %maybe -> (i1) {
            %tmp = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
            %nt_z = llvm.mlir.zero : !llvm.ptr
            %nt = llvm.icmp "eq" %tmp, %nt_z : !llvm.ptr
            %eq = scf.if %nt -> (i1) {
              %ff = arith.constant false
              scf.yield %ff : i1
            } else {
              %l = llvm.call @extent_load(%s, %shard, %cand, %cd, %tmp) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
              %lok3 = arith.cmpi eq, %l, %nl : i64
              %e = scf.if %lok3 -> (i1) {
                %mc = llvm.call @memcmp(%tmp, %cb, %nl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
                %z32 = arith.constant 0 : i32
                %same = arith.cmpi eq, %mc, %z32 : i32
                scf.yield %same : i1
              } else {
                %ff = arith.constant false
                scf.yield %ff : i1
              }
              llvm.call @free(%tmp) : (!llvm.ptr) -> ()
              scf.yield %e : i1
            }
            scf.yield %eq : i1
          } else {
            %ff = arith.constant false
            scf.yield %ff : i1
          }
          scf.if %dup {
            layout.store %c3, %pc, @pc::@kind : i64, !llvm.ptr
            layout.store %cand, %pc, @pc::@dup : i64, !llvm.ptr
            llvm.call @free(%out) : (!llvm.ptr) -> ()
          } else {
            layout.store %c1, %pc, @pc::@kind : i64, !llvm.ptr
            layout.store %out, %pc, @pc::@buf : !llvm.ptr, !llvm.ptr
            layout.store %encl, %pc, @pc::@slen : i64, !llvm.ptr
            layout.store %encc, %pc, @pc::@codec : i64, !llvm.ptr
            %cr = func.call @crc(%out, %encl) : (!llvm.ptr, i64) -> i64
            layout.store %cr, %pc, @pc::@crc : i64, !llvm.ptr
          }
          scf.yield %gres : i64
          }
          scf.yield %gres2 : i64
        } else {
          llvm.call @free(%out) : (!llvm.ptr) -> ()
          scf.yield %lr : i64
        }
        llvm.call @free(%cb) : (!llvm.ptr) -> ()
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Prepares every chunk of the plan (spec §29.5): one chunk in the writer
  // task; several as parallel chunk tasks (work.parallel_for with grain
  // ceil(n / @CODEC_PAR), so at most @CODEC_PAR stealable units and, with
  // lazy splitting, no more tasks than idle CPUs claim).  Chunk tasks
  // inherit the writer's job, which is billed for their compression
  // (sched/job.mlir); chunks prepared outside the writer task count in
  // @codec_model::@helped.  Each chunk's status goes to its slot of a
  // status array; the result is the first nonzero status in chunk order,
  // the error the serial loop stopped at (later chunks are prepared too
  // and freed with the plan).
  func.func private @prepare_all(%plan: !llvm.ptr, %buf: !llvm.ptr, %nodelta: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    %several = arith.cmpi ugt, %n, %c1 : i64
    %r = scf.if %several -> (i64) {
      %bytes = arith.muli %n, %c8 : i64
      %errs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %nomem = llvm.icmp "eq" %errs, %z : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
        %writer = llvm.call @sched_current() : () -> !llvm.ptr
        %par = layout.constant @CODEC_PAR
        %pm1 = arith.subi %par, %c1 : i64
        %n1 = arith.addi %n, %pm1 : i64
        %grain = arith.divui %n1, %par : i64
        %nd64 = arith.extui %nodelta : i1 to i64
        work.parallel_for %c0 to %n grain %grain {
        ^bb0(%i: i64):
          %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %nd = arith.trunci %nd64 : i64 to i1
          %e = func.call @prepare_chunk(%plan, %pc, %buf, %nd) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> i64
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %e, %ep : i64, !llvm.ptr
          %me = llvm.call @sched_current() : () -> !llvm.ptr
          %helper = llvm.icmp "ne" %me, %writer : !llvm.ptr
          scf.if %helper {
            %m = layout.addr %sh, @shard::@codec : !llvm.ptr
            %hp = layout.addr %m, @codec_model::@helped : !llvm.ptr
            %o = llvm.atomicrmw add %hp, %c1 monotonic : !llvm.ptr, i64
          }
          work.parallel_yield
        }
        %first = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %e = llvm.load %ep : !llvm.ptr -> i64
          %none = arith.cmpi eq, %err, %c0 : i64
          %e2 = arith.select %none, %e, %err : i64
          scf.yield %e2 : i64
        }
        llvm.call @free(%errs) : (!llvm.ptr) -> ()
        scf.yield %first : i64
      }
      scf.yield %x : i64
    } else {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %x = func.call @prepare_chunk(%plan, %pc, %buf, %nodelta) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> i64
        scf.yield %x : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func @objw_prepare(%s: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64, %create: i1, %nodelta: i1, %outp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @prepare_ex(%s, %oid, %off, %buf, %len, %create, %nodelta, %c0, %c0, %c0, %outp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64, !llvm.ptr) -> i64
    return %r : i64
  }
  // Chunk shift of a head kind word: 16 + bits 16-23 (64 KiB..256 KiB).
  func.func private @kshift(%kind: i64) -> i64 {
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %ks = layout.constant @KIND_CSHIFT_SHIFT
    %x = arith.shrui %kind, %ks : i64
    %y = arith.andi %x, %c255 : i64
    %r = arith.addi %y, %c16 : i64
    return %r : i64
  }
  // Record type of a head kind word (low byte; 0 for an object).
  func.func private @ktype(%kind: i64) -> i64 {
    %c255 = arith.constant 255 : i64
    %r = arith.andi %kind, %c255 : i64
    return %r : i64
  }
  // Typed column type of a head kind word: @TCOL_I64 or @TCOL_F64 for an
  // object of class @ASSET_COL_I64 or @ASSET_COL_F64, @TCOL_TAB | k << 8
  // for a table of k columns (store/tcoltab.mlir), else 0.
  func.func private @col_type(%kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c15 = arith.constant 15 : i64
    %c255 = arith.constant 255 : i64
    %ty = func.call @ktype(%kind) : (i64) -> i64
    %isobj = arith.cmpi eq, %ty, %c0 : i64
    %kcs = layout.constant @KIND_CLASS_SHIFT
    %cl0 = arith.shrui %kind, %kcs : i64
    %cl = arith.andi %cl0, %c255 : i64
    %ki = layout.constant @ASSET_COL_I64
    %kf = layout.constant @ASSET_COL_F64
    %isi = arith.cmpi eq, %cl, %ki : i64
    %isf = arith.cmpi eq, %cl, %kf : i64
    %ti = layout.constant @TCOL_I64
    %tf = layout.constant @TCOL_F64
    %kks = layout.constant @KIND_COLS_SHIFT
    %k0 = arith.shrui %kind, %kks : i64
    %km1 = arith.andi %k0, %c15 : i64
    %k = arith.addi %km1, %c1 : i64
    %multi = arith.cmpi ugt, %k, %c1 : i64
    %ktab = layout.constant @TCOL_TAB
    %k8 = arith.shli %k, %c8 : i64
    %tt = arith.ori %ktab, %k8 : i64
    %tsel = arith.select %multi, %tt, %ti : i64
    %t0 = arith.select %isi, %tsel, %c0 : i64
    %t1 = arith.select %isf, %tf, %t0 : i64
    %r = arith.select %isobj, %t1, %c0 : i64
    return %r : i64
  }
  // Chunk shift of object oid for a write: from `kind` when creating it,
  // else from its live head (the chunk size is fixed at creation); 16 when
  // there is no object head (the locked check reports it).
  func.func private @write_shift(%sh: !llvm.ptr, %oid: i64, %create: i1, %kind: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %r = scf.if %create -> (i64) {
      %x = func.call @kshift(%kind) : (i64) -> i64
      scf.yield %x : i64
    } else {
      %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %g = func.call @head_paged(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %g, %c1 : i64
      %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %ks = func.call @kshift(%k) : (i64) -> i64
      %x = arith.select %found, %ks, %c16 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // objw_prepare with plan flags (@OBJW_TRUNC: len is 0 and the plan holds
  // only the chunk the cut at off falls inside, if any; @OBJW_EXPECT: the
  // head size must still be `expect` at objw_check) and, for a creation,
  // the new head's kind word (asset class and chunk shift, obj_create_kind).
  func.func private @prepare_ex(%s: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64, %create: i1, %nodelta: i1, %flags: i64, %expect: i64, %kind: i64, %outp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %pcsz = layout.size @pc
    %plsz = layout.size @objw_plan
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosh_z = llvm.mlir.zero : !llvm.ptr
    %nosh = llvm.icmp "eq" %sh, %nosh_z : !llvm.ptr
    %end = arith.addi %off, %len : i64
    %wrap = arith.cmpi ult, %end, %off : i64
    %bad = arith.ori %nosh, %wrap : i1
    %r = scf.if %bad -> (i64) {
      scf.yield %einval : i64
    } else {
      %csh = func.call @write_shift(%sh, %oid, %create, %kind) : (!llvm.ptr, i64, i1, i64) -> i64
      %first = arith.shrui %off, %csh : i64
      %nz = arith.cmpi ne, %len, %c0 : i64
      %endm1 = arith.subi %end, %c1 : i64
      %last = arith.shrui %endm1, %csh : i64
      %span = arith.subi %last, %first : i64
      %span1 = arith.addi %span, %c1 : i64
      %nchw = arith.select %nz, %span1, %c0 : i64
      // A truncation's only chunk is the one the cut falls inside.
      %ktr = layout.constant @OBJW_TRUNC
      %trb = arith.andi %flags, %ktr : i64
      %istr = arith.cmpi ne, %trb, %c0 : i64
      %csz = arith.shli %c1, %csh : i64
      %cmask = arith.subi %csz, %c1 : i64
      %offlo = arith.andi %off, %cmask : i64
      %partial = arith.cmpi ne, %offlo, %c0 : i64
      %ntr = arith.extui %partial : i1 to i64
      %nch = arith.select %istr, %ntr, %nchw : i64
      %plan = llvm.call @alloc_zeroed(%plsz) : (i64) -> !llvm.ptr
      %abytes = arith.muli %nch, %pcsz : i64
      %abytes1 = arith.addi %abytes, %c8 : i64
      %arr = llvm.call @alloc_zeroed(%abytes1) : (i64) -> !llvm.ptr
      %b1_z = llvm.mlir.zero : !llvm.ptr
      %b1 = llvm.icmp "eq" %plan, %b1_z : !llvm.ptr
      %b2_z = llvm.mlir.zero : !llvm.ptr
      %b2 = llvm.icmp "eq" %arr, %b2_z : !llvm.ptr
      %nomem = arith.ori %b1, %b2 : i1
      %r1 = scf.if %nomem -> (i64) {
        func.call @free_opt(%plan) : (!llvm.ptr) -> ()
        func.call @free_opt(%arr) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %c56s = arith.constant 56 : i64
        %shard = arith.shrui %oid, %c56s : i64
        layout.store %s, %plan, @objw_plan::@st : !llvm.ptr, !llvm.ptr
        layout.store %sh, %plan, @objw_plan::@shard : !llvm.ptr, !llvm.ptr
        layout.store %oid, %plan, @objw_plan::@oid : i64, !llvm.ptr
        layout.store %off, %plan, @objw_plan::@off : i64, !llvm.ptr
        layout.store %len, %plan, @objw_plan::@len : i64, !llvm.ptr
        layout.store %nch, %plan, @objw_plan::@nchunks : i64, !llvm.ptr
        %cr = arith.extui %create : i1 to i64
        layout.store %cr, %plan, @objw_plan::@create : i64, !llvm.ptr
        layout.store %first, %plan, @objw_plan::@first : i64, !llvm.ptr
        layout.store %arr, %plan, @objw_plan::@chunks : !llvm.ptr, !llvm.ptr
        layout.store %shard, %plan, @objw_plan::@shard_idx : i64, !llvm.ptr
        layout.store %flags, %plan, @objw_plan::@flags : i64, !llvm.ptr
        layout.store %expect, %plan, @objw_plan::@expect : i64, !llvm.ptr
        layout.store %csh, %plan, @objw_plan::@cshift : i64, !llvm.ptr
        layout.store %kind, %plan, @objw_plan::@kind : i64, !llvm.ptr
        %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
        %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
        // The section's lookups read their nodes ahead first (wra_run).
        func.call @wra_keys(%sh, %oid, %first, %nch) : (!llvm.ptr, i64, i64, i64) -> ()
        %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %live = arith.constant -1 : i64
        %hf = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %found = arith.cmpi sgt, %hf, %c0 : i64
        %herr = arith.cmpi slt, %hf, %c0 : i64
        %t2 = arith.constant true
        %notcreate = arith.xori %create, %t2 : i1
        %nf = arith.xori %found, %t2 : i1
        %missing = arith.andi %notcreate, %nf : i1
        // A snapshot record is read-only.
        // The write counts toward the object's write frequency; the plan
        // keeps the decayed counts for the overwrite policy.
        scf.if %found {
          %fq = layout.addr %plan, @objw_plan::@rfreq : !llvm.ptr
          %one = arith.constant 1 : i64
          %nt = llvm.call @st_head_note(%sh, %oid, %one, %fq) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
        }
        %hkind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
        // A typed column's writes and cuts are whole values (8 bytes).
        %gkind = arith.select %create, %kind, %hkind : i64
        %ctype = func.call @col_type(%gkind) : (i64) -> i64
        layout.store %ctype, %plan, @objw_plan::@ctype : i64, !llvm.ptr
        %iscol = arith.cmpi ne, %ctype, %c0 : i64
        // A table's are whole rows of k values.
        %c8a = arith.constant 8 : i64
        %c255a = arith.constant 255 : i64
        %ck0 = arith.shrui %ctype, %c8a : i64
        %ck1 = arith.andi %ck0, %c255a : i64
        %ck = arith.maxui %ck1, %c1 : i64
        %rowb = arith.muli %ck, %c8a : i64
        %roff = arith.remui %off, %rowb : i64
        %rlen = arith.remui %len, %rowb : i64
        %offlen = arith.ori %roff, %rlen : i64
        %unal = arith.cmpi ne, %offlen, %c0 : i64
        %exists = arith.ori %found, %create : i1
        %misal0 = arith.andi %iscol, %unal : i1
        %misal = arith.andi %misal0, %exists : i1
        %htype = func.call @ktype(%hkind) : (i64) -> i64
        %notobj = arith.cmpi ne, %htype, %c0 : i64
        %ro = arith.andi %found, %notobj : i1
        %stop0 = arith.ori %missing, %ro : i1
        %stop1a = arith.ori %stop0, %herr : i1
        %stop1 = arith.ori %stop1a, %misal : i1
        %lerr = scf.if %stop1 -> (i64) {
          scf.yield %c0 : i64
        } else {
          %le = scf.for %i = %c0 to %nch step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %c = arith.addi %first, %i : i64
            layout.store %c, %pc, @pc::@chunk : i64, !llvm.ptr
            %k1 = arith.addi %c, %c1 : i64
            %vp = layout.addr %pc, @pc::@val : !llvm.ptr
            %ok = arith.cmpi eq, %err, %c0 : i64
            %e2 = scf.if %ok -> (i64) {
              %f = llvm.call @bpt_get(%t, %oid, %k1, %live, %vp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
              %fbad = arith.cmpi slt, %f, %c0 : i64
              %had = arith.select %fbad, %c0, %f : i64
              layout.store %had, %pc, @pc::@had : i64, !llvm.ptr
              %fv = arith.cmpi sgt, %f, %c0 : i64
              %e3 = scf.if %fv -> (i64) {
                %g = func.call @get_descs(%sh, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
                scf.yield %g : i64
              } else {
                %fe = arith.select %fbad, %f, %c0 : i64
                scf.yield %fe : i64
              }
              scf.yield %e3 : i64
            } else {
              scf.yield %err : i64
            }
            scf.yield %e2 : i64
          }
          scf.yield %le : i64
        }
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        %lbad = arith.cmpi ne, %lerr, %c0 : i64
        %stop2 = arith.ori %stop1, %lbad : i1
        %r2 = scf.if %stop2 -> (i64) {
          %erofs = arith.constant -30 : i64
          %ec0a = arith.select %ro, %erofs, %enoent : i64
          %ec0 = arith.select %misal, %einval, %ec0a : i64
          %ec1 = arith.select %lbad, %lerr, %ec0 : i64
          %ec = arith.select %herr, %hf, %ec1 : i64
          scf.yield %ec : i64
        } else {
          %e = func.call @prepare_all(%plan, %buf, %nodelta) : (!llvm.ptr, !llvm.ptr, i1) -> i64
          scf.yield %e : i64
        }
        llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
        %ok = arith.cmpi eq, %r2, %c0 : i64
        scf.if %ok {
          llvm.store %plan, %outp : !llvm.ptr, !llvm.ptr
        } else {
          func.call @objw_free(%plan) : (!llvm.ptr) -> ()
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  func.func @objw_unappend(%plan: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %a = layout.load %pc, @pc::@addr : !llvm.ptr -> i64
      %has = arith.cmpi sgt, %a, %c0 : i64
      scf.if %has {
        %l = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
        llvm.call @st_free(%sh, %a, %l) : (!llvm.ptr, i64, i64) -> ()
        layout.store %c0, %pc, @pc::@addr : i64, !llvm.ptr
      }
      %m = layout.load %pc, @pc::@maddr : !llvm.ptr -> i64
      %hasm = arith.cmpi sgt, %m, %c0 : i64
      scf.if %hasm {
        %l = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
        llvm.call @st_free(%sh, %m, %l) : (!llvm.ptr, i64, i64) -> ()
        layout.store %c0, %pc, @pc::@maddr : i64, !llvm.ptr
      }
    }
    return
  }
  // Shard lock held.  Fails with -EAGAIN when a chunk changed since the
  // plan was prepared (or a duplicate it relies on went away); then appends
  // every new extent to the shard's log.
  func.func @objw_check(%plan: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %eagain = arith.constant -11 : i64
    %enoent = arith.constant -2 : i64
    %s = layout.load %plan, @objw_plan::@st : !llvm.ptr -> !llvm.ptr
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %oid = layout.load %plan, @objw_plan::@oid : !llvm.ptr -> i64
    %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    %create = layout.load %plan, @objw_plan::@create : !llvm.ptr -> i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %live = arith.constant -1 : i64
    %hcur = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %hf = llvm.call @st_head_get(%sh, %oid, %hcur) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %iscreate = arith.cmpi ne, %create, %c0 : i64
    %nohead = arith.cmpi eq, %hf, %c0 : i64
    %herr = arith.cmpi slt, %hf, %c0 : i64
    %t1 = arith.constant true
    %notcreate = arith.xori %iscreate, %t1 : i1
    %gone0 = arith.andi %notcreate, %nohead : i1
    // obj_append: the end it planned for must still be the end.
    %flags = layout.load %plan, @objw_plan::@flags : !llvm.ptr -> i64
    %kex = layout.constant @OBJW_EXPECT
    %exb = arith.andi %flags, %kex : i64
    %hasex = arith.cmpi ne, %exb, %c0 : i64
    %expect = layout.load %plan, @objw_plan::@expect : !llvm.ptr -> i64
    %hsize = layout.load %hcur, @ohead::@size : !llvm.ptr -> i64
    %hfound = arith.cmpi sgt, %hf, %c0 : i64
    %moved0 = arith.cmpi ne, %hsize, %expect : i64
    %moved1 = arith.andi %hasex, %hfound : i1
    %moved = arith.andi %moved1, %moved0 : i1
    %gone1 = arith.ori %gone0, %herr : i1
    %gone = arith.ori %gone1, %moved : i1
    %goneerr0 = arith.select %moved, %eagain, %enoent : i64
    %goneerr = arith.select %herr, %hf, %goneerr0 : i64
    %cur = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %dsz = layout.size @extent
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %v = scf.if %gone -> (i64) {
      scf.yield %goneerr : i64
    } else {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %c = layout.load %pc, @pc::@chunk : !llvm.ptr -> i64
        %k1 = arith.addi %c, %c1 : i64
        %f = llvm.call @bpt_get(%t, %oid, %k1, %live, %cur) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
        %samef = arith.cmpi eq, %f, %had : i64
        %fv = arith.cmpi ne, %f, %c0 : i64
        %same = scf.if %fv -> (i1) {
          %pcv = layout.addr %pc, @pc::@val : !llvm.ptr
          %acc = scf.for %w = %c0 to %c4 step %c1 iter_args(%a = %samef) -> (i1) : i64 {
            %xp = llvm.getelementptr %cur[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %x = llvm.load %xp : !llvm.ptr -> i64
            %yp = llvm.getelementptr %pcv[%w] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %y = llvm.load %yp : !llvm.ptr -> i64
            %eq = arith.cmpi eq, %x, %y : i64
            %a2 = arith.andi %a, %eq : i1
            scf.yield %a2 : i1
          }
          scf.yield %acc : i1
        } else {
          scf.yield %samef : i1
        }
        %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
        %isdup = arith.cmpi eq, %kind, %c3 : i64
        %dupok:2 = scf.if %isdup -> (i1, i64) {
          %cand = layout.load %pc, @pc::@dup : !llvm.ptr -> i64
          %g = llvm.call @st_ext_get(%sh, %cand, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %fp0 = layout.load %pc, @pc::@fp0 : !llvm.ptr -> i64
          %fp1 = layout.load %pc, @pc::@fp1 : !llvm.ptr -> i64
          %e0 = layout.load %d, @extent::@fp[%c0] : !llvm.ptr -> i64
          %e1 = layout.load %d, @extent::@fp[%c1] : !llvm.ptr -> i64
          %ok0 = arith.cmpi eq, %e0, %fp0 : i64
          %ok1 = arith.cmpi eq, %e1, %fp1 : i64
          %okg = arith.cmpi sgt, %g, %c0 : i64
          %o01 = arith.andi %ok0, %ok1 : i1
          %o = arith.andi %o01, %okg : i1
          %gbad = arith.cmpi slt, %g, %c0 : i64
          %ge = arith.select %gbad, %g, %c0 : i64
          scf.yield %o, %ge : i1, i64
        } else {
          %tt = arith.constant true
          scf.yield %tt, %c0 : i1, i64
        }
        // An unreadable node is an error; a changed chunk or duplicate is
        // -EAGAIN (the write re-prepares).
        %fbad = arith.cmpi slt, %f, %c0 : i64
        %rerr = arith.select %fbad, %f, %dupok#1 : i64
        %good = arith.andi %same, %dupok#0 : i1
        %err1 = arith.select %good, %err, %eagain : i64
        %rbad = arith.cmpi ne, %rerr, %c0 : i64
        %first = arith.cmpi eq, %err, %c0 : i64
        %take = arith.andi %rbad, %first : i1
        %err2 = arith.select %take, %rerr, %err1 : i64
        scf.yield %err2 : i64
      }
      scf.yield %e : i64
    }
    %valid = arith.cmpi eq, %v, %c0 : i64
    %r = scf.if %valid -> (i64) {
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %ok = arith.cmpi eq, %err, %c0 : i64
        %e2 = scf.if %ok -> (i64) {
          %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
          %kw1 = arith.cmpi eq, %kind, %c1 : i64
          %kw2 = arith.constant 2 : i64
          %kw3 = arith.cmpi eq, %kind, %kw2 : i64
          %writes = arith.ori %kw1, %kw3 : i1
          %e3 = scf.if %writes -> (i64) {
            %b = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
            %l = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
            // Large writes go to the cold stream, the rest to the hot one.
            %plen = layout.load %plan, @objw_plan::@len : !llvm.ptr -> i64
            %klarge = layout.constant @PLACE_LARGE
            %large = arith.cmpi uge, %plen, %klarge : i64
            %khot = layout.constant @PLACE_HOT
            %kcold = layout.constant @PLACE_COLD
            %pcls = arith.select %large, %kcold, %khot : i64
            // A direct extent already has its place (objw_direct).
            %pre = layout.load %pc, @pc::@addr : !llvm.ptr -> i64
            %placed = arith.cmpi sgt, %pre, %c0 : i64
            %a = scf.if %placed -> (i64) {
              scf.yield %pre : i64
            } else {
              %x = llvm.call @st_append(%sh, %pcls, %b, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
              scf.yield %x : i64
            }
            %aok = arith.cmpi sgt, %a, %c0 : i64
            %e4 = scf.if %aok -> (i64) {
              layout.store %a, %pc, @pc::@addr : i64, !llvm.ptr
              // Full-payload redundancy: a second copy in the mirror stream.
              %mon = llvm.call @st_mirror_on(%s) : (!llvm.ptr) -> i1
              %em = scf.if %mon -> (i64) {
                %km = layout.constant @PLACE_MIRROR
                %m = llvm.call @st_append(%sh, %km, %b, %l) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
                %mok = arith.cmpi sgt, %m, %c0 : i64
                %mm = arith.select %mok, %m, %c0 : i64
                layout.store %mm, %pc, @pc::@maddr : i64, !llvm.ptr
                %me = arith.select %mok, %c0, %m : i64
                scf.yield %me : i64
              } else {
                scf.yield %c0 : i64
              }
              scf.yield %em : i64
            } else {
              scf.yield %a : i64
            }
            scf.yield %e4 : i64
          } else {
            scf.yield %c0 : i64
          }
          scf.yield %e3 : i64
        } else {
          scf.yield %err : i64
        }
        scf.yield %e2 : i64
      }
      %failed = arith.cmpi ne, %e, %c0 : i64
      scf.if %failed {
        func.call @objw_unappend(%plan) : (!llvm.ptr) -> ()
      }
      scf.yield %e : i64
    } else {
      scf.yield %v : i64
    }
    return %r : i64
  }
  // Drops the references a replaced chunk value held.
  func.func private @drop_value(%sh: !llvm.ptr, %v: !llvm.ptr, %keepbase: i1) {
    %c0 = arith.constant 0 : i64
    %cm1 = arith.constant -1 : i64
    %base = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %v, @chunk_val::@delta : !llvm.ptr -> i64
    %hb = arith.cmpi ne, %base, %c0 : i64
    %t = arith.constant true
    %nk = arith.xori %keepbase, %t : i1
    %db = arith.andi %hb, %nk : i1
    scf.if %db {
      %r = llvm.call @st_ext_ref(%sh, %base, %cm1) : (!llvm.ptr, i64, i64) -> i64
    }
    %hd = arith.cmpi ne, %delta, %c0 : i64
    scf.if %hd {
      %r = llvm.call @st_ext_ref(%sh, %delta, %cm1) : (!llvm.ptr, i64, i64) -> i64
    }
    return
  }
  // Appends an undo record to log (count at np; objw_apply sized log for
  // every change it can make).  val: 32 bytes to restore, or null.
  func.func private @undo_push(%log: !llvm.ptr, %np: !llvm.ptr, %op: i64, %k1: i64, %k2: i64, %had: i64, %val: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.load %np : !llvm.ptr -> i64
    %usz = layout.size @objw_undo
    %o = arith.muli %n, %usz : i64
    %r = llvm.getelementptr %log[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    layout.store %op, %r, @objw_undo::@op : i64, !llvm.ptr
    layout.store %k1, %r, @objw_undo::@k1 : i64, !llvm.ptr
    layout.store %k2, %r, @objw_undo::@k2 : i64, !llvm.ptr
    layout.store %had, %r, @objw_undo::@had : i64, !llvm.ptr
    %has = llvm.icmp "ne" %val, %null : !llvm.ptr
    scf.if %has {
      %vd = layout.addr %r, @objw_undo::@val : !llvm.ptr
      %m = llvm.call @memcpy(%vd, %val, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    %n1 = arith.addi %n, %c1 : i64
    llvm.store %n1, %np : i64, !llvm.ptr
    return
  }
  // Undoes log records [0, n) of object oid newest first (shard lock
  // held).  The nodes a record touched are resident and dirty, so its
  // undo reads nothing as a rule; one that still fails (a node that must
  // be read is unreadable, memory) fails the volume, since the shard's
  // RAM state then matches no commit and none of it may become durable.
  func.func private @undo_run(%sh: !llvm.ptr, %oid: i64, %log: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %usz = layout.size @objw_undo
    %kref = layout.constant @UNDO_REF
    %kput = layout.constant @UNDO_PUT
    %nm1 = arith.subi %n, %c1 : i64
    scf.for %k = %c0 to %n step %c1 : i64 {
      %i = arith.subi %nm1, %k : i64
      %o = arith.muli %i, %usz : i64
      %r = llvm.getelementptr %log[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %op = layout.load %r, @objw_undo::@op : !llvm.ptr -> i64
      %k1 = layout.load %r, @objw_undo::@k1 : !llvm.ptr -> i64
      %k2 = layout.load %r, @objw_undo::@k2 : !llvm.ptr -> i64
      %had = layout.load %r, @objw_undo::@had : !llvm.ptr -> i64
      %val = layout.addr %r, @objw_undo::@val : !llvm.ptr
      %hasold = arith.cmpi ne, %had, %c0 : i64
      %isref = arith.cmpi eq, %op, %kref : i64
      %isput = arith.cmpi eq, %op, %kput : i64
      %x = scf.if %isref -> (i64) {
        %y = llvm.call @st_ext_ref(%sh, %k1, %cm1) : (!llvm.ptr, i64, i64) -> i64
        scf.yield %y : i64
      } else {
        %y = scf.if %isput -> (i64) {
          %z = scf.if %hasold -> (i64) {
            %w = llvm.call @bpt_put(%t, %oid, %k1, %k2, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            scf.yield %w : i64
          } else {
            %w = llvm.call @bpt_del(%t, %oid, %k1, %k2) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %w : i64
          }
          scf.yield %z : i64
        } else {
          %z = scf.if %hasold -> (i64) {
            %w = llvm.call @st_head_put(%sh, %oid, %val) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %w : i64
          } else {
            %w = llvm.call @st_head_del(%sh, %oid) : (!llvm.ptr, i64) -> i64
            scf.yield %w : i64
          }
          scf.yield %z : i64
        }
        scf.yield %y : i64
      }
      %bad = arith.cmpi slt, %x, %c0 : i64
      scf.if %bad {
        llvm.call @st_set_failed(%s, %x) : (!llvm.ptr, i64) -> ()
      }
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return
  }
  // Shard lock held, objw_check passed: installs the new chunk values and
  // the object head, all or nothing.  Every tree and reference change is
  // logged (@objw_undo) as it is made, and a step that fails (an
  // unreadable node, memory, the tree height cap) undoes the logged ones
  // newest first and frees the plan's appended bytes no extent took, so
  // the object and the reference counts are as before (undo_run fails
  // the volume if an undo step itself fails).  References the replaced
  // values held are dropped, and statistics counted, only once
  // everything is installed: a drop that frees an extent cannot be
  // undone.  0 | -errno.
  func.func @objw_apply(%plan: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c32 = arith.constant 32 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %enoent = arith.constant -2 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = arith.constant false
    %tr = arith.constant true
    %s = layout.load %plan, @objw_plan::@st : !llvm.ptr -> !llvm.ptr
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %oid = layout.load %plan, @objw_plan::@oid : !llvm.ptr -> i64
    %off = layout.load %plan, @objw_plan::@off : !llvm.ptr -> i64
    %len = layout.load %plan, @objw_plan::@len : !llvm.ptr -> i64
    %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
    %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
    %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %old = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %dsz = layout.size @extent
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ktr = layout.constant @OBJW_TRUNC
    %flags = layout.load %plan, @objw_plan::@flags : !llvm.ptr -> i64
    %trb = arith.andi %flags, %ktr : i64
    %istrunc = arith.cmpi ne, %trb, %c0 : i64
    // A truncation drops every chunk after the cut: collected first, with
    // nothing changed yet.
    %pcsh = layout.load %plan, @objw_plan::@cshift : !llvm.ptr -> i64
    %pcsz = arith.shli %c1, %pcsh : i64
    %pcm = arith.subi %pcsz, %c1 : i64
    %ou = arith.addi %off, %pcm : i64
    %cut = arith.shrui %ou, %pcsh : i64
    %k1min = arith.addi %cut, %c1 : i64
    %cx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %tc:3 = scf.if %istrunc -> (!llvm.ptr, i64, i64) {
      %sc = func.call @collect_chunks(%sh, %oid, %live, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %arr = layout.load %cx, @collect_cx::@vec : !llvm.ptr -> !llvm.ptr
      %na = layout.load %cx, @collect_cx::@n : !llvm.ptr -> i64
      scf.yield %arr, %na, %sc : !llvm.ptr, i64, i64
    } else {
      scf.yield %null, %c0, %c0 : !llvm.ptr, i64, i64
    }
    // Room for every change: per chunk an extent reference, a kept history
    // version, a shared base and the live value; per dropped chunk a
    // history version and the removal; the head's history version and
    // the head.
    %c4 = arith.constant 4 : i64
    %cr1 = arith.muli %n, %c4 : i64
    %cr2 = arith.muli %tc#1, %c2 : i64
    %cr3 = arith.addi %cr1, %cr2 : i64
    %cap = arith.addi %cr3, %c2 : i64
    %usz = layout.size @objw_undo
    %lb = arith.muli %cap, %usz : i64
    %log = llvm.call @alloc(%lb) : (i64) -> !llvm.ptr
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %np : i64, !llvm.ptr
    %nolog = llvm.icmp "eq" %log, %null : !llvm.ptr
    %pe0 = arith.select %nolog, %enomem, %c0 : i64
    %pbad = arith.cmpi slt, %tc#2, %c0 : i64
    %pe = arith.select %pbad, %tc#2, %pe0 : i64
    %kref = layout.constant @UNDO_REF
    %kput = layout.constant @UNDO_PUT
    %khead = layout.constant @UNDO_HEAD
    // 1. The chunks: extent, kept history version, live value.
    %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %pe) -> (i64) : i64 {
      %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
      %used = arith.cmpi ne, %kind, %c0 : i64
      %ok0 = arith.cmpi eq, %err, %c0 : i64
      %ok = arith.andi %ok0, %used : i1
      %e2 = scf.if %ok -> (i64) {
        %llen = layout.load %pc, @pc::@llen : !llvm.ptr -> i64
        %isdup = arith.cmpi eq, %kind, %c3 : i64
        %isdelta = arith.cmpi eq, %kind, %c2 : i64
        %eid = scf.if %isdup -> (i64) {
          %cand = layout.load %pc, @pc::@dup : !llvm.ptr -> i64
          %rr = llvm.call @st_ext_ref(%sh, %cand, %c1) : (!llvm.ptr, i64, i64) -> i64
          %rok = arith.cmpi sgt, %rr, %c0 : i64
          scf.if %rok {
            func.call @undo_push(%log, %np, %kref, %cand, %c0, %c0, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
          }
          %rneg = arith.cmpi slt, %rr, %c0 : i64
          %rerr = arith.select %rneg, %rr, %enoent : i64
          %ry = arith.select %rok, %cand, %rerr : i64
          scf.yield %ry : i64
        } else {
          %lba = layout.load %pc, @pc::@addr : !llvm.ptr -> i64
          %sl = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
          %dl = scf.if %isdelta -> (i64) {
            %x = layout.load %pc, @pc::@dlen : !llvm.ptr -> i64
            scf.yield %x : i64
          } else {
            scf.yield %llen : i64
          }
          %hi = arith.shli %dl, %c32 : i64
          %slp = arith.ori %sl, %hi : i64
          %codec0 = layout.load %pc, @pc::@codec : !llvm.ptr -> i64
          // A delta extent is flagged and names its object (in @fp[1]), so
          // the cleaner finds the chunk to merge when the extent lies in a
          // victim segment.
          %kdelta = layout.constant @EXT_DELTA
          %dflag = arith.select %isdelta, %kdelta, %c0 : i64
          %codec = arith.ori %codec0, %dflag : i64
          %crc = layout.load %pc, @pc::@crc : !llvm.ptr -> i64
          %crch = arith.shli %crc, %c32 : i64
          %cc = arith.ori %codec, %crch : i64
          %fp0 = layout.load %pc, @pc::@fp0 : !llvm.ptr -> i64
          %fp1x = layout.load %pc, @pc::@fp1 : !llvm.ptr -> i64
          %fp1 = arith.select %isdelta, %oid, %fp1x : i64
          layout.store %lba, %d, @extent::@lba : i64, !llvm.ptr
          layout.store %slp, %d, @extent::@sizes : i64, !llvm.ptr
          layout.store %cc, %d, @extent::@codec : i64, !llvm.ptr
          layout.store %c1, %d, @extent::@refs : i64, !llvm.ptr
          layout.store %now, %d, @extent::@birth : i64, !llvm.ptr
          layout.store %fp0, %d, @extent::@fp[%c0] : i64, !llvm.ptr
          layout.store %fp1, %d, @extent::@fp[%c1] : i64, !llvm.ptr
          %maddr = layout.load %pc, @pc::@maddr : !llvm.ptr -> i64
          layout.store %maddr, %d, @extent::@mirror : i64, !llvm.ptr
          %c4i = arith.constant 4 : i64
          %isinl = arith.cmpi eq, %kind, %c4i : i64
          scf.if %isinl {
            %ib = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
            llvm.call @ext_inline_set(%d, %ib, %sl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          %x = llvm.call @st_ext_add(%sh, %d) : (!llvm.ptr, !llvm.ptr) -> i64
          %xok = arith.cmpi sgt, %x, %c0 : i64
          scf.if %xok {
            // The extent owns the appended bytes now (its last reference
            // frees them, an undo included).
            func.call @undo_push(%log, %np, %kref, %x, %c0, %c0, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
            layout.store %c0, %pc, @pc::@addr : i64, !llvm.ptr
            layout.store %c0, %pc, @pc::@maddr : i64, !llvm.ptr
          }
          scf.yield %x : i64
        }
        %eok = arith.cmpi sgt, %eid, %c0 : i64
        %e3 = scf.if %eok -> (i64) {
          // The old value (still the expected one) stays as a history
          // version when a snapshot sees it.
          %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
          %hv = arith.cmpi ne, %had, %c0 : i64
          %oldv = layout.addr %pc, @pc::@val : !llvm.ptr
          %obase = layout.load %oldv, @chunk_val::@base : !llvm.ptr -> i64
          %keep = scf.if %hv -> (i1) {
            %ob = layout.load %oldv, @chunk_val::@birth : !llvm.ptr -> i64
            %kk = llvm.call @sv_keep(%sh, %oid, %ob) : (!llvm.ptr, i64, i64) -> i1
            scf.yield %kk : i1
          } else {
            scf.yield %f : i1
          }
          %c = layout.load %pc, @pc::@chunk : !llvm.ptr -> i64
          %k1 = arith.addi %c, %c1 : i64
          %kp = scf.if %keep -> (i64) {
            %x = func.call @put_logged(%t, %oid, %k1, %ep, %oldv, %old, %log, %np) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          // The kept version and the new delta version share the base.
          %sharebase = arith.cmpi ne, %obase, %c0 : i64
          %sb0 = arith.andi %isdelta, %sharebase : i1
          %sb = arith.andi %sb0, %keep : i1
          %kok = arith.cmpi eq, %kp, %c0 : i64
          %refb = arith.andi %sb, %kok : i1
          %kb = scf.if %refb -> (i64) {
            %rr = llvm.call @st_ext_ref(%sh, %obase, %c1) : (!llvm.ptr, i64, i64) -> i64
            %rok = arith.cmpi sgt, %rr, %c0 : i64
            scf.if %rok {
              func.call @undo_push(%log, %np, %kref, %obase, %c0, %c0, %null) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
            }
            %rneg = arith.cmpi slt, %rr, %c0 : i64
            %rerr = arith.select %rneg, %rr, %enoent : i64
            %ry = arith.select %rok, %c0, %rerr : i64
            scf.yield %ry : i64
          } else {
            scf.yield %kp : i64
          }
          %kbok = arith.cmpi eq, %kb, %c0 : i64
          %e4 = scf.if %kbok -> (i64) {
            scf.if %isdelta {
              %dlen = layout.load %pc, @pc::@dlen : !llvm.ptr -> i64
              %dhi = arith.shli %dlen, %c32 : i64
              %ld1 = arith.ori %llen, %dhi : i64
              // One more record in the chain.
              %odep = layout.load %pc, @pc::@ddepth : !llvm.ptr -> i64
              %ndep = arith.addi %odep, %c1 : i64
              %c48 = arith.constant 48 : i64
              %dep = arith.shli %ndep, %c48 : i64
              %ld2 = arith.ori %ld1, %dep : i64
              layout.store %obase, %v, @chunk_val::@base : i64, !llvm.ptr
              layout.store %eid, %v, @chunk_val::@delta : i64, !llvm.ptr
              layout.store %ld2, %v, @chunk_val::@lens : i64, !llvm.ptr
            } else {
              layout.store %eid, %v, @chunk_val::@base : i64, !llvm.ptr
              layout.store %c0, %v, @chunk_val::@delta : i64, !llvm.ptr
              layout.store %llen, %v, @chunk_val::@lens : i64, !llvm.ptr
            }
            layout.store %ep, %v, @chunk_val::@birth : i64, !llvm.ptr
            // The live value before is the expected one (objw_check).
            func.call @undo_push(%log, %np, %kput, %k1, %live, %had, %oldv) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
            %p = llvm.call @bpt_put(%t, %oid, %k1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            %pbad2 = arith.cmpi slt, %p, %c0 : i64
            %e5 = arith.select %pbad2, %p, %c0 : i64
            scf.yield %e5 : i64
          } else {
            scf.yield %kb : i64
          }
          scf.yield %e4 : i64
        } else {
          scf.yield %eid : i64
        }
        scf.yield %e3 : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %e2 : i64
    }
    // 2. A truncation's chunks after the cut leave the live object (as
    // history when a snapshot sees them).
    %e2t = scf.for %i = %c0 to %tc#1 step %c1 iter_args(%err = %e1) -> (i64) : i64 {
      %en = llvm.getelementptr %tc#0[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
      %k1 = layout.load %en, @coll_ent::@k1 : !llvm.ptr -> i64
      %ve = layout.addr %en, @coll_ent::@val : !llvm.ptr
      %after = arith.cmpi uge, %k1, %k1min : i64
      %ok0 = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %ok0, %after : i1
      %r = scf.if %go -> (i64) {
        %b = layout.load %ve, @chunk_val::@birth : !llvm.ptr -> i64
        %keep = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
        %kp = scf.if %keep -> (i64) {
          %x = func.call @put_logged(%t, %oid, %k1, %ep, %ve, %old, %log, %np) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %kok = arith.cmpi eq, %kp, %c0 : i64
        %r2 = scf.if %kok -> (i64) {
          func.call @undo_push(%log, %np, %kput, %k1, %live, %c1, %ve) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
          %dd = llvm.call @bpt_del(%t, %oid, %k1, %live) : (!llvm.ptr, i64, i64, i64) -> i64
          %dbad = arith.cmpi slt, %dd, %c0 : i64
          %de = arith.select %dbad, %dd, %c0 : i64
          scf.yield %de : i64
        } else {
          scf.yield %kp : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %err : i64
      }
      scf.yield %r : i64
    }
    // 3. The head (the old one as history when a snapshot sees it).
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %hold = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ok3 = arith.cmpi eq, %e2t, %c0 : i64
    %h:4 = scf.if %ok3 -> (i64, i1, i64, i1) {
      %hf = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi sgt, %hf, %c0 : i64
      %hbad = arith.cmpi slt, %hf, %c0 : i64
      %m = llvm.call @memcpy(%hold, %hv, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %oldmt = layout.load %hv, @ohead::@mtime : !llvm.ptr -> i64
      %keep = scf.if %found -> (i1) {
        %hb = layout.load %hv, @ohead::@birth : !llvm.ptr -> i64
        %kk = llvm.call @sv_keep(%sh, %oid, %hb) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %kk : i1
      } else {
        scf.yield %f : i1
      }
      %kp0 = scf.if %keep -> (i64) {
        %x = func.call @put_logged(%t, %oid, %c0, %ep, %hv, %old, %log, %np) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %kp = arith.select %hbad, %hf, %kp0 : i64
      %size0 = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
      %size = arith.select %found, %size0, %c0 : i64
      %end = arith.addi %off, %len : i64
      %nsx = arith.maxui %size, %end : i64
      %ns = arith.select %istrunc, %off, %nsx : i64
      // The kind word (asset class, chunk shift) is fixed at creation.
      %oldkind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %newkind = layout.load %plan, @objw_plan::@kind : !llvm.ptr -> i64
      %nkind = arith.select %found, %oldkind, %newkind : i64
      layout.store %ns, %hv, @ohead::@size : i64, !llvm.ptr
      layout.store %now, %hv, @ohead::@mtime : i64, !llvm.ptr
      layout.store %nkind, %hv, @ohead::@kind : i64, !llvm.ptr
      layout.store %ep, %hv, @ohead::@birth : i64, !llvm.ptr
      %kok = arith.cmpi eq, %kp, %c0 : i64
      %p:2 = scf.if %kok -> (i64, i1) {
        %fi = arith.extui %found : i1 to i64
        func.call @undo_push(%log, %np, %khead, %c0, %c0, %fi, %hold) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
        %x = llvm.call @st_head_put(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %xbad = arith.cmpi slt, %x, %c0 : i64
        %xe = arith.select %xbad, %x, %c0 : i64
        %isnew = arith.cmpi eq, %x, %c0 : i64
        scf.yield %xe, %isnew : i64, i1
      } else {
        scf.yield %kp, %f : i64, i1
      }
      scf.yield %p#0, %found, %oldmt, %p#1 : i64, i1, i64, i1
    } else {
      scf.yield %e2t, %f, %c0, %f : i64, i1, i64, i1
    }
    %done = arith.cmpi eq, %h#0, %c0 : i64
    scf.if %done {
      // 4. Everything is installed: the replaced values' references go,
      // the statistics count the write.
      scf.for %i = %c0 to %n step %c1 : i64 {
        %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
        %used = arith.cmpi ne, %kind, %c0 : i64
        scf.if %used {
          %isdup = arith.cmpi eq, %kind, %c3 : i64
          %isdelta = arith.cmpi eq, %kind, %c2 : i64
          %logical = layout.load %pc, @pc::@wlen : !llvm.ptr -> i64
          func.call @stat_add(%sh, %logical, %isdup, %isdelta, %pc) : (!llvm.ptr, i64, i1, i1, !llvm.ptr) -> ()
          %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
          %hvv = arith.cmpi ne, %had, %c0 : i64
          scf.if %hvv {
            %oldv = layout.addr %pc, @pc::@val : !llvm.ptr
            %ob = layout.load %oldv, @chunk_val::@birth : !llvm.ptr -> i64
            %kk = llvm.call @sv_keep(%sh, %oid, %ob) : (!llvm.ptr, i64, i64) -> i1
            scf.if %kk {
            } else {
              func.call @drop_value(%sh, %oldv, %isdelta) : (!llvm.ptr, !llvm.ptr, i1) -> ()
            }
          }
        }
      }
      scf.for %i = %c0 to %tc#1 step %c1 : i64 {
        %en = llvm.getelementptr %tc#0[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
        %k1 = layout.load %en, @coll_ent::@k1 : !llvm.ptr -> i64
        %ve = layout.addr %en, @coll_ent::@val : !llvm.ptr
        %after = arith.cmpi uge, %k1, %k1min : i64
        scf.if %after {
          %b = layout.load %ve, @chunk_val::@birth : !llvm.ptr -> i64
          %kk = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
          scf.if %kk {
          } else {
            func.call @drop_value(%sh, %ve, %f) : (!llvm.ptr, !llvm.ptr, i1) -> ()
          }
        }
      }
      func.call @mtime_move(%sh, %oid, %h#1, %h#2, %now) : (!llvm.ptr, i64, i1, i64, i64) -> ()
      scf.if %h#3 {
        %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
        %objs = layout.load %ws, @shard_state::@objects : !llvm.ptr -> i64
        %o1 = arith.addi %objs, %c1 : i64
        layout.store %o1, %ws, @shard_state::@objects : i64, !llvm.ptr
      }
    } else {
      %nl = llvm.load %np : !llvm.ptr -> i64
      func.call @undo_run(%sh, %oid, %log, %nl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
      func.call @objw_unappend(%plan) : (!llvm.ptr) -> ()
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    func.call @free_opt(%log) : (!llvm.ptr) -> ()
    func.call @free_opt(%tc#0) : (!llvm.ptr) -> ()
    return %h#0 : i64
  }
  // A logged put of the object tree key (oid, k1, k2) = val (32 B): the
  // value it replaces (read into tmp) goes to the log first.  0 | -errno.
  func.func private @put_logged(%t: !llvm.ptr, %oid: i64, %k1: i64, %k2: i64, %val: !llvm.ptr, %tmp: !llvm.ptr, %log: !llvm.ptr, %np: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %kput = layout.constant @UNDO_PUT
    %g = llvm.call @bpt_get(%t, %oid, %k1, %k2, %tmp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %gok = arith.cmpi sge, %g, %c0 : i64
    %r = scf.if %gok -> (i64) {
      func.call @undo_push(%log, %np, %kput, %k1, %k2, %g, %tmp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> ()
      %p = llvm.call @bpt_put(%t, %oid, %k1, %k2, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %pbad = arith.cmpi slt, %p, %c0 : i64
      %e = arith.select %pbad, %p, %c0 : i64
      scf.yield %e : i64
    } else {
      scf.yield %g : i64
    }
    return %r : i64
  }
  // Statistics of one installed chunk record.
  func.func private @stat_add(%sh: !llvm.ptr, %logical: i64, %isdup: i1, %isdelta: i1, %pc: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %kl = layout.constant @SHST_LOGICAL
    %la = layout.addr %sh, @shard::@stats[%kl] : !llvm.ptr
    %lo = llvm.atomicrmw add %la, %logical monotonic : !llvm.ptr, i64
    scf.if %isdup {
      %kd = layout.constant @SHST_DEDUP
      %da = layout.addr %sh, @shard::@stats[%kd] : !llvm.ptr
      %do = llvm.atomicrmw add %da, %c1 monotonic : !llvm.ptr, i64
    } else {
      %sl = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
      %ke = layout.constant @SHST_EXTENTS
      %ea = layout.addr %sh, @shard::@stats[%ke] : !llvm.ptr
      %eo = llvm.atomicrmw add %ea, %c1 monotonic : !llvm.ptr, i64
      %ks = layout.constant @SHST_STORED
      %sa = layout.addr %sh, @shard::@stats[%ks] : !llvm.ptr
      %so = llvm.atomicrmw add %sa, %sl monotonic : !llvm.ptr, i64
      scf.if %isdelta {
        %kdl = layout.constant @SHST_DELTAS
        %dla = layout.addr %sh, @shard::@stats[%kdl] : !llvm.ptr
        %dlo = llvm.atomicrmw add %dla, %c1 monotonic : !llvm.ptr, i64
      }
    }
    return
  }

  // Zero-copy placement of a large write (spec §13.1: "large writes can go
  // directly from the application's prepared extent buffer into new
  // physical space"): for a plan of at least @PLACE_LARGE bytes, every new
  // extent gets a 4 KiB-aligned place in the shard's direct stream
  // (store/store_log.mlir @PLACE_DIRECT, segments without a RAM image)
  // under the shard lock, then its prepared buffer is written to the
  // device from the writer task, outside the lock, before the plan is
  // checked and installed: no copy into a segment image, and no 4 MiB image
  // per open segment.  The commit's FLUSH precedes its record as for every
  // data range (spec §13.3), so a committed root never names unwritten
  // bytes; a plan that then fails its check frees the places
  // (objw_unappend), whose bytes nothing names.  When the direct stream is
  // folded into an imaged one (segments scarce, st_reserve) the bytes are
  // copied into that image instead.  Only extents of at least one block
  // go direct: a smaller one would waste most of its aligned place, and
  // its buffer (a delta record, store/object.mlir prepare) is not
  // block-sized.  The write rounds the extent up to 4 KiB, into the
  // unreserved tail of its aligned place, with the buffer's tail past the
  // stored bytes zeroed (a chunk's buffer holds a whole chunk, at least 64
  // KiB; a sealed one is rounded to blocks, seal_pc), so no stale heap
  // bytes reach the disk.  0 | -errno (device error: the store fails).
  func.func private @objw_direct(%plan: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %len = layout.load %plan, @objw_plan::@len : !llvm.ptr -> i64
    %klarge = layout.constant @PLACE_LARGE
    %large = arith.cmpi uge, %len, %klarge : i64
    %r = scf.if %large -> (i64) {
      %s = layout.load %plan, @objw_plan::@st : !llvm.ptr -> !llvm.ptr
      %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
      %n = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
        %isnew = arith.cmpi eq, %kind, %c1 : i64
        %ok = arith.cmpi eq, %err, %c0 : i64
        %l = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
        %c4096b = arith.constant 4096 : i64
        %big = arith.cmpi uge, %l, %c4096b : i64
        %go0 = arith.andi %isnew, %ok : i1
        %go = arith.andi %go0, %big : i1
        %e2 = scf.if %go -> (i64) {
          %a = llvm.call @st_reserve_direct(%sh, %l) : (!llvm.ptr, i64) -> i64
          %aok = arith.cmpi sgt, %a, %c0 : i64
          %x = scf.if %aok -> (i64) {
            layout.store %a, %pc, @pc::@addr : i64, !llvm.ptr
            %b = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
            %img = llvm.call @st_img_ptr(%s, %a) : (!llvm.ptr, i64) -> !llvm.ptr
            %z = llvm.mlir.zero : !llvm.ptr
            %imaged = llvm.icmp "ne" %img, %z : !llvm.ptr
            scf.if %imaged {
              %m = llvm.call @memcpy(%img, %b, %l) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            } else {
              layout.store %c1, %pc, @pc::@direct : i64, !llvm.ptr
            }
            scf.yield %c0 : i64
          } else {
            scf.yield %a : i64
          }
          scf.yield %x : i64
        } else {
          scf.yield %err : i64
        }
        scf.yield %e2 : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %eok = arith.cmpi eq, %e, %c0 : i64
      %w = scf.if %eok -> (i64) {
        %ww = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
          %d = layout.load %pc, @pc::@direct : !llvm.ptr -> i64
          %isd = arith.cmpi ne, %d, %c0 : i64
          %ok = arith.cmpi eq, %err, %c0 : i64
          %go = arith.andi %isd, %ok : i1
          %e2 = scf.if %go -> (i64) {
            %a = layout.load %pc, @pc::@addr : !llvm.ptr -> i64
            %b = layout.load %pc, @pc::@buf : !llvm.ptr -> !llvm.ptr
            %l = layout.load %pc, @pc::@slen : !llvm.ptr -> i64
            %lu = arith.addi %l, %c4095 : i64
            %la = arith.andi %lu, %cm4096 : i64
            %tail = llvm.getelementptr %b[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %tn = arith.subi %la, %l : i64
            %z8 = arith.constant 0 : i8
            "llvm.intr.memset"(%tail, %z8, %tn) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
            %c1w = arith.constant 1 : i64
            %io = llvm.call @st_dev_io(%s, %c1w, %a, %b, %la, %c1w) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
            %iok = arith.cmpi eq, %io, %c0 : i64
            scf.if %iok {
              %kdi = layout.constant @SHST_DIRECT
              func.call @stat_inc(%sh, %kdi) : (!llvm.ptr, i64) -> ()
            }
            scf.yield %io : i64
          } else {
            scf.yield %err : i64
          }
          scf.yield %e2 : i64
        }
        scf.yield %ww : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %w : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Prepare / check / apply under one lock, re-preparing on conflicts.
  // With @OBJW_EXPECT a conflict returns -EAGAIN to the caller (obj_append
  // recomputes its offset) instead of re-preparing the same plan.
  func.func private @write_loop(%s: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64, %create: i1, %nodelta: i1, %flags: i64, %expect: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eagain = arith.constant -11 : i64
    %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %isf -> (i64) {
      scf.yield %failed : i64
    } else {
      %res = scf.while (%u = %c0) : (i64) -> i64 {
        %p = func.call @prepare_ex(%s, %oid, %off, %buf, %len, %create, %nodelta, %flags, %expect, %kind, %out) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64, !llvm.ptr) -> i64
        %pok = arith.cmpi eq, %p, %c0 : i64
        %rc = scf.if %pok -> (i64) {
          %plan = llvm.load %out : !llvm.ptr -> !llvm.ptr
          %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
          // Large writes put their extents in place first (zero-copy).
          %dr = func.call @objw_direct(%plan) : (!llvm.ptr) -> i64
          // The nodes objw_check and objw_apply touch are read ahead with
          // the lock dropped (wra_run).
          func.call @objw_readahead(%plan) : (!llvm.ptr) -> ()
          llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
          %drok = arith.cmpi eq, %dr, %c0 : i64
          %ck = scf.if %drok -> (i64) {
            %x = func.call @objw_check(%plan) : (!llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            func.call @objw_unappend(%plan) : (!llvm.ptr) -> ()
            scf.yield %dr : i64
          }
          %cok = arith.cmpi eq, %ck, %c0 : i64
          %ap = scf.if %cok -> (i64) {
            %a = func.call @objw_apply(%plan) : (!llvm.ptr) -> i64
            scf.yield %a : i64
          } else {
            scf.yield %ck : i64
          }
          llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
          func.call @objw_free(%plan) : (!llvm.ptr) -> ()
          scf.yield %ap : i64
        } else {
          scf.yield %p : i64
        }
        // Out of segments: clean in the foreground and retry while that
        // frees space.
        %enospc = arith.constant -28 : i64
        %full = arith.cmpi eq, %rc, %enospc : i64
        %cleaned = scf.if %full -> (i1) {
          %cp = llvm.call @cleaner_pass(%s) : (!llvm.ptr) -> i64
          %prog = arith.cmpi sgt, %cp, %c0 : i64
          scf.yield %prog : i1
        } else {
          %f2 = arith.constant false
          scf.yield %f2 : i1
        }
        %conflict0 = arith.cmpi eq, %rc, %eagain : i64
        %kex = layout.constant @OBJW_EXPECT
        %exb = arith.andi %flags, %kex : i64
        %noex = arith.cmpi eq, %exb, %c0 : i64
        %conflict = arith.andi %conflict0, %noex : i1
        %again = arith.ori %conflict, %cleaned : i1
        scf.condition(%again) %rc : i64
      } do {
      ^bb0(%x: i64):
        scf.yield %x : i64
      }
      scf.yield %res : i64
    }
    return %r : i64
  }
  func.func @obj_write(%s: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %f = arith.constant false
    %r = func.call @write_loop(%s, %oid, %off, %buf, %len, %f, %f, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %rr = arith.select %ok, %len, %r : i64
    return %rr : i64
  }
  // Reserves the next object id of a shard (ids are never reused, even when
  // the creation fails).
  func.func @obj_new_id(%s: !llvm.ptr, %shard: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %einval = arith.constant -22 : i64
    %n = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %ok = arith.cmpi ult, %shard, %n : i64
    %r = scf.if %ok -> (i64) {
      %sh = layout.load %s, @store::@shards[%shard] : !llvm.ptr -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
      %seq = layout.load %ws, @shard_state::@next_seq : !llvm.ptr -> i64
      %s1 = arith.addi %seq, %c1 : i64
      layout.store %s1, %ws, @shard_state::@next_seq : i64, !llvm.ptr
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %hi = arith.shli %shard, %c56 : i64
      %id = arith.ori %hi, %seq : i64
      scf.yield %id : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  func.func @obj_create(%s: !llvm.ptr, %shard: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %k = layout.constant @ASSET_BYTES
    %r = func.call @obj_create_kind(%s, %shard, %k, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Chunk shift (minus 16) of an asset class: images 128 KiB chunks, audio
  // and video 256 KiB, byte objects and typed columns 64 KiB.
  func.func private @class_cshift(%class: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %ki = layout.constant @ASSET_IMAGE
    %isimg = arith.cmpi eq, %class, %ki : i64
    %kb = layout.constant @ASSET_BYTES
    %isbytes = arith.cmpi eq, %class, %kb : i64
    %kc = layout.constant @ASSET_COL_I64
    %iscol = arith.cmpi uge, %class, %kc : i64
    %small = arith.ori %isbytes, %iscol : i1
    %x = arith.select %isimg, %c1, %c2 : i64
    %r = arith.select %small, %c0, %x : i64
    return %r : i64
  }
  // A new object of asset class `class` (@ASSET_*), whose chunk size the
  // class fixes for the object's lifetime.  id | -EINVAL (unknown class) |
  // err.
  func.func @obj_create_kind(%s: !llvm.ptr, %shard: i64, %class: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %ncl = layout.constant @ASSET_CLASSES
    %known = arith.cmpi ult, %class, %ncl : i64
    %r = scf.if %known -> (i64) {
      %id = func.call @obj_new_id(%s, %shard) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %id, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %t = arith.constant true
        %f = arith.constant false
        %kcs = layout.constant @KIND_CLASS_SHIFT
        %kss = layout.constant @KIND_CSHIFT_SHIFT
        %cs = func.call @class_cshift(%class) : (i64) -> i64
        %k1 = arith.shli %class, %kcs : i64
        %k2 = arith.shli %cs, %kss : i64
        %kind = arith.ori %k1, %k2 : i64
        %w = func.call @write_loop(%s, %id, %c0, %buf, %len, %t, %f, %c0, %c0, %kind) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
        %wok = arith.cmpi eq, %w, %c0 : i64
        %rr = arith.select %wok, %id, %w : i64
        scf.yield %rr : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // A new typed table (store/tcoltab.mlir) of k = 2..16 i64 columns per
  // row on shard `shard`, holding the len bytes of whole rows at buf.  id |
  // -EINVAL (k out of range, or len not whole rows) | err.
  func.func @obj_create_table(%s: !llvm.ptr, %shard: i64, %k: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %kmax = layout.constant @TCOL_TAB_MAXK
    %kge = arith.cmpi uge, %k, %c2 : i64
    %kle = arith.cmpi ule, %k, %kmax : i64
    %known = arith.andi %kge, %kle : i1
    %r = scf.if %known -> (i64) {
      %id = func.call @obj_new_id(%s, %shard) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %id, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %t = arith.constant true
        %f = arith.constant false
        %class = layout.constant @ASSET_COL_I64
        %kcs = layout.constant @KIND_CLASS_SHIFT
        %kss = layout.constant @KIND_CSHIFT_SHIFT
        %kks = layout.constant @KIND_COLS_SHIFT
        %cs = func.call @class_cshift(%class) : (i64) -> i64
        %k1 = arith.shli %class, %kcs : i64
        %k2 = arith.shli %cs, %kss : i64
        %km1 = arith.subi %k, %c1 : i64
        %k3 = arith.shli %km1, %kks : i64
        %k12 = arith.ori %k1, %k2 : i64
        %kind = arith.ori %k12, %k3 : i64
        %w = func.call @write_loop(%s, %id, %c0, %buf, %len, %t, %f, %c0, %c0, %kind) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
        %wok = arith.cmpi eq, %w, %c0 : i64
        %rr = arith.select %wok, %id, %w : i64
        scf.yield %rr : i64
      } else {
        scf.yield %id : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // Asset class of a live object.  class | -ENOENT | -EINVAL (no object) |
  // err.
  func.func @obj_class(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %c255 = arith.constant 255 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %g = func.call @head_paged(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %ty = func.call @ktype(%k) : (i64) -> i64
      %c0 = arith.constant 0 : i64
      %isobj = arith.cmpi eq, %ty, %c0 : i64
      %kcs = layout.constant @KIND_CLASS_SHIFT
      %cl0 = arith.shrui %k, %kcs : i64
      %cl = arith.andi %cl0, %c255 : i64
      %v = arith.select %isobj, %cl, %einval : i64
      %found = arith.cmpi eq, %g, %c1 : i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %miss = arith.select %gbad, %g, %enoent : i64
      %x = arith.select %found, %v, %miss : i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  // Decodes chunk record pc of a column (an obj_col_chunks record: its
  // base extent with its delta records applied) into buf (64 KiB; zero
  // beyond the chunk) without filling the chunk cache; the caller holds a
  // reader epoch.  0 | err.
  func.func @obj_chunk_load(%s: !llvm.ptr, %shard: i64, %pc: !llvm.ptr, %buf: !llvm.ptr) -> i64 {
    %f = arith.constant false
    %csz = arith.constant 65536 : i64
    %r = func.call @load_chunk(%s, %shard, %pc, %buf, %f, %csz) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1, i64) -> i64
    return %r : i64
  }
  // Chunk records of a typed column for store/tcol.mlir's scans: the live
  // head of column object oid (class @ASSET_COL_I64 or @ASSET_COL_F64)
  // into head (@ohead) and, in one shard lock hold, a @pc record (chunk
  // value and base descriptor; @had 0 for a chunk never written) for each
  // chunk of its size into a new array *arrp (the caller frees it).  The
  // caller holds a reader epoch (st_rd_enter) while it uses the
  // descriptors.  chunks | -EINVAL (not a column) | -ENOENT | -ENOMEM |
  // err.  O(chunks log N).
  func.func @obj_col_chunks(%s: !llvm.ptr, %oid: i64, %head: !llvm.ptr, %arrp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %pcsz = layout.size @pc
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %g = func.call @head_paged(%sh, %oid, %head) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %g, %c1 : i64
      %kind = layout.load %head, @ohead::@kind : !llvm.ptr -> i64
      %ct = func.call @col_type(%kind) : (i64) -> i64
      %iscol = arith.cmpi ne, %ct, %c0 : i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %miss = arith.select %gbad, %g, %enoent : i64
      %x = scf.if %found -> (i64) {
        %y = scf.if %iscol -> (i64) {
          %size = layout.load %head, @ohead::@size : !llvm.ptr -> i64
          %csh = func.call @kshift(%kind) : (i64) -> i64
          %csz = arith.shli %c1, %csh : i64
          %cm = arith.subi %csz, %c1 : i64
          %su = arith.addi %size, %cm : i64
          %nch = arith.shrui %su, %csh : i64
          %ab = arith.muli %nch, %pcsz : i64
          %ab8 = arith.addi %ab, %c8 : i64
          %arr = llvm.call @alloc_zeroed(%ab8) : (i64) -> !llvm.ptr
          %na = llvm.icmp "eq" %arr, %z : !llvm.ptr
          %w = scf.if %na -> (i64) {
            scf.yield %enomem : i64
          } else {
            // One lock hold for the records, node reads with it dropped
            // (chunks_paged); the reader epoch keeps deferred addresses
            // valid.
            %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
            %pgsz = layout.size @st_pager
            %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
            llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
            %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
            %le = func.call @chunks_paged(%s, %sh, %pg, %t, %oid, %live, %arr, %c0, %nch) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
            llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
            llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
            %lok = arith.cmpi eq, %le, %c0 : i64
            %v = scf.if %lok -> (i64) {
              llvm.store %arr, %arrp : !llvm.ptr, !llvm.ptr
              scf.yield %nch : i64
            } else {
              llvm.call @free(%arr) : (!llvm.ptr) -> ()
              scf.yield %le : i64
            }
            scf.yield %v : i64
          }
          scf.yield %w : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %y : i64
      } else {
        scf.yield %miss : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  // ---- reads ---------------------------------------------------------------------
  // Reads [off, off + len) given the object's chunk records (values and
  // descriptors already copied) under hint word hint (store/hint.mlir);
  // returns the bytes read.  Several chunks are read as parallel chunk
  // tasks (spec §29.5, the prepare_all pattern): work.parallel_for with
  // grain ceil(nch / @CODEC_PAR), each chunk copying into its own disjoint
  // part of buf and leaving its status in a slot; the result is the first
  // error in chunk order.  One chunk is read in the caller (the cutoff:
  // a lone chunk has nothing to overlap).  Concurrent misses on one extent
  // coalesce in extent.mlir (@XLOAD_BUCKETS).
  func.func private @read_chunks(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %first: i64, %nch: i64, %off: i64, %n: i64, %buf: !llvm.ptr, %hint: i64, %csh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %enomem = arith.constant -12 : i64
    %several = arith.cmpi ugt, %nch, %c1 : i64
    %e = scf.if %several -> (i64) {
      %bytes = arith.muli %nch, %c8 : i64
      %errs = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
      %z = llvm.mlir.zero : !llvm.ptr
      %nomem = llvm.icmp "eq" %errs, %z : !llvm.ptr
      %x = scf.if %nomem -> (i64) {
        scf.yield %enomem : i64
      } else {
        %par = layout.constant @CODEC_PAR
        %pm1 = arith.subi %par, %c1 : i64
        %n1 = arith.addi %nch, %pm1 : i64
        %grain = arith.divui %n1, %par : i64
        work.parallel_for %c0 to %nch grain %grain {
        ^bb0(%i: i64):
          %ei = func.call @read_one(%s, %shard, %arr, %first, %i, %off, %n, %buf, %hint, %csh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %ei, %ep : i64, !llvm.ptr
          work.parallel_yield
        }
        %fe = scf.for %i = %c0 to %nch step %c1 iter_args(%err = %c0) -> (i64) : i64 {
          %ep = llvm.getelementptr %errs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %ei = llvm.load %ep : !llvm.ptr -> i64
          %none = arith.cmpi eq, %err, %c0 : i64
          %e2 = arith.select %none, %ei, %err : i64
          scf.yield %e2 : i64
        }
        llvm.call @free(%errs) : (!llvm.ptr) -> ()
        scf.yield %fe : i64
      }
      scf.yield %x : i64
    } else {
      %y = scf.for %i = %c0 to %nch step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %ei = func.call @read_one(%s, %shard, %arr, %first, %i, %off, %n, %buf, %hint, %csh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %ei : i64
      }
      scf.yield %y : i64
    }
    %ok2 = arith.cmpi eq, %e, %c0 : i64
    %r = arith.select %ok2, %n, %e : i64
    return %r : i64
  }
  // Reads the part of [off, off + n) in chunk record i into buf: 0 | err.
  func.func private @read_one(%s: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %first: i64, %i: i64, %off: i64, %n: i64, %buf: !llvm.ptr, %hint: i64, %csh: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %csz = arith.shli %c1, %csh : i64
    %z8 = arith.constant 0 : i8
    %enomem = arith.constant -12 : i64
    %end = arith.addi %off, %n : i64
    %pcsz = layout.size @pc
    %pco = arith.muli %i, %pcsz : i64
    %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c = arith.addi %first, %i : i64
    %cbase = arith.shli %c, %csh : i64
    %lo0 = arith.maxui %off, %cbase : i64
    %cend = arith.addi %cbase, %csz : i64
    %hi0 = arith.minui %end, %cend : i64
    %lo = arith.subi %lo0, %cbase : i64
    %hi = arith.subi %hi0, %cbase : i64
    %bo = arith.subi %lo0, %off : i64
    %dst = llvm.getelementptr %buf[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %cnt = arith.subi %hi, %lo : i64
    %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
    %hv0 = arith.cmpi ne, %had, %c0 : i64
    // A chunk a run read served (read_runs) is done.
    %pk = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
    %ksv = layout.constant @PC_SERVED
    %served = arith.cmpi eq, %pk, %ksv : i64
    %t1 = arith.constant true
    %todo = arith.xori %served, %t1 : i1
    %hv = arith.andi %hv0, %todo : i1
    %unread = arith.xori %hv0, %t1 : i1
    %e3 = scf.if %hv -> (i64) {
      %delta_v = layout.addr %pc, @pc::@val : !llvm.ptr
      %delta = layout.load %delta_v, @chunk_val::@delta : !llvm.ptr -> i64
      %pcv = layout.addr %pc, @pc::@val : !llvm.ptr
      %llen = func.call @v_llen(%pcv) : (!llvm.ptr) -> i64
      %nodelta = arith.cmpi eq, %delta, %c0 : i64
      %e4 = scf.if %nodelta -> (i64) {
        %m = arith.minui %hi, %llen : i64
        %some = arith.cmpi ult, %lo, %m : i64
        %e5 = scf.if %some -> (i64) {
          %base_v = layout.addr %pc, @pc::@val : !llvm.ptr
          %base = layout.load %base_v, @chunk_val::@base : !llvm.ptr -> i64
          %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
          %rl = arith.subi %m, %lo : i64
          %x = llvm.call @extent_read(%s, %shard, %base, %bd, %lo, %rl, %dst, %hint) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %c0 : i64
        }
        %zs = arith.maxui %lo, %m : i64
        %zn = arith.subi %hi, %zs : i64
        %zo = arith.subi %zs, %lo : i64
        %zp = llvm.getelementptr %dst[%zo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %mm = llvm.call @memset(%zp, %z8, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
        scf.yield %e5 : i64
      } else {
        %cb = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
        %nb_z = llvm.mlir.zero : !llvm.ptr
        %nb = llvm.icmp "eq" %cb, %nb_z : !llvm.ptr
        %e5 = scf.if %nb -> (i64) {
          scf.yield %enomem : i64
        } else {
          %kn = layout.constant @HINTW_NOCACHE
          %nc = arith.andi %hint, %kn : i64
          %tp = arith.cmpi eq, %nc, %c0 : i64
          %l = func.call @load_chunk(%s, %shard, %pc, %cb, %tp, %csz) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1, i64) -> i64
          %sp = llvm.getelementptr %cb[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %mm = llvm.call @memcpy(%dst, %sp, %cnt) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @free(%cb) : (!llvm.ptr) -> ()
          scf.yield %l : i64
        }
        scf.yield %e5 : i64
      }
      scf.yield %e4 : i64
    } else {
      // A chunk never written reads as zeros; a served one is done.
      scf.if %unread {
        %mm = llvm.call @memset(%dst, %z8, %cnt) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      }
      scf.yield %c0 : i64
    }
    return %e3 : i64
  }
  // ---- run reads -----------------------------------------------------------------
  // Contiguous large objects are read as runs (spec §12.2: "contiguous large
  // objects can use run descriptors"): chunks whose base extents lie back
  // to back on the device (each starting where the previous one ends, or at
  // the next 4 KiB boundary, as large writes place them, objw_direct) form a
  // run descriptor {first chunk, chunks, device span} built from the chunk
  // records the read already copied; the run is read with one device
  // request and every chunk is verified against its own descriptor's
  // CRC32C (the per-chunk CRC layout: each chunk keeps its extent, so
  // relocation, sharing, snapshots and repair stay per chunk and nothing
  // is persisted twice, the GogetaFS lesson of store/cdc.mlir), decoded,
  // cached and copied out.  Eligible: a chunk with a base extent and no
  // delta, not inline, not composite, not cached already (a cache probe of
  // zero bytes).  A chunk whose bytes fail their CRC, or a run whose read
  // fails, is left to the per-chunk path (read_chunks), which reads the
  // second copy.  Runs are at most @RUN_SPAN_MAX bytes.  Served chunk
  // records get @pc::@kind @PC_SERVED.
  // Run eligibility of chunk record pc: base extent location and stored
  // length, or (0, 0).
  func.func private @run_ext(%s: !llvm.ptr, %shard: i64, %pc: !llvm.ptr, %probe: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
    %pv = layout.addr %pc, @pc::@val : !llvm.ptr
    %base = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %pv, @chunk_val::@delta : !llvm.ptr -> i64
    %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
    %h1 = arith.cmpi ne, %had, %c0 : i64
    %h2 = arith.cmpi ne, %base, %c0 : i64
    %h3 = arith.cmpi eq, %delta, %c0 : i64
    %h12 = arith.andi %h1, %h2 : i1
    %h = arith.andi %h12, %h3 : i1
    %r:2 = scf.if %h -> (i64, i64) {
      %inl = llvm.call @ext_inline(%bd) : (!llvm.ptr) -> i1
      %comp = llvm.call @ext_composite(%bd) : (!llvm.ptr) -> i1
      %special = arith.ori %inl, %comp : i1
      %x:2 = scf.if %special -> (i64, i64) {
        scf.yield %c0, %c0 : i64, i64
      } else {
        %key = llvm.call @st_cache_key(%s, %shard, %base) : (!llvm.ptr, i64, i64) -> i64
        %hit = llvm.call @cache_get(%key, %probe, %c0, %c0) : (i64, !llvm.ptr, i64, i64) -> i64
        %cached = arith.cmpi sge, %hit, %c0 : i64
        %lba = layout.load %bd, @extent::@lba : !llvm.ptr -> i64
        %sz = layout.load %bd, @extent::@sizes : !llvm.ptr -> i64
        %sl = arith.andi %sz, %m32 : i64
        %a = arith.select %cached, %c0, %lba : i64
        %l = arith.select %cached, %c0, %sl : i64
        scf.yield %a, %l : i64, i64
      }
      scf.yield %x#0, %x#1 : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    return %r#0, %r#1 : i64, i64
  }
  // Serves chunk records [i, j) of a run spanning [lo, hi) on the device.
  // Returns the chunks served (0 when the read failed).
  func.func private @run_serve(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %i: i64, %j: i64, %lo: i64, %hi: i64, %first: i64, %off: i64, %n: i64, %buf: !llvm.ptr, %csh: i64, %hint: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32 = arith.constant 32 : i64
    %m32 = arith.constant 4294967295 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    %span = arith.subi %hi, %lo : i64
    %csz = arith.shli %c1, %csh : i64
    %kn = layout.constant @HINTW_NOCACHE
    %ncb = arith.andi %hint, %kn : i64
    %put = arith.cmpi eq, %ncb, %c0 : i64
    %rb = llvm.call @alloc(%span) : (i64) -> !llvm.ptr
    %nomem = llvm.icmp "eq" %rb, %null : !llvm.ptr
    %r = scf.if %nomem -> (i64) {
      scf.yield %c0 : i64
    } else {
      %rd = llvm.call @st_read(%s, %lo, %rb, %span, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %rdok = arith.cmpi eq, %rd, %c0 : i64
      %served = scf.if %rdok -> (i64) {
        %end = arith.addi %off, %n : i64
        // The run's chunks decode as parallel chunk tasks (grain
        // ceil(chunks / @CODEC_PAR)); each verifies, decodes, caches and
        // copies out only its own chunk, so the served count is a sum.
        %par = layout.constant @CODEC_PAR
        %pm1 = arith.subi %par, %c1 : i64
        %nk = arith.subi %j, %i : i64
        %nk1 = arith.addi %nk, %pm1 : i64
        %grain = arith.divui %nk1, %par : i64
        %put64 = arith.extui %put : i1 to i64
        %cnt = work.parallel_reduce addi %i to %j grain %grain {
        ^bb0(%k: i64):
          %pcsz = layout.size @pc
          %pco = arith.muli %k, %pcsz : i64
          %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
          %lba = layout.load %bd, @extent::@lba : !llvm.ptr -> i64
          %sz = layout.load %bd, @extent::@sizes : !llvm.ptr -> i64
          %sl = arith.andi %sz, %m32 : i64
          %llen = arith.shrui %sz, %c32 : i64
          %cw = layout.load %bd, @extent::@codec : !llvm.ptr -> i64
          %codec = arith.andi %cw, %m32 : i64
          %want = arith.shrui %cw, %c32 : i64
          %ro = arith.subi %lba, %lo : i64
          %sp = llvm.getelementptr %rb[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %got = func.call @crc(%sp, %sl) : (!llvm.ptr, i64) -> i64
          %crcok = arith.cmpi eq, %got, %want : i64
          // Each chunk is decoded into its own referenced buffer, which
          // becomes resident as it is (cache_put_ref) unless the read is
          // a streaming one (@HINTW_NOCACHE).
          %cb = llvm.call @cache_ref_alloc(%llen) : (i64) -> !llvm.ptr
          %hasb = llvm.icmp "ne" %cb, %null : !llvm.ptr
          %dec = arith.andi %crcok, %hasb : i1
          %d = scf.if %dec -> (i64) {
            %x = llvm.call @extent_unpack(%s, %codec, %sp, %sl, %cb, %llen) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          } else {
            %ebad = arith.constant -74 : i64
            scf.yield %ebad : i64
          }
          %dok = arith.cmpi eq, %d, %c0 : i64
          scf.if %dok {
            %pv = layout.addr %pc, @pc::@val : !llvm.ptr
            %base = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
            %key = llvm.call @st_cache_key(%s, %shard, %base) : (!llvm.ptr, i64, i64) -> i64
            %putk = arith.trunci %put64 : i64 to i1
            scf.if %putk {
              %f0 = layout.load %bd, @extent::@fp[%c0] : !llvm.ptr -> i64
              %f1 = layout.load %bd, @extent::@fp[%c1] : !llvm.ptr -> i64
              %p = llvm.call @cache_put_ref(%key, %cb, %f0, %f1, %hint) : (i64, !llvm.ptr, i64, i64, i64) -> i64
            }
            // The part of [off, off + n) in this chunk, zeros past llen.
            %c = arith.addi %first, %k : i64
            %cbase = arith.shli %c, %csh : i64
            %lo0 = arith.maxui %off, %cbase : i64
            %cend = arith.addi %cbase, %csz : i64
            %hi0 = arith.minui %end, %cend : i64
            %clo = arith.subi %lo0, %cbase : i64
            %chi = arith.subi %hi0, %cbase : i64
            %bo = arith.subi %lo0, %off : i64
            %dst = llvm.getelementptr %buf[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %m = arith.minui %chi, %llen : i64
            %some = arith.cmpi ult, %clo, %m : i64
            scf.if %some {
              %sp2 = llvm.getelementptr %cb[%clo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %rl = arith.subi %m, %clo : i64
              %mc = llvm.call @memcpy(%dst, %sp2, %rl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            }
            %zs = arith.maxui %clo, %m : i64
            %zn = arith.subi %chi, %zs : i64
            %zo = arith.subi %zs, %clo : i64
            %zp = llvm.getelementptr %dst[%zo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %mz = llvm.call @memset(%zp, %z8, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
            %ksv = layout.constant @PC_SERVED
            layout.store %ksv, %pc, @pc::@kind : i64, !llvm.ptr
          }
          scf.if %hasb {
            llvm.call @cache_release(%cb) : (!llvm.ptr) -> ()
          }
          %one = arith.extui %dok : i1 to i64
          work.reduce_yield %one
        }
        %kr = layout.constant @SHST_RUN_READS
        func.call @stat_inc(%sh, %kr) : (!llvm.ptr, i64) -> ()
        %kc = layout.constant @SHST_RUN_CHUNKS
        %sa = layout.addr %sh, @shard::@stats[%kc] : !llvm.ptr
        %so = llvm.atomicrmw add %sa, %cnt monotonic : !llvm.ptr, i64
        scf.yield %cnt : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @free(%rb) : (!llvm.ptr) -> ()
      scf.yield %served : i64
    }
    return %r : i64
  }
  // Finds the runs among chunk records [0, nch) (one serial O(nch) scan
  // into a run list) and serves them: two or more runs as a blocking
  // parallel loop (its iterations wait for the device first, so the
  // runtime forks eagerly, sched/pfor.mlir), at most @RUN_PAR units of
  // consecutive runs, so
  // their device reads overlap each other and the previous runs' decodes
  // (each run_serve decodes its own chunks in parallel as well); one run
  // in the caller.  Runs touch disjoint chunk records and output bytes.
  func.func private @read_runs(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %first: i64, %nch: i64, %off: i64, %n: i64, %buf: !llvm.ptr, %csh: i64, %hint: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c4095 = arith.constant 4095 : i64
    %cm4096 = arith.constant -4096 : i64
    %pcsz = layout.size @pc
    %smax = layout.constant @RUN_SPAN_MAX
    %probe = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // Run k: {first record, end record, device lo, device hi} (a run has
    // at least two chunks, so at most nch / 2 runs).
    %maxr0 = arith.divui %nch, %c2 : i64
    %maxr = arith.maxui %maxr0, %c1 : i64
    %rbytes0 = arith.muli %maxr, %c4 : i64
    %rbytes = arith.muli %rbytes0, %c8 : i64
    %runs = llvm.call @alloc(%rbytes) : (i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nomem = llvm.icmp "eq" %runs, %null : !llvm.ptr
    // Without memory for the list the chunks take the per-chunk path.
    scf.if %nomem {
    } else {
      %w:2 = scf.while (%i = %c0, %nr = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %i, %nch : i64
        scf.condition(%more) %i, %nr : i64, i64
      } do {
      ^bb0(%i0: i64, %nr0: i64):
        %pco = arith.muli %i0, %pcsz : i64
        %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %e:2 = func.call @run_ext(%s, %shard, %pc, %probe) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
        %elig = arith.cmpi ne, %e#1, %c0 : i64
        %next:2 = scf.if %elig -> (i64, i64) {
          // Extend while the next chunk starts where this one ends (or at
          // the next 4 KiB boundary) in the same segment and the span
          // stays bounded: st_read serves one segment (its RAM image or
          // the disk), and adjacent segments are adjacent on the disk.
          %i1 = arith.addi %i0, %c1 : i64
          %end0 = arith.addi %e#0, %e#1 : i64
          %seg0 = llvm.call @st_seg_of(%e#0) : (i64) -> i64
          %t = arith.constant true
          %x:3 = scf.while (%j = %i1, %end = %end0, %go = %t) : (i64, i64, i1) -> (i64, i64, i1) {
            %in = arith.cmpi ult, %j, %nch : i64
            %c = arith.andi %in, %go : i1
            scf.condition(%c) %j, %end, %go : i64, i64, i1
          } do {
          ^bb0(%j0: i64, %end1: i64, %g0: i1):
            %pjo = arith.muli %j0, %pcsz : i64
            %pj = llvm.getelementptr %arr[%pjo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %f:2 = func.call @run_ext(%s, %shard, %pj, %probe) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> (i64, i64)
            %ok0 = arith.cmpi ne, %f#1, %c0 : i64
            %eu = arith.addi %end1, %c4095 : i64
            %ea = arith.andi %eu, %cm4096 : i64
            %adj1 = arith.cmpi eq, %f#0, %end1 : i64
            %adj2 = arith.cmpi eq, %f#0, %ea : i64
            %adj = arith.ori %adj1, %adj2 : i1
            %nend = arith.addi %f#0, %f#1 : i64
            %span = arith.subi %nend, %e#0 : i64
            %fits0 = arith.cmpi ule, %span, %smax : i64
            %segj = llvm.call @st_seg_of(%f#0) : (i64) -> i64
            %sameseg = arith.cmpi eq, %segj, %seg0 : i64
            %fits = arith.andi %fits0, %sameseg : i1
            %ok1 = arith.andi %ok0, %adj : i1
            %ok = arith.andi %ok1, %fits : i1
            %j1 = arith.addi %j0, %c1 : i64
            %jn = arith.select %ok, %j1, %j0 : i64
            %en = arith.select %ok, %nend, %end1 : i64
            scf.yield %jn, %en, %ok : i64, i64, i1
          }
          %cnt = arith.subi %x#0, %i0 : i64
          %isrun = arith.cmpi uge, %cnt, %c2 : i64
          %nr1 = scf.if %isrun -> (i64) {
            %ro = arith.muli %nr0, %c4 : i64
            %r0 = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %i0, %r0 : i64, !llvm.ptr
            %r1 = llvm.getelementptr %r0[1] : (!llvm.ptr) -> !llvm.ptr, i64
            llvm.store %x#0, %r1 : i64, !llvm.ptr
            %r2 = llvm.getelementptr %r0[2] : (!llvm.ptr) -> !llvm.ptr, i64
            llvm.store %e#0, %r2 : i64, !llvm.ptr
            %r3 = llvm.getelementptr %r0[3] : (!llvm.ptr) -> !llvm.ptr, i64
            llvm.store %x#1, %r3 : i64, !llvm.ptr
            %nr2 = arith.addi %nr0, %c1 : i64
            scf.yield %nr2 : i64
          } else {
            scf.yield %nr0 : i64
          }
          scf.yield %x#0, %nr1 : i64, i64
        } else {
          %i1 = arith.addi %i0, %c1 : i64
          scf.yield %i1, %nr0 : i64, i64
        }
        scf.yield %next#0, %next#1 : i64, i64
      }
      %rpar = layout.constant @RUN_PAR
      %pm1 = arith.subi %rpar, %c1 : i64
      %nr1 = arith.addi %w#1, %pm1 : i64
      %grain0 = arith.divui %nr1, %rpar : i64
      %grain = arith.maxui %grain0, %c1 : i64
      %many = arith.cmpi uge, %w#1, %c2 : i64
      scf.if %many {
        work.parallel_for %c0 to %w#1 grain %grain class io blocking {
        ^bb0(%k: i64):
          func.call @serve_run_k(%s, %sh, %shard, %arr, %runs, %k, %first, %off, %n, %buf, %csh, %hint) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %k = %c0 to %w#1 step %c1 : i64 {
          func.call @serve_run_k(%s, %sh, %shard, %arr, %runs, %k, %first, %off, %n, %buf, %csh, %hint) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
        }
      }
      llvm.call @free(%runs) : (!llvm.ptr) -> ()
    }
    return
  }
  // Serves run k of the run list (read_runs).
  func.func private @serve_run_k(%s: !llvm.ptr, %sh: !llvm.ptr, %shard: i64, %arr: !llvm.ptr, %runs: !llvm.ptr, %k: i64, %first: i64, %off: i64, %n: i64, %buf: !llvm.ptr, %csh: i64, %hint: i64) {
    %c4 = arith.constant 4 : i64
    %ro = arith.muli %k, %c4 : i64
    %r0 = llvm.getelementptr %runs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %i = llvm.load %r0 : !llvm.ptr -> i64
    %r1 = llvm.getelementptr %r0[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %j = llvm.load %r1 : !llvm.ptr -> i64
    %r2 = llvm.getelementptr %r0[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %lo = llvm.load %r2 : !llvm.ptr -> i64
    %r3 = llvm.getelementptr %r0[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %hi = llvm.load %r3 : !llvm.ptr -> i64
    %sv = func.call @run_serve(%s, %sh, %shard, %arr, %i, %j, %lo, %hi, %first, %off, %n, %buf, %csh, %hint) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
    return
  }

  // Common read of object oid as of epoch `at` (-1: the live version).  The
  // head and chunk values are copied under the shard lock, the extents read
  // outside it (inside the reader epoch).  The object's application hints
  // (store/hint.mlir) steer caching; a live read of an object with a
  // prefetch hint starts loading the chunks after the last one read.
  func.func private @read_obj(%s: !llvm.ptr, %sh: !llvm.ptr, %at: i64, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %cm1r = arith.constant -1 : i64
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %pcsz = layout.size @pc
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %shard = arith.shrui %oid, %c56 : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    // Node reads of both locked sections happen with the lock dropped
    // (store/store_log.mlir pager): the reader epoch held from here on
    // keeps every deferred node address valid.
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %hf = func.call @head_at_paged(%sh, %pg, %oid, %at, %hv) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %livex = arith.constant -1 : i64
    %islive = arith.cmpi eq, %at, %livex : i64
    scf.if %islive {
      %zr = llvm.mlir.zero : !llvm.ptr
      %nt = llvm.call @st_head_note(%sh, %oid, %c0, %zr) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    }
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %found = arith.cmpi sgt, %hf, %c0 : i64
    %hbad = arith.cmpi slt, %hf, %c0 : i64
    %miss = arith.select %hbad, %hf, %enoent : i64
    %r = scf.if %found -> (i64) {
      %kind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %ktyp = func.call @ktype(%kind) : (i64) -> i64
      %isobj = arith.cmpi eq, %ktyp, %c0 : i64
      %csh = func.call @kshift(%kind) : (i64) -> i64
      %r0 = scf.if %isobj -> (i64) {
        %size = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
        %past = arith.cmpi uge, %off, %size : i64
        %rem = arith.subi %size, %off : i64
        %n0 = arith.minui %len, %rem : i64
        %n = arith.select %past, %c0, %n0 : i64
        %some = arith.cmpi ne, %n, %c0 : i64
        %r1 = scf.if %some -> (i64) {
          %first = arith.shrui %off, %csh : i64
          %end = arith.addi %off, %n : i64
          %endm1 = arith.subi %end, %c1 : i64
          %last = arith.shrui %endm1, %csh : i64
          %sp = arith.subi %last, %first : i64
          %nch = arith.addi %sp, %c1 : i64
          %bytes = arith.muli %nch, %pcsz : i64
          %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
          %na_z = llvm.mlir.zero : !llvm.ptr
          %na = llvm.icmp "eq" %arr, %na_z : !llvm.ptr
          %r2 = scf.if %na -> (i64) {
            scf.yield %enomem : i64
          } else {
            %le = func.call @chunks_paged(%s, %sh, %pg, %t, %oid, %at, %arr, %first, %nch) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
            %lok = arith.cmpi eq, %le, %c0 : i64
            %x = scf.if %lok -> (i64) {
              %hint = llvm.call @st_hint_word(%s, %oid) : (!llvm.ptr, i64) -> i64
              func.call @read_runs(%s, %sh, %shard, %arr, %first, %nch, %off, %n, %buf, %csh, %hint) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> ()
              %y = func.call @read_chunks(%s, %shard, %arr, %first, %nch, %off, %n, %buf, %hint, %csh) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64, i64) -> i64
              func.call @maybe_prefetch(%s, %oid, %hint, %last, %islive) : (!llvm.ptr, i64, i64, i64, i1) -> ()
              scf.yield %y : i64
            } else {
              scf.yield %le : i64
            }
            llvm.call @free(%arr) : (!llvm.ptr) -> ()
            scf.yield %x : i64
          }
          scf.yield %r2 : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %r1 : i64
      } else {
        scf.yield %einval : i64
      }
      scf.yield %r0 : i64
    } else {
      scf.yield %miss : i64
    }
    llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    return %r : i64
  }
  // ---- read-only sections through st_paged (store/store_log.mlir) -------
  // Each runs under the shard lock with device node reads deferred: the
  // node is read with the lock dropped and the section run again.  The
  // context is a small word array on the caller's stack.
  func.func private @cx_ptr(%cx: !llvm.ptr, %k: i64) -> !llvm.ptr {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %p = llvm.load %a : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @cx_word(%cx: !llvm.ptr, %k: i64) -> i64 {
    %a = llvm.getelementptr %cx[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  // {sh, oid, out}: the live head (st_head_get).
  func.func private @pg_head(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sh = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %oid = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %out = func.call @cx_ptr(%cx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %g = llvm.call @st_head_get(%sh, %oid, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %g : i64
  }
  // st_head_get of a live object in its own paged section: 1 | 0 | -errno.
  func.func private @head_paged(%sh: !llvm.ptr, %oid: i64, %out: !llvm.ptr) -> i64 {
    %c3 = arith.constant 3 : i64
    %cx = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    llvm.store %sh, %cx : !llvm.ptr, !llvm.ptr
    %a1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %oid, %a1 : i64, !llvm.ptr
    %a2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %out, %a2 : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @pg_head
    %r = llvm.call @st_paged(%sh, %fp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // {tree, start}: next_in_shard.
  func.func private @pg_next(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %start = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %id = func.call @next_in_shard(%t, %start) : (!llvm.ptr, i64) -> i64
    return %id : i64
  }
  // {sh, tree, oid, k1, pc}: live chunk record k1 - 1 of oid into pc (value
  // and extent descriptors): 1 found | 0 none | -errno.
  func.func private @pg_chunk(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c24 = arith.constant 24 : i64
    %live = arith.constant -1 : i64
    %sh = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %t = func.call @cx_ptr(%cx, %c1) : (!llvm.ptr, i64) -> !llvm.ptr
    %oid = func.call @cx_word(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %k1 = func.call @cx_word(%cx, %c3) : (!llvm.ptr, i64) -> i64
    %pc = func.call @cx_ptr(%cx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
    %vp = layout.addr %pc, @pc::@val : !llvm.ptr
    %g = llvm.call @sv_get(%t, %oid, %k1, %live, %c24, %vp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %had = arith.cmpi sgt, %g, %c0 : i64
    %r = scf.if %had -> (i64) {
      %y = func.call @get_descs(%sh, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
      %ybad = arith.cmpi slt, %y, %c0 : i64
      %v = arith.select %ybad, %y, %c1 : i64
      scf.yield %v : i64
    } else {
      scf.yield %g : i64
    }
    return %r : i64
  }
  func.func private @chunk_paged(%sh: !llvm.ptr, %t: !llvm.ptr, %oid: i64, %k1: i64, %pc: !llvm.ptr) -> i64 {
    %c5 = arith.constant 5 : i64
    %cx = llvm.alloca %c5 x i64 : (i64) -> !llvm.ptr
    llvm.store %sh, %cx : !llvm.ptr, !llvm.ptr
    %a1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %t, %a1 : !llvm.ptr, !llvm.ptr
    %a2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %oid, %a2 : i64, !llvm.ptr
    %a3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %k1, %a3 : i64, !llvm.ptr
    %a4 = llvm.getelementptr %cx[4] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %pc, %a4 : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @pg_chunk
    %r = llvm.call @st_paged(%sh, %fp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // {sh, fp0, cd, cand}: the deduplication candidate of fingerprint fp0
  // (st_fp_find) into cand and, when there is one, its descriptor into
  // cd: st_ext_get's 1 | 0 | -errno.
  func.func private @pg_dedup(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %sh = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %fp0 = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %cd = func.call @cx_ptr(%cx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
    %cand = llvm.call @st_fp_find(%sh, %fp0) : (!llvm.ptr, i64) -> i64
    %a3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cand, %a3 : i64, !llvm.ptr
    %hc = arith.cmpi ne, %cand, %c0 : i64
    %got = scf.if %hc -> (i64) {
      %g = llvm.call @st_ext_get(%sh, %cand, %cd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      scf.yield %c0 : i64
    }
    return %got : i64
  }
  // The deduplication lookup of a prepared chunk in its own paged
  // section (cx: 4 words of the caller's): (st_ext_get's answer, the
  // candidate extent id or 0).
  func.func private @dedup_paged(%sh: !llvm.ptr, %fp0: i64, %cd: !llvm.ptr, %cx: !llvm.ptr) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    llvm.store %sh, %cx : !llvm.ptr, !llvm.ptr
    %a1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fp0, %a1 : i64, !llvm.ptr
    %a2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %cd, %a2 : !llvm.ptr, !llvm.ptr
    %a3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c0, %a3 : i64, !llvm.ptr
    %fp = work.fn_addr @pg_dedup
    %got = llvm.call @st_paged(%sh, %fp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %cand = llvm.load %a3 : !llvm.ptr -> i64
    return %got, %cand : i64, i64
  }

  // ---- write-section read-ahead (store/store_log.mlir header) ----------------
  // A write section (prepare_ex's chunk lookups, objw_check + objw_apply)
  // modifies the trees before its later node reads, so it cannot defer
  // them and restart; instead a read-only pass over the keys it will
  // touch runs first: fn(cx), whose answers are dropped, under the shard
  // lock with device node reads deferred, each deferred node read with
  // the lock dropped (st_pager_fill) and the pass run again, at most
  // @WRA_FILLS times.  The rerun installs the read node in its tree's
  // resident set, so the write section then finds the paths resident; a
  // node still missing (more cold nodes than @WRA_FILLS, or evicted or
  // split since) is read by the write section under the lock as before.
  // Cost when everything is resident: one more lock hold and one lookup
  // per key.  O(@WRA_FILLS) passes of O(keys log n) each.
  func.func private @wra_run(%sh: !llvm.ptr, %fn: !llvm.ptr, %cx: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %fills = layout.constant @WRA_FILLS
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %n = scf.while (%k = %c0) : (i64) -> i64 {
      %v = llvm.call %fn(%cx) : !llvm.ptr, (!llvm.ptr) -> i64
      %m = llvm.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
      %more = arith.cmpi ult, %k, %fills : i64
      %go0 = arith.andi %m, %more : i1
      %go = scf.if %go0 -> (i1) {
        %f = llvm.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %f, %c0 : i64
        scf.yield %fok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %k1 = arith.addi %k, %c1 : i64
      scf.condition(%go) %k1 : i64
    } do {
    ^bb0(%k2: i64):
      scf.yield %k2 : i64
    }
    llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
    return
  }
  // {sh, oid, first, n}: the head and the live chunk records [first,
  // first + n) (at most @WRA_CHUNKS) with their extent descriptors:
  // prepare_ex's lookups.
  func.func private @pg_wkeys(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %live = arith.constant -1 : i64
    %sh = func.call @cx_ptr(%cx, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %oid = func.call @cx_word(%cx, %c1) : (!llvm.ptr, i64) -> i64
    %first = func.call @cx_word(%cx, %c2) : (!llvm.ptr, i64) -> i64
    %n0 = func.call @cx_word(%cx, %c3) : (!llvm.ptr, i64) -> i64
    %maxc = layout.constant @WRA_CHUNKS
    %n = arith.minui %n0, %maxc : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pcsz = layout.size @pc
    %pc = llvm.alloca %pcsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vp = layout.addr %pc, @pc::@val : !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %c = arith.addi %first, %i : i64
      %k1 = arith.addi %c, %c1 : i64
      %f = llvm.call @bpt_get(%t, %oid, %k1, %live, %vp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %had = arith.cmpi sgt, %f, %c0 : i64
      scf.if %had {
        %d = func.call @get_descs(%sh, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
      }
    }
    return %c0 : i64
  }
  func.func private @wra_keys(%sh: !llvm.ptr, %oid: i64, %first: i64, %n: i64) {
    %c4 = arith.constant 4 : i64
    %cx = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    llvm.store %sh, %cx : !llvm.ptr, !llvm.ptr
    %a1 = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %oid, %a1 : i64, !llvm.ptr
    %a2 = llvm.getelementptr %cx[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %first, %a2 : i64, !llvm.ptr
    %a3 = llvm.getelementptr %cx[3] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %n, %a3 : i64, !llvm.ptr
    %fp = work.fn_addr @pg_wkeys
    func.call @wra_run(%sh, %fp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }
  // {plan}: the keys objw_check and objw_apply touch: the head, each
  // chunk record (at most @WRA_CHUNKS), the extent table's insertion
  // point (the next extent id), the @FP_IDX entry of each new chunk's
  // fingerprint (sidx_put_locked), a shared duplicate's descriptor and
  // the replaced chunk's descriptors with their @FP_IDX entry (dropped
  // with the last reference).
  func.func private @pg_wplan(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %live = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %plan = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %oid = layout.load %plan, @objw_plan::@oid : !llvm.ptr -> i64
    %n0 = layout.load %plan, @objw_plan::@nchunks : !llvm.ptr -> i64
    %maxc = layout.constant @WRA_CHUNKS
    %n = arith.minui %n0, %maxc : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
    %next = layout.load %ws, @shard_state::@next_ext : !llvm.ptr -> i64
    %esz = layout.size @extent
    %ed = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ge = llvm.call @st_ext_get(%sh, %next, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ti = layout.constant @TREE_SIDX
    %ts = layout.addr %sh, @shard::@trees[%ti] : !llvm.ptr
    %kfi = layout.constant @FP_IDX
    %key = llvm.alloca %c3 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cvsz = layout.size @chunk_val
    %cv = llvm.alloca %cvsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pc = func.call @pc_at(%plan, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %c = layout.load %pc, @pc::@chunk : !llvm.ptr -> i64
      %k1 = arith.addi %c, %c1 : i64
      %f = llvm.call @bpt_get(%t, %oid, %k1, %live, %cv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %kind = layout.load %pc, @pc::@kind : !llvm.ptr -> i64
      %isnew = arith.cmpi eq, %kind, %c1 : i64
      %fp0 = layout.load %pc, @pc::@fp0 : !llvm.ptr -> i64
      %hasfp = arith.cmpi ne, %fp0, %c0 : i64
      %index = arith.andi %isnew, %hasfp : i1
      scf.if %index {
        %x = llvm.call @bpt_first_ge(%ts, %kfi, %fp0, %c0, %key, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      }
      %isdup = arith.cmpi eq, %kind, %c3 : i64
      scf.if %isdup {
        %dup = layout.load %pc, @pc::@dup : !llvm.ptr -> i64
        %x = llvm.call @st_ext_get(%sh, %dup, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      }
      %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
      %hadv = arith.cmpi ne, %had, %c0 : i64
      scf.if %hadv {
        %pv = layout.addr %pc, @pc::@val : !llvm.ptr
        %base = layout.load %pv, @chunk_val::@base : !llvm.ptr -> i64
        %delta = layout.load %pv, @chunk_val::@delta : !llvm.ptr -> i64
        %hb = arith.cmpi ne, %base, %c0 : i64
        scf.if %hb {
          %x = llvm.call @st_ext_get(%sh, %base, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
          %ofp = layout.load %bd, @extent::@fp[%c0] : !llvm.ptr -> i64
          %hofp = arith.cmpi ne, %ofp, %c0 : i64
          scf.if %hofp {
            %y = llvm.call @bpt_first_ge(%ts, %kfi, %ofp, %base, %key, %null) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
          }
        }
        %hd = arith.cmpi ne, %delta, %c0 : i64
        scf.if %hd {
          %x = llvm.call @st_ext_get(%sh, %delta, %ed) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        }
      }
    }
    return %c0 : i64
  }
  func.func @objw_readahead(%plan: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %sh = layout.load %plan, @objw_plan::@shard : !llvm.ptr -> !llvm.ptr
    %cx = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    llvm.store %plan, %cx : !llvm.ptr, !llvm.ptr
    %fp = work.fn_addr @pg_wplan
    func.call @wra_run(%sh, %fp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    return
  }

  // head_at inside a pager section (shard lock held, pg begun or not):
  // retried after each node the lookup had to read, which is read with the
  // lock dropped.  1 | 0 | -errno.
  func.func private @head_at_paged(%sh: !llvm.ptr, %pg: !llvm.ptr, %oid: i64, %at: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t = arith.constant true
    llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %r = scf.while (%again = %t) : (i1) -> i64 {
      %g = func.call @head_at(%sh, %oid, %at, %out) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %m = llvm.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
      %res:2 = scf.if %m -> (i1, i64) {
        %f = llvm.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
        %fok = arith.cmpi eq, %f, %c0 : i64
        scf.yield %fok, %f : i1, i64
      } else {
        %f = arith.constant false
        scf.yield %f, %g : i1, i64
      }
      scf.condition(%res#0) %res#1 : i64
    } do {
    ^bb0(%x: i64):
      scf.yield %t : i1
    }
    llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // One chunk record of read_obj: chunk first + i of oid as of `at` (value
  // and extent descriptors) into arr[i] (shard lock held).  0 | -errno.
  func.func private @chunk_lookup(%sh: !llvm.ptr, %t: !llvm.ptr, %oid: i64, %at: i64, %arr: !llvm.ptr, %first: i64, %i: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %pcsz = layout.size @pc
    %pco = arith.muli %i, %pcsz : i64
    %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %c = arith.addi %first, %i : i64
    layout.store %c, %pc, @pc::@chunk : i64, !llvm.ptr
    %k1 = arith.addi %c, %c1 : i64
    %vp = layout.addr %pc, @pc::@val : !llvm.ptr
    %f = llvm.call @sv_get(%t, %oid, %k1, %at, %c24, %vp) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
    %fv = arith.cmpi sgt, %f, %c0 : i64
    %fbad = arith.cmpi slt, %f, %c0 : i64
    %had = arith.extui %fv : i1 to i64
    layout.store %had, %pc, @pc::@had : i64, !llvm.ptr
    %e = scf.if %fv -> (i64) {
      %g = func.call @get_descs(%sh, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      %fe = arith.select %fbad, %f, %c0 : i64
      scf.yield %fe : i64
    }
    return %e : i64
  }
  // The chunk records [0, nch) of read_obj under the shard lock, taken
  // and released here.  A node a lookup must read from the device is read
  // with the lock dropped (pager); afterwards the loop resumes at the same
  // chunk when no tree of the shard changed meanwhile (st_shard_ver), so
  // the records still form one consistent view, and restarts from chunk 0
  // otherwise; after @READ_RESTARTS restarts the remaining reads happen
  // under the lock (progress under a stream of writers).  0 | -errno.
  // O(nch log n) per pass; a resume costs nothing beyond the read.
  func.func private @chunks_paged(%s: !llvm.ptr, %sh: !llvm.ptr, %pg: !llvm.ptr, %t: !llvm.ptr, %oid: i64, %at: i64, %arr: !llvm.ptr, %first: i64, %nch: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %maxr = layout.constant @READ_RESTARTS
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_pager_begin(%sh, %pg, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %v0 = llvm.call @st_shard_ver(%sh) : (!llvm.ptr) -> i64
    %fin:4 = scf.while (%i = %c0, %err = %c0, %ver = %v0, %rs = %c0) : (i64, i64, i64, i64) -> (i64, i64, i64, i64) {
      %more = arith.cmpi ult, %i, %nch : i64
      %ok = arith.cmpi eq, %err, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %err, %ver, %rs : i64, i64, i64, i64
    } do {
    ^bb0(%i0: i64, %e0: i64, %v: i64, %r0: i64):
      %e = func.call @chunk_lookup(%sh, %t, %oid, %at, %arr, %first, %i0) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %m = llvm.call @st_pager_missed(%pg) : (!llvm.ptr) -> i1
      %nx:4 = scf.if %m -> (i64, i64, i64, i64) {
        %f = llvm.call @st_pager_fill(%sh, %pg) : (!llvm.ptr, !llvm.ptr) -> i64
        %v2 = llvm.call @st_shard_ver(%sh) : (!llvm.ptr) -> i64
        %same = arith.cmpi eq, %v2, %v : i64
        %r1 = arith.addi %r0, %c1 : i64
        %rn = arith.select %same, %r0, %r1 : i64
        %in = arith.select %same, %i0, %c0 : i64
        %last = arith.cmpi uge, %rn, %maxr : i64
        scf.if %last {
          llvm.call @st_pager_begin(%sh, %pg, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        }
        scf.yield %in, %f, %v2, %rn : i64, i64, i64, i64
      } else {
        %i1 = arith.addi %i0, %c1 : i64
        scf.yield %i1, %e, %v, %r0 : i64, i64, i64, i64
      }
      scf.yield %nx#0, %nx#1, %nx#2, %nx#3 : i64, i64, i64, i64
    }
    llvm.call @st_pager_end(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    return %fin#1 : i64
  }
  // The head of oid visible at epoch `at` (-1: live, from the resident
  // head table) into out (shard lock held): 1 | 0 | -errno.
  func.func private @head_at(%sh: !llvm.ptr, %oid: i64, %at: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c24 = arith.constant 24 : i64
    %live = arith.constant -1 : i64
    %islive = arith.cmpi eq, %at, %live : i64
    %r = scf.if %islive -> (i64) {
      %g = llvm.call @st_head_get(%sh, %oid, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    } else {
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %g = llvm.call @sv_get(%t, %oid, %c0, %at, %c24, %out) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
      scf.yield %g : i64
    }
    return %r : i64
  }
  // Object size as of epoch `at` (-1: live): size | -ENOENT | -EINVAL.
  func.func private @size_at(%sh: !llvm.ptr, %at: i64, %oid: i64) -> i64 {
    %r:2 = func.call @geom_at(%sh, %at, %oid) : (!llvm.ptr, i64, i64) -> (i64, i64)
    return %r#0 : i64
  }
  // Object size (as size_at) and chunk shift as of epoch `at`.
  func.func private @geom_at(%sh: !llvm.ptr, %at: i64, %oid: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %pgsz = layout.size @st_pager
    %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = func.call @head_at_paged(%sh, %pg, %oid, %at, %hv) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
    llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
    %f = arith.cmpi sgt, %g, %c0 : i64
    %kind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %ktyp = func.call @ktype(%kind) : (i64) -> i64
    %isobj = arith.cmpi eq, %ktyp, %c0 : i64
    %sz = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
    %v = arith.select %isobj, %sz, %einval : i64
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %miss = arith.select %gbad, %g, %enoent : i64
    %r = arith.select %f, %v, %miss : i64
    %csh = func.call @kshift(%kind) : (i64) -> i64
    return %r, %csh : i64, i64
  }
  func.func @obj_read(%s: !llvm.ptr, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = func.call @read_obj(%s, %sh, %cm1, %oid, %off, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @obj_size(%s: !llvm.ptr, %oid: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = func.call @size_at(%sh, %cm1, %oid) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Resolves a snapshot for reading object oid (oid = -1: the source of an
  // object snapshot): epoch >= 1 with the object id in *oid_out, or an
  // error.
  func.func private @snap_target(%s: !llvm.ptr, %snap: i64, %oid: i64, %oid_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %info = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @snap_info(%s, %snap, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %g, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %kind = layout.load %info, @snap_info_out::@kind : !llvm.ptr -> i64
      %ep = layout.load %info, @snap_info_out::@epoch : !llvm.ptr -> i64
      %src = layout.load %info, @snap_info_out::@oid : !llvm.ptr -> i64
      %own = arith.cmpi eq, %oid, %cm1 : i64
      %isobjsnap = arith.cmpi eq, %kind, %c1 : i64
      %want = arith.select %own, %src, %oid : i64
      llvm.store %want, %oid_out : i64, !llvm.ptr
      // An object snapshot reads only its source; a shard or volume
      // snapshot any object it covers (named explicitly).
      %x = scf.if %isobjsnap -> (i64) {
        %samesrc = arith.cmpi eq, %want, %src : i64
        %y = arith.select %samesrc, %ep, %einval : i64
        scf.yield %y : i64
      } else {
        %y = scf.if %own -> (i64) {
          scf.yield %einval : i64
        } else {
          %os = arith.shrui %want, %c56 : i64
          %e = llvm.call @snap_epoch_for(%s, %snap, %os) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %e : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %g : i64
    }
    return %r : i64
  }
  func.func private @read_snap(%s: !llvm.ptr, %snap: i64, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ep = func.call @snap_target(%s, %snap, %oid, %op) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sgt, %ep, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %o = llvm.load %op : !llvm.ptr -> i64
      %sh = func.call @shard_of(%s, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = func.call @read_obj(%s, %sh, %ep, %o, %off, %buf, %len) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %ep : i64
    }
    return %r : i64
  }
  func.func @snap_read(%s: !llvm.ptr, %snap: i64, %oid: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %isown = arith.cmpi eq, %oid, %cm1 : i64
    %r = scf.if %isown -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = func.call @read_snap(%s, %snap, %oid, %off, %buf, %len) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  func.func @obj_snapshot_read(%s: !llvm.ptr, %snap: i64, %off: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %cm1 = arith.constant -1 : i64
    %r = func.call @read_snap(%s, %snap, %cm1, %off, %buf, %len) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func @obj_snapshot_size(%s: !llvm.ptr, %snap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %op = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ep = func.call @snap_target(%s, %snap, %cm1, %op) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi sgt, %ep, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %o = llvm.load %op : !llvm.ptr -> i64
      %sh = func.call @shard_of(%s, %o) : (!llvm.ptr, i64) -> !llvm.ptr
      %x = func.call @size_at(%sh, %ep, %o) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %ep : i64
    }
    return %r : i64
  }

  // Smallest live object id >= start in one shard's tree (shard lock held),
  // or -ENOENT | -errno.  Probes (cur, 0, live): a hit on a live object head is the
  // answer; otherwise skip to the next id that may have one.
  func.func private @next_in_shard(%t: !llvm.ptr, %start: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %key = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
    %val = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    // state: 0 searching, 1 found, 2 none
    %res:3 = scf.while (%cur = %start, %state = %c0, %id = %enoent) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi eq, %state, %c0 : i64
      scf.condition(%go) %cur, %state, %id : i64, i64, i64
    } do {
    ^bb0(%cu: i64, %st0: i64, %id0: i64):
      %g = llvm.call @bpt_first_ge(%t, %cu, %c0, %live, %key, %val) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %hit = arith.cmpi sgt, %g, %c0 : i64
      %k0 = layout.load %key, @okey::@k0 : !llvm.ptr -> i64
      %k1 = layout.load %key, @okey::@k1 : !llvm.ptr -> i64
      %k2 = layout.load %key, @okey::@death : !llvm.ptr -> i64
      %kind = layout.load %val, @ohead::@kind : !llvm.ptr -> i64
      %ishead = arith.cmpi eq, %k1, %c0 : i64
      %islive = arith.cmpi eq, %k2, %live : i64
      %ktyp = func.call @ktype(%kind) : (i64) -> i64
      %isobj = arith.cmpi eq, %ktyp, %c0 : i64
      %lh = arith.andi %ishead, %islive : i1
      %good0 = arith.andi %lh, %isobj : i1
      %good = arith.andi %good0, %hit : i1
      // A history head of a later id: probe that id's live head next.
      %later = arith.cmpi ne, %k0, %cu : i64
      %hist = arith.andi %ishead, %later : i1
      %k0n = arith.addi %k0, %c1 : i64
      %next = arith.select %hist, %k0, %k0n : i64
      %wrap = arith.cmpi eq, %k0n, %c0 : i64
      %tr = arith.constant true
      %nohit = arith.xori %hit, %tr : i1
      %nohist = arith.xori %hist, %tr : i1
      %wrapped = arith.andi %wrap, %nohist : i1
      %none = arith.ori %nohit, %wrapped : i1
      %st1 = arith.select %none, %c2, %c0 : i64
      %st2 = arith.select %good, %c1, %st1 : i64
      %id1 = arith.select %good, %k0, %id0 : i64
      // An unreadable node ends the search with its error.
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %st3 = arith.select %gbad, %c2, %st2 : i64
      %id2 = arith.select %gbad, %g, %id1 : i64
      scf.yield %next, %st3, %id2 : i64, i64, i64
    }
    return %res#2 : i64
  }
  func.func @obj_next(%s: !llvm.ptr, %from: i64, %idout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %enoent = arith.constant -2 : i64
    %nsh = llvm.call @store_shards(%s) : (!llvm.ptr) -> i64
    %first = arith.shrui %from, %c56 : i64
    // Shards from the one holding `from` upwards until one has a live
    // object at or after the start.
    %res:2 = scf.while (%shard = %first, %r = %enoent) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %shard, %nsh : i64
      %notyet = arith.cmpi eq, %r, %enoent : i64
      %go = arith.andi %more, %notyet : i1
      scf.condition(%go) %shard, %r : i64, i64
    } do {
    ^bb0(%sh_i: i64, %r0: i64):
      %base = arith.shli %sh_i, %c56 : i64
      %isfirst = arith.cmpi eq, %sh_i, %first : i64
      %start = arith.select %isfirst, %from, %base : i64
      %sh = layout.load %s, @store::@shards[%sh_i] : !llvm.ptr -> !llvm.ptr
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %c2n = arith.constant 2 : i64
      %ncx = llvm.alloca %c2n x i64 : (i64) -> !llvm.ptr
      llvm.store %t, %ncx : !llvm.ptr, !llvm.ptr
      %na1 = llvm.getelementptr %ncx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %start, %na1 : i64, !llvm.ptr
      %nfp = work.fn_addr @pg_next
      %id = llvm.call @st_paged(%sh, %nfp, %ncx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      %found = arith.cmpi sge, %id, %c0 : i64
      scf.if %found {
        llvm.store %id, %idout : i64, !llvm.ptr
      }
      %v = arith.select %found, %c0, %id : i64
      %next = arith.addi %sh_i, %c1 : i64
      scf.yield %next, %v : i64, i64
    }
    return %res#1 : i64
  }

  // ---- delete and clone ---------------------------------------------------------
  // Scan context (32 B): 0 vector ptr 8 n 16 cap 24 epoch (-1 live).
  // Entries (40 B): k1 then the 4 value words; only the version visible at
  // the epoch is collected.
  func.func private @cb_collect(%cx: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %live = arith.constant -1 : i64
    %cm12 = arith.constant -12 : i64
    %at = layout.load %cx, @collect_cx::@at : !llvm.ptr -> i64
    %k2 = layout.load %k, @okey::@death : !llvm.ptr -> i64
    %birth = layout.load %v, @chunk_val::@birth : !llvm.ptr -> i64
    %islive = arith.cmpi eq, %at, %live : i64
    %iscur = arith.cmpi eq, %k2, %live : i64
    %dies = arith.cmpi ugt, %k2, %at : i64
    %born = arith.cmpi ule, %birth, %at : i64
    %seen = arith.andi %dies, %born : i1
    %visible = arith.select %islive, %iscur, %seen : i1
    %r = scf.if %visible -> (i64) {
      %n = layout.load %cx, @collect_cx::@n : !llvm.ptr -> i64
      %cap = layout.load %cx, @collect_cx::@cap : !llvm.ptr -> i64
      %full = arith.cmpi eq, %n, %cap : i64
      %ok = scf.if %full -> (i1) {
        %dbl = arith.muli %cap, %c2 : i64
        %ncap = arith.maxui %dbl, %c64 : i64
        %bytes = arith.muli %ncap, %c40 : i64
        %np = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %bad_z = llvm.mlir.zero : !llvm.ptr
        %bad = llvm.icmp "eq" %np, %bad_z : !llvm.ptr
        %t = arith.constant true
        %good = arith.xori %bad, %t : i1
        scf.if %good {
          %old = layout.load %cx, @collect_cx::@vec : !llvm.ptr -> !llvm.ptr
          %none_z = llvm.mlir.zero : !llvm.ptr
          %none = llvm.icmp "eq" %old, %none_z : !llvm.ptr
          scf.if %none {
          } else {
            %ob = arith.muli %n, %c40 : i64
            %m = llvm.call @memcpy(%np, %old, %ob) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
            llvm.call @free(%old) : (!llvm.ptr) -> ()
          }
          layout.store %np, %cx, @collect_cx::@vec : !llvm.ptr, !llvm.ptr
          layout.store %ncap, %cx, @collect_cx::@cap : i64, !llvm.ptr
        }
        scf.yield %good : i1
      } else {
        %t2 = arith.constant true
        scf.yield %t2 : i1
      }
      %r2 = scf.if %ok -> (i64) {
        %p = layout.load %cx, @collect_cx::@vec : !llvm.ptr -> !llvm.ptr
        %e = llvm.getelementptr %p[%n] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
        %k1 = layout.load %k, @okey::@k1 : !llvm.ptr -> i64
        layout.store %k1, %e, @coll_ent::@k1 : i64, !llvm.ptr
        %vd = layout.addr %e, @coll_ent::@val : !llvm.ptr
        %c32 = arith.constant 32 : i64
        %m = llvm.call @memcpy(%vd, %v, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %n1 = arith.addi %n, %c1 : i64
        layout.store %n1, %cx, @collect_cx::@n : i64, !llvm.ptr
        scf.yield %c0 : i64
      } else {
        scf.yield %cm12 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // The chunk versions (oid, 1.. 2^63 - 1, *) of an object visible at epoch
  // `at` (-1 live) into the context cx (32 B, initialised here).
  func.func private @collect_chunks(%sh: !llvm.ptr, %oid: i64, %at: i64, %cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cmax = arith.constant -1 : i64
    %lastk = arith.constant 9223372036854775807 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    layout.store %null, %cx, @collect_cx::@vec : !llvm.ptr, !llvm.ptr
    layout.store %c0, %cx, @collect_cx::@n : i64, !llvm.ptr
    layout.store %c0, %cx, @collect_cx::@cap : i64, !llvm.ptr
    layout.store %at, %cx, @collect_cx::@at : i64, !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %fp = work.fn_addr @cb_collect
    %r = llvm.call @bpt_scan(%t, %oid, %c1, %c0, %oid, %lastk, %cmax, %fp, %cx) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func @obj_exists_locked(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %einval = arith.constant -22 : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %f = arith.cmpi sgt, %g, %c0 : i64
    %kind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %ktyp = func.call @ktype(%kind) : (i64) -> i64
    %isobj = arith.cmpi eq, %ktyp, %c0 : i64
    %v = arith.select %isobj, %c0, %einval : i64
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %miss = arith.select %gbad, %g, %enoent : i64
    %r = arith.select %f, %v, %miss : i64
    return %r : i64
  }
  // Deletes an object (shard lock held).  Versions a snapshot still sees
  // become history entries first (the only step that can fail; on -ENOMEM
  // the inserted ones are removed and the object is unchanged), then the
  // live versions go and the others release their extents.
  func.func @obj_delete_locked(%sh: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c40 = arith.constant 40 : i64
    %live = arith.constant -1 : i64
    %ex = func.call @obj_exists_locked(%sh, %oid) : (!llvm.ptr, i64) -> i64
    %isobj = arith.cmpi eq, %ex, %c0 : i64
    %r = scf.if %isobj -> (i64) {
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
      %cx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %sc = func.call @collect_chunks(%sh, %oid, %live, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %arr0 = layout.load %cx, @collect_cx::@vec : !llvm.ptr -> !llvm.ptr
      %nch = layout.load %cx, @collect_cx::@n : !llvm.ptr -> i64
      %scok = arith.cmpi eq, %sc, %c0 : i64
      %r2 = scf.if %scok -> (i64) {
        // Entry nch is the head: append it to the collected chunks.
        %n = arith.addi %nch, %c1 : i64
        %bytes = arith.muli %n, %c40 : i64
        %arr = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
        %noarr_z = llvm.mlir.zero : !llvm.ptr
        %noarr = llvm.icmp "eq" %arr, %noarr_z : !llvm.ptr
        %r3 = scf.if %noarr -> (i64) {
          %enomem = arith.constant -12 : i64
          scf.yield %enomem : i64
        } else {
          %cb = arith.muli %nch, %c40 : i64
          %hasc = arith.cmpi ne, %nch, %c0 : i64
          scf.if %hasc {
            %m = llvm.call @memcpy(%arr, %arr0, %cb) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          %he = llvm.getelementptr %arr[%nch] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
          layout.store %c0, %he, @coll_ent::@k1 : i64, !llvm.ptr
          %hvp = layout.addr %he, @coll_ent::@val : !llvm.ptr
          %hg = llvm.call @st_head_get(%sh, %oid, %hvp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %hgbad = arith.cmpi slt, %hg, %c0 : i64
          %err0 = arith.select %hgbad, %hg, %c0 : i64
          // Phase 1: history copies of what snapshots see.
          %p1:2 = scf.for %i = %c0 to %n step %c1 iter_args(%err = %err0, %done = %c0) -> (i64, i64) : i64 {
            %ok = arith.cmpi eq, %err, %c0 : i64
            %res:2 = scf.if %ok -> (i64, i64) {
              %e = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
              %k1 = layout.load %e, @coll_ent::@k1 : !llvm.ptr -> i64
              %v = layout.addr %e, @coll_ent::@val : !llvm.ptr
              %c24 = arith.constant 24 : i64
              %b = layout.load %v, @chunk_val::@birth : !llvm.ptr -> i64
              %keep = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
              %x = scf.if %keep -> (i64) {
                %p = llvm.call @bpt_put(%t, %oid, %k1, %ep, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
                %pn = arith.cmpi slt, %p, %c0 : i64
                %pe = arith.select %pn, %p, %c0 : i64
                scf.yield %pe : i64
              } else {
                scf.yield %c0 : i64
              }
              %xok = arith.cmpi eq, %x, %c0 : i64
              %i1 = arith.addi %i, %c1 : i64
              %d2 = arith.select %xok, %i1, %done : i64
              scf.yield %x, %d2 : i64, i64
            } else {
              scf.yield %err, %done : i64, i64
            }
            scf.yield %res#0, %res#1 : i64, i64
          }
          %p1ok = arith.cmpi eq, %p1#0, %c0 : i64
          %p2 = scf.if %p1ok -> (i64) {
            // Phase 2: remove the live versions; a version releases its
            // extents only once it left the tree.  An unreadable node
            // stops the deletion (the versions still there keep theirs).
            %f = arith.constant false
            %d2 = scf.for %i = %c0 to %n step %c1 iter_args(%derr = %c0) -> (i64) : i64 {
              %dok = arith.cmpi eq, %derr, %c0 : i64
              %dx = scf.if %dok -> (i64) {
                %e = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
                %k1 = layout.load %e, @coll_ent::@k1 : !llvm.ptr -> i64
                %v = layout.addr %e, @coll_ent::@val : !llvm.ptr
                %b = layout.load %v, @chunk_val::@birth : !llvm.ptr -> i64
                %keep = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
                %chunk = arith.cmpi ne, %k1, %c0 : i64
                %d = scf.if %chunk -> (i64) {
                  %dc = llvm.call @bpt_del(%t, %oid, %k1, %live) : (!llvm.ptr, i64, i64, i64) -> i64
                  scf.yield %dc : i64
                } else {
                  %dh = llvm.call @st_head_del(%sh, %oid) : (!llvm.ptr, i64) -> i64
                  scf.yield %dh : i64
                }
                %gone = arith.cmpi eq, %d, %c1 : i64
                // The head leaves the time index.
                %headgone0 = arith.cmpi eq, %k1, %c0 : i64
                %headgone = arith.andi %headgone0, %gone : i1
                scf.if %headgone {
                  %mt = layout.load %v, @ohead::@mtime : !llvm.ptr -> i64
                  %lnone = layout.constant @LAG_NONE
                  %lt = arith.constant true
                  llvm.call @st_lag_note(%sh, %oid, %lt, %mt, %lnone) : (!llvm.ptr, i64, i1, i64, i64) -> ()
                }
                %t2 = arith.constant true
                %nokeep = arith.xori %keep, %t2 : i1
                %drop0 = arith.andi %chunk, %nokeep : i1
                %drop = arith.andi %drop0, %gone : i1
                scf.if %drop {
                  func.call @drop_value(%sh, %v, %f) : (!llvm.ptr, !llvm.ptr, i1) -> ()
                }
                %dbad = arith.cmpi slt, %d, %c0 : i64
                %de = arith.select %dbad, %d, %c0 : i64
                scf.yield %de : i64
              } else {
                scf.yield %derr : i64
              }
              scf.yield %dx : i64
            }
            %d2ok = arith.cmpi eq, %d2, %c0 : i64
            %d3 = scf.if %d2ok -> (i64) {
              %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
              %objs = layout.load %ws, @shard_state::@objects : !llvm.ptr -> i64
              %o1 = arith.subi %objs, %c1 : i64
              layout.store %o1, %ws, @shard_state::@objects : i64, !llvm.ptr
              // An imported object's origin and an asset's typed
              // descriptor go with it (an unreadable index node is
              // reported; the object is already gone).
              %og = llvm.call @st_origin_drop_locked(%sh, %oid) : (!llvm.ptr, i64) -> i64
              %ag = llvm.call @st_asset_drop_locked(%sh, %oid) : (!llvm.ptr, i64) -> i64
              %oag = arith.minsi %og, %ag : i64
              scf.yield %oag : i64
            } else {
              scf.yield %d2 : i64
            }
            layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
            scf.yield %d3 : i64
          } else {
            // Undo the history copies inserted before the failure.
            scf.for %i = %c0 to %p1#1 step %c1 : i64 {
              %e = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
              %k1 = layout.load %e, @coll_ent::@k1 : !llvm.ptr -> i64
              %d = llvm.call @bpt_del(%t, %oid, %k1, %ep) : (!llvm.ptr, i64, i64, i64) -> i64
            }
            scf.yield %p1#0 : i64
          }
          llvm.call @free(%arr) : (!llvm.ptr) -> ()
          scf.yield %p2 : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %sc : i64
      }
      func.call @free_opt(%arr0) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    } else {
      scf.yield %ex : i64
    }
    return %r : i64
  }
  func.func @obj_delete(%s: !llvm.ptr, %oid: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %einval = arith.constant -22 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %none_z : !llvm.ptr
    %failed = llvm.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %r2 = scf.if %isf -> (i64) {
        scf.yield %failed : i64
      } else {
        llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
        %x = func.call @obj_delete_locked(%sh, %oid) : (!llvm.ptr, i64) -> i64
        llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // obj_clone's install (shard lock held): the chunk versions of (oid, at)
  // become the live chunks of the new object nid with head hv (the
  // source's head, kind word kept: its chunks are the source's chunks).
  // All or nothing: the versions are collected and the batch buffer
  // allocated before anything changes, and a failed batch edit or head
  // insert removes the entries it added and drops the references they
  // took (an entry that cannot be removed keeps its references, so no
  // extent is freed under it).  nid | -errno.
  func.func private @clone_install(%sh: !llvm.ptr, %t: !llvm.ptr, %oid: i64, %at: i64, %nid: i64, %hv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c32b = arith.constant 32 : i64
    %c56b = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cx = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
    %sc = func.call @collect_chunks(%sh, %oid, %at, %cx) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %arr = layout.load %cx, @collect_cx::@vec : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @collect_cx::@n : !llvm.ptr -> i64
    // The chunks come in key order: one sorted batch edit.
    %rb = arith.muli %n, %c56b : i64
    %rb1 = arith.addi %rb, %c56b : i64
    %recs = llvm.call @alloc(%rb1) : (i64) -> !llvm.ptr
    %nr = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %scbad = arith.cmpi slt, %sc, %c0 : i64
    %pre = arith.select %nr, %enomem, %c0 : i64
    %pre2 = arith.select %scbad, %sc, %pre : i64
    %preok = arith.cmpi eq, %pre2, %c0 : i64
    %r = scf.if %preok -> (i64) {
      scf.for %i = %c0 to %n step %c1 : i64 {
        %en = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
        %k1 = layout.load %en, @coll_ent::@k1 : !llvm.ptr -> i64
        %v = layout.addr %en, @coll_ent::@val : !llvm.ptr
        %base = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
        %delta = layout.load %v, @chunk_val::@delta : !llvm.ptr -> i64
        %hb = arith.cmpi ne, %base, %c0 : i64
        scf.if %hb {
          %x = llvm.call @st_ext_ref(%sh, %base, %c1) : (!llvm.ptr, i64, i64) -> i64
        }
        %hd = arith.cmpi ne, %delta, %c0 : i64
        scf.if %hd {
          %x = llvm.call @st_ext_ref(%sh, %delta, %c1) : (!llvm.ptr, i64, i64) -> i64
        }
        layout.store %ep, %v, @chunk_val::@birth : i64, !llvm.ptr
        %ro = arith.muli %i, %c56b : i64
        %rp = llvm.getelementptr %recs[%ro] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %nid, %rp : i64, !llvm.ptr
        %r1 = llvm.getelementptr %rp[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %k1, %r1 : i64, !llvm.ptr
        %r2 = llvm.getelementptr %rp[2] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %live, %r2 : i64, !llvm.ptr
        %rv = llvm.getelementptr %rp[24] : (!llvm.ptr) -> !llvm.ptr, i8
        %m = llvm.call @memcpy(%rv, %v, %c32b) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      }
      %b = data.edit %t, %recs, %n
      %bok = arith.cmpi sge, %b, %c0 : i64
      %p = scf.if %bok -> (i64) {
        layout.store %ep, %hv, @ohead::@birth : i64, !llvm.ptr
        %hp = llvm.call @st_head_put(%sh, %nid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        scf.yield %hp : i64
      } else {
        scf.yield %b : i64
      }
      %pok = arith.cmpi sge, %p, %c0 : i64
      %x = scf.if %pok -> (i64) {
        %cmt = layout.load %hv, @ohead::@mtime : !llvm.ptr -> i64
        %ff = arith.constant false
        func.call @mtime_move(%sh, %nid, %ff, %cmt, %cmt) : (!llvm.ptr, i64, i1, i64, i64) -> ()
        %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
        %objs = layout.load %ws, @shard_state::@objects : !llvm.ptr -> i64
        %o1 = arith.addi %objs, %c1 : i64
        layout.store %o1, %ws, @shard_state::@objects : i64, !llvm.ptr
        scf.yield %nid : i64
      } else {
        %f = arith.constant false
        scf.for %i = %c0 to %n step %c1 : i64 {
          %en = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<40 x i8>
          %k1 = layout.load %en, @coll_ent::@k1 : !llvm.ptr -> i64
          %v = layout.addr %en, @coll_ent::@val : !llvm.ptr
          %d = llvm.call @bpt_del(%t, %nid, %k1, %live) : (!llvm.ptr, i64, i64, i64) -> i64
          %out = arith.cmpi sge, %d, %c0 : i64
          scf.if %out {
            func.call @drop_value(%sh, %v, %f) : (!llvm.ptr, !llvm.ptr, i1) -> ()
          }
        }
        scf.yield %p : i64
      }
      // The tree may have changed either way (inserted or removed nodes).
      layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
      scf.yield %x : i64
    } else {
      scf.yield %pre2 : i64
    }
    func.call @free_opt(%recs) : (!llvm.ptr) -> ()
    func.call @free_opt(%arr) : (!llvm.ptr) -> ()
    return %r : i64
  }
  // A new object sharing every extent of the source: a live object, or the
  // version an object snapshot holds.
  func.func @obj_clone(%s: !llvm.ptr, %src: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %sh = func.call @shard_of(%s, %src) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %shard = arith.shrui %src, %c56 : i64
      %nid = func.call @obj_new_id(%s, %shard) : (!llvm.ptr, i64) -> i64
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %hf = llvm.call @st_head_get(%sh, %src, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi sgt, %hf, %c0 : i64
      %hbad = arith.cmpi slt, %hf, %c0 : i64
      %kind = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %ktyp = func.call @ktype(%kind) : (i64) -> i64
      %isobj = arith.cmpi eq, %ktyp, %c0 : i64
      %isosnap = arith.cmpi eq, %ktyp, %c1 : i64
      %usable = arith.ori %isobj, %isosnap : i1
      %r2 = scf.if %found -> (i64) {
        %r3 = scf.if %usable -> (i64) {
          // (object, epoch): the source itself live, or the snapshot's
          // source at the snapshot's epoch.
          %srcoid = layout.load %hv, @snap_rec::@src : !llvm.ptr -> i64
          %sep = layout.load %hv, @snap_rec::@epoch : !llvm.ptr -> i64
          %oid = arith.select %isobj, %src, %srcoid : i64
          %at = arith.select %isobj, %live, %sep : i64
          %g = llvm.call @sv_get(%t, %oid, %c0, %at, %c24, %hv) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr) -> i64
          // g: 1 the version exists, 0 it does not (-ENOENT), < 0 error.
          %gok = arith.cmpi sgt, %g, %c0 : i64
          %gbad0 = arith.cmpi slt, %g, %c0 : i64
          %gerr = arith.select %gbad0, %g, %enoent : i64
          %rg = scf.if %gok -> (i64) {
            %x = func.call @clone_install(%sh, %t, %oid, %at, %nid, %hv) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %gerr : i64
          }
          scf.yield %rg : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %r3 : i64
      } else {
        %hmiss = arith.select %hbad, %hf, %enoent : i64
        scf.yield %hmiss : i64
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Rewrites chunk c of an object as one extent without delta records,
  // unless a snapshot still sees the chunk version (then the merge would
  // only add a copy; the cleaner relocates the shared extents instead).
  func.func @obj_merge_chunk(%s: !llvm.ptr, %oid: i64, %c: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %enoent = arith.constant -2 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %none_z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %sh, %none_z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %einval : i64
    } else {
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %k1 = arith.addi %c, %c1 : i64
      llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
      %g = llvm.call @bpt_get(%t, %oid, %k1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
      %hg = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %hk = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
      %hks = func.call @kshift(%hk) : (i64) -> i64
      %hgot = arith.cmpi eq, %hg, %c1 : i64
      %csh = arith.select %hgot, %hks, %c16 : i64
      %csz = arith.shli %c1, %csh : i64
      %found = arith.cmpi sgt, %g, %c0 : i64
      %gbad = arith.cmpi slt, %g, %c0 : i64
      %keep = scf.if %found -> (i1) {
        %b = layout.load %v, @chunk_val::@birth : !llvm.ptr -> i64
        %kk = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %kk : i1
      } else {
        %ff = arith.constant false
        scf.yield %ff : i1
      }
      llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
      %r2 = scf.if %found -> (i64) {
        %r5 = scf.if %keep -> (i64) {
          scf.yield %c0 : i64
        } else {
          %llen = func.call @v_llen(%v) : (!llvm.ptr) -> i64
          %buf = llvm.call @alloc(%csz) : (i64) -> !llvm.ptr
          %nb_z = llvm.mlir.zero : !llvm.ptr
          %nb = llvm.icmp "eq" %buf, %nb_z : !llvm.ptr
          %r3 = scf.if %nb -> (i64) {
            scf.yield %enomem : i64
          } else {
            %off = arith.shli %c, %csh : i64
            %rd = func.call @obj_read(%s, %oid, %off, %buf, %llen) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %rok = arith.cmpi sge, %rd, %c0 : i64
            %r4 = scf.if %rok -> (i64) {
              %f = arith.constant false
              %t2 = arith.constant true
              %w = func.call @write_loop(%s, %oid, %off, %buf, %rd, %f, %t2, %c0, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
              %s1256_i = layout.constant @SHST_MERGES
              %s1256_a = layout.addr %sh, @shard::@stats[%s1256_i] : !llvm.ptr
              %s1256_o = llvm.atomicrmw add %s1256_a, %c1 seq_cst : !llvm.ptr, i64
              scf.yield %w : i64
            } else {
              scf.yield %rd : i64
            }
            llvm.call @free(%buf) : (!llvm.ptr) -> ()
            scf.yield %r4 : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r5 : i64
      } else {
        %miss = arith.select %gbad, %g, %enoent : i64
        scf.yield %miss : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- time view index (spec §12.1) ------------------------------------------------
  // Secondary index @VIEW_MTIME_IDX: (mtime, oid) of every live object.  A
  // head update records the change (shard lock held) in the shard's lag
  // queue (store/lagidx.mlir), which folds it into the index before the
  // index is read or the shard committed: the entry for the old mtime goes
  // (when there was a head), the new one enters.  An index update that
  // fails only loses the object from the time view.
  func.func private @mtime_move(%sh: !llvm.ptr, %oid: i64, %had: i1, %old: i64, %new: i64) {
    llvm.call @st_lag_note(%sh, %oid, %had, %old, %new) : (!llvm.ptr, i64, i1, i64, i64) -> ()
    return
  }

  // ---- truncate, append, clone range ---------------------------------------------
  // Sets the object's size to `size` (shorter: the chunk the cut falls in
  // is rewritten up to the cut and later chunks are dropped; longer: the
  // new bytes read as zeros).  One prepared write: atomic for readers,
  // snapshots keep what they see.  0 | -ENOENT | -EROFS | err.
  func.func @obj_truncate(%s: !llvm.ptr, %oid: i64, %size: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %t = arith.constant true
    %kt = layout.constant @OBJW_TRUNC
    %dummy = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = func.call @write_loop(%s, %oid, %size, %dummy, %c0, %f, %t, %kt, %c0, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
    return %r : i64
  }
  // Appends len bytes at the object's end.  The plan applies only while the
  // size it was prepared for is still the size (@OBJW_EXPECT), so
  // concurrent appends never overlap: a lost race re-reads the size and
  // prepares again.  New size | err.
  func.func @obj_append(%s: !llvm.ptr, %oid: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %eagain = arith.constant -11 : i64
    %f = arith.constant false
    %kex = layout.constant @OBJW_EXPECT
    %res:2 = scf.while (%r = %eagain, %sz = %c0) : (i64, i64) -> (i64, i64) {
      %again = arith.cmpi eq, %r, %eagain : i64
      scf.condition(%again) %r, %sz : i64, i64
    } do {
    ^bb0(%r0: i64, %s0: i64):
      %size = func.call @obj_size(%s, %oid) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %size, %c0 : i64
      %x = scf.if %bad -> (i64) {
        scf.yield %size : i64
      } else {
        %w = func.call @write_loop(%s, %oid, %size, %buf, %len, %f, %f, %kex, %size, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i1, i1, i64, i64, i64) -> i64
        scf.yield %w : i64
      }
      scf.yield %x, %size : i64, i64
    }
    %ok = arith.cmpi eq, %res#0, %c0 : i64
    %ns = arith.addi %res#1, %len : i64
    %out = arith.select %ok, %ns, %res#0 : i64
    return %out : i64
  }
  // Makes nv (its extent references already taken; null: no chunk) the
  // live version of chunk c of oid (shard lock held).  The replaced version
  // stays as history when a snapshot sees it, else releases its
  // references.  0 | -errno (nothing changed).
  func.func @install_chunk(%sh: !llvm.ptr, %oid: i64, %c: i64, %nv: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %f = arith.constant false
    %tr = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
    %k1 = arith.addi %c, %c1 : i64
    %old = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = llvm.call @bpt_get(%t, %oid, %k1, %live, %old) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %had = arith.cmpi sgt, %g, %c0 : i64
    %gbad = arith.cmpi slt, %g, %c0 : i64
    %r = scf.if %gbad -> (i64) {
      scf.yield %g : i64
    } else {
      %keep = scf.if %had -> (i1) {
        %b = layout.load %old, @chunk_val::@birth : !llvm.ptr -> i64
        %kk = llvm.call @sv_keep(%sh, %oid, %b) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %kk : i1
      } else {
        scf.yield %f : i1
      }
      %kp = scf.if %keep -> (i64) {
        %p = llvm.call @bpt_put(%t, %oid, %k1, %ep, %old) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        %pn = arith.cmpi slt, %p, %c0 : i64
        %pe = arith.select %pn, %p, %c0 : i64
        scf.yield %pe : i64
      } else {
        scf.yield %c0 : i64
      }
      %kok = arith.cmpi eq, %kp, %c0 : i64
      %r2 = scf.if %kok -> (i64) {
        %isnull = llvm.icmp "eq" %nv, %null : !llvm.ptr
        %w = scf.if %isnull -> (i64) {
          %d = scf.if %had -> (i64) {
            %x = llvm.call @bpt_del(%t, %oid, %k1, %live) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %c0 : i64
          }
          %dbad = arith.cmpi slt, %d, %c0 : i64
          %de = arith.select %dbad, %d, %c0 : i64
          scf.yield %de : i64
        } else {
          layout.store %ep, %nv, @chunk_val::@birth : i64, !llvm.ptr
          %p = llvm.call @bpt_put(%t, %oid, %k1, %live, %nv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %pn = arith.cmpi slt, %p, %c0 : i64
          %pe = arith.select %pn, %p, %c0 : i64
          scf.yield %pe : i64
        }
        %wok = arith.cmpi eq, %w, %c0 : i64
        %nokeep = arith.xori %keep, %tr : i1
        %d1 = arith.andi %had, %nokeep : i1
        %dropold = arith.andi %d1, %wok : i1
        scf.if %dropold {
          func.call @drop_value(%sh, %old, %f) : (!llvm.ptr, !llvm.ptr, i1) -> ()
        }
        scf.yield %w : i64
      } else {
        scf.yield %kp : i64
      }
      scf.yield %r2 : i64
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return %r : i64
  }
  // New head of a live object: size max(size, minsize), mtime now (shard
  // lock held; the old head stays as history when a snapshot sees it).
  // 0 | -ENOENT | -errno.
  func.func private @grow_head(%sh: !llvm.ptr, %oid: i64, %minsize: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
    %ep = llvm.call @sv_epoch(%sh) : (!llvm.ptr) -> i64
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %hf = llvm.call @st_head_get(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %found = arith.cmpi sgt, %hf, %c0 : i64
    %r = scf.if %found -> (i64) {
      %hb = layout.load %hv, @ohead::@birth : !llvm.ptr -> i64
      %keep = llvm.call @sv_keep(%sh, %oid, %hb) : (!llvm.ptr, i64, i64) -> i1
      %kp = scf.if %keep -> (i64) {
        %x = llvm.call @bpt_put(%t, %oid, %c0, %ep, %hv) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %c0 : i64
      }
      %kbad = arith.cmpi slt, %kp, %c0 : i64
      %r2 = scf.if %kbad -> (i64) {
        scf.yield %kp : i64
      } else {
        %size = layout.load %hv, @ohead::@size : !llvm.ptr -> i64
        %ns = arith.maxui %size, %minsize : i64
        %oldmt = layout.load %hv, @ohead::@mtime : !llvm.ptr -> i64
        layout.store %ns, %hv, @ohead::@size : i64, !llvm.ptr
        layout.store %now, %hv, @ohead::@mtime : i64, !llvm.ptr
        layout.store %ep, %hv, @ohead::@birth : i64, !llvm.ptr
        %p = llvm.call @st_head_put(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %tt = arith.constant true
        %pok = arith.cmpi sge, %p, %c0 : i64
        scf.if %pok {
          func.call @mtime_move(%sh, %oid, %tt, %oldmt, %now) : (!llvm.ptr, i64, i1, i64, i64) -> ()
        }
        %pbad = arith.cmpi slt, %p, %c0 : i64
        %pe = arith.select %pbad, %p, %c0 : i64
        scf.yield %pe : i64
      }
      scf.yield %r2 : i64
    } else {
      %hbad = arith.cmpi slt, %hf, %c0 : i64
      %miss = arith.select %hbad, %hf, %enoent : i64
      scf.yield %miss : i64
    }
    layout.store %c1, %sh, @shard::@dirty : i64, !llvm.ptr
    return %r : i64
  }
  // Copies [soff, soff + n) of src to dst at doff through a 64 KiB buffer.
  func.func private @copy_range(%s: !llvm.ptr, %src: i64, %soff: i64, %dst: i64, %doff: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c65536 = arith.constant 65536 : i64
    %z8 = arith.constant 0 : i8
    %enomem = arith.constant -12 : i64
    %some = arith.cmpi ne, %n, %c0 : i64
    %r = scf.if %some -> (i64) {
      %buf = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
      %null = llvm.mlir.zero : !llvm.ptr
      %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
      %r2 = scf.if %nobuf -> (i64) {
        scf.yield %enomem : i64
      } else {
        %res:2 = scf.while (%o = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi ult, %o, %n : i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %go = arith.andi %more, %ok : i1
          scf.condition(%go) %o, %e : i64, i64
        } do {
        ^bb0(%o2: i64, %e2: i64):
          %left = arith.subi %n, %o2 : i64
          %k = arith.minui %left, %c65536 : i64
          %so = arith.addi %soff, %o2 : i64
          %rd = func.call @obj_read(%s, %src, %so, %buf, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %rbad = arith.cmpi slt, %rd, %c0 : i64
          %x = scf.if %rbad -> (i64) {
            scf.yield %rd : i64
          } else {
            // A source truncated meanwhile reads as zeros past its end.
            %zp = llvm.getelementptr %buf[%rd] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %zn = arith.subi %k, %rd : i64
            %m = llvm.call @memset(%zp, %z8, %zn) : (!llvm.ptr, i8, i64) -> !llvm.ptr
            %do = arith.addi %doff, %o2 : i64
            %w = func.call @obj_write(%s, %dst, %do, %buf, %k) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
            %wbad = arith.cmpi slt, %w, %c0 : i64
            %we = arith.select %wbad, %w, %c0 : i64
            scf.yield %we : i64
          }
          %o3 = arith.addi %o2, %k : i64
          scf.yield %o3, %x : i64, i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.yield %res#1 : i64
      }
      scf.yield %r2 : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // True when the copies a descriptor names are on the device: inside the
  // part of their segments whose writes completed (@seg::@written).
  func.func private @desc_durable(%s: !llvm.ptr, %d: !llvm.ptr) -> i1 {
    %inl = llvm.call @ext_inline(%d) : (!llvm.ptr) -> i1
    %r = scf.if %inl -> (i1) {
      %t = arith.constant true
      scf.yield %t : i1
    } else {
      %x = func.call @desc_durable_dev(%s, %d) : (!llvm.ptr, !llvm.ptr) -> i1
      scf.yield %x : i1
    }
    return %r : i1
  }
  // An inline descriptor is durable with the metadata that holds it.
  func.func private @desc_durable_dev(%s: !llvm.ptr, %d: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
    %n = arith.andi %sl, %m32 : i64
    %a = func.call @loc_durable(%s, %lba, %n) : (!llvm.ptr, i64, i64) -> i1
    %hasm = arith.cmpi ne, %mir, %c0 : i64
    %b = scf.if %hasm -> (i1) {
      %x = func.call @loc_durable(%s, %mir, %n) : (!llvm.ptr, i64, i64) -> i1
      scf.yield %x : i1
    } else {
      %t = arith.constant true
      scf.yield %t : i1
    }
    %r = arith.andi %a, %b : i1
    return %r : i1
  }
  func.func private @loc_durable(%s: !llvm.ptr, %a: i64, %n: i64) -> i1 {
    %seg = llvm.call @st_seg_of(%a) : (i64) -> i64
    %e = llvm.call @st_seg_ent(%s, %seg) : (!llvm.ptr, i64) -> !llvm.ptr
    %base = llvm.call @st_seg_base(%seg) : (i64) -> i64
    // @seg::@written is published with release when the write of the
    // bytes below it completed (store/store_log.mlir st_write_ranges):
    // one acquire load, no segment lock.
    %w = layout.load %e, @seg::@written atomic acquire : !llvm.ptr -> i64
    %o = arith.subi %a, %base : i64
    %end = arith.addi %o, %n : i64
    %r = arith.cmpi ule, %end, %w : i64
    return %r : i1
  }
  // A foreign descriptor in shard shd for the bytes of another shard's
  // extent (descriptor d, durable): the copy names the same location, adds
  // its stored bytes to the segment's live count and enters shd's summary
  // of that segment (st_ext_add), so the cleaner relocates it for shd like
  // any of shd's extents.  A delta extent's owner becomes `owner`.  New id
  // in shd | -errno (shard shd locked).
  func.func private @foreign_ext(%s: !llvm.ptr, %shd: !llvm.ptr, %d: !llvm.ptr, %owner: i64, %now: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %esz = layout.size @extent
    %nd = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %m = llvm.call @memcpy(%nd, %d, %esz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %kdelta = layout.constant @EXT_DELTA
    %db = arith.andi %cc, %kdelta : i64
    %isdelta = arith.cmpi ne, %db, %c0 : i64
    %c1 = arith.constant 1 : i64
    %f1 = layout.load %d, @extent::@fp[%c1] : !llvm.ptr -> i64
    %no = arith.select %isdelta, %owner, %f1 : i64
    layout.store %no, %nd, @extent::@fp[%c1] : i64, !llvm.ptr
    %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
    %mir = layout.load %d, @extent::@mirror : !llvm.ptr -> i64
    %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    // An inline descriptor carries its bytes along: no space to account.
    %inl = llvm.call @ext_inline(%d) : (!llvm.ptr) -> i1
    %tru = arith.constant true
    %ninl = arith.xori %inl, %tru : i1
    scf.if %ninl {
      llvm.call @st_acct_add(%s, %lba, %stored, %now) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %hasm0 = arith.cmpi ne, %mir, %c0 : i64
    %hasm = arith.andi %hasm0, %ninl : i1
    scf.if %hasm {
      llvm.call @st_acct_add(%s, %mir, %stored, %now) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    %eid = llvm.call @st_ext_add(%shd, %nd) : (!llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %eid, %c0 : i64
    %freedev = arith.andi %bad, %ninl : i1
    scf.if %freedev {
      llvm.call @st_free(%shd, %lba, %stored) : (!llvm.ptr, i64, i64) -> ()
      scf.if %hasm {
        llvm.call @st_free(%shd, %mir, %stored) : (!llvm.ptr, i64, i64) -> ()
      }
    }
    return %eid : i64
  }
  // Shares the chunks [cfirst, cfirst + nc) of src as chunks cfirst + dc ..
  // of dst, then grows dst's head to dsize.  Same shard: one lock hold,
  // references + 1.  Other shard: the source chunk versions and their
  // descriptors are copied under the source lock (inside a reader epoch, so
  // no location is reused meanwhile), the source shard commits (the shared
  // bytes are durable before anything names them from dst), and dst gets
  // foreign descriptors of the same locations.  0 | err.
  func.func private @share_chunks(%s: !llvm.ptr, %src: i64, %cfirst: i64, %nc: i64, %dst: i64, %dc: i64, %dsize: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %shs = func.call @shard_of(%s, %src) : (!llvm.ptr, i64) -> !llvm.ptr
    %shd = func.call @shard_of(%s, %dst) : (!llvm.ptr, i64) -> !llvm.ptr
    %ss = arith.shrui %src, %c56 : i64
    %ds = arith.shrui %dst, %c56 : i64
    %same = arith.cmpi eq, %ss, %ds : i64
    %pcsz = layout.size @pc
    %bytes0 = arith.muli %nc, %pcsz : i64
    %bytes = arith.addi %bytes0, %c1 : i64
    %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %noarr = llvm.icmp "eq" %arr, %null : !llvm.ptr
    %r = scf.if %noarr -> (i64) {
      scf.yield %enomem : i64
    } else {
      %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %ts = func.call @otree(%shs) : (!llvm.ptr) -> !llvm.ptr
      // Source versions (and, across shards, descriptors), taking the
      // references of a same-shard share under the same lock hold.
      llvm.call @st_lock(%shs) : (!llvm.ptr) -> ()
      %le = scf.for %i = %c0 to %nc step %c1 iter_args(%err = %c0) -> (i64) : i64 {
        %pco = arith.muli %i, %pcsz : i64
        %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ok = arith.cmpi eq, %err, %c0 : i64
        %e2 = scf.if %ok -> (i64) {
          %cs = arith.addi %cfirst, %i : i64
          %k1 = arith.addi %cs, %c1 : i64
          %vp = layout.addr %pc, @pc::@val : !llvm.ptr
          %g = llvm.call @bpt_get(%ts, %src, %k1, %live, %vp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
          %gv = arith.cmpi sgt, %g, %c0 : i64
          %had = arith.extui %gv : i1 to i64
          layout.store %had, %pc, @pc::@had : i64, !llvm.ptr
          %gbad = arith.cmpi slt, %g, %c0 : i64
          %e3 = scf.if %gv -> (i64) {
            %x = scf.if %same -> (i64) {
              %base = layout.load %vp, @chunk_val::@base : !llvm.ptr -> i64
              %delta = layout.load %vp, @chunk_val::@delta : !llvm.ptr -> i64
              %hb = arith.cmpi ne, %base, %c0 : i64
              scf.if %hb {
                %y = llvm.call @st_ext_ref(%shs, %base, %c1) : (!llvm.ptr, i64, i64) -> i64
              }
              %hd = arith.cmpi ne, %delta, %c0 : i64
              scf.if %hd {
                %y = llvm.call @st_ext_ref(%shs, %delta, %c1) : (!llvm.ptr, i64, i64) -> i64
              }
              scf.yield %c0 : i64
            } else {
              %y = func.call @get_descs(%shs, %pc) : (!llvm.ptr, !llvm.ptr) -> i64
              scf.yield %y : i64
            }
            scf.yield %x : i64
          } else {
            %ge = arith.select %gbad, %g, %c0 : i64
            scf.yield %ge : i64
          }
          scf.yield %e3 : i64
        } else {
          scf.yield %err : i64
        }
        scf.yield %e2 : i64
      }
      // Same shard: install under the same hold.
      %r1 = scf.if %same -> (i64) {
        %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
        %ie = scf.for %i = %c0 to %nc step %c1 iter_args(%err = %le) -> (i64) : i64 {
          %pco = arith.muli %i, %pcsz : i64
          %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
          %hv = arith.cmpi ne, %had, %c0 : i64
          %vp = layout.addr %pc, @pc::@val : !llvm.ptr
          %ok = arith.cmpi eq, %err, %c0 : i64
          %e2 = scf.if %ok -> (i64) {
            %cs = arith.addi %cfirst, %i : i64
            %cd = arith.addi %cs, %dc : i64
            %nv = llvm.select %hv, %vp, %null : i1, !llvm.ptr
            %w = func.call @install_chunk(%shd, %dst, %cd, %nv) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
            scf.yield %w : i64
          } else {
            scf.yield %err : i64
          }
          // References taken for a version that was not installed go.
          %bad = arith.cmpi ne, %e2, %c0 : i64
          %undo = arith.andi %bad, %hv : i1
          scf.if %undo {
            func.call @drop_value(%shs, %vp, %f) : (!llvm.ptr, !llvm.ptr, i1) -> ()
          }
          scf.yield %e2 : i64
        }
        %ok2 = arith.cmpi eq, %ie, %c0 : i64
        %h = scf.if %ok2 -> (i64) {
          %x = func.call @grow_head(%shd, %dst, %dsize, %now) : (!llvm.ptr, i64, i64, i64) -> i64
          scf.yield %x : i64
        } else {
          scf.yield %ie : i64
        }
        llvm.call @st_unlock(%shs) : (!llvm.ptr) -> ()
        scf.yield %h : i64
      } else {
        llvm.call @st_unlock(%shs) : (!llvm.ptr) -> ()
        // Every copied location must already be on the device (written
        // by a commit of the source shard: @seg::@written covers only
        // completed writes, store/store_log.mlir st_write_ranges), so the
        // destination's commit FLUSH makes it durable before its record;
        // otherwise the caller commits the source shard and retries
        // (-EAGAIN).  The locations stay allocated while this function
        // holds its reader epoch (frees wait for a grace period).
        %lok = arith.cmpi eq, %le, %c0 : i64
        %cm = scf.if %lok -> (i64) {
          %eagain = arith.constant -11 : i64
          %dur = scf.for %i = %c0 to %nc step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
            %pco = arith.muli %i, %pcsz : i64
            %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
            %hv = arith.cmpi ne, %had, %c0 : i64
            %x = scf.if %hv -> (i64) {
              %vp = layout.addr %pc, @pc::@val : !llvm.ptr
              %delta = layout.load %vp, @chunk_val::@delta : !llvm.ptr -> i64
              %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
              %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
              %b1 = func.call @desc_durable(%s, %bd) : (!llvm.ptr, !llvm.ptr) -> i1
              // A composite names pieces of its own shard: not shareable.
              %bcomp = llvm.call @ext_composite(%bd) : (!llvm.ptr) -> i1
              %hd = arith.cmpi ne, %delta, %c0 : i64
              %b2 = scf.if %hd -> (i1) {
                %y = func.call @desc_durable(%s, %dd) : (!llvm.ptr, !llvm.ptr) -> i1
                scf.yield %y : i1
              } else {
                %tt = arith.constant true
                scf.yield %tt : i1
              }
              %both = arith.andi %b1, %b2 : i1
              %y0 = arith.select %both, %c0, %eagain : i64
              %exdev = arith.constant -18 : i64
              %y = arith.select %bcomp, %exdev, %y0 : i64
              scf.yield %y : i64
            } else {
              scf.yield %c0 : i64
            }
            %a2 = arith.minsi %acc, %x : i64
            scf.yield %a2 : i64
          }
          scf.yield %dur : i64
        } else {
          scf.yield %le : i64
        }
        %cok = arith.cmpi eq, %cm, %c0 : i64
        %r2 = scf.if %cok -> (i64) {
          %now = llvm.call @st_now(%s) : (!llvm.ptr) -> i64
          %esz = layout.size @extent
          %nvp = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
          llvm.call @st_lock(%shd) : (!llvm.ptr) -> ()
          %ie = scf.for %i = %c0 to %nc step %c1 iter_args(%err = %c0) -> (i64) : i64 {
            %pco = arith.muli %i, %pcsz : i64
            %pc = llvm.getelementptr %arr[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %ok = arith.cmpi eq, %err, %c0 : i64
            %e2 = scf.if %ok -> (i64) {
              %cs = arith.addi %cfirst, %i : i64
              %cd = arith.addi %cs, %dc : i64
              %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
              %hv = arith.cmpi ne, %had, %c0 : i64
              %w = scf.if %hv -> (i64) {
                %vp = layout.addr %pc, @pc::@val : !llvm.ptr
                %base = layout.load %vp, @chunk_val::@base : !llvm.ptr -> i64
                %delta = layout.load %vp, @chunk_val::@delta : !llvm.ptr -> i64
                %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
                %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
                %hb = arith.cmpi ne, %base, %c0 : i64
                %nb = scf.if %hb -> (i64) {
                  %x = func.call @foreign_ext(%s, %shd, %bd, %dst, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
                  scf.yield %x : i64
                } else {
                  scf.yield %c0 : i64
                }
                %hd = arith.cmpi ne, %delta, %c0 : i64
                %nbok = arith.cmpi sge, %nb, %c0 : i64
                %wantd = arith.andi %hd, %nbok : i1
                %ndl = scf.if %wantd -> (i64) {
                  %x = func.call @foreign_ext(%s, %shd, %dd, %dst, %now) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
                  scf.yield %x : i64
                } else {
                  scf.yield %c0 : i64
                }
                layout.store %nb, %nvp, @chunk_val::@base : i64, !llvm.ptr
                layout.store %ndl, %nvp, @chunk_val::@delta : i64, !llvm.ptr
                %lens = layout.load %vp, @chunk_val::@lens : !llvm.ptr -> i64
                layout.store %lens, %nvp, @chunk_val::@lens : i64, !llvm.ptr
                %ndok = arith.cmpi sge, %ndl, %c0 : i64
                %both = arith.andi %nbok, %ndok : i1
                %wi = scf.if %both -> (i64) {
                  %x = func.call @install_chunk(%shd, %dst, %cd, %nvp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
                  scf.yield %x : i64
                } else {
                  %x = arith.minsi %nb, %ndl : i64
                  scf.yield %x : i64
                }
                // Descriptors made for a version that was not installed go.
                %wbad = arith.cmpi ne, %wi, %c0 : i64
                scf.if %wbad {
                  %nbpos = arith.cmpi sgt, %nb, %c0 : i64
                  scf.if %nbpos {
                    %cm1 = arith.constant -1 : i64
                    %y = llvm.call @st_ext_ref(%shd, %nb, %cm1) : (!llvm.ptr, i64, i64) -> i64
                  }
                  %ndpos = arith.cmpi sgt, %ndl, %c0 : i64
                  scf.if %ndpos {
                    %cm1 = arith.constant -1 : i64
                    %y = llvm.call @st_ext_ref(%shd, %ndl, %cm1) : (!llvm.ptr, i64, i64) -> i64
                  }
                }
                scf.yield %wi : i64
              } else {
                %x = func.call @install_chunk(%shd, %dst, %cd, %null) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
                scf.yield %x : i64
              }
              scf.yield %w : i64
            } else {
              scf.yield %err : i64
            }
            scf.yield %e2 : i64
          }
          %ok2 = arith.cmpi eq, %ie, %c0 : i64
          %h = scf.if %ok2 -> (i64) {
            %x = func.call @grow_head(%shd, %dst, %dsize, %now) : (!llvm.ptr, i64, i64, i64) -> i64
            scf.yield %x : i64
          } else {
            scf.yield %ie : i64
          }
          llvm.call @st_unlock(%shd) : (!llvm.ptr) -> ()
          scf.yield %h : i64
        } else {
          scf.yield %cm : i64
        }
        scf.yield %r2 : i64
      }
      llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
      llvm.call @free(%arr) : (!llvm.ptr) -> ()
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  // Chunk shift and asset class of live object oid on shard sh (16 and 0
  // when it cannot be read: the caller's size checks report the object).
  func.func private @ogeom(%sh: !llvm.ptr, %oid: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %hv = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    %g = func.call @head_paged(%sh, %oid, %hv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %k = layout.load %hv, @ohead::@kind : !llvm.ptr -> i64
    %ks = func.call @kshift(%k) : (i64) -> i64
    %kcs = layout.constant @KIND_CLASS_SHIFT
    %cl0 = arith.shrui %k, %kcs : i64
    %cl = arith.andi %cl0, %c255 : i64
    %found = arith.cmpi eq, %g, %c1 : i64
    %r = arith.select %found, %ks, %c16 : i64
    %rc = arith.select %found, %cl, %c0 : i64
    return %r, %rc : i64, i64
  }
  // Copies [soff, soff + len) of object src into object dst at doff (dst
  // grows as needed).  When both objects have the same chunk size and soff
  // and doff lie at the same offset inside their chunks, every chunk the range covers whole (and src's
  // last chunk when the range runs to src's end and dst ends no later) is
  // shared by extent reference instead of copied: one lock hold on one
  // shard, foreign descriptors of the same bytes across shards
  // (share_chunks).  The unaligned head and tail are copied.  src == dst
  // copies.  0 | -EINVAL (range past src's end, no such shard) | err.
  func.func @obj_clone_range(%s: !llvm.ptr, %src: i64, %soff: i64, %dst: i64, %doff: i64, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c56 = arith.constant 56 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %shs = func.call @shard_of(%s, %src) : (!llvm.ptr, i64) -> !llvm.ptr
    %shd = func.call @shard_of(%s, %dst) : (!llvm.ptr, i64) -> !llvm.ptr
    %ns = llvm.icmp "eq" %shs, %null : !llvm.ptr
    %nd = llvm.icmp "eq" %shd, %null : !llvm.ptr
    %noshard = arith.ori %ns, %nd : i1
    %ssz = func.call @obj_size(%s, %src) : (!llvm.ptr, i64) -> i64
    %dsz = func.call @obj_size(%s, %dst) : (!llvm.ptr, i64) -> i64
    %send = arith.addi %soff, %len : i64
    %dend = arith.addi %doff, %len : i64
    %wrap1 = arith.cmpi ult, %send, %soff : i64
    %wrap2 = arith.cmpi ult, %dend, %doff : i64
    %past = arith.cmpi ugt, %send, %ssz : i64
    %b0 = arith.ori %wrap1, %wrap2 : i1
    %b1 = arith.ori %b0, %past : i1
    %bad = arith.ori %b1, %noshard : i1
    %serr = arith.cmpi slt, %ssz, %c0 : i64
    %derr = arith.cmpi slt, %dsz, %c0 : i64
    %e0 = arith.select %bad, %einval, %c0 : i64
    %e1 = arith.select %derr, %dsz, %e0 : i64
    %e2 = arith.select %serr, %ssz, %e1 : i64
    %fail = arith.cmpi ne, %e2, %c0 : i64
    %r = scf.if %fail -> (i64) {
      scf.yield %e2 : i64
    } else {
      // Chunks are shared only between objects of the same chunk size
      // and class (a typed column's chunks are typed extents).
      %sg:2 = func.call @ogeom(%shs, %src) : (!llvm.ptr, i64) -> (i64, i64)
      %dg:2 = func.call @ogeom(%shd, %dst) : (!llvm.ptr, i64) -> (i64, i64)
      %samesz0 = arith.cmpi eq, %sg#0, %dg#0 : i64
      %samecl = arith.cmpi eq, %sg#1, %dg#1 : i64
      %samesz = arith.andi %samesz0, %samecl : i1
      %csz = arith.shli %c1, %sg#0 : i64
      %cm = arith.subi %csz, %c1 : i64
      %cmn1 = arith.constant -1 : i64
      %cmask = arith.xori %cm, %cmn1 : i64
      %slo = arith.andi %soff, %cm : i64
      %dlo = arith.andi %doff, %cm : i64
      %aligned0 = arith.cmpi eq, %slo, %dlo : i64
      %aligned = arith.andi %aligned0, %samesz : i1
      %other = arith.cmpi ne, %src, %dst : i64
      %su = arith.addi %soff, %cm : i64
      %a = arith.andi %su, %cmask : i64
      %bfull = arith.andi %send, %cmask : i64
      %toend = arith.cmpi eq, %send, %ssz : i64
      %covers = arith.cmpi uge, %dend, %dsz : i64
      %tailok = arith.andi %toend, %covers : i1
      %b = arith.select %tailok, %send, %bfull : i64
      %some = arith.cmpi ult, %a, %b : i64
      %s1 = arith.andi %aligned, %other : i1
      %share = arith.andi %s1, %some : i1
      %ha = arith.select %share, %a, %send : i64
      %hb = arith.select %share, %b, %send : i64
      // Head [soff, ha), shared [ha, hb), tail [hb, send).
      %hn = arith.subi %ha, %soff : i64
      %rh = func.call @copy_range(%s, %src, %soff, %dst, %doff, %hn) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %hok = arith.cmpi eq, %rh, %c0 : i64
      %rs = scf.if %hok -> (i64) {
        %x = scf.if %share -> (i64) {
          %cfirst = arith.shrui %ha, %sg#0 : i64
          %hbu = arith.addi %hb, %cm : i64
          %clast = arith.shrui %hbu, %sg#0 : i64
          %nc = arith.subi %clast, %cfirst : i64
          %dcs = arith.shrui %doff, %sg#0 : i64
          %scs = arith.shrui %soff, %sg#0 : i64
          %dc = arith.subi %dcs, %scs : i64
          %dhb0 = arith.subi %hb, %soff : i64
          %dsize = arith.addi %doff, %dhb0 : i64
          // Across shards: commit the source shard while the shared bytes
          // are not durable yet, then retry (a few rounds; a source
          // rewritten faster than it commits gives -EAGAIN).
          %ss = arith.shrui %src, %c56 : i64
          %c8r = arith.constant 8 : i64
          %eagain = arith.constant -11 : i64
          %res:2 = scf.while (%k = %c0, %rv = %eagain) : (i64, i64) -> (i64, i64) {
            %more = arith.cmpi ult, %k, %c8r : i64
            %again = arith.cmpi eq, %rv, %eagain : i64
            %go = arith.andi %more, %again : i1
            scf.condition(%go) %k, %rv : i64, i64
          } do {
          ^bb0(%k2: i64, %rv2: i64):
            %first = arith.cmpi eq, %k2, %c0 : i64
            %cmt = scf.if %first -> (i64) {
              scf.yield %c0 : i64
            } else {
              %x = llvm.call @store_commit(%s, %ss) : (!llvm.ptr, i64) -> i64
              scf.yield %x : i64
            }
            %cmok = arith.cmpi eq, %cmt, %c0 : i64
            %y = scf.if %cmok -> (i64) {
              %x = func.call @share_chunks(%s, %src, %cfirst, %nc, %dst, %dc, %dsize) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i64
              scf.yield %x : i64
            } else {
              scf.yield %cmt : i64
            }
            %k3 = arith.addi %k2, %c1 : i64
            scf.yield %k3, %y : i64, i64
          }
          // A composite chunk (store/cdc.mlir) cannot be shared across
          // shards: the range is copied instead.
          %exdev = arith.constant -18 : i64
          %xd = arith.cmpi eq, %res#1, %exdev : i64
          %sr = scf.if %xd -> (i64) {
            %sn = arith.subi %hb, %ha : i64
            %so0 = arith.subi %ha, %soff : i64
            %so = arith.addi %doff, %so0 : i64
            %y = func.call @copy_range(%s, %src, %ha, %dst, %so, %sn) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %res#1 : i64
          }
          scf.yield %sr : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %x : i64
      } else {
        scf.yield %rh : i64
      }
      %sok = arith.cmpi eq, %rs, %c0 : i64
      %rt = scf.if %sok -> (i64) {
        %tn = arith.subi %send, %hb : i64
        %do0 = arith.subi %hb, %soff : i64
        %do = arith.addi %doff, %do0 : i64
        %x = func.call @copy_range(%s, %src, %hb, %dst, %do, %tn) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %rs : i64
      }
      scf.yield %rt : i64
    }
    return %r : i64
  }
  // A new object on `shard` with src's bytes, its chunks sharing src's
  // extents (foreign descriptors when the shard differs).  New id | err.
  func.func @obj_clone_to(%s: !llvm.ptr, %src: i64, %shard: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ssz = func.call @obj_size(%s, %src) : (!llvm.ptr, i64) -> i64
    %sbad = arith.cmpi slt, %ssz, %c0 : i64
    %r = scf.if %sbad -> (i64) {
      scf.yield %ssz : i64
    } else {
      %dummy = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      // The copy has src's asset class, hence its chunk size, so every
      // whole chunk can be shared.
      %cls = func.call @obj_class(%s, %src) : (!llvm.ptr, i64) -> i64
      %clsbad = arith.cmpi slt, %cls, %c0 : i64
      %nid = scf.if %clsbad -> (i64) {
        scf.yield %cls : i64
      } else {
        %x = func.call @obj_create_kind(%s, %shard, %cls, %dummy, %c0) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %nbad = arith.cmpi slt, %nid, %c0 : i64
      %r2 = scf.if %nbad -> (i64) {
        scf.yield %nid : i64
      } else {
        %x = func.call @obj_clone_range(%s, %src, %c0, %nid, %c0, %ssz) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
        %xok = arith.cmpi eq, %x, %c0 : i64
        %y = scf.if %xok -> (i64) {
          scf.yield %nid : i64
        } else {
          %d = func.call @obj_delete(%s, %nid) : (!llvm.ptr, i64) -> i64
          scf.yield %x : i64
        }
        scf.yield %y : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- zero-copy read views (spec §14.2, §15.2) ------------------------------
  // A view of the live object oid from byte off to the end of the chunk
  // holding it (clamped to the size): *pp = the bytes, *refp = the
  // reference to drop with cache_release.  A chunk that is one plain
  // extent is viewed in place in the chunk cache (extent_load_ref): no
  // copy on a hit, and a miss decodes straight into the buffer that becomes
  // resident.  A chunk with deltas is assembled into a private buffer, a
  // hole or the zero tail past a chunk's logical length is a private zeroed
  // buffer.  nocache set: a miss is not entered into the cache (a streaming
  // read, spec §14.2: a large scan leaves the interactive working set
  // alone).  The caller's hint word (@HINTW_NOCACHE: a streaming read) is
  // combined with the object's application hints (store/hint.mlir),
  // including its prefetch distance.  Bytes in the view (0 at or past the
  // end, nothing to release) | -ENOENT | -EINVAL | err.
  func.func @obj_read_view(%s: !llvm.ptr, %oid: i64, %off: i64, %hint0: i64, %pp: !llvm.ptr, %refp: !llvm.ptr) -> i64 {
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %live = arith.constant -1 : i64
    llvm.store %null, %refp : !llvm.ptr, !llvm.ptr
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosh = llvm.icmp "eq" %sh, %null : !llvm.ptr
    %r = scf.if %nosh -> (i64) {
      scf.yield %einval : i64
    } else {
      %geo:2 = func.call @geom_at(%sh, %live, %oid) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %x = func.call @view(%s, %sh, %oid, %geo#0, %geo#1, %off, %hint0, %pp, %refp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // obj_read_view through a pinned resident head (store/heads.mlir
  // obj_head_pin): the size and chunk shift come from the record itself,
  // with no head lookup; -ENOENT once the object was deleted.
  func.func @obj_head_view(%s: !llvm.ptr, %rec: !llvm.ptr, %off: i64, %hint0: i64, %pp: !llvm.ptr, %refp: !llvm.ptr) -> i64 {
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %refp : !llvm.ptr, !llvm.ptr
    %oid = layout.load %rec, @hrec::@oid : !llvm.ptr -> i64
    %size = llvm.call @obj_head_size(%rec) : (!llvm.ptr) -> i64
    %hd = layout.addr %rec, @hrec::@head : !llvm.ptr
    %kind = layout.load %hd, @ohead::@kind atomic monotonic : !llvm.ptr -> i64
    %csh = func.call @kshift(%kind) : (i64) -> i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %x = func.call @view(%s, %sh, %oid, %size, %csh, %off, %hint0, %pp, %refp) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %x : i64
  }
  // The view of object oid (shard sh) of `size` bytes (or an error) in
  // chunks of 1 << csh bytes; *refp is null on entry.
  func.func private @view(%s: !llvm.ptr, %sh: !llvm.ptr, %oid: i64, %size: i64, %csh: i64, %off: i64, %hint0: i64, %pp: !llvm.ptr, %refp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c24 = arith.constant 24 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %enomem = arith.constant -12 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %csz = arith.shli %c1, %csh : i64
    %sbad = arith.cmpi slt, %size, %c0 : i64
    %past = arith.cmpi uge, %off, %size : i64
    %none = arith.ori %sbad, %past : i1
    %x = scf.if %none -> (i64) {
      %e = arith.select %sbad, %size, %c0 : i64
      scf.yield %e : i64
    } else {
      %c = arith.shrui %off, %csh : i64
      %cbase = arith.shli %c, %csh : i64
      %in = arith.subi %off, %cbase : i64
      %room = arith.subi %csz, %in : i64
      %left = arith.subi %size, %off : i64
      %avail = arith.minui %room, %left : i64
      %shard = arith.shrui %oid, %c56 : i64
      %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
      %pcsz = layout.size @pc
      %pc = llvm.alloca %pcsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %vp = layout.addr %pc, @pc::@val : !llvm.ptr
      %k1 = arith.addi %c, %c1 : i64
      %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %oh = llvm.call @st_hint_word(%s, %oid) : (!llvm.ptr, i64) -> i64
      %hint = arith.ori %hint0, %oh : i64
      %kn = layout.constant @HINTW_NOCACHE
      %ncb = arith.andi %hint, %kn : i64
      %put = arith.cmpi eq, %ncb, %c0 : i64
      %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
      %cr = func.call @chunk_paged(%sh, %t, %oid, %k1, %pc) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %had = arith.cmpi sgt, %cr, %c0 : i64
      %crbad = arith.cmpi slt, %cr, %c0 : i64
      %gd = arith.select %crbad, %cr, %c0 : i64
      %delta = layout.load %vp, @chunk_val::@delta : !llvm.ptr -> i64
      %llen = func.call @v_llen(%vp) : (!llvm.ptr) -> i64
      %plain = arith.cmpi eq, %delta, %c0 : i64
      %inside = arith.cmpi ult, %in, %llen : i64
      %p0 = arith.andi %had, %plain : i1
      %direct = arith.andi %p0, %inside : i1
      %gbad = arith.cmpi slt, %gd, %c0 : i64
      // (view, reference, bytes | err)
      %v:3 = scf.if %gbad -> (!llvm.ptr, !llvm.ptr, i64) {
        scf.yield %null, %null, %gd : !llvm.ptr, !llvm.ptr, i64
      } else {
        %w:3 = scf.if %direct -> (!llvm.ptr, !llvm.ptr, i64) {
          %base = layout.load %vp, @chunk_val::@base : !llvm.ptr -> i64
          %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
          %ref = llvm.call @extent_load_ref(%s, %shard, %base, %bd, %hint, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
          %l = llvm.load %lp : !llvm.ptr -> i64
          %ok = llvm.icmp "ne" %ref, %null : !llvm.ptr
          %rest = arith.subi %llen, %in : i64
          %n = arith.minui %avail, %rest : i64
          %vw = llvm.getelementptr %ref[%in] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %nr = arith.select %ok, %n, %l : i64
          scf.yield %vw, %ref, %nr : !llvm.ptr, !llvm.ptr, i64
        } else {
          // Deltas: the assembled chunk; a hole or the zero tail: zeros.
          %asm = arith.andi %had, %inside : i1
          %bsz = arith.select %asm, %csz, %avail : i64
          %buf = llvm.call @cache_ref_alloc(%bsz) : (i64) -> !llvm.ptr
          %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
          %u:3 = scf.if %nobuf -> (!llvm.ptr, !llvm.ptr, i64) {
            scf.yield %null, %null, %enomem : !llvm.ptr, !llvm.ptr, i64
          } else {
            %e = scf.if %asm -> (i64) {
              %y = func.call @load_chunk(%s, %shard, %pc, %buf, %put, %csz) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i1, i64) -> i64
              scf.yield %y : i64
            } else {
              %m = llvm.call @memset(%buf, %z8, %avail) : (!llvm.ptr, i8, i64) -> !llvm.ptr
              scf.yield %c0 : i64
            }
            %ok = arith.cmpi eq, %e, %c0 : i64
            %y:3 = scf.if %ok -> (!llvm.ptr, !llvm.ptr, i64) {
              %o = arith.select %asm, %in, %c0 : i64
              %vw = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              scf.yield %vw, %buf, %avail : !llvm.ptr, !llvm.ptr, i64
            } else {
              llvm.call @cache_release(%buf) : (!llvm.ptr) -> ()
              scf.yield %null, %null, %e : !llvm.ptr, !llvm.ptr, i64
            }
            scf.yield %y#0, %y#1, %y#2 : !llvm.ptr, !llvm.ptr, i64
          }
          scf.yield %u#0, %u#1, %u#2 : !llvm.ptr, !llvm.ptr, i64
        }
        scf.yield %w#0, %w#1, %w#2 : !llvm.ptr, !llvm.ptr, i64
      }
      llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
      llvm.store %v#0, %pp : !llvm.ptr, !llvm.ptr
      llvm.store %v#1, %refp : !llvm.ptr, !llvm.ptr
      %tr = arith.constant true
      func.call @maybe_prefetch(%s, %oid, %hint, %c, %tr) : (!llvm.ptr, i64, i64, i64, i1) -> ()
      scf.yield %v#2 : i64
    }
    return %x : i64
  }
  // ---- application-hinted prefetch (store/hint.mlir) -------------------------
  // After a live read that ended in chunk last: the object's prefetch
  // distance k (hint word bits 32-39) loads chunks last + 1 .. last + k.
  func.func private @maybe_prefetch(%s: !llvm.ptr, %oid: i64, %hint: i64, %last: i64, %live: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ks = layout.constant @HINTW_PF_SHIFT
    %km = layout.constant @HINTW_PF_MASK
    %h = arith.shrui %hint, %ks : i64
    %k = arith.andi %h, %km : i64
    %some = arith.cmpi ne, %k, %c0 : i64
    %go = arith.andi %some, %live : i1
    scf.if %go {
      %next = arith.addi %last, %c1 : i64
      llvm.call @st_prefetch(%s, %oid, %next, %k) : (!llvm.ptr, i64, i64, i64) -> ()
    }
    return
  }
  // Loads chunks [first, first + n) of the live object oid (those inside
  // its size) into the chunk cache: the base and delta extents of each,
  // under the object's hint word.  Chunks loaded | err (the first error in
  // chunk order).  The chunk records are copied in one locked pass
  // (chunks_paged, node reads with the lock dropped, as read_obj), then
  // every chunk that has a record is one iteration of a blocking parallel
  // loop (eager fork, sched/pfor.mlir), so up to @PFOR_BLOCKING_WORKERS
  // device reads are in flight and their decodes overlap (a single chunk
  // loads in the caller).  Concurrent loads of one extent coalesce in
  // extent.mlir.  Measured (store case, test_store_par_read_bench, 32
  // chunks against 32 one-chunk prefetches): the former form, one locked
  // lookup and one device read per lazily split chunk task (grain
  // ceil(n / @CODEC_PAR)), 0.38-0.40x; serving contiguous chunks as runs
  // (read_runs, one 1 MiB device request each) 1.99x; this loop 2.1-3.5x
  // on a contiguous object and 1.9-10x on chunks scattered over the
  // device (4 pinned store runs, one VM at a time).
  // O(n log N) lookups plus the chunks' device reads and decodes.
  func.func @obj_prefetch(%s: !llvm.ptr, %oid: i64, %first: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c56 = arith.constant 56 : i64
    %live = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %kn = layout.constant @HINTW_NOCACHE
    %all = arith.constant -1 : i64
    %sh = func.call @shard_of(%s, %oid) : (!llvm.ptr, i64) -> !llvm.ptr
    %nosh = llvm.icmp "eq" %sh, %null : !llvm.ptr
    %r = scf.if %nosh -> (i64) {
      scf.yield %einval : i64
    } else {
      %geo:2 = func.call @geom_at(%sh, %live, %oid) : (!llvm.ptr, i64, i64) -> (i64, i64)
      %sbad = arith.cmpi slt, %geo#0, %c0 : i64
      %x = scf.if %sbad -> (i64) {
        scf.yield %geo#0 : i64
      } else {
        // The chunks inside the size: [first, min(first + n, chunks)).
        %csz = arith.shli %c1, %geo#1 : i64
        %cm1 = arith.subi %csz, %c1 : i64
        %sz1 = arith.addi %geo#0, %cm1 : i64
        %nall = arith.shrui %sz1, %geo#1 : i64
        %lim0 = arith.addi %first, %n : i64
        %lim = arith.minui %lim0, %nall : i64
        %some = arith.cmpi ult, %first, %lim : i64
        %y = scf.if %some -> (i64) {
          %m = arith.subi %lim, %first : i64
          // Prefetched chunks always enter the cache.
          %h0 = llvm.call @st_hint_word(%s, %oid) : (!llvm.ptr, i64) -> i64
          %nkn = arith.xori %kn, %all : i64
          %hint = arith.andi %h0, %nkn : i64
          // [status words m][pending chunk indices m][chunk records m]
          %pcsz = layout.size @pc
          %slot = arith.addi %pcsz, %c16 : i64
          %bytes = arith.muli %m, %slot : i64
          %arr = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
          %na = llvm.icmp "eq" %arr, %null : !llvm.ptr
          %z = scf.if %na -> (i64) {
            scf.yield %enomem : i64
          } else {
            %list = llvm.getelementptr %arr[%m] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %rb = arith.muli %m, %c16 : i64
            %recs = llvm.getelementptr %arr[%rb] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %shard = arith.shrui %oid, %c56 : i64
            %t = func.call @otree(%sh) : (!llvm.ptr) -> !llvm.ptr
            %rd = llvm.call @st_rd_enter(%s) : (!llvm.ptr) -> i64
            %pgsz = layout.size @st_pager
            %pg = llvm.alloca %pgsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
            llvm.call @st_pager_init(%pg) : (!llvm.ptr) -> ()
            %le = func.call @chunks_paged(%s, %sh, %pg, %t, %oid, %live, %recs, %first, %m) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
            %lok = arith.cmpi eq, %le, %c0 : i64
            %w = scf.if %lok -> (i64) {
              // The chunks that have a record.
              %np = scf.for %i = %c0 to %m step %c1 iter_args(%k = %c0) -> (i64) : i64 {
                %pco = arith.muli %i, %pcsz : i64
                %pc = llvm.getelementptr %recs[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %had = layout.load %pc, @pc::@had : !llvm.ptr -> i64
                %todo = arith.cmpi ne, %had, %c0 : i64
                %k1 = scf.if %todo -> (i64) {
                  %lp = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  llvm.store %i, %lp : i64, !llvm.ptr
                  %kk = arith.addi %k, %c1 : i64
                  scf.yield %kk : i64
                } else {
                  scf.yield %k : i64
                }
                scf.yield %k1 : i64
              }
              %several = arith.cmpi ugt, %np, %c1 : i64
              scf.if %several {
                work.parallel_for %c0 to %np grain %c1 class io blocking {
                ^bb0(%k: i64):
                  func.call @prefetch_rec(%s, %shard, %recs, %list, %arr, %k, %hint) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
                  work.parallel_yield
                }
              } else {
                scf.for %k = %c0 to %np step %c1 : i64 {
                  func.call @prefetch_rec(%s, %shard, %recs, %list, %arr, %k, %hint) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
                }
              }
              // Chunk i: 1 loaded, 0 absent, < 0 its load's error.
              %res:2 = scf.for %i = %c0 to %m step %c1 iter_args(%cnt = %c0, %err = %c0) -> (i64, i64) : i64 {
                %sp = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %v = llvm.load %sp : !llvm.ptr -> i64
                %ok = arith.cmpi eq, %err, %c0 : i64
                %vbad = arith.cmpi slt, %v, %c0 : i64
                %vgood = arith.cmpi sgt, %v, %c0 : i64
                %takeerr = arith.andi %ok, %vbad : i1
                %count = arith.andi %ok, %vgood : i1
                %e2 = arith.select %takeerr, %v, %err : i64
                %one = arith.extui %count : i1 to i64
                %cn = arith.addi %cnt, %one : i64
                scf.yield %cn, %e2 : i64, i64
              }
              %bad = arith.cmpi slt, %res#1, %c0 : i64
              %v = arith.select %bad, %res#1, %res#0 : i64
              scf.yield %v : i64
            } else {
              scf.yield %le : i64
            }
            llvm.call @st_pager_free(%pg) : (!llvm.ptr) -> ()
            llvm.call @st_rd_exit(%s, %rd) : (!llvm.ptr, i64) -> ()
            llvm.call @free(%arr) : (!llvm.ptr) -> ()
            scf.yield %w : i64
          }
          scf.yield %z : i64
        } else {
          scf.yield %c0 : i64
        }
        scf.yield %y : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
  // Loads the base and delta extents of the chunk record list[k] of recs
  // into the cache; status word list[k] of sts gets 1 or the error.
  func.func private @prefetch_rec(%s: !llvm.ptr, %shard: i64, %recs: !llvm.ptr, %list: !llvm.ptr, %sts: !llvm.ptr, %k: i64, %hint: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %pcsz = layout.size @pc
    %lp0 = llvm.getelementptr %list[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %i = llvm.load %lp0 : !llvm.ptr -> i64
    %pco = arith.muli %i, %pcsz : i64
    %pc = llvm.getelementptr %recs[%pco] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %vp = layout.addr %pc, @pc::@val : !llvm.ptr
    %bd = layout.addr %pc, @pc::@bdesc : !llvm.ptr
    %dd = layout.addr %pc, @pc::@ddesc : !llvm.ptr
    %lp = llvm.alloca %c1 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %base = layout.load %vp, @chunk_val::@base : !llvm.ptr -> i64
    %delta = layout.load %vp, @chunk_val::@delta : !llvm.ptr -> i64
    %e1 = func.call @warm(%s, %shard, %base, %bd, %hint, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e2 = func.call @warm(%s, %shard, %delta, %dd, %hint, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %e12 = arith.minsi %e1, %e2 : i64
    %eb = arith.cmpi slt, %e12, %c0 : i64
    %v = arith.select %eb, %e12, %c1 : i64
    %sw = llvm.getelementptr %sts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %sw : i64, !llvm.ptr
    return
  }
  // Loads extent eid (0: none) into the cache and drops the view.  0 | err.
  func.func private @warm(%s: !llvm.ptr, %shard: i64, %eid: i64, %d: !llvm.ptr, %hint: i64, %lp: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %some = arith.cmpi ne, %eid, %c0 : i64
    %r = scf.if %some -> (i64) {
      %v = llvm.call @extent_load_ref(%s, %shard, %eid, %d, %hint, %lp) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr) -> !llvm.ptr
      %ok = llvm.icmp "ne" %v, %null : !llvm.ptr
      %x = scf.if %ok -> (i64) {
        llvm.call @cache_release(%v) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %e = llvm.load %lp : !llvm.ptr -> i64
        scf.yield %e : i64
      }
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }
}
