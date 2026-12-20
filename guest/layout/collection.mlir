// Collection and secondary-index records (guest/store/collection.mlir).
module {
  // Collection/index tree key, as passed to bpt_scan callbacks:
  // collection (coll, key, death epoch); index (idx, skey, oid).
  layout.struct @coll_key expect_size 24 {
    layout.field @id : i64
    layout.field @key : i64
    layout.field @sub : i64
  }

  // Collection tree value.
  layout.struct @coll_val expect_size 16 {
    layout.field @oid : i64
    layout.field @birth : i64           // birth epoch
  }

  // Scan context of sidx_scan.
  layout.struct @sidx_scan_cx expect_size 32 {
    layout.field @skeys : !llvm.ptr     // out: secondary keys (u64 array)
    layout.field @oids : !llvm.ptr      // out: object ids (u64 array)
    layout.field @n : i64
    layout.field @max : i64
  }

  // Views (store/view.mlir): the time index of object heads ("MTIME"),
  // the longest name (a name-tree key is the 8-byte directory id and the
  // name, at most @BPT_KEY_MAX bytes) and the entries view_list copies out
  // per batch under the shard lock.
  layout.const @VIEW_MTIME_IDX = 332126571845
  // Time-index change record (store/lagidx.mlir lag queue, @shard::@lag).
  layout.struct @lag_edit expect_size 32 {
    layout.field @oid : i64
    layout.field @had : i64             // 1: (old, oid) leaves; -1: folded away
    layout.field @old : i64
    layout.field @new : i64             // (new, oid) enters unless @LAG_NONE
  }
  layout.const @LAG_NONE = -1
  // st_lag_drain folds the shards in parallel from this many queued changes
  // (all shards); below it one pass in the caller is cheaper than handing
  // shards to other CPUs (test_store_view_par measures both).
  layout.const @LAG_PAR_MIN = 256
  layout.const @VIEW_NAME_MAX = 247
  layout.const @VIEW_BATCH = 15
  // One listed entry.
  layout.struct @view_ent expect_size 264 {
    layout.field @oid : i64
    layout.field @nlen : i64
    layout.field @name : i8 count 248
  }
  // view_list scan context: the batch, and the key to step over (the
  // previous batch's last) or null.
  layout.struct @view_list_cx expect_size 40 {
    layout.field @ents : !llvm.ptr      // @VIEW_BATCH @view_ent
    layout.field @n : i64
    layout.field @max : i64
    layout.field @skip : !llvm.ptr
    layout.field @slen : i64
  }

  // Key-range partitioned collections (store/partition.mlir).  The
  // persistent directory of collection c is collection @PART_DIR_TAG | c on
  // shard 0: key = a partition's lower bound, value = its shard.
  layout.const @PART_DIR_TAG = 2305843009213693952
  layout.const @PART_MAX = 32
  // Buckets of the lock-free directory index (store/partition.mlir).
  layout.const @PDIR_BUCKETS = 256
  layout.const @PART_SPLIT_OPS = 2048
  layout.const @PART_SPLIT_MIN = 64    // demand before an overload-driven split
  // RAM directory of one collection; partition i covers [lo[i], lo[i+1]).
  layout.struct @pdir expect_size 2632 {
    layout.field @next : !llvm.ptr      // all directories (@store::@parts)
    layout.field @hnext : !llvm.ptr     // same bucket of @store::@parts_idx
    layout.field @coll : i64
    layout.field @n : i64
    layout.field @splitting : i64       // partition being split, -1 none
    layout.field @version : i64         // bumped by every published split
    layout.field @lo : i64 count 32
    layout.field @shard : i64 count 32
    layout.field @ops : i64 count 32    // service demand since the last split
    layout.field @inflight : i64 count 32
    layout.field @rv : !llvm.ptr        // published root vector (@prv; release / acquire)
    layout.field @cmutex : i64          // one batch closer or splitter at a time
    layout.field @seq : i64             // edit sequence numbers
    layout.field @pend : @ppend count 32   // per-partition pending edits
  }

  // `obj pcoll load` input (apps/cmd_objx.mlir): the pairs read so far.
  layout.struct @pload_cx expect_size 56 {
    layout.field @st : !llvm.ptr
    layout.field @coll : i64
    layout.field @keys : !llvm.ptr
    layout.field @oids : !llvm.ptr
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @err : i64
  }

  // Partition batches (store/partition.mlir, spec 34.2): a partition's
  // pending list closes at @PEND_BATCH edits, when its oldest edit is
  // @PEND_DEADLINE_NS old (store time, the maintenance task) or when a
  // caller asks (pcoll_flush).
  layout.const @PEND_BATCH = 64
  layout.const @PEND_DEADLINE_NS = 10000000
  layout.const @PEDIT_PUT = 0
  layout.const @PEDIT_DEL = 1
  layout.struct @pedit expect_size 32 {
    layout.field @key : i64
    layout.field @oid : i64
    layout.field @op : i64              // @PEDIT_*
    layout.field @seq : i64
  }
  layout.struct @ppend expect_size 48 {
    layout.field @lock : i64
    layout.field @buf : !llvm.ptr       // @pedit array
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @t0 : i64              // store time of the oldest pending edit
    layout.field @pub : i64             // highest edit sequence published
  }
  // Root vector: the immutable published descriptor of a partitioned
  // collection (bounds, shards, published sequence per partition), read
  // without a lock inside the store's reader epoch.
  layout.struct @prv expect_size 792 {
    layout.field @n : i64
    layout.field @version : i64
    layout.field @moving : i64          // partition whose entries move (split), -1 none
    layout.field @lo : i64 count 32
    layout.field @shard : i64 count 32
    layout.field @pub : i64 count 32
  }

  // Scan context of coll_scan.
  layout.struct @coll_scan_cx expect_size 40 {
    layout.field @keys : !llvm.ptr      // out: collection keys (u64 array)
    layout.field @oids : !llvm.ptr      // out: object ids (u64 array)
    layout.field @n : i64
    layout.field @max : i64
    layout.field @at : i64              // epoch, -1 live
  }

  // snap_info output (store/snapshot.mlir).
  layout.struct @snap_info_out expect_size 24 {
    layout.field @kind : i64
    layout.field @epoch : i64
    layout.field @oid : i64             // source object id
  }

  // One collection's batch close as a task of st_parts_tick / st_parts_flush
  // (store/partition.mlir).
  layout.struct @pdir_job expect_size 32 {
    layout.field @store : !llvm.ptr
    layout.field @dir : !llvm.ptr
    layout.field @rc : i64
    layout.field @pad : i64
  }
}
