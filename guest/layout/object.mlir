// Object store object, snapshot and cleaner records (guest/store/object.mlir,
// snapshot.mlir, cleaner.mlir): object tree keys and values, snapshot
// records, write plans and the scan contexts of the tree walks.
module {
  // Object (and collection) tree key: (k0, k1, death epoch).
  layout.struct @okey expect_size 24 {
    layout.field @k0 : i64              // object id / scope / snapshot id
    layout.field @k1 : i64              // 0 head, c + 1 chunk c, 2^63 list
    layout.field @death : i64           // 2^64 - 1 for the live version
  }

  // Object head value (oid, 0, death).
  layout.struct @ohead expect_size 32 {
    layout.field @size : i64
    layout.field @mtime : i64
    layout.field @kind : i64            // kind word, below
    layout.field @birth : i64
  }
  // Head kind word: record type in bits 0-7 (0 object, 1 object snapshot,
  // 2 shard snapshot, 3 volume snapshot), for objects the asset class
  // (@ASSET_*) in bits 8-15, the chunk shift minus 16 in bits 16-23
  // (chunks of 64 KiB << that, fixed at creation by the class) and, for a
  // typed table (an @ASSET_COL_I64 object of k-value rows,
  // store/tcoltab.mlir), k - 1 in bits 24-27 (0: a single column).
  layout.const @KIND_CLASS_SHIFT = 8
  layout.const @KIND_CSHIFT_SHIFT = 16
  layout.const @KIND_COLS_SHIFT = 24
  layout.const @ASSET_BYTES = 0               // byte object, 64 KiB chunks
  layout.const @ASSET_IMAGE = 1               // image, 128 KiB chunks
  layout.const @ASSET_AUDIO = 2               // audio, 256 KiB chunks
  layout.const @ASSET_VIDEO = 3               // video, 256 KiB chunks
  // Typed columns (store/tcol.mlir): 64 KiB chunks of 8192 little-endian
  // i64 or f64 values stored as typed encoded extents (@CODEC_TCOL);
  // every write and truncation is 8-byte aligned.
  layout.const @ASSET_COL_I64 = 4
  layout.const @ASSET_COL_F64 = 5
  layout.const @ASSET_CLASSES = 6
  // Largest chunk (logical bytes of one extent).
  layout.const @CHUNK_MAX = 262144
  // Typed descriptor of an asset (store/asset.mlir): format code and
  // geometry; persisted packed in the index entry (@ASSET_IDX, oid, 0).
  layout.struct @asset_desc expect_size 32 {
    layout.field @fmt : i64             // format code
    layout.field @a : i64               // width | sample rate (< 2^24)
    layout.field @b : i64               // height | channels (< 2^24)
    layout.field @c : i64               // bytes per pixel | bits per sample | fps (< 256)
  }
  layout.const @ASSET_IDX = 280570840404        // "ASSET"

  // Chunk value (oid, c + 1, death).
  layout.struct @chunk_val expect_size 32 {
    layout.field @base : i64            // base extent id
    layout.field @delta : i64           // delta extent id or 0
    layout.field @lens : i64            // logical length | delta length << 32
    layout.field @birth : i64
  }

  // Delta record header inside a delta extent; the bytes follow.
  layout.struct @delta_hdr expect_size 8 {
    layout.field @off : i32
    layout.field @len : i32
  }

  // Snapshot record value (snap, 0, live); shares @ohead's kind slot.
  layout.struct @snap_rec expect_size 32 {
    layout.field @src : i64             // source oid, 0 for shard snapshots
    layout.field @ctime : i64
    layout.field @kind : i64            // 1 object snapshot, 2 shard snapshot
    layout.field @epoch : i64
  }

  // Snapshot list entry value (scope, 2^63, s).
  layout.struct @snap_ent expect_size 32 {
    layout.field @snap : i64
    layout.field @pad : i64 count 3
  }

  // Sweep batch entry: a history version (value words: object or
  // collection value).
  layout.struct @hist_ent expect_size 64 {
    layout.field @key : @okey
    layout.field @val : i64 count 4
    layout.field @flag : i64
  }

  // Sweep batch context (bpt_scan callback cb_batch).
  layout.struct @sweep_cx expect_size 64 {
    layout.field @buf : !llvm.ptr       // @hist_ent array
    layout.field @n : i64
    layout.field @examined : i64
    layout.field @last : @okey          // last key seen
    layout.field @objt : i64            // object tree (1) or not (0)
    layout.field @pad : i64
  }

  // One change objw_apply made, undone in reverse order when a later step
  // fails (store/object.mlir objw_apply).  @op: @UNDO_REF (an extent
  // reference taken: drop it again; a new extent's only reference, so the
  // extent goes), @UNDO_PUT (object tree key (oid, @k1, @k2) set: restore
  // @val when @had, else delete the key), @UNDO_HEAD (the head set:
  // restore @val when @had, else delete it).
  layout.struct @objw_undo expect_size 64 {
    layout.field @op : i64
    layout.field @k1 : i64              // extent id for @UNDO_REF
    layout.field @k2 : i64
    layout.field @had : i64
    layout.field @val : i64 count 4     // old @chunk_val or @ohead
  }
  layout.const @UNDO_REF = 1
  layout.const @UNDO_PUT = 2
  layout.const @UNDO_HEAD = 3

  // Prepared object write plan (objw_prepare).
  layout.struct @objw_plan expect_size 136 {
    layout.field @st : !llvm.ptr
    layout.field @shard : !llvm.ptr
    layout.field @oid : i64
    layout.field @off : i64
    layout.field @len : i64
    layout.field @nchunks : i64
    layout.field @create : i64
    layout.field @first : i64           // first chunk
    layout.field @chunks : !llvm.ptr    // @pc array
    layout.field @shard_idx : i64
    layout.field @flags : i64           // @OBJW_TRUNC | @OBJW_EXPECT
    layout.field @expect : i64          // @OBJW_EXPECT: required head size
    layout.field @cshift : i64          // the object's chunk shift
    layout.field @kind : i64            // creation: the new head's kind word
    layout.field @rfreq : i64           // decayed reads of the object (heads)
    layout.field @wfreq : i64           // decayed writes (follows @rfreq)
    layout.field @ctype : i64           // typed column: @TCOL_I64 | @TCOL_F64, 0 otherwise
  }
  // Most delta records in one chunk's chain (spec §14.3: bounded depth and
  // bytes; a read applies at most this many).
  layout.const @DELTA_DEPTH_MAX = 8
  // Plan flags.  TRUNC: the object ends at `off` (its chunk there is
  // rewritten shorter, later chunks dropped); EXPECT: the plan applies only
  // while the head size is still `expect` (obj_append), else -EAGAIN.
  layout.const @OBJW_TRUNC = 1
  layout.const @OBJW_EXPECT = 2

  // Per-chunk record of a plan (also used by reads).
  layout.struct @pc expect_size 296 {
    layout.field @chunk : i64
    layout.field @val : @chunk_val      // expected value
    layout.field @had : i64             // value present
    layout.field @kind : i64            // 1 new extent, 2 delta, 3 shared duplicate
    layout.field @buf : !llvm.ptr       // stored bytes
    layout.field @slen : i64            // stored length
    layout.field @codec : i64
    layout.field @crc : i64
    layout.field @llen : i64            // new logical length
    layout.field @fp0 : i64             // fingerprint
    layout.field @fp1 : i64
    layout.field @dup : i64             // duplicate extent id
    layout.field @dlen : i64            // new delta length
    layout.field @addr : i64            // appended address
    layout.field @wlen : i64            // written bytes
    layout.field @bdesc : @extent       // base descriptor
    layout.field @ddesc : @extent       // delta descriptor
    layout.field @maddr : i64           // appended second copy (@SB_MIRROR)
    layout.field @ddepth : i64          // delta depth of the expected value
    layout.field @direct : i64          // @addr placed in the direct stream, written by objw_direct
  }
  // @pc::@kind of a chunk record a run read served (store/object.mlir
  // read_runs); the largest device span of one run read.
  layout.const @PC_SERVED = 9
  layout.const @RUN_SPAN_MAX = 1048576
  // Runs of one read served at once (store/object.mlir read_runs): the
  // runs are split into at most this many parallel loop units, each
  // serving its runs in order, so at most @RUN_PAR run buffers of up to
  // @RUN_SPAN_MAX bytes and device requests are in flight per read.
  layout.const @RUN_PAR = 8
  // Restarts of a read's chunk lookups (store/object.mlir chunks_paged)
  // after which its remaining node reads happen under the shard lock.
  layout.const @READ_RESTARTS = 4
  // Write-section read-ahead (store/object.mlir wra_run): at most
  // @WRA_FILLS node reads with the shard lock dropped per pass, over the
  // keys of at most @WRA_CHUNKS chunk records (a write set far below
  // @BPT_RESIDENT_MAX resident nodes, so the paths read ahead are still
  // resident when the write section runs).
  layout.const @WRA_FILLS = 16
  layout.const @WRA_CHUNKS = 64

  // Resident live head of an object (store/heads.mlir): a SIEVE queue node,
  // the id, the head, the reference bit, the pin count and the dead flag
  // (deleted while pinned).
  layout.struct @hrec expect_size 104 {
    layout.field @node : @ilist_node    // first: a ring node is its record
    layout.field @oid : i64
    layout.field @head : @ohead
    layout.field @ref : i64
    layout.field @pins : i64
    layout.field @dead : i64
    layout.field @reads : i64           // decayed read count (st_head_note)
    layout.field @writes : i64          // decayed write count
    layout.field @tdecay : i64          // store time of the last halving
  }
  // Access counts halve every @FREQ_HALF_NS (exponential decay with a
  // one-second half-life).
  layout.const @FREQ_HALF_NS = 1000000000
  // Per-shard head table: map oid -> @hrec, SIEVE queue (oldest first),
  // its hand, counters.
  layout.struct @htab expect_size 56 {
    layout.field @map : !llvm.ptr       // lib/container/hashmap.mlir
    layout.field @ring : @ilist_node
    layout.field @hand : !llvm.ptr      // next record the sweep examines (null: the oldest)
    layout.field @n : i64
    layout.field @hits : i64
    layout.field @misses : i64
  }
  // Resident heads per shard.
  layout.const @HEADS_MAX = 4096

  // Chunk collection scan context (cb_collect).
  layout.struct @collect_cx expect_size 32 {
    layout.field @vec : !llvm.ptr       // @coll_ent array
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @at : i64              // epoch, -1 live
  }
  layout.struct @coll_ent expect_size 40 {
    layout.field @k1 : i64
    layout.field @val : @chunk_val      // chunk value, or the head
  }

  // Cleaner scan context.
  layout.struct @clean_cx expect_size 56 {
    layout.field @shard : !llvm.ptr
    layout.field @lo : i64
    layout.field @hi : i64
    layout.field @vec : !llvm.ptr
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @esize : i64           // element size
  }

  // Delta-owner chunk search of the cleaner (cb_owner_chunk).
  layout.struct @owner_cx expect_size 16 {
    layout.field @eid : i64             // delta extent sought
    layout.field @chunk : i64           // chunk found
  }

  // A victim of a parallel cleaner pass: its byte range and copied summary.
  layout.struct @clean_victim expect_size 40 {
    layout.field @seg : i64
    layout.field @lo : i64
    layout.field @hi : i64
    layout.field @sum : !llvm.ptr       // @pair array (sum_copy)
    layout.field @n : i64               // summary entries, < 0: copy failed
  }
  // One shard's cleaning job in a pass (a task per shard).
  layout.struct @clean_job expect_size 40 {
    layout.field @st : !llvm.ptr
    layout.field @shard : i64
    layout.field @victims : !llvm.ptr   // @clean_victim array
    layout.field @nvict : i64
    layout.field @result : i64
  }
  // Shard jobs of one cleaner pass, claimed in index order by a bounded
  // set of workers (store/cleaner.mlir clean_worker).
  layout.struct @clean_pool expect_size 24 {
    layout.field @jobs : !llvm.ptr      // @clean_job array
    layout.field @njobs : i64
    layout.field @next : i64            // next unclaimed job (atomic)
  }
  // Victims per cleaner pass (top scores of one scan).
  layout.const @CLEAN_VICTIMS = 4

  // Extent collected by the cleaner.
  layout.struct @victim_ext expect_size 72 {
    layout.field @eid : i64
    layout.field @desc : @extent
  }

  // `obj create ... -` (apps/cmd_objp.mlir): the object filled from the
  // pipeline input one window at a time, at most two windows beyond the
  // shard's durable frontier (store/frontier.mlir).
  layout.const @OBJIN_WINDOW = 1048576
  layout.struct @objin_cx expect_size 96 {
    layout.field @st : !llvm.ptr
    layout.field @shard : i64
    layout.field @class : i64
    layout.field @id : i64              // object, -1 before the first window
    layout.field @buf : !llvm.ptr       // @OBJIN_WINDOW bytes
    layout.field @n : i64               // bytes in @buf
    layout.field @total : i64           // bytes written to the object
    layout.field @ticket : i64          // group of the last window written, -1 none
    layout.field @windows : i64
    layout.field @waits : i64           // windows the writer waited to become durable
    layout.field @err : i64
    layout.field @pad : i64
  }
}
