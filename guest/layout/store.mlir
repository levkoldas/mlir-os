// Object store records (guest/store/store_{api,sb,log}.mlir, spec §12-§15): the mounted
// volume, its shards, the segment table and segment summaries, the on-disk
// superblock, checkpoint and commit record images, and the extent
// descriptor.
module {
  // On-disk format identity (superblock @version): the one format this
  // build writes and mounts (store/store_sb.mlir sb_valid); a superblock
  // with any other value is not a valid superblock.  There are no readers
  // of other formats.
  layout.const @STORE_VERSION = 8

  // Superblock / store flags.
  layout.const @SB_PMEM = 1                   // metadata on virtio-pmem
  layout.const @SB_FUA = 2                    // writethrough (store_set_fua)
  layout.const @SB_CRYPT = 4                  // extents sealed (store/crypt.mlir)
  layout.const @SB_MIRROR = 8                 // every extent stored twice (store/scrub.mlir)

  // Extent codec word (@extent::@codec low 32 bits): codec id in bits 0-7,
  // flags above.
  layout.const @EXT_CODEC_MASK = 255
  layout.const @EXT_SEALED = 256              // AES-GCM-SIV sealed stored bytes
  layout.const @EXT_DELTA = 512               // delta extent: @fp[1] names its object
  layout.const @EXT_PINNED = 1024             // never recompressed (a dictionary)
  // Inline extent: the stored bytes (at most @INLINE_MAX, raw) live in the
  // descriptor itself, in @lba, @fp[0], @fp[1] and @mirror, inside the
  // extent tree's leaf; no device bytes, summary entry or fingerprint.
  layout.const @EXT_INLINE = 2048
  layout.const @INLINE_MAX = 32
  // Recompressed by the cleaner for cold data (Zstandard level 19, with or
  // without a dictionary): never recompressed again.
  layout.const @EXT_COLD = 4096
  // Persistent deduplication candidate index: secondary-index entries
  // (@FP_IDX, fingerprint word 0, extent id) in the shard's index tree,
  // written with the descriptor they describe ("FPIDX").
  layout.const @FP_IDX = 302188823640
  // In-memory pre-check of that index (@shard::@fpf, a blocked Bloom
  // filter of lib/container/bloom.mlir): bits per key, and the fewest keys
  // a (re)built filter is sized for.
  layout.const @FPF_BITS_PER_KEY = 10
  layout.const @FPF_MIN_KEYS = 4096
  // Codec 3: Zstandard with dictionary (codec word bits 16-31) of
  // store/dict.mlir.
  layout.const @CODEC_ZSTD_DICT = 3
  // Composite extent (store/cdc.mlir): the stored bytes are a list of
  // @cdc_ref slices of piece extents of the same shard, which hold one
  // reference per list entry, recorded as secondary-index entries
  // (@COMP_IDX, composite id, slot) -> piece id.
  layout.const @CODEC_COMPOSITE = 4
  layout.const @COMP_IDX = 289093275736          // "COMPX"
  // Codec 5: typed column extent (store/tcol.mlir): frame-of-reference
  // bit-packed i64 blocks or ALP-encoded f64 blocks; logical bytes are the
  // raw values.
  layout.const @CODEC_TCOL = 5
  // Objects queued for background content-defined deduplication:
  // (@CDC_IDX, 0, object id) in their shard's index tree.
  layout.const @CDC_IDX = 1128547153             // "CDCQ"
  // Imported objects (store/origin.mlir): forward index entries
  // (@ORIGIN_IDX, oid, origin volume) -> origin id in the shard's index
  // tree, reverse name-tree keys @ORIGIN_KEY_TAG || volume || id -> oid.
  layout.const @ORIGIN_IDX = 340682950478        // "ORIGN"
  layout.const @ORIGIN_KEY_TAG = 79              // 'O'
  // FastCDC piece bounds (bytes) and the most pieces of one chunk.
  layout.const @CDC_MIN = 2048
  layout.const @CDC_NORMAL = 8192
  layout.const @CDC_MAX = 16384
  layout.const @CDC_PIECES = 40
  // store_cdc_dedup: chunks per round (planned in parallel, installed in
  // order) and per planning task.  test_store_cdc_par_bench (4 vCPUs
  // pinned to host E-cores 12-15, all SCHED_RR, 3 boots; the serial
  // reference also commits per chunk): grain 1 4.20x, 8.38x, 7.08x; grain
  // 0 (the runtime's sampled grain, one chunk alone first) 3.33x, 3.04x,
  // 5.10x.  A chunk's plan is milliseconds of hashing and lookups.
  layout.const @CDC_ROUND = 16
  layout.const @CDC_PLAN_GRAIN = 1
  layout.struct @cdc_ref expect_size 16 {
    layout.field @eid : i64
    layout.field @off : i32
    layout.field @len : i32
  }
  // One FastCDC piece of the chunk being converted.
  layout.struct @cdc_piece expect_size 72 {
    layout.field @off : i64               // in the chunk
    layout.field @len : i64
    layout.field @fp : i64 count 2
    layout.field @eid : i64               // existing extent with these bytes, 0 none
    layout.field @local : i64             // earlier piece with these bytes, -1 none
    layout.field @buf : !llvm.ptr         // encoded (and sealed) bytes of a new piece
    layout.field @slen : i64
    layout.field @codec : i64             // codec word (without the crc)
  }
  // One chunk's plan in a store_cdc_dedup round (phase 1 -> phase 2).
  layout.struct @cdc_plan expect_size 144 {
    layout.field @val : @chunk_val      // the chunk record read in phase 1
    layout.field @bd : @extent          // its base descriptor
    layout.field @llen : i64
    layout.field @np : i64              // pieces planned, 0 left alone
    layout.field @res : i64             // shared bytes planned | err
    layout.field @ps : !llvm.ptr        // @cdc_piece x @CDC_PIECES
    layout.field @chunk : !llvm.ptr     // decoded bytes (64 KiB)
    layout.field @done : i64            // installed
  }
  layout.const @DICT_SHIFT = 16
  layout.const @DICT_COLL = 387692708692        // "ZDICT"
  layout.const @DICT_MAX = 16
  layout.const @DICT_CAP = 16384
  layout.const @DICT_SAMPLES = 64
  layout.const @DICT_SAMPLE_BYTES = 4096
  // store_dict_train: extent records scanned per shard-lock hold, and
  // samples per decode task.  test_store_dict_par_bench (4 vCPUs pinned to
  // host E-cores 12-15, all SCHED_RR, 3 boots): store_dict_sample 1.71,
  // 1.40, 1.44 ms against the serial sampling's 4.57, 3.92, 4.26 ms
  // (2.7-3.0x) with grain 1; a 4 KiB prefix decode is tens of us.
  layout.const @DICT_SCAN_BATCH = 32
  layout.const @DICT_DECODE_GRAIN = 1
  layout.struct @dict_cx expect_size 48 {
    layout.field @vec : !llvm.ptr       // @victim_ext candidates
    layout.field @n : i64
    layout.field @cap : i64
    layout.field @seen : i64            // records this batch
    layout.field @batch : i64
    layout.field @last : i64            // last extent id seen
  }
  layout.const @DICT_TRIGGER = 64
  // Sealed stored bytes: nonce (12) || ciphertext || tag (16).
  layout.const @SEAL_OVERHEAD = 28
  // Volume key derivation: Argon2id with the second recommended option of
  // RFC 9106 §4 (64 MiB, 3 passes, 4 lanes), recorded per volume.
  layout.const @KDF_M_KIB = 65536
  layout.const @KDF_PASSES = 3
  layout.const @KDF_LANES = 4

  // Growable vector of 16-byte {a, b} pairs owned by a shard (pv_push,
  // pv_take in store/store_api.mlir).
  layout.struct @pvec expect_size 24 {
    layout.field @buf : !llvm.ptr       // alloc'd {a, b} pairs, or null
    layout.field @n : i64
    layout.field @cap : i64
  }
  layout.struct @pair expect_size 16 {
    layout.field @a : i64
    layout.field @b : i64
  }

  // Unwritten segment range collected by a commit (take_ranges).
  layout.struct @range expect_size 24 {
    layout.field @addr : i64
    layout.field @len : i64
    layout.field @buf : !llvm.ptr
  }

  // One commit's phases (store/store_log.mlir commit_prep / commit_done).
  layout.struct @commit_cx expect_size 64 {
    layout.field @sh : !llvm.ptr
    layout.field @img : !llvm.ptr             // commit record image (4 KiB)
    layout.field @rec : i64                   // record address > 0, 0 nothing to do, < 0 error
    layout.field @frees : !llvm.ptr           // {address, length} pairs freed by the commit
    layout.field @nfrees : i64
    layout.field @ranges : !llvm.ptr          // @range array to write
    layout.field @nranges : i64
    layout.field @type : i64                  // record type: 1 normal, 2 prepared
  }
  // One per-shard task of a fork/join group (store_reclaim, the
  // maintenance jobs): its shard (or other subject) and its result.
  layout.struct @shard_job expect_size 16 {
    layout.field @sh : !llvm.ptr
    layout.field @rc : i64
  }
  // One concurrent range write of st_write_ranges.
  layout.struct @range_job expect_size 32 {
    layout.field @store : !llvm.ptr
    layout.field @range : !llvm.ptr
    layout.field @cls : i64
    layout.field @rc : i64
  }

  // Persistent state of a shard (working copy in the shard, durable copy,
  // checkpoint and commit record images).
  layout.struct @shard_state expect_size 384 {
    layout.field @roots : i64 count @TREES   // tree root addresses, by @TREE_*
    layout.field @next_seq : i64        // next object sequence
    layout.field @next_ext : i64        // next extent id
    layout.field @rec_addr : i64        // next commit record address
    layout.field @rec_seq : i64         // next commit record sequence
    layout.field @snap_epoch : i64      // snapshot epoch (store/snapshot.mlir)
    layout.field @zero : i64
    layout.field @objects : i64
    layout.field @time : i64            // last commit time
    layout.field @pad : i64 count 35
  }

  // Shard statistics: indices of @shard::@stats.
  layout.const @SHST_COMMITS = 0
  layout.const @SHST_DEDUP = 1
  layout.const @SHST_DELTAS = 2
  layout.const @SHST_EXTENTS = 3
  layout.const @SHST_LOGICAL = 4
  layout.const @SHST_STORED = 5
  layout.const @SHST_MERGES = 6
  layout.const @SHST_RAWSKIP = 7              // chunks stored raw without trying a codec
  layout.const @SHST_DELTA_DEPTH = 8          // deltas refused: chain at @DELTA_DEPTH_MAX
  layout.const @SHST_DELTA_READHOT = 9        // deltas refused: object read-hot
  layout.const @SHST_RAW_REWRITE = 10         // write-hot rewrites stored raw
  layout.const @SHST_DIRECT = 11              // extents written straight from the prepared buffer
  layout.const @SHST_RUN_READS = 12           // run reads (one device read for contiguous chunks)
  layout.const @SHST_RUN_CHUNKS = 13          // chunks served by run reads
  layout.const @SHST_NODE_UNLOCKED = 14       // B+tree nodes read with the shard lock dropped (pager)
  layout.const @SHST_COUNT = 15
  // Chunk codec options (extent_encode; the write-path cost model of
  // store/codec.mlir chooses among the first @COPTS).
  layout.const @COPT_RAW = 0
  layout.const @COPT_LZ4 = 1                  // LZ4 level 1
  layout.const @COPT_LZ4HC = 2                // LZ4 level 9 (hash chains)
  layout.const @COPT_ZSTD = 3                 // Zstandard level 3
  layout.const @COPTS = 4
  layout.const @COPT_COLD = 4                 // Zstandard level 19 (cleaner)
  // Cost model constants: every @CODEC_PROBE-th chunk of a shard tries the
  // options in turn; @CODEC_READS expected decodes per written chunk;
  // device ns per KiB before the first measurement (about 1 GB/s); decode
  // ns per KiB before the first measured decode (the reference decoders'
  // published single-core speeds, ~4 GB/s LZ4 and ~1 GB/s Zstandard).
  layout.const @CODEC_PROBE = 32
  layout.const @CODEC_READS = 1
  layout.const @CODEC_DEV_PRIOR = 1000
  layout.const @CODEC_DEC_LZ4 = 250
  layout.const @CODEC_DEC_ZSTD = 1000
  // A multi-chunk write prepares its chunks, and a multi-chunk read or
  // prefetch loads them, in at most this many parallel units
  // (store/object.mlir prepare_all, read_chunks, run_serve, obj_prefetch).
  layout.const @CODEC_PAR = 8
  // Extents per scrub verification task (store/scrub.mlir scrub_shard); a
  // shard of at most this many is verified in the scrubbing task.
  layout.const @SCRUB_BLOCK = 64
  // Per-shard codec cost model (store/codec.mlir); averages are EWMAs.
  layout.struct @codec_model expect_size 168 {
    layout.field @ratio : i64 count @COPTS    // stored / logical, 1/65536 units
    layout.field @enc : i64 count @COPTS      // encode CPU ns per logical KiB
    layout.field @n : i64 count @COPTS        // encodes measured
    layout.field @chosen : i64 count @COPTS   // chunks stored per option (raw: any reason)
    layout.field @chunks : i64                // decisions taken (probe schedule)
    layout.field @cpu_skip : i64              // stored raw by the cost model
    layout.field @probes : i64
    layout.field @enc_ns : i64                // write-path encode CPU ns
    layout.field @helped : i64                // chunks prepared by parallel chunk tasks
  }
  // Placement classes (allocation streams of a shard, spec §13.1, §14.5):
  // metadata blocks, hot data (small and overwritten writes, deltas), and
  // cold data (cleaner relocations and large writes of >= @PLACE_LARGE
  // bytes: long-lived bytes kept apart from short-lived ones).
  layout.const @PLACE_META = 0
  layout.const @PLACE_HOT = 1
  layout.const @PLACE_COLD = 2
  layout.const @PLACE_MIRROR = 3              // second copies (@SB_MIRROR)
  // Large writes (>= @PLACE_LARGE): segments without a RAM image; the
  // writer reserves 4 KiB-aligned space and writes the prepared extent
  // buffer to the device itself (store/object.mlir objw_direct).
  layout.const @PLACE_DIRECT = 4
  layout.const @PLACE_CLASSES = 5
  layout.const @PLACE_LARGE = 262144

  // Tree indices of @shard::@trees.  The name tree has byte keys
  // (directory id || name, store/view.mlir; used on shard 0), the others
  // word keys.
  layout.const @TREE_OBJ = 0
  layout.const @TREE_EXT = 1
  layout.const @TREE_COLL = 2
  layout.const @TREE_SIDX = 3
  layout.const @TREE_NAME = 4
  layout.const @TREES = 5

  // Node reads outside the shard lock (store/store_log.mlir, "Node reads
  // outside the shard lock"): the pager of one restartable locked
  // section, on its stack.  A device node read inside the section
  // returns -EAGAIN and names the node in @miss (with @defer set); the
  // section's owner reads it with the lock dropped into a page of the
  // stash, which later reads of that address copy from.
  layout.const @PAGER_MAX = 64
  layout.struct @st_pager expect_size 1048 {
    layout.field @defer : i64               // device reads defer (1) or run under the lock (0)
    layout.field @miss : i64                // node address a deferred read needed, 0 none
    layout.field @n : i64                   // stashed images
    layout.field @addr : i64 count @PAGER_MAX
    layout.field @page : !llvm.ptr count @PAGER_MAX
  }

  layout.struct @shard expect_size 2088 {
    layout.field @lock : @mutex                // st_lock (store/store_api.mlir)
    layout.field @store : !llvm.ptr
    layout.field @index : i64
    layout.field @trees : @bpt_tree count @TREES   // object, extent, collection, index, name
    layout.field @commitq : @fc               // flat-combining queue (core/delegate)
    layout.field @ws : @shard_state           // working state
    layout.field @ds : @shard_state           // durable state
    layout.field @open_seg : i64 count @PLACE_CLASSES   // open segment per @PLACE_* class, -1 none
    layout.field @open_off : i64 count @PLACE_CLASSES
    layout.field @dirty : i64
    layout.field @frees : @pvec               // freed after the next commit
    layout.field @held : @pvec                // frees held for a decision
    layout.field @sweeps : @pvec              // snapshot sweep queue
    layout.field @chain : @pvec               // chain blocks since checkpoint
    layout.field @closed : @pvec              // closed segments to write
    layout.field @reserve_ok : i64            // operations running that may open relocation-reserve segments (cleaner relocation, two-phase commit), atomic
    layout.field @stats : i64 count @SHST_COUNT   // @SHST_*
    layout.field @codec : @codec_model        // write-path codec choice
    layout.field @heads : !llvm.ptr           // resident head table (store/heads.mlir)
    layout.field @segcache : i64 count @SEG_BATCH   // free segments taken in a batch (store/segalloc.mlir), -1 none
    layout.field @lag : @pvec                 // time-index change queue (store/lagidx.mlir @lag_edit)
    layout.field @durable : i64               // durable frontier: record sequence after the last durable commit (store/frontier.mlir)
    layout.field @fpf : !llvm.ptr             // @FP_IDX pre-check filter, null until built
    layout.field @pmem_rot : i64              // pm_alloc: words past this shard's share of the map
    layout.field @pager : !llvm.ptr           // @st_pager of the lock holder's section, null none (store_log.mlir)
  }

  // Flat-combining commit request (core/delegate.mlir record, 112 bytes).
  layout.struct @commit_req expect_size 112 {
    layout.field @next : !llvm.ptr
    layout.field @op : i64
    layout.field @pad0 : i64 count 3
    layout.field @result : i64
    layout.field @pad1 : i64 count 8
  }
  layout.const @COMMIT_OP = 1           // the commit request's op code

  layout.const @STORE_MAX_SHARDS = 8
  // Bytes per log-structured segment (store/store_sb.mlir: segment i
  // starts at byte 8192 + i * STORE_SEG_BYTES).
  layout.const @STORE_SEG_BYTES = 4194304
  // Segments per parallel unit of the mount's segment-state pass
  // (store/store_sb.mlir mount_body).
  layout.const @SEG_PAR_GRAIN = 4096

  // Reader-epoch counts of one CPU (store/store_api.mlir st_rd_enter),
  // alone on its cache line.
  layout.struct @rd_slot expect_size 64 {
    layout.field @lock : i64 count 2          // readers entered, per epoch
    layout.field @unlock : i64 count 2        // readers left, per epoch
    layout.field @pad : i64 count 4
  }

  // Maintenance jobs of the volume (store/store_sb.mlir daemon): each runs
  // as its own task, at most one of a kind at a time (@store::@mflight).
  layout.const @MJOB_RECLAIM = 0
  layout.const @MJOB_PARTS = 1
  layout.const @MJOB_CKPT = 2
  layout.const @MJOB_CLEAN = 3
  layout.const @MJOB_LAG = 4
  layout.const @MJOB_DICT = 5
  layout.const @MJOB_CDC = 6
  layout.const @MJOB_GC = 7
  layout.const @MJOBS = 8

  layout.struct @store expect_size 1080 {
    layout.field @dev : !llvm.ptr
    layout.field @uuid : i64
    layout.field @generation : i64
    layout.field @nshards : i64
    layout.field @blocks : i64
    layout.field @nsegs : i64
    layout.field @segs : !llvm.ptr            // segment table (@seg array)
    layout.field @seg_lock : i64
    layout.field @free_segs : i64
    layout.field @shards : !llvm.ptr count @STORE_MAX_SHARDS
    layout.field @flags : i64                 // bit 0: metadata on pmem
    layout.field @pmem_off : i64
    layout.field @pmem_len : i64
    layout.field @pmem_map : !llvm.ptr        // pmem slot bitmap (store/store_log.mlir pm_alloc)
    layout.field @pmem_slots : i64
    layout.field @pad4 : i64
    layout.field @ckpt_addr : i64
    layout.field @mount_id : i64
    layout.field @rd_epoch : i64
    layout.field @rd_pcpu : !llvm.ptr         // reader epoch counters, @MAX_CPUS @rd_slot lines
    layout.field @pad2 : i64
    layout.field @grace : i64                 // (completed reader grace periods << 1) | busy (store_api.mlir st_rd_sync), atomic
    layout.field @time_base : i64
    layout.field @mono_base : i64
    layout.field @daemon : !llvm.ptr
    layout.field @daemon_stop : i64
    layout.field @cold_age : i64
    layout.field @failed : i64
    layout.field @ops : !llvm.ptr             // B+tree callback table
    layout.field @checkpoints : i64
    layout.field @cleaner_passes : i64
    layout.field @segs_cleaned : i64
    layout.field @bytes_relocated : i64
    layout.field @recompressed : i64
    layout.field @versions_swept : i64
    layout.field @summary_seen : i64          // summary entries the cleaner examined
    layout.field @nodes_moved : i64           // nodes the cleaner shadowed (bpt_touch)
    layout.field @seg_locks : i64             // segment lock acquisitions (store_stat 83)
    layout.field @seg_dq : i64                // dirty segment queue head: segment + 1, 0 empty (st_seg_dirty)
    layout.field @since_ckpt : i64            // commits since checkpoint
    layout.field @cleaner : i64               // cleaner owner task address, 0 = none
    layout.field @hints_rd : !llvm.ptr        // hint snapshot read lock-free (store/hint.mlir)
    layout.field @crypt : !llvm.ptr           // AES-GCM-SIV context of the volume key, null = locked
    layout.field @kdf_m : i32                 // Argon2id memory KiB (0: no key)
    layout.field @kdf_t : i32                 // Argon2id passes
    layout.field @kdf_p : i32                 // Argon2id lanes
    layout.field @kdf_v : i32                 // Argon2 version (0x13)
    layout.field @kdf_salt : i64 count 2
    layout.field @key_wrap : i8 count 64      // nonce || sealed volume key || tag (60 bytes)
    layout.field @par_max : i64               // most victims cleaned by one pass
    layout.field @scrubbed : i64              // extents verified by store_scrub
    layout.field @bad_copies : i64            // copies found damaged (scrub or read)
    layout.field @rewritten : i64             // copies rewritten (repairs, new mirrors)
    layout.field @lost : i64                  // extents with no good copy left
    layout.field @scrub_skipped : i64         // extents a scrub skipped: a copy's device write had not completed
    layout.field @clean_defer : i64           // the running cleaner pass defers cold recompression (store/cleaner.mlir)
    layout.field @mirror_reads : i64          // reads served by the second copy
    layout.field @dicts : !llvm.ptr           // RAM table of dictionaries (store/dict.mlir)
    layout.field @dict_tried : i64            // the maintenance trigger fired
    layout.field @parts : !llvm.ptr           // RAM partition directories (store/partition.mlir): all of them, prepend-only
    layout.field @parts_idx : !llvm.ptr       // @PDIR_BUCKETS chain heads by collection id (lock-free)
    layout.field @dev_wns : i64               // device write ns per KiB (EWMA, store/codec.mlir)
    layout.field @dev_rns : i64               // device read ns per KiB (EWMA)
    layout.field @dev_fixed : i64             // store_set_codec_dev: fixed ns per KiB, 0 measure
    layout.field @mjob : !llvm.ptr            // maintenance job (sched/job.mlir): cleaning, cold recompression
    layout.field @dsk : !llvm.ptr             // dictionary sketches (store/codec.mlir), null until used
    layout.field @dict_sim : i64              // recompressions given a non-current dictionary by similarity
    layout.field @hints : !llvm.ptr           // @hint_tab: the hints, under @hints_lock (store/hint.mlir)
    layout.field @hints_lock : i64
    layout.field @pf_active : i64             // prefetch tasks running
    layout.field @ctl : @store_ctl            // joint controller (store/ctl.mlir)
    layout.field @segacct : !llvm.ptr         // victim bins (store/segacct.mlir), null before st_create finishes
    layout.field @resid : !llvm.ptr           // @resid: name index (store/names.mlir), tracing collection (store/gc.mlir)
    layout.field @tcol : !llvm.ptr            // typed column scan counters (@tcol_stats, store/tcol.mlir), null until the first scan
    layout.field @segalloc : @segalloc        // free pool and reserve (store/segalloc.mlir)
    layout.field @mres : !llvm.ptr            // cleaner memory reserve (store/mres.mlir)
    layout.field @lagst : i64 count 3         // lag queue counters (store/lagidx.mlir st_lag_stat)
    layout.field @pstats : i64 count 7        // partition batch counters (store/partition.mlir)
    layout.field @mflight : i64 count @MJOBS  // 1 while a maintenance job of that kind runs
    layout.field @cdc_empty : i64             // 1 once a pass found every CDC queue empty (store/cdc.mlir)
    layout.field @attr : !llvm.ptr            // resident attribute key dictionary (store/attr.mlir), null until first use
  }

  // bpt_nodes context of the mount walk (cb_mount_live).
  layout.struct @mount_cx expect_size 16 {
    layout.field @shard : !llvm.ptr
    layout.field @tree : i64
  }

  // Segment summary entry (an @pair in @seg::@sum): a = kind | tree << 8 |
  // shard << 16, b = extent id (@SUM_EXTENT) or node address (@SUM_NODE).
  layout.const @SUM_EXTENT = 0
  layout.const @SUM_NODE = 1

  // Segment table entry.  @live and @wtime are updated with atomic
  // read-modify-writes without the segment lock; @dq links the entry into
  // the dirty queue (@store::@seg_dq) that re-files it in the victim bins
  // (store/store_log.mlir st_seg_dirty); @sum_lock guards @sum.
  layout.struct @seg expect_size 144 {
    layout.field @live : i64
    layout.field @wtime : i64                 // newest write time
    layout.field @owner : i64                 // owner shard
    layout.field @img : !llvm.ptr             // 4 MiB RAM image or null
    layout.field @written : i64
    layout.field @state : i64                 // 0 free 1 open 2 closed 3 sealed
    layout.field @end : i64                   // end of appended data
    layout.field @residual : i64
    layout.field @valid : i64                 // start of the image's valid bytes
    layout.field @sum : @pvec                 // summary: what was written here
    layout.field @hchild : i64               // victim-bin pairing heap (store/segacct.mlir), -1 nil
    layout.field @hnext : i64
    layout.field @hprev : i64
    layout.field @bin : i64                  // bits 0-7: victim bin + 1, 0 not binned
    layout.field @dq : i64                   // 0 not queued, 1 queued last, k >= 2 queued before segment k - 2
    layout.field @sum_lock : i64             // spinlock of @sum
  }

  // Superblock image (block 0/1 or pmem slot 0/1).
  layout.struct @superblock expect_size 200 {
    layout.field @magic : i64                 // "R0STORE1"
    layout.field @version : i64
    layout.field @generation : i64
    layout.field @root : i64                  // checkpoint block address
    layout.field @root_csum : i64
    layout.field @nshards : i64
    layout.field @blocks : i64
    layout.field @csum : i64
    layout.field @flags : i64
    layout.field @pmem_off : i64
    layout.field @pmem_len : i64
    layout.field @uuid : i64
    layout.field @time : i64                  // last store time (ns)
    layout.field @kdf_m : i32                 // @SB_CRYPT: Argon2id memory KiB
    layout.field @kdf_t : i32                 // passes
    layout.field @kdf_p : i32                 // lanes
    layout.field @kdf_v : i32                 // version
    layout.field @kdf_salt : i64 count 2
    layout.field @key_wrap : i8 count 64      // nonce || sealed volume key || tag
  }

  // Checkpoint block image.
  layout.struct @checkpoint expect_size 3136 {
    layout.field @magic : i64                 // "R0CKPT01"
    layout.field @generation : i64
    layout.field @uuid : i64
    layout.field @nshards : i64
    layout.field @crc : i64
    layout.field @pad : i64 count 3
    layout.field @states : @shard_state count @STORE_MAX_SHARDS
  }

  // Commit record block image.
  layout.struct @crec expect_size 448 {
    layout.field @magic : i64                 // "R0CREC01"
    layout.field @uuid : i64
    layout.field @shard : i64
    layout.field @seq : i64
    layout.field @type : i64                  // 1 normal 2 prepared 3 decision
    layout.field @txn : i64
    layout.field @coord : i64
    layout.field @crc : i64
    layout.field @state : @shard_state
  }

  // Extent descriptor (extent tree value; key (eid, 0, 0)).  A delta
  // extent (@EXT_DELTA) has no fingerprint: @fp[0] is 0, @fp[1] the object
  // that wrote it.
  layout.struct @extent expect_size 64 {
    layout.field @lba : i64
    layout.field @sizes : i64                 // stored | logical << 32
    layout.field @codec : i64                 // codec | crc32c << 32
    layout.field @refs : i64
    layout.field @birth : i64
    layout.field @fp : i64 count 2            // BLAKE3-128 of the logical bytes
    layout.field @mirror : i64                // second copy's address (@SB_MIRROR), 0 none
  }
}
