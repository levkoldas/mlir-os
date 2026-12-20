// Object range operations on the scratch disk "r0store" (store case):
// obj_append, obj_truncate, obj_clone_range and obj_clone_to
// (store/object.mlir).  Without the disk the test skips.
//
//   objops  append extends at the end; truncate shrinks (an object snapshot
//           still reads the old bytes) and grows with zeros; a range clone
//           with congruent offsets shares the whole chunks (no extent
//           written for them) and copies the unaligned tail; a clone onto
//           another shard writes no extent either (foreign descriptors);
//           deleting the source, remounting and running the cleaner keep
//           every byte, and the extent refcounts audit clean throughout
//   coll_scan  key-range scans of a collection: live entries in key order
//           (replaced and deleted keys as they are now), a shard snapshot's
//           view (as they were), batching with continuation, and a
//           snapshot of another shard rejected
//   snapshot_cut  volume snapshots (store_snapshot_all) taken while a task
//           commits cross-shard transactions writing the same counter to
//           an object on each of two shards: every cut reads equal values
//           on both shards (per-shard snapshots taken one after the other
//           could split a transaction); a cut survives a power loss and
//           its deletion removes every member
//   crypt   encryption at rest (store/crypt.mlir): after store_crypt_enable
//           a new object's extent is sealed on the device (stored length
//           = 64 KiB + 28, raw bytes differ from the plaintext, codec word
//           has @EXT_SEALED), its fingerprint is keyed (not the plain
//           BLAKE3-128 of the chunk) and an equal chunk written again
//           still deduplicates; after a remount the volume is locked: the
//           sealed object reads -EACCES, the plaintext object written
//           before still reads, writes fail; a wrong passphrase is
//           -EACCES, the right one reads everything; lock forgets the key
//           and the cached plaintext
//   hints     obj_hint rejects an unknown kind and an out-of-range value and
//           packs the word (st_hint_word); from an empty chunk cache, a
//           stream object's whole read adds no cache entries, without the
//           hint it adds them; with
//           prefetch 4, reading 4 KiB of chunk 0 loads chunks 0-4 (5 device
//           loads) and reading chunks 1-4 afterwards loads nothing
//   ctl       2.5 s after a mount the maintenance task ran a controller
//           step: compression width in [1, CPUs], read-ahead >= 8 sectors,
//           queue depth >= 1, cache capacity >= 2
//   coalesce  4 tasks read the one cold 64 KiB chunk of an object at once:
//           every read returns its bytes and the chunk is loaded from the
//           device once (extent_stat 0; the others join the in-flight
//           load or hit the cache)
//   stream_codec  from an empty chunk cache, a streaming read
//           (obj_read_view with nocache) of a 300 KB object, view by
//           view, returns its bytes without adding
//           chunk-cache entries, while obj_read of it adds them; two
//           cached views of one chunk are the same bytes in the cache
//           (zero copy) and match the object; known compressed
//           signatures and high-entropy bytes are recognised
//           (extent_incompressible); the write-path codec choice is
//           store/codec_test.mlir
//   placement  allocation streams per shard: a small object's extent, a
//           large object's extent and the committed object-tree root lie in
//           three different segments (hot, cold and metadata streams)
//   clean_parallel  4 shards each overwrite a 1.5 MB object three times,
//           leaving dead data in sealed segments of every shard; one
//           cleaner pass cleans several victims at once (store stat 21 >=
//           2) with one relocation task per shard; every byte survives the
//           pass and a remount, refcounts audit clean
//   mirror  full-payload redundancy and scrubbing (store/scrub.mlir): with
//           store_set_mirror a new extent has a second copy in another
//           segment; damaging the primaries on the device makes the
//           mirrored object read correctly from its second copy and the
//           single-copy object fail with -EBADMSG; store_scrub counts the
//           damage, rewrites the primary from the second copy, gives the
//           single-copy extents second copies and counts the lost one;
//           after damaging the repaired object's second copy it still
//           reads (from the rewritten primary); refcounts audit clean
//   dict    Zstandard dictionaries (store/dict.mlir): store_dict_train
//           trains id 1 from a compressible object's chunks; with the cold
//           age 0 the cleaner relocates the object's extents recompressed
//           with the dictionary (codec 3, id 1 in the codec word); after a
//           remount the dictionary is found through its registry and every
//           byte reads back; refcounts (registry included) audit clean
//   views   folder view (name tree): mkdir, link, lookup and path
//           resolution, -EEXIST for a taken name, 20 more names in one
//           directory all resolve and list, five 200-byte names sharing a
//           197-byte prefix resolve and list (a sixth and the bare prefix
//           are absent, 248 bytes is -EINVAL), rename to another
//           directory, unlink; type view finds the directory; the time
//           view lists a written object with its new mtime and drops it
//           when the object is deleted, and returns 40 index entries of
//           two shards with 24 equal times in scan order (stable: code
//           9); five writes queue five time-index changes and every batch
//           that folds some of them costs two index operations (store_stat
//           76-78); paths and the time index survive a remount
//   inline  a 20-byte object is an inline extent (no device bytes) and
//           reads back; truncating to 10 keeps it inline, appending to 40
//           moves it to a device extent, truncating to 16 makes it inline
//           again; a clone shares it across a remount; enabling encryption
//           converts it to a sealed device extent with the same content,
//           and reference counts stay consistent
//   fpidx   the deduplication candidate index is persistent: two equal
//           100000-byte objects share their extents and the index holds
//           one entry per fingerprinted extent (2), deleting the first
//           keeps the entries, after a remount a third equal object still
//           deduplicates against them, and deleting every copy empties
//           the index
//   cdc     content-defined deduplication: object A (256 KiB) is
//           rechunked into composites; B = 4 KiB of other bytes + A's
//           first 200 KiB (shifted, so no fixed chunk matches) then shares
//           at least every byte of the pieces B and A cut identically: the
//           test cuts both with the store's chunker (fastcdc_cut, pieces
//           restarting at each 64 KiB chunk as store/cdc.mlir cuts them)
//           and sums the B pieces whose A range is also an A piece, which
//           must be at least one CDC_MAX piece (the shifted content
//           resynchronises; the pieces at each chunk's edges differ, so
//           the amount depends on the content); both read back, reference counts
//           audit clean, B survives A's deletion and a remount, a clone of
//           B into shard 1 copies its bytes
//   parts   partitioned collection on 2 shards: 3000 puts split it by
//           demand (>= 2 partitions, on both shards); once pcoll_flush
//           published the pending batches every get and a full live scan
//           (3000 keys ascending, right ids) are right; batches closed
//           (store_stat 69-71), installed at least the 3000 edits (72)
//           and published root vectors (74); an explicit split adds a
//           partition, 600 deletes (flushed) leave 2400; a bulk load of
//           500 ascending keys into collection 78 places them all (75)
//           and reads back, a second load of the range is -EEXIST and a
//           descending one -EINVAL; directory and contents survive a
//           remount
//   fua     store_set_fua: a commit in FUA mode (writethrough) sends no
//           FLUSH to the device, the mode survives a remount (re-applied
//           from the superblock after the device was switched back), and
//           a commit in writeback mode sends the two FLUSH stages
//   overload_split  a partitioned collection with 100 entries on shard 0
//           stays one partition; with eight tasks appending to their own
//           shard-0 objects and committing for 150 ms (shard 0's commit
//           queue then combines several commits per pass: fc_stat 4), the
//           next 100 puts split it (far below PART_SPLIT_OPS), and all
//           200 keys read back
module {
  llvm.mlir.global external @cpu_count() : i64
  llvm.mlir.global internal constant @s_disk("r0store\00")
  llvm.mlir.global internal constant @m_none("store test: no r0store disk\0A\00")
  llvm.mlir.global internal constant @m_fail("objops test: failed check \00")
  llvm.mlir.global internal constant @pw_good("correct horse battery staple")
  llvm.mlir.global internal constant @pw_bad("correct horse battery stable")
  llvm.mlir.global internal constant @m_par("store cleaner: victims in one pass \00")
  llvm.mlir.global internal constant @n_a("a")
  llvm.mlir.global internal constant @n_x("x")
  llvm.mlir.global internal constant @n_y("y")
  llvm.mlir.global internal constant @n_dir("dir")
  llvm.mlir.global internal constant @p_ax("/a/x")
  llvm.mlir.global internal constant @p_a("/a")
  llvm.mlir.global internal constant @m_cdcs("store cdc: bytes shared by B \00")
  llvm.mlir.global internal constant @m_cdcw("store cdc: bytes B and A cut identically \00")
  llvm.func @fastcdc_cut(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.mlir.global internal constant @m_seen("store cut: cuts inside the transaction stream \00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @st_fc(!llvm.ptr) -> !llvm.ptr
  llvm.func @fc_stat(!llvm.ptr, i64) -> i64
  llvm.mlir.global internal @ovl_stop(0 : i64) {alignment = 64 : i64} : i64
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @t_expect(i64, i1, i64) -> i64
  llvm.func @t_expect_eq(i64, i64, i64, i64) -> i64
  llvm.func @stt_disk(!llvm.ptr) -> !llvm.ptr
  llvm.func @stt_fresh(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @stt_remount(!llvm.ptr, i1, !llvm.ptr) -> i64
  llvm.func @stt_fill(!llvm.ptr, i64, i64, i64, i64)
  llvm.func @stt_check(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @stt_say(!llvm.ptr, i64)
  llvm.func @stt_refcheck(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_unmount(!llvm.ptr, i1) -> i64
  llvm.func @extent_stat(i64) -> i64
  llvm.func @store_sync(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @extent_fp(!llvm.ptr, i64, !llvm.ptr)
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_clone_range(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @obj_clone_to(!llvm.ptr, i64, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @coll_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @store_set_fua(!llvm.ptr, i64) -> i64
  llvm.func @view_mkdir(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sidx_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @obj_cdc_mark(!llvm.ptr, i64) -> i64
  llvm.func @store_cdc_dedup(!llvm.ptr, i64) -> i64
  llvm.func @pcoll_put(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pcoll_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @pcoll_del(!llvm.ptr, i64, i64) -> i64
  llvm.func @pcoll_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pcoll_parts(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pcoll_split(!llvm.ptr, i64, i64) -> i64
  llvm.func @pcoll_flush(!llvm.ptr, i64) -> i64
  llvm.func @pcoll_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @view_link(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @view_lookup(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_unlink(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_rename(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_resolve(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @view_list(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_by_type(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_by_time(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @store_dict_train(!llvm.ptr) -> i64
  llvm.func @store_dict_current(!llvm.ptr) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @store_set_mirror(!llvm.ptr, i64) -> i64
  llvm.func @store_scrub(!llvm.ptr) -> i64
  llvm.func @store_mount(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @blk_dev_rw(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_enable(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @obj_read_view(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_hint(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @st_hint_word(!llvm.ptr, i64) -> i64
  llvm.func @st_ctl_stat(!llvm.ptr, i64) -> i64
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @cache_stat(i64) -> i64
  llvm.func @cache_set_policy(i64) -> i64
  llvm.func @extent_incompressible(!llvm.ptr, i64) -> i1
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @store_crypt_unlock(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_lock(!llvm.ptr)
  llvm.func @store_crypt_state(!llvm.ptr) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bpt_get(!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @st_lock(!llvm.ptr)
  llvm.func @st_unlock(!llvm.ptr)
  llvm.func @st_ext_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @st_read(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @store_snapshot_all(!llvm.ptr) -> i64
  llvm.func @obj_snapshot_delete(!llvm.ptr, i64) -> i64
  llvm.func @snap_read(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @txn_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @snap_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @blk_stat(!llvm.ptr, i64) -> i64
  llvm.func @blk_attr(!llvm.ptr, i64) -> i64
  llvm.func @blk_set_write_cache(!llvm.ptr, i64) -> i64
  llvm.func @txn_begin(!llvm.ptr) -> !llvm.ptr
  llvm.func @txn_coll_del(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @txn_commit(!llvm.ptr) -> i64
  llvm.func @txn_sidx_put(!llvm.ptr, i64, i64, i64, i64) -> i64

  // An object with `size` bytes of content (seed, kind 0) on `shard`.
  func.func private @mk(%st: !llvm.ptr, %shard: i64, %size: i64, %seed: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // Bytes [off, off + len) of id (snap: an object snapshot id instead, when
  // nonzero) equal content (seed, kind 0) from position coff.
  func.func private @holds(%st: !llvm.ptr, %id: i64, %snap: i64, %off: i64, %len: i64, %seed: i64, %coff: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %len, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %issnap = arith.cmpi ne, %snap, %c0 : i64
    %rd = scf.if %issnap -> (i64) {
      %x = llvm.call @obj_snapshot_read(%st, %snap, %off, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      %x = llvm.call @obj_read(%st, %id, %off, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %x : i64
    }
    %okrd = arith.cmpi eq, %rd, %len : i64
    %ck = llvm.call @stt_check(%buf, %coff, %len, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %okck = arith.cmpi eq, %ck, %c0 : i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %r = arith.andi %okrd, %okck : i1
    return %r : i1
  }
  // Bytes [off, off + len) of id are all zero.
  func.func private @zeros(%st: !llvm.ptr, %id: i64, %off: i64, %len: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z8 = arith.constant 0 : i8
    %buf = llvm.call @alloc(%len) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %id, %off, %buf, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %okrd = arith.cmpi eq, %rd, %len : i64
    %nz = scf.for %i = %c0 to %len step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %p : !llvm.ptr -> i8
      %ne = arith.cmpi ne, %b, %z8 : i8
      %x = arith.extui %ne : i1 to i64
      %a2 = arith.addi %a, %x : i64
      scf.yield %a2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %clean = arith.cmpi eq, %nz, %c0 : i64
    %r = arith.andi %okrd, %clean : i1
    return %r : i1
  }
  func.func private @refs_ok(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %np = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.call @stt_refcheck(%st, %np) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }
  // B's expected bytes after the range clone: [0, 131072) seed 13,
  // [131072, 262244) C's [65536, 196708) (seed 14), then seed 13 again.
  func.func private @b_ok(%st: !llvm.ptr, %b: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %s13 = arith.constant 13 : i64
    %s14 = arith.constant 14 : i64
    %c65536 = arith.constant 65536 : i64
    %c131072 = arith.constant 131072 : i64
    %c131172 = arith.constant 131172 : i64
    %c262244 = arith.constant 262244 : i64
    %c37756 = arith.constant 37756 : i64
    %h1 = func.call @holds(%st, %b, %c0, %c0, %c131072, %s13, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %h2 = func.call @holds(%st, %b, %c0, %c131072, %c131172, %s14, %c65536) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %h3 = func.call @holds(%st, %b, %c0, %c262244, %c37756, %s13, %c262244) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
    %a = arith.andi %h1, %h2 : i1
    %r = arith.andi %a, %h3 : i1
    return %r : i1
  }

  func.func @test_store_objops() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c6 = arith.constant 6 : i64
    %c56 = arith.constant 56 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s11 = arith.constant 11 : i64
      %s12 = arith.constant 12 : i64
      %s13 = arith.constant 13 : i64
      %s14 = arith.constant 14 : i64
      %c1000 = arith.constant 1000 : i64
      %c70000 = arith.constant 70000 : i64
      %c80000 = arith.constant 80000 : i64
      %c150000 = arith.constant 150000 : i64
      %c200000 = arith.constant 200000 : i64
      %c201000 = arith.constant 201000 : i64
      %c262144 = arith.constant 262144 : i64
      %c300000 = arith.constant 300000 : i64
      %c65536 = arith.constant 65536 : i64
      %c131072 = arith.constant 131072 : i64
      %c131172 = arith.constant 131172 : i64
      // Append.
      %ida = func.call @mk(%st, %c0, %c200000, %s11) : (!llvm.ptr, i64, i64, i64) -> i64
      %tail = llvm.call @alloc(%c1000) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%tail, %c0, %c1000, %s12, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %ap = llvm.call @obj_append(%st, %ida, %tail, %c1000) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%tail) : (!llvm.ptr) -> ()
      %a1 = llvm.call @t_expect_eq(%a0, %ap, %c201000, %c2) : (i64, i64, i64, i64) -> i64
      %h1 = func.call @holds(%st, %ida, %c0, %c0, %c200000, %s11, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %h2 = func.call @holds(%st, %ida, %c0, %c200000, %c1000, %s12, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %h12 = arith.andi %h1, %h2 : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %h12, %k3) : (i64, i1, i64) -> i64
      // Truncate down (a snapshot keeps the old bytes), then up.
      %snap = llvm.call @obj_snapshot(%st, %ida) : (!llvm.ptr, i64) -> i64
      %tr1 = llvm.call @obj_truncate(%st, %ida, %c70000) : (!llvm.ptr, i64, i64) -> i64
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %tr1, %c0, %k4) : (i64, i64, i64, i64) -> i64
      %sz1 = llvm.call @obj_size(%st, %ida) : (!llvm.ptr, i64) -> i64
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %sz1, %c70000, %k5) : (i64, i64, i64, i64) -> i64
      %h3 = func.call @holds(%st, %ida, %c0, %c0, %c70000, %s11, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %h3, %k6) : (i64, i1, i64) -> i64
      %tr2 = llvm.call @obj_truncate(%st, %ida, %c150000) : (!llvm.ptr, i64, i64) -> i64
      %sz2 = llvm.call @obj_size(%st, %ida) : (!llvm.ptr, i64) -> i64
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %sz2, %c150000, %k7) : (i64, i64, i64, i64) -> i64
      %zr = func.call @zeros(%st, %ida, %c70000, %c80000) : (!llvm.ptr, i64, i64, i64) -> i1
      %okt2 = arith.cmpi eq, %tr2, %c0 : i64
      %zr2 = arith.andi %zr, %okt2 : i1
      %k8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect(%a6, %zr2, %k8) : (i64, i1, i64) -> i64
      %ssz = llvm.call @obj_snapshot_size(%st, %snap) : (!llvm.ptr, i64) -> i64
      %k9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %ssz, %c201000, %k9) : (i64, i64, i64, i64) -> i64
      %hs = func.call @holds(%st, %ida, %snap, %c0, %c200000, %s11, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %k10 = arith.constant 10 : i64
      %a9 = llvm.call @t_expect(%a8, %hs, %k10) : (i64, i1, i64) -> i64
      // Range clone, congruent offsets: chunks 1-2 of C become chunks 2-3
      // of B by reference; the 100-byte tail is copied (one delta extent).
      %idb = func.call @mk(%st, %c0, %c300000, %s13) : (!llvm.ptr, i64, i64, i64) -> i64
      %idc = func.call @mk(%st, %c0, %c262144, %s14) : (!llvm.ptr, i64, i64, i64) -> i64
      %e0 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
      %cr = llvm.call @obj_clone_range(%st, %idc, %c65536, %idb, %c131072, %c131172) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %e1 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
      %k11 = arith.constant 11 : i64
      %a10 = llvm.call @t_expect_eq(%a9, %cr, %c0, %k11) : (i64, i64, i64, i64) -> i64
      %de = arith.subi %e1, %e0 : i64
      %k12 = arith.constant 12 : i64
      %a11 = llvm.call @t_expect_eq(%a10, %de, %c1, %k12) : (i64, i64, i64, i64) -> i64
      %bok = func.call @b_ok(%st, %idb) : (!llvm.ptr, i64) -> i1
      %k13 = arith.constant 13 : i64
      %a12 = llvm.call @t_expect(%a11, %bok, %k13) : (i64, i1, i64) -> i64
      // Misaligned offsets: copied, same bytes.
      %c4097 = arith.constant 4097 : i64
      %ide = func.call @mk(%st, %c0, %c0, %s13) : (!llvm.ptr, i64, i64, i64) -> i64
      %cr2 = llvm.call @obj_clone_range(%st, %idc, %c1000, %ide, %c4097, %c131072) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %he = func.call @holds(%st, %ide, %c0, %c4097, %c131072, %s14, %c1000) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %ze = func.call @zeros(%st, %ide, %c0, %c4097) : (!llvm.ptr, i64, i64, i64) -> i1
      %cr2ok = arith.cmpi eq, %cr2, %c0 : i64
      %he1 = arith.andi %he, %ze : i1
      %he2 = arith.andi %he1, %cr2ok : i1
      %k14 = arith.constant 14 : i64
      %a13 = llvm.call @t_expect(%a12, %he2, %k14) : (i64, i1, i64) -> i64
      // Onto shard 1: foreign descriptors, no extent written.
      %e2 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
      %idd = llvm.call @obj_clone_to(%st, %idc, %c1) : (!llvm.ptr, i64, i64) -> i64
      %e3 = llvm.call @store_stat(%st, %c6) : (!llvm.ptr, i64) -> i64
      %dsh = arith.shrui %idd, %c56 : i64
      %k15 = arith.constant 15 : i64
      %a14 = llvm.call @t_expect_eq(%a13, %dsh, %c1, %k15) : (i64, i64, i64, i64) -> i64
      %de2 = arith.subi %e3, %e2 : i64
      %k16 = arith.constant 16 : i64
      %a15 = llvm.call @t_expect_eq(%a14, %de2, %c0, %k16) : (i64, i64, i64, i64) -> i64
      %hd = func.call @holds(%st, %idd, %c0, %c0, %c262144, %s14, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %k17 = arith.constant 17 : i64
      %a16 = llvm.call @t_expect(%a15, %hd, %k17) : (i64, i1, i64) -> i64
      %rf1 = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
      %k18 = arith.constant 18 : i64
      %a17 = llvm.call @t_expect(%a16, %rf1, %k18) : (i64, i1, i64) -> i64
      // The source goes; dead space is made and cleaned; a remount.
      %dl = llvm.call @obj_delete(%st, %idc) : (!llvm.ptr, i64) -> i64
      %big = arith.constant 1048576 : i64
      %s15 = arith.constant 15 : i64
      %g1 = func.call @mk(%st, %c0, %big, %s15) : (!llvm.ptr, i64, i64, i64) -> i64
      %g2 = func.call @mk(%st, %c0, %big, %s15) : (!llvm.ptr, i64, i64, i64) -> i64
      %y0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %d1 = llvm.call @obj_delete(%st, %g1) : (!llvm.ptr, i64) -> i64
      %d2 = llvm.call @obj_delete(%st, %g2) : (!llvm.ptr, i64) -> i64
      %y1 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %c8 = arith.constant 8 : i64
      %cl = llvm.call @store_clean(%st, %c8) : (!llvm.ptr, i64) -> i64
      %hd2 = func.call @holds(%st, %idd, %c0, %c0, %c262144, %s14, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %bok2 = func.call @b_ok(%st, %idb) : (!llvm.ptr, i64) -> i1
      %rf2 = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
      %q1 = arith.andi %hd2, %bok2 : i1
      %q2 = arith.andi %q1, %rf2 : i1
      %k19 = arith.constant 19 : i64
      %a18 = llvm.call @t_expect(%a17, %q2, %k19) : (i64, i1, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %k20 = arith.constant 20 : i64
      %a19 = llvm.call @t_expect_eq(%a18, %rm, %c0, %k20) : (i64, i64, i64, i64) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %hd3 = func.call @holds(%st2, %idd, %c0, %c0, %c262144, %s14, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %bok3 = func.call @b_ok(%st2, %idb) : (!llvm.ptr, i64) -> i1
      %ha3 = func.call @holds(%st2, %ida, %c0, %c0, %c70000, %s11, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %sz3 = llvm.call @obj_size(%st2, %ida) : (!llvm.ptr, i64) -> i64
      %okz3 = arith.cmpi eq, %sz3, %c150000 : i64
      %rf3 = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %w1 = arith.andi %hd3, %bok3 : i1
      %w2 = arith.andi %w1, %ha3 : i1
      %w3 = arith.andi %w2, %okz3 : i1
      %w4 = arith.andi %w3, %rf3 : i1
      %k21 = arith.constant 21 : i64
      %a20 = llvm.call @t_expect(%a19, %w4, %k21) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a20, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%m, %a20) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a20 : i64
    }
    return %r : i64
  }

  // Collection 7 on shard 1: keys 3k -> oid 1000 + k for k < 100; then a
  // shard snapshot; then keys 30..60 step 3 deleted, key 90 -> 5000.
  func.func @test_store_coll_scan() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c100 = arith.constant 100 : i64
    %c1000 = arith.constant 1000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %pe = scf.for %k = %c0 to %c100 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %key = arith.muli %k, %c3 : i64
        %oid = arith.addi %k, %c1000 : i64
        %p = llvm.call @coll_put(%st, %c1, %c7, %key, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %e2 = arith.minsi %e, %p : i64
        scf.yield %e2 : i64
      }
      %a1 = llvm.call @t_expect_eq(%a0, %pe, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %snap = llvm.call @store_snapshot(%st, %c1) : (!llvm.ptr, i64) -> i64
      %tx = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      %c30 = arith.constant 30 : i64
      %c61 = arith.constant 61 : i64
      scf.for %key = %c30 to %c61 step %c3 : i64 {
        %d = llvm.call @txn_coll_del(%tx, %c1, %c7, %key) : (!llvm.ptr, i64, i64, i64) -> i64
      }
      %tc = llvm.call @txn_commit(%tx) : (!llvm.ptr) -> i64
      %c90 = arith.constant 90 : i64
      %c5000 = arith.constant 5000 : i64
      %p90 = llvm.call @coll_put(%st, %c1, %c7, %c90, %c5000) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %tc, %c0, %k3) : (i64, i64, i64, i64) -> i64
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %p90, %c1, %k4) : (i64, i64, i64, i64) -> i64
      %keys = llvm.alloca %c100 x i64 : (i64) -> !llvm.ptr
      %oids = llvm.alloca %c100 x i64 : (i64) -> !llvm.ptr
      // Live [20, 100]: 21 24 27 63 66 ... 99 = 3 + 13 entries, 90 -> 5000.
      %c20 = arith.constant 20 : i64
      %n1 = llvm.call @coll_scan(%st, %c1, %c7, %c20, %c100, %c0, %keys, %oids, %c100) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c16 = arith.constant 16 : i64
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect_eq(%a3, %n1, %c16, %k5) : (i64, i64, i64, i64) -> i64
      %ok1 = scf.for %j = %c0 to %c16 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
        %pk = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %key = llvm.load %pk : !llvm.ptr -> i64
        %po = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %oid = llvm.load %po : !llvm.ptr -> i64
        %c3j = arith.constant 3 : i64
        %first3 = arith.cmpi ult, %j, %c3j : i64
        // j < 3: 21 + 3j; else 63 + 3 (j - 3)
        %j3 = arith.muli %j, %c3 : i64
        %c21 = arith.constant 21 : i64
        %w1 = arith.addi %c21, %j3 : i64
        %c54 = arith.constant 54 : i64
        %w2 = arith.addi %c54, %j3 : i64
        %want = arith.select %first3, %w1, %w2 : i64
        %kq = arith.divui %want, %c3 : i64
        %wo0 = arith.addi %kq, %c1000 : i64
        %is90 = arith.cmpi eq, %want, %c90 : i64
        %wo = arith.select %is90, %c5000, %wo0 : i64
        %ek = arith.cmpi eq, %key, %want : i64
        %eo = arith.cmpi eq, %oid, %wo : i64
        %e = arith.andi %ek, %eo : i1
        %ok2 = arith.andi %ok, %e : i1
        scf.yield %ok2 : i1
      }
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %ok1, %k6) : (i64, i1, i64) -> i64
      // The snapshot's view of [20, 100]: 27 entries 21..99, 90 -> 1030.
      %n2 = llvm.call @coll_scan(%st, %c1, %c7, %c20, %c100, %snap, %keys, %oids, %c100) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c27 = arith.constant 27 : i64
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %n2, %c27, %k7) : (i64, i64, i64, i64) -> i64
      %c23 = arith.constant 23 : i64
      %pk23 = llvm.getelementptr %keys[%c23] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k23 = llvm.load %pk23 : !llvm.ptr -> i64
      %po23 = llvm.getelementptr %oids[%c23] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %o23 = llvm.load %po23 : !llvm.ptr -> i64
      %c1030 = arith.constant 1030 : i64
      %e23a = arith.cmpi eq, %k23, %c90 : i64
      %e23b = arith.cmpi eq, %o23, %c1030 : i64
      %e23 = arith.andi %e23a, %e23b : i1
      %k8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect(%a6, %e23, %k8) : (i64, i1, i64) -> i64
      // Batches of 5 from 0: 0 3 6 9 12, then from 13: 15 18 21 24 27.
      %c5 = arith.constant 5 : i64
      %n3 = llvm.call @coll_scan(%st, %c1, %c7, %c0, %c100, %c0, %keys, %oids, %c5) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %pk4 = llvm.getelementptr %keys[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %last = llvm.load %pk4 : !llvm.ptr -> i64
      %from = arith.addi %last, %c1 : i64
      %n4 = llvm.call @coll_scan(%st, %c1, %c7, %from, %c100, %c0, %keys, %oids, %c5) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %k0p = llvm.load %keys : !llvm.ptr -> i64
      %c15 = arith.constant 15 : i64
      %b1 = arith.cmpi eq, %n3, %c5 : i64
      %b2 = arith.cmpi eq, %n4, %c5 : i64
      %b3 = arith.cmpi eq, %k0p, %c15 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %b123 = arith.andi %b12, %b3 : i1
      %k9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect(%a7, %b123, %k9) : (i64, i1, i64) -> i64
      // A shard-1 snapshot is not a view of shard 0.
      %n5 = llvm.call @coll_scan(%st, %c0, %c7, %c0, %c100, %snap, %keys, %oids, %c5) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %einval = arith.constant -22 : i64
      %k10 = arith.constant 10 : i64
      %a9 = llvm.call @t_expect_eq(%a8, %n5, %einval, %k10) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a9, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%m, %a9) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a9 : i64
    }
    return %r : i64
  }

  func.func @test_store_fua() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    // blk_stat 12: FLUSH commands sent to the device (io/blk.mlir).
    %kflush = arith.constant 12 : i64
    %c5000 = arith.constant 5000 : i64
    %s21 = arith.constant 21 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %on = llvm.call @store_set_fua(%st, %c1) : (!llvm.ptr, i64) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %on, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %n0 = llvm.call @blk_stat(%dev, %kflush) : (!llvm.ptr, i64) -> i64
      %id = func.call @mk(%st, %c0, %c5000, %s21) : (!llvm.ptr, i64, i64, i64) -> i64
      %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
      %n1 = llvm.call @blk_stat(%dev, %kflush) : (!llvm.ptr, i64) -> i64
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %n1, %n0, %k3) : (i64, i64, i64, i64) -> i64
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %cm, %c0, %k4) : (i64, i64, i64, i64) -> i64
      // The device back in writeback behind the store's back; a remount
      // (power loss: committed state only) re-applies FUA mode.
      %wb = llvm.call @blk_set_write_cache(%dev, %c1) : (!llvm.ptr, i64) -> i64
      %f2 = arith.constant false
      %rm = llvm.call @stt_remount(%st, %f2, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %kwb = arith.constant 7 : i64
      %mode = llvm.call @blk_attr(%dev, %kwb) : (!llvm.ptr, i64) -> i64
      %okm = arith.cmpi eq, %mode, %c0 : i64
      %okrm = arith.cmpi eq, %rm, %c0 : i64
      %held = func.call @holds(%st2, %id, %c0, %c0, %c5000, %s21, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %q1 = arith.andi %okm, %okrm : i1
      %q2 = arith.andi %q1, %held : i1
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %q2, %k5) : (i64, i1, i64) -> i64
      // Writeback: one commit sends the two FLUSH stages.
      %off = llvm.call @store_set_fua(%st2, %c0) : (!llvm.ptr, i64) -> i64
      %n2 = llvm.call @blk_stat(%dev, %kflush) : (!llvm.ptr, i64) -> i64
      %id2 = func.call @mk(%st2, %c0, %c5000, %s21) : (!llvm.ptr, i64, i64, i64) -> i64
      %cm2 = llvm.call @store_commit(%st2, %c0) : (!llvm.ptr, i64) -> i64
      %n3 = llvm.call @blk_stat(%dev, %kflush) : (!llvm.ptr, i64) -> i64
      %dn = arith.subi %n3, %n2 : i64
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect_eq(%a4, %off, %c0, %k6) : (i64, i64, i64, i64) -> i64
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %dn, %c2, %k7) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a6, %c0 : i64
      scf.if %bad {
        %m = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%m, %a6) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a6 : i64
    }
    return %r : i64
  }

  // Cut worker: 300 transactions writing counter i to both objects
  // (@stt_worker: ids = address of {x, y}).
  func.func private @cut_writer(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c301 = arith.constant 301 : i64
    %st = layout.load %cx, @stt_worker::@store : !llvm.ptr -> !llvm.ptr
    %idp = layout.load %cx, @stt_worker::@ids : !llvm.ptr -> i64
    %ids = llvm.inttoptr %idp : i64 to !llvm.ptr
    %x = llvm.load %ids : !llvm.ptr -> i64
    %py = llvm.getelementptr %ids[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %y = llvm.load %py : !llvm.ptr -> i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %e = scf.for %i = %c1 to %c301 step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      llvm.store %i, %v : i64, !llvm.ptr
      %t = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
      %w1 = llvm.call @txn_write(%t, %x, %c0, %v, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %w2 = llvm.call @txn_write(%t, %y, %c0, %v, %c8) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %cm = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
      %a = arith.minsi %w1, %w2 : i64
      %b = arith.minsi %a, %cm : i64
      %e2 = arith.minsi %err, %b : i64
      scf.yield %e2 : i64
    }
    layout.store %e, %cx, @stt_worker::@result : i64, !llvm.ptr
    return %e : i64
  }
  // Counter values of x and y at volume snapshot g: (x, y), -1 on error.
  func.func private @cut_pair(%st: !llvm.ptr, %g: i64, %x: i64, %y: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %b = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rx = llvm.call @snap_read(%st, %g, %x, %c0, %b, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %vx0 = llvm.load %b : !llvm.ptr -> i64
    %ry = llvm.call @snap_read(%st, %g, %y, %c0, %b, %c8) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %vy0 = llvm.load %b : !llvm.ptr -> i64
    %okx = arith.cmpi eq, %rx, %c8 : i64
    %oky = arith.cmpi eq, %ry, %c8 : i64
    %vx = arith.select %okx, %vx0, %cm1 : i64
    %vy = arith.select %oky, %vy0, %cm1 : i64
    return %vx, %vy : i64, i64
  }
  func.func @test_store_snapshot_cut() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c40 = arith.constant 40 : i64
    %c300 = arith.constant 300 : i64
    %t = arith.constant true
    %f = arith.constant false
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %zero = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %zero : i64, !llvm.ptr
      %x = llvm.call @obj_create(%st, %c0, %zero, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %y = llvm.call @obj_create(%st, %c1, %zero, %c8) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ids = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      llvm.store %x, %ids : i64, !llvm.ptr
      %py = llvm.getelementptr %ids[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %y, %py : i64, !llvm.ptr
      %idi = llvm.ptrtoint %ids : !llvm.ptr to i64
      %cxsz = layout.size @stt_worker
      %cx = llvm.alloca %cxsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      layout.store %st, %cx, @stt_worker::@store : !llvm.ptr, !llvm.ptr
      layout.store %c0, %cx, @stt_worker::@index : i64, !llvm.ptr
      layout.store %idi, %cx, @stt_worker::@ids : i64, !llvm.ptr
      %task = work.spawn @cut_writer(%cx) io
      // (mismatching cuts, cuts with a nonzero counter)
      %res:2 = scf.for %i = %c0 to %c40 step %c1 iter_args(%bad = %c0, %seen = %c0) -> (i64, i64) : i64 {
        %g = llvm.call @store_snapshot_all(%st) : (!llvm.ptr) -> i64
        %vx, %vy = func.call @cut_pair(%st, %g, %x, %y) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
        %d = llvm.call @obj_snapshot_delete(%st, %g) : (!llvm.ptr, i64) -> i64
        %same = arith.cmpi eq, %vx, %vy : i64
        %valid = arith.cmpi sge, %vx, %c0 : i64
        %gok = arith.cmpi sgt, %g, %c0 : i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %g1 = arith.andi %same, %valid : i1
        %g2 = arith.andi %g1, %gok : i1
        %good = arith.andi %g2, %dok : i1
        %bi = arith.extui %good : i1 to i64
        %nb = arith.subi %c1, %bi : i64
        %bad2 = arith.addi %bad, %nb : i64
        %nz = arith.cmpi sgt, %vx, %c0 : i64
        %ni = arith.extui %nz : i1 to i64
        %seen2 = arith.addi %seen, %ni : i64
        scf.yield %bad2, %seen2 : i64, i64
      }
      %wr = work.join %task
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect_eq(%a0, %wr, %c0, %k2) : (i64, i64, i64, i64) -> i64
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %res#0, %c0, %k3) : (i64, i64, i64, i64) -> i64
      // A cut survives a power loss on both shards.
      %g2 = llvm.call @store_snapshot_all(%st) : (!llvm.ptr) -> i64
      %rm = llvm.call @stt_remount(%st, %f, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %wx, %wy = func.call @cut_pair(%st2, %g2, %x, %y) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %e1 = arith.cmpi eq, %wx, %c300 : i64
      %e2 = arith.cmpi eq, %wy, %c300 : i64
      %e3 = arith.cmpi eq, %rm, %c0 : i64
      %e12 = arith.andi %e1, %e2 : i1
      %e123 = arith.andi %e12, %e3 : i1
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %e123, %k4) : (i64, i1, i64) -> i64
      // Deletion removes the record and every member.
      %d2 = llvm.call @obj_snapshot_delete(%st2, %g2) : (!llvm.ptr, i64) -> i64
      %info = llvm.alloca %c1 x !llvm.array<3 x i64> : (i64) -> !llvm.ptr
      %gi = llvm.call @snap_info(%st2, %g2, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %vx2, %vy2 = func.call @cut_pair(%st2, %g2, %x, %y) : (!llvm.ptr, i64, i64, i64) -> (i64, i64)
      %enoent = arith.constant -2 : i64
      %cm1 = arith.constant -1 : i64
      %f1 = arith.cmpi eq, %d2, %c0 : i64
      %f2 = arith.cmpi eq, %gi, %enoent : i64
      %f3 = arith.cmpi eq, %vy2, %cm1 : i64
      %f12 = arith.andi %f1, %f2 : i1
      %f123 = arith.andi %f12, %f3 : i1
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %f123, %k5) : (i64, i1, i64) -> i64
      %m = llvm.mlir.addressof @m_seen : !llvm.ptr
      llvm.call @stt_say(%m, %res#1) : (!llvm.ptr, i64) -> ()
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a4, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }

  // The base extent descriptor of chunk 0 of oid (shard 0) into d; 1 | err.
  func.func private @chunk0_desc(%st: !llvm.ptr, %oid: i64, %d: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %live = arith.constant -1 : i64
    %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
    %ko = layout.constant @TREE_OBJ
    %t = layout.addr %sh, @shard::@trees[%ko] : !llvm.ptr
    %v = llvm.alloca %c1 x !llvm.array<4 x i64> : (i64) -> !llvm.ptr
    llvm.call @st_lock(%sh) : (!llvm.ptr) -> ()
    %g = llvm.call @bpt_get(%t, %oid, %c1, %live, %v) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
    %base = layout.load %v, @chunk_val::@base : !llvm.ptr -> i64
    %e = llvm.call @st_ext_get(%sh, %base, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @st_unlock(%sh) : (!llvm.ptr) -> ()
    %gok = arith.cmpi sgt, %g, %c0 : i64
    %r = arith.select %gok, %e, %g : i64
    return %r : i64
  }
  func.func @test_store_crypt() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c28 = arith.constant 28 : i64
    %c65536 = arith.constant 65536 : i64
    %c100000 = arith.constant 100000 : i64
    %m32 = arith.constant 4294967295 : i64
    %eacces = arith.constant -13 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s31 = arith.constant 31 : i64
      %s32 = arith.constant 32 : i64
      %ida = func.call @mk(%st, %c0, %c100000, %s31) : (!llvm.ptr, i64, i64, i64) -> i64
      %st0 = llvm.call @store_crypt_state(%st) : (!llvm.ptr) -> i64
      %a1 = llvm.call @t_expect_eq(%a0, %st0, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %pg = llvm.mlir.addressof @pw_good : !llvm.ptr
      %pb = llvm.mlir.addressof @pw_bad : !llvm.ptr
      %c28p = arith.constant 28 : i64
      %en = llvm.call @store_crypt_enable(%st, %pg, %c28p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %st1 = llvm.call @store_crypt_state(%st) : (!llvm.ptr) -> i64
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %en, %c0, %k3) : (i64, i64, i64, i64) -> i64
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %st1, %c2, %k4) : (i64, i64, i64, i64) -> i64
      %idb = func.call @mk(%st, %c0, %c100000, %s32) : (!llvm.ptr, i64, i64, i64) -> i64
      %sy = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      // The sealed extent on the device.
      %esz = layout.size @extent
      %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g = func.call @chunk0_desc(%st, %idb, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %sl = layout.load %d, @extent::@sizes : !llvm.ptr -> i64
      %stored = arith.andi %sl, %m32 : i64
      %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
      %ks = layout.constant @EXT_SEALED
      %sb = arith.andi %cc, %ks : i64
      %lba = layout.load %d, @extent::@lba : !llvm.ptr -> i64
      %want = arith.addi %c65536, %c28 : i64
      %raw = llvm.call @alloc(%want) : (i64) -> !llvm.ptr
      %pt = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%pt, %c0, %c65536, %s32, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %rr = llvm.call @st_read(%st, %lba, %raw, %stored, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %ct = llvm.getelementptr %raw[12] : (!llvm.ptr) -> !llvm.ptr, i8
      %mc = llvm.call @memcmp(%ct, %pt, %c65536) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z32 = arith.constant 0 : i32
      %differs = arith.cmpi ne, %mc, %z32 : i32
      %q1 = arith.cmpi eq, %stored, %want : i64
      %q2 = arith.cmpi ne, %sb, %c0 : i64
      %q3 = arith.cmpi eq, %rr, %c0 : i64
      %q4 = arith.cmpi eq, %g, %c1 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %qq = arith.andi %q, %differs : i1
      %k5 = arith.constant 5 : i64
      %a4a = llvm.call @t_expect(%a3, %qq, %k5) : (i64, i1, i64) -> i64
      // The descriptor's fingerprint is keyed: not the plain BLAKE3-128 of
      // the chunk, which anyone could compute from a known file; an equal
      // chunk written again still deduplicates against it.
      %pfp = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      llvm.call @extent_fp(%pt, %c65536, %pfp) : (!llvm.ptr, i64, !llvm.ptr) -> ()
      %p0 = llvm.load %pfp : !llvm.ptr -> i64
      %pfp1 = llvm.getelementptr %pfp[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %p1 = llvm.load %pfp1 : !llvm.ptr -> i64
      %d0 = layout.load %d, @extent::@fp[%c0] : !llvm.ptr -> i64
      %d1 = layout.load %d, @extent::@fp[%c1] : !llvm.ptr -> i64
      %x0 = arith.xori %p0, %d0 : i64
      %x1 = arith.xori %p1, %d1 : i64
      %xx = arith.ori %x0, %x1 : i64
      %keyed = arith.cmpi ne, %xx, %c0 : i64
      %k11 = arith.constant 11 : i64
      %a4b = llvm.call @t_expect(%a4a, %keyed, %k11) : (i64, i1, i64) -> i64
      %kdh = arith.constant 4 : i64
      %dh0 = llvm.call @store_stat(%st, %kdh) : (!llvm.ptr, i64) -> i64
      %idc = func.call @mk(%st, %c0, %c100000, %s32) : (!llvm.ptr, i64, i64, i64) -> i64
      %dh1 = llvm.call @store_stat(%st, %kdh) : (!llvm.ptr, i64) -> i64
      %dedup = arith.cmpi ugt, %dh1, %dh0 : i64
      %k12 = arith.constant 12 : i64
      %a4 = llvm.call @t_expect(%a4b, %dedup, %k12) : (i64, i1, i64) -> i64
      llvm.call @free(%raw) : (!llvm.ptr) -> ()
      // Remount: locked.
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %lk = llvm.call @store_crypt_state(%st2) : (!llvm.ptr) -> i64
      %rb = llvm.call @obj_read(%st2, %idb, %c0, %pt, %c32) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ha = func.call @holds(%st2, %ida, %c0, %c0, %c100000, %s31, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %wr = llvm.call @obj_write(%st2, %ida, %c0, %pt, %c32) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %w1 = arith.cmpi eq, %lk, %c1 : i64
      %w2 = arith.cmpi eq, %rb, %eacces : i64
      %w3 = arith.cmpi eq, %wr, %eacces : i64
      %w4 = arith.cmpi eq, %rm, %c0 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w34 = arith.andi %w3, %w4 : i1
      %w1234 = arith.andi %w12, %w34 : i1
      %w = arith.andi %w1234, %ha : i1
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %w, %k6) : (i64, i1, i64) -> i64
      // Wrong passphrase, then the right one.
      %ub = llvm.call @store_crypt_unlock(%st2, %pb, %c28p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %ub, %eacces, %k7) : (i64, i64, i64, i64) -> i64
      %ug = llvm.call @store_crypt_unlock(%st2, %pg, %c28p) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %k8 = arith.constant 8 : i64
      %a7 = llvm.call @t_expect_eq(%a6, %ug, %c0, %k8) : (i64, i64, i64, i64) -> i64
      %hb = func.call @holds(%st2, %idb, %c0, %c0, %c100000, %s32, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %ha2 = func.call @holds(%st2, %ida, %c0, %c0, %c100000, %s31, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %hab = arith.andi %hb, %ha2 : i1
      %k9 = arith.constant 9 : i64
      %a8 = llvm.call @t_expect(%a7, %hab, %k9) : (i64, i1, i64) -> i64
      // Lock forgets the key and the mount's decoded chunks: the sealed
      // object read just now no longer reads, writes fail.
      llvm.call @store_crypt_lock(%st2) : (!llvm.ptr) -> ()
      %lk2 = llvm.call @store_crypt_state(%st2) : (!llvm.ptr) -> i64
      %wr2 = llvm.call @obj_write(%st2, %idb, %c0, %pt, %c32) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %rb2 = llvm.call @obj_read(%st2, %idb, %c0, %pt, %c32) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %l1 = arith.cmpi eq, %lk2, %c1 : i64
      %l2 = arith.cmpi eq, %wr2, %eacces : i64
      %l3 = arith.cmpi eq, %rb2, %eacces : i64
      %l12a = arith.andi %l1, %l2 : i1
      %l12 = arith.andi %l12a, %l3 : i1
      %k10 = arith.constant 10 : i64
      %a9 = llvm.call @t_expect(%a8, %l12, %k10) : (i64, i1, i64) -> i64
      llvm.call @free(%pt) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a9, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a9) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a9 : i64
    }
    return %r : i64
  }

  func.func private @mkk(%st: !llvm.ptr, %shard: i64, %size: i64, %seed: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = arith.maxui %size, %c1 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%buf, %c0, %size, %seed, %kind) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %id = llvm.call @obj_create(%st, %shard, %buf, %size) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  func.func @test_store_stream_codec() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c4096 = arith.constant 4096 : i64
    %c65536 = arith.constant 65536 : i64
    %c300000 = arith.constant 300000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s41 = arith.constant 41 : i64
      %idx = func.call @mk(%st0, %c0, %c300000, %s41) : (!llvm.ptr, i64, i64, i64) -> i64
      // A fresh mount (new cache keys): nothing of it is cached.  The
      // chunk cache starts empty (cache_set_policy rebuilds every shard
      // empty): the earlier tests' chunks would fill it, and a full
      // W-TinyLFU cache admits new one-hit chunks only against more
      // frequent ones, so resident counts would not show this read.
      %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ktl = layout.constant @CACHE_TINYLFU
      %cpol = llvm.call @cache_set_policy(%ktl) : (i64) -> i64
      %e0 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %buf = llvm.call @alloc(%c300000) : (i64) -> !llvm.ptr
      %vpp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %vrp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %rd:2 = scf.while (%o = %c0, %e = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %o, %c300000 : i64
        %ok = arith.cmpi eq, %e, %c0 : i64
        %go = arith.andi %more, %ok : i1
        scf.condition(%go) %o, %e : i64, i64
      } do {
      ^bb0(%o2: i64, %e2: i64):
        %p = llvm.getelementptr %buf[%o2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %n = llvm.call @obj_read_view(%st, %idx, %o2, %c1, %vpp, %vrp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
        %bad = arith.cmpi sle, %n, %c0 : i64
        %c99 = arith.constant 99 : i64
        %e3 = arith.select %bad, %c99, %c0 : i64
        scf.if %bad {
        } else {
          %vp = llvm.load %vpp : !llvm.ptr -> !llvm.ptr
          %vr = llvm.load %vrp : !llvm.ptr -> !llvm.ptr
          %m = llvm.call @memcpy(%p, %vp, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          llvm.call @cache_release(%vr) : (!llvm.ptr) -> ()
        }
        %o3 = arith.addi %o2, %n : i64
        scf.yield %o3, %e3 : i64, i64
      }
      %e1 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %ck = llvm.call @stt_check(%buf, %c0, %c300000, %s41, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %q1 = arith.cmpi eq, %ck, %c0 : i64
      %q2 = arith.cmpi eq, %rd#1, %c0 : i64
      %q3 = arith.cmpi eq, %e1, %e0 : i64
      %q4r = arith.cmpi eq, %rm, %c0 : i64
      %q4p = arith.cmpi eq, %cpol, %c0 : i64
      %q4 = arith.andi %q4r, %q4p : i1
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %q, %k2) : (i64, i1, i64) -> i64
      %ro = llvm.call @obj_read(%st, %idx, %c0, %buf, %c300000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %de = arith.subi %e2, %e1 : i64
      %c5 = arith.constant 5 : i64
      %q5 = arith.cmpi sge, %de, %c5 : i64
      %k3 = arith.constant 3 : i64
      %a2v = llvm.call @t_expect(%a1, %q5, %k3) : (i64, i1, i64) -> i64
      // Two views of the cached chunk 1 at different offsets: one buffer.
      %vo1 = arith.constant 65636 : i64
      %vo2 = arith.constant 70000 : i64
      %vq = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %wq = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %rq = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %sq = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %vn1 = llvm.call @obj_read_view(%st, %idx, %vo1, %c0, %vq, %rq) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %vn2 = llvm.call @obj_read_view(%st, %idx, %vo2, %c0, %wq, %sq) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %vv1 = llvm.load %vq : !llvm.ptr -> !llvm.ptr
      %vv2 = llvm.load %wq : !llvm.ptr -> !llvm.ptr
      %vr1 = llvm.load %rq : !llvm.ptr -> !llvm.ptr
      %vr2 = llvm.load %sq : !llvm.ptr -> !llvm.ptr
      %d12 = arith.subi %vo2, %vo1 : i64
      %v1d = llvm.getelementptr %vv1[%d12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %samep = llvm.icmp "eq" %v1d, %vv2 : !llvm.ptr
      %samer = llvm.icmp "eq" %vr1, %vr2 : !llvm.ptr
      %c65436 = arith.constant 65436 : i64
      %n1ok = arith.cmpi eq, %vn1, %c65436 : i64
      %vck = llvm.call @stt_check(%vv1, %vo1, %vn1, %s41, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %vckok = arith.cmpi eq, %vck, %c0 : i64
      %n2pos = arith.cmpi sgt, %vn2, %c0 : i64
      scf.if %n2pos {
        llvm.call @cache_release(%vr2) : (!llvm.ptr) -> ()
      }
      %n1pos = arith.cmpi sgt, %vn1, %c0 : i64
      scf.if %n1pos {
        llvm.call @cache_release(%vr1) : (!llvm.ptr) -> ()
      }
      %vw1 = arith.andi %samep, %samer : i1
      %vw2 = arith.andi %n1ok, %vckok : i1
      %vw = arith.andi %vw1, %vw2 : i1
      %k3v = arith.constant 7 : i64
      %a2 = llvm.call @t_expect(%a2v, %vw, %k3v) : (i64, i1, i64) -> i64
      // Signatures and entropy.
      %s42 = arith.constant 42 : i64
      %s43 = arith.constant 43 : i64
      %zb = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
      %z8 = arith.constant 0 : i8
      %m0 = llvm.call @memset(%zb, %z8, %c4096) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %i0 = llvm.call @extent_incompressible(%zb, %c4096) : (!llvm.ptr, i64) -> i1
      %zmagic = arith.constant 4247762216 : i32
      llvm.store %zmagic, %zb {alignment = 1 : i64} : i32, !llvm.ptr
      %i1 = llvm.call @extent_incompressible(%zb, %c4096) : (!llvm.ptr, i64) -> i1
      llvm.call @stt_fill(%zb, %c0, %c4096, %s42, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %i2 = llvm.call @extent_incompressible(%zb, %c4096) : (!llvm.ptr, i64) -> i1
      llvm.call @stt_fill(%zb, %c0, %c4096, %s43, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %i3 = llvm.call @extent_incompressible(%zb, %c4096) : (!llvm.ptr, i64) -> i1
      llvm.call @free(%zb) : (!llvm.ptr) -> ()
      %tr = arith.constant true
      %n0 = arith.xori %i0, %tr : i1
      %n3 = arith.xori %i3, %tr : i1
      %x1 = arith.andi %n0, %i1 : i1
      %x2 = arith.andi %i2, %n3 : i1
      %x = arith.andi %x1, %x2 : i1
      %k6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a2, %x, %k6) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a5, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a5) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a5 : i64
    }
    return %r : i64
  }

  // A coalescing reader: reads chunk 0 of the object in cx {st, id}; 0 when
  // its 64 KiB match the content (seed 51).
  func.func private @co_reader(%cx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c65536 = arith.constant 65536 : i64
    %s51 = arith.constant 51 : i64
    %st = llvm.load %cx : !llvm.ptr -> !llvm.ptr
    %ip = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %id = llvm.load %ip : !llvm.ptr -> i64
    %buf = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %n = llvm.call @obj_read(%st, %id, %c0, %buf, %c65536) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %ck = llvm.call @stt_check(%buf, %c0, %c65536, %s51, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %full = arith.cmpi eq, %n, %c65536 : i64
    %same = arith.cmpi eq, %ck, %c0 : i64
    %ok = arith.andi %full, %same : i1
    %r = arith.select %ok, %c0, %c1 : i64
    return %r : i64
  }

  func.func @test_store_coalesce() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c65536 = arith.constant 65536 : i64
    %s51 = arith.constant 51 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %id = func.call @mk(%st0, %c0, %c65536, %s51) : (!llvm.ptr, i64, i64, i64) -> i64
      // A fresh mount (new cache keys): the extent is cold.
      %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %a1 = llvm.call @t_expect_eq(%a0, %rm, %c0, %c2) : (i64, i64, i64, i64) -> i64
      %cx = llvm.alloca %c2 x i64 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      llvm.store %st, %cx : !llvm.ptr, !llvm.ptr
      %ip = llvm.getelementptr %cx[1] : (!llvm.ptr) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
      %l0 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %tasks = llvm.alloca %c4 x !llvm.ptr : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c4 step %c1 : i64 {
        %tk = work.spawn @co_reader(%cx) io
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
      }
      %bad = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
        %tp = llvm.getelementptr %tasks[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %x = work.join %tk
        %acc1 = arith.addi %acc, %x : i64
        scf.yield %acc1 : i64
      }
      %l1 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %ld = arith.subi %l1, %l0 : i64
      %a2 = llvm.call @t_expect_eq(%a1, %bad, %c0, %c3) : (i64, i64, i64, i64) -> i64
      %a3 = llvm.call @t_expect_eq(%a2, %ld, %c1, %c4) : (i64, i64, i64, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %fail = arith.cmpi ne, %a3, %c0 : i64
      scf.if %fail {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a3) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a3 : i64
    }
    return %r : i64
  }

  // Polls (10 ms) until extent_stat 0 reaches want or 5 s pass; the value.
  func.func private @loads_reach(%want: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c500 = arith.constant 500 : i64
    %ms10 = arith.constant 10000000 : i64
    %r:2 = scf.while (%i = %c0) : (i64) -> (i64, i64) {
      %l = llvm.call @extent_stat(%c0) : (i64) -> i64
      %short = arith.cmpi slt, %l, %want : i64
      %more = arith.cmpi ult, %i, %c500 : i64
      %go = arith.andi %short, %more : i1
      scf.condition(%go) %i, %l : i64, i64
    } do {
    ^bb0(%j: i64, %l2: i64):
      %x = llvm.call @sleep_ns(%ms10) : (i64) -> i1
      %j1 = arith.addi %j, %c1 : i64
      scf.yield %j1 : i64
    }
    return %r#1 : i64
  }

  func.func @test_store_hints() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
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
    %c10 = arith.constant 10 : i64
    %c100 = arith.constant 100 : i64
    %c4096 = arith.constant 4096 : i64
    %c262144 = arith.constant 262144 : i64
    %c393216 = arith.constant 393216 : i64
    %s52 = arith.constant 52 : i64
    %s53 = arith.constant 53 : i64
    %einval = arith.constant -22 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st0 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ida = func.call @mk(%st0, %c0, %c262144, %s52) : (!llvm.ptr, i64, i64, i64) -> i64
      %idb = func.call @mk(%st0, %c0, %c393216, %s53) : (!llvm.ptr, i64, i64, i64) -> i64
      %rm = llvm.call @stt_remount(%st0, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      // The chunk cache starts empty (cache_set_policy rebuilds every
      // shard empty): a cache the earlier tests filled admits new chunks
      // (W-TinyLFU) only against more frequent ones, so neither the
      // resident counts below nor the prefetched chunks would be this
      // test's alone.
      %ktl = layout.constant @CACHE_TINYLFU
      %cpol = llvm.call @cache_set_policy(%ktl) : (i64) -> i64
      // Validation and the packed word.
      %bk = llvm.call @obj_hint(%st, %ida, %c4, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %bp = llvm.call @obj_hint(%st, %ida, %c1, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
      %h1 = llvm.call @obj_hint(%st, %ida, %c1, %c2) : (!llvm.ptr, i64, i64, i64) -> i64
      %h2 = llvm.call @obj_hint(%st, %ida, %c2, %c100) : (!llvm.ptr, i64, i64, i64) -> i64
      %h3 = llvm.call @obj_hint(%st, %ida, %c3, %c3) : (!llvm.ptr, i64, i64, i64) -> i64
      %h4 = llvm.call @obj_hint(%st, %ida, %c0, %c1) : (!llvm.ptr, i64, i64, i64) -> i64
      %w = llvm.call @st_hint_word(%st, %ida) : (!llvm.ptr, i64) -> i64
      // 1 | 2 << 1 | 100 << 8 | 3 << 32
      %want = arith.constant 12884927493 : i64
      %a1 = llvm.call @t_expect_eq(%a0, %bk, %einval, %c2) : (i64, i64, i64, i64) -> i64
      %a2 = llvm.call @t_expect_eq(%a1, %bp, %einval, %c3) : (i64, i64, i64, i64) -> i64
      %hs = arith.ori %h1, %h2 : i64
      %hs2 = arith.ori %h3, %h4 : i64
      %hall = arith.ori %hs, %hs2 : i64
      %a3 = llvm.call @t_expect_eq(%a2, %hall, %c0, %c4) : (i64, i64, i64, i64) -> i64
      %a4 = llvm.call @t_expect_eq(%a3, %w, %want, %c5) : (i64, i64, i64, i64) -> i64
      // Clearing every hint removes the word.
      %x1 = llvm.call @obj_hint(%st, %ida, %c1, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %x2 = llvm.call @obj_hint(%st, %ida, %c2, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %x3 = llvm.call @obj_hint(%st, %ida, %c3, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      // Stream: a read of the whole object adds no cache entries.
      %buf = llvm.call @alloc(%c393216) : (i64) -> !llvm.ptr
      %e0 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %n1 = llvm.call @obj_read(%st, %ida, %c0, %buf, %c262144) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e1 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %ck1 = llvm.call @stt_check(%buf, %c0, %c262144, %s52, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %w0 = llvm.call @obj_hint(%st, %ida, %c0, %c0) : (!llvm.ptr, i64, i64, i64) -> i64
      %w1 = llvm.call @st_hint_word(%st, %ida) : (!llvm.ptr, i64) -> i64
      %n2 = llvm.call @obj_read(%st, %ida, %c0, %buf, %c262144) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %e2 = llvm.call @cache_stat(%c2) : (i64) -> i64
      %q1 = arith.cmpi eq, %e1, %e0 : i64
      %e04 = arith.addi %e1, %c4 : i64
      %q2 = arith.cmpi sge, %e2, %e04 : i64
      %q3 = arith.cmpi eq, %ck1, %c0 : i64
      %q4 = arith.cmpi eq, %w1, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %a5 = llvm.call @t_expect(%a4, %q, %c6) : (i64, i1, i64) -> i64
      // Prefetch 4: reading 4 KiB of chunk 0 loads chunks 1-4 too; reading
      // them afterwards loads nothing more.
      %p1 = llvm.call @obj_hint(%st, %idb, %c3, %c4) : (!llvm.ptr, i64, i64, i64) -> i64
      %l0 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %n3 = llvm.call @obj_read(%st, %idb, %c0, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %l5 = arith.addi %l0, %c5 : i64
      %l1 = func.call @loads_reach(%l5) : (i64) -> i64
      %off1 = arith.constant 65536 : i64
      %c262 = arith.constant 262144 : i64
      %n4 = llvm.call @obj_read(%st, %idb, %off1, %buf, %c262) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %l2 = llvm.call @extent_stat(%c0) : (i64) -> i64
      %ck2 = llvm.call @stt_check(%buf, %off1, %c262, %s53, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ld1 = arith.subi %l1, %l0 : i64
      %a6 = llvm.call @t_expect_eq(%a5, %ld1, %c5, %c7) : (i64, i64, i64, i64) -> i64
      %ld2 = arith.subi %l2, %l1 : i64
      %ld2ok = arith.cmpi eq, %ld2, %c0 : i64
      %ck2ok = arith.cmpi eq, %ck2, %c0 : i64
      %v8 = arith.andi %ld2ok, %ck2ok : i1
      %a7 = llvm.call @t_expect(%a6, %v8, %c8) : (i64, i1, i64) -> i64
      %xa = arith.ori %x1, %x2 : i64
      %xb = arith.ori %x3, %w0 : i64
      %xc = arith.ori %xa, %xb : i64
      %xd = arith.ori %xc, %p1 : i64
      %a8 = llvm.call @t_expect_eq(%a7, %xd, %c0, %c9) : (i64, i64, i64, i64) -> i64
      %a9r = llvm.call @t_expect_eq(%a8, %rm, %c0, %c10) : (i64, i64, i64, i64) -> i64
      %c11h = arith.constant 11 : i64
      %a9 = llvm.call @t_expect_eq(%a9r, %cpol, %c0, %c11h) : (i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %fail = arith.cmpi ne, %a9, %c0 : i64
      scf.if %fail {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a9) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a9 : i64
    }
    return %r : i64
  }

  // The maintenance task runs the joint controller: after 2.5 s of a
  // mounted store at least one step ran and every knob is in range.
  func.func @test_store_ctl() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c65536 = arith.constant 65536 : i64
    %s54 = arith.constant 54 : i64
    %wait = arith.constant 2500000000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %id = func.call @mk(%st, %c0, %c65536, %s54) : (!llvm.ptr, i64, i64, i64) -> i64
      %x = llvm.call @sleep_ns(%wait) : (i64) -> i1
      %steps = llvm.call @st_ctl_stat(%st, %c0) : (!llvm.ptr, i64) -> i64
      %cap = llvm.call @st_ctl_stat(%st, %c1) : (!llvm.ptr, i64) -> i64
      %w = llvm.call @st_ctl_stat(%st, %c2) : (!llvm.ptr, i64) -> i64
      %ra = llvm.call @st_ctl_stat(%st, %c3) : (!llvm.ptr, i64) -> i64
      %qd = llvm.call @st_ctl_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
      %cpu = llvm.mlir.addressof @cpu_count : !llvm.ptr
      %ncpu = llvm.load %cpu : !llvm.ptr -> i64
      %a1 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %ok2 = arith.cmpi sge, %steps, %c1 : i64
      %a2 = llvm.call @t_expect(%a1, %ok2, %c2) : (i64, i1, i64) -> i64
      %ok3a = arith.cmpi sge, %w, %c1 : i64
      %ok3b = arith.cmpi sle, %w, %ncpu : i64
      %ok3 = arith.andi %ok3a, %ok3b : i1
      %a3 = llvm.call @t_expect(%a2, %ok3, %c3) : (i64, i1, i64) -> i64
      %ok4a = arith.cmpi sge, %ra, %c8 : i64
      %ok4b = arith.cmpi sge, %qd, %c1 : i64
      %ok4c = arith.cmpi sge, %cap, %c2 : i64
      %ok4ab = arith.andi %ok4a, %ok4b : i1
      %ok4 = arith.andi %ok4ab, %ok4c : i1
      %a4 = llvm.call @t_expect(%a3, %ok4, %c4) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %fail = arith.cmpi ne, %a4, %c0 : i64
      scf.if %fail {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }

  func.func @test_store_placement() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %c8192 = arith.constant 8192 : i64
    %c4096 = arith.constant 4096 : i64
    %c1m = arith.constant 1048576 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s51 = arith.constant 51 : i64
      %s52 = arith.constant 52 : i64
      %small = func.call @mk(%st, %c0, %c4096, %s51) : (!llvm.ptr, i64, i64, i64) -> i64
      %large = func.call @mk(%st, %c0, %c1m, %s52) : (!llvm.ptr, i64, i64, i64) -> i64
      %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %esz = layout.size @extent
      %d1 = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %d2 = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g1 = func.call @chunk0_desc(%st, %small, %d1) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %g2 = func.call @chunk0_desc(%st, %large, %d2) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %l1 = layout.load %d1, @extent::@lba : !llvm.ptr -> i64
      %l2 = layout.load %d2, @extent::@lba : !llvm.ptr -> i64
      %sh = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
      %ko = layout.constant @TREE_OBJ
      %root = layout.load %ds, @shard_state::@roots[%ko] : !llvm.ptr -> i64
      %o1 = arith.subi %l1, %c8192 : i64
      %o2 = arith.subi %l2, %c8192 : i64
      %o3 = arith.subi %root, %c8192 : i64
      %s1 = arith.shrui %o1, %c22 : i64
      %s2 = arith.shrui %o2, %c22 : i64
      %s3 = arith.shrui %o3, %c22 : i64
      %n12 = arith.cmpi ne, %s1, %s2 : i64
      %n13 = arith.cmpi ne, %s1, %s3 : i64
      %n23 = arith.cmpi ne, %s2, %s3 : i64
      %g1ok = arith.cmpi eq, %g1, %c1 : i64
      %g2ok = arith.cmpi eq, %g2, %c1 : i64
      %b0 = arith.andi %n12, %n13 : i1
      %b1 = arith.andi %b0, %n23 : i1
      %b2 = arith.andi %g1ok, %g2ok : i1
      %b = arith.andi %b1, %b2 : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %b, %k2) : (i64, i1, i64) -> i64
      %hs = func.call @holds(%st, %small, %c0, %c0, %c4096, %s51, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %hl = func.call @holds(%st, %large, %c0, %c0, %c1m, %s52, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %hh = arith.andi %hs, %hl : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %hh, %k3) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a2, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a2) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a2 : i64
    }
    return %r : i64
  }

  func.func @test_store_clean_parallel() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c21 = arith.constant 21 : i64
    %size = arith.constant 1572864 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c4, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %ids = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
      %buf = llvm.call @alloc(%size) : (i64) -> !llvm.ptr
      %s60 = arith.constant 60 : i64
      // Shard k: an object rewritten three times; the last content is seed
      // 60 + 4 * 2 + k.
      scf.for %k = %c0 to %c4 step %c1 : i64 {
        %seed0 = arith.addi %s60, %k : i64
        %id = func.call @mk(%st, %k, %size, %seed0) : (!llvm.ptr, i64, i64, i64) -> i64
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %id, %ip : i64, !llvm.ptr
        scf.for %w = %c1 to %c3 step %c1 : i64 {
          %w4 = arith.muli %w, %c4 : i64
          %sw = arith.addi %seed0, %w4 : i64
          llvm.call @stt_fill(%buf, %c0, %size, %sw, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          %x = llvm.call @obj_write(%st, %id, %c0, %buf, %size) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
        }
      }
      %y2 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %cl = llvm.call @store_clean(%st, %c1) : (!llvm.ptr, i64) -> i64
      %pm = llvm.call @store_stat(%st, %c21) : (!llvm.ptr, i64) -> i64
      %okp = arith.cmpi sge, %pm, %c2 : i64
      %okc = arith.cmpi eq, %cl, %pm : i64
      %ok1 = arith.andi %okp, %okc : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %ok1, %k2) : (i64, i1, i64) -> i64
      %c8 = arith.constant 8 : i64
      %check = scf.for %k = %c0 to %c4 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %sk = arith.addi %s60, %k : i64
        %seed = arith.addi %sk, %c8 : i64
        %h = func.call @holds(%st, %id, %c0, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
        %o2 = arith.andi %ok, %h : i1
        scf.yield %o2 : i1
      }
      %rf = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
      %q = arith.andi %check, %rf : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %q, %k3) : (i64, i1, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %check2 = scf.for %k = %c0 to %c4 step %c1 iter_args(%ok = %t) -> (i1) : i64 {
        %ip = llvm.getelementptr %ids[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %sk = arith.addi %s60, %k : i64
        %seed = arith.addi %sk, %c8 : i64
        %h = func.call @holds(%st2, %id, %c0, %c0, %size, %seed, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
        %o2 = arith.andi %ok, %h : i1
        scf.yield %o2 : i1
      }
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %q2 = arith.andi %check2, %rmok : i1
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %q2, %k4) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %m = llvm.mlir.addressof @m_par : !llvm.ptr
      llvm.call @stt_say(%m, %pm) : (!llvm.ptr, i64) -> ()
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a3, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a3) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a3 : i64
    }
    return %r : i64
  }

  // Flips byte 10 of the copy at byte address a on the device.
  func.func private @damage(%dev: !llvm.ptr, %a: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c4096 = arith.constant 4096 : i64
    %m = arith.constant -4096 : i64
    %ff = arith.constant -1 : i8
    %blk = arith.andi %a, %m : i64
    %in = arith.subi %a, %blk : i64
    %sec = arith.shrui %blk, %c9 : i64
    %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %r = llvm.call @blk_dev_rw(%dev, %c0, %sec, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %o = arith.addi %in, %c10 : i64
    %p = llvm.getelementptr %buf[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %p : !llvm.ptr -> i8
    %nb = arith.xori %b, %ff : i8
    llvm.store %nb, %p : i8, !llvm.ptr
    %w = llvm.call @blk_dev_rw(%dev, %c1, %sec, %buf, %c4096) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %bad = arith.cmpi slt, %w, %c0 : i64
    %x = arith.select %bad, %w, %c0 : i64
    return %x : i64
  }
  // Unmounts (synced), damages the copy at a, mounts again into *out.
  func.func private @damage_remount(%st: !llvm.ptr, %dev: !llvm.ptr, %a: i64, %b: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %t = arith.constant true
    %u = llvm.call @store_unmount(%st, %t) : (!llvm.ptr, i1) -> i64
    %d1 = func.call @damage(%dev, %a) : (!llvm.ptr, i64) -> i64
    %hasb = arith.cmpi ne, %b, %c0 : i64
    %d2 = scf.if %hasb -> (i64) {
      %x = func.call @damage(%dev, %b) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %m = llvm.call @store_mount(%dev, %out) : (!llvm.ptr, !llvm.ptr) -> i64
    %e0 = arith.minsi %u, %d1 : i64
    %e1 = arith.minsi %e0, %d2 : i64
    %e = arith.minsi %e1, %m : i64
    return %e : i64
  }
  func.func @test_store_mirror() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c22 = arith.constant 22 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c25 = arith.constant 25 : i64
    %c26 = arith.constant 26 : i64
    %c8192 = arith.constant 8192 : i64
    %c100000 = arith.constant 100000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s70 = arith.constant 70 : i64
      %s71 = arith.constant 71 : i64
      %idp = func.call @mk(%st, %c0, %c100000, %s70) : (!llvm.ptr, i64, i64, i64) -> i64
      %sm = llvm.call @store_set_mirror(%st, %c1) : (!llvm.ptr, i64) -> i64
      %idm = func.call @mk(%st, %c0, %c100000, %s71) : (!llvm.ptr, i64, i64, i64) -> i64
      %y = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %esz = layout.size @extent
      %dm = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %dp = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g1 = func.call @chunk0_desc(%st, %idm, %dm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %g2 = func.call @chunk0_desc(%st, %idp, %dp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %mlba = layout.load %dm, @extent::@lba : !llvm.ptr -> i64
      %mmir = layout.load %dm, @extent::@mirror : !llvm.ptr -> i64
      %plba = layout.load %dp, @extent::@lba : !llvm.ptr -> i64
      %pmir = layout.load %dp, @extent::@mirror : !llvm.ptr -> i64
      %c22s = arith.constant 22 : i64
      %o1 = arith.subi %mlba, %c8192 : i64
      %o2 = arith.subi %mmir, %c8192 : i64
      %sg1 = arith.shrui %o1, %c22s : i64
      %sg2 = arith.shrui %o2, %c22s : i64
      %q1 = arith.cmpi ne, %mmir, %c0 : i64
      %q2 = arith.cmpi ne, %sg1, %sg2 : i64
      %q3 = arith.cmpi eq, %pmir, %c0 : i64
      %q4 = arith.cmpi eq, %sm, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %q, %k2) : (i64, i1, i64) -> i64
      // Both primaries damaged on the device.
      %dr = func.call @damage_remount(%st, %dev, %mlba, %plba, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %mr0 = llvm.call @store_stat(%st2, %c26) : (!llvm.ptr, i64) -> i64
      %hm = func.call @holds(%st2, %idm, %c0, %c0, %c100000, %s71, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %mr1 = llvm.call @store_stat(%st2, %c26) : (!llvm.ptr, i64) -> i64
      %buf = llvm.call @alloc(%c100000) : (i64) -> !llvm.ptr
      %rp = llvm.call @obj_read(%st2, %idp, %c0, %buf, %c100000) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ebad = arith.constant -74 : i64
      %w1 = arith.cmpi eq, %dr, %c0 : i64
      %w2 = arith.cmpi sgt, %mr1, %mr0 : i64
      %w3 = arith.cmpi eq, %rp, %ebad : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w123 = arith.andi %w12, %w3 : i1
      %w = arith.andi %w123, %hm : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %w, %k3) : (i64, i1, i64) -> i64
      // Scrub.
      %b0 = llvm.call @store_stat(%st2, %c23) : (!llvm.ptr, i64) -> i64
      %rw0 = llvm.call @store_stat(%st2, %c24) : (!llvm.ptr, i64) -> i64
      %ls0 = llvm.call @store_stat(%st2, %c25) : (!llvm.ptr, i64) -> i64
      %sc0 = llvm.call @store_stat(%st2, %c22) : (!llvm.ptr, i64) -> i64
      %scr = llvm.call @store_scrub(%st2) : (!llvm.ptr) -> i64
      %b1 = llvm.call @store_stat(%st2, %c23) : (!llvm.ptr, i64) -> i64
      %rw1 = llvm.call @store_stat(%st2, %c24) : (!llvm.ptr, i64) -> i64
      %ls1 = llvm.call @store_stat(%st2, %c25) : (!llvm.ptr, i64) -> i64
      %sc1 = llvm.call @store_stat(%st2, %c22) : (!llvm.ptr, i64) -> i64
      %db = arith.subi %b1, %b0 : i64
      %drw = arith.subi %rw1, %rw0 : i64
      %dls = arith.subi %ls1, %ls0 : i64
      %dsc = arith.subi %sc1, %sc0 : i64
      %c2 = arith.constant 2 : i64
      %v0 = arith.cmpi eq, %scr, %c0 : i64
      %v1 = arith.cmpi eq, %db, %c2 : i64
      %v2 = arith.cmpi sge, %drw, %c2 : i64
      %v3 = arith.cmpi eq, %dls, %c1 : i64
      %c4 = arith.constant 4 : i64
      %v4 = arith.cmpi sge, %dsc, %c4 : i64
      %v01 = arith.andi %v0, %v1 : i1
      %v23 = arith.andi %v2, %v3 : i1
      %v0123 = arith.andi %v01, %v23 : i1
      %v = arith.andi %v0123, %v4 : i1
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %v, %k4) : (i64, i1, i64) -> i64
      // The rewritten primary serves reads when the second copy is damaged.
      %g3 = func.call @chunk0_desc(%st2, %idm, %dm) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %nlba = layout.load %dm, @extent::@lba : !llvm.ptr -> i64
      %nmir = layout.load %dm, @extent::@mirror : !llvm.ptr -> i64
      %moved = arith.cmpi ne, %nlba, %mlba : i64
      %dr2 = func.call @damage_remount(%st2, %dev, %nmir, %c0, %out) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr) -> i64
      %st3 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %hm2 = func.call @holds(%st3, %idm, %c0, %c0, %c100000, %s71, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %rf = func.call @refs_ok(%st3) : (!llvm.ptr) -> i1
      %x0 = arith.cmpi eq, %dr2, %c0 : i64
      %x1 = arith.andi %x0, %moved : i1
      %x2 = arith.andi %x1, %hm2 : i1
      %x = arith.andi %x2, %rf : i1
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %x, %k5) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st3, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a4, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }

  func.func @test_store_dict() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c255 = arith.constant 255 : i64
    %c16 = arith.constant 16 : i64
    %m16 = arith.constant 65535 : i64
    %c1m = arith.constant 1048576 : i64
    %c2m = arith.constant 2097152 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %s80 = arith.constant 80 : i64
      %s81 = arith.constant 81 : i64
      %idx = func.call @mkk(%st, %c0, %c1m, %s80, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      // 1 + 4 MiB in the cold stream: the first segment fills and is
      // sealed, then mostly dead.
      %c35m = arith.constant 4194304 : i64
      %idg = func.call @mk(%st, %c0, %c35m, %s81) : (!llvm.ptr, i64, i64, i64) -> i64
      %y0 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %dg = llvm.call @obj_delete(%st, %idg) : (!llvm.ptr, i64) -> i64
      %y1 = llvm.call @store_sync(%st) : (!llvm.ptr) -> i64
      %d0 = llvm.call @store_dict_current(%st) : (!llvm.ptr) -> i64
      %id = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
      %d1 = llvm.call @store_dict_current(%st) : (!llvm.ptr) -> i64
      %q1 = arith.cmpi eq, %d0, %c0 : i64
      %q2 = arith.cmpi eq, %id, %c1 : i64
      %q3 = arith.cmpi eq, %d1, %c1 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %q, %k2) : (i64, i1, i64) -> i64
      // Cold right away: relocation recompresses with the dictionary.
      llvm.call @store_set_cold_age(%st, %c0) : (!llvm.ptr, i64) -> ()
      %cl = llvm.call @store_clean(%st, %c4) : (!llvm.ptr, i64) -> i64
      %esz = layout.size @extent
      %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g = func.call @chunk0_desc(%st, %idx, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
      %cid = arith.andi %cc, %c255 : i64
      %dsh = arith.shrui %cc, %c16 : i64
      %did = arith.andi %dsh, %m16 : i64
      %c3 = arith.constant 3 : i64
      %w1 = arith.cmpi eq, %cid, %c3 : i64
      %w2 = arith.cmpi eq, %did, %c1 : i64
      %w3 = arith.cmpi sge, %cl, %c1 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w = arith.andi %w12, %w3 : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %w, %k3) : (i64, i1, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %buf = llvm.call @alloc(%c1m) : (i64) -> !llvm.ptr
      %rd = llvm.call @obj_read(%st2, %idx, %c0, %buf, %c1m) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %ck = llvm.call @stt_check(%buf, %c0, %c1m, %s80, %c1) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %rf = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %v1 = arith.cmpi eq, %rd, %c1m : i64
      %v2 = arith.cmpi eq, %ck, %c0 : i64
      %v3 = arith.cmpi eq, %rm, %c0 : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v123 = arith.andi %v12, %v3 : i1
      %v = arith.andi %v123, %rf : i1
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %v, %k4) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a3, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a3) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a3 : i64
    }
    return %r : i64
  }

  // view_list counter: cx[0] += 1 per entry.
  func.func private @cb_count(%cx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %v = llvm.load %cx : !llvm.ptr -> i64
    %v1 = arith.addi %v, %c1 : i64
    llvm.store %v1, %cx : i64, !llvm.ptr
    return %c0 : i64
  }
  // view_by_type: cx[1] = 1 when oid == cx[0].
  func.func private @cb_seek(%cx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %want = llvm.load %cx : !llvm.ptr -> i64
    %hit = arith.cmpi eq, %oid, %want : i64
    scf.if %hit {
      %p = llvm.getelementptr %cx[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %c1, %p : i64, !llvm.ptr
    }
    return %c0 : i64
  }
  // Is oid among the first n ids of arr?
  func.func private @among(%arr: !llvm.ptr, %n: i64, %oid: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = arith.constant false
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %f) -> (i1) : i64 {
      %p = llvm.getelementptr %arr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %v = llvm.load %p : !llvm.ptr -> i64
      %e = arith.cmpi eq, %v, %oid : i64
      %a2 = arith.ori %a, %e : i1
      scf.yield %a2 : i1
    }
    return %r : i1
  }
  // Puts (time, oid) entries oid0 .. oid0 + m - 1 into shard's mtime
  // index (time-view tie test; the oids need no objects).
  func.func private @put_times(%t: !llvm.ptr, %shard: i64, %time: i64, %oid0: i64, %m: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kix = layout.constant @VIEW_MTIME_IDX
    %e = scf.for %i = %c0 to %m step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %oid = arith.addi %oid0, %i : i64
      %r = llvm.call @txn_sidx_put(%t, %shard, %kix, %time, %oid) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %ok = arith.cmpi eq, %acc, %c0 : i64
      %a = arith.select %ok, %r, %acc : i64
      scf.yield %a : i64
    }
    return %e : i64
  }
  // view_by_time keeps equal times in scan order (shard, then oid): with
  // shard 0 holding (T, 100..111), (T+1, 200..209) and shard 1 (T, 1..12),
  // (T+1, 50..55), the 40 entries of [T, T+1] must come back as oids
  // 100..111, 1..12, 200..209, 50..55 (24 equal times; a sort by (time,
  // oid) or an unstable one would put 1..12 first or mix them).
  func.func private @time_ties(%st: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c24 = arith.constant 24 : i64
    %c34 = arith.constant 34 : i64
    %c40 = arith.constant 40 : i64
    %c64 = arith.constant 64 : i64
    %c50 = arith.constant 50 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %tt = arith.constant 1000 : i64
    %tt1 = arith.constant 1001 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %t = llvm.call @txn_begin(%st) : (!llvm.ptr) -> !llvm.ptr
    %not = llvm.icmp "eq" %t, %null : !llvm.ptr
    %r = scf.if %not -> (i1) {
      %f = arith.constant false
      scf.yield %f : i1
    } else {
      %p1 = func.call @put_times(%t, %c0, %tt, %c100, %c12) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p2 = func.call @put_times(%t, %c0, %tt1, %c200, %c10) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p3 = func.call @put_times(%t, %c1, %tt, %c1, %c12) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %p4 = func.call @put_times(%t, %c1, %tt1, %c50, %c6) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %cm = llvm.call @txn_commit(%t) : (!llvm.ptr) -> i64
      %e1 = arith.ori %p1, %p2 : i64
      %e2 = arith.ori %p3, %p4 : i64
      %e3 = arith.ori %e1, %e2 : i64
      %e = arith.ori %e3, %cm : i64
      %oids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %times = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %n = llvm.call @view_by_time(%st, %tt, %tt1, %oids, %times, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      // Expected oid and time of position j.
      %good = scf.for %j = %c0 to %c40 step %c1 iter_args(%ok = %e) -> (i64) : i64 {
        %a = arith.cmpi ult, %j, %c12 : i64
        %b = arith.cmpi ult, %j, %c24 : i64
        %d = arith.cmpi ult, %j, %c34 : i64
        %wa = arith.addi %c100, %j : i64
        %jb = arith.subi %j, %c12 : i64
        %wb = arith.addi %c1, %jb : i64
        %jc = arith.subi %j, %c24 : i64
        %wc = arith.addi %c200, %jc : i64
        %jd = arith.subi %j, %c34 : i64
        %wd = arith.addi %c50, %jd : i64
        %w3 = arith.select %d, %wc, %wd : i64
        %w2 = arith.select %b, %wb, %w3 : i64
        %want = arith.select %a, %wa, %w2 : i64
        %wantt = arith.select %b, %tt, %tt1 : i64
        %op = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %tp = llvm.getelementptr %times[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %ov = llvm.load %op : !llvm.ptr -> i64
        %tv = llvm.load %tp : !llvm.ptr -> i64
        %o1 = arith.cmpi eq, %ov, %want : i64
        %o2 = arith.cmpi eq, %tv, %wantt : i64
        %oo = arith.andi %o1, %o2 : i1
        %bad = arith.select %oo, %c0, %c1 : i64
        %ok2 = arith.ori %ok, %bad : i64
        scf.yield %ok2 : i64
      }
      %cnt = arith.cmpi eq, %n, %c40 : i64
      %clean = arith.cmpi eq, %good, %c0 : i64
      %all = arith.andi %cnt, %clean : i1
      scf.yield %all : i1
    }
    return %r : i1
  }
  func.func @test_store_views() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c20 = arith.constant 20 : i64
    %c64 = arith.constant 64 : i64
    %c100 = arith.constant 100 : i64
    %cmax = arith.constant -1 : i64
    %enoent = arith.constant -2 : i64
    %eexist = arith.constant -17 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %na = llvm.mlir.addressof @n_a : !llvm.ptr
      %nx = llvm.mlir.addressof @n_x : !llvm.ptr
      %ny = llvm.mlir.addressof @n_y : !llvm.ptr
      %d = llvm.call @view_mkdir(%st, %c0, %na, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %s90 = arith.constant 90 : i64
      %f1 = func.call @mk(%st, %c1, %c100, %s90) : (!llvm.ptr, i64, i64, i64) -> i64
      %l1 = llvm.call @view_link(%st, %d, %nx, %c1, %f1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %lk = llvm.call @view_lookup(%st, %d, %nx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %pax = llvm.mlir.addressof @p_ax : !llvm.ptr
      %rs = llvm.call @view_resolve(%st, %pax, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %f2 = func.call @mk(%st, %c0, %c100, %s90) : (!llvm.ptr, i64, i64, i64) -> i64
      %l2 = llvm.call @view_link(%st, %d, %nx, %c1, %f2) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
      %q0 = arith.cmpi sgt, %d, %c0 : i64
      %q1 = arith.cmpi eq, %l1, %c0 : i64
      %q2 = arith.cmpi eq, %lk, %f1 : i64
      %q3 = arith.cmpi eq, %rs, %f1 : i64
      %q4 = arith.cmpi eq, %l2, %eexist : i64
      %q01 = arith.andi %q0, %q1 : i1
      %q23 = arith.andi %q2, %q3 : i1
      %q0123 = arith.andi %q01, %q23 : i1
      %q = arith.andi %q0123, %q4 : i1
      %k2 = arith.constant 2 : i64
      %a1 = llvm.call @t_expect(%a0, %q, %k2) : (i64, i1, i64) -> i64
      // 20 more names "n00".."n19".
      %nb = llvm.alloca %c4 x i8 : (i64) -> !llvm.ptr
      %ids = llvm.alloca %c20 x i64 : (i64) -> !llvm.ptr
      %ch_n = arith.constant 110 : i8
      %ch_0 = arith.constant 48 : i8
      %c10 = arith.constant 10 : i64
      %le:2 = scf.for %i = %c0 to %c20 step %c1 iter_args(%e = %c0, %okl = %t) -> (i64, i1) : i64 {
        llvm.store %ch_n, %nb : i8, !llvm.ptr
        %tens = arith.divui %i, %c10 : i64
        %ones = arith.remui %i, %c10 : i64
        %t8 = arith.trunci %tens : i64 to i8
        %o8 = arith.trunci %ones : i64 to i8
        %d1 = arith.addi %t8, %ch_0 : i8
        %d2 = arith.addi %o8, %ch_0 : i8
        %p1 = llvm.getelementptr %nb[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %p2 = llvm.getelementptr %nb[2] : (!llvm.ptr) -> !llvm.ptr, i8
        llvm.store %d1, %p1 : i8, !llvm.ptr
        llvm.store %d2, %p2 : i8, !llvm.ptr
        %id = func.call @mk(%st, %c0, %c20, %i) : (!llvm.ptr, i64, i64, i64) -> i64
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %id, %ip : i64, !llvm.ptr
        %l = llvm.call @view_link(%st, %d, %nb, %c3, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %g = llvm.call @view_lookup(%st, %d, %nb, %c3) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok1 = arith.cmpi eq, %g, %id : i64
        %ok2 = arith.andi %okl, %ok1 : i1
        %e2 = arith.minsi %e, %l : i64
        scf.yield %e2, %ok2 : i64, i1
      }
      %cnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %cnt : i64, !llvm.ptr
      %fpc = work.fn_addr @cb_count
      %nl = llvm.call @view_list(%st, %d, %fpc, %cnt) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %nlc = llvm.load %cnt : !llvm.ptr -> i64
      %c21 = arith.constant 21 : i64
      %w1 = arith.cmpi eq, %le#0, %c0 : i64
      %w2 = arith.cmpi eq, %nl, %c21 : i64
      %w3 = arith.cmpi eq, %nlc, %c21 : i64
      %w12 = arith.andi %w1, %w2 : i1
      %w123 = arith.andi %w12, %w3 : i1
      %w = arith.andi %w123, %le#1 : i1
      %k3 = arith.constant 3 : i64
      %a2 = llvm.call @t_expect(%a1, %w, %k3) : (i64, i1, i64) -> i64
      // Long names: five 200-byte names sharing a 197-byte prefix link,
      // resolve and list; a sixth and the bare prefix are absent; 248
      // bytes is -EINVAL.
      %lg5 = arith.constant 5 : i64
      %lg197 = arith.constant 197 : i64
      %lg200 = arith.constant 200 : i64
      %lg248 = arith.constant 248 : i64
      %lg256 = arith.constant 256 : i64
      %lg26 = arith.constant 26 : i64
      %lginval = arith.constant -22 : i64
      %lgL = arith.constant 76 : i8
      %lg5ch = arith.constant 53 : i8
      %lgb = llvm.alloca %lg256 x i8 : (i64) -> !llvm.ptr
      %lgm = llvm.call @memset(%lgb, %lgL, %lg256) : (!llvm.ptr, i8, i64) -> !llvm.ptr
      %lgt0 = llvm.getelementptr %lgb[197] : (!llvm.ptr) -> !llvm.ptr, i8
      %lgt1 = llvm.getelementptr %lgb[198] : (!llvm.ptr) -> !llvm.ptr, i8
      %lgt2 = llvm.getelementptr %lgb[199] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %ch_0, %lgt0 : i8, !llvm.ptr
      llvm.store %ch_0, %lgt1 : i8, !llvm.ptr
      %lgl:2 = scf.for %i = %c0 to %lg5 step %c1 iter_args(%e = %c0, %okl = %t) -> (i64, i1) : i64 {
        %i8 = arith.trunci %i : i64 to i8
        %dg = arith.addi %i8, %ch_0 : i8
        llvm.store %dg, %lgt2 : i8, !llvm.ptr
        %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %id = llvm.load %ip : !llvm.ptr -> i64
        %l = llvm.call @view_link(%st, %d, %lgb, %lg200, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        %g = llvm.call @view_lookup(%st, %d, %lgb, %lg200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %ok1 = arith.cmpi eq, %g, %id : i64
        %ok2 = arith.andi %okl, %ok1 : i1
        %e2 = arith.minsi %e, %l : i64
        scf.yield %e2, %ok2 : i64, i1
      }
      llvm.store %lg5ch, %lgt2 : i8, !llvm.ptr
      %lgg6 = llvm.call @view_lookup(%st, %d, %lgb, %lg200) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lggp = llvm.call @view_lookup(%st, %d, %lgb, %lg197) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lggl = llvm.call @view_lookup(%st, %d, %lgb, %lg248) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %lgcnt = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %lgcnt : i64, !llvm.ptr
      %lgnl = llvm.call @view_list(%st, %d, %fpc, %lgcnt) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %lgnc = llvm.load %lgcnt : !llvm.ptr -> i64
      %lgq1 = arith.cmpi eq, %lgl#0, %c0 : i64
      %lgq2 = arith.cmpi eq, %lgg6, %enoent : i64
      %lgq3 = arith.cmpi eq, %lggp, %enoent : i64
      %lgq4 = arith.cmpi eq, %lggl, %lginval : i64
      %lgq5 = arith.cmpi eq, %lgnl, %lg26 : i64
      %lgq6 = arith.cmpi eq, %lgnc, %lg26 : i64
      %lgq12 = arith.andi %lgq1, %lgq2 : i1
      %lgq34 = arith.andi %lgq3, %lgq4 : i1
      %lgq56 = arith.andi %lgq5, %lgq6 : i1
      %lgq1234 = arith.andi %lgq12, %lgq34 : i1
      %lgq = arith.andi %lgq1234, %lgq56 : i1
      %lgok = arith.andi %lgq, %lgl#1 : i1
      %k8 = arith.constant 8 : i64
      %a2b = llvm.call @t_expect(%a2, %lgok, %k8) : (i64, i1, i64) -> i64
      // Rename /a/x -> /y, unlink.
      %rn = llvm.call @view_rename(%st, %d, %nx, %c1, %c0, %ny, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %gy = llvm.call @view_lookup(%st, %c0, %ny, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gx = llvm.call @view_lookup(%st, %d, %nx, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %un = llvm.call @view_unlink(%st, %c0, %ny, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %gy2 = llvm.call @view_lookup(%st, %c0, %ny, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %v1 = arith.cmpi eq, %rn, %c0 : i64
      %v2 = arith.cmpi eq, %gy, %f1 : i64
      %v3 = arith.cmpi eq, %gx, %enoent : i64
      %v4 = arith.cmpi eq, %un, %f1 : i64
      %v5 = arith.cmpi eq, %gy2, %enoent : i64
      %v12 = arith.andi %v1, %v2 : i1
      %v34 = arith.andi %v3, %v4 : i1
      %v1234 = arith.andi %v12, %v34 : i1
      %v = arith.andi %v1234, %v5 : i1
      %k4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2b, %v, %k4) : (i64, i1, i64) -> i64
      // Type view.
      %sk = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      llvm.store %d, %sk : i64, !llvm.ptr
      %sk1 = llvm.getelementptr %sk[8] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %c0, %sk1 : i64, !llvm.ptr
      %ndir = llvm.mlir.addressof @n_dir : !llvm.ptr
      %fps = work.fn_addr @cb_seek
      %bt = llvm.call @view_by_type(%st, %ndir, %c3, %fps, %sk) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %seen = llvm.load %sk1 : !llvm.ptr -> i64
      %u1 = arith.cmpi eq, %seen, %c1 : i64
      %k5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %u1, %k5) : (i64, i1, i64) -> i64
      // Time view: writes move f1 to now; deletion drops it.  The index
      // lags (store/lagidx.mlir): five writes queue five changes, and the
      // read folds them into two index operations (f1's old entry out,
      // its newest in).
      %oids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %times = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %nt0 = llvm.call @view_by_time(%st, %c0, %cmax, %oids, %times, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %k76 = arith.constant 76 : i64
      %k77 = arith.constant 77 : i64
      %k78 = arith.constant 78 : i64
      %lq0 = llvm.call @store_stat(%st, %k76) : (!llvm.ptr, i64) -> i64
      %ap0 = llvm.call @store_stat(%st, %k77) : (!llvm.ptr, i64) -> i64
      %lb0 = llvm.call @store_stat(%st, %k78) : (!llvm.ptr, i64) -> i64
      %t0 = llvm.call @st_now(%st) : (!llvm.ptr) -> i64
      %wb = llvm.call @alloc(%c100) : (i64) -> !llvm.ptr
      %c5w = arith.constant 5 : i64
      scf.for %wi = %c0 to %c5w step %c1 : i64 {
        %ww = llvm.call @obj_write(%st, %f1, %wi, %wb, %c4) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      }
      llvm.call @free(%wb) : (!llvm.ptr) -> ()
      %lq1 = llvm.call @store_stat(%st, %k76) : (!llvm.ptr, i64) -> i64
      %nt = llvm.call @view_by_time(%st, %t0, %cmax, %oids, %times, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %ap1 = llvm.call @store_stat(%st, %k77) : (!llvm.ptr, i64) -> i64
      %lb1 = llvm.call @store_stat(%st, %k78) : (!llvm.ptr, i64) -> i64
      // Every batch that held f1's changes costs exactly two operations
      // (the maintenance task may fold a batch between two writes).
      %dq = arith.subi %lq1, %lq0 : i64
      %dap = arith.subi %ap1, %ap0 : i64
      %dlb = arith.subi %lb1, %lb0 : i64
      %dlb2 = arith.muli %dlb, %c2 : i64
      %lg1 = arith.cmpi eq, %dq, %c5w : i64
      %lg2 = arith.cmpi eq, %dap, %dlb2 : i64
      %lg3 = arith.cmpi sge, %dlb, %c1 : i64
      %lg12 = arith.andi %lg1, %lg2 : i1
      %lg = arith.andi %lg12, %lg3 : i1
      %k8l = arith.constant 8 : i64
      %a4l = llvm.call @t_expect(%a4, %lg, %k8l) : (i64, i1, i64) -> i64
      %in1 = func.call @among(%oids, %nt, %f1) : (!llvm.ptr, i64, i64) -> i1
      %in2 = func.call @among(%oids, %nt, %f2) : (!llvm.ptr, i64, i64) -> i1
      %dl = llvm.call @obj_delete(%st, %f1) : (!llvm.ptr, i64) -> i64
      %nt2 = llvm.call @view_by_time(%st, %c0, %cmax, %oids, %times, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %in3 = func.call @among(%oids, %nt2, %f1) : (!llvm.ptr, i64, i64) -> i1
      %in4 = func.call @among(%oids, %nt2, %f2) : (!llvm.ptr, i64, i64) -> i1
      %tr = arith.constant true
      %nin2 = arith.xori %in2, %tr : i1
      %nin3 = arith.xori %in3, %tr : i1
      %x1 = arith.andi %in1, %nin2 : i1
      %x2 = arith.andi %nin3, %in4 : i1
      %x = arith.andi %x1, %x2 : i1
      %k6 = arith.constant 6 : i64
      %a5a = llvm.call @t_expect(%a4l, %x, %k6) : (i64, i1, i64) -> i64
      // Equal times stay in scan order.
      %ties = func.call @time_ties(%st) : (!llvm.ptr) -> i1
      %k9 = arith.constant 9 : i64
      %a5 = llvm.call @t_expect(%a5a, %ties, %k9) : (i64, i1, i64) -> i64
      // Paths persist, and so does the time index (commits fold the lag
      // queue first).
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %pa = llvm.mlir.addressof @p_a : !llvm.ptr
      %rd = llvm.call @view_resolve(%st2, %pa, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %y1 = arith.cmpi eq, %rd, %d : i64
      %y2 = arith.cmpi eq, %rm, %c0 : i64
      %nt3 = llvm.call @view_by_time(%st2, %c0, %cmax, %oids, %times, %c64) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %in5 = func.call @among(%oids, %nt3, %f2) : (!llvm.ptr, i64, i64) -> i1
      %in6 = func.call @among(%oids, %nt3, %f1) : (!llvm.ptr, i64, i64) -> i1
      %nin6 = arith.xori %in6, %tr : i1
      %y56 = arith.andi %in5, %nin6 : i1
      %y12 = arith.andi %y1, %y2 : i1
      %y = arith.andi %y12, %y56 : i1
      %k7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %y, %k7) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a6, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a6) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a6 : i64
    }
    return %r : i64
  }

  // Full live scan of collection 77: (count, all ascending with id = key/3
  // + 5000).
  func.func private @pscan_ok(%st: !llvm.ptr, %buf: !llvm.ptr, %ob: !llvm.ptr) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c77 = arith.constant 77 : i64
    %c5000 = arith.constant 5000 : i64
    %cmax = arith.constant -1 : i64
    %c4096 = arith.constant 4096 : i64
    %t = arith.constant true
    %n = llvm.call @pcoll_scan(%st, %c77, %c0, %cmax, %buf, %ob, %c4096) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    %ok:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a = %t, %prev = %c0) -> (i1, i64) : i64 {
      %kp = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %op = llvm.getelementptr %ob[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %k = llvm.load %kp : !llvm.ptr -> i64
      %o = llvm.load %op : !llvm.ptr -> i64
      %q = arith.divui %k, %c3 : i64
      %w = arith.addi %q, %c5000 : i64
      %e1 = arith.cmpi eq, %o, %w : i64
      %first = arith.cmpi eq, %i, %c0 : i64
      %asc = arith.cmpi ugt, %k, %prev : i64
      %e2 = arith.ori %first, %asc : i1
      %e = arith.andi %e1, %e2 : i1
      %a2 = arith.andi %a, %e : i1
      scf.yield %a2, %k : i1, i64
    }
    return %n, %ok#0 : i64, i1
  }
  func.func @test_store_partitions() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c32 = arith.constant 32 : i64
    %c77 = arith.constant 77 : i64
    %c3000 = arith.constant 3000 : i64
    %c2400 = arith.constant 2400 : i64
    %c4096 = arith.constant 4096 : i64
    %c5000 = arith.constant 5000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %e0 = scf.for %i = %c0 to %c3000 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %k = arith.muli %i, %c3 : i64
        %o = arith.addi %i, %c5000 : i64
        %p = llvm.call @pcoll_put(%st, %c77, %k, %o) : (!llvm.ptr, i64, i64, i64) -> i64
        %e2 = arith.minsi %e, %p : i64
        scf.yield %e2 : i64
      }
      // Readers see published batches: flush is the read-your-writes
      // point.
      %fl1 = llvm.call @pcoll_flush(%st, %c77) : (!llvm.ptr, i64) -> i64
      %fl1ok = arith.cmpi sge, %fl1, %c0 : i64
      %los = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %shs = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %np = llvm.call @pcoll_parts(%st, %c77, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %on1 = scf.for %i = %c0 to %np step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %pp = llvm.getelementptr %shs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v = llvm.load %pp : !llvm.ptr -> i64
        %ax = arith.addi %a, %v : i64
        scf.yield %ax : i64
      }
      %q1e = arith.cmpi eq, %e0, %c0 : i64
      %q1 = arith.andi %q1e, %fl1ok : i1
      %q2 = arith.cmpi sge, %np, %c2 : i64
      %q3 = arith.cmpi sgt, %on1, %c0 : i64
      %q4 = arith.cmpi slt, %on1, %np : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q34 = arith.andi %q3, %q4 : i1
      %q = arith.andi %q12, %q34 : i1
      %a1 = llvm.call @t_expect(%a0, %q, %c2) : (i64, i1, i64) -> i64
      %gets = scf.for %i = %c0 to %c3000 step %c1 iter_args(%a = %t) -> (i1) : i64 {
        %k = arith.muli %i, %c3 : i64
        %o = arith.addi %i, %c5000 : i64
        %g = llvm.call @pcoll_get(%st, %c77, %k) : (!llvm.ptr, i64, i64) -> i64
        %e = arith.cmpi eq, %g, %o : i64
        %ax = arith.andi %a, %e : i1
        scf.yield %ax : i1
      }
      %a2 = llvm.call @t_expect(%a1, %gets, %c3) : (i64, i1, i64) -> i64
      %kb = llvm.call @alloc(%c32) : (i64) -> !llvm.ptr
      %b8 = arith.constant 32768 : i64
      %buf = llvm.call @alloc(%b8) : (i64) -> !llvm.ptr
      %ob = llvm.call @alloc(%b8) : (i64) -> !llvm.ptr
      llvm.call @free(%kb) : (!llvm.ptr) -> ()
      %n1, %ok1 = func.call @pscan_ok(%st, %buf, %ob) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      %s1 = arith.cmpi eq, %n1, %c3000 : i64
      %s = arith.andi %s1, %ok1 : i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %s, %c4) : (i64, i1, i64) -> i64
      %sp = llvm.call @pcoll_split(%st, %c77, %c0) : (!llvm.ptr, i64, i64) -> i64
      %np2 = llvm.call @pcoll_parts(%st, %c77, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %np1 = arith.addi %np, %c1 : i64
      %w1 = arith.cmpi eq, %sp, %c0 : i64
      %w2 = arith.cmpi uge, %np2, %np1 : i64
      %w = arith.andi %w1, %w2 : i1
      %a4 = llvm.call @t_expect(%a3, %w, %c5) : (i64, i1, i64) -> i64
      %ed = scf.for %i = %c0 to %c3000 step %c5 iter_args(%e = %c0) -> (i64) : i64 {
        %k = arith.muli %i, %c3 : i64
        %d = llvm.call @pcoll_del(%st, %c77, %k) : (!llvm.ptr, i64, i64) -> i64
        %e2 = arith.minsi %e, %d : i64
        scf.yield %e2 : i64
      }
      %fl2 = llvm.call @pcoll_flush(%st, %c77) : (!llvm.ptr, i64) -> i64
      %n2, %ok2 = func.call @pscan_ok(%st, %buf, %ob) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      %d1e = arith.cmpi eq, %ed, %c0 : i64
      %fl2ok = arith.cmpi sge, %fl2, %c0 : i64
      %d1 = arith.andi %d1e, %fl2ok : i1
      %d2 = arith.cmpi eq, %n2, %c2400 : i64
      %d12 = arith.andi %d1, %d2 : i1
      %dd = arith.andi %d12, %ok2 : i1
      %c6 = arith.constant 6 : i64
      %a5b = llvm.call @t_expect(%a4, %dd, %c6) : (i64, i1, i64) -> i64
      // Batch accounting (store_stat 69-75).
      %k69 = arith.constant 69 : i64
      %k70 = arith.constant 70 : i64
      %k71 = arith.constant 71 : i64
      %k72 = arith.constant 72 : i64
      %k74 = arith.constant 74 : i64
      %k75 = arith.constant 75 : i64
      %bc = llvm.call @store_stat(%st, %k69) : (!llvm.ptr, i64) -> i64
      %bd = llvm.call @store_stat(%st, %k70) : (!llvm.ptr, i64) -> i64
      %br = llvm.call @store_stat(%st, %k71) : (!llvm.ptr, i64) -> i64
      %ins = llvm.call @store_stat(%st, %k72) : (!llvm.ptr, i64) -> i64
      %rvs = llvm.call @store_stat(%st, %k74) : (!llvm.ptr, i64) -> i64
      %bcd = arith.addi %bc, %bd : i64
      %ball = arith.addi %bcd, %br : i64
      %b1 = arith.cmpi sge, %ball, %c2 : i64
      %b2 = arith.cmpi sge, %ins, %c3000 : i64
      %b3 = arith.cmpi sge, %rvs, %c1 : i64
      %b12 = arith.andi %b1, %b2 : i1
      %bok = arith.andi %b12, %b3 : i1
      %c8b = arith.constant 8 : i64
      %a5c = llvm.call @t_expect(%a5b, %bok, %c8b) : (i64, i1, i64) -> i64
      // Bulk load: 500 ascending keys into an empty collection.
      %c78 = arith.constant 78 : i64
      %c500 = arith.constant 500 : i64
      %lk = llvm.alloca %c500 x i64 : (i64) -> !llvm.ptr
      %lo = llvm.alloca %c500 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c500 step %c1 : i64 {
        %k = arith.muli %i, %c5 : i64
        %o = arith.addi %i, %c5000 : i64
        %kp = llvm.getelementptr %lk[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %op = llvm.getelementptr %lo[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %k, %kp : i64, !llvm.ptr
        llvm.store %o, %op : i64, !llvm.ptr
      }
      %bl0 = llvm.call @store_stat(%st, %k75) : (!llvm.ptr, i64) -> i64
      %ld = llvm.call @pcoll_load(%st, %c78, %lk, %lo, %c500) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %bl1 = llvm.call @store_stat(%st, %k75) : (!llvm.ptr, i64) -> i64
      %lgets = scf.for %i = %c0 to %c500 step %c1 iter_args(%a = %t) -> (i1) : i64 {
        %k = arith.muli %i, %c5 : i64
        %o = arith.addi %i, %c5000 : i64
        %g = llvm.call @pcoll_get(%st, %c78, %k) : (!llvm.ptr, i64, i64) -> i64
        %e = arith.cmpi eq, %g, %o : i64
        %ax = arith.andi %a, %e : i1
        scf.yield %ax : i1
      }
      %ld2 = llvm.call @pcoll_load(%st, %c78, %lk, %lo, %c500) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      // Descending keys (two swapped) are refused.
      %lk0 = llvm.getelementptr %lk[0] : (!llvm.ptr) -> !llvm.ptr, i64
      %lk1 = llvm.getelementptr %lk[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %big = arith.constant 100000 : i64
      %big1 = arith.constant 99999 : i64
      llvm.store %big, %lk0 : i64, !llvm.ptr
      llvm.store %big1, %lk1 : i64, !llvm.ptr
      %c79 = arith.constant 79 : i64
      %ld3 = llvm.call @pcoll_load(%st, %c79, %lk, %lo, %c2) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %eexist = arith.constant -17 : i64
      %einval = arith.constant -22 : i64
      %dbl = arith.subi %bl1, %bl0 : i64
      %l1 = arith.cmpi eq, %ld, %c500 : i64
      %l2 = arith.cmpi eq, %dbl, %c500 : i64
      %l3 = arith.cmpi eq, %ld2, %eexist : i64
      %l4 = arith.cmpi eq, %ld3, %einval : i64
      %l12 = arith.andi %l1, %l2 : i1
      %l34 = arith.andi %l3, %l4 : i1
      %l1234 = arith.andi %l12, %l34 : i1
      %lok = arith.andi %l1234, %lgets : i1
      %c9b = arith.constant 9 : i64
      %a5 = llvm.call @t_expect(%a5c, %lok, %c9b) : (i64, i1, i64) -> i64
      %np3 = llvm.call @pcoll_parts(%st, %c77, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %los2 = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %shs2 = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %np4 = llvm.call @pcoll_parts(%st2, %c77, %los2, %shs2, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %same = scf.for %i = %c0 to %np3 step %c1 iter_args(%a = %t) -> (i1) : i64 {
        %p1 = llvm.getelementptr %los[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p2 = llvm.getelementptr %los2[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p3 = llvm.getelementptr %shs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %p4 = llvm.getelementptr %shs2[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %v1 = llvm.load %p1 : !llvm.ptr -> i64
        %v2 = llvm.load %p2 : !llvm.ptr -> i64
        %v3 = llvm.load %p3 : !llvm.ptr -> i64
        %v4 = llvm.load %p4 : !llvm.ptr -> i64
        %e1 = arith.cmpi eq, %v1, %v2 : i64
        %e2 = arith.cmpi eq, %v3, %v4 : i64
        %e = arith.andi %e1, %e2 : i1
        %ax = arith.andi %a, %e : i1
        scf.yield %ax : i1
      }
      %n3, %ok3 = func.call @pscan_ok(%st2, %buf, %ob) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> (i64, i1)
      %y1 = arith.cmpi eq, %rm, %c0 : i64
      %y2 = arith.cmpi eq, %np4, %np3 : i64
      %y3 = arith.cmpi eq, %n3, %c2400 : i64
      %y12 = arith.andi %y1, %y2 : i1
      %y123 = arith.andi %y12, %y3 : i1
      %ys = arith.andi %y123, %same : i1
      %y = arith.andi %ys, %ok3 : i1
      %c7 = arith.constant 7 : i64
      %a6 = llvm.call @t_expect(%a5, %y, %c7) : (i64, i1, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      llvm.call @free(%ob) : (!llvm.ptr) -> ()
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a6, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a6) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a6 : i64
    }
    return %r : i64
  }

  // Descriptor flags of a's chunk 0: (inline, sealed).
  func.func private @inl_flags(%st: !llvm.ptr, %oid: i64) -> (i1, i1) {
    %c0 = arith.constant 0 : i64
    %dsz = layout.size @extent
    %d = llvm.alloca %dsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %g = func.call @chunk0_desc(%st, %oid, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
    %ki = layout.constant @EXT_INLINE
    %ks = layout.constant @EXT_SEALED
    %bi = arith.andi %cc, %ki : i64
    %bs = arith.andi %cc, %ks : i64
    %got = arith.cmpi sgt, %g, %c0 : i64
    %i0 = arith.cmpi ne, %bi, %c0 : i64
    %s0 = arith.cmpi ne, %bs, %c0 : i64
    %i = arith.andi %got, %i0 : i1
    %sx = arith.andi %got, %s0 : i1
    return %i, %sx : i1, i1
  }
  func.func @test_store_inline() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c16 = arith.constant 16 : i64
    %c20 = arith.constant 20 : i64
    %c28 = arith.constant 28 : i64
    %c30 = arith.constant 30 : i64
    %c40 = arith.constant 40 : i64
    %t = arith.constant true
    %f = arith.constant false
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %a = func.call @mk(%st, %c0, %c20, %c7) : (!llvm.ptr, i64, i64, i64) -> i64
      %i1, %s1 = func.call @inl_flags(%st, %a) : (!llvm.ptr, i64) -> (i1, i1)
      %h1 = func.call @holds(%st, %a, %c0, %c0, %c20, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %q1 = arith.andi %i1, %h1 : i1
      %a1 = llvm.call @t_expect(%a0, %q1, %c2) : (i64, i1, i64) -> i64
      %tr1 = llvm.call @obj_truncate(%st, %a, %c10) : (!llvm.ptr, i64, i64) -> i64
      %i2, %s2 = func.call @inl_flags(%st, %a) : (!llvm.ptr, i64) -> (i1, i1)
      %h2 = func.call @holds(%st, %a, %c0, %c0, %c10, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %q2a = arith.andi %i2, %h2 : i1
      %t1ok = arith.cmpi sge, %tr1, %c0 : i64
      %q2 = arith.andi %q2a, %t1ok : i1
      %a2 = llvm.call @t_expect(%a1, %q2, %c3) : (i64, i1, i64) -> i64
      %buf = llvm.call @alloc(%c30) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%buf, %c10, %c30, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %ap = llvm.call @obj_append(%st, %a, %buf, %c30) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %i3, %s3 = func.call @inl_flags(%st, %a) : (!llvm.ptr, i64) -> (i1, i1)
      %h3 = func.call @holds(%st, %a, %c0, %c0, %c40, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %ni3 = arith.xori %i3, %t : i1
      %apok = arith.cmpi sge, %ap, %c0 : i64
      %q3a = arith.andi %ni3, %h3 : i1
      %q3 = arith.andi %q3a, %apok : i1
      %c4 = arith.constant 4 : i64
      %a3 = llvm.call @t_expect(%a2, %q3, %c4) : (i64, i1, i64) -> i64
      %tr2 = llvm.call @obj_truncate(%st, %a, %c16) : (!llvm.ptr, i64, i64) -> i64
      %i4, %s4 = func.call @inl_flags(%st, %a) : (!llvm.ptr, i64) -> (i1, i1)
      %h4 = func.call @holds(%st, %a, %c0, %c0, %c16, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %q4 = arith.andi %i4, %h4 : i1
      %c5 = arith.constant 5 : i64
      %a4 = llvm.call @t_expect(%a3, %q4, %c5) : (i64, i1, i64) -> i64
      %b = llvm.call @obj_clone_to(%st, %a, %c0) : (!llvm.ptr, i64, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %i5, %s5 = func.call @inl_flags(%st2, %b) : (!llvm.ptr, i64) -> (i1, i1)
      %h5 = func.call @holds(%st2, %b, %c0, %c0, %c16, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %r5 = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %q5a = arith.andi %i5, %h5 : i1
      %q5 = arith.andi %q5a, %r5 : i1
      %c6 = arith.constant 6 : i64
      %a5 = llvm.call @t_expect(%a4, %q5, %c6) : (i64, i1, i64) -> i64
      %pw = llvm.mlir.addressof @pw_good : !llvm.ptr
      %en = llvm.call @store_crypt_enable(%st2, %pw, %c28) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %i6, %s6 = func.call @inl_flags(%st2, %b) : (!llvm.ptr, i64) -> (i1, i1)
      %h6 = func.call @holds(%st2, %b, %c0, %c0, %c16, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %h7 = func.call @holds(%st2, %a, %c0, %c0, %c16, %c7, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %r6 = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %ni6 = arith.xori %i6, %t : i1
      %enok = arith.cmpi eq, %en, %c0 : i64
      %w1 = arith.andi %ni6, %s6 : i1
      %w2 = arith.andi %h6, %h7 : i1
      %w3 = arith.andi %r6, %enok : i1
      %w12 = arith.andi %w1, %w2 : i1
      %w = arith.andi %w12, %w3 : i1
      %a6 = llvm.call @t_expect(%a5, %w, %c7) : (i64, i1, i64) -> i64
      %u = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a6, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a6) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a6 : i64
    }
    return %r : i64
  }

  // Entries of the fingerprint index on shard 0.
  func.func private @fp_entries(%st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c64 = arith.constant 64 : i64
    %cmax = arith.constant -1 : i64
    %k = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %o = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
    %kfi = layout.constant @FP_IDX
    %n = llvm.call @sidx_scan(%st, %c0, %kfi, %c0, %c0, %cmax, %k, %o, %c64) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
    return %n : i64
  }
  func.func @test_store_fpidx() -> i64 attributes {test.cases = "store,store-pmem"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c90 = arith.constant 90 : i64
    %c100000 = arith.constant 100000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c1, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %d0 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
      %x = func.call @mk(%st, %c0, %c100000, %c90) : (!llvm.ptr, i64, i64, i64) -> i64
      %y = func.call @mk(%st, %c0, %c100000, %c90) : (!llvm.ptr, i64, i64, i64) -> i64
      %d1 = llvm.call @store_stat(%st, %c4) : (!llvm.ptr, i64) -> i64
      %n1 = func.call @fp_entries(%st) : (!llvm.ptr) -> i64
      %dd1 = arith.subi %d1, %d0 : i64
      %q1 = arith.cmpi eq, %dd1, %c2 : i64
      %q2 = arith.cmpi eq, %n1, %c2 : i64
      %q = arith.andi %q1, %q2 : i1
      %a1 = llvm.call @t_expect(%a0, %q, %c2) : (i64, i1, i64) -> i64
      %dx = llvm.call @obj_delete(%st, %x) : (!llvm.ptr, i64) -> i64
      %n2 = func.call @fp_entries(%st) : (!llvm.ptr) -> i64
      %q3 = arith.cmpi eq, %n2, %c2 : i64
      %a2 = llvm.call @t_expect(%a1, %q3, %c3) : (i64, i1, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %e0 = llvm.call @store_stat(%st2, %c4) : (!llvm.ptr, i64) -> i64
      %w = func.call @mk(%st2, %c0, %c100000, %c90) : (!llvm.ptr, i64, i64, i64) -> i64
      %e1 = llvm.call @store_stat(%st2, %c4) : (!llvm.ptr, i64) -> i64
      %n3 = func.call @fp_entries(%st2) : (!llvm.ptr) -> i64
      %h = func.call @holds(%st2, %w, %c0, %c0, %c100000, %c90, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %de = arith.subi %e1, %e0 : i64
      %u1 = arith.cmpi eq, %de, %c2 : i64
      %u2 = arith.cmpi eq, %n3, %c2 : i64
      %u3 = arith.cmpi eq, %rm, %c0 : i64
      %u12 = arith.andi %u1, %u2 : i1
      %u123 = arith.andi %u12, %u3 : i1
      %u = arith.andi %u123, %h : i1
      %a3 = llvm.call @t_expect(%a2, %u, %c4) : (i64, i1, i64) -> i64
      %dy = llvm.call @obj_delete(%st2, %y) : (!llvm.ptr, i64) -> i64
      %dw = llvm.call @obj_delete(%st2, %w) : (!llvm.ptr, i64) -> i64
      %n4 = func.call @fp_entries(%st2) : (!llvm.ptr) -> i64
      %v1 = arith.cmpi eq, %n4, %c0 : i64
      %ro = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %v = arith.andi %v1, %ro : i1
      %a4 = llvm.call @t_expect(%a3, %v, %c5) : (i64, i1, i64) -> i64
      %um = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a4, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a4) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a4 : i64
    }
    return %r : i64
  }

  // B's bytes: 4096 of seed 61, then A's (seed 60) from 0.
  func.func private @cdc_b_ok(%st: !llvm.ptr, %b: i64, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c4096 = arith.constant 4096 : i64
    %s60 = arith.constant 60 : i64
    %s61 = arith.constant 61 : i64
    %buf = llvm.call @alloc(%n) : (i64) -> !llvm.ptr
    %rd = llvm.call @obj_read(%st, %b, %c0, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    %k1 = llvm.call @stt_check(%buf, %c0, %c4096, %s61, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    %rest = arith.subi %n, %c4096 : i64
    %p = llvm.getelementptr %buf[4096] : (!llvm.ptr) -> !llvm.ptr, i8
    %k2 = llvm.call @stt_check(%p, %c0, %rest, %s60, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %a = arith.cmpi eq, %rd, %n : i64
    %b1 = arith.cmpi eq, %k1, %c0 : i64
    %b2 = arith.cmpi eq, %k2, %c0 : i64
    %x = arith.andi %a, %b1 : i1
    %y = arith.andi %x, %b2 : i1
    return %y : i1
  }
  // The pieces store/cdc.mlir cuts an object of olen bytes into: per 64
  // KiB chunk, fastcdc_cut from the chunk's start, at most @CDC_PIECES.
  // out[2k] = start in the object, out[2k + 1] = length; returns the count.
  func.func private @cdc_cuts(%obj: !llvm.ptr, %olen: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %csz = arith.constant 65536 : i64
    %c65535 = arith.constant 65535 : i64
    %kmin = layout.constant @CDC_MIN
    %knorm = layout.constant @CDC_NORMAL
    %kmax = layout.constant @CDC_MAX
    %pmax = layout.constant @CDC_PIECES
    %ou = arith.addi %olen, %c65535 : i64
    %nch = arith.divui %ou, %csz : i64
    %n = scf.for %c = %c0 to %nch step %c1 iter_args(%k = %c0) -> (i64) : i64 {
      %base = arith.muli %c, %csz : i64
      %rest = arith.subi %olen, %base : i64
      %llen = arith.minui %csz, %rest : i64
      %cut:2 = scf.while (%pos = %c0, %np = %c0) : (i64, i64) -> (i64, i64) {
        %more = arith.cmpi ult, %pos, %llen : i64
        %room = arith.cmpi ult, %np, %pmax : i64
        %go = arith.andi %more, %room : i1
        scf.condition(%go) %pos, %np : i64, i64
      } do {
      ^bb0(%p2: i64, %n2: i64):
        %at = arith.addi %base, %p2 : i64
        %src = llvm.getelementptr %obj[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %left = arith.subi %llen, %p2 : i64
        %len = llvm.call @fastcdc_cut(%src, %left, %kmin, %knorm, %kmax) : (!llvm.ptr, i64, i64, i64, i64) -> i64
        %idx = arith.addi %k, %n2 : i64
        %o = arith.muli %idx, %c2 : i64
        %ps = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %at, %ps : i64, !llvm.ptr
        %pl = llvm.getelementptr %ps[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %len, %pl : i64, !llvm.ptr
        %p3 = arith.addi %p2, %len : i64
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %p3, %n3 : i64, i64
      }
      %k2 = arith.addi %k, %cut#1 : i64
      scf.yield %k2 : i64
    }
    return %n : i64
  }
  // Bytes of test_store_cdc's B (4 KiB of seed sb, then A's first 200 KiB,
  // A = 256 KiB of seed sa) in pieces whose A range is also a piece of A:
  // equal bytes cut at equal places, so the store must share them.
  func.func private @cdc_expect(%sa: i64, %sb: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4096 = arith.constant 4096 : i64
    %alen = arith.constant 262144 : i64
    %c200k = arith.constant 204800 : i64
    %blen = arith.addi %c200k, %c4096 : i64
    %pmax = layout.constant @CDC_PIECES
    %c4 = arith.constant 4 : i64
    %cap0 = arith.muli %pmax, %c4 : i64
    %cap = arith.muli %cap0, %c2 : i64
    %abuf = llvm.call @alloc(%alen) : (i64) -> !llvm.ptr
    %bbuf = llvm.call @alloc(%blen) : (i64) -> !llvm.ptr
    llvm.call @stt_fill(%abuf, %c0, %alen, %sa, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    llvm.call @stt_fill(%bbuf, %c0, %c4096, %sb, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %bp = llvm.getelementptr %bbuf[4096] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @stt_fill(%bp, %c0, %c200k, %sa, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %ap = llvm.alloca %cap x i64 : (i64) -> !llvm.ptr
    %bq = llvm.alloca %cap x i64 : (i64) -> !llvm.ptr
    %na = func.call @cdc_cuts(%abuf, %alen, %ap) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nb = func.call @cdc_cuts(%bbuf, %blen, %bq) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.call @free(%abuf) : (!llvm.ptr) -> ()
    llvm.call @free(%bbuf) : (!llvm.ptr) -> ()
    // Both piece lists ascend: one merge pass.
    %r:2 = scf.for %j = %c0 to %nb step %c1 iter_args(%i = %c0, %sum = %c0) -> (i64, i64) : i64 {
      %jo = arith.muli %j, %c2 : i64
      %pj = llvm.getelementptr %bq[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %bs = llvm.load %pj : !llvm.ptr -> i64
      %plj = llvm.getelementptr %pj[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %bl = llvm.load %plj : !llvm.ptr -> i64
      %inA = arith.cmpi uge, %bs, %c4096 : i64
      %as = arith.subi %bs, %c4096 : i64
      %i2 = scf.while (%x = %i) : (i64) -> i64 {
        %in = arith.cmpi ult, %x, %na : i64
        %lt = scf.if %in -> (i1) {
          %xo = arith.muli %x, %c2 : i64
          %px = llvm.getelementptr %ap[%xo] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %xs = llvm.load %px : !llvm.ptr -> i64
          %l = arith.cmpi ult, %xs, %as : i64
          scf.yield %l : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        %adv = arith.andi %lt, %inA : i1
        scf.condition(%adv) %x : i64
      } do {
      ^bb0(%x2: i64):
        %x3 = arith.addi %x2, %c1 : i64
        scf.yield %x3 : i64
      }
      %have = arith.cmpi ult, %i2, %na : i64
      %hit = scf.if %have -> (i1) {
        %io = arith.muli %i2, %c2 : i64
        %pi = llvm.getelementptr %ap[%io] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %xs = llvm.load %pi : !llvm.ptr -> i64
        %pli = llvm.getelementptr %pi[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %xl = llvm.load %pli : !llvm.ptr -> i64
        %e1 = arith.cmpi eq, %xs, %as : i64
        %e2 = arith.cmpi eq, %xl, %bl : i64
        %e = arith.andi %e1, %e2 : i1
        scf.yield %e : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %ok = arith.andi %hit, %inA : i1
      %add = arith.select %ok, %bl, %c0 : i64
      %s2 = arith.addi %sum, %add : i64
      scf.yield %i2, %s2 : i64, i64
    }
    return %r#1 : i64
  }
  func.func @test_store_cdc() -> i64 attributes {test.cases = "store,store-pmem", test.timeout_ms = 180000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c255 = arith.constant 255 : i64
    %c4096 = arith.constant 4096 : i64
    %s60 = arith.constant 60 : i64
    %s61 = arith.constant 61 : i64
    %c256k = arith.constant 262144 : i64
    %c200k = arith.constant 204800 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %fr = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %fr, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %a = func.call @mk(%st, %c0, %c256k, %s60) : (!llvm.ptr, i64, i64, i64) -> i64
      %bn = arith.addi %c200k, %c4096 : i64
      %buf = llvm.call @alloc(%bn) : (i64) -> !llvm.ptr
      llvm.call @stt_fill(%buf, %c0, %c4096, %s61, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %bp = llvm.getelementptr %buf[4096] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.call @stt_fill(%bp, %c0, %c200k, %s60, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %b = llvm.call @obj_create(%st, %c0, %buf, %bn) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %ma = llvm.call @obj_cdc_mark(%st, %a) : (!llvm.ptr, i64) -> i64
      %sa = llvm.call @store_cdc_dedup(%st, %a) : (!llvm.ptr, i64) -> i64
      %esz = layout.size @extent
      %d = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
      %g = func.call @chunk0_desc(%st, %a, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %cc = layout.load %d, @extent::@codec : !llvm.ptr -> i64
      %cid = arith.andi %cc, %c255 : i64
      %q1 = arith.cmpi eq, %cid, %c4 : i64
      %q2 = arith.cmpi sge, %sa, %c0 : i64
      %q3 = arith.cmpi eq, %ma, %c0 : i64
      %q12 = arith.andi %q1, %q2 : i1
      %q = arith.andi %q12, %q3 : i1
      %a1 = llvm.call @t_expect(%a0, %q, %c2) : (i64, i1, i64) -> i64
      %sb = llvm.call @store_cdc_dedup(%st, %b) : (!llvm.ptr, i64) -> i64
      %ha = func.call @holds(%st, %a, %c0, %c0, %c256k, %s60, %c0) : (!llvm.ptr, i64, i64, i64, i64, i64, i64) -> i1
      %hb = func.call @cdc_b_ok(%st, %b, %bn) : (!llvm.ptr, i64, i64) -> i1
      %rf = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
      %want = func.call @cdc_expect(%s60, %s61) : (i64, i64) -> i64
      %kmax = layout.constant @CDC_MAX
      %w1a = arith.cmpi uge, %sb, %want : i64
      %w1b = arith.cmpi uge, %want, %kmax : i64
      %w1 = arith.andi %w1a, %w1b : i1
      %w2 = arith.andi %ha, %hb : i1
      %a2a = llvm.call @t_expect(%a1, %w1, %c3) : (i64, i1, i64) -> i64
      %c7 = arith.constant 7 : i64
      %a2b = llvm.call @t_expect(%a2a, %w2, %c7) : (i64, i1, i64) -> i64
      %c8 = arith.constant 8 : i64
      %a2 = llvm.call @t_expect(%a2b, %rf, %c8) : (i64, i1, i64) -> i64
      %da = llvm.call @obj_delete(%st, %a) : (!llvm.ptr, i64) -> i64
      %hb2 = func.call @cdc_b_ok(%st, %b, %bn) : (!llvm.ptr, i64, i64) -> i1
      %rf2 = func.call @refs_ok(%st) : (!llvm.ptr) -> i1
      %v = arith.andi %hb2, %rf2 : i1
      %a3 = llvm.call @t_expect(%a2, %v, %c4) : (i64, i1, i64) -> i64
      %rm = llvm.call @stt_remount(%st, %t, %out) : (!llvm.ptr, i1, !llvm.ptr) -> i64
      %st2 = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %hb3 = func.call @cdc_b_ok(%st2, %b, %bn) : (!llvm.ptr, i64, i64) -> i1
      %rf3 = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %rmok = arith.cmpi eq, %rm, %c0 : i64
      %u1 = arith.andi %hb3, %rf3 : i1
      %u = arith.andi %u1, %rmok : i1
      %a4 = llvm.call @t_expect(%a3, %u, %c5) : (i64, i1, i64) -> i64
      %cl = llvm.call @obj_clone_to(%st2, %b, %c1) : (!llvm.ptr, i64, i64) -> i64
      %clok = arith.cmpi sgt, %cl, %c0 : i64
      %hc = scf.if %clok -> (i1) {
        %x = func.call @cdc_b_ok(%st2, %cl, %bn) : (!llvm.ptr, i64, i64) -> i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %rf4 = func.call @refs_ok(%st2) : (!llvm.ptr) -> i1
      %y = arith.andi %hc, %rf4 : i1
      %a5 = llvm.call @t_expect(%a4, %y, %c6) : (i64, i1, i64) -> i64
      %um = llvm.call @store_unmount(%st2, %t) : (!llvm.ptr, i1) -> i64
      %bad = arith.cmpi ne, %a5, %c0 : i64
      scf.if %bad {
        %mf = llvm.mlir.addressof @m_fail : !llvm.ptr
        llvm.call @stt_say(%mf, %a5) : (!llvm.ptr, i64) -> ()
        %ms = llvm.mlir.addressof @m_cdcs : !llvm.ptr
        llvm.call @stt_say(%ms, %sb) : (!llvm.ptr, i64) -> ()
        %mw = llvm.mlir.addressof @m_cdcw : !llvm.ptr
        llvm.call @stt_say(%mw, %want) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %a5 : i64
    }
    return %r : i64
  }

  // Committer: arg = {store, object on shard 0}; appends 256 bytes and
  // commits shard 0 until @ovl_stop.
  func.func private @ovl_committer(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c256 = arith.constant 256 : i64
    %st = llvm.load %a : !llvm.ptr -> !llvm.ptr
    %op = llvm.getelementptr %a[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %oid = llvm.load %op : !llvm.ptr -> i64
    %buf = llvm.alloca %c256 x i8 : (i64) -> !llvm.ptr
    %g = llvm.mlir.addressof @ovl_stop : !llvm.ptr
    scf.while : () -> () {
      %v = llvm.load %g atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %run = arith.cmpi eq, %v, %c0 : i64
      scf.condition(%run)
    } do {
      %x = llvm.call @obj_append(%st, %oid, %buf, %c256) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %y = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
      scf.yield
    }
    return %c0 : i64
  }

  func.func @test_store_overload_split() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %c80 = arith.constant 80 : i64
    %c100 = arith.constant 100 : i64
    %c200 = arith.constant 200 : i64
    %c7000 = arith.constant 7000 : i64
    %ms150 = arith.constant 150000000 : i64
    %t = arith.constant true
    %sd = llvm.mlir.addressof @s_disk : !llvm.ptr
    %dev = llvm.call @stt_disk(%sd) : (!llvm.ptr) -> !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %none = llvm.icmp "eq" %dev, %z : !llvm.ptr
    %r = scf.if %none -> (i64) {
      %why = llvm.mlir.addressof @m_none : !llvm.ptr
      %skipped = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
      scf.yield %skipped : i64
    } else {
      %out = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %f = llvm.call @stt_fresh(%dev, %c2, %c0, %c0, %out) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> i64
      %a0 = llvm.call @t_expect_eq(%c0, %f, %c0, %c1) : (i64, i64, i64, i64) -> i64
      %st = llvm.load %out : !llvm.ptr -> !llvm.ptr
      %los = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      %shs = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
      // Collection 80 starts on shard 80 mod 2 = 0.
      %e0 = scf.for %i = %c0 to %c100 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %o = arith.addi %i, %c7000 : i64
        %p = llvm.call @pcoll_put(%st, %c80, %i, %o) : (!llvm.ptr, i64, i64, i64) -> i64
        %e2 = arith.minsi %e, %p : i64
        scf.yield %e2 : i64
      }
      %np0 = llvm.call @pcoll_parts(%st, %c80, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %q1a = arith.cmpi eq, %e0, %c0 : i64
      %q1b = arith.cmpi eq, %np0, %c1 : i64
      %q1 = arith.andi %q1a, %q1b : i1
      %a1 = llvm.call @t_expect(%a0, %q1, %c2) : (i64, i1, i64) -> i64
      // Eight committers on shard 0, each with its own object.
      %g = llvm.mlir.addressof @ovl_stop : !llvm.ptr
      llvm.store %c0, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      %args = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
      %ts = llvm.alloca %c8 x !llvm.ptr : (i64) -> !llvm.ptr
      %b0 = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %oid = llvm.call @obj_create(%st, %c0, %b0, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %k = arith.muli %i, %c2 : i64
        %ap = llvm.getelementptr %args[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %st, %ap : !llvm.ptr, !llvm.ptr
        %ap1 = llvm.getelementptr %ap[1] : (!llvm.ptr) -> !llvm.ptr, i64
        llvm.store %oid, %ap1 : i64, !llvm.ptr
        %tk = work.spawn @ovl_committer(%ap) io
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        llvm.store %tk, %tp : !llvm.ptr, !llvm.ptr
      }
      %sl = llvm.call @sleep_ns(%ms150) : (i64) -> i1
      %sh0 = layout.load %st, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
      %fc = llvm.call @st_fc(%sh0) : (!llvm.ptr) -> !llvm.ptr
      %ovl = llvm.call @fc_stat(%fc, %c4) : (!llvm.ptr, i64) -> i64
      %e1 = scf.for %i = %c100 to %c200 step %c1 iter_args(%e = %c0) -> (i64) : i64 {
        %o = arith.addi %i, %c7000 : i64
        %p = llvm.call @pcoll_put(%st, %c80, %i, %o) : (!llvm.ptr, i64, i64, i64) -> i64
        %e2 = arith.minsi %e, %p : i64
        scf.yield %e2 : i64
      }
      llvm.store %c1, %g atomic release {alignment = 8 : i64} : i64, !llvm.ptr
      scf.for %i = %c0 to %c8 step %c1 : i64 {
        %tp = llvm.getelementptr %ts[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %tk = llvm.load %tp : !llvm.ptr -> !llvm.ptr
        %x = work.join %tk
      }
      %ok2 = arith.cmpi eq, %ovl, %c1 : i64
      %a2 = llvm.call @t_expect(%a1, %ok2, %c3) : (i64, i1, i64) -> i64
      %np1 = llvm.call @pcoll_parts(%st, %c80, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      %q3a = arith.cmpi eq, %e1, %c0 : i64
      %q3b = arith.cmpi sge, %np1, %c2 : i64
      %q3 = arith.andi %q3a, %q3b : i1
      %a3 = llvm.call @t_expect(%a2, %q3, %c4) : (i64, i1, i64) -> i64
      // Batched puts are published by their batch; pcoll_flush is the
      // read-your-writes point.
      %fl = llvm.call @pcoll_flush(%st, %c80) : (!llvm.ptr, i64) -> i64
      %flok = arith.cmpi sge, %fl, %c0 : i64
      %gets0 = scf.for %i = %c0 to %c200 step %c1 iter_args(%a = %t) -> (i1) : i64 {
        %o = arith.addi %i, %c7000 : i64
        %gv = llvm.call @pcoll_get(%st, %c80, %i) : (!llvm.ptr, i64, i64) -> i64
        %eq = arith.cmpi eq, %gv, %o : i64
        %ax = arith.andi %a, %eq : i1
        scf.yield %ax : i1
      }
      %gets = arith.andi %gets0, %flok : i1
      %a4 = llvm.call @t_expect(%a3, %gets, %c5) : (i64, i1, i64) -> i64
      scf.yield %a4 : i64
    }
    return %r : i64
  }
}
