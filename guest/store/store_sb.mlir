// Object store volume: superblocks and checkpoints, volume construction
// and format, mount and recovery, and the maintenance task
// (store/store_sb.mlir).
//
// ---- On-disk layout (4 KiB blocks, byte addresses) -----------------------
// Blocks 0 and 1 are the two superblock slots; generation g lives in slot
// g & 1, so a torn superblock write never destroys the previous one.  From
// byte 8192 on the disk is a sequence of 4 MiB log-structured segments
// (segment i starts at 8192 + i * 4 MiB).  Every segment belongs to one
// shard while it holds data; data extents are appended at byte granularity,
// metadata (B+tree nodes, commit records, checkpoints) in whole 4 KiB
// blocks.  After a commit the append point is rounded up to a block, so a
// committed block is never rewritten.
//
// Superblock (@superblock, guest/layout/store.mlir; CRC32C over the block
// with the csum field zero):
//   0 magic "R0STORE1"  8 version (@STORE_VERSION)  16 generation
//   24 root_ptr (address of the checkpoint block)  32 root_csum (its
//   CRC32C)  40 shard_count  48 block_count  56 csum  64 flags (bit 0:
//   metadata on virtio-pmem, bit 1: FUA mode, store_set_fua, bit 2:
//   encrypted extents, store/crypt.mlir, bit 3: two copies of every
//   extent, store/scrub.mlir)  72 pmem window offset  80 pmem window
//   length  88 volume uuid  96 last store time (ns)  104 Argon2id memory
//   (KiB, i32)  108 passes  112 lanes  116 version  120 KDF salt (16)
//   136 wrapped volume key (nonce || sealed key || tag, 60 of 64 bytes)
// With virtio-pmem (spec §15.5) the disk superblock is a format label
// (generation 0, flags bit 0) naming the pmem window; the live superblock
// slots are the window's first two 4 KiB slots, and every metadata block
// (nodes, records, checkpoints) is a 4 KiB slot of the window, written back
// with CLWB (pmem_writeback) and made durable by the device FLUSH, which one
// SFENCE precedes (pmem_flush), instead of block writes and flushes.
// Metadata addresses then carry bit 62.
//
// Checkpoint block: 0 magic "R0CKPT01" 8 generation 16 uuid 24 shard_count
// 32 crc (CRC32C, field zero) 64 + 384 s: state of shard s.
// Shard state (@shard_state, 384 B): 0 tree roots by @TREE_* (object,
// extent, collection, secondary index, name) 40 next object seq 48 next
// extent id 56 next commit record address 64 next commit record seq
// 72 snapshot epoch (store/snapshot.mlir) 80 zero 88 objects 96 last commit
// time 104..383 zero.
//
// Recovery (spec §13.3): the checkpoint's shard states, then each shard's
// commit chain from them, two passes in parallel over the shards (the
// decisions of cross-shard transactions first, then the records whose
// effects are committed: a PREPARED record only with its decision).  An
// undecided PREPARED record ends its chain and is overwritten with zeros
// (one FLUSH for all shards) before anything reuses its slot, so a later
// transaction that reuses its txn id cannot apply it.
//
module {
  llvm.func @st_cdc_maint(!llvm.ptr)
  llvm.func @ext_inline(!llvm.ptr) -> i1
  llvm.mlir.global external @st_default_store() : !llvm.ptr
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @monotonic_ns() -> i64
  llvm.func @rng_u64() -> i64
  llvm.func @hm_create(i64) -> !llvm.ptr
  llvm.func @hm_destroy(!llvm.ptr)
  llvm.func @hm_get(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @hm_put(!llvm.ptr, i64, i64) -> i64
  llvm.func @blk_capacity(!llvm.ptr) -> i64
  llvm.func @blk_set_write_cache(!llvm.ptr, i64) -> i64
  llvm.func @st_crypt_drop(!llvm.ptr)
  llvm.func @st_dict_maint(!llvm.ptr)
  llvm.func @st_dict_free(!llvm.ptr)
  llvm.func @st_maint_init(!llvm.ptr)
  llvm.func @st_maint_free(!llvm.ptr)
  llvm.func @st_dict_sketch_free(!llvm.ptr)
  llvm.func @st_maint_enter(!llvm.ptr) -> !llvm.ptr
  llvm.func @st_maint_exit(!llvm.ptr, !llvm.ptr)
  llvm.func @st_parts_free(!llvm.ptr)
  llvm.func @st_parts_tick(!llvm.ptr)
  llvm.func @st_parts_flush(!llvm.ptr) -> i64
  llvm.func @blk_req_init(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr)
  llvm.func @blk_sync(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @sg_set(!llvm.ptr, i64, !llvm.ptr, i64)
  llvm.func @pmem_size() -> i64
  llvm.func @pmem_get(i64, i64) -> !llvm.ptr
  llvm.func @pmem_put()
  llvm.func @fc_init(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64)
  llvm.func @fc_lock(!llvm.ptr)
  llvm.func @fc_unlock(!llvm.ptr)
  llvm.func @st_heads_free(!llvm.ptr)
  llvm.func @bpt_init(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @bpt_scan(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bpt_load(!llvm.ptr, i64) -> i64
  llvm.func @bpt_clear(!llvm.ptr)
  llvm.func @bpt_nodes(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_fpf_load(!llvm.ptr) -> i64
  llvm.func @bloom_free(!llvm.ptr)
  llvm.func @cache_drop_prefix(i64, i64) -> i64
  llvm.func @cache_init(i64) -> i64
  llvm.func @cleaner_pass(!llvm.ptr) -> i64
  llvm.func @store_reclaim(!llvm.ptr) -> i64
  llvm.func @st_reclaim_pending(!llvm.ptr) -> i1
  llvm.func @st_parts_pending(!llvm.ptr) -> i1
  llvm.func @st_lag_pending(!llvm.ptr) -> i1
  llvm.func @st_dict_pending(!llvm.ptr) -> i1
  llvm.func @st_cdc_pending(!llvm.ptr) -> i1
  llvm.func @st_gc_pending(!llvm.ptr) -> i1
  llvm.func @pressure_level() -> i64
  llvm.func @cache_reset_capacity() -> i64
  llvm.func @st_ctl_tick(!llvm.ptr)
  llvm.func @st_hints_free(!llvm.ptr)
  llvm.func @st_segacct_init(!llvm.ptr) -> i64
  llvm.func @st_segacct_rebuild(!llvm.ptr)
  llvm.func @st_segacct_free(!llvm.ptr)
  llvm.func @st_resid_init(!llvm.ptr) -> i64
  llvm.func @st_names_preload(!llvm.ptr, i64) -> i64
  llvm.func @st_resid_free(!llvm.ptr)
  llvm.func @st_gc_maint(!llvm.ptr)
  llvm.func @st_tcol_free(!llvm.ptr)
  llvm.func @st_attr_free(!llvm.ptr)
  llvm.func @st_segalloc_init(!llvm.ptr) -> i64
  llvm.func @st_segalloc_rebuild(!llvm.ptr)
  llvm.func @st_segalloc_free(!llvm.ptr)
  llvm.func @st_segalloc_stat(!llvm.ptr, i64) -> i64
  llvm.func @st_lag_free(!llvm.ptr)
  llvm.func @st_lag_drain(!llvm.ptr)
  llvm.func @st_mres_init(!llvm.ptr) -> i64
  llvm.func @st_mres_free_all(!llvm.ptr)
  llvm.func @resctl_level() -> i64
  llvm.func @snap_sweep_all(!llvm.ptr)
  llvm.func @snap_sweep_free(!llvm.ptr)
  func.func private @st_crc(!llvm.ptr, i64) -> i64
  func.func private @st_blk_crc(!llvm.ptr, !llvm.ptr) -> i64
  func.func private @st_pv_push(!llvm.ptr, i64, i64) -> i64
  func.func private @st_pv_take(!llvm.ptr) -> (!llvm.ptr, i64)
  func.func private @st_pv_at(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @st_free_opt(!llvm.ptr)
  func.func private @st_lock(!llvm.ptr)
  func.func private @st_unlock(!llvm.ptr)
  func.func private @st_failed(!llvm.ptr) -> i64
  func.func private @st_set_failed(!llvm.ptr, i64)
  func.func private @st_now(!llvm.ptr) -> i64
  func.func private @st_dev_io(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
  func.func private @st_is_pmem(!llvm.ptr) -> i1
  func.func private @st_pm_addr(i64) -> i1
  func.func private @st_pm_write(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @st_durable(!llvm.ptr) -> i64
  func.func private @st_seg_ent(!llvm.ptr, i64) -> !llvm.ptr
  func.func private @st_seg_base(i64) -> i64
  func.func private @st_seg_of(i64) -> i64
  func.func private @st_acct_add(!llvm.ptr, i64, i64, i64)
  func.func private @st_sum_extent(!llvm.ptr, i64, i64) -> i64
  func.func private @st_sum_node(!llvm.ptr, i64, i64) -> i64
  func.func private @st_meta_alloc(!llvm.ptr) -> i64
  func.func private @st_rec_slot(!llvm.ptr) -> i64
  func.func private @st_meta_put(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @st_meta_read(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @st_apply_frees(!llvm.ptr, !llvm.ptr, i64)
  func.func private @st_make_ops() -> !llvm.ptr
  func.func private @st_take_ranges(!llvm.ptr) -> (!llvm.ptr, i64)
  func.func private @st_write_ranges(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  func.func private @st_seal_written(!llvm.ptr)
  func.func private @st_fc(!llvm.ptr) -> !llvm.ptr
  func.func private @st_commit_batch(!llvm.ptr, !llvm.ptr)
  func.func private @st_commit_all(!llvm.ptr) -> i64

  llvm.mlir.global internal @mount_ctr(0 : i64) {alignment = 8 : i64} : i64

  // ---- superblocks and checkpoints -----------------------------------------
  func.func private @sb_fill(%s: !llvm.ptr, %img: !llvm.ptr, %gen: i64, %root: i64, %rcsum: i64, %flags: i64) {
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %magic = arith.constant 3550334381922136146 : i64
    %m = llvm.call @memset(%img, %z8, %c4096) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %magic, %img, @superblock::@magic : i64, !llvm.ptr
    %ver = layout.constant @STORE_VERSION
    layout.store %ver, %img, @superblock::@version : i64, !llvm.ptr
    layout.store %gen, %img, @superblock::@generation : i64, !llvm.ptr
    layout.store %root, %img, @superblock::@root : i64, !llvm.ptr
    layout.store %rcsum, %img, @superblock::@root_csum : i64, !llvm.ptr
    %ns = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    layout.store %ns, %img, @superblock::@nshards : i64, !llvm.ptr
    %nb = layout.load %s, @store::@blocks : !llvm.ptr -> i64
    layout.store %nb, %img, @superblock::@blocks : i64, !llvm.ptr
    layout.store %flags, %img, @superblock::@flags : i64, !llvm.ptr
    %po = layout.load %s, @store::@pmem_off : !llvm.ptr -> i64
    layout.store %po, %img, @superblock::@pmem_off : i64, !llvm.ptr
    %pl = layout.load %s, @store::@pmem_len : !llvm.ptr -> i64
    layout.store %pl, %img, @superblock::@pmem_len : i64, !llvm.ptr
    %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    layout.store %uuid, %img, @superblock::@uuid : i64, !llvm.ptr
    %now = func.call @st_now(%s) : (!llvm.ptr) -> i64
    layout.store %now, %img, @superblock::@time : i64, !llvm.ptr
    // The wrapped volume key (store/crypt.mlir); zero without encryption.
    // Argon2id parameters (four i32) then the salt (16 B).
    %kpa = layout.addr %s, @store::@kdf_m : !llvm.ptr
    %kpb = layout.addr %img, @superblock::@kdf_m : !llvm.ptr
    %c16k = arith.constant 16 : i64
    %mk0 = llvm.call @memcpy(%kpb, %kpa, %c16k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %ksa = layout.addr %s, @store::@kdf_salt : !llvm.ptr
    %ksb = layout.addr %img, @superblock::@kdf_salt : !llvm.ptr
    %mk1 = llvm.call @memcpy(%ksb, %ksa, %c16k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %kwa = layout.addr %s, @store::@key_wrap : !llvm.ptr
    %kwb = layout.addr %img, @superblock::@key_wrap : !llvm.ptr
    %c64k = arith.constant 64 : i64
    %mk2 = llvm.call @memcpy(%kwb, %kwa, %c64k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %cf65 = layout.addr %img, @superblock::@csum : !llvm.ptr
    %c = func.call @st_blk_crc(%img, %cf65) : (!llvm.ptr, !llvm.ptr) -> i64
    layout.store %c, %img, @superblock::@csum : i64, !llvm.ptr
    return
  }
  // Copies the 4 KiB pmem slot at window offset off into dst under a
  // pmem reference; false (dst untouched) without a device.
  func.func private @pm_read(%dst: !llvm.ptr, %off: i64) -> i1 {
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %p = llvm.call @pmem_get(%off, %c4096) : (i64, i64) -> !llvm.ptr
    %got = llvm.icmp "ne" %p, %null : !llvm.ptr
    scf.if %got {
      %m = llvm.call @memcpy(%dst, %p, %c4096) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      llvm.call @pmem_put() : () -> ()
    }
    return %got : i1
  }
  func.func private @sb_valid(%img: !llvm.ptr) -> i1 {
    %magic = arith.constant 3550334381922136146 : i64
    %m = layout.load %img, @superblock::@magic : !llvm.ptr -> i64
    %v = layout.load %img, @superblock::@version : !llvm.ptr -> i64
    %okm = arith.cmpi eq, %m, %magic : i64
    %ver = layout.constant @STORE_VERSION
    %okv = arith.cmpi eq, %v, %ver : i64
    %ok = arith.andi %okm, %okv : i1
    %r = scf.if %ok -> (i1) {
      %c = layout.load %img, @superblock::@csum : !llvm.ptr -> i64
      %cf66 = layout.addr %img, @superblock::@csum : !llvm.ptr
      %want = func.call @st_blk_crc(%img, %cf66) : (!llvm.ptr, !llvm.ptr) -> i64
      %eq = arith.cmpi eq, %c, %want : i64
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Writes superblock generation gen into slot gen & 1 (pmem window slots
  // when metadata lives there, else disk blocks 0/1).
  func.func private @sb_write(%s: !llvm.ptr, %gen: i64, %img: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %slot = arith.andi %gen, %c1 : i64
    %pm = func.call @st_is_pmem(%s) : (!llvm.ptr) -> i1
    %r = scf.if %pm -> (i64) {
      %w = func.call @st_pm_write(%s, %slot, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      %a = arith.shli %slot, %c12 : i64
      %w = func.call @st_dev_io(%s, %c1, %a, %img, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %w : i64
    }
    return %r : i64
  }
  // Checkpoint: with every commit queue held, write the durable shard states
  // into a checkpoint block, then superblock generation + 1, then free the
  // superseded chain blocks and checkpoint.
  func.func @store_checkpoint(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %enomem = arith.constant -12 : i64
    %magic = arith.constant 3544425610577391698 : i64
    %failed = func.call @st_failed(%s) : (!llvm.ptr) -> i64
    %isf = arith.cmpi ne, %failed, %c0 : i64
    %res = scf.if %isf -> (i64) {
      scf.yield %failed : i64
    } else {
      %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
        %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @fc_lock(%fc) : (!llvm.ptr) -> ()
      }
      %img = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      %sb = llvm.call @alloc_zeroed(%c4096) : (i64) -> !llvm.ptr
      // The old checkpoint block's free-list entry (st_apply_frees takes it).
      %psz = layout.size @pair
      %fa = llvm.call @alloc(%psz) : (i64) -> !llvm.ptr
      %null81 = llvm.mlir.zero : !llvm.ptr
      %b1 = llvm.icmp "eq" %img, %null81 : !llvm.ptr
      %b2 = llvm.icmp "eq" %sb, %null81 : !llvm.ptr
      %b3 = llvm.icmp "eq" %fa, %null81 : !llvm.ptr
      %nomem0 = arith.ori %b1, %b2 : i1
      %nomem = arith.ori %nomem0, %b3 : i1
      %r = scf.if %nomem -> (i64) {
        func.call @st_free_opt(%fa) : (!llvm.ptr) -> ()
        scf.yield %enomem : i64
      } else {
        %gen = layout.load %s, @store::@generation : !llvm.ptr -> i64
        %gen1 = arith.addi %gen, %c1 : i64
        layout.store %magic, %img, @checkpoint::@magic : i64, !llvm.ptr
        layout.store %gen1, %img, @checkpoint::@generation : i64, !llvm.ptr
        %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
        layout.store %uuid, %img, @checkpoint::@uuid : i64, !llvm.ptr
        layout.store %n, %img, @checkpoint::@nshards : i64, !llvm.ptr
        scf.for %i = %c0 to %n step %c1 : i64 {
          %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
          %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
          %dst = layout.addr %img, @checkpoint::@states[%i] : !llvm.ptr
          %m = llvm.call @memcpy(%dst, %ds, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        }
        %cf67 = layout.addr %img, @checkpoint::@crc : !llvm.ptr
        %cc = func.call @st_blk_crc(%img, %cf67) : (!llvm.ptr, !llvm.ptr) -> i64
        layout.store %cc, %img, @checkpoint::@crc : i64, !llvm.ptr
        %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
        func.call @st_lock(%sh0) : (!llvm.ptr) -> ()
        %a = func.call @st_meta_alloc(%sh0) : (!llvm.ptr) -> i64
        %aok = arith.cmpi sgt, %a, %c0 : i64
        %pr = scf.if %aok -> (i64) {
          %p = func.call @st_meta_put(%s, %a, %img) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %p : i64
        } else {
          scf.yield %a : i64
        }
        %rg:2 = func.call @st_take_ranges(%sh0) : (!llvm.ptr) -> (!llvm.ptr, i64)
        func.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
        %rgok = arith.cmpi sge, %rg#1, %c0 : i64
        %w = scf.if %rgok -> (i64) {
          %w1 = func.call @st_write_ranges(%s, %rg#0, %rg#1, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
          scf.yield %w1 : i64
        } else {
          scf.yield %rg#1 : i64
        }
        %pok = arith.cmpi eq, %pr, %c0 : i64
        %first = arith.select %pok, %w, %pr : i64
        %f1 = arith.cmpi eq, %first, %c0 : i64
        %d1 = scf.if %f1 -> (i64) {
          %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
          scf.yield %d : i64
        } else {
          scf.yield %first : i64
        }
        %f2 = arith.cmpi eq, %d1, %c0 : i64
        %d2 = scf.if %f2 -> (i64) {
          %rc = func.call @st_crc(%img, %c4096) : (!llvm.ptr, i64) -> i64
          %flags = layout.load %s, @store::@flags : !llvm.ptr -> i64
          func.call @sb_fill(%s, %sb, %gen1, %a, %rc, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
          %sw = func.call @sb_write(%s, %gen1, %sb) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %swok = arith.cmpi eq, %sw, %c0 : i64
          %d3 = scf.if %swok -> (i64) {
            %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
            scf.yield %d : i64
          } else {
            scf.yield %sw : i64
          }
          scf.yield %d3 : i64
        } else {
          scf.yield %d1 : i64
        }
        %ok = arith.cmpi eq, %d2, %c0 : i64
        scf.if %ok {
          layout.store %gen1, %s, @store::@generation : i64, !llvm.ptr
          %old = layout.load %s, @store::@ckpt_addr : !llvm.ptr -> i64
          layout.store %a, %s, @store::@ckpt_addr : i64, !llvm.ptr
          scf.for %i = %c0 to %n step %c1 : i64 {
            %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
            func.call @st_lock(%sh) : (!llvm.ptr) -> ()
            %pv58 = layout.addr %sh, @shard::@chain : !llvm.ptr
            %cb:2 = func.call @st_pv_take(%pv58) : (!llvm.ptr) -> (!llvm.ptr, i64)
            func.call @st_unlock(%sh) : (!llvm.ptr) -> ()
            func.call @st_apply_frees(%s, %cb#0, %cb#1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          }
          %hadold = arith.cmpi ne, %old, %c0 : i64
          scf.if %hadold {
            layout.store %old, %fa, @pair::@a : i64, !llvm.ptr
            layout.store %c4096, %fa, @pair::@b : i64, !llvm.ptr
            func.call @st_apply_frees(%s, %fa, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
          } else {
            llvm.call @free(%fa) : (!llvm.ptr) -> ()
          }
          layout.store %c0, %s, @store::@since_ckpt atomic release : i64, !llvm.ptr
          %la12 = layout.addr %s, @store::@checkpoints : !llvm.ptr
          %x = llvm.atomicrmw add %la12, %c1 seq_cst : !llvm.ptr, i64
          func.call @st_seal_written(%sh0) : (!llvm.ptr) -> ()
        } else {
          llvm.call @free(%fa) : (!llvm.ptr) -> ()
          func.call @st_set_failed(%s, %d2) : (!llvm.ptr, i64) -> ()
        }
        scf.yield %d2 : i64
      }
      func.call @st_free_opt(%img) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%sb) : (!llvm.ptr) -> ()
      %nm1 = arith.subi %n, %c1 : i64
      scf.for %i = %c0 to %n step %c1 : i64 {
        %j = arith.subi %nm1, %i : i64
        %sh = layout.load %s, @store::@shards[%j] : !llvm.ptr -> !llvm.ptr
        %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
        llvm.call @fc_unlock(%fc) : (!llvm.ptr) -> ()
      }
      scf.yield %r : i64
    }
    return %res : i64
  }
  func.func @store_sync(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    // Pending partitioned-collection edits are published first (one
    // transaction per collection, store/partition.mlir), so the sync
    // covers every update accepted before it.
    %pf = llvm.call @st_parts_flush(%s) : (!llvm.ptr) -> i64
    %pbad = arith.cmpi slt, %pf, %c0 : i64
    %e0 = arith.select %pbad, %pf, %c0 : i64
    // Every shard in one group commit (two FLUSHes in all, store/
    // store_log.mlir st_commit_all).
    %pok = arith.cmpi eq, %e0, %c0 : i64
    %r = scf.if %pok -> (i64) {
      %c = func.call @st_commit_all(%s) : (!llvm.ptr) -> i64
      scf.yield %c : i64
    } else {
      scf.yield %e0 : i64
    }
    %ok2 = arith.cmpi eq, %r, %c0 : i64
    %r2 = scf.if %ok2 -> (i64) {
      %k = func.call @store_checkpoint(%s) : (!llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %r : i64
    }
    return %r2 : i64
  }

  // ---- volume construction ---------------------------------------------------
  func.func private @st_create(%dev: !llvm.ptr, %uuid: i64, %nsh: i64, %nblk: i64, %nseg: i64, %flags: i64, %pmoff: i64, %pmlen: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c6m = arith.constant 6 : i64
    %stsz = layout.size @store
    %c512 = arith.constant 512 : i64
    %shsz = layout.size @shard
    %c4095 = arith.constant 4095 : i64
    %cm1 = arith.constant -1 : i64
    %hour = arith.constant 3600000000000 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %ci = llvm.call @cache_init(%c512) : (i64) -> i64
    %s = llvm.call @alloc_zeroed(%stsz) : (i64) -> !llvm.ptr
    %segsz = layout.size @seg
    %segbytes = arith.muli %nseg, %segsz : i64
    %tab = llvm.call @alloc_zeroed(%segbytes) : (i64) -> !llvm.ptr
    %ops = func.call @st_make_ops() : () -> !llvm.ptr
    %slots = arith.shrui %pmlen, %c12 : i64
    // One bit per slot, whole words (store/store_log.mlir pm_alloc).
    %c63m = arith.constant 63 : i64
    %c3m = arith.constant 3 : i64
    %sl63 = arith.addi %slots, %c63m : i64
    %pmw = arith.shrui %sl63, %c6m : i64
    %pmb = arith.shli %pmw, %c3m : i64
    %pmapsz = arith.addi %pmb, %c8 : i64
    %pmap = llvm.call @alloc_zeroed(%pmapsz) : (i64) -> !llvm.ptr
    // Per-CPU reader-epoch lines (store/store_api.mlir).
    %ncpu = layout.constant @MAX_CPUS
    %rdsz = layout.size @rd_slot
    %rdb = arith.muli %ncpu, %rdsz : i64
    %rdp = llvm.call @alloc_zeroed(%rdb) : (i64) -> !llvm.ptr
    %null83 = llvm.mlir.zero : !llvm.ptr
    %b1 = llvm.icmp "eq" %s, %null83 : !llvm.ptr
    %null84 = llvm.mlir.zero : !llvm.ptr
    %b2 = llvm.icmp "eq" %tab, %null84 : !llvm.ptr
    %null85 = llvm.mlir.zero : !llvm.ptr
    %b3 = llvm.icmp "eq" %ops, %null85 : !llvm.ptr
    %null86 = llvm.mlir.zero : !llvm.ptr
    %b4 = llvm.icmp "eq" %pmap, %null86 : !llvm.ptr
    %b5 = llvm.icmp "eq" %rdp, %null83 : !llvm.ptr
    %b12 = arith.ori %b1, %b2 : i1
    %b34 = arith.ori %b3, %b4 : i1
    %b1234 = arith.ori %b12, %b34 : i1
    %bad = arith.ori %b1234, %b5 : i1
    %r = scf.if %bad -> (!llvm.ptr) {
      func.call @st_free_opt(%rdp) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%s) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%tab) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%ops) : (!llvm.ptr) -> ()
      func.call @st_free_opt(%pmap) : (!llvm.ptr) -> ()
      scf.yield %z : !llvm.ptr
    } else {
      layout.store %dev, %s, @store::@dev : !llvm.ptr, !llvm.ptr
      layout.store %rdp, %s, @store::@rd_pcpu : !llvm.ptr, !llvm.ptr
      layout.store %uuid, %s, @store::@uuid : i64, !llvm.ptr
      layout.store %nsh, %s, @store::@nshards : i64, !llvm.ptr
      layout.store %nblk, %s, @store::@blocks : i64, !llvm.ptr
      layout.store %nseg, %s, @store::@nsegs : i64, !llvm.ptr
      layout.store %tab, %s, @store::@segs : !llvm.ptr, !llvm.ptr
      layout.store %nseg, %s, @store::@free_segs : i64, !llvm.ptr
      scf.for %i = %c0 to %nseg step %c1 : i64 {
        %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        layout.store %cm1, %e, @seg::@owner : i64, !llvm.ptr
      }
      layout.store %flags, %s, @store::@flags : i64, !llvm.ptr
      layout.store %pmoff, %s, @store::@pmem_off : i64, !llvm.ptr
      layout.store %pmlen, %s, @store::@pmem_len : i64, !llvm.ptr
      layout.store %pmap, %s, @store::@pmem_map : !llvm.ptr, !llvm.ptr
      layout.store %slots, %s, @store::@pmem_slots : i64, !llvm.ptr
      // Slots 0 and 1: the superblocks.
      %three = arith.constant 3 : i64
      llvm.store %three, %pmap : i64, !llvm.ptr
      %mc = llvm.mlir.addressof @mount_ctr : !llvm.ptr
      %mid0 = llvm.atomicrmw add %mc, %c1 seq_cst : !llvm.ptr, i64
      %mid = arith.andi %mid0, %c4095 : i64
      layout.store %mid, %s, @store::@mount_id : i64, !llvm.ptr
      %mono = llvm.call @monotonic_ns() : () -> i64
      layout.store %mono, %s, @store::@mono_base : i64, !llvm.ptr
      layout.store %hour, %s, @store::@cold_age : i64, !llvm.ptr
      layout.store %ops, %s, @store::@ops : !llvm.ptr, !llvm.ptr
      llvm.call @st_maint_init(%s) : (!llvm.ptr) -> ()
      %fcp = work.fn_addr @st_commit_batch
      %vs0 = arith.constant 32 : i64
      %vs1 = layout.size @extent
      %vs2 = arith.constant 16 : i64
      %vs3 = arith.constant 8 : i64
      %ncap = layout.constant @BPT_RESIDENT_MAX
      // A shard that cannot be allocated stays null (st_destroy skips it)
      // and fails the construction below.
      %miss = scf.for %i = %c0 to %nsh step %c1 iter_args(%ms = %c0) -> (i64) : i64 {
        %sh = llvm.call @alloc_zeroed(%shsz) : (i64) -> !llvm.ptr
        %shok = llvm.icmp "ne" %sh, %z : !llvm.ptr
        %ms2 = scf.if %shok -> (i64) {
          layout.store %sh, %s, @store::@shards[%i] : !llvm.ptr, !llvm.ptr
          layout.store %s, %sh, @shard::@store : !llvm.ptr, !llvm.ptr
          layout.store %i, %sh, @shard::@index : i64, !llvm.ptr
          %li37 = layout.constant @TREE_OBJ
          %t0 = layout.addr %sh, @shard::@trees[%li37] : !llvm.ptr
          %li38 = layout.constant @TREE_EXT
          %t1 = layout.addr %sh, @shard::@trees[%li38] : !llvm.ptr
          %li39 = layout.constant @TREE_COLL
          %t2 = layout.addr %sh, @shard::@trees[%li39] : !llvm.ptr
          %li40 = layout.constant @TREE_SIDX
          %t3 = layout.addr %sh, @shard::@trees[%li40] : !llvm.ptr
          %li41 = layout.constant @TREE_NAME
          %t4 = layout.addr %sh, @shard::@trees[%li41] : !llvm.ptr
          // Tree tag: shard << 8 | tree index (summary entries, cb_write).
          %c8t = arith.constant 8 : i64
          %tagb = arith.shli %i, %c8t : i64
          %g0 = arith.ori %tagb, %li37 : i64
          %g1 = arith.ori %tagb, %li38 : i64
          %g2 = arith.ori %tagb, %li39 : i64
          %g3 = arith.ori %tagb, %li40 : i64
          %g4 = arith.ori %tagb, %li41 : i64
          llvm.call @bpt_init(%t0, %vs0, %ops, %sh, %g0, %ncap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          llvm.call @bpt_init(%t1, %vs1, %ops, %sh, %g1, %ncap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          llvm.call @bpt_init(%t2, %vs2, %ops, %sh, %g2, %ncap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          llvm.call @bpt_init(%t3, %vs3, %ops, %sh, %g3, %ncap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          llvm.call @bpt_init(%t4, %vs3, %ops, %sh, %g4, %ncap) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
          %fc = func.call @st_fc(%sh) : (!llvm.ptr) -> !llvm.ptr
          // Commits are order-compatible: one commit serves a whole run.
          %cop = layout.constant @COMMIT_OP
          %cbit = arith.constant 1 : i64
          %cmask = arith.shli %cbit, %cop : i64
          llvm.call @fc_init(%fc, %fcp, %sh, %cmask) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
          %c3o = layout.constant @PLACE_CLASSES
          scf.for %cl = %c0 to %c3o step %c1 : i64 {
            layout.store %cm1, %sh, @shard::@open_seg[%cl] : i64, !llvm.ptr
          }
          scf.yield %ms : i64
        } else {
          %ms3 = arith.addi %ms, %c1 : i64
          scf.yield %ms3 : i64
        }
        scf.yield %ms2 : i64
      }
      // Victim bins (store/segacct.mlir), the free pool (store/
      // segalloc.mlir), the cleaner's memory reserve (store/mres.mlir) and
      // the resident name index and collector state (store/names.mlir);
      // the volume is unusable without them.
      %allsh = arith.cmpi eq, %miss, %c0 : i64
      %saok = scf.if %allsh -> (i1) {
        %sa0 = llvm.call @st_segacct_init(%s) : (!llvm.ptr) -> i64
        %sa1 = llvm.call @st_segalloc_init(%s) : (!llvm.ptr) -> i64
        %sa2 = llvm.call @st_mres_init(%s) : (!llvm.ptr) -> i64
        %rs = llvm.call @st_resid_init(%s) : (!llvm.ptr) -> i64
        %sa01 = arith.minsi %sa0, %sa1 : i64
        %sa2r = arith.minsi %sa2, %rs : i64
        %sa = arith.minsi %sa01, %sa2r : i64
        %ok = arith.cmpi eq, %sa, %c0 : i64
        scf.yield %ok : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %y = scf.if %saok -> (!llvm.ptr) {
        scf.yield %s : !llvm.ptr
      } else {
        func.call @st_destroy(%s) : (!llvm.ptr) -> ()
        scf.yield %z : !llvm.ptr
      }
      scf.yield %y : !llvm.ptr
    }
    return %r : !llvm.ptr
  }
  func.func private @st_destroy(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ntrees = layout.constant @TREES
    %c52 = arith.constant 52 : i64
    llvm.call @st_dict_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_parts_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_maint_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_dict_sketch_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_hints_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_segacct_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_resid_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_tcol_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_attr_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_segalloc_free(%s) : (!llvm.ptr) -> ()
    llvm.call @st_mres_free_all(%s) : (!llvm.ptr) -> ()
    // The volume key block (no readers are left).
    llvm.call @st_crypt_drop(%s) : (!llvm.ptr) -> ()
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %null87 = llvm.mlir.zero : !llvm.ptr
      %none = llvm.icmp "eq" %sh, %null87 : !llvm.ptr
      scf.if %none {
      } else {
        scf.for %k = %c0 to %ntrees step %c1 : i64 {
          %t = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
          llvm.call @bpt_clear(%t) : (!llvm.ptr) -> ()
        }
        llvm.call @snap_sweep_free(%sh) : (!llvm.ptr) -> ()
        llvm.call @st_heads_free(%sh) : (!llvm.ptr) -> ()
        llvm.call @st_lag_free(%sh) : (!llvm.ptr) -> ()
        %fpf = layout.load %sh, @shard::@fpf : !llvm.ptr -> !llvm.ptr
        llvm.call @bloom_free(%fpf) : (!llvm.ptr) -> ()
        %pv59 = layout.addr %sh, @shard::@frees : !llvm.ptr
        %v1:2 = func.call @st_pv_take(%pv59) : (!llvm.ptr) -> (!llvm.ptr, i64)
        func.call @st_free_opt(%v1#0) : (!llvm.ptr) -> ()
        %pv60 = layout.addr %sh, @shard::@held : !llvm.ptr
        %v2:2 = func.call @st_pv_take(%pv60) : (!llvm.ptr) -> (!llvm.ptr, i64)
        func.call @st_free_opt(%v2#0) : (!llvm.ptr) -> ()
        %pv61 = layout.addr %sh, @shard::@chain : !llvm.ptr
        %v3:2 = func.call @st_pv_take(%pv61) : (!llvm.ptr) -> (!llvm.ptr, i64)
        func.call @st_free_opt(%v3#0) : (!llvm.ptr) -> ()
        %pv62 = layout.addr %sh, @shard::@closed : !llvm.ptr
        %v4:2 = func.call @st_pv_take(%pv62) : (!llvm.ptr) -> (!llvm.ptr, i64)
        func.call @st_free_opt(%v4#0) : (!llvm.ptr) -> ()
        llvm.call @free(%sh) : (!llvm.ptr) -> ()
      }
    }
    %nseg = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
    scf.for %i = %c0 to %nseg step %c1 : i64 {
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %b = layout.load %e, @seg::@img : !llvm.ptr -> !llvm.ptr
      func.call @st_free_opt(%b) : (!llvm.ptr) -> ()
      %sum = layout.addr %e, @seg::@sum : !llvm.ptr
      %sv:2 = func.call @st_pv_take(%sum) : (!llvm.ptr) -> (!llvm.ptr, i64)
      func.call @st_free_opt(%sv#0) : (!llvm.ptr) -> ()
    }
    %tab = layout.load %s, @store::@segs : !llvm.ptr -> !llvm.ptr
    func.call @st_free_opt(%tab) : (!llvm.ptr) -> ()
    %pmap = layout.load %s, @store::@pmem_map : !llvm.ptr -> !llvm.ptr
    func.call @st_free_opt(%pmap) : (!llvm.ptr) -> ()
    %ops = layout.load %s, @store::@ops : !llvm.ptr -> !llvm.ptr
    func.call @st_free_opt(%ops) : (!llvm.ptr) -> ()
    %rdp = layout.load %s, @store::@rd_pcpu : !llvm.ptr -> !llvm.ptr
    func.call @st_free_opt(%rdp) : (!llvm.ptr) -> ()
    %mid = layout.load %s, @store::@mount_id : !llvm.ptr -> i64
    %prefix = arith.shli %mid, %c52 : i64
    %mask = arith.constant -4503599627370496 : i64
    %dropped = llvm.call @cache_drop_prefix(%mask, %prefix) : (i64, i64) -> i64
    llvm.call @free(%s) : (!llvm.ptr) -> ()
    return
  }
  // Reads len bytes at a byte address without a mounted store.
  func.func @st_raw_read(%dev: !llvm.ptr, %addr: i64, %buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c9 = arith.constant 9 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %spsz = layout.size @sg
    %span = llvm.alloca %spsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    func.call @sg_set(%span, %c0, %buf, %len) : (!llvm.ptr, i64, !llvm.ptr, i64) -> ()
    %reqsz = layout.size @blk_req
    %req = llvm.alloca %reqsz x i8 {alignment = 16 : i64} : (i64) -> !llvm.ptr
    %sec = arith.shrui %addr, %c9 : i64
    %ns = arith.shrui %len, %c9 : i64
    llvm.call @blk_req_init(%req, %c0, %sec, %span, %c1, %ns, %null, %null) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> ()
    %st = llvm.call @blk_sync(%dev, %req) : (!llvm.ptr, !llvm.ptr) -> i64
    %neg = arith.cmpi slt, %st, %c0 : i64
    %r = arith.select %neg, %st, %c0 : i64
    return %r : i64
  }

  func.func @store_format(%dev: !llvm.ptr, %nsh: i64, %pmoff: i64, %pmlen: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c4095 = arith.constant 4095 : i64
    %c65536 = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %okn1 = arith.cmpi uge, %nsh, %c1 : i64
    %okn2 = arith.cmpi ule, %nsh, %c8 : i64
    %okn = arith.andi %okn1, %okn2 : i1
    %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
    %nblk = arith.shrui %cap, %c3 : i64
    %big = arith.cmpi ugt, %nblk, %c2 : i64
    %nb2 = arith.subi %nblk, %c2 : i64
    %nseg0 = arith.shrui %nb2, %c10 : i64
    %nseg = arith.select %big, %nseg0, %c0 : i64
    %pm = arith.cmpi ne, %pmlen, %c0 : i64
    %pms = llvm.call @pmem_size() : () -> i64
    %pmend = arith.addi %pmoff, %pmlen : i64
    %al1 = arith.andi %pmoff, %c4095 : i64
    %al2 = arith.andi %pmlen, %c4095 : i64
    %al = arith.ori %al1, %al2 : i64
    %pmal = arith.cmpi eq, %al, %c0 : i64
    %pmbig = arith.cmpi uge, %pmlen, %c65536 : i64
    %pmfit = arith.cmpi ule, %pmend, %pms : i64
    %pmok0 = arith.andi %pmal, %pmbig : i1
    %pmok = arith.andi %pmok0, %pmfit : i1
    %pmdev = arith.cmpi ne, %pms, %c0 : i64
    %r = scf.if %okn -> (i64) {
      %fewsegs = arith.cmpi ult, %nseg, %c2 : i64
      %r1 = scf.if %fewsegs -> (i64) {
        scf.yield %enospc : i64
      } else {
        %t = arith.constant true
        %nopm = arith.xori %pm, %t : i1
        %nodev = arith.xori %pmdev, %t : i1
        %pmmissing = arith.andi %pm, %nodev : i1
        %pmgood = arith.ori %nopm, %pmok : i1
        %r2 = scf.if %pmmissing -> (i64) {
          scf.yield %enodev : i64
        } else {
          %r3 = scf.if %pmgood -> (i64) {
            %flags = arith.extui %pm : i1 to i64
            %u0 = llvm.call @rng_u64() : () -> i64
            %uuid = arith.ori %u0, %c1 : i64
            %s = func.call @st_create(%dev, %uuid, %nsh, %nblk, %nseg, %flags, %pmoff, %pmlen) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
            %null89 = llvm.mlir.zero : !llvm.ptr
            %nos = llvm.icmp "eq" %s, %null89 : !llvm.ptr
            %r4 = scf.if %nos -> (i64) {
              scf.yield %enomem : i64
            } else {
              %r5 = func.call @format_body(%s) : (!llvm.ptr) -> i64
              func.call @st_destroy(%s) : (!llvm.ptr) -> ()
              scf.yield %r5 : i64
            }
            scf.yield %r4 : i64
          } else {
            scf.yield %einval : i64
          }
          scf.yield %r3 : i64
        }
        scf.yield %r2 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %einval : i64
    }
    return %r : i64
  }
  // Fresh shard states (every first chain slot in shard 0's segment),
  // superblock slots cleared, then the first checkpoint (generation 1).
  func.func private @format_body(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %n = layout.load %s, @store::@nshards : !llvm.ptr -> i64
    %sh0 = layout.load %s, @store::@shards[%c0] : !llvm.ptr -> !llvm.ptr
    %e = scf.for %i = %c0 to %n step %c1 iter_args(%err = %c0) -> (i64) : i64 {
      %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
      %la41 = layout.addr %sh, @shard::@ws : !llvm.ptr
      layout.store %c1, %la41, @shard_state::@next_seq : i64, !llvm.ptr
      %la42 = layout.addr %sh, @shard::@ws : !llvm.ptr
      layout.store %c1, %la42, @shard_state::@next_ext : i64, !llvm.ptr
      %la43 = layout.addr %sh, @shard::@ws : !llvm.ptr
      layout.store %c1, %la43, @shard_state::@rec_seq : i64, !llvm.ptr
      %la44 = layout.addr %sh, @shard::@ws : !llvm.ptr
      layout.store %c1, %la44, @shard_state::@snap_epoch : i64, !llvm.ptr
      func.call @st_lock(%sh0) : (!llvm.ptr) -> ()
      %a = func.call @st_rec_slot(%sh0) : (!llvm.ptr) -> i64
      func.call @st_unlock(%sh0) : (!llvm.ptr) -> ()
      %la45 = layout.addr %sh, @shard::@ws : !llvm.ptr
      layout.store %a, %la45, @shard_state::@rec_addr : i64, !llvm.ptr
      %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
      %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
      %m = llvm.call @memcpy(%ds, %ws, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
      %dq = layout.load %ds, @shard_state::@rec_seq : !llvm.ptr -> i64
      layout.store %dq, %sh, @shard::@durable atomic release : i64, !llvm.ptr
      %bad = arith.cmpi slt, %a, %c0 : i64
      %e2 = arith.select %bad, %a, %err : i64
      scf.yield %e2 : i64
    }
    %ok = arith.cmpi eq, %e, %c0 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // Two zeroed blocks: the cleared superblock slots, the pmem label.
    %c8192 = arith.constant 8192 : i64
    %z = llvm.call @alloc_zeroed(%c8192) : (i64) -> !llvm.ptr
    %noz = llvm.icmp "eq" %z, %null : !llvm.ptr
    %e1 = arith.select %noz, %enomem, %e : i64
    %ok1 = arith.cmpi eq, %e1, %c0 : i64
    %r = scf.if %ok1 -> (i64) {
      %w0 = func.call @st_dev_io(%s, %c1, %c0, %z, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %w1 = func.call @st_dev_io(%s, %c1, %c4096, %z, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      %w01 = arith.ori %w0, %w1 : i64
      %pm = func.call @st_is_pmem(%s) : (!llvm.ptr) -> i1
      %w2 = scf.if %pm -> (i64) {
        %flags = layout.load %s, @store::@flags : !llvm.ptr -> i64
        %lab = llvm.getelementptr %z[%c4096] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @sb_fill(%s, %lab, %c0, %c0, %c0, %flags) : (!llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> ()
        %wl = func.call @st_dev_io(%s, %c1, %c0, %lab, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
        %p0 = func.call @st_pm_write(%s, %c0, %z) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %p1 = func.call @st_pm_write(%s, %c1, %z) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        %pp = arith.ori %p0, %p1 : i64
        %ww = arith.ori %wl, %pp : i64
        scf.yield %ww : i64
      } else {
        scf.yield %c0 : i64
      }
      llvm.call @free(%z) : (!llvm.ptr) -> ()
      %wall = arith.ori %w01, %w2 : i64
      %wok = arith.cmpi eq, %wall, %c0 : i64
      %r2 = scf.if %wok -> (i64) {
        %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
        %dok = arith.cmpi eq, %d, %c0 : i64
        %r3 = scf.if %dok -> (i64) {
          %k = func.call @store_checkpoint(%s) : (!llvm.ptr) -> i64
          scf.yield %k : i64
        } else {
          scf.yield %d : i64
        }
        scf.yield %r3 : i64
      } else {
        %eio = arith.constant -5 : i64
        scf.yield %eio : i64
      }
      scf.yield %r2 : i64
    } else {
      func.call @st_free_opt(%z) : (!llvm.ptr) -> ()
      scf.yield %e1 : i64
    }
    return %r : i64
  }

  // ---- mount -------------------------------------------------------------
  // Accounts len bytes at addr to shard `owner` during mount.  The shards
  // mount in parallel and a segment may hold bytes of several shards
  // (foreign descriptors), so the owner (the highest shard index, as the
  // former shard-order walk left it) and the end of the live data are
  // atomic maxima.
  func.func private @acct_own(%s: !llvm.ptr, %owner: i64, %addr: i64, %len: i64, %t: i64) {
    func.call @st_acct_add(%s, %addr, %len, %t) : (!llvm.ptr, i64, i64, i64) -> ()
    %pm = func.call @st_pm_addr(%addr) : (i64) -> i1
    scf.if %pm {
    } else {
      %i = func.call @st_seg_of(%addr) : (i64) -> i64
      %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
      %op = layout.addr %e, @seg::@owner : !llvm.ptr
      %oo = llvm.atomicrmw max %op, %owner monotonic : !llvm.ptr, i64
      %base = func.call @st_seg_base(%i) : (i64) -> i64
      %o = arith.subi %addr, %base : i64
      %oe = arith.addi %o, %len : i64
      %ep = layout.addr %e, @seg::@end : !llvm.ptr
      %oend = llvm.atomicrmw umax %ep, %oe monotonic : !llvm.ptr, i64
    }
    return
  }
  // Validates a commit record for shard idx with sequence seq.
  func.func private @rec_valid(%s: !llvm.ptr, %img: !llvm.ptr, %idx: i64, %seq: i64) -> i1 {
    %magic = arith.constant 3544406871752519762 : i64
    %m = layout.load %img, @crec::@magic : !llvm.ptr -> i64
    %u = layout.load %img, @crec::@uuid : !llvm.ptr -> i64
    %sh = layout.load %img, @crec::@shard : !llvm.ptr -> i64
    %q = layout.load %img, @crec::@seq : !llvm.ptr -> i64
    %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
    %a1 = arith.cmpi eq, %m, %magic : i64
    %a2 = arith.cmpi eq, %u, %uuid : i64
    %a3 = arith.cmpi eq, %sh, %idx : i64
    %a4 = arith.cmpi eq, %q, %seq : i64
    %b1 = arith.andi %a1, %a2 : i1
    %b2 = arith.andi %a3, %a4 : i1
    %b = arith.andi %b1, %b2 : i1
    %r = scf.if %b -> (i1) {
      %c = layout.load %img, @crec::@crc : !llvm.ptr -> i64
      %cf68 = layout.addr %img, @crec::@crc : !llvm.ptr
      %w = func.call @st_blk_crc(%img, %cf68) : (!llvm.ptr, !llvm.ptr) -> i64
      %eq = arith.cmpi eq, %c, %w : i64
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }
  // Follows a shard's commit chain.  apply = false: appends every decision
  // (type 3) txn id to the pair vector `found` (merged into `decided` by
  // the caller).  apply = true: installs each record's state into the
  // working state, stopping before a prepared record whose txn has no
  // decision in `decided` (read only).  Returns the number of records
  // applied and the address of that undecided prepared record (0: the
  // chain ended at a record that is not valid).  One shard's walk touches
  // only that shard and buf, so the shards walk in parallel.
  func.func private @walk_chain(%s: !llvm.ptr, %sh: !llvm.ptr, %buf: !llvm.ptr, %decided: !llvm.ptr, %found: !llvm.ptr, %apply: i1) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %la46 = layout.addr %sh, @shard::@ws : !llvm.ptr
    %a0 = layout.load %la46, @shard_state::@rec_addr : !llvm.ptr -> i64
    %la47 = layout.addr %sh, @shard::@ws : !llvm.ptr
    %q0 = layout.load %la47, @shard_state::@rec_seq : !llvm.ptr -> i64
    %res:4 = scf.while (%a = %a0, %q = %q0, %n = %c0) : (i64, i64, i64) -> (i64, i64, i64, i1) {
      %rd = func.call @st_meta_read(%s, %a, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %rok = arith.cmpi eq, %rd, %c0 : i64
      %valid = scf.if %rok -> (i1) {
        %v = func.call @rec_valid(%s, %buf, %idx, %q) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
        scf.yield %v : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %go:2 = scf.if %valid -> (i1, i1) {
        %type = layout.load %buf, @crec::@type : !llvm.ptr -> i64
        %txn = layout.load %buf, @crec::@txn : !llvm.ptr -> i64
        %prep = arith.cmpi eq, %type, %c2 : i64
        %dec = arith.cmpi eq, %type, %c3 : i64
        %t = arith.constant true
        %notapply = arith.xori %apply, %t : i1
        %record = arith.andi %notapply, %dec : i1
        scf.if %record {
          %p = func.call @st_pv_push(%found, %txn, %c1) : (!llvm.ptr, i64, i64) -> i64
        }
        %known = scf.if %apply -> (i64) {
          %kv = llvm.call @hm_get(%decided, %txn, %null) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          scf.yield %kv : i64
        } else {
          scf.yield %c1 : i64
        }
        %undecided = arith.cmpi eq, %known, %c0 : i64
        %stop0 = arith.andi %prep, %undecided : i1
        %stop = arith.andi %stop0, %apply : i1
        %cont = arith.xori %stop, %t : i1
        scf.yield %cont, %stop : i1, i1
      } else {
        %f = arith.constant false
        scf.yield %f, %f : i1, i1
      }
      scf.condition(%go#0) %a, %q, %n, %go#1 : i64, i64, i64, i1
    } do {
    ^bb0(%a2: i64, %q2: i64, %n2: i64, %u2: i1):
      %la13 = layout.addr %buf, @crec::@state : !llvm.ptr
      %na = layout.load %la13, @shard_state::@rec_addr : !llvm.ptr -> i64
      %la14 = layout.addr %buf, @crec::@state : !llvm.ptr
      %nq = layout.load %la14, @shard_state::@rec_seq : !llvm.ptr -> i64
      scf.if %apply {
        %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
        %src = layout.addr %buf, @crec::@state : !llvm.ptr
        %m = llvm.call @memcpy(%ws, %src, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
        %pv63 = layout.addr %sh, @shard::@chain : !llvm.ptr
        %pc = func.call @st_pv_push(%pv63, %a2, %c4096) : (!llvm.ptr, i64, i64) -> i64
      }
      %n3 = arith.addi %n2, %c1 : i64
      scf.yield %na, %nq, %n3 : i64, i64, i64
    }
    %at = arith.select %res#3, %res#0, %c0 : i64
    return %res#2, %at : i64, i64
  }
  // Overwrites the undecided prepared record at a (walk_chain) with zeros
  // through buf (4 KiB): the shard's next record takes its slot and
  // sequence, and its txn id (coordinator << 56 | the coordinator's
  // record sequence) is reused once the coordinator's chain passes that
  // sequence again, so a decision of a later transaction must not find
  // it.  Made durable by the caller.  0 | -errno.
  func.func private @undecided_clear(%s: !llvm.ptr, %a: i64, %buf: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c12 = arith.constant 12 : i64
    %c4096 = arith.constant 4096 : i64
    %z8 = arith.constant 0 : i8
    %mask = arith.constant 4611686018427387903 : i64
    "llvm.intr.memset"(%buf, %z8, %c4096) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
    %pm = func.call @st_pm_addr(%a) : (i64) -> i1
    %r = scf.if %pm -> (i64) {
      %off = arith.andi %a, %mask : i64
      %slot = arith.shrui %off, %c12 : i64
      %w = func.call @st_pm_write(%s, %slot, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %w : i64
    } else {
      %w = func.call @st_dev_io(%s, %c1, %a, %buf, %c4096, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> i64
      scf.yield %w : i64
    }
    return %r : i64
  }
  // Node of a mounted tree (ctx @mount_cx): account its block and enter it
  // into its segment's summary.  0 | -ENOMEM.
  func.func private @cb_mount_live(%cx: !llvm.ptr, %addr: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c8 = arith.constant 8 : i64
    %c4096 = arith.constant 4096 : i64
    %sh = layout.load %cx, @mount_cx::@shard : !llvm.ptr -> !llvm.ptr
    %k = layout.load %cx, @mount_cx::@tree : !llvm.ptr -> i64
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    func.call @acct_own(%s, %idx, %addr, %c4096, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
    %hi = arith.shli %idx, %c8 : i64
    %tag = arith.ori %hi, %k : i64
    %r = func.call @st_sum_node(%s, %tag, %addr) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  // Extent entry at mount: account its bytes, enter it into its segment's
  // summary (ctx = shard).  0 | -ENOMEM.
  func.func private @cb_mount_ext(%sh: !llvm.ptr, %k: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m32 = arith.constant 4294967295 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %s = layout.load %sh, @shard::@store : !llvm.ptr -> !llvm.ptr
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %eid = llvm.load %k {alignment = 8 : i64} : !llvm.ptr -> i64
    %lba = layout.load %v, @extent::@lba : !llvm.ptr -> i64
    %sl = layout.load %v, @extent::@sizes : !llvm.ptr -> i64
    %stored = arith.andi %sl, %m32 : i64
    %birth = layout.load %v, @extent::@birth : !llvm.ptr -> i64
    %li15 = arith.constant 0 : i64
    %fp = layout.load %v, @extent::@fp[%li15] : !llvm.ptr -> i64
    // Inline extents own no device bytes.
    %inl = llvm.call @ext_inline(%v) : (!llvm.ptr) -> i1
    %sa0 = scf.if %inl -> (i64) {
      scf.yield %c0 : i64
    } else {
      func.call @acct_own(%s, %idx, %lba, %stored, %birth) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %x = func.call @st_sum_extent(%sh, %eid, %lba) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    %mir = layout.load %v, @extent::@mirror : !llvm.ptr -> i64
    %hasm0 = arith.cmpi ne, %mir, %c0 : i64
    %tru = arith.constant true
    %ninl = arith.xori %inl, %tru : i1
    %hasm = arith.andi %hasm0, %ninl : i1
    %sa1 = scf.if %hasm -> (i64) {
      func.call @acct_own(%s, %idx, %mir, %stored, %birth) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      %x = func.call @st_sum_extent(%sh, %eid, %mir) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %sa = arith.minsi %sa0, %sa1 : i64
    return %sa : i64
  }
  // Loads one shard's trees, recomputes its space accounting from them,
  // queues a sweep of history versions no snapshot needs (store/snapshot:
  // a crash may have cut a deletion's sweep short), builds the fingerprint
  // pre-check filter from the loaded index (st_fpf_load) and preloads the
  // shard's resident names (st_names_preload).
  func.func private @mount_shard(%s: !llvm.ptr, %sh: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %ntrees = layout.constant @TREES
    %c4096 = arith.constant 4096 : i64
    %cmax = arith.constant -1 : i64
    %idx = layout.load %sh, @shard::@index : !llvm.ptr -> i64
    %le = scf.for %k = %c0 to %ntrees step %c1 iter_args(%e = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %ok -> (i64) {
        %t = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
        %wsr = layout.addr %sh, @shard::@ws : !llvm.ptr
        %root = layout.load %wsr, @shard_state::@roots[%k] : !llvm.ptr -> i64
        %l = llvm.call @bpt_load(%t, %root) : (!llvm.ptr, i64) -> i64
        scf.yield %l : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    // Every node is read once (verifying it) and let go again: the five
    // trees walk as parallel loop iterations (each tree is its own
    // structure; the accounting they feed is atomic), and each walk reads
    // a node's children ahead in parallel (store/bptree.mlir
    // bpt_prefetch).  Status: the first error in tree order.  Measured
    // (test_store_write_cold's cold mount of one 400-object shard, 16
    // pinned boots against an image with this loop inlined booted
    // alongside): median 3.7 ms against 4.4 ms, faster in 11 of 16 pairs.
    %mcsz = layout.size @mount_cx
    %mcb = arith.muli %ntrees, %mcsz : i64
    %mcx = llvm.alloca %mcb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %c8w = arith.constant 8 : i64
    %wsb = arith.muli %ntrees, %c8w : i64
    %wst = llvm.alloca %wsb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %leok = arith.cmpi eq, %le, %c0 : i64
    scf.if %leok {
      %one = arith.constant 1 : i64
      work.parallel_for %c0 to %ntrees grain %one {
      ^bb0(%k: i64):
        %mo = arith.muli %k, %mcsz : i64
        %cx = llvm.getelementptr %mcx[%mo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        layout.store %sh, %cx, @mount_cx::@shard : !llvm.ptr, !llvm.ptr
        layout.store %k, %cx, @mount_cx::@tree : i64, !llvm.ptr
        %t = layout.addr %sh, @shard::@trees[%k] : !llvm.ptr
        %flp = work.fn_addr @cb_mount_live
        %w = llvm.call @bpt_nodes(%t, %flp, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %wp = llvm.getelementptr %wst[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %w, %wp : i64, !llvm.ptr
        work.parallel_yield
      }
    }
    %ne = scf.for %k = %c0 to %ntrees step %c1 iter_args(%e = %le) -> (i64) : i64 {
      %ok = arith.cmpi eq, %e, %c0 : i64
      %e2 = scf.if %ok -> (i64) {
        %wp = llvm.getelementptr %wst[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %w = llvm.load %wp : !llvm.ptr -> i64
        scf.yield %w : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %e2 : i64
    }
    %neok = arith.cmpi eq, %ne, %c0 : i64
    %fep = work.fn_addr @cb_mount_ext
    %li48 = layout.constant @TREE_EXT
    %t1 = layout.addr %sh, @shard::@trees[%li48] : !llvm.ptr
    %sc = scf.if %neok -> (i64) {
      %x = llvm.call @bpt_scan(%t1, %c0, %c0, %c0, %cmax, %cmax, %cmax, %fep, %sh) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %ne : i64
    }
    %lok = arith.cmpi eq, %sc, %c0 : i64
    %r = scf.if %lok -> (i64) {
      // Chain blocks since the checkpoint and the reserved next slot.
      %la16 = layout.addr %sh, @shard::@chain : !llvm.ptr
      %cp = layout.load %la16, @pvec::@buf : !llvm.ptr -> !llvm.ptr
      %la17 = layout.addr %sh, @shard::@chain : !llvm.ptr
      %cn = layout.load %la17, @pvec::@n : !llvm.ptr -> i64
      scf.for %i = %c0 to %cn step %c1 : i64 {
        %pe = func.call @st_pv_at(%cp, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %a = layout.load %pe, @pair::@a : !llvm.ptr -> i64
        func.call @acct_own(%s, %idx, %a, %c4096, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      }
      %la49 = layout.addr %sh, @shard::@ws : !llvm.ptr
      %slot = layout.load %la49, @shard_state::@rec_addr : !llvm.ptr -> i64
      func.call @acct_own(%s, %idx, %slot, %c4096, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
      llvm.call @snap_sweep_all(%sh) : (!llvm.ptr) -> ()
      %fl = llvm.call @st_fpf_load(%sh) : (!llvm.ptr) -> i64
      // The shard's resident names (store/names.mlir), in this shard's
      // parallel mount iteration like everything above.
      %flok = arith.cmpi eq, %fl, %c0 : i64
      %np = scf.if %flok -> (i64) {
        %x = llvm.call @st_names_preload(%s, %idx) : (!llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        scf.yield %fl : i64
      }
      scf.yield %np : i64
    } else {
      scf.yield %sc : i64
    }
    return %r : i64
  }
  func.func private @mount_body(%s: !llvm.ptr, %root: i64, %rcsum: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %ssz = layout.size @shard_state
    %c4096 = arith.constant 4096 : i64
    %ebad = arith.constant -74 : i64
    %enomem = arith.constant -12 : i64
    %cm1 = arith.constant -1 : i64
    %magic = arith.constant 3544425610577391698 : i64
    %ck = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %null90 = llvm.mlir.zero : !llvm.ptr
    %noc = llvm.icmp "eq" %ck, %null90 : !llvm.ptr
    %r = scf.if %noc -> (i64) {
      scf.yield %enomem : i64
    } else {
      %rd = func.call @st_meta_read(%s, %root, %ck) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %rok = arith.cmpi eq, %rd, %c0 : i64
      %r1 = scf.if %rok -> (i64) {
        %cc = func.call @st_crc(%ck, %c4096) : (!llvm.ptr, i64) -> i64
        %m = layout.load %ck, @checkpoint::@magic : !llvm.ptr -> i64
        %u = layout.load %ck, @checkpoint::@uuid : !llvm.ptr -> i64
        %n = layout.load %ck, @checkpoint::@nshards : !llvm.ptr -> i64
        %uuid = layout.load %s, @store::@uuid : !llvm.ptr -> i64
        %nsh = layout.load %s, @store::@nshards : !llvm.ptr -> i64
        %a1 = arith.cmpi eq, %cc, %rcsum : i64
        %a2 = arith.cmpi eq, %m, %magic : i64
        %a3 = arith.cmpi eq, %u, %uuid : i64
        %a4 = arith.cmpi eq, %n, %nsh : i64
        %b1 = arith.andi %a1, %a2 : i1
        %b2 = arith.andi %a3, %a4 : i1
        %good = arith.andi %b1, %b2 : i1
        %r2 = scf.if %good -> (i64) {
          scf.for %i = %c0 to %nsh step %c1 : i64 {
            %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
            %src = layout.addr %ck, @checkpoint::@states[%i] : !llvm.ptr
            %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
            %mm = llvm.call @memcpy(%ws, %src, %ssz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
          }
          // Two passes over the commit chains, each with one shard per
          // parallel loop iteration (its own record buffer): decisions
          // first (each shard's into its own vector, merged into one map
          // between the passes), then the records whose effects are
          // committed.  Then the shards load their trees and recompute
          // their accounting in parallel too (mount_shard); the segment
          // table, the victim bins and the free pool follow the barrier.
          // Mount time O(metadata / shards) with idle CPUs instead of
          // O(metadata) (test_store_mount_par).
          %c16h = arith.constant 16 : i64
          %decided = llvm.call @hm_create(%c16h) : (i64) -> !llvm.ptr
          %bb = arith.muli %nsh, %c4096 : i64
          %bufs = llvm.call @alloc(%bb) : (i64) -> !llvm.ptr
          %pvsz = layout.size @pvec
          %pvb = arith.muli %nsh, %pvsz : i64
          %found = llvm.call @alloc_zeroed(%pvb) : (i64) -> !llvm.ptr
          %c8w = arith.constant 8 : i64
          %wrb = arith.muli %nsh, %c8w : i64
          %wr = llvm.call @alloc_zeroed(%wrb) : (i64) -> !llvm.ptr
          %nd = llvm.icmp "eq" %decided, %null90 : !llvm.ptr
          %nbf = llvm.icmp "eq" %bufs, %null90 : !llvm.ptr
          %nfd = llvm.icmp "eq" %found, %null90 : !llvm.ptr
          %nwr = llvm.icmp "eq" %wr, %null90 : !llvm.ptr
          %o1 = arith.ori %nd, %nbf : i1
          %o2 = arith.ori %o1, %nwr : i1
          %oom = arith.ori %o2, %nfd : i1
          %me = scf.if %oom -> (i64) {
            func.call @st_free_opt(%bufs) : (!llvm.ptr) -> ()
            func.call @st_free_opt(%found) : (!llvm.ptr) -> ()
            func.call @st_free_opt(%wr) : (!llvm.ptr) -> ()
            scf.if %nd {
            } else {
              llvm.call @hm_destroy(%decided) : (!llvm.ptr) -> ()
            }
            scf.yield %enomem : i64
          } else {
            %one = arith.constant 1 : i64
            work.parallel_for %c0 to %nsh grain %one {
            ^bb0(%i: i64):
              %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
              %bo = arith.muli %i, %c4096 : i64
              %b = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %po = arith.muli %i, %pvsz : i64
              %pv = llvm.getelementptr %found[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %f = arith.constant false
              %w:2 = func.call @walk_chain(%s, %sh, %b, %decided, %pv, %f) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (i64, i64)
              work.parallel_yield
            }
            scf.for %i = %c0 to %nsh step %c1 : i64 {
              %po = arith.muli %i, %pvsz : i64
              %pv = llvm.getelementptr %found[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %tk:2 = func.call @st_pv_take(%pv) : (!llvm.ptr) -> (!llvm.ptr, i64)
              scf.for %j = %c0 to %tk#1 step %c1 : i64 {
                %pe = func.call @st_pv_at(%tk#0, %j) : (!llvm.ptr, i64) -> !llvm.ptr
                %txn = layout.load %pe, @pair::@a : !llvm.ptr -> i64
                %p = llvm.call @hm_put(%decided, %txn, %c1) : (!llvm.ptr, i64, i64) -> i64
              }
              func.call @st_free_opt(%tk#0) : (!llvm.ptr) -> ()
            }
            work.parallel_for %c0 to %nsh grain %one {
            ^bb0(%i: i64):
              %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
              %bo = arith.muli %i, %c4096 : i64
              %b = llvm.getelementptr %bufs[%bo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %po = arith.muli %i, %pvsz : i64
              %pv = llvm.getelementptr %found[%po] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %t = arith.constant true
              %w:2 = func.call @walk_chain(%s, %sh, %b, %decided, %pv, %t) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i1) -> (i64, i64)
              // The applied records are commits since the checkpoint (their
              // chain blocks wait for the next one: cleaner, daemon).
              %scp = layout.addr %s, @store::@since_ckpt : !llvm.ptr
              %sco = llvm.atomicrmw add %scp, %w#0 monotonic : !llvm.ptr, i64
              // An undecided prepared record ends the chain: cleared
              // (status 1 cleared, < 0 error, in the shard's slot of wr).
              %und = arith.cmpi ne, %w#1, %c0 : i64
              scf.if %und {
                %x = func.call @undecided_clear(%s, %w#1, %b) : (!llvm.ptr, i64, !llvm.ptr) -> i64
                %xok = arith.cmpi eq, %x, %c0 : i64
                %st = arith.select %xok, %c1, %x : i64
                %wp = llvm.getelementptr %wr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                llvm.store %st, %wp : i64, !llvm.ptr
              }
              %ws = layout.addr %sh, @shard::@ws : !llvm.ptr
              %ds = layout.addr %sh, @shard::@ds : !llvm.ptr
              %sz = layout.size @shard_state
              %mm = llvm.call @memcpy(%ds, %ws, %sz) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %dq = layout.load %ds, @shard_state::@rec_seq : !llvm.ptr -> i64
              layout.store %dq, %sh, @shard::@durable atomic release : i64, !llvm.ptr
              work.parallel_yield
            }
            llvm.call @hm_destroy(%decided) : (!llvm.ptr) -> ()
            llvm.call @free(%bufs) : (!llvm.ptr) -> ()
            llvm.call @free(%found) : (!llvm.ptr) -> ()
            // The cleared records durable (one FLUSH for all shards) before
            // anything can reuse their slots; the first error otherwise.
            %wc:2 = scf.for %i = %c0 to %nsh step %c1 iter_args(%k = %c0, %e = %c0) -> (i64, i64) : i64 {
              %wp = llvm.getelementptr %wr[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %x = llvm.load %wp : !llvm.ptr -> i64
              %cl = arith.cmpi eq, %x, %c1 : i64
              %k2 = scf.if %cl -> (i64) {
                %k3 = arith.addi %k, %c1 : i64
                scf.yield %k3 : i64
              } else {
                scf.yield %k : i64
              }
              %bad = arith.cmpi slt, %x, %c0 : i64
              %none = arith.cmpi eq, %e, %c0 : i64
              %take = arith.andi %bad, %none : i1
              %e2 = arith.select %take, %x, %e : i64
              scf.yield %k2, %e2 : i64, i64
            }
            llvm.call @free(%wr) : (!llvm.ptr) -> ()
            %wbad = arith.cmpi ne, %wc#1, %c0 : i64
            %wany = arith.cmpi ne, %wc#0, %c0 : i64
            %wd = scf.if %wbad -> (i64) {
              scf.yield %wc#1 : i64
            } else {
              %wd2 = scf.if %wany -> (i64) {
                %d = func.call @st_durable(%s) : (!llvm.ptr) -> i64
                scf.yield %d : i64
              } else {
                scf.yield %c0 : i64
              }
              scf.yield %wd2 : i64
            }
            // Each shard's mount_shard status, first in shard order wins.
            %c8m = arith.constant 8 : i64
            %rsb = arith.muli %nsh, %c8m : i64
            %rs = llvm.call @alloc_zeroed(%rsb) : (i64) -> !llvm.ptr
            %nrs = llvm.icmp "eq" %rs, %null90 : !llvm.ptr
            %wfail = arith.cmpi ne, %wd, %c0 : i64
            %mr = scf.if %wfail -> (i64) {
              func.call @st_free_opt(%rs) : (!llvm.ptr) -> ()
              scf.yield %wd : i64
            } else {
              %mr1 = scf.if %nrs -> (i64) {
                scf.yield %enomem : i64
              } else {
                work.parallel_for %c0 to %nsh grain %one {
                ^bb0(%i: i64):
                  %sh = layout.load %s, @store::@shards[%i] : !llvm.ptr -> !llvm.ptr
                  %x = func.call @mount_shard(%s, %sh) : (!llvm.ptr, !llvm.ptr) -> i64
                  %rp = llvm.getelementptr %rs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  llvm.store %x, %rp : i64, !llvm.ptr
                  work.parallel_yield
                }
                %first = scf.for %i = %c0 to %nsh step %c1 iter_args(%e = %c0) -> (i64) : i64 {
                  %rp = llvm.getelementptr %rs[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                  %x = llvm.load %rp : !llvm.ptr -> i64
                  %none = arith.cmpi eq, %e, %c0 : i64
                  %e2 = arith.select %none, %x, %e : i64
                  scf.yield %e2 : i64
                }
                llvm.call @free(%rs) : (!llvm.ptr) -> ()
                scf.yield %first : i64
              }
              scf.yield %mr1 : i64
            }
            scf.yield %mr : i64
          }
          func.call @acct_own(%s, %c0, %root, %c4096, %c0) : (!llvm.ptr, i64, i64, i64, i64) -> ()
          layout.store %root, %s, @store::@ckpt_addr : i64, !llvm.ptr
          // Segment states from the recomputed live counts: a parallel
          // reduction counting the free segments (@SEG_PAR_GRAIN segments
          // per unit).
          %nseg = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
          %sgrain = layout.constant @SEG_PAR_GRAIN
          %nfree = work.parallel_reduce addi %c0 to %nseg grain %sgrain {
          ^bb0(%i: i64):
            %e = func.call @st_seg_ent(%s, %i) : (!llvm.ptr, i64) -> !llvm.ptr
            %l = layout.load %e, @seg::@live atomic monotonic : !llvm.ptr -> i64
            %z = arith.constant 0 : i64
            %used = arith.cmpi ne, %l, %z : i64
            %nf2 = scf.if %used -> (i64) {
              %k3 = arith.constant 3 : i64
              layout.store %k3, %e, @seg::@state : i64, !llvm.ptr
              %end = layout.load %e, @seg::@end : !llvm.ptr -> i64
              %c4095b = arith.constant 4095 : i64
              %cm4096b = arith.constant -4096 : i64
              %eu = arith.addi %end, %c4095b : i64
              %ea = arith.andi %eu, %cm4096b : i64
              layout.store %ea, %e, @seg::@written atomic release : i64, !llvm.ptr
              layout.store %ea, %e, @seg::@end : i64, !llvm.ptr
              scf.yield %z : i64
            } else {
              %km1 = arith.constant -1 : i64
              layout.store %km1, %e, @seg::@owner : i64, !llvm.ptr
              %k1 = arith.constant 1 : i64
              scf.yield %k1 : i64
            }
            work.reduce_yield %nf2
          }
          layout.store %nfree, %s, @store::@free_segs : i64, !llvm.ptr
          // The victim bins and the free pool from the recomputed states
          // and live counts.
          llvm.call @st_segacct_rebuild(%s) : (!llvm.ptr) -> ()
          llvm.call @st_segalloc_rebuild(%s) : (!llvm.ptr) -> ()
          scf.yield %me : i64
        } else {
          scf.yield %ebad : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %rd : i64
      }
      llvm.call @free(%ck) : (!llvm.ptr) -> ()
      scf.yield %r1 : i64
    }
    return %r : i64
  }
  func.func @store_mount(%dev: !llvm.ptr, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c10 = arith.constant 10 : i64
    %c4096 = arith.constant 4096 : i64
    %c8192 = arith.constant 8192 : i64
    %enoent = arith.constant -2 : i64
    %enomem = arith.constant -12 : i64
    %enodev = arith.constant -19 : i64
    %einval = arith.constant -22 : i64
    %ebad = arith.constant -74 : i64
    %buf = llvm.call @alloc(%c8192) : (i64) -> !llvm.ptr
    %null91 = llvm.mlir.zero : !llvm.ptr
    %nob = llvm.icmp "eq" %buf, %null91 : !llvm.ptr
    %r = scf.if %nob -> (i64) {
      scf.yield %enomem : i64
    } else {
      %b1 = llvm.getelementptr %buf[%c4096] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rd = func.call @st_raw_read(%dev, %c0, %buf, %c8192) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %rok = arith.cmpi eq, %rd, %c0 : i64
      %r1 = scf.if %rok -> (i64) {
        %v0 = func.call @sb_valid(%buf) : (!llvm.ptr) -> i1
        %v1 = func.call @sb_valid(%b1) : (!llvm.ptr) -> i1
        %any = arith.ori %v0, %v1 : i1
        %r2 = scf.if %any -> (i64) {
          %g0 = layout.load %buf, @superblock::@generation : !llvm.ptr -> i64
          %g1 = layout.load %b1, @superblock::@generation : !llvm.ptr -> i64
          %ge = arith.cmpi uge, %g0, %g1 : i64
          %t = arith.constant true
          %nv1 = arith.xori %v1, %t : i1
          %p0a = arith.ori %nv1, %ge : i1
          %p0 = arith.andi %v0, %p0a : i1
          %pick = arith.select %p0, %buf, %b1 : !llvm.ptr
          %flags = layout.load %pick, @superblock::@flags : !llvm.ptr -> i64
          %pmf = arith.andi %flags, %c1 : i64
          %pm = arith.cmpi ne, %pmf, %c0 : i64
          %pmoff = layout.load %pick, @superblock::@pmem_off : !llvm.ptr -> i64
          %pmlen = layout.load %pick, @superblock::@pmem_len : !llvm.ptr -> i64
          %uuid = layout.load %pick, @superblock::@uuid : !llvm.ptr -> i64
          %nsh = layout.load %pick, @superblock::@nshards : !llvm.ptr -> i64
          %nblk = layout.load %pick, @superblock::@blocks : !llvm.ptr -> i64
          // With metadata on pmem the live superblocks are the window's
          // first two slots.
          %sel:2 = scf.if %pm -> (!llvm.ptr, i64) {
            %pms = llvm.call @pmem_size() : () -> i64
            %end = arith.addi %pmoff, %pmlen : i64
            %fits = arith.cmpi ule, %end, %pms : i64
            %present = arith.cmpi ne, %pms, %c0 : i64
            %okpm = arith.andi %fits, %present : i1
            %res:2 = scf.if %okpm -> (!llvm.ptr, i64) {
              %pg0 = func.call @pm_read(%buf, %pmoff) : (!llvm.ptr, i64) -> i1
              %o1 = arith.addi %pmoff, %c4096 : i64
              %pg1 = func.call @pm_read(%b1, %o1) : (!llvm.ptr, i64) -> i1
              %got = arith.andi %pg0, %pg1 : i1
              %w0 = func.call @sb_valid(%buf) : (!llvm.ptr) -> i1
              %w1 = func.call @sb_valid(%b1) : (!llvm.ptr) -> i1
              %u0 = layout.load %buf, @superblock::@uuid : !llvm.ptr -> i64
              %u1 = layout.load %b1, @superblock::@uuid : !llvm.ptr -> i64
              %ue0 = arith.cmpi eq, %u0, %uuid : i64
              %ue1 = arith.cmpi eq, %u1, %uuid : i64
              %x0 = arith.andi %w0, %ue0 : i1
              %x1 = arith.andi %w1, %ue1 : i1
              %h0 = layout.load %buf, @superblock::@generation : !llvm.ptr -> i64
              %h1 = layout.load %b1, @superblock::@generation : !llvm.ptr -> i64
              %hge = arith.cmpi uge, %h0, %h1 : i64
              %nx1 = arith.xori %x1, %t : i1
              %q0a = arith.ori %nx1, %hge : i1
              %q0b = arith.andi %x0, %q0a : i1
              %pk = arith.select %q0b, %buf, %b1 : !llvm.ptr
              %anyx = arith.ori %x0, %x1 : i1
              %err0 = arith.select %anyx, %c0, %ebad : i64
              // The device went away between the size check and a read.
              %err = arith.select %got, %err0, %enodev : i64
              scf.yield %pk, %err : !llvm.ptr, i64
            } else {
              scf.yield %pick, %enodev : !llvm.ptr, i64
            }
            scf.yield %res#0, %res#1 : !llvm.ptr, i64
          } else {
            scf.yield %pick, %c0 : !llvm.ptr, i64
          }
          %selok = arith.cmpi eq, %sel#1, %c0 : i64
          %cap = llvm.call @blk_capacity(%dev) : (!llvm.ptr) -> i64
          %capb = arith.shrui %cap, %c3 : i64
          %fitd = arith.cmpi ule, %nblk, %capb : i64
          %nsok1 = arith.cmpi uge, %nsh, %c1 : i64
          %c8 = arith.constant 8 : i64
          %nsok2 = arith.cmpi ule, %nsh, %c8 : i64
          %geo0 = arith.andi %fitd, %nsok1 : i1
          %geo = arith.andi %geo0, %nsok2 : i1
          %r3 = scf.if %selok -> (i64) {
            %r4 = scf.if %geo -> (i64) {
              %nb2 = arith.subi %nblk, %c2 : i64
              %nseg = arith.shrui %nb2, %c10 : i64
              %s = func.call @st_create(%dev, %uuid, %nsh, %nblk, %nseg, %flags, %pmoff, %pmlen) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
              %null92 = llvm.mlir.zero : !llvm.ptr
              %nos = llvm.icmp "eq" %s, %null92 : !llvm.ptr
              %r5 = scf.if %nos -> (i64) {
                scf.yield %enomem : i64
              } else {
                %gen = layout.load %sel#0, @superblock::@generation : !llvm.ptr -> i64
                layout.store %gen, %s, @store::@generation : i64, !llvm.ptr
                %lt = layout.load %sel#0, @superblock::@time : !llvm.ptr -> i64
                layout.store %lt, %s, @store::@time_base : i64, !llvm.ptr
                %root = layout.load %sel#0, @superblock::@root : !llvm.ptr -> i64
                %rcs = layout.load %sel#0, @superblock::@root_csum : !llvm.ptr -> i64
                // FUA mode and the encryption key live in the live
                // superblock (with pmem metadata the disk holds a label).
                %lf = layout.load %sel#0, @superblock::@flags : !llvm.ptr -> i64
                %kfua = layout.constant @SB_FUA
                %kcr = layout.constant @SB_CRYPT
                %kmr = layout.constant @SB_MIRROR
                %kfc0 = arith.ori %kfua, %kcr : i64
                %kfc = arith.ori %kfc0, %kmr : i64
                %lfua = arith.andi %lf, %kfc : i64
                %sf = layout.load %s, @store::@flags : !llvm.ptr -> i64
                %sf2 = arith.ori %sf, %lfua : i64
                layout.store %sf2, %s, @store::@flags : i64, !llvm.ptr
                %c16k = arith.constant 16 : i64
                %kpa = layout.addr %sel#0, @superblock::@kdf_m : !llvm.ptr
                %kpb = layout.addr %s, @store::@kdf_m : !llvm.ptr
                %mk0 = llvm.call @memcpy(%kpb, %kpa, %c16k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                %ksa = layout.addr %sel#0, @superblock::@kdf_salt : !llvm.ptr
                %ksb = layout.addr %s, @store::@kdf_salt : !llvm.ptr
                %mk1 = llvm.call @memcpy(%ksb, %ksa, %c16k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                %kwa = layout.addr %sel#0, @superblock::@key_wrap : !llvm.ptr
                %kwb = layout.addr %s, @store::@key_wrap : !llvm.ptr
                %c64k = arith.constant 64 : i64
                %mk2 = llvm.call @memcpy(%kwb, %kwa, %c64k) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
                %mb = func.call @mount_body(%s, %root, %rcs) : (!llvm.ptr, i64, i64) -> i64
                %mok = arith.cmpi eq, %mb, %c0 : i64
                scf.if %mok {
                  func.call @apply_fua(%s) : (!llvm.ptr) -> ()
                  func.call @start_daemon(%s) : (!llvm.ptr) -> ()
                  llvm.store %s, %out : !llvm.ptr, !llvm.ptr
                } else {
                  func.call @st_destroy(%s) : (!llvm.ptr) -> ()
                }
                scf.yield %mb : i64
              }
              scf.yield %r5 : i64
            } else {
              scf.yield %einval : i64
            }
            scf.yield %r4 : i64
          } else {
            scf.yield %sel#1 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %enoent : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %rd : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %r1 : i64
    }
    return %r : i64
  }

  // ---- maintenance task ------------------------------------------------------
  // It works for the volume's maintenance job (store/codec.mlir), not for
  // the job that mounted the volume.
  // Maintenance task (spec §14.4, §41.9).  Every period it only decides
  // which background work is due (mjob_due: each kind's lock-free check
  // for queued work, so an idle volume starts no task and keeps idle CPUs
  // asleep, which the tickless tests need) and starts each due kind as a
  // task of its own (a fork/join group of the daemon, so the tasks inherit the
  // volume's maintenance job and its CPU accounting): snapshot sweeps,
  // partition batch deadlines, the periodic checkpoint, cleaning, the time
  // index, dictionary training, content-defined deduplication and the
  // tracing collection.  A kind still running from an earlier period is
  // not started again (@store::@mflight, claimed with a CAS), so a long
  // dictionary training or collection no longer delays cleaning, and the
  // kinds use idle CPUs side by side; each is itself parallel over shards
  // or extents.  Background compression still yields to an overloaded
  // system (core/resctl.mlir gating inside the jobs and the cleaning
  // threshold below).  The O(1) cache and controller ticks stay on the
  // daemon.  At stop the daemon waits for its running jobs.
  func.func private @daemon(%s: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c64 = arith.constant 64 : i64
    %period = arith.constant 20000000 : i64
    %pj = llvm.call @st_maint_enter(%s) : (!llvm.ptr) -> !llvm.ptr
    %nj = layout.constant @MJOBS
    %jsz = layout.size @shard_job
    %jb = arith.muli %nj, %jsz : i64
    %jobs = llvm.alloca %jb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %k = %c0 to %nj step %c1 : i64 {
      %jo = arith.muli %k, %jsz : i64
      %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      layout.store %s, %j, @shard_job::@sh : !llvm.ptr, !llvm.ptr
      layout.store %k, %j, @shard_job::@rc : i64, !llvm.ptr
    }
    %g = work.group_new
    scf.while : () -> () {
      %stop = layout.load %s, @store::@daemon_stop atomic acquire : !llvm.ptr -> i64
      %run = arith.cmpi eq, %stop, %c0 : i64
      scf.condition(%run)
    } do {
      %x = llvm.call @sleep_ns(%period) : (i64) -> i1
      %stop = layout.load %s, @store::@daemon_stop atomic acquire : !llvm.ptr -> i64
      %failed = func.call @st_failed(%s) : (!llvm.ptr) -> i64
      %ok0 = arith.cmpi eq, %stop, %c0 : i64
      %ok1 = arith.cmpi eq, %failed, %c0 : i64
      %ok = arith.andi %ok0, %ok1 : i1
      scf.if %ok {
        %n = layout.load %s, @store::@since_ckpt atomic acquire : !llvm.ptr -> i64
        %long = arith.cmpi sge, %n, %c64 : i64
        // Clean below 10% free segments; while the system is overloaded
        // (core/resctl.mlir) only below 5%, within the free-space reserve
        // (spec 5.5 "delay cleaning within its free-space reserve").
        %nf = layout.load %s, @store::@free_segs atomic acquire : !llvm.ptr -> i64
        %ns = layout.load %s, @store::@nsegs : !llvm.ptr -> i64
        %lvl = llvm.call @resctl_level() : () -> i64
        %busy = arith.cmpi ne, %lvl, %c0 : i64
        %c20 = arith.constant 20 : i64
        %mul = arith.select %busy, %c20, %c10 : i64
        %nf10 = arith.muli %nf, %mul : i64
        %low0 = arith.cmpi ult, %nf10, %ns : i64
        // The free-space summary (store/segalloc.mlir): a pass is only
        // worth running when the victim bins hold reclaimable bytes.
        %k4 = arith.constant 4 : i64
        %rb = llvm.call @st_segalloc_stat(%s, %k4) : (!llvm.ptr, i64) -> i64
        %some = arith.cmpi sgt, %rb, %c0 : i64
        %low = arith.andi %low0, %some : i1
        scf.for %k = %c0 to %nj step %c1 : i64 {
          %due = func.call @mjob_due(%s, %k, %long, %low) : (!llvm.ptr, i64, i1, i1) -> i1
          scf.if %due {
            %fp = layout.addr %s, @store::@mflight[%k] : !llvm.ptr
            %cl = llvm.cmpxchg %fp, %c0, %c1 acq_rel monotonic : !llvm.ptr, i64
            %won = llvm.extractvalue %cl[1] : !llvm.struct<(i64, i1)>
            scf.if %won {
              %jo = arith.muli %k, %jsz : i64
              %j = llvm.getelementptr %jobs[%jo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              work.group_spawn %g, @mjob(%j) batch
            }
          }
        }
        // A pressure shrink halved the chunk cache; it grows back once
        // pressure is gone (level 0, so level 1 is the hysteresis band).
        %pl = llvm.call @pressure_level() : () -> i64
        %calm = arith.cmpi eq, %pl, %c0 : i64
        scf.if %calm {
          %rc = llvm.call @cache_reset_capacity() : () -> i64
        }
        // The joint cache / compression / read-ahead / queue-depth
        // controller (store/ctl.mlir, spec §15.6).
        llvm.call @st_ctl_tick(%s) : (!llvm.ptr) -> ()
      }
      scf.yield
    }
    work.group_wait %g
    llvm.call @st_maint_exit(%s, %pj) : (!llvm.ptr, !llvm.ptr) -> ()
    return %c0 : i64
  }
  // Maintenance kind k has work this period: an O(shards) check without
  // locks (each kind re-checks under its locks), so an idle volume starts
  // no task and wakes no idle CPU.
  func.func private @mjob_due(%s: !llvm.ptr, %k: i64, %ckpt: i1, %clean: i1) -> i1 {
    %ki = arith.index_cast %k : i64 to index
    %r = scf.index_switch %ki -> i1
    case 0 {
      %x = llvm.call @st_reclaim_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    case 1 {
      %x = llvm.call @st_parts_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    case 2 {
      scf.yield %ckpt : i1
    }
    case 3 {
      scf.yield %clean : i1
    }
    case 4 {
      %x = llvm.call @st_lag_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    case 5 {
      %x = llvm.call @st_dict_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    case 6 {
      %x = llvm.call @st_cdc_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    default {
      %x = llvm.call @st_gc_pending(%s) : (!llvm.ptr) -> i1
      scf.yield %x : i1
    }
    return %r : i1
  }
  // One maintenance job (@shard_job: the volume and its @MJOB_* kind).
  func.func private @mjob(%j: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = layout.load %j, @shard_job::@sh : !llvm.ptr -> !llvm.ptr
    %k = layout.load %j, @shard_job::@rc : !llvm.ptr -> i64
    %ki = arith.index_cast %k : i64 to index
    scf.index_switch %ki
    case 0 {
      %r = llvm.call @store_reclaim(%s) : (!llvm.ptr) -> i64
      scf.yield
    }
    case 1 {
      // Partition edit lists past their batch deadline close
      // (store/partition.mlir).
      llvm.call @st_parts_tick(%s) : (!llvm.ptr) -> ()
      scf.yield
    }
    case 2 {
      %r = func.call @store_checkpoint(%s) : (!llvm.ptr) -> i64
      scf.yield
    }
    case 3 {
      %r = llvm.call @cleaner_pass(%s) : (!llvm.ptr) -> i64
      scf.yield
    }
    case 4 {
      // The time index catches up with the heads (store/lagidx.mlir), so
      // its change queues stay short.
      llvm.call @st_lag_drain(%s) : (!llvm.ptr) -> ()
      scf.yield
    }
    case 5 {
      // The first Zstandard dictionary, once enough cold data exists.
      llvm.call @st_dict_maint(%s) : (!llvm.ptr) -> ()
      scf.yield
    }
    case 6 {
      // Queued objects, once cold: content-defined deduplication.
      llvm.call @st_cdc_maint(%s) : (!llvm.ptr) -> ()
      scf.yield
    }
    default {
      // Tracing collection of managed objects (store/gc.mlir).
      llvm.call @st_gc_maint(%s) : (!llvm.ptr) -> ()
      scf.yield
    }
    %fp = layout.addr %s, @store::@mflight[%k] : !llvm.ptr
    llvm.store %c0, %fp atomic release {alignment = 8 : i64} : i64, !llvm.ptr
    return %c0 : i64
  }
  func.func private @start_daemon(%s: !llvm.ptr) {
    %t = work.spawn @daemon(%s) batch
    layout.store %t, %s, @store::@daemon : !llvm.ptr, !llvm.ptr
    return
  }
  func.func @store_unmount(%s: !llvm.ptr, %sync: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %d = llvm.mlir.addressof @st_default_store : !llvm.ptr
    %z = llvm.mlir.zero : !llvm.ptr
    %old = llvm.cmpxchg %d, %s, %z acq_rel monotonic : !llvm.ptr, !llvm.ptr
    %r = scf.if %sync -> (i64) {
      %x = data.durable %s
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    layout.store %c1, %s, @store::@daemon_stop atomic release : i64, !llvm.ptr
    %t = layout.load %s, @store::@daemon : !llvm.ptr -> !llvm.ptr
    %none = llvm.icmp "eq" %t, %z : !llvm.ptr
    scf.if %none {
    } else {
      %j = work.join %t
    }
    func.call @st_destroy(%s) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // ---- FUA mode (spec §13.3) ------------------------------------------------
  // virtio-blk has no per-request FUA; its equivalent is the writethrough
  // cache mode (io/blk.mlir, F_CONFIG_WCE): every completed write is
  // durable, so the commit's two FLUSH stages complete without device
  // commands and the record still goes out only after the data writes
  // completed.  Writethrough makes each write synchronous on the host,
  // so it is an explicit volume choice: superblock flags bit 1, written by
  // the next checkpoint and re-applied at mount (a device without
  // F_CONFIG_WCE keeps writeback and the bit is dropped).
  func.func private @apply_fua(%s: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %cm3 = arith.constant -3 : i64
    %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
    %b = arith.andi %f, %c2 : i64
    %on = arith.cmpi ne, %b, %c0 : i64
    scf.if %on {
      %dev = layout.load %s, @store::@dev : !llvm.ptr -> !llvm.ptr
      %r = llvm.call @blk_set_write_cache(%dev, %c0) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi ne, %r, %c0 : i64
      scf.if %bad {
        %f2 = arith.andi %f, %cm3 : i64
        layout.store %f2, %s, @store::@flags : i64, !llvm.ptr
      }
    }
    return
  }
  // on 1: writethrough (FUA-like writes), 0: writeback with FLUSH stages.
  // Durable once the checkpoint it runs returns.  0 | -EOPNOTSUPP | err.
  func.func @store_set_fua(%s: !llvm.ptr, %on: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %cm3 = arith.constant -3 : i64
    %dev = layout.load %s, @store::@dev : !llvm.ptr -> !llvm.ptr
    %ison = arith.cmpi ne, %on, %c0 : i64
    %wb = arith.select %ison, %c0, %c1 : i64
    %r = llvm.call @blk_set_write_cache(%dev, %wb) : (!llvm.ptr, i64) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %x = scf.if %ok -> (i64) {
      %f = layout.load %s, @store::@flags : !llvm.ptr -> i64
      %fon = arith.ori %f, %c2 : i64
      %foff = arith.andi %f, %cm3 : i64
      %nf = arith.select %ison, %fon, %foff : i64
      layout.store %nf, %s, @store::@flags : i64, !llvm.ptr
      %k = func.call @store_checkpoint(%s) : (!llvm.ptr) -> i64
      scf.yield %k : i64
    } else {
      scf.yield %r : i64
    }
    return %x : i64
  }
}
