// `obj` subcommands beyond apps/cmd_obj.mlir (which hands every word list
// it does not take to obj_more): range and cross-shard sharing, truncation.
//   obj clone <id> <shard>   a copy on another shard sharing id's extents
//                            (store/object.mlir obj_clone_to), committed
//   obj truncate <id> <size> set the size (shorter drops the bytes after
//                            it, longer reads as zeros), committed
//   obj clonerange <src> <soff> <dst> <doff> <len>   copy a byte range,
//                            sharing whole chunks when soff and doff agree
//                            modulo 64 KiB (obj_clone_range), committed
//   obj coll put <shard> <coll> <key> <id>   collection entry, committed
//   obj coll scan <shard> <coll> <lo> <hi> [<snap>]   the entries with
//                            lo <= key <= hi, live or as of a shard
//                            snapshot (store/collection.mlir coll_scan),
//                            in batches of 64, one `0x<key> 0x<id>` line each
//   obj snapshot shard <n>   a snapshot of one shard only (cheaper than
//                            the volume cut `obj snapshot`), committed
//   obj cache tinylfu|s3fifo|sieve   the chunk cache's replacement policy
//                            (store/cache.mlir cache_set_policy: W-TinyLFU,
//                            the default, S3-FIFO or SIEVE; the cache
//                            restarts empty)
//   obj crypt                encryption state (off | locked | unlocked)
//   obj crypt enable <pass>  encrypt every new extent under a random volume
//                            key wrapped by <pass> (store/crypt.mlir)
//   obj crypt unlock <pass> | lock   load or forget the volume key
//   obj mirror on|off        store every new extent twice (store_set_mirror)
//   obj scrub                verify every extent, repair from the other copy
//                            (store_scrub); prints the scrub counters
//   obj dict [train]         the current Zstandard dictionary id; train
//                            one now (store/dict.mlir)
//   obj mkdir <path> | ln <path> <id> | unlink <path> | mv <path> <path>
//                            the folder view (store/view.mlir): paths are
//                            names in directory collections
//   obj ls <path>            a directory's entries, `<name> 0x<id>` each
//   obj resolve <path>       the id a path names
//   obj bytype <type>        objects whose attribute "type" is <type>
//   obj since <seconds>      objects modified in the last <seconds>, oldest
//                            first (the time index), `0x<id> <mtime ns>`
//   obj pcoll put <coll> <key> <id> | get <coll> <key> | del <coll> <key>
//            | scan <coll> <lo> <hi>
//            | parts <coll> | split <coll> <p> | flush <coll> | load <coll>
//                            key-range partitioned collections
//                            (store/partition.mlir): put and del publish
//                            their batch before returning, scan prints
//                            `0x<key> 0x<id>` and `entries <n>`, parts
//                            `0x<lower bound> shard <n>` per partition,
//                            flush publishes the pending edits
//                            (`published <n>`), load bulk-loads the
//                            input's `<key> <id>` lines, keys ascending
//                            (`loaded <n>`)
//   obj cdc <id>             queue the object for background content-defined
//                            deduplication and run it now (store/cdc.mlir):
//                            `cdc: shared <n> bytes`
//   obj fua on|off           FUA mode (store_set_fua: the disk in
//                            writethrough mode, commits without FLUSH),
//                            persisted in the superblock
//   obj codec [<ns-per-KiB> | auto]   the write-path codec cost model
//                            (store/codec.mlir): chunks stored per codec,
//                            raw by cost, probes, encode CPU ns and the
//                            device ns per KiB in use; a number fixes the
//                            device cost, auto measures it again
// Numbers parse as decimal or 0x hex; ids print as 0x hex.  Anything else
// goes to obj_meta (apps/cmd_objm.mlir).
// Complexity: as the store calls.
module {
  llvm.mlir.global external constant @sh_usage_obj() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_clone("clone\00")
  llvm.mlir.global internal constant @s_truncate("truncate\00")
  llvm.mlir.global internal constant @s_clonerange("clonerange\00")
  llvm.mlir.global internal constant @e_clone("obj clone\00")
  llvm.mlir.global internal constant @e_truncate("obj truncate\00")
  llvm.mlir.global internal constant @e_clonerange("obj clonerange\00")
  llvm.mlir.global internal constant @m_clone("clone 0x\00")
  llvm.mlir.global internal constant @m_of(" of 0x\00")
  llvm.mlir.global internal constant @m_size("size \00")
  llvm.mlir.global internal constant @m_copied("copied \00")
  llvm.mlir.global internal constant @m_into(" bytes into 0x\00")
  llvm.mlir.global internal constant @s_coll("coll\00")
  llvm.mlir.global internal constant @s_fua("fua\00")
  llvm.mlir.global internal constant @s_mkdir("mkdir\00")
  llvm.mlir.global internal constant @s_pcoll("pcoll\00")
  llvm.mlir.global internal constant @s_cdc("cdc\00")
  llvm.mlir.global internal constant @e_cdc("obj cdc\00")
  llvm.mlir.global internal constant @m_cdc("cdc: shared \00")
  llvm.mlir.global internal constant @m_bytes(" bytes\00")
  llvm.mlir.global internal constant @s_parts("parts\00")
  llvm.mlir.global internal constant @s_split("split\00")
  llvm.mlir.global internal constant @s_get("get\00")
  llvm.mlir.global internal constant @s_del("del\00")
  llvm.mlir.global internal constant @e_pcoll("obj pcoll\00")
  llvm.mlir.global internal constant @m_pshard(" shard \00")
  llvm.mlir.global internal constant @m_parts("partitions \00")
  llvm.mlir.global internal constant @s_ln("ln\00")
  llvm.mlir.global internal constant @s_unlink("unlink\00")
  llvm.mlir.global internal constant @s_mv("mv\00")
  llvm.mlir.global internal constant @s_ls("ls\00")
  llvm.mlir.global internal constant @s_resolve("resolve\00")
  llvm.mlir.global internal constant @s_bytype("bytype\00")
  llvm.mlir.global internal constant @s_since("since\00")
  llvm.mlir.global internal constant @e_view("obj path\00")
  llvm.mlir.global internal constant @m_dirc("dir 0x\00")
  llvm.mlir.global internal constant @m_sp(" \00")
  llvm.mlir.global internal constant @s_dict("dict\00")
  llvm.mlir.global internal constant @s_train("train\00")
  llvm.mlir.global internal constant @e_dict("obj dict\00")
  llvm.mlir.global internal constant @m_dict("dictionary \00")
  llvm.mlir.global internal constant @s_codec("codec\00")
  llvm.mlir.global internal constant @s_auto("auto\00")
  llvm.mlir.global internal constant @e_codec("obj codec\00")
  llvm.mlir.global internal constant @m_cd_lz4("codec: lz4 \00")
  llvm.mlir.global internal constant @m_cd_hc(" lz4hc \00")
  llvm.mlir.global internal constant @m_cd_zstd(" zstd \00")
  llvm.mlir.global internal constant @m_cd_raw(" raw-by-cost \00")
  llvm.mlir.global internal constant @m_cd_probe(" probes \00")
  llvm.mlir.global internal constant @m_cd_cpu(" encode-ns \00")
  llvm.mlir.global internal constant @m_cd_dev(" device-ns/KiB \00")
  llvm.mlir.global internal constant @s_mirror("mirror\00")
  llvm.mlir.global internal constant @s_scrub("scrub\00")
  llvm.mlir.global internal constant @e_mirror("obj mirror\00")
  llvm.mlir.global internal constant @e_scrub("obj scrub\00")
  llvm.mlir.global internal constant @m_mir_on("mirror: on\0A\00")
  llvm.mlir.global internal constant @m_mir_off("mirror: off\0A\00")
  llvm.mlir.global internal constant @m_scrubbed("scrubbed \00")
  llvm.mlir.global internal constant @m_damaged(", damaged copies \00")
  llvm.mlir.global internal constant @m_rewritten(", rewritten \00")
  llvm.mlir.global internal constant @m_lost(", lost \00")
  llvm.mlir.global internal constant @s_crypt("crypt\00")
  llvm.mlir.global internal constant @s_enable("enable\00")
  llvm.mlir.global internal constant @s_unlock("unlock\00")
  llvm.mlir.global internal constant @s_lock("lock\00")
  llvm.mlir.global internal constant @e_crypt("obj crypt\00")
  llvm.mlir.global internal constant @m_coff("crypt: off\0A\00")
  llvm.mlir.global internal constant @m_clocked("crypt: locked\0A\00")
  llvm.mlir.global internal constant @m_cunlocked("crypt: unlocked\0A\00")
  llvm.mlir.global internal constant @s_cache("cache\00")
  llvm.mlir.global internal constant @s_s3fifo("s3fifo\00")
  llvm.mlir.global internal constant @s_sieve("sieve\00")
  llvm.mlir.global internal constant @s_tinylfu("tinylfu\00")
  llvm.mlir.global internal constant @e_cache("obj cache\00")
  llvm.mlir.global internal constant @m_pol_s3("cache policy s3fifo\0A\00")
  llvm.mlir.global internal constant @m_pol_sieve("cache policy sieve\0A\00")
  llvm.mlir.global internal constant @m_pol_tiny("cache policy tinylfu\0A\00")
  llvm.mlir.global internal constant @s_snapshot("snapshot\00")
  llvm.mlir.global internal constant @s_shard("shard\00")
  llvm.mlir.global internal constant @e_snapshot("obj snapshot\00")
  llvm.mlir.global internal constant @m_shsnap("shard snapshot 0x\00")
  llvm.mlir.global internal constant @s_on("on\00")
  llvm.mlir.global internal constant @s_off("off\00")
  llvm.mlir.global internal constant @e_fua("obj fua\00")
  llvm.mlir.global internal constant @m_wt("write cache: writethrough (FUA)\0A\00")
  llvm.mlir.global internal constant @m_wb("write cache: writeback (FLUSH)\0A\00")
  llvm.mlir.global internal constant @s_put("put\00")
  llvm.mlir.global internal constant @s_flush("flush\00")
  llvm.mlir.global internal constant @s_load("load\00")
  llvm.mlir.global internal constant @m_published("published \00")
  llvm.mlir.global internal constant @m_loaded("loaded \00")
  llvm.mlir.global internal constant @e_pload("obj pcoll load\00")
  llvm.mlir.global internal constant @s_scan("scan\00")
  llvm.mlir.global internal constant @e_coll("obj coll\00")
  llvm.mlir.global internal constant @m_hex0("0x\00")
  llvm.mlir.global internal constant @m_sphex(" 0x\00")
  llvm.mlir.global internal constant @m_entries("entries \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_xf(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_xf_state(!llvm.ptr) -> !llvm.ptr
  llvm.func @sh_lines(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_lines_end(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @pcoll_flush(!llvm.ptr, i64) -> i64
  llvm.func @pcoll_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_clone_to(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_truncate(!llvm.ptr, i64, i64) -> i64
  llvm.func @obj_clone_range(!llvm.ptr, i64, i64, i64, i64, i64) -> i64
  llvm.func @coll_put(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @store_set_fua(!llvm.ptr, i64) -> i64
  llvm.func @obj_cdc_mark(!llvm.ptr, i64) -> i64
  llvm.func @store_cdc_dedup(!llvm.ptr, i64) -> i64
  llvm.func @pcoll_put(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @pcoll_get(!llvm.ptr, i64, i64) -> i64
  llvm.func @pcoll_del(!llvm.ptr, i64, i64) -> i64
  llvm.func @pcoll_scan(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pcoll_parts(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pcoll_split(!llvm.ptr, i64, i64) -> i64
  llvm.func @view_mkdir(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_link(!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
  llvm.func @view_unlink(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_rename(!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @view_resolve(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @view_list(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @view_by_type(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @st_now(!llvm.ptr) -> i64
  llvm.func @store_dict_train(!llvm.ptr) -> i64
  llvm.func @store_dict_current(!llvm.ptr) -> i64
  llvm.func @store_set_codec_dev(!llvm.ptr, i64)
  llvm.func @store_set_mirror(!llvm.ptr, i64) -> i64
  llvm.func @store_scrub(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_crypt_enable(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_unlock(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @store_crypt_lock(!llvm.ptr)
  llvm.func @store_crypt_state(!llvm.ptr) -> i64
  llvm.func @cache_set_policy(i64) -> i64
  llvm.func @store_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @blk_attr(!llvm.ptr, i64) -> i64
  llvm.func @coll_scan(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @obj_meta(!llvm.ptr, !llvm.ptr) -> i64

  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %nl = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    return
  }
  // err < 0: the failure under msg; else commit shard (id >> 56) and
  // report through sh_fail on error.  0 | status.
  func.func private @finish(%ctx: !llvm.ptr, %st: !llvm.ptr, %msg: !llvm.ptr, %err: i64, %id: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c56 = arith.constant 56 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %msg, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %shard = arith.shrui %id, %c56 : i64
      %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
      %cbad = arith.cmpi slt, %c, %c0 : i64
      %x = scf.if %cbad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %msg, %c) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @do_clone_to(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = llvm.mlir.addressof @e_clone : !llvm.ptr
    %id, %e1 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %shard, %e2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %pe = arith.minsi %e1, %e2 : i64
    %pbad = arith.cmpi slt, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %nid = llvm.call @obj_clone_to(%st, %id, %shard) : (!llvm.ptr, i64, i64) -> i64
      %x = func.call @finish(%ctx, %st, %m, %nid, %nid) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m1 = llvm.mlir.addressof @m_clone : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_puthex(%ctx, %nid) : (!llvm.ptr, i64) -> i64
        %m2 = llvm.mlir.addressof @m_of : !llvm.ptr
        func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
        %b = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @do_truncate(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = llvm.mlir.addressof @e_truncate : !llvm.ptr
    %id, %e1 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %size, %e2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %pe = arith.minsi %e1, %e2 : i64
    %pbad = arith.cmpi slt, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %t = llvm.call @obj_truncate(%st, %id, %size) : (!llvm.ptr, i64, i64) -> i64
      %x = func.call @finish(%ctx, %st, %m, %t, %id) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m1 = llvm.mlir.addressof @m_size : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %size) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @do_clonerange(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %m = llvm.mlir.addressof @e_clonerange : !llvm.ptr
    %src, %e1 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %soff, %e2 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %dst, %e3 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %doff, %e4 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %len, %e5 = func.call @sh_arg_u64(%ctx, %c6) : (!llvm.ptr, i64) -> (i64, i64)
    %a1 = arith.minsi %e1, %e2 : i64
    %a2 = arith.minsi %e3, %e4 : i64
    %a3 = arith.minsi %a1, %a2 : i64
    %pe = arith.minsi %a3, %e5 : i64
    %pbad = arith.cmpi slt, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %t = llvm.call @obj_clone_range(%st, %src, %soff, %dst, %doff, %len) : (!llvm.ptr, i64, i64, i64, i64, i64) -> i64
      %x = func.call @finish(%ctx, %st, %m, %t, %dst) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m1 = llvm.mlir.addressof @m_copied : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %len) : (!llvm.ptr, i64) -> i64
        %m2 = llvm.mlir.addressof @m_into : !llvm.ptr
        func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
        %b = llvm.call @sh_puthex(%ctx, %dst) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    }
    return %r : i64
  }


  // obj coll put <shard> <coll> <key> <id>
  func.func private @do_coll_put(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c56 = arith.constant 56 : i64
    %m = llvm.mlir.addressof @e_coll : !llvm.ptr
    %shard, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %coll, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %key, %e3 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %id, %e4 = func.call @sh_arg_u64(%ctx, %c6) : (!llvm.ptr, i64) -> (i64, i64)
    %a1 = arith.minsi %e1, %e2 : i64
    %a2 = arith.minsi %e3, %e4 : i64
    %pe = arith.minsi %a1, %a2 : i64
    %pbad = arith.cmpi slt, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %p = llvm.call @coll_put(%st, %shard, %coll, %key, %id) : (!llvm.ptr, i64, i64, i64, i64) -> i64
      %hi = arith.shli %shard, %c56 : i64
      %x = func.call @finish(%ctx, %st, %m, %p, %hi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // obj coll scan <shard> <coll> <lo> <hi> [<snap>]
  func.func private @do_coll_scan(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %m = llvm.mlir.addressof @e_coll : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %shard, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %coll, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
    %lo, %e3 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
    %hi, %e4 = func.call @sh_arg_u64(%ctx, %c6) : (!llvm.ptr, i64) -> (i64, i64)
    %hassnap = arith.cmpi eq, %argc, %c8 : i64
    %sn:2 = scf.if %hassnap -> (i64, i64) {
      %v, %e = func.call @sh_arg_u64(%ctx, %c7) : (!llvm.ptr, i64) -> (i64, i64)
      scf.yield %v, %e : i64, i64
    } else {
      scf.yield %c0, %c0 : i64, i64
    }
    %a1 = arith.minsi %e1, %e2 : i64
    %a2 = arith.minsi %e3, %e4 : i64
    %a3 = arith.minsi %a1, %a2 : i64
    %pe = arith.minsi %a3, %sn#1 : i64
    %pbad = arith.cmpi slt, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %keys = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %oids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      // (next lo, entries printed, status: 1 more, 0 done, < 0 error)
      %res:3 = scf.while (%from = %lo, %tot = %c0, %go = %c1) : (i64, i64, i64) -> (i64, i64, i64) {
        %more = arith.cmpi eq, %go, %c1 : i64
        scf.condition(%more) %from, %tot, %go : i64, i64, i64
      } do {
      ^bb0(%f2: i64, %t2: i64, %g2: i64):
        %n = llvm.call @coll_scan(%st, %shard, %coll, %f2, %hi, %sn#0, %keys, %oids, %c64) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %nbad = arith.cmpi slt, %n, %c0 : i64
        %out:3 = scf.if %nbad -> (i64, i64, i64) {
          scf.yield %f2, %t2, %n : i64, i64, i64
        } else {
          scf.for %j = %c0 to %n step %c1 : i64 {
            %pk = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %k = llvm.load %pk : !llvm.ptr -> i64
            %po = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o = llvm.load %po : !llvm.ptr -> i64
            %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
            func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %k) : (!llvm.ptr, i64) -> i64
            %m1 = llvm.mlir.addressof @m_sphex : !llvm.ptr
            func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
            %b = llvm.call @sh_puthex(%ctx, %o) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          %full = arith.cmpi eq, %n, %c64 : i64
          %c63 = arith.constant 63 : i64
          %pl = llvm.getelementptr %keys[%c63] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %lastk = llvm.load %pl : !llvm.ptr -> i64
          %next = arith.addi %lastk, %c1 : i64
          // A full batch ending at hi (or at 2^64 - 1) is the last one.
          %athi = arith.cmpi uge, %lastk, %hi : i64
          %more0 = arith.cmpi ne, %next, %c0 : i64
          %more1 = arith.andi %full, %more0 : i1
          %t = arith.constant true
          %notend = arith.xori %athi, %t : i1
          %more = arith.andi %more1, %notend : i1
          %g3 = arith.extui %more : i1 to i64
          %t3 = arith.addi %t2, %n : i64
          scf.yield %next, %t3, %g3 : i64, i64, i64
        }
        scf.yield %out#0, %out#1, %out#2 : i64, i64, i64
      }
      %bad = arith.cmpi slt, %res#2, %c0 : i64
      %x = scf.if %bad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %res#2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %me = llvm.mlir.addressof @m_entries : !llvm.ptr
        func.call @str(%ctx, %me) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_putu(%ctx, %res#1) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }


  // obj fua on|off
  func.func private @do_fua(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_fua : !llvm.ptr
    %son = llvm.mlir.addressof @s_on : !llvm.ptr
    %soff = llvm.mlir.addressof @s_off : !llvm.ptr
    %ison = llvm.call @sh_arg_is(%ctx, %c2, %son) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isoff = llvm.call @sh_arg_is(%ctx, %c2, %soff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %either = arith.ori %ison, %isoff : i1
    %r = scf.if %either -> (i64) {
      %on = arith.extui %ison : i1 to i64
      %x = llvm.call @store_set_fua(%st, %on) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %y = scf.if %bad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %dev = layout.load %st, @store::@dev : !llvm.ptr -> !llvm.ptr
        %kwb = arith.constant 7 : i64
        %wc = llvm.call @blk_attr(%dev, %kwb) : (!llvm.ptr, i64) -> i64
        %isw = arith.cmpi eq, %wc, %c0 : i64
        %mwt = llvm.mlir.addressof @m_wt : !llvm.ptr
        %mwb = llvm.mlir.addressof @m_wb : !llvm.ptr
        %msg = llvm.select %isw, %mwt, %mwb : i1, !llvm.ptr
        func.call @str(%ctx, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %y : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }


  // obj snapshot shard <n>
  func.func private @do_shard_snapshot(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c3 = arith.constant 3 : i64
    %c56 = arith.constant 56 : i64
    %m = llvm.mlir.addressof @e_snapshot : !llvm.ptr
    %shard, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %pbad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %sn = llvm.call @store_snapshot(%st, %shard) : (!llvm.ptr, i64) -> i64
      %hi = arith.shli %shard, %c56 : i64
      %x = func.call @finish(%ctx, %st, %m, %sn, %hi) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64) -> i64
      %ok = arith.cmpi eq, %x, %c0 : i64
      scf.if %ok {
        %m1 = llvm.mlir.addressof @m_shsnap : !llvm.ptr
        func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_puthex(%ctx, %sn) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      scf.yield %x : i64
    }
    return %r : i64
  }


  // obj cache tinylfu|s3fifo|sieve
  func.func private @do_cache(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_cache : !llvm.ptr
    %ss3 = llvm.mlir.addressof @s_s3fifo : !llvm.ptr
    %ssv = llvm.mlir.addressof @s_sieve : !llvm.ptr
    %stl = llvm.mlir.addressof @s_tinylfu : !llvm.ptr
    %is3 = llvm.call @sh_arg_is(%ctx, %c2, %ss3) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isv = llvm.call @sh_arg_is(%ctx, %c2, %ssv) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ist = llvm.call @sh_arg_is(%ctx, %c2, %stl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e0 = arith.ori %is3, %isv : i1
    %either = arith.ori %e0, %ist : i1
    %r = scf.if %either -> (i64) {
      %kv = layout.constant @CACHE_SIEVE
      %ks = layout.constant @CACHE_S3FIFO
      %kt = layout.constant @CACHE_TINYLFU
      %p0 = arith.select %isv, %kv, %ks : i64
      %pol = arith.select %ist, %kt, %p0 : i64
      %x = llvm.call @cache_set_policy(%pol) : (i64) -> i64
      %bad = arith.cmpi slt, %x, %c0 : i64
      %y = scf.if %bad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %m1 = llvm.mlir.addressof @m_pol_s3 : !llvm.ptr
        %m2 = llvm.mlir.addressof @m_pol_sieve : !llvm.ptr
        %m3 = llvm.mlir.addressof @m_pol_tiny : !llvm.ptr
        %msg0 = llvm.select %isv, %m2, %m1 : i1, !llvm.ptr
        %msg = llvm.select %ist, %m3, %msg0 : i1, !llvm.ptr
        func.call @str(%ctx, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %y : i64
    } else {
      %f = llvm.call @sh_fail(%ctx, %m, %einval) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }


  // obj crypt [enable <pass> | unlock <pass> | lock]; prints the state.
  func.func private @do_crypt(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_crypt : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sen = llvm.mlir.addressof @s_enable : !llvm.ptr
    %sun = llvm.mlir.addressof @s_unlock : !llvm.ptr
    %slo = llvm.mlir.addressof @s_lock : !llvm.ptr
    %isen = llvm.call @sh_arg_is(%ctx, %c2, %sen) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isun = llvm.call @sh_arg_is(%ctx, %c2, %sun) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %islo = llvm.call @sh_arg_is(%ctx, %c2, %slo) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %two = arith.cmpi eq, %argc, %c2 : i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %pa = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
    %pl = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
    %o1 = arith.andi %isen, %four : i1
    %o2 = arith.andi %isun, %four : i1
    %o3 = arith.andi %islo, %three : i1
    %op1 = arith.select %o1, %c1, %c0 : i64
    %op2 = arith.select %o2, %c2, %op1 : i64
    %op = arith.select %o3, %c3, %op2 : i64
    %none = arith.cmpi eq, %op, %c0 : i64
    %valid = arith.ori %two, %o1 : i1
    %v2 = arith.ori %valid, %o2 : i1
    %v3 = arith.ori %v2, %o3 : i1
    %opi = arith.index_cast %op : i64 to index
    %x = scf.index_switch %opi -> i64
    case 1 {
      %y = llvm.call @store_crypt_enable(%st, %pa, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    }
    case 2 {
      %y = llvm.call @store_crypt_unlock(%st, %pa, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %y : i64
    }
    case 3 {
      llvm.call @store_crypt_lock(%st) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    default {
      %y = arith.select %v3, %c0, %einval : i64
      scf.yield %y : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %state = llvm.call @store_crypt_state(%st) : (!llvm.ptr) -> i64
      %m0 = llvm.mlir.addressof @m_coff : !llvm.ptr
      %m1 = llvm.mlir.addressof @m_clocked : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_cunlocked : !llvm.ptr
      %is1 = arith.cmpi eq, %state, %c1 : i64
      %is2 = arith.cmpi eq, %state, %c2 : i64
      %ma = llvm.select %is1, %m1, %m0 : i1, !llvm.ptr
      %mb = llvm.select %is2, %m2, %ma : i1, !llvm.ptr
      func.call @str(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // obj mirror on|off
  func.func private @do_mirror(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_mirror : !llvm.ptr
    %son = llvm.mlir.addressof @s_on : !llvm.ptr
    %soff = llvm.mlir.addressof @s_off : !llvm.ptr
    %ison = llvm.call @sh_arg_is(%ctx, %c2, %son) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isoff = llvm.call @sh_arg_is(%ctx, %c2, %soff) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %either = arith.ori %ison, %isoff : i1
    %x = scf.if %either -> (i64) {
      %on = arith.extui %ison : i1 to i64
      %y = llvm.call @store_set_mirror(%st, %on) : (!llvm.ptr, i64) -> i64
      scf.yield %y : i64
    } else {
      scf.yield %einval : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %m1 = llvm.mlir.addressof @m_mir_on : !llvm.ptr
      %m2 = llvm.mlir.addressof @m_mir_off : !llvm.ptr
      %msg = llvm.select %ison, %m1, %m2 : i1, !llvm.ptr
      func.call @str(%ctx, %msg) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // obj scrub
  func.func private @do_scrub(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @e_scrub : !llvm.ptr
    %x = llvm.call @store_scrub(%st) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %k22 = arith.constant 22 : i64
      %k23 = arith.constant 23 : i64
      %k24 = arith.constant 24 : i64
      %k25 = arith.constant 25 : i64
      %v22 = llvm.call @store_stat(%st, %k22) : (!llvm.ptr, i64) -> i64
      %v23 = llvm.call @store_stat(%st, %k23) : (!llvm.ptr, i64) -> i64
      %v24 = llvm.call @store_stat(%st, %k24) : (!llvm.ptr, i64) -> i64
      %v25 = llvm.call @store_stat(%st, %k25) : (!llvm.ptr, i64) -> i64
      %m1 = llvm.mlir.addressof @m_scrubbed : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_putu(%ctx, %v22) : (!llvm.ptr, i64) -> i64
      %m2 = llvm.mlir.addressof @m_damaged : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      %b = llvm.call @sh_putu(%ctx, %v23) : (!llvm.ptr, i64) -> i64
      %m3 = llvm.mlir.addressof @m_rewritten : !llvm.ptr
      func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
      %c = llvm.call @sh_putu(%ctx, %v24) : (!llvm.ptr, i64) -> i64
      %m4 = llvm.mlir.addressof @m_lost : !llvm.ptr
      func.call @str(%ctx, %m4) : (!llvm.ptr, !llvm.ptr) -> ()
      %d = llvm.call @sh_putu(%ctx, %v25) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // obj dict [train]
  func.func private @do_dict(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = llvm.mlir.addressof @e_dict : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %str = llvm.mlir.addressof @s_train : !llvm.ptr
    %istr = llvm.call @sh_arg_is(%ctx, %c2, %str) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %train = arith.andi %istr, %three : i1
    %x = scf.if %train -> (i64) {
      %y = llvm.call @store_dict_train(%st) : (!llvm.ptr) -> i64
      scf.yield %y : i64
    } else {
      %y = llvm.call @store_dict_current(%st) : (!llvm.ptr) -> i64
      scf.yield %y : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %m1 = llvm.mlir.addressof @m_dict : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_putu(%ctx, %x) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // ---- codec cost model ----------------------------------------------------
  // obj codec [<ns-per-KiB> | auto]: set the device cost, then print the
  // model's counters (store_stat 27-33).
  func.func private @do_codec(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %m = llvm.mlir.addressof @e_codec : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %set = arith.cmpi eq, %argc, %c3 : i64
    %sa = llvm.mlir.addressof @s_auto : !llvm.ptr
    %auto = llvm.call @sh_arg_is(%ctx, %c2, %sa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e = scf.if %set -> (i64) {
      %v:2 = scf.if %auto -> (i64, i64) {
        scf.yield %c0, %c0 : i64, i64
      } else {
        %n:2 = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
        scf.yield %n#0, %n#1 : i64, i64
      }
      %ok = arith.cmpi eq, %v#1, %c0 : i64
      scf.if %ok {
        llvm.call @store_set_codec_dev(%st, %v#0) : (!llvm.ptr, i64) -> ()
      }
      scf.yield %v#1 : i64
    } else {
      scf.yield %c0 : i64
    }
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %l0 = llvm.mlir.addressof @m_cd_lz4 : !llvm.ptr
      %l1 = llvm.mlir.addressof @m_cd_hc : !llvm.ptr
      %l2 = llvm.mlir.addressof @m_cd_zstd : !llvm.ptr
      %l3 = llvm.mlir.addressof @m_cd_raw : !llvm.ptr
      %l4 = llvm.mlir.addressof @m_cd_probe : !llvm.ptr
      %l5 = llvm.mlir.addressof @m_cd_cpu : !llvm.ptr
      %l6 = llvm.mlir.addressof @m_cd_dev : !llvm.ptr
      %k27 = arith.constant 27 : i64
      %k28 = arith.constant 28 : i64
      %k29 = arith.constant 29 : i64
      %k30 = arith.constant 30 : i64
      %k31 = arith.constant 31 : i64
      %k32 = arith.constant 32 : i64
      %k33 = arith.constant 33 : i64
      func.call @codec_kv(%ctx, %st, %l0, %k27) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l1, %k28) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l2, %k29) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l3, %k30) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l4, %k31) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l5, %k32) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @codec_kv(%ctx, %st, %l6, %k33) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // label then store_stat(k).
  func.func private @codec_kv(%ctx: !llvm.ptr, %st: !llvm.ptr, %label: !llvm.ptr, %k: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    %v = llvm.call @store_stat(%st, %k) : (!llvm.ptr, i64) -> i64
    %a = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }

  // ---- content-defined deduplication ----------------------------------------
  func.func private @do_cdc(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %m = llvm.mlir.addressof @e_cdc : !llvm.ptr
    %id, %e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
    %eok = arith.cmpi eq, %e, %c0 : i64
    %x = scf.if %eok -> (i64) {
      %k = llvm.call @obj_cdc_mark(%st, %id) : (!llvm.ptr, i64) -> i64
      %kok = arith.cmpi eq, %k, %c0 : i64
      %y = scf.if %kok -> (i64) {
        %n = llvm.call @store_cdc_dedup(%st, %id) : (!llvm.ptr, i64) -> i64
        scf.yield %n : i64
      } else {
        scf.yield %k : i64
      }
      scf.yield %y : i64
    } else {
      scf.yield %e : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %m1 = llvm.mlir.addressof @m_cdc : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_putu(%ctx, %x) : (!llvm.ptr, i64) -> i64
      %m2 = llvm.mlir.addressof @m_bytes : !llvm.ptr
      func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // ---- partitioned collections ---------------------------------------------
  func.func private @do_pcoll(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %m = llvm.mlir.addressof @e_pcoll : !llvm.ptr
    %null0 = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %wput = llvm.mlir.addressof @s_put : !llvm.ptr
    %wget = llvm.mlir.addressof @s_get : !llvm.ptr
    %wscan = llvm.mlir.addressof @s_scan : !llvm.ptr
    %wparts = llvm.mlir.addressof @s_parts : !llvm.ptr
    %wsplit = llvm.mlir.addressof @s_split : !llvm.ptr
    %iput = llvm.call @sh_arg_is(%ctx, %c2, %wput) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iget = llvm.call @sh_arg_is(%ctx, %c2, %wget) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iscan = llvm.call @sh_arg_is(%ctx, %c2, %wscan) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iparts = llvm.call @sh_arg_is(%ctx, %c2, %wparts) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isplit = llvm.call @sh_arg_is(%ctx, %c2, %wsplit) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %wdel = llvm.mlir.addressof @s_del : !llvm.ptr
    %idel = llvm.call @sh_arg_is(%ctx, %c2, %wdel) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %wflush = llvm.mlir.addressof @s_flush : !llvm.ptr
    %iflush = llvm.call @sh_arg_is(%ctx, %c2, %wflush) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %wload = llvm.mlir.addressof @s_load : !llvm.ptr
    %iload = llvm.call @sh_arg_is(%ctx, %c2, %wload) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %a6 = arith.cmpi eq, %argc, %c6 : i64
    %a5 = arith.cmpi eq, %argc, %c5 : i64
    %a4 = arith.cmpi eq, %argc, %c4 : i64
    %kput = arith.andi %iput, %a6 : i1
    %kget = arith.andi %iget, %a5 : i1
    %kscan = arith.andi %iscan, %a6 : i1
    %kparts = arith.andi %iparts, %a4 : i1
    %ksplit = arith.andi %isplit, %a5 : i1
    %o1 = arith.select %kget, %c2, %c0 : i64
    %o2 = arith.select %kscan, %c3, %o1 : i64
    %o3 = arith.select %kparts, %c4, %o2 : i64
    %o4 = arith.select %ksplit, %c5, %o3 : i64
    %o5 = arith.select %kput, %c1, %o4 : i64
    %kdel = arith.andi %idel, %a5 : i1
    %c6d = arith.constant 6 : i64
    %o6 = arith.select %kdel, %c6d, %o5 : i64
    %kflush = arith.andi %iflush, %a4 : i1
    %c7d = arith.constant 7 : i64
    %o7 = arith.select %kflush, %c7d, %o6 : i64
    %kload = arith.andi %iload, %a4 : i1
    %c8d = arith.constant 8 : i64
    %op = arith.select %kload, %c8d, %o7 : i64
    %coll, %e1 = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
    %badc = arith.cmpi slt, %e1, %c0 : i64
    %einval = arith.constant -22 : i64
    %noop = arith.cmpi eq, %op, %c0 : i64
    %pre = arith.select %noop, %einval, %e1 : i64
    %prebad = arith.cmpi slt, %pre, %c0 : i64
    %x = scf.if %prebad -> (i64) {
      scf.yield %pre : i64
    } else {
      %opi = arith.index_cast %op : i64 to index
      %y = scf.index_switch %opi -> i64
      case 1 {
        %key, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %id, %e3 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
        %e = arith.minsi %e2, %e3 : i64
        %eok = arith.cmpi eq, %e, %c0 : i64
        %z = scf.if %eok -> (i64) {
          // A shell command is a completion point: the edit's batch is
          // published before the command returns.
          %p = llvm.call @pcoll_put(%st, %coll, %key, %id) : (!llvm.ptr, i64, i64, i64) -> i64
          %pf = func.call @published(%st, %coll, %p) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %pf : i64
        } else {
          scf.yield %e : i64
        }
        scf.yield %z : i64
      }
      case 2 {
        %key, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %eok = arith.cmpi eq, %e2, %c0 : i64
        %z = scf.if %eok -> (i64) {
          %g = llvm.call @pcoll_get(%st, %coll, %key) : (!llvm.ptr, i64, i64) -> i64
          %gok = arith.cmpi sge, %g, %c0 : i64
          scf.if %gok {
            %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
            func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %g) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          %w = arith.select %gok, %c0, %g : i64
          scf.yield %w : i64
        } else {
          scf.yield %e2 : i64
        }
        scf.yield %z : i64
      }
      case 3 {
        %lo, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %hi, %e3 = func.call @sh_arg_u64(%ctx, %c5) : (!llvm.ptr, i64) -> (i64, i64)
        %e = arith.minsi %e2, %e3 : i64
        %eok = arith.cmpi eq, %e, %c0 : i64
        %z = scf.if %eok -> (i64) {
          %keys = llvm.alloca %c256 x i64 : (i64) -> !llvm.ptr
          %oids = llvm.alloca %c256 x i64 : (i64) -> !llvm.ptr
          %n = llvm.call @pcoll_scan(%st, %coll, %lo, %hi, %keys, %oids, %c256) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %nok = arith.cmpi sge, %n, %c0 : i64
          scf.if %nok {
            scf.for %j = %c0 to %n step %c1 : i64 {
              %pk = llvm.getelementptr %keys[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %k = llvm.load %pk : !llvm.ptr -> i64
              %po = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %o = llvm.load %po : !llvm.ptr -> i64
              %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
              func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
              %a = llvm.call @sh_puthex(%ctx, %k) : (!llvm.ptr, i64) -> i64
              %m1 = llvm.mlir.addressof @m_sphex : !llvm.ptr
              func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
              %b = llvm.call @sh_puthex(%ctx, %o) : (!llvm.ptr, i64) -> i64
              func.call @nl(%ctx) : (!llvm.ptr) -> ()
            }
            %me = llvm.mlir.addressof @m_entries : !llvm.ptr
            func.call @str(%ctx, %me) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          %w = arith.select %nok, %c0, %n : i64
          scf.yield %w : i64
        } else {
          scf.yield %e : i64
        }
        scf.yield %z : i64
      }
      case 6 {
        %key, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %eok = arith.cmpi eq, %e2, %c0 : i64
        %z = scf.if %eok -> (i64) {
          %d = llvm.call @pcoll_del(%st, %coll, %key) : (!llvm.ptr, i64, i64) -> i64
          %df = func.call @published(%st, %coll, %d) : (!llvm.ptr, i64, i64) -> i64
          scf.yield %df : i64
        } else {
          scf.yield %e2 : i64
        }
        scf.yield %z : i64
      }
      case 7 {
        %n = llvm.call @pcoll_flush(%st, %coll) : (!llvm.ptr, i64) -> i64
        %nok = arith.cmpi sge, %n, %c0 : i64
        scf.if %nok {
          %mp = llvm.mlir.addressof @m_published : !llvm.ptr
          func.call @str(%ctx, %mp) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %w = arith.select %nok, %c0, %n : i64
        scf.yield %w : i64
      }
      case 8 {
        // "<key> <id>" lines from the input, keys ascending: one bulk load.
        %lsz = layout.size @pload_cx
        %lx = llvm.call @alloc_zeroed(%lsz) : (i64) -> !llvm.ptr
        %nolx = llvm.icmp "eq" %lx, %null0 : !llvm.ptr
        %w = scf.if %nolx -> (i64) {
          %enomem = arith.constant -12 : i64
          scf.yield %enomem : i64
        } else {
          layout.store %st, %lx, @pload_cx::@st : !llvm.ptr, !llvm.ptr
          layout.store %coll, %lx, @pload_cx::@coll : i64, !llvm.ptr
          %step = work.fn_addr @pload_step
          %end = work.fn_addr @pload_end
          %v = llvm.call @sh_xf(%ctx, %step, %end, %lx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %v : i64
        }
        scf.yield %w : i64
      }
      case 4 {
        %los = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
        %shs = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
        %n = llvm.call @pcoll_parts(%st, %coll, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
        %nok = arith.cmpi sge, %n, %c0 : i64
        scf.if %nok {
          scf.for %j = %c0 to %n step %c1 : i64 {
            %pl = llvm.getelementptr %los[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %l = llvm.load %pl : !llvm.ptr -> i64
            %ps = llvm.getelementptr %shs[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %sh = llvm.load %ps : !llvm.ptr -> i64
            %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
            func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %l) : (!llvm.ptr, i64) -> i64
            %m1 = llvm.mlir.addressof @m_pshard : !llvm.ptr
            func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
            %b = llvm.call @sh_putu(%ctx, %sh) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
        }
        %w = arith.select %nok, %c0, %n : i64
        scf.yield %w : i64
      }
      default {
        %p, %e2 = func.call @sh_arg_u64(%ctx, %c4) : (!llvm.ptr, i64) -> (i64, i64)
        %eok = arith.cmpi eq, %e2, %c0 : i64
        %z = scf.if %eok -> (i64) {
          %sp = llvm.call @pcoll_split(%st, %coll, %p) : (!llvm.ptr, i64, i64) -> i64
          %los = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
          %shs = llvm.alloca %c32 x i64 : (i64) -> !llvm.ptr
          %n = llvm.call @pcoll_parts(%st, %coll, %los, %shs, %c32) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
          %sok = arith.cmpi eq, %sp, %c0 : i64
          scf.if %sok {
            %m1 = llvm.mlir.addressof @m_parts : !llvm.ptr
            func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          scf.yield %sp : i64
        } else {
          scf.yield %e2 : i64
        }
        scf.yield %z : i64
      }
      scf.yield %y : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The result of an edit once its batch is published: the edit's error,
  // else pcoll_flush's.
  func.func private @published(%st: !llvm.ptr, %coll: i64, %e: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      scf.yield %e : i64
    } else {
      %f = llvm.call @pcoll_flush(%st, %coll) : (!llvm.ptr, i64) -> i64
      %fb = arith.cmpi slt, %f, %c0 : i64
      %x = arith.select %fb, %f, %c0 : i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // obj pcoll load: one "<key> <id>" input line into the context (keys and
  // ids doubling from 256); a malformed line or no memory sets the error.
  func.func private @pload_line(%cx: !llvm.ptr, %ctx: !llvm.ptr, %line: !llvm.ptr, %len: i64, %kind: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %sp = arith.constant 32 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %err0 = layout.load %cx, @pload_cx::@err : !llvm.ptr -> i64
    %fine = arith.cmpi eq, %err0, %c0 : i64
    %empty = arith.cmpi eq, %len, %c0 : i64
    %t = arith.constant true
    %nempty = arith.xori %empty, %t : i1
    %go = arith.andi %fine, %nempty : i1
    scf.if %go {
      // The first space splits the two numbers.
      %at = scf.while (%i = %c0) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %len : i64
        %more = scf.if %in -> (i1) {
          %p = llvm.getelementptr %line[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %b = llvm.load %p : !llvm.ptr -> i8
          %ns = arith.cmpi ne, %b, %sp : i8
          scf.yield %ns : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%more) %i : i64
      } do {
      ^bb0(%i2: i64):
        %i3 = arith.addi %i2, %c1 : i64
        scf.yield %i3 : i64
      }
      %kv = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %iv = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %e1 = llvm.call @sh_parse_u64(%line, %at, %kv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %a1 = arith.addi %at, %c1 : i64
      %a1c = arith.minui %a1, %len : i64
      %rest = llvm.getelementptr %line[%a1c] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %rl = arith.subi %len, %a1c : i64
      %e2 = llvm.call @sh_parse_u64(%rest, %rl, %iv) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %e12 = arith.minsi %e1, %e2 : i64
      %ok = arith.cmpi eq, %e12, %c0 : i64
      scf.if %ok {
        %n = layout.load %cx, @pload_cx::@n : !llvm.ptr -> i64
        %cap = layout.load %cx, @pload_cx::@cap : !llvm.ptr -> i64
        %full = arith.cmpi eq, %n, %cap : i64
        %room = scf.if %full -> (i1) {
          %dbl = arith.muli %cap, %c2 : i64
          %ncap = arith.maxui %dbl, %c256 : i64
          %bytes = arith.muli %ncap, %c8 : i64
          %nk = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
          %no = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
          %bk = llvm.icmp "eq" %nk, %null : !llvm.ptr
          %bo = llvm.icmp "eq" %no, %null : !llvm.ptr
          %bad = arith.ori %bk, %bo : i1
          %okm = arith.xori %bad, %t : i1
          %ok2 = scf.if %bad -> (i1) {
            scf.if %bk {
            } else {
              llvm.call @free(%nk) : (!llvm.ptr) -> ()
            }
            scf.if %bo {
            } else {
              llvm.call @free(%no) : (!llvm.ptr) -> ()
            }
            layout.store %enomem, %cx, @pload_cx::@err : i64, !llvm.ptr
            %f = arith.constant false
            scf.yield %f : i1
          } else {
            %ok3 = arith.constant true
            %used = arith.muli %n, %c8 : i64
            %ok0 = layout.load %cx, @pload_cx::@keys : !llvm.ptr -> !llvm.ptr
            %oo0 = layout.load %cx, @pload_cx::@oids : !llvm.ptr -> !llvm.ptr
            %has = llvm.icmp "ne" %ok0, %null : !llvm.ptr
            scf.if %has {
              %m1 = llvm.call @memcpy(%nk, %ok0, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              %m2 = llvm.call @memcpy(%no, %oo0, %used) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
              llvm.call @free(%ok0) : (!llvm.ptr) -> ()
              llvm.call @free(%oo0) : (!llvm.ptr) -> ()
            }
            layout.store %nk, %cx, @pload_cx::@keys : !llvm.ptr, !llvm.ptr
            layout.store %no, %cx, @pload_cx::@oids : !llvm.ptr, !llvm.ptr
            layout.store %ncap, %cx, @pload_cx::@cap : i64, !llvm.ptr
            scf.yield %ok3 : i1
          }
          scf.yield %ok2 : i1
        } else {
          scf.yield %t : i1
        }
        scf.if %room {
          %ks = layout.load %cx, @pload_cx::@keys : !llvm.ptr -> !llvm.ptr
          %os = layout.load %cx, @pload_cx::@oids : !llvm.ptr -> !llvm.ptr
          %kp = llvm.getelementptr %ks[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %op = llvm.getelementptr %os[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %k = llvm.load %kv : !llvm.ptr -> i64
          %o = llvm.load %iv : !llvm.ptr -> i64
          llvm.store %k, %kp : i64, !llvm.ptr
          llvm.store %o, %op : i64, !llvm.ptr
          %n1 = arith.addi %n, %c1 : i64
          layout.store %n1, %cx, @pload_cx::@n : i64, !llvm.ptr
        }
      } else {
        layout.store %einval, %cx, @pload_cx::@err : i64, !llvm.ptr
      }
    }
    return %c0 : i64
  }
  func.func private @pload_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %cx = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @pload_line
    %r = llvm.call @sh_lines(%ctx, %type, %data, %n, %fn, %cx) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  func.func private @pload_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cx = llvm.call @sh_xf_state(%ctx) : (!llvm.ptr) -> !llvm.ptr
    %fn = work.fn_addr @pload_line
    %le = llvm.call @sh_lines_end(%ctx, %fn, %cx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %err = layout.load %cx, @pload_cx::@err : !llvm.ptr -> i64
    %st = layout.load %cx, @pload_cx::@st : !llvm.ptr -> !llvm.ptr
    %coll = layout.load %cx, @pload_cx::@coll : !llvm.ptr -> i64
    %ks = layout.load %cx, @pload_cx::@keys : !llvm.ptr -> !llvm.ptr
    %os = layout.load %cx, @pload_cx::@oids : !llvm.ptr -> !llvm.ptr
    %n = layout.load %cx, @pload_cx::@n : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %x = scf.if %ok -> (i64) {
      %l = llvm.call @pcoll_load(%st, %coll, %ks, %os, %n) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %l : i64
    } else {
      scf.yield %err : i64
    }
    %has = llvm.icmp "ne" %ks, %null : !llvm.ptr
    scf.if %has {
      llvm.call @free(%ks) : (!llvm.ptr) -> ()
      llvm.call @free(%os) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%cx) : (!llvm.ptr) -> ()
    %good = arith.cmpi sge, %x, %c0 : i64
    %r = scf.if %good -> (i64) {
      %ml = llvm.mlir.addressof @m_loaded : !llvm.ptr
      func.call @str(%ctx, %ml) : (!llvm.ptr, !llvm.ptr) -> ()
      %a = llvm.call @sh_putu(%ctx, %x) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    } else {
      %m = llvm.mlir.addressof @e_pload : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    }
    return %r : i64
  }

  // ---- folder, type and time views -----------------------------------------
  // Splits word i (a path) into (parent directory id | err, base ptr, base
  // length): the parent resolved, the last component returned.
  func.func private @split(%ctx: !llvm.ptr, %st: !llvm.ptr, %i: i64) -> (i64, !llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %slash = arith.constant 47 : i8
    %p = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %n = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %last = scf.for %j = %c0 to %n step %c1 iter_args(%l = %cm1) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %q : !llvm.ptr -> i8
      %is = arith.cmpi eq, %ch, %slash : i8
      %l2 = arith.select %is, %j, %l : i64
      scf.yield %l2 : i64
    }
    %has = arith.cmpi sge, %last, %c0 : i64
    %plen = arith.select %has, %last, %c0 : i64
    %dir = llvm.call @view_resolve(%st, %p, %plen) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %bs0 = arith.addi %last, %c1 : i64
    %bs = arith.select %has, %bs0, %c0 : i64
    %bp = llvm.getelementptr %p[%bs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %bl = arith.subi %n, %bs : i64
    return %dir, %bp, %bl : i64, !llvm.ptr, i64
  }
  // view_list callback: `<name> 0x<id>`.
  func.func private @cb_entry(%ctx: !llvm.ptr, %oid: i64, %name: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %w = llvm.call @sh_write(%ctx, %name, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %m = llvm.mlir.addressof @m_sphex : !llvm.ptr
    func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %a = llvm.call @sh_puthex(%ctx, %oid) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // view_by_type callback: `0x<id>`.
  func.func private @cb_typed(%ctx: !llvm.ptr, %oid: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m = llvm.mlir.addressof @m_hex0 : !llvm.ptr
    func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
    %a = llvm.call @sh_puthex(%ctx, %oid) : (!llvm.ptr, i64) -> i64
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }
  // op: 0 mkdir, 1 ln, 2 unlink, 3 mv, 4 ls, 5 resolve, 6 bytype, 7 since.
  func.func private @do_view(%ctx: !llvm.ptr, %st: !llvm.ptr, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %m = llvm.mlir.addressof @e_view : !llvm.ptr
    %opi = arith.index_cast %op : i64 to index
    %x = scf.index_switch %opi -> i64
    case 0 {
      %dir, %bp, %bl = func.call @split(%ctx, %st, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %ok = arith.cmpi sge, %dir, %c0 : i64
      %y = scf.if %ok -> (i64) {
        %id = llvm.call @view_mkdir(%st, %dir, %bp, %bl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %idok = arith.cmpi sgt, %id, %c0 : i64
        scf.if %idok {
          %m1 = llvm.mlir.addressof @m_dirc : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %z = arith.select %idok, %c0, %id : i64
        scf.yield %z : i64
      } else {
        scf.yield %dir : i64
      }
      scf.yield %y : i64
    }
    case 1 {
      %dir, %bp, %bl = func.call @split(%ctx, %st, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %id, %e = func.call @sh_arg_u64(%ctx, %c3) : (!llvm.ptr, i64) -> (i64, i64)
      %ok0 = arith.cmpi sge, %dir, %c0 : i64
      %ok1 = arith.cmpi eq, %e, %c0 : i64
      %ok = arith.andi %ok0, %ok1 : i1
      %y = scf.if %ok -> (i64) {
        %l = llvm.call @view_link(%st, %dir, %bp, %bl, %id) : (!llvm.ptr, i64, !llvm.ptr, i64, i64) -> i64
        scf.yield %l : i64
      } else {
        %z = arith.minsi %dir, %e : i64
        scf.yield %z : i64
      }
      scf.yield %y : i64
    }
    case 2 {
      %dir, %bp, %bl = func.call @split(%ctx, %st, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %ok = arith.cmpi sge, %dir, %c0 : i64
      %y = scf.if %ok -> (i64) {
        %l = llvm.call @view_unlink(%st, %dir, %bp, %bl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        %lbad = arith.cmpi slt, %l, %c0 : i64
        %z = arith.select %lbad, %l, %c0 : i64
        scf.yield %z : i64
      } else {
        scf.yield %dir : i64
      }
      scf.yield %y : i64
    }
    case 3 {
      %od, %op1, %ol = func.call @split(%ctx, %st, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %nd, %np1, %nl = func.call @split(%ctx, %st, %c3) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, !llvm.ptr, i64)
      %ok0 = arith.cmpi sge, %od, %c0 : i64
      %ok1 = arith.cmpi sge, %nd, %c0 : i64
      %ok = arith.andi %ok0, %ok1 : i1
      %y = scf.if %ok -> (i64) {
        %l = llvm.call @view_rename(%st, %od, %op1, %ol, %nd, %np1, %nl) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %l : i64
      } else {
        %z = arith.minsi %od, %nd : i64
        scf.yield %z : i64
      }
      scf.yield %y : i64
    }
    case 4 {
      %p = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %dir = llvm.call @view_resolve(%st, %p, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %dir, %c0 : i64
      %y = scf.if %ok -> (i64) {
        %fp = work.fn_addr @cb_entry
        %n = llvm.call @view_list(%st, %dir, %fp, %ctx) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        %nbad = arith.cmpi slt, %n, %c0 : i64
        %z = arith.select %nbad, %n, %c0 : i64
        scf.yield %z : i64
      } else {
        scf.yield %dir : i64
      }
      scf.yield %y : i64
    }
    case 5 {
      %p = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %id = llvm.call @view_resolve(%st, %p, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %ok = arith.cmpi sge, %id, %c0 : i64
      scf.if %ok {
        %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
        func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
        %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
      }
      %z = arith.select %ok, %c0, %id : i64
      scf.yield %z : i64
    }
    case 6 {
      %p = llvm.call @sh_arg(%ctx, %c2) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = llvm.call @sh_arglen(%ctx, %c2) : (!llvm.ptr, i64) -> i64
      %fp = work.fn_addr @cb_typed
      %n = llvm.call @view_by_type(%st, %p, %pl, %fp, %ctx) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %nbad = arith.cmpi slt, %n, %c0 : i64
      %z = arith.select %nbad, %n, %c0 : i64
      scf.yield %z : i64
    }
    default {
      %secs, %e = func.call @sh_arg_u64(%ctx, %c2) : (!llvm.ptr, i64) -> (i64, i64)
      %ok = arith.cmpi eq, %e, %c0 : i64
      %y = scf.if %ok -> (i64) {
        %now = llvm.call @st_now(%st) : (!llvm.ptr) -> i64
        %ns = arith.constant 1000000000 : i64
        %span = arith.muli %secs, %ns : i64
        %past = arith.cmpi ugt, %span, %now : i64
        %lo0 = arith.subi %now, %span : i64
        %lo = arith.select %past, %c0, %lo0 : i64
        %cmax = arith.constant -1 : i64
        %oids = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
        %times = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
        %n = data.view_delta %st, %lo to %cmax into %oids, %times max %c64
        %nb = arith.cmpi slt, %n, %c0 : i64
        %c1 = arith.constant 1 : i64
        %cnt = arith.select %nb, %c0, %n : i64
        scf.for %j = %c0 to %cnt step %c1 : i64 {
          %po = llvm.getelementptr %oids[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %pt = llvm.getelementptr %times[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          %o = llvm.load %po : !llvm.ptr -> i64
          %tm = llvm.load %pt : !llvm.ptr -> i64
          %m0 = llvm.mlir.addressof @m_hex0 : !llvm.ptr
          func.call @str(%ctx, %m0) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %o) : (!llvm.ptr, i64) -> i64
          %m1 = llvm.mlir.addressof @m_sp : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %b = llvm.call @sh_putu(%ctx, %tm) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %z = arith.select %nb, %n, %c0 : i64
        scf.yield %z : i64
      } else {
        scf.yield %e : i64
      }
      scf.yield %y : i64
    }
    %bad = arith.cmpi slt, %x, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // (is a view subcommand, its op for do_view).
  func.func private @view_op(%ctx: !llvm.ptr, %argc: i64) -> (i1, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %a = llvm.mlir.addressof @s_mkdir : !llvm.ptr
    %b = llvm.mlir.addressof @s_ln : !llvm.ptr
    %c = llvm.mlir.addressof @s_unlink : !llvm.ptr
    %d = llvm.mlir.addressof @s_mv : !llvm.ptr
    %e = llvm.mlir.addressof @s_ls : !llvm.ptr
    %f = llvm.mlir.addressof @s_resolve : !llvm.ptr
    %g = llvm.mlir.addressof @s_bytype : !llvm.ptr
    %h = llvm.mlir.addressof @s_since : !llvm.ptr
    %ia = llvm.call @sh_arg_is(%ctx, %c1, %a) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ib = llvm.call @sh_arg_is(%ctx, %c1, %b) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ic = llvm.call @sh_arg_is(%ctx, %c1, %c) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %id = llvm.call @sh_arg_is(%ctx, %c1, %d) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ie = llvm.call @sh_arg_is(%ctx, %c1, %e) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %if = llvm.call @sh_arg_is(%ctx, %c1, %f) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ig = llvm.call @sh_arg_is(%ctx, %c1, %g) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ih = llvm.call @sh_arg_is(%ctx, %c1, %h) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %three = arith.cmpi eq, %argc, %c3 : i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %ka = arith.andi %ia, %three : i1
    %kb = arith.andi %ib, %four : i1
    %kc = arith.andi %ic, %three : i1
    %kd = arith.andi %id, %four : i1
    %ke = arith.andi %ie, %three : i1
    %kf = arith.andi %if, %three : i1
    %kg = arith.andi %ig, %three : i1
    %kh = arith.andi %ih, %three : i1
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %o1 = arith.select %kb, %c1, %c0 : i64
    %o2 = arith.select %kc, %c2, %o1 : i64
    %o3 = arith.select %kd, %c3, %o2 : i64
    %o4 = arith.select %ke, %c4, %o3 : i64
    %o5 = arith.select %kf, %c5, %o4 : i64
    %o6 = arith.select %kg, %c6, %o5 : i64
    %op = arith.select %kh, %c7, %o6 : i64
    %a1 = arith.ori %ka, %kb : i1
    %a2 = arith.ori %a1, %kc : i1
    %a3 = arith.ori %a2, %kd : i1
    %a4 = arith.ori %a3, %ke : i1
    %a5 = arith.ori %a4, %kf : i1
    %a6 = arith.ori %a5, %kg : i1
    %any = arith.ori %a6, %kh : i1
    return %any, %op : i1, i64
  }

  // Subcommand by word 1 and word count; usage when none matches.
  func.func @obj_more(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %scl = llvm.mlir.addressof @s_clone : !llvm.ptr
    %str = llvm.mlir.addressof @s_truncate : !llvm.ptr
    %scr = llvm.mlir.addressof @s_clonerange : !llvm.ptr
    %iscl = llvm.call @sh_arg_is(%ctx, %c1, %scl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %istr = llvm.call @sh_arg_is(%ctx, %c1, %str) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iscr = llvm.call @sh_arg_is(%ctx, %c1, %scr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %four = arith.cmpi eq, %argc, %c4 : i64
    %seven = arith.cmpi eq, %argc, %c7 : i64
    %k1 = arith.andi %iscl, %four : i1
    %k2 = arith.andi %istr, %four : i1
    %k3 = arith.andi %iscr, %seven : i1
    %sco = llvm.mlir.addressof @s_coll : !llvm.ptr
    %sput = llvm.mlir.addressof @s_put : !llvm.ptr
    %sscan = llvm.mlir.addressof @s_scan : !llvm.ptr
    %c2w = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %isco = llvm.call @sh_arg_is(%ctx, %c1, %sco) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isput = llvm.call @sh_arg_is(%ctx, %c2w, %sput) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isscan = llvm.call @sh_arg_is(%ctx, %c2w, %sscan) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %eight = arith.cmpi eq, %argc, %c8 : i64
    %k4a = arith.andi %isco, %isput : i1
    %k4 = arith.andi %k4a, %seven : i1
    %sc78 = arith.ori %seven, %eight : i1
    %k5a = arith.andi %isco, %isscan : i1
    %k5 = arith.andi %k5a, %sc78 : i1
    %one = arith.constant 1 : i64
    %two = arith.constant 2 : i64
    %three = arith.constant 3 : i64
    %four_ = arith.constant 4 : i64
    %five = arith.constant 5 : i64
    %s1 = arith.select %k1, %one, %c0 : i64
    %s2 = arith.select %k2, %two, %s1 : i64
    %s3 = arith.select %k3, %three, %s2 : i64
    %s4 = arith.select %k4, %four_, %s3 : i64
    %s5 = arith.select %k5, %five, %s4 : i64
    %sfu = llvm.mlir.addressof @s_fua : !llvm.ptr
    %isfu = llvm.call @sh_arg_is(%ctx, %c1, %sfu) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c3w = arith.constant 3 : i64
    %three_w = arith.cmpi eq, %argc, %c3w : i64
    %k6 = arith.andi %isfu, %three_w : i1
    %six = arith.constant 6 : i64
    %s6 = arith.select %k6, %six, %s5 : i64
    %ssn = llvm.mlir.addressof @s_snapshot : !llvm.ptr
    %ssh = llvm.mlir.addressof @s_shard : !llvm.ptr
    %issn = llvm.call @sh_arg_is(%ctx, %c1, %ssn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c2s = arith.constant 2 : i64
    %issh = llvm.call @sh_arg_is(%ctx, %c2s, %ssh) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k7a = arith.andi %issn, %issh : i1
    %k7 = arith.andi %k7a, %four : i1
    %seven_ = arith.constant 7 : i64
    %s7 = arith.select %k7, %seven_, %s6 : i64
    %sca = llvm.mlir.addressof @s_cache : !llvm.ptr
    %isca = llvm.call @sh_arg_is(%ctx, %c1, %sca) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k8 = arith.andi %isca, %three_w : i1
    %eight_ = arith.constant 8 : i64
    %s8 = arith.select %k8, %eight_, %s7 : i64
    %scr_ = llvm.mlir.addressof @s_crypt : !llvm.ptr
    %iscr_ = llvm.call @sh_arg_is(%ctx, %c1, %scr_) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %nine_ = arith.constant 9 : i64
    %s9 = arith.select %iscr_, %nine_, %s8 : i64
    %smi = llvm.mlir.addressof @s_mirror : !llvm.ptr
    %ssc = llvm.mlir.addressof @s_scrub : !llvm.ptr
    %ismi = llvm.call @sh_arg_is(%ctx, %c1, %smi) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %issc = llvm.call @sh_arg_is(%ctx, %c1, %ssc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %k10 = arith.andi %ismi, %three_w : i1
    %c2a = arith.constant 2 : i64
    %two_w = arith.cmpi eq, %argc, %c2a : i64
    %k11 = arith.andi %issc, %two_w : i1
    %ten_ = arith.constant 10 : i64
    %eleven_ = arith.constant 11 : i64
    %s10 = arith.select %k10, %ten_, %s9 : i64
    %s11 = arith.select %k11, %eleven_, %s10 : i64
    %sdi = llvm.mlir.addressof @s_dict : !llvm.ptr
    %isdi = llvm.call @sh_arg_is(%ctx, %c1, %sdi) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c3d = arith.constant 3 : i64
    %le3 = arith.cmpi ule, %argc, %c3d : i64
    %k12 = arith.andi %isdi, %le3 : i1
    %twelve_ = arith.constant 12 : i64
    %s12 = arith.select %k12, %twelve_, %s11 : i64
    // Views: the word after `obj` and the word count pick the operation.
    %vw:2 = func.call @view_op(%ctx, %argc) : (!llvm.ptr, i64) -> (i1, i64)
    %c1_pc = arith.constant 1 : i64
    %thirteen_ = arith.constant 13 : i64
    %s13 = arith.select %vw#0, %thirteen_, %s12 : i64
    %spc = llvm.mlir.addressof @s_pcoll : !llvm.ptr
    %ipc = llvm.call @sh_arg_is(%ctx, %c1_pc, %spc) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %fourteen_ = arith.constant 14 : i64
    %s14 = arith.select %ipc, %fourteen_, %s13 : i64
    %scd = llvm.mlir.addressof @s_cdc : !llvm.ptr
    %icd0 = llvm.call @sh_arg_is(%ctx, %c1_pc, %scd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c3_cd = arith.constant 3 : i64
    %a3cd = arith.cmpi eq, %argc, %c3_cd : i64
    %icd = arith.andi %icd0, %a3cd : i1
    %fifteen_ = arith.constant 15 : i64
    %s15 = arith.select %icd, %fifteen_, %s14 : i64
    %sco_ = llvm.mlir.addressof @s_codec : !llvm.ptr
    %icx0 = llvm.call @sh_arg_is(%ctx, %c1_pc, %sco_) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %icx = arith.andi %icx0, %le3 : i1
    %sixteen_ = arith.constant 16 : i64
    %sub = arith.select %icx, %sixteen_, %s15 : i64
    %si = arith.index_cast %sub : i64 to index
    %x = scf.index_switch %si -> i64
    case 1 {
      %v = func.call @do_clone_to(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 2 {
      %v = func.call @do_truncate(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 3 {
      %v = func.call @do_clonerange(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 4 {
      %v = func.call @do_coll_put(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 5 {
      %v = func.call @do_coll_scan(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 6 {
      %v = func.call @do_fua(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 7 {
      %v = func.call @do_shard_snapshot(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 8 {
      %v = func.call @do_cache(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 9 {
      %v = func.call @do_crypt(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 10 {
      %v = func.call @do_mirror(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 11 {
      %v = func.call @do_scrub(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 12 {
      %v = func.call @do_dict(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 13 {
      %v = func.call @do_view(%ctx, %st, %vw#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %v : i64
    }
    case 14 {
      %v = func.call @do_pcoll(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 15 {
      %v = func.call @do_cdc(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    case 16 {
      %v = func.call @do_codec(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    default {
      %v = llvm.call @obj_meta(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
      scf.yield %v : i64
    }
    return %x : i64
  }
}
