// `obj`: the production object store (store/store_api.mlir, store_default)
// from the shell.
//   obj create <data>        new object (shards taken round-robin), committed
//   obj append <id> <data>   data added at the object's end, committed
//   obj write <id> <data>    overwrite from offset 0 (the object grows when
//                            the data is longer), committed
//   obj create --as image|audio|video <data>   a typed asset of that class
//                            (store/asset.mlir: 128 KiB chunks for images,
//                            256 KiB for audio and video)
//   obj create [--as <class>] -   the pipeline's input as the object's
//                            bytes, paced by the store's durable frontier
//                            (apps/cmd_objp.mlir obj_create_pipe)
//       <data> is the words joined by single spaces, or `--b64 <base64>`
//       (RFC 4648, one word, decoded: binary uploads over the serial
//       console, a file sent as create + append chunks)
//   obj read                 the object references among the input records
//                            replaced by spans of their objects (a text sink
//                            prints their bytes); other records pass on
//   obj read <id> [<snap>]   its bytes (a newline added if missing; a live
//                            object is written from zero-copy views of
//                            its chunks through its pinned resident head,
//                            obj_head_view, without filling the chunk
//                            cache); the id
//                            may name an object snapshot; with <snap>, the
//                            object as of that shard or object snapshot
//   obj rm <id>              delete the object and its attributes, committed
//   obj clone <id>           a copy sharing every extent (id may be an
//                            object snapshot), committed
//   obj clone <id> <shard>, obj truncate, obj clonerange and the other
//                            subcommands: apps/cmd_objx.mlir
//   obj snapshot             a volume snapshot: every shard at one instant
//                            (a coordinated cut), committed
//   obj snapshot <id>        a snapshot of one object, committed
//   obj snapshot rm <snap>   delete a snapshot (either kind), committed
//   obj ls                   a reference to every object (obj_next walk),
//                            "0x<id> <size> bytes" at a text sink
//   obj stat                 store, cleaner and chunk cache counters (with
//                            admission, ghost, recurring-miss and duplicate
//                            accounting), chunk loads and coalesced
//                            readers, the joint controller's knobs and the
//                            live bytes of every segment in use
//   obj clean [<max> [<cold-s>]]  run the segment cleaner on up to max
//                            segments (default 1); cold-s sets the age in
//                            seconds above which relocated extents are
//                            recompressed with Zstandard
//   obj get <id> <path>      the JSON value at path (keys and array indexes
//                            joined by `.`, e.g. a.b.0.c) of a JSON object;
//                            strings print without quotes, escapes as
//                            stored, objects and arrays as their JSON text
//   obj attr <id> set <key> <value>  typed attribute (store/attr.mlir): a
//                            value that parses as a decimal integer is an
//                            integer, one with a fraction or exponent a
//                            decimal (at most 18 fraction digits after
//                            normalisation), anything else (the words
//                            joined) a string
//   obj attr <id> get <key> | rm <key> | ls [<snap>]
//   obj find <pred>... [or <pred>...]  a reference to every object (in id
//                            order) matching the predicates: those of an
//                            alternative ANDed, alternatives separated by
//                            `or` ORed (store/attr.mlir attr_select,
//                            Roaring bitmaps); a predicate is key=value
//                            (equal), key=[lo,hi] (a number in [lo, hi])
//                            or key (has the attribute); "<n> objects"
//                            follows
// Ids print and parse as 0x hex (decimal also parses).
// Complexity: as the store calls; get indexes the object once (O(n), SIMD
// stage 1 of lib/parse/jsontok.mlir) and walks O(tokens) of the index.
module {
  llvm.mlir.global internal @next_shard(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global internal constant @s_obj("obj\00")
  llvm.mlir.global external constant @sh_usage_obj() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_create("create\00")
  llvm.mlir.global internal constant @s_append("append\00")
  llvm.mlir.global internal constant @s_read("read\00")
  llvm.mlir.global internal constant @s_write("write\00")
  llvm.mlir.global internal constant @s_rm("rm\00")
  llvm.mlir.global internal constant @s_clone("clone\00")
  llvm.mlir.global internal constant @s_snapshot("snapshot\00")
  llvm.mlir.global internal constant @s_ls("ls\00")
  llvm.mlir.global internal constant @s_stat("stat\00")
  llvm.mlir.global internal constant @s_clean("clean\00")
  llvm.mlir.global internal constant @s_get("get\00")
  llvm.mlir.global internal constant @s_attr("attr\00")
  llvm.mlir.global internal constant @s_find("find\00")
  llvm.mlir.global internal constant @s_set("set\00")
  llvm.mlir.global internal constant @s_or("or\00")
  llvm.mlir.global internal constant @s_b64("--b64\00")
  llvm.mlir.global internal constant @s_as("--as\00")
  llvm.mlir.global internal constant @s_dash("-\00")
  llvm.mlir.global internal constant @s_image("image\00")
  llvm.mlir.global internal constant @s_audio("audio\00")
  llvm.mlir.global internal constant @s_video("video\00")
  llvm.mlir.global internal constant @e_create("obj create\00")
  llvm.mlir.global internal constant @e_append("obj append\00")
  llvm.mlir.global internal constant @e_read("obj read\00")
  llvm.mlir.global internal constant @e_write("obj write\00")
  llvm.mlir.global internal constant @e_rm("obj rm\00")
  llvm.mlir.global internal constant @e_clone("obj clone\00")
  llvm.mlir.global internal constant @e_commit("obj commit\00")
  llvm.mlir.global internal constant @e_snapshot("obj snapshot\00")
  llvm.mlir.global internal constant @e_ls("obj ls\00")
  llvm.mlir.global internal constant @e_clean("obj clean\00")
  llvm.mlir.global internal constant @e_get("obj get\00")
  llvm.mlir.global internal constant @e_attr("obj attr\00")
  llvm.mlir.global internal constant @e_find("obj find\00")
  llvm.mlir.global internal constant @m_created("created 0x\00")
  llvm.mlir.global internal constant @m_bytes(" bytes)\0A\00")
  llvm.mlir.global internal constant @m_open(" (\00")
  llvm.mlir.global internal constant @m_wrote("wrote \00")
  llvm.mlir.global internal constant @m_to(" bytes to 0x\00")
  llvm.mlir.global internal constant @m_volsnap("volume snapshot 0x\00")
  llvm.mlir.global internal constant @m_osnap("snapshot 0x\00")
  llvm.mlir.global internal constant @m_of(" of 0x\00")
  llvm.mlir.global internal constant @m_objects(" objects\0A\00")
  llvm.mlir.global internal constant @m_removed("removed 0x\00")
  llvm.mlir.global internal constant @m_rmsnap("removed snapshot 0x\00")
  llvm.mlir.global internal constant @m_clone("clone 0x\00")
  llvm.mlir.global internal constant @m_cleaned("cleaned \00")
  llvm.mlir.global internal constant @m_segs(" segments\0A\00")
  llvm.mlir.global internal constant @m_rmattr("removed \00")
  llvm.mlir.global internal constant @t_objects("objects \00")
  llvm.mlir.global internal constant @t_shards(", shards \00")
  llvm.mlir.global internal constant @t_gen(", generation \00")
  llvm.mlir.global internal constant @t_commits("\0Acommits \00")
  llvm.mlir.global internal constant @t_ckpt(", checkpoints \00")
  llvm.mlir.global internal constant @t_segs("\0Asegments \00")
  llvm.mlir.global internal constant @t_free(", free \00")
  llvm.mlir.global internal constant @t_passes(", cleaner passes \00")
  llvm.mlir.global internal constant @t_cleaned(", cleaned \00")
  llvm.mlir.global internal constant @t_reloc(", bytes relocated \00")
  llvm.mlir.global internal constant @t_recomp(", recompressed \00")
  llvm.mlir.global internal constant @t_logical("\0Alogical bytes \00")
  llvm.mlir.global internal constant @t_stored(", stored \00")
  llvm.mlir.global internal constant @t_extents(", extents \00")
  llvm.mlir.global internal constant @t_dedup(", dedup hits \00")
  llvm.mlir.global internal constant @t_deltas(", delta writes \00")
  llvm.mlir.global internal constant @t_merges(", chunk merges \00")
  llvm.mlir.global internal constant @t_swept(", versions swept \00")
  llvm.mlir.global internal constant @t_hits("\0Acache hits \00")
  llvm.mlir.global internal constant @t_misses(", misses \00")
  llvm.mlir.global internal constant @t_chunks(", chunks \00")
  llvm.mlir.global internal constant @t_cbytes(", bytes \00")
  llvm.mlir.global internal constant @t_cap(", capacity \00")
  llvm.mlir.global internal constant @t_evict(", evictions \00")
  llvm.mlir.global internal constant @t_shrinks(", shrinks \00")
  llvm.mlir.global internal constant @t_nodes(", tree nodes \00")
  llvm.mlir.global internal constant @t_nevict(", node evictions \00")
  llvm.mlir.global internal constant @t_rejects("\0Acache admission rejects \00")
  llvm.mlir.global internal constant @t_ghits(", ghost hits \00")
  llvm.mlir.global internal constant @t_recur(", recurring misses \00")
  llvm.mlir.global internal constant @t_dupav(", duplicates avoided \00")
  llvm.mlir.global internal constant @t_duphit(", duplicate hits \00")
  llvm.mlir.global internal constant @t_agings(", sketch agings \00")
  llvm.mlir.global internal constant @t_loads("\0Achunk loads \00")
  llvm.mlir.global internal constant @t_joined(", joined \00")
  llvm.mlir.global internal constant @t_ctl("\0Acontroller steps \00")
  llvm.mlir.global internal constant @t_ctlcap(", cache target \00")
  llvm.mlir.global internal constant @t_ctlw(", compress width \00")
  llvm.mlir.global internal constant @t_ctlra(", read-ahead \00")
  llvm.mlir.global internal constant @t_ctlqd(", queue depth \00")
  llvm.mlir.global internal constant @t_ctllat(", miss ns \00")
  llvm.mlir.global internal constant @t_seg("\0Asegment \00")
  llvm.mlir.global internal constant @t_live(": live bytes \00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_write(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puti(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_putpad(!llvm.ptr, i64, i64, i8) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_obj_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_emit(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @sh_emit_obj(!llvm.ptr, i64) -> i64
  llvm.func @sh_emit_span(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_xf(!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @b64_decode(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @js_index(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @js_next(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_objects(!llvm.ptr) -> i64
  llvm.func @store_stat(!llvm.ptr, i64) -> i64
  llvm.func @store_seg_live(!llvm.ptr, i64) -> i64
  llvm.func @store_set_cold_age(!llvm.ptr, i64)
  llvm.func @store_clean(!llvm.ptr, i64) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @store_snapshot_all(!llvm.ptr) -> i64
  llvm.func @cache_stat(i64) -> i64
  llvm.func @obj_snapshot(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_snapshot_size(!llvm.ptr, i64) -> i64
  llvm.func @snap_read(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_create_kind(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_create_pipe(!llvm.ptr, !llvm.ptr, i64, i64) -> i64
  llvm.func @obj_write(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_next(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @obj_clone(!llvm.ptr, i64) -> i64
  llvm.func @obj_append(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_read_view(!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_head_view(!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @obj_head_pin(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @obj_head_unpin(!llvm.ptr, !llvm.ptr)
  llvm.func @st_ctl_stat(!llvm.ptr, i64) -> i64
  llvm.func @extent_stat(i64) -> i64
  llvm.func @cache_release(!llvm.ptr)
  llvm.func @obj_more(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_set(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @attr_del(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @attr_scan(!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @attr_select(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @roaring_foreach(!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @roaring_free(!llvm.ptr)
  llvm.func @attr_delete_object(!llvm.ptr, i64) -> i64

  func.func private @sh_arg_join(!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
  func.func private @str(%ctx: !llvm.ptr, %s: !llvm.ptr) {
    %r = llvm.call @sh_puts(%ctx, %s) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @nl(%ctx: !llvm.ptr) {
    %nl = arith.constant 10 : i8
    %r = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    return
  }
  // label then v (unsigned decimal).
  func.func private @pv(%ctx: !llvm.ptr, %label: !llvm.ptr, %v: i64) {
    func.call @str(%ctx, %label) : (!llvm.ptr, !llvm.ptr) -> ()
    %r = llvm.call @sh_putu(%ctx, %v) : (!llvm.ptr, i64) -> i64
    return
  }
  func.func private @usage(%ctx: !llvm.ptr) -> i64 {
    %u = llvm.mlir.addressof @sh_usage_obj : !llvm.ptr
    %r = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %r : i64
  }
  // sh_fail with msg when err < 0, else 0.
  func.func private @check(%ctx: !llvm.ptr, %msg: !llvm.ptr, %err: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %bad = arith.cmpi slt, %err, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %msg, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // The data of words from..: `--b64 <base64>` decoded, else the words
  // joined; in a heap buffer of its size (the caller frees it): (buffer,
  // length), or (null, -EINVAL | -ENOMEM).
  func.func private @payload(%ctx: !llvm.ptr, %from: i64) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %f = arith.constant false
    %null = llvm.mlir.zero : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sb = llvm.mlir.addressof @s_b64 : !llvm.ptr
    %b64 = llvm.call @sh_arg_is(%ctx, %from, %sb) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %r:2 = scf.if %b64 -> (!llvm.ptr, i64) {
      %want = arith.addi %from, %c2 : i64
      %one = arith.cmpi eq, %argc, %want : i64
      %r2:2 = scf.if %one -> (!llvm.ptr, i64) {
        %i = arith.addi %from, %c1 : i64
        %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
        // At most 3 bytes per 4 characters.
        %q = arith.divui %al, %c4 : i64
        %q3 = arith.muli %q, %c3 : i64
        %cap = arith.addi %q3, %c3 : i64
        %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
        %oom = llvm.icmp "eq" %buf, %null : !llvm.ptr
        %r3:2 = scf.if %oom -> (!llvm.ptr, i64) {
          scf.yield %null, %enomem : !llvm.ptr, i64
        } else {
          %n = llvm.call @b64_decode(%a, %al, %buf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
          %bad = arith.cmpi slt, %n, %c0 : i64
          scf.if %bad {
            llvm.call @free(%buf) : (!llvm.ptr) -> ()
          }
          %rb = arith.select %bad, %null, %buf : !llvm.ptr
          %x = arith.select %bad, %einval, %n : i64
          scf.yield %rb, %x : !llvm.ptr, i64
        }
        scf.yield %r3#0, %r3#1 : !llvm.ptr, i64
      } else {
        scf.yield %null, %einval : !llvm.ptr, i64
      }
      scf.yield %r2#0, %r2#1 : !llvm.ptr, i64
    } else {
      %j:2 = func.call @sh_arg_join(%ctx, %from, %f) : (!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
      scf.yield %j#0, %j#1 : !llvm.ptr, i64
    }
    return %r#0, %r#1 : !llvm.ptr, i64
  }

  // Word i as an object id; -EINVAL when it does not parse.
  func.func private @arg_id(%ctx: !llvm.ptr, %i: i64, %out: !llvm.ptr) -> i64 {
    %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
    %al = llvm.call @sh_arglen(%ctx, %i) : (!llvm.ptr, i64) -> i64
    %e = llvm.call @sh_parse_u64(%a, %al, %out) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %e : i64
  }

  func.func private @commit_shard(%ctx: !llvm.ptr, %st: !llvm.ptr, %shard: i64) -> i64 {
    %m = llvm.mlir.addressof @e_commit : !llvm.ptr
    %c = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
    %r = func.call @check(%ctx, %m, %c) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  // Commits the shard of id; 0 | status.
  func.func private @commit_of(%ctx: !llvm.ptr, %st: !llvm.ptr, %id: i64) -> i64 {
    %c56 = arith.constant 56 : i64
    %shard = arith.shrui %id, %c56 : i64
    %r = func.call @commit_shard(%ctx, %st, %shard) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // Asset class named by word i (`--as <class>`): class | -EINVAL.
  func.func private @class_arg(%ctx: !llvm.ptr, %i: i64) -> i64 {
    %einval = arith.constant -22 : i64
    %si = llvm.mlir.addressof @s_image : !llvm.ptr
    %sa = llvm.mlir.addressof @s_audio : !llvm.ptr
    %sv = llvm.mlir.addressof @s_video : !llvm.ptr
    %ii = llvm.call @sh_arg_is(%ctx, %i, %si) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ia = llvm.call @sh_arg_is(%ctx, %i, %sa) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iv = llvm.call @sh_arg_is(%ctx, %i, %sv) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ki = layout.constant @ASSET_IMAGE
    %ka = layout.constant @ASSET_AUDIO
    %kv = layout.constant @ASSET_VIDEO
    %r0 = arith.select %iv, %kv, %einval : i64
    %r1 = arith.select %ia, %ka, %r0 : i64
    %r = arith.select %ii, %ki, %r1 : i64
    return %r : i64
  }
  func.func private @do_create(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c512 = arith.constant 512 : i64
    %m = llvm.mlir.addressof @e_create : !llvm.ptr
    // `--as <class>`: a typed asset (store/asset.mlir) of that class.
    %sas = llvm.mlir.addressof @s_as : !llvm.ptr
    %isas = llvm.call @sh_arg_is(%ctx, %c2, %sas) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c3 = arith.constant 3 : i64
    %kb = layout.constant @ASSET_BYTES
    %class = scf.if %isas -> (i64) {
      %x = func.call @class_arg(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %kb : i64
    }
    %from = arith.select %isas, %c4, %c2 : i64
    // A lone `-`: the bytes come from the pipeline input.
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %from1 = arith.addi %from, %c1 : i64
    %lone = arith.cmpi eq, %argc, %from1 : i64
    %sdash = llvm.mlir.addressof @s_dash : !llvm.ptr
    %isdash = llvm.call @sh_arg_is(%ctx, %from, %sdash) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %okc = arith.cmpi sge, %class, %c0 : i64
    %pd = arith.andi %lone, %isdash : i1
    %piped = arith.andi %pd, %okc : i1
    %rp = scf.if %piped -> (i64) {
      %ngp = llvm.mlir.addressof @next_shard : !llvm.ptr
      %kp = llvm.atomicrmw add %ngp, %c1 monotonic : !llvm.ptr, i64
      %nshp = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
      %shp = arith.remui %kp, %nshp : i64
      %v = llvm.call @obj_create_pipe(%ctx, %st, %shp, %class) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
      scf.yield %v : i64
    } else {
    %pay:2 = func.call @payload(%ctx, %from) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %cbad = arith.cmpi slt, %class, %c0 : i64
    %len = arith.select %cbad, %class, %pay#1 : i64
    %lbad = arith.cmpi slt, %len, %c0 : i64
    %r = scf.if %lbad -> (i64) {
      %f = func.call @check(%ctx, %m, %len) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %ng = llvm.mlir.addressof @next_shard : !llvm.ptr
      %k = llvm.atomicrmw add %ng, %c1 monotonic : !llvm.ptr, i64
      %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
      %shard = arith.remui %k, %nsh : i64
      %id = llvm.call @obj_create_kind(%st, %shard, %class, %pay#0, %len) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %id, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %f = func.call @check(%ctx, %m, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %c = func.call @commit_shard(%ctx, %st, %shard) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %c, %c0 : i64
        scf.if %ok {
          %m1 = llvm.mlir.addressof @m_created : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_open : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %b = llvm.call @sh_putu(%ctx, %len) : (!llvm.ptr, i64) -> i64
          %m3 = llvm.mlir.addressof @m_bytes : !llvm.ptr
          func.call @str(%ctx, %m3) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        scf.yield %c : i64
      }
      scf.yield %r2 : i64
    }
    llvm.call @free(%pay#0) : (!llvm.ptr) -> ()
    scf.yield %r : i64
    }
    return %rp : i64
  }

  // obj write (append false: at offset 0) and obj append (at the end).
  func.func private @do_write(%ctx: !llvm.ptr, %st: !llvm.ptr, %append: i1) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c512 = arith.constant 512 : i64
    %mw = llvm.mlir.addressof @e_write : !llvm.ptr
    %ma = llvm.mlir.addressof @e_append : !llvm.ptr
    %m = llvm.select %append, %ma, %mw : i1, !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = func.call @arg_id(%ctx, %c2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pay:2 = func.call @payload(%ctx, %c3) : (!llvm.ptr, i64) -> (!llvm.ptr, i64)
    %id = llvm.load %idp : !llvm.ptr -> i64
    %e1 = arith.minsi %pe, %pay#1 : i64
    %bad0 = arith.cmpi slt, %e1, %c0 : i64
    %r = scf.if %bad0 -> (i64) {
      %f = func.call @check(%ctx, %m, %e1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      // An append is atomic against concurrent appends (obj_append).
      %w = scf.if %append -> (i64) {
        %x = llvm.call @obj_append(%st, %id, %pay#0, %pay#1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      } else {
        %x = llvm.call @obj_write(%st, %id, %c0, %pay#0, %pay#1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        scf.yield %x : i64
      }
      %bad = arith.cmpi slt, %w, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %f = func.call @check(%ctx, %m, %w) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %c = func.call @commit_of(%ctx, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %ok = arith.cmpi eq, %c, %c0 : i64
        scf.if %ok {
          %m1 = llvm.mlir.addressof @m_wrote : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_putu(%ctx, %pay#1) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_to : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %b = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        scf.yield %c : i64
      }
      scf.yield %r2 : i64
    }
    llvm.call @free(%pay#0) : (!llvm.ptr) -> ()
    return %r : i64
  }

  // obj read <id> [<snap>].
  func.func private @do_read(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c4096 = arith.constant 4096 : i64
    %cmax = arith.constant 9223372036854775807 : i64
    %nl = arith.constant 10 : i8
    %einval = arith.constant -22 : i64
    %m = llvm.mlir.addressof @e_read : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %at = arith.cmpi eq, %argc, %c4 : i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %snp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %snp : i64, !llvm.ptr
    %pe = func.call @arg_id(%ctx, %c2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pe2 = scf.if %at -> (i64) {
      %x = func.call @arg_id(%ctx, %c3, %snp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %perr = arith.minsi %pe, %pe2 : i64
    %pbad = arith.cmpi ne, %perr, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %perr) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %id = llvm.load %idp : !llvm.ptr -> i64
      %snap = llvm.load %snp : !llvm.ptr -> i64
      // Live: the object, or an object snapshot when id is one; at a
      // snapshot (size unknown): until a short read.
      %osize = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
      %isosnap0 = arith.cmpi eq, %osize, %einval : i64
      %t = arith.constant true
      %live = arith.xori %at, %t : i1
      %isosnap = arith.andi %isosnap0, %live : i1
      %size = scf.if %at -> (i64) {
        scf.yield %cmax : i64
      } else {
        %s2 = scf.if %isosnap -> (i64) {
          %z = llvm.call @obj_snapshot_size(%st, %id) : (!llvm.ptr, i64) -> i64
          scf.yield %z : i64
        } else {
          scf.yield %osize : i64
        }
        scf.yield %s2 : i64
      }
      %serr = arith.cmpi slt, %size, %c0 : i64
      %r2 = scf.if %serr -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %buf = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
        // A live object is written straight from views of its chunks (the
        // cached chunk itself on a hit; a miss decoded once without filling
        // the chunk cache, store/object.mlir obj_read_view).
        %null = llvm.mlir.zero : !llvm.ptr
        %kn = layout.constant @HINTW_NOCACHE
        %vpp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        %vrp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
        // A live object's resident head is pinned for the whole read
        // (store/heads.mlir): each view takes the size and chunk shift
        // from it instead of looking the head up again.
        %nsnap = arith.xori %isosnap, %t : i1
        %pinme = arith.andi %live, %nsnap : i1
        %hrec = scf.if %pinme -> (!llvm.ptr) {
          %h = llvm.call @obj_head_pin(%st, %id) : (!llvm.ptr, i64) -> !llvm.ptr
          scf.yield %h : !llvm.ptr
        } else {
          scf.yield %null : !llvm.ptr
        }
        %pinned = llvm.icmp "ne" %hrec, %null : !llvm.ptr
        %nobuf = llvm.icmp "eq" %buf, %null : !llvm.ptr
        %enomem = arith.constant -12 : i64
        %e0 = arith.select %nobuf, %enomem, %c0 : i64
        // (offset, last byte, error, done)
        %res:4 = scf.while (%off = %c0, %last = %nl, %e = %e0, %done = %c0) : (i64, i8, i64, i64) -> (i64, i8, i64, i64) {
          %more = arith.cmpi ult, %off, %size : i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %nd = arith.cmpi eq, %done, %c0 : i64
          %g0 = arith.andi %more, %ok : i1
          %go = arith.andi %g0, %nd : i1
          scf.condition(%go) %off, %last, %e, %done : i64, i8, i64, i64
        } do {
        ^bb0(%off2: i64, %last2: i8, %e2: i64, %d2: i64):
          %left = arith.subi %size, %off2 : i64
          %want = arith.minui %left, %c4096 : i64
          // (bytes, where they are, view reference or null)
          %n, %src, %ref = scf.if %at -> (i64, !llvm.ptr, !llvm.ptr) {
            %x = llvm.call @snap_read(%st, %snap, %id, %off2, %buf, %want) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
            scf.yield %x, %buf, %null : i64, !llvm.ptr, !llvm.ptr
          } else {
            %x2, %s2, %r2 = scf.if %isosnap -> (i64, !llvm.ptr, !llvm.ptr) {
              %x = llvm.call @obj_snapshot_read(%st, %id, %off2, %buf, %want) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
              scf.yield %x, %buf, %null : i64, !llvm.ptr, !llvm.ptr
            } else {
              %y = scf.if %pinned -> (i64) {
                %v = llvm.call @obj_head_view(%st, %hrec, %off2, %kn, %vpp, %vrp) : (!llvm.ptr, !llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
                scf.yield %v : i64
              } else {
                %v = llvm.call @obj_read_view(%st, %id, %off2, %kn, %vpp, %vrp) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
                scf.yield %v : i64
              }
              %vp = llvm.load %vpp : !llvm.ptr -> !llvm.ptr
              %vr = llvm.load %vrp : !llvm.ptr -> !llvm.ptr
              scf.yield %y, %vp, %vr : i64, !llvm.ptr, !llvm.ptr
            }
            scf.yield %x2, %s2, %r2 : i64, !llvm.ptr, !llvm.ptr
          }
          %got = arith.cmpi sgt, %n, %c0 : i64
          %short = arith.cmpi slt, %n, %want : i64
          %end = arith.andi %short, %at : i1
          %de = arith.extui %end : i1 to i64
          %o:4 = scf.if %got -> (i64, i8, i64, i64) {
            %w = llvm.call @sh_write(%ctx, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            %nm1 = arith.subi %n, %c1 : i64
            %lp = llvm.getelementptr %src[%nm1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %lb = llvm.load %lp : !llvm.ptr -> i8
            %no = arith.addi %off2, %n : i64
            scf.yield %no, %lb, %w, %de : i64, i8, i64, i64
          } else {
            // End at a snapshot; a short object (raced with a delete) or
            // an I/O error.
            %eio = arith.constant -5 : i64
            %neg = arith.cmpi slt, %n, %c0 : i64
            %err0 = arith.select %neg, %n, %eio : i64
            %zero = arith.cmpi eq, %n, %c0 : i64
            %fine = arith.andi %zero, %at : i1
            %err = arith.select %fine, %c0, %err0 : i64
            scf.yield %off2, %last2, %err, %c1 : i64, i8, i64, i64
          }
          %hasref = llvm.icmp "ne" %ref, %null : !llvm.ptr
          scf.if %hasref {
            llvm.call @cache_release(%ref) : (!llvm.ptr) -> ()
          }
          scf.yield %o#0, %o#1, %o#2, %o#3 : i64, i8, i64, i64
        }
        llvm.call @free(%buf) : (!llvm.ptr) -> ()
        scf.if %pinned {
          llvm.call @obj_head_unpin(%st, %hrec) : (!llvm.ptr, !llvm.ptr) -> ()
        }
        %needsnl = arith.cmpi ne, %res#1, %nl : i8
        scf.if %needsnl {
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        %epipe = arith.constant -32 : i64
        %isepipe = arith.cmpi eq, %res#2, %epipe : i64
        %err = arith.select %isepipe, %c0, %res#2 : i64
        %r3 = func.call @check(%ctx, %m, %err) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // obj rm <id> / obj clone <id> / obj snapshot rm <snap>: one id at word
  // `w`, then `op` (0 rm, 1 clone, 2 snapshot rm).
  func.func private @do_id_op(%ctx: !llvm.ptr, %st: !llvm.ptr, %w: i64, %op: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %mrm = llvm.mlir.addressof @e_rm : !llvm.ptr
    %mcl = llvm.mlir.addressof @e_clone : !llvm.ptr
    %msn = llvm.mlir.addressof @e_snapshot : !llvm.ptr
    %isrm = arith.cmpi eq, %op, %c0 : i64
    %iscl = arith.cmpi eq, %op, %c1 : i64
    %m0 = llvm.select %iscl, %mcl, %msn : i1, !llvm.ptr
    %m = llvm.select %isrm, %mrm, %m0 : i1, !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = func.call @arg_id(%ctx, %w, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %pbad = arith.cmpi ne, %pe, %c0 : i64
    %r = scf.if %pbad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %id = llvm.load %idp : !llvm.ptr -> i64
      %opi = arith.index_cast %op : i64 to index
      // attr_delete_object commits itself (one transaction).
      %x = scf.index_switch %opi -> i64
      case 0 {
        %y = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      case 1 {
        %y = llvm.call @obj_clone(%st, %id) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      default {
        %y = llvm.call @obj_snapshot_delete(%st, %id) : (!llvm.ptr, i64) -> i64
        scf.yield %y : i64
      }
      %bad = arith.cmpi slt, %x, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %c = scf.if %isrm -> (i64) {
          scf.yield %c0 : i64
        } else {
          %y = func.call @commit_of(%ctx, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %y : i64
        }
        %ok = arith.cmpi eq, %c, %c0 : i64
        scf.if %ok {
          scf.index_switch %opi
          case 0 {
            %mr = llvm.mlir.addressof @m_removed : !llvm.ptr
            func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
            scf.yield
          }
          case 1 {
            %mc = llvm.mlir.addressof @m_clone : !llvm.ptr
            func.call @str(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %x) : (!llvm.ptr, i64) -> i64
            %mo = llvm.mlir.addressof @m_of : !llvm.ptr
            func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
            %b = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
            scf.yield
          }
          default {
            %mr = llvm.mlir.addressof @m_rmsnap : !llvm.ptr
            func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
            %a = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
            scf.yield
          }
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        scf.yield %c : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Every shard at one instant: a volume snapshot (store_snapshot_all, a
  // two-phase committed cut, durable when it returns).
  func.func private @do_snapshot(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %s = llvm.call @store_snapshot_all(%st) : (!llvm.ptr) -> i64
    %bad = arith.cmpi slt, %s, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %m = llvm.mlir.addressof @e_snapshot : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %m1 = llvm.mlir.addressof @m_volsnap : !llvm.ptr
      func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
      %b = llvm.call @sh_puthex(%ctx, %s) : (!llvm.ptr, i64) -> i64
      func.call @nl(%ctx) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }
  // One object: an object snapshot, committed.
  func.func private @do_obj_snapshot(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %m = llvm.mlir.addressof @e_snapshot : !llvm.ptr
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = func.call @arg_id(%ctx, %c2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %perr = arith.cmpi ne, %pe, %c0 : i64
    %r = scf.if %perr -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %id = llvm.load %idp : !llvm.ptr -> i64
      %s = llvm.call @obj_snapshot(%st, %id) : (!llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %s, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %s) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %cm = func.call @commit_of(%ctx, %st, %id) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        %cok = arith.cmpi eq, %cm, %c0 : i64
        scf.if %cok {
          %m1 = llvm.mlir.addressof @m_osnap : !llvm.ptr
          func.call @str(%ctx, %m1) : (!llvm.ptr, !llvm.ptr) -> ()
          %a = llvm.call @sh_puthex(%ctx, %s) : (!llvm.ptr, i64) -> i64
          %m2 = llvm.mlir.addressof @m_of : !llvm.ptr
          func.call @str(%ctx, %m2) : (!llvm.ptr, !llvm.ptr) -> ()
          %b = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
          func.call @nl(%ctx) : (!llvm.ptr) -> ()
        }
        scf.yield %cm : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func private @do_ls(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %more = arith.constant 1 : i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // (next id to look from, objects listed, state: 1 more, 0 done, < 0 error)
    %res:3 = scf.while (%from = %c0, %n = %c0, %s = %more) : (i64, i64, i64) -> (i64, i64, i64) {
      %go = arith.cmpi eq, %s, %more : i64
      scf.condition(%go) %from, %n, %s : i64, i64, i64
    } do {
    ^bb0(%from2: i64, %n2: i64, %s2: i64):
      %e = llvm.call @obj_next(%st, %from2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %e, %c0 : i64
      %o:3 = scf.if %found -> (i64, i64, i64) {
        %id = llvm.load %idp : !llvm.ptr -> i64
        // An object reference: a text sink prints "0x<id> <size> bytes".
        %b = llvm.call @sh_emit_obj(%ctx, %id) : (!llvm.ptr, i64) -> i64
        %next = arith.addi %id, %c1 : i64
        %n3 = arith.addi %n2, %c1 : i64
        scf.yield %next, %n3, %more : i64, i64, i64
      } else {
        %end = arith.cmpi eq, %e, %enoent : i64
        %st2 = arith.select %end, %c0, %e : i64
        scf.yield %from2, %n2, %st2 : i64, i64, i64
      }
      scf.yield %o#0, %o#1, %o#2 : i64, i64, i64
    }
    %bad = arith.cmpi slt, %res#2, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %m = llvm.mlir.addressof @e_ls : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %res#2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %a = llvm.call @sh_putu(%ctx, %res#1) : (!llvm.ptr, i64) -> i64
      %m = llvm.mlir.addressof @m_objects : !llvm.ptr
      func.call @str(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // store_stat(k) after label.
  func.func private @ps(%ctx: !llvm.ptr, %st: !llvm.ptr, %label: !llvm.ptr, %k: i64) {
    %v = llvm.call @store_stat(%st, %k) : (!llvm.ptr, i64) -> i64
    func.call @pv(%ctx, %label, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func private @pc(%ctx: !llvm.ptr, %label: !llvm.ptr, %k: i64) {
    %v = llvm.call @cache_stat(%k) : (i64) -> i64
    func.call @pv(%ctx, %label, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  // st_ctl_stat(k) after label.
  func.func private @pk(%ctx: !llvm.ptr, %st: !llvm.ptr, %label: !llvm.ptr, %k: i64) {
    %v = llvm.call @st_ctl_stat(%st, %k) : (!llvm.ptr, i64) -> i64
    func.call @pv(%ctx, %label, %v) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }
  func.func private @do_stat(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %objs = llvm.call @store_objects(%st) : (!llvm.ptr) -> i64
    %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
    %l0 = llvm.mlir.addressof @t_objects : !llvm.ptr
    func.call @pv(%ctx, %l0, %objs) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %l1 = llvm.mlir.addressof @t_shards : !llvm.ptr
    func.call @pv(%ctx, %l1, %nsh) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // store_stat keys (store/store_api.mlir).
    %k0 = arith.constant 0 : i64
    %k1 = arith.constant 1 : i64
    %k2 = arith.constant 2 : i64
    %k3 = arith.constant 3 : i64
    %k4 = arith.constant 4 : i64
    %k5 = arith.constant 5 : i64
    %k6 = arith.constant 6 : i64
    %k7 = arith.constant 7 : i64
    %k8 = arith.constant 8 : i64
    %k9 = arith.constant 9 : i64
    %k10 = arith.constant 10 : i64
    %k11 = arith.constant 11 : i64
    %k12 = arith.constant 12 : i64
    %k13 = arith.constant 13 : i64
    %k14 = arith.constant 14 : i64
    %k15 = arith.constant 15 : i64
    %a14 = llvm.mlir.addressof @t_gen : !llvm.ptr
    func.call @ps(%ctx, %st, %a14, %k14) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a0 = llvm.mlir.addressof @t_commits : !llvm.ptr
    func.call @ps(%ctx, %st, %a0, %k0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a1 = llvm.mlir.addressof @t_ckpt : !llvm.ptr
    func.call @ps(%ctx, %st, %a1, %k1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a3 = llvm.mlir.addressof @t_segs : !llvm.ptr
    func.call @ps(%ctx, %st, %a3, %k3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a2 = llvm.mlir.addressof @t_free : !llvm.ptr
    func.call @ps(%ctx, %st, %a2, %k2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a9 = llvm.mlir.addressof @t_passes : !llvm.ptr
    func.call @ps(%ctx, %st, %a9, %k9) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a10 = llvm.mlir.addressof @t_cleaned : !llvm.ptr
    func.call @ps(%ctx, %st, %a10, %k10) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a11 = llvm.mlir.addressof @t_reloc : !llvm.ptr
    func.call @ps(%ctx, %st, %a11, %k11) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a12 = llvm.mlir.addressof @t_recomp : !llvm.ptr
    func.call @ps(%ctx, %st, %a12, %k12) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a7 = llvm.mlir.addressof @t_logical : !llvm.ptr
    func.call @ps(%ctx, %st, %a7, %k7) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a8 = llvm.mlir.addressof @t_stored : !llvm.ptr
    func.call @ps(%ctx, %st, %a8, %k8) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a6 = llvm.mlir.addressof @t_extents : !llvm.ptr
    func.call @ps(%ctx, %st, %a6, %k6) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a4 = llvm.mlir.addressof @t_dedup : !llvm.ptr
    func.call @ps(%ctx, %st, %a4, %k4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a5 = llvm.mlir.addressof @t_deltas : !llvm.ptr
    func.call @ps(%ctx, %st, %a5, %k5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a15 = llvm.mlir.addressof @t_merges : !llvm.ptr
    func.call @ps(%ctx, %st, %a15, %k15) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %a13 = llvm.mlir.addressof @t_swept : !llvm.ptr
    func.call @ps(%ctx, %st, %a13, %k13) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // cache_stat keys (store/cache.mlir).
    %b0 = llvm.mlir.addressof @t_hits : !llvm.ptr
    func.call @pc(%ctx, %b0, %k0) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b1 = llvm.mlir.addressof @t_misses : !llvm.ptr
    func.call @pc(%ctx, %b1, %k1) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b2 = llvm.mlir.addressof @t_chunks : !llvm.ptr
    func.call @pc(%ctx, %b2, %k2) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b3 = llvm.mlir.addressof @t_cbytes : !llvm.ptr
    func.call @pc(%ctx, %b3, %k3) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b6 = llvm.mlir.addressof @t_cap : !llvm.ptr
    func.call @pc(%ctx, %b6, %k6) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b4 = llvm.mlir.addressof @t_evict : !llvm.ptr
    func.call @pc(%ctx, %b4, %k4) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b5 = llvm.mlir.addressof @t_shrinks : !llvm.ptr
    func.call @pc(%ctx, %b5, %k5) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b7 = llvm.mlir.addressof @t_nodes : !llvm.ptr
    func.call @pc(%ctx, %b7, %k7) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b8 = llvm.mlir.addressof @t_nevict : !llvm.ptr
    func.call @pc(%ctx, %b8, %k8) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %k16 = arith.constant 16 : i64
    %b10 = llvm.mlir.addressof @t_rejects : !llvm.ptr
    func.call @pc(%ctx, %b10, %k10) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b11 = llvm.mlir.addressof @t_ghits : !llvm.ptr
    func.call @pc(%ctx, %b11, %k11) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b13 = llvm.mlir.addressof @t_recur : !llvm.ptr
    func.call @pc(%ctx, %b13, %k13) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b14 = llvm.mlir.addressof @t_dupav : !llvm.ptr
    func.call @pc(%ctx, %b14, %k14) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b15 = llvm.mlir.addressof @t_duphit : !llvm.ptr
    func.call @pc(%ctx, %b15, %k15) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %b16 = llvm.mlir.addressof @t_agings : !llvm.ptr
    func.call @pc(%ctx, %b16, %k16) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    // Extent loads (store/extent.mlir) and the joint controller (store/ctl.mlir).
    %xl = llvm.call @extent_stat(%k0) : (i64) -> i64
    %xj = llvm.call @extent_stat(%k1) : (i64) -> i64
    %d0 = llvm.mlir.addressof @t_loads : !llvm.ptr
    func.call @pv(%ctx, %d0, %xl) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %d1 = llvm.mlir.addressof @t_joined : !llvm.ptr
    func.call @pv(%ctx, %d1, %xj) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %e0 = llvm.mlir.addressof @t_ctl : !llvm.ptr
    func.call @pk(%ctx, %st, %e0, %k0) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e1 = llvm.mlir.addressof @t_ctlcap : !llvm.ptr
    func.call @pk(%ctx, %st, %e1, %k1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e2 = llvm.mlir.addressof @t_ctlw : !llvm.ptr
    func.call @pk(%ctx, %st, %e2, %k2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e3 = llvm.mlir.addressof @t_ctlra : !llvm.ptr
    func.call @pk(%ctx, %st, %e3, %k3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e4 = llvm.mlir.addressof @t_ctlqd : !llvm.ptr
    func.call @pk(%ctx, %st, %e4, %k4) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %e5 = llvm.mlir.addressof @t_ctllat : !llvm.ptr
    func.call @pk(%ctx, %st, %e5, %k5) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    // Segments holding live bytes.
    %nseg = llvm.call @store_stat(%st, %k3) : (!llvm.ptr, i64) -> i64
    %ls = llvm.mlir.addressof @t_seg : !llvm.ptr
    %ll = llvm.mlir.addressof @t_live : !llvm.ptr
    scf.for %i = %c0 to %nseg step %c1 : i64 {
      %live = llvm.call @store_seg_live(%st, %i) : (!llvm.ptr, i64) -> i64
      %used = arith.cmpi sgt, %live, %c0 : i64
      scf.if %used {
        func.call @pv(%ctx, %ls, %i) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        func.call @pv(%ctx, %ll, %live) : (!llvm.ptr, !llvm.ptr, i64) -> ()
      }
    }
    func.call @nl(%ctx) : (!llvm.ptr) -> ()
    return %c0 : i64
  }

  // obj clean [<max> [<cold-s>]].
  func.func private @do_clean(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %sec = arith.constant 1000000000 : i64
    %m = llvm.mlir.addressof @e_clean : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %maxp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %coldp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c1, %maxp : i64, !llvm.ptr
    %hasmax = arith.cmpi uge, %argc, %c3 : i64
    %hascold = arith.cmpi eq, %argc, %c4 : i64
    %e0 = scf.if %hasmax -> (i64) {
      %x = func.call @arg_id(%ctx, %c2, %maxp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %e1 = scf.if %hascold -> (i64) {
      %x = func.call @arg_id(%ctx, %c3, %coldp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %e = arith.minsi %e0, %e1 : i64
    %bad = arith.cmpi ne, %e, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      scf.if %hascold {
        %cs = llvm.load %coldp : !llvm.ptr -> i64
        %ns = arith.muli %cs, %sec : i64
        llvm.call @store_set_cold_age(%st, %ns) : (!llvm.ptr, i64) -> ()
      }
      %max = llvm.load %maxp : !llvm.ptr -> i64
      %n = llvm.call @store_clean(%st, %max) : (!llvm.ptr, i64) -> i64
      %nbad = arith.cmpi slt, %n, %c0 : i64
      %r2 = scf.if %nbad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %mc = llvm.mlir.addressof @m_cleaned : !llvm.ptr
        func.call @pv(%ctx, %mc, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
        %ms = llvm.mlir.addressof @m_segs : !llvm.ptr
        func.call @str(%ctx, %ms) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // ---- JSON path -------------------------------------------------------------
  // Kind of the next token (jsontok kinds; 0 at end or on a lexical error).
  func.func private @tok(%b: !llvm.ptr, %n: i64, %ix: !llvm.ptr, %cnt: i64, %pos: !llvm.ptr, %tp: !llvm.ptr, %tl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %kp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @js_next(%b, %n, %ix, %cnt, %pos, %kp, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %k = llvm.load %kp : !llvm.ptr -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    %x = arith.select %ok, %k, %c0 : i64
    return %x : i64
  }
  // Skips one value at *pos; 0 | -EBADMSG.  Brackets are counted, not
  // matched by type (the tokenizer level of RFC 8259).
  func.func private @skip_value(%b: !llvm.ptr, %n: i64, %ix: !llvm.ptr, %cnt: i64, %pos: !llvm.ptr, %tp: !llvm.ptr, %tl: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c9 = arith.constant 9 : i64
    %ebadmsg = arith.constant -74 : i64
    %k = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %s0 = arith.cmpi sge, %k, %c5 : i64
    %s1 = arith.cmpi sle, %k, %c9 : i64
    %scalar = arith.andi %s0, %s1 : i1
    %isobj = arith.cmpi eq, %k, %c1 : i64
    %c3 = arith.constant 3 : i64
    %isarr = arith.cmpi eq, %k, %c3 : i64
    %open = arith.ori %isobj, %isarr : i1
    %r = scf.if %scalar -> (i64) {
      scf.yield %c0 : i64
    } else {
      %r2 = scf.if %open -> (i64) {
        // (depth, error)
        %res:2 = scf.while (%d = %c1, %e = %c0) : (i64, i64) -> (i64, i64) {
          %more = arith.cmpi sgt, %d, %c0 : i64
          %ok = arith.cmpi eq, %e, %c0 : i64
          %go = arith.andi %more, %ok : i1
          scf.condition(%go) %d, %e : i64, i64
        } do {
        ^bb0(%d2: i64, %e2: i64):
          %t = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %end = arith.cmpi eq, %t, %c0 : i64
          %o1 = arith.cmpi eq, %t, %c1 : i64
          %o3 = arith.cmpi eq, %t, %c3 : i64
          %opn = arith.ori %o1, %o3 : i1
          %c2 = arith.constant 2 : i64
          %x2 = arith.cmpi eq, %t, %c2 : i64
          %x4 = arith.cmpi eq, %t, %c4 : i64
          %cls = arith.ori %x2, %x4 : i1
          %up = arith.addi %d2, %c1 : i64
          %down = arith.subi %d2, %c1 : i64
          %d3 = arith.select %opn, %up, %d2 : i64
          %d4 = arith.select %cls, %down, %d3 : i64
          %e3 = arith.select %end, %ebadmsg, %e2 : i64
          scf.yield %d4, %e3 : i64, i64
        }
        scf.yield %res#1 : i64
      } else {
        scf.yield %ebadmsg : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Moves *pos to the value at path component (c, cl) inside the value at
  // *pos (an object key, or an array index when c is all digits).
  // 0 | -ENOENT | -EBADMSG.
  func.func private @descend(%b: !llvm.ptr, %n: i64, %ix: !llvm.ptr, %cnt: i64, %pos: !llvm.ptr, %c: !llvm.ptr, %cl: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c11 = arith.constant 11 : i64
    %more = arith.constant 1 : i64
    %enoent = arith.constant -2 : i64
    %ebadmsg = arith.constant -74 : i64
    %z32 = arith.constant 0 : i32
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %tl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %idxp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // Digits only: an array index.
    %isidx0 = arith.cmpi ugt, %cl, %c0 : i64
    %isidx = scf.for %i = %c0 to %cl step %c1 iter_args(%ok = %isidx0) -> (i1) : i64 {
      %p = llvm.getelementptr %c[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %p : !llvm.ptr -> i8
      %d0 = arith.constant 48 : i8
      %d9 = arith.constant 57 : i8
      %ge = arith.cmpi uge, %ch, %d0 : i8
      %le = arith.cmpi ule, %ch, %d9 : i8
      %dg = arith.andi %ge, %le : i1
      %ok2 = arith.andi %ok, %dg : i1
      scf.yield %ok2 : i1
    }
    %k = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
    %r = scf.if %isidx -> (i64) {
      %pe = llvm.call @sh_parse_u64(%c, %cl, %idxp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %want = llvm.load %idxp : !llvm.ptr -> i64
      %arr = arith.cmpi eq, %k, %c3 : i64
      %okpe = arith.cmpi eq, %pe, %c0 : i64
      %go = arith.andi %arr, %okpe : i1
      %r2 = scf.if %go -> (i64) {
        // (element index, status: 1 more, 0 found, < 0 error)
        %res:2 = scf.while (%i = %c0, %s = %more) : (i64, i64) -> (i64, i64) {
          %g = arith.cmpi eq, %s, %more : i64
          scf.condition(%g) %i, %s : i64, i64
        } do {
        ^bb0(%i2: i64, %s2: i64):
          // An empty array or the end: `]` first.
          %save = llvm.load %pos : !llvm.ptr -> i64
          %t = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          llvm.store %save, %pos : i64, !llvm.ptr
          %close = arith.cmpi eq, %t, %c4 : i64
          %here = arith.cmpi eq, %i2, %want : i64
          %o:2 = scf.if %close -> (i64, i64) {
            scf.yield %i2, %enoent : i64, i64
          } else {
            %o2:2 = scf.if %here -> (i64, i64) {
              scf.yield %i2, %c0 : i64, i64
            } else {
              %sk = func.call @skip_value(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              %t2 = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              %comma = arith.cmpi eq, %t2, %c11 : i64
              %end = arith.cmpi eq, %t2, %c4 : i64
              %i3 = arith.addi %i2, %c1 : i64
              %s3 = arith.select %end, %enoent, %ebadmsg : i64
              %s4 = arith.select %comma, %more, %s3 : i64
              %skbad = arith.cmpi ne, %sk, %c0 : i64
              %s5 = arith.select %skbad, %sk, %s4 : i64
              scf.yield %i3, %s5 : i64, i64
            }
            scf.yield %o2#0, %o2#1 : i64, i64
          }
          scf.yield %o#0, %o#1 : i64, i64
        }
        scf.yield %res#1 : i64
      } else {
        %lex = arith.cmpi eq, %k, %c0 : i64
        %x = arith.select %lex, %ebadmsg, %enoent : i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    } else {
      %obj = arith.cmpi eq, %k, %c1 : i64
      %r2 = scf.if %obj -> (i64) {
        %res = scf.while (%s = %more) : (i64) -> i64 {
          %g = arith.cmpi eq, %s, %more : i64
          scf.condition(%g) %s : i64
        } do {
        ^bb0(%s2: i64):
          %t = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
          %close = arith.cmpi eq, %t, %c2 : i64
          %iskey = arith.cmpi eq, %t, %c5 : i64
          %o = scf.if %close -> (i64) {
            scf.yield %enoent : i64
          } else {
            %o2 = scf.if %iskey -> (i64) {
              %kp = llvm.load %tp : !llvm.ptr -> !llvm.ptr
              %kl = llvm.load %tl : !llvm.ptr -> i64
              %colon = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
              %okc = arith.cmpi eq, %colon, %c10 : i64
              %o3 = scf.if %okc -> (i64) {
                %samel = arith.cmpi eq, %kl, %cl : i64
                %same = scf.if %samel -> (i1) {
                  %m = llvm.call @memcmp(%kp, %c, %cl) : (!llvm.ptr, !llvm.ptr, i64) -> i32
                  %e = arith.cmpi eq, %m, %z32 : i32
                  scf.yield %e : i1
                } else {
                  %f = arith.constant false
                  scf.yield %f : i1
                }
                %o4 = scf.if %same -> (i64) {
                  scf.yield %c0 : i64
                } else {
                  %sk = func.call @skip_value(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
                  %t2 = func.call @tok(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
                  %comma = arith.cmpi eq, %t2, %c11 : i64
                  %end = arith.cmpi eq, %t2, %c2 : i64
                  %s3 = arith.select %end, %enoent, %ebadmsg : i64
                  %s4 = arith.select %comma, %more, %s3 : i64
                  %skbad = arith.cmpi ne, %sk, %c0 : i64
                  %s5 = arith.select %skbad, %sk, %s4 : i64
                  scf.yield %s5 : i64
                }
                scf.yield %o4 : i64
              } else {
                scf.yield %ebadmsg : i64
              }
              scf.yield %o3 : i64
            } else {
              scf.yield %ebadmsg : i64
            }
            scf.yield %o2 : i64
          }
          scf.yield %o : i64
        }
        scf.yield %res : i64
      } else {
        %lex = arith.cmpi eq, %k, %c0 : i64
        %x = arith.select %lex, %ebadmsg, %enoent : i64
        scf.yield %x : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // Byte offset of index entry k (n past the last entry).
  func.func private @entry_pos(%ix: !llvm.ptr, %cnt: i64, %n: i64, %k: i64) -> i64 {
    %in = arith.cmpi ult, %k, %cnt : i64
    %r = scf.if %in -> (i64) {
      %p = llvm.getelementptr %ix[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %v = llvm.load %p : !llvm.ptr -> i32
      %w = arith.extui %v : i32 to i64
      scf.yield %w : i64
    } else {
      scf.yield %n : i64
    }
    return %r : i64
  }
  // e moved back over RFC 8259 blanks, not below s.
  func.func private @trim_back(%b: !llvm.ptr, %s: i64, %e: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = scf.while (%i = %e) : (i64) -> i64 {
      %more = arith.cmpi ugt, %i, %s : i64
      %ws = scf.if %more -> (i1) {
        %j = arith.subi %i, %c1 : i64
        %q = llvm.getelementptr %b[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %ch = llvm.load %q : !llvm.ptr -> i8
        %sp = arith.constant 32 : i8
        %tab = arith.constant 9 : i8
        %lf = arith.constant 10 : i8
        %cr = arith.constant 13 : i8
        %a = arith.cmpi eq, %ch, %sp : i8
        %bb = arith.cmpi eq, %ch, %tab : i8
        %c = arith.cmpi eq, %ch, %lf : i8
        %d = arith.cmpi eq, %ch, %cr : i8
        %ab = arith.ori %a, %bb : i1
        %cd = arith.ori %c, %d : i1
        %x = arith.ori %ab, %cd : i1
        scf.yield %x : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%ws) %i : i64
    } do {
    ^bb0(%i2: i64):
      %j = arith.subi %i2, %c1 : i64
      scf.yield %j : i64
    }
    return %r : i64
  }
  // The value at path (components separated by '.') of JSON text (b, n):
  // [*start, *end).  0 | -ENOENT | -EBADMSG | -EINVAL (empty component) |
  // -ENOMEM.  The text is indexed once (js_index, SIMD stage 1); the
  // tokens are then walked through the index (*pos is an index cursor).
  func.func private @json_path(%b: !llvm.ptr, %n: i64, %path: !llvm.ptr, %plen: i64, %start: !llvm.ptr, %end: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %dot = arith.constant 46 : i8
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %c4 = arith.constant 4 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %n1 = arith.maxui %n, %c1 : i64
    %ib = arith.muli %n1, %c4 : i64
    %ix = llvm.call @alloc(%ib) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %ix, %null : !llvm.ptr
    %rr = scf.if %oom -> (i64) {
      scf.yield %enomem : i64
    } else {
      %cnt = llvm.call @js_index(%b, %n, %ix) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %pos = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      llvm.store %c0, %pos : i64, !llvm.ptr
      %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
      %tl = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      // (component start, error); i runs over path bytes plus the end.
      %pn = arith.addi %plen, %c1 : i64
      %res:2 = scf.for %i = %c0 to %pn step %c1 iter_args(%cs = %c0, %err = %c0) -> (i64, i64) : i64 {
        %atend = arith.cmpi eq, %i, %plen : i64
        %isdot = scf.if %atend -> (i1) {
          %t = arith.constant true
          scf.yield %t : i1
        } else {
          %q = llvm.getelementptr %path[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %ch = llvm.load %q : !llvm.ptr -> i8
          %d = arith.cmpi eq, %ch, %dot : i8
          scf.yield %d : i1
        }
        %ok = arith.cmpi eq, %err, %c0 : i64
        %cut = arith.andi %isdot, %ok : i1
        %o:2 = scf.if %cut -> (i64, i64) {
          %cl = arith.subi %i, %cs : i64
          %empty = arith.cmpi eq, %cl, %c0 : i64
          %e = scf.if %empty -> (i64) {
            scf.yield %einval : i64
          } else {
            %cp = llvm.getelementptr %path[%cs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %x = func.call @descend(%b, %n, %ix, %cnt, %pos, %cp, %cl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, i64) -> i64
            scf.yield %x : i64
          }
          %next = arith.addi %i, %c1 : i64
          scf.yield %next, %e : i64, i64
        } else {
          scf.yield %cs, %err : i64, i64
        }
        scf.yield %o#0, %o#1 : i64, i64
      }
      %ok = arith.cmpi eq, %res#1, %c0 : i64
      %r = scf.if %ok -> (i64) {
        %p0 = llvm.load %pos : !llvm.ptr -> i64
        %s = func.call @entry_pos(%ix, %cnt, %n, %p0) : (!llvm.ptr, i64, i64, i64) -> i64
        %sk = func.call @skip_value(%b, %n, %ix, %cnt, %pos, %tp, %tl) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        %p1 = llvm.load %pos : !llvm.ptr -> i64
        %e0 = func.call @entry_pos(%ix, %cnt, %n, %p1) : (!llvm.ptr, i64, i64, i64) -> i64
        %e = func.call @trim_back(%b, %s, %e0) : (!llvm.ptr, i64, i64) -> i64
        llvm.store %s, %start : i64, !llvm.ptr
        llvm.store %e, %end : i64, !llvm.ptr
        scf.yield %sk : i64
      } else {
        scf.yield %res#1 : i64
      }
      llvm.call @free(%ix) : (!llvm.ptr) -> ()
      scf.yield %r : i64
    }
    return %rr : i64
  }
  // obj get <id> <path>.
  func.func private @do_get(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %quote = arith.constant 34 : i8
    %m = llvm.mlir.addressof @e_get : !llvm.ptr
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %ld = llvm.call @sh_obj_load(%ctx, %c2, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %loaded = arith.cmpi eq, %ld, %c0 : i64
    %r = scf.if %loaded -> (i64) {
      %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
      %len = llvm.load %lenp : !llvm.ptr -> i64
      %path = llvm.call @sh_arg(%ctx, %c3) : (!llvm.ptr, i64) -> !llvm.ptr
      %pl = llvm.call @sh_arglen(%ctx, %c3) : (!llvm.ptr, i64) -> i64
      %sp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %ep = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %e = func.call @json_path(%buf, %len, %path, %pl, %sp, %ep) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %e, %c0 : i64
      %r2 = scf.if %ok -> (i64) {
        %s = llvm.load %sp : !llvm.ptr -> i64
        %en = llvm.load %ep : !llvm.ptr -> i64
        %fp = llvm.getelementptr %buf[%s] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %first = llvm.load %fp : !llvm.ptr -> i8
        %isstr = arith.cmpi eq, %first, %quote : i8
        %s1 = arith.addi %s, %c1 : i64
        %en1 = arith.subi %en, %c1 : i64
        %a = arith.select %isstr, %s1, %s : i64
        %z = arith.select %isstr, %en1, %en : i64
        %vp = llvm.getelementptr %buf[%a] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vl = arith.subi %z, %a : i64
        %w = llvm.call @sh_write(%ctx, %vp, %vl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        func.call @nl(%ctx) : (!llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      scf.yield %r2 : i64
    } else {
      scf.yield %ld : i64
    }
    return %r : i64
  }

  // ---- attributes --------------------------------------------------------------
  // Parses (p, n) as an attribute value into v (@attr_val): a decimal
  // integer (optional '-', digits) that fits in i64 is an integer; with a
  // fraction and/or an exponent (e[+-]digits) it is a decimal num /
  // 10^scale, normalised (no trailing zero digit) with scale 0..18;
  // anything else, including numbers out of range, is the string itself.
  func.func private @parse_val(%p: !llvm.ptr, %n: i64, %v: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %c18 = arith.constant 18 : i64
    %c99 = arith.constant 99 : i64
    %t = arith.constant true
    %f = arith.constant false
    %maxq = arith.constant 922337203685477580 : i64
    %kstr = layout.constant @ATTR_STR
    %kint = layout.constant @ATTR_INT
    %kdec = layout.constant @ATTR_DEC
    %minus = arith.constant 45 : i8
    %plus = arith.constant 43 : i8
    %dotc = arith.constant 46 : i8
    %le = arith.constant 101 : i8
    %ue = arith.constant 69 : i8
    %d0 = arith.constant 48 : i8
    %d9 = arith.constant 57 : i8
    layout.store %kstr, %v, @attr_val::@kind : i64, !llvm.ptr
    layout.store %c0, %v, @attr_val::@num : i64, !llvm.ptr
    layout.store %c0, %v, @attr_val::@scale : i64, !llvm.ptr
    layout.store %n, %v, @attr_val::@len : i64, !llvm.ptr
    layout.store %p, %v, @attr_val::@ptr : !llvm.ptr, !llvm.ptr
    // States: 0 sign/int start, 1 int digits, 2 after '.', 3 fraction
    // digits, 4 after 'e', 5 after exponent sign, 6 exponent digits,
    // -1 not a number.
    // (state, mantissa, fraction digits, negative, exponent, exp negative)
    %res:6 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %c0, %m = %c0, %fd = %c0, %neg = %f, %ex = %c0, %eneg = %f) -> (i64, i64, i64, i1, i64, i1) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ch = llvm.load %q : !llvm.ptr -> i8
      %ge = arith.cmpi uge, %ch, %d0 : i8
      %lt = arith.cmpi ule, %ch, %d9 : i8
      %isd = arith.andi %ge, %lt : i1
      %ch64 = arith.extui %ch : i8 to i64
      %c48 = arith.constant 48 : i64
      %dv = arith.subi %ch64, %c48 : i64
      %isminus = arith.cmpi eq, %ch, %minus : i8
      %isplus = arith.cmpi eq, %ch, %plus : i8
      %isdot = arith.cmpi eq, %ch, %dotc : i8
      %ise0 = arith.cmpi eq, %ch, %le : i8
      %ise1 = arith.cmpi eq, %ch, %ue : i8
      %ise = arith.ori %ise0, %ise1 : i1
      // A mantissa digit: fits when m <= (2^63 - 1 - d) / 10.
      %room0 = arith.cmpi slt, %m, %maxq : i64
      %atq = arith.cmpi eq, %m, %maxq : i64
      %c7 = arith.constant 7 : i64
      %dle7 = arith.cmpi sle, %dv, %c7 : i64
      %room1 = arith.andi %atq, %dle7 : i1
      %room = arith.ori %room0, %room1 : i1
      %m10 = arith.muli %m, %c10 : i64
      %md = arith.addi %m10, %dv : i64
      %e10 = arith.muli %ex, %c10 : i64
      %ed = arith.addi %e10, %dv : i64
      %bad = arith.constant -1 : i64
      %c2 = arith.constant 2 : i64
      %c3 = arith.constant 3 : i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %c6 = arith.constant 6 : i64
      %si = arith.index_cast %s : i64 to index
      %o:6 = scf.index_switch %si -> i64, i64, i64, i1, i64, i1
      case 0 {
        %first = arith.cmpi eq, %i, %c0 : i64
        %sgn = arith.andi %first, %isminus : i1
        %ns0 = arith.select %isd, %c1, %bad : i64
        %ns = arith.select %sgn, %c0, %ns0 : i64
        %nm = arith.select %isd, %dv, %m : i64
        %nn = arith.ori %neg, %sgn : i1
        // A sign is only allowed once, at the start.
        %again = arith.andi %isminus, %neg : i1
        %ns2 = arith.select %again, %bad, %ns : i64
        scf.yield %ns2, %nm, %fd, %nn, %ex, %eneg : i64, i64, i64, i1, i64, i1
      }
      case 1 {
        %ok = arith.andi %isd, %room : i1
        %nm = arith.select %ok, %md, %m : i64
        %infrac = arith.cmpi eq, %s, %c3 : i64
        %fd1 = arith.addi %fd, %c1 : i64
        %fdd = arith.andi %ok, %infrac : i1
        %nfd = arith.select %fdd, %fd1, %fd : i64
        %todot0 = arith.cmpi eq, %s, %c1 : i64
        %todot = arith.andi %isdot, %todot0 : i1
        %ns0 = arith.select %ise, %c4, %bad : i64
        %ns1 = arith.select %todot, %c2, %ns0 : i64
        %ns = arith.select %ok, %s, %ns1 : i64
        scf.yield %ns, %nm, %nfd, %neg, %ex, %eneg : i64, i64, i64, i1, i64, i1
      }
      case 3 {
        %ok = arith.andi %isd, %room : i1
        %nm = arith.select %ok, %md, %m : i64
        %infrac = arith.cmpi eq, %s, %c3 : i64
        %fd1 = arith.addi %fd, %c1 : i64
        %fdd = arith.andi %ok, %infrac : i1
        %nfd = arith.select %fdd, %fd1, %fd : i64
        %todot0 = arith.cmpi eq, %s, %c1 : i64
        %todot = arith.andi %isdot, %todot0 : i1
        %ns0 = arith.select %ise, %c4, %bad : i64
        %ns1 = arith.select %todot, %c2, %ns0 : i64
        %ns = arith.select %ok, %s, %ns1 : i64
        scf.yield %ns, %nm, %nfd, %neg, %ex, %eneg : i64, i64, i64, i1, i64, i1
      }
      case 2 {
        %ok = arith.andi %isd, %room : i1
        %nm = arith.select %ok, %md, %m : i64
        %fd1 = arith.addi %fd, %c1 : i64
        %nfd = arith.select %ok, %fd1, %fd : i64
        %ns = arith.select %ok, %c3, %bad : i64
        scf.yield %ns, %nm, %nfd, %neg, %ex, %eneg : i64, i64, i64, i1, i64, i1
      }
      case 4 {
        %sgn = arith.ori %isminus, %isplus : i1
        %ns0 = arith.select %isd, %c6, %bad : i64
        %ns = arith.select %sgn, %c5, %ns0 : i64
        %nx = arith.select %isd, %dv, %ex : i64
        %ne = arith.ori %eneg, %isminus : i1
        scf.yield %ns, %m, %fd, %neg, %nx, %ne : i64, i64, i64, i1, i64, i1
      }
      case 5 {
        %small = arith.cmpi slt, %ex, %c99 : i64
        %ok = arith.andi %isd, %small : i1
        %nx = arith.select %ok, %ed, %ex : i64
        %ns = arith.select %ok, %c6, %bad : i64
        scf.yield %ns, %m, %fd, %neg, %nx, %eneg : i64, i64, i64, i1, i64, i1
      }
      case 6 {
        %small = arith.cmpi slt, %ex, %c99 : i64
        %ok = arith.andi %isd, %small : i1
        %nx = arith.select %ok, %ed, %ex : i64
        %ns = arith.select %ok, %c6, %bad : i64
        scf.yield %ns, %m, %fd, %neg, %nx, %eneg : i64, i64, i64, i1, i64, i1
      }
      default {
        scf.yield %s, %m, %fd, %neg, %ex, %eneg : i64, i64, i64, i1, i64, i1
      }
      scf.yield %o#0, %o#1, %o#2, %o#3, %o#4, %o#5 : i64, i64, i64, i1, i64, i1
    }
    %s = arith.addi %res#0, %c0 : i64
    %c3 = arith.constant 3 : i64
    %c6 = arith.constant 6 : i64
    %isint = arith.cmpi eq, %s, %c1 : i64
    %isfrac = arith.cmpi eq, %s, %c3 : i64
    %isexp = arith.cmpi eq, %s, %c6 : i64
    %isdec = arith.ori %isfrac, %isexp : i1
    %m0 = arith.subi %c0, %res#1 : i64
    %m = arith.select %res#3, %m0, %res#1 : i64
    scf.if %isint {
      layout.store %kint, %v, @attr_val::@kind : i64, !llvm.ptr
      layout.store %m, %v, @attr_val::@num : i64, !llvm.ptr
    }
    scf.if %isdec {
      // scale = fraction digits - exponent; a negative scale multiplies
      // the mantissa (it must stay in range).
      %ex0 = arith.subi %c0, %res#4 : i64
      %ex = arith.select %res#5, %ex0, %res#4 : i64
      %sc = arith.subi %res#2, %ex : i64
      %up = arith.cmpi slt, %sc, %c0 : i64
      %ups = arith.subi %c0, %sc : i64
      %fit:2 = scf.if %up -> (i64, i1) {
        %ok19 = arith.cmpi sle, %ups, %c18 : i64
        %d = arith.select %ok19, %ups, %c0 : i64
        %pw = scf.for %j = %c0 to %d step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
          %x = arith.muli %acc, %c10 : i64
          scf.yield %x : i64
        }
        %w0 = arith.extsi %m : i64 to i128
        %w1 = arith.extsi %pw : i64 to i128
        %w = arith.muli %w0, %w1 : i128
        %lo = arith.constant -9223372036854775808 : i128
        %hi = arith.constant 9223372036854775807 : i128
        %a = arith.cmpi sge, %w, %lo : i128
        %b = arith.cmpi sle, %w, %hi : i128
        %ab = arith.andi %a, %b : i1
        %ok = arith.andi %ab, %ok19 : i1
        %wt = arith.trunci %w : i128 to i64
        scf.yield %wt, %ok : i64, i1
      } else {
        scf.yield %m, %t : i64, i1
      }
      %sc0 = arith.select %up, %c0, %sc : i64
      // Strip trailing zero digits while the scale allows.
      %nm:2 = scf.while (%mm = %fit#0, %ss = %sc0) : (i64, i64) -> (i64, i64) {
        %pos = arith.cmpi sgt, %ss, %c0 : i64
        %rem = arith.remsi %mm, %c10 : i64
        %z = arith.cmpi eq, %rem, %c0 : i64
        %go = arith.andi %pos, %z : i1
        scf.condition(%go) %mm, %ss : i64, i64
      } do {
      ^bb0(%mm2: i64, %ss2: i64):
        %q = arith.divsi %mm2, %c10 : i64
        %s3 = arith.subi %ss2, %c1 : i64
        scf.yield %q, %s3 : i64, i64
      }
      %small = arith.cmpi sle, %nm#1, %c18 : i64
      %ok = arith.andi %fit#1, %small : i1
      scf.if %ok {
        layout.store %kdec, %v, @attr_val::@kind : i64, !llvm.ptr
        layout.store %nm#0, %v, @attr_val::@num : i64, !llvm.ptr
        layout.store %nm#1, %v, @attr_val::@scale : i64, !llvm.ptr
      }
    }
    return
  }
  // Prints an attribute value: integer, decimal (at least one fraction
  // digit) or the string bytes.
  func.func private @put_val(%ctx: !llvm.ptr, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c10 = arith.constant 10 : i64
    %zero = arith.constant 48 : i8
    %kstr = layout.constant @ATTR_STR
    %kint = layout.constant @ATTR_INT
    %kind = layout.load %v, @attr_val::@kind : !llvm.ptr -> i64
    %num = layout.load %v, @attr_val::@num : !llvm.ptr -> i64
    %isstr = arith.cmpi eq, %kind, %kstr : i64
    %isint = arith.cmpi eq, %kind, %kint : i64
    %r = scf.if %isstr -> (i64) {
      %p = layout.load %v, @attr_val::@ptr : !llvm.ptr -> !llvm.ptr
      %n = layout.load %v, @attr_val::@len : !llvm.ptr -> i64
      %w = llvm.call @sh_write(%ctx, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %w : i64
    } else {
      %r2 = scf.if %isint -> (i64) {
        %w = llvm.call @sh_puti(%ctx, %num) : (!llvm.ptr, i64) -> i64
        scf.yield %w : i64
      } else {
        // |num| as unsigned (INT64_MIN included), split at 10^scale.
        %sc = layout.load %v, @attr_val::@scale : !llvm.ptr -> i64
        %neg = arith.cmpi slt, %num, %c0 : i64
        scf.if %neg {
          %minus = arith.constant 45 : i8
          %w = llvm.call @sh_putc(%ctx, %minus) : (!llvm.ptr, i8) -> i64
        }
        %nabs = arith.subi %c0, %num : i64
        %abs = arith.select %neg, %nabs, %num : i64
        %pw = scf.for %j = %c0 to %sc step %c1 iter_args(%acc = %c1) -> (i64) : i64 {
          %x = arith.muli %acc, %c10 : i64
          scf.yield %x : i64
        }
        %ip = arith.divui %abs, %pw : i64
        %fp = arith.remui %abs, %pw : i64
        %w1 = llvm.call @sh_putu(%ctx, %ip) : (!llvm.ptr, i64) -> i64
        %dot = arith.constant 46 : i8
        %w2 = llvm.call @sh_putc(%ctx, %dot) : (!llvm.ptr, i8) -> i64
        %nofrac = arith.cmpi eq, %sc, %c0 : i64
        %w3 = scf.if %nofrac -> (i64) {
          %x = llvm.call @sh_putc(%ctx, %zero) : (!llvm.ptr, i8) -> i64
          scf.yield %x : i64
        } else {
          %x = llvm.call @sh_putpad(%ctx, %fp, %sc, %zero) : (!llvm.ptr, i64, i64, i8) -> i64
          scf.yield %x : i64
        }
        scf.yield %w3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }
  // attr_scan callbacks (cx = shell context): "key=value" lines, or the
  // value alone.  A closed output stops the scan.
  func.func private @cb_ls(%ctx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %eq = arith.constant 61 : i8
    %a = llvm.call @sh_write(%ctx, %kp, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %b = llvm.call @sh_putc(%ctx, %eq) : (!llvm.ptr, i8) -> i64
    %c = func.call @put_val(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %nl = arith.constant 10 : i8
    %d = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    %bad = arith.cmpi slt, %d, %c0 : i64
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }
  func.func private @cb_get(%ctx: !llvm.ptr, %kp: !llvm.ptr, %kl: i64, %v: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c = func.call @put_val(%ctx, %v) : (!llvm.ptr, !llvm.ptr) -> i64
    %nl = arith.constant 10 : i8
    %d = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    %bad = arith.cmpi slt, %d, %c0 : i64
    %r = arith.extui %bad : i1 to i64
    return %r : i64
  }
  // obj attr <id> set <key> <value...> | get <key> | rm <key> | ls [<snap>]
  func.func private @do_attr(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c512 = arith.constant 512 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @e_attr : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %sset = llvm.mlir.addressof @s_set : !llvm.ptr
    %sget = llvm.mlir.addressof @s_get : !llvm.ptr
    %srm = llvm.mlir.addressof @s_rm : !llvm.ptr
    %sls = llvm.mlir.addressof @s_ls : !llvm.ptr
    %isset0 = llvm.call @sh_arg_is(%ctx, %c3, %sset) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isget0 = llvm.call @sh_arg_is(%ctx, %c3, %sget) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isrm0 = llvm.call @sh_arg_is(%ctx, %c3, %srm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isls0 = llvm.call @sh_arg_is(%ctx, %c3, %sls) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %ge6 = arith.cmpi uge, %argc, %c6 : i64
    %eq5 = arith.cmpi eq, %argc, %c5 : i64
    %eq4 = arith.cmpi eq, %argc, %c4 : i64
    %isset = arith.andi %isset0, %ge6 : i1
    %isget = arith.andi %isget0, %eq5 : i1
    %isrm = arith.andi %isrm0, %eq5 : i1
    %ls45 = arith.ori %eq4, %eq5 : i1
    %isls = arith.andi %isls0, %ls45 : i1
    %op0 = arith.select %isset, %c1, %c0 : i64
    %op1 = arith.select %isget, %c2, %op0 : i64
    %op2 = arith.select %isrm, %c3, %op1 : i64
    %op = arith.select %isls, %c4, %op2 : i64
    %none = arith.cmpi eq, %op, %c0 : i64
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %pe = func.call @arg_id(%ctx, %c2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %r = scf.if %none -> (i64) {
      %u = func.call @usage(%ctx) : (!llvm.ptr) -> i64
      scf.yield %u : i64
    } else {
      %pbad = arith.cmpi ne, %pe, %c0 : i64
      %r2 = scf.if %pbad -> (i64) {
        %f = llvm.call @sh_fail(%ctx, %m, %pe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      } else {
        %id = llvm.load %idp : !llvm.ptr -> i64
        %key = llvm.call @sh_arg(%ctx, %c4) : (!llvm.ptr, i64) -> !llvm.ptr
        %kl = llvm.call @sh_arglen(%ctx, %c4) : (!llvm.ptr, i64) -> i64
        %opi = arith.index_cast %op : i64 to index
        %x = scf.index_switch %opi -> i64
        case 1 {
          %fj = arith.constant false
          %j:2 = func.call @sh_arg_join(%ctx, %c5, %fj) : (!llvm.ptr, i64, i1) -> (!llvm.ptr, i64)
          %joined = arith.cmpi sge, %j#1, %c0 : i64
          %s = scf.if %joined -> (i64) {
            %vs = layout.size @attr_val
            %v = llvm.alloca %vs x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
            func.call @parse_val(%j#0, %j#1, %v) : (!llvm.ptr, i64, !llvm.ptr) -> ()
            %s1 = llvm.call @attr_set(%st, %id, %key, %kl, %v) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
            %ok = arith.cmpi eq, %s1, %c0 : i64
            scf.if %ok {
              %c = func.call @cb_ls(%ctx, %key, %kl, %v) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
            }
            llvm.call @free(%j#0) : (!llvm.ptr) -> ()
            scf.yield %s1 : i64
          } else {
            scf.yield %j#1 : i64
          }
          scf.yield %s : i64
        }
        case 2 {
          %cb = work.fn_addr @cb_get
          %s = llvm.call @attr_scan(%st, %id, %c0, %key, %kl, %cb, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %s : i64
        }
        case 3 {
          %s = llvm.call @attr_del(%st, %id, %key, %kl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
          %ok = arith.cmpi eq, %s, %c0 : i64
          scf.if %ok {
            %mr = llvm.mlir.addressof @m_rmattr : !llvm.ptr
            func.call @str(%ctx, %mr) : (!llvm.ptr, !llvm.ptr) -> ()
            %w = llvm.call @sh_write(%ctx, %key, %kl) : (!llvm.ptr, !llvm.ptr, i64) -> i64
            func.call @nl(%ctx) : (!llvm.ptr) -> ()
          }
          scf.yield %s : i64
        }
        default {
          %snp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
          llvm.store %c0, %snp : i64, !llvm.ptr
          %e = scf.if %eq5 -> (i64) {
            %y = func.call @arg_id(%ctx, %c4, %snp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %c0 : i64
          }
          %eok = arith.cmpi eq, %e, %c0 : i64
          %s = scf.if %eok -> (i64) {
            %snap = llvm.load %snp : !llvm.ptr -> i64
            %cb = work.fn_addr @cb_ls
            %y = llvm.call @attr_scan(%st, %id, %snap, %z, %c0, %cb, %ctx) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
            scf.yield %y : i64
          } else {
            scf.yield %e : i64
          }
          scf.yield %s : i64
        }
        %f = func.call @check(%ctx, %m, %x) : (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %f : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // Index of the first byte ch in p[from, n), or -1.
  func.func private @index_of(%p: !llvm.ptr, %from: i64, %n: i64, %ch: i8) -> i64 {
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %r = scf.while (%i = %from) : (i64) -> i64 {
      %inr = arith.cmpi slt, %i, %n : i64
      %go = scf.if %inr -> (i1) {
        %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %c = llvm.load %q : !llvm.ptr -> i8
        %ne = arith.cmpi ne, %c, %ch : i8
        scf.yield %ne : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      scf.condition(%go) %i : i64
    } do {
    ^bb0(%i: i64):
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %i1 : i64
    }
    %found = arith.cmpi slt, %r, %n : i64
    %out = arith.select %found, %r, %cm1 : i64
    return %out : i64
  }

  // Predicate word p[0, n) into pred (@attr_pred, alt left as is): key,
  // key=value or key=[lo,hi], values parsed into lov / hiv.
  func.func private @parse_pred(%p: !llvm.ptr, %n: i64, %pred: !llvm.ptr, %lov: !llvm.ptr, %hiv: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %eqc = arith.constant 61 : i8
    %lb = arith.constant 91 : i8
    %rb = arith.constant 93 : i8
    %comma = arith.constant 44 : i8
    %e = func.call @index_of(%p, %c0, %n, %eqc) : (!llvm.ptr, i64, i64, i8) -> i64
    %has = arith.cmpi sge, %e, %c0 : i64
    %kl = arith.select %has, %e, %n : i64
    layout.store %p, %pred, @attr_pred::@key : !llvm.ptr, !llvm.ptr
    layout.store %kl, %pred, @attr_pred::@klen : i64, !llvm.ptr
    layout.store %z, %pred, @attr_pred::@lo : !llvm.ptr, !llvm.ptr
    layout.store %z, %pred, @attr_pred::@hi : !llvm.ptr, !llvm.ptr
    scf.if %has {
      %e1 = arith.addi %e, %c1 : i64
      %v = llvm.getelementptr %p[%e1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %vl = arith.subi %n, %e1 : i64
      %two = arith.cmpi uge, %vl, %c2 : i64
      // A range: "[", lo, ",", hi, "]".
      %cpos = scf.if %two -> (i64) {
        %f = llvm.load %v : !llvm.ptr -> i8
        %vlm = arith.subi %vl, %c1 : i64
        %lp = llvm.getelementptr %v[%vlm] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %l = llvm.load %lp : !llvm.ptr -> i8
        %isl = arith.cmpi eq, %f, %lb : i8
        %isr = arith.cmpi eq, %l, %rb : i8
        %br = arith.andi %isl, %isr : i1
        %cp = scf.if %br -> (i64) {
          %x = func.call @index_of(%v, %c1, %vlm, %comma) : (!llvm.ptr, i64, i64, i8) -> i64
          scf.yield %x : i64
        } else {
          %m = arith.constant -1 : i64
          scf.yield %m : i64
        }
        scf.yield %cp : i64
      } else {
        %m = arith.constant -1 : i64
        scf.yield %m : i64
      }
      %range = arith.cmpi sgt, %cpos, %c0 : i64
      scf.if %range {
        %lo = llvm.getelementptr %v[1] : (!llvm.ptr) -> !llvm.ptr, i8
        %lol = arith.subi %cpos, %c1 : i64
        %c1p = arith.addi %cpos, %c1 : i64
        %hi = llvm.getelementptr %v[%c1p] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hl0 = arith.subi %vl, %cpos : i64
        %hil = arith.subi %hl0, %c2 : i64
        func.call @parse_val(%lo, %lol, %lov) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        func.call @parse_val(%hi, %hil, %hiv) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        layout.store %lov, %pred, @attr_pred::@lo : !llvm.ptr, !llvm.ptr
        layout.store %hiv, %pred, @attr_pred::@hi : !llvm.ptr, !llvm.ptr
      } else {
        func.call @parse_val(%v, %vl, %lov) : (!llvm.ptr, i64, !llvm.ptr) -> ()
        layout.store %lov, %pred, @attr_pred::@lo : !llvm.ptr, !llvm.ptr
      }
    }
    return
  }

  // roaring_foreach callback of obj find: an object reference.
  func.func private @cb_find(%ctx: !llvm.ptr, %oid: i64) -> i64 {
    %r = llvm.call @sh_emit_obj(%ctx, %oid) : (!llvm.ptr, i64) -> i64
    return %r : i64
  }

  // obj find <pred>... [or <pred>...]
  func.func private @do_find(%ctx: !llvm.ptr, %st: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %epipe = arith.constant -32 : i64
    %z = llvm.mlir.zero : !llvm.ptr
    %m = llvm.mlir.addressof @e_find : !llvm.ptr
    %sor = llvm.mlir.addressof @s_or : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %psz = layout.size @attr_pred
    %vs = layout.size @attr_val
    %pb = arith.muli %psz, %c16 : i64
    %preds = llvm.alloca %pb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %vb0 = arith.muli %vs, %c16 : i64
    %vb = arith.muli %vb0, %c2 : i64
    %vals = llvm.alloca %vb x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    // (predicates, an `or` pending, malformed)
    %q:3 = scf.for %w = %c2 to %argc step %c1 iter_args(%np = %c0, %alt = %c0, %bad = %c0) -> (i64, i64, i64) : i64 {
      %isor = llvm.call @sh_arg_is(%ctx, %w, %sor) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %r:3 = scf.if %isor -> (i64, i64, i64) {
        %first = arith.cmpi eq, %np, %c0 : i64
        %twice = arith.cmpi ne, %alt, %c0 : i64
        %wrong = arith.ori %first, %twice : i1
        %b1 = arith.select %wrong, %c1, %bad : i64
        scf.yield %np, %c1, %b1 : i64, i64, i64
      } else {
        %p = llvm.call @sh_arg(%ctx, %w) : (!llvm.ptr, i64) -> !llvm.ptr
        %pl = llvm.call @sh_arglen(%ctx, %w) : (!llvm.ptr, i64) -> i64
        %off = arith.muli %np, %psz : i64
        %pr = llvm.getelementptr %preds[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %np2 = arith.muli %np, %c2 : i64
        %lo_o = arith.muli %np2, %vs : i64
        %lov = llvm.getelementptr %vals[%lo_o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %hiv = llvm.getelementptr %lov[%vs] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @parse_pred(%p, %pl, %pr, %lov, %hiv) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
        layout.store %alt, %pr, @attr_pred::@alt : i64, !llvm.ptr
        %np1 = arith.addi %np, %c1 : i64
        scf.yield %np1, %c0, %bad : i64, i64, i64
      }
      scf.yield %r#0, %r#1, %r#2 : i64, i64, i64
    }
    %dangling = arith.cmpi ne, %q#1, %c0 : i64
    %malformed = arith.cmpi ne, %q#2, %c0 : i64
    %badq = arith.ori %dangling, %malformed : i1
    %slot = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %n = scf.if %badq -> (i64) {
      scf.yield %einval : i64
    } else {
      %x = llvm.call @attr_select(%st, %preds, %q#0, %slot) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      scf.yield %x : i64
    }
    %bad = arith.cmpi slt, %n, %c0 : i64
    %r = scf.if %bad -> (i64) {
      %f = llvm.call @sh_fail(%ctx, %m, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %bm = llvm.load %slot : !llvm.ptr -> !llvm.ptr
      %cb = work.fn_addr @cb_find
      %e = llvm.call @roaring_foreach(%bm, %cb, %ctx) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
      llvm.call @roaring_free(%bm) : (!llvm.ptr) -> ()
      %ok = arith.cmpi eq, %e, %c0 : i64
      %closed = arith.cmpi eq, %e, %epipe : i64
      %r2 = scf.if %ok -> (i64) {
        %a = llvm.call @sh_putu(%ctx, %n) : (!llvm.ptr, i64) -> i64
        %mo = llvm.mlir.addressof @m_objects : !llvm.ptr
        func.call @str(%ctx, %mo) : (!llvm.ptr, !llvm.ptr) -> ()
        scf.yield %c0 : i64
      } else {
        // A closed output (e.g. `| head`) ends the listing quietly.
        %r3 = scf.if %closed -> (i64) {
          scf.yield %c0 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %m, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %r3 : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  // obj read (no id): each object reference among the input records
  // becomes a span of the whole object, which a text sink prints as its
  // bytes; other records pass on unchanged.  A reference to a missing
  // object is reported and skipped.
  func.func private @refs_step(%ctx: !llvm.ptr, %type: i64, %data: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %tobj = layout.constant @REC_OBJ
    %isobj = arith.cmpi eq, %type, %tobj : i64
    cf.cond_br %isobj, ^ref, ^pass
  ^pass:
    %e = llvm.call @sh_emit(%ctx, %type, %data, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%e : i64)
  ^ref:
    %id = llvm.load %data : !llvm.ptr -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
    %gone = arith.cmpi slt, %size, %c0 : i64
    cf.cond_br %gone, ^missing, ^span
  ^missing:
    %m = llvm.mlir.addressof @e_read : !llvm.ptr
    %f = llvm.call @sh_fail(%ctx, %m, %size) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%c0 : i64)
  ^span:
    %w = llvm.call @sh_emit_span(%ctx, %id, %c0, %size) : (!llvm.ptr, i64, i64, i64) -> i64
    cf.br ^ret(%w : i64)
  ^ret(%r: i64):
    return %r : i64
  }
  func.func private @refs_end(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    return %c0 : i64
  }

  func.func @sh_cmd_obj(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %enodev = arith.constant -19 : i64
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %nostore = llvm.icmp "eq" %st, %null : !llvm.ptr
    // Subcommand: 1 create ... 13 find, with its word count; 0 usage.
    %scr = llvm.mlir.addressof @s_create : !llvm.ptr
    %sap = llvm.mlir.addressof @s_append : !llvm.ptr
    %srd = llvm.mlir.addressof @s_read : !llvm.ptr
    %swr = llvm.mlir.addressof @s_write : !llvm.ptr
    %srm = llvm.mlir.addressof @s_rm : !llvm.ptr
    %scl = llvm.mlir.addressof @s_clone : !llvm.ptr
    %ssn = llvm.mlir.addressof @s_snapshot : !llvm.ptr
    %sls = llvm.mlir.addressof @s_ls : !llvm.ptr
    %sst = llvm.mlir.addressof @s_stat : !llvm.ptr
    %scn = llvm.mlir.addressof @s_clean : !llvm.ptr
    %sgt = llvm.mlir.addressof @s_get : !llvm.ptr
    %sat = llvm.mlir.addressof @s_attr : !llvm.ptr
    %sfd = llvm.mlir.addressof @s_find : !llvm.ptr
    %iscr = llvm.call @sh_arg_is(%ctx, %c1, %scr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isap = llvm.call @sh_arg_is(%ctx, %c1, %sap) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isrd = llvm.call @sh_arg_is(%ctx, %c1, %srd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iswr = llvm.call @sh_arg_is(%ctx, %c1, %swr) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isrm = llvm.call @sh_arg_is(%ctx, %c1, %srm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iscl = llvm.call @sh_arg_is(%ctx, %c1, %scl) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %issn = llvm.call @sh_arg_is(%ctx, %c1, %ssn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isls = llvm.call @sh_arg_is(%ctx, %c1, %sls) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isst = llvm.call @sh_arg_is(%ctx, %c1, %sst) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %iscn = llvm.call @sh_arg_is(%ctx, %c1, %scn) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isgt = llvm.call @sh_arg_is(%ctx, %c1, %sgt) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isat = llvm.call @sh_arg_is(%ctx, %c1, %sat) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %isfd = llvm.call @sh_arg_is(%ctx, %c1, %sfd) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %snrm = llvm.call @sh_arg_is(%ctx, %c2, %srm) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %two = arith.cmpi eq, %argc, %c2 : i64
    %three = arith.cmpi eq, %argc, %c3 : i64
    %four = arith.cmpi eq, %argc, %c4 : i64
    %ge3 = arith.cmpi uge, %argc, %c3 : i64
    %ge4 = arith.cmpi uge, %argc, %c4 : i64
    %le4 = arith.cmpi ule, %argc, %c4 : i64
    %le5 = arith.cmpi ule, %argc, %c5 : i64
    %c34 = arith.andi %ge3, %le4 : i1
    %c35 = arith.andi %ge3, %le5 : i1
    %c24 = arith.cmpi ule, %argc, %c4 : i64
    %ok1 = arith.andi %iscr, %ge3 : i1
    %ok2 = arith.andi %isap, %ge4 : i1
    %rd34 = arith.ori %three, %four : i1
    %ok3 = arith.andi %isrd, %rd34 : i1
    %ok4 = arith.andi %iswr, %ge4 : i1
    %ok5 = arith.andi %isrm, %three : i1
    %ok6 = arith.andi %iscl, %three : i1
    %ok7 = arith.andi %issn, %two : i1
    %snobj0 = arith.andi %issn, %three : i1
    %t = arith.constant true
    %notrm = arith.xori %snrm, %t : i1
    %ok8b = arith.andi %snobj0, %notrm : i1
    %snrm4 = arith.andi %issn, %four : i1
    %ok9 = arith.andi %snrm4, %snrm : i1
    %ok10 = arith.andi %isls, %two : i1
    %ok11 = arith.andi %isst, %two : i1
    %ok12 = arith.andi %iscn, %c24 : i1
    %ok13 = arith.andi %isgt, %four : i1
    %ok14 = arith.andi %isat, %ge4 : i1
    %ok15 = arith.andi %isfd, %ge3 : i1
    %ok16 = arith.andi %isrd, %two : i1
    %s1 = arith.select %ok1, %c1, %c0 : i64
    %k2 = arith.constant 2 : i64
    %s2 = arith.select %ok2, %k2, %s1 : i64
    %k3 = arith.constant 3 : i64
    %s3 = arith.select %ok3, %k3, %s2 : i64
    %k4 = arith.constant 4 : i64
    %s4 = arith.select %ok4, %k4, %s3 : i64
    %k5 = arith.constant 5 : i64
    %s5 = arith.select %ok5, %k5, %s4 : i64
    %k6 = arith.constant 6 : i64
    %s6 = arith.select %ok6, %k6, %s5 : i64
    %k7 = arith.constant 7 : i64
    %s7 = arith.select %ok7, %k7, %s6 : i64
    %k8 = arith.constant 8 : i64
    %s8 = arith.select %ok8b, %k8, %s7 : i64
    %k9 = arith.constant 9 : i64
    %s9 = arith.select %ok9, %k9, %s8 : i64
    %k10 = arith.constant 10 : i64
    %s10 = arith.select %ok10, %k10, %s9 : i64
    %k11 = arith.constant 11 : i64
    %s11 = arith.select %ok11, %k11, %s10 : i64
    %k12 = arith.constant 12 : i64
    %s12 = arith.select %ok12, %k12, %s11 : i64
    %k13 = arith.constant 13 : i64
    %s13 = arith.select %ok13, %k13, %s12 : i64
    %k14 = arith.constant 14 : i64
    %s14 = arith.select %ok14, %k14, %s13 : i64
    %k15 = arith.constant 15 : i64
    %s15 = arith.select %ok15, %k15, %s14 : i64
    %k16 = arith.constant 16 : i64
    %sub = arith.select %ok16, %k16, %s15 : i64
    %r = scf.if %nostore -> (i64) {
      %m = llvm.mlir.addressof @s_obj : !llvm.ptr
      %f = llvm.call @sh_fail(%ctx, %m, %enodev) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      scf.yield %f : i64
    } else {
      %si = arith.index_cast %sub : i64 to index
      %f = arith.constant false
      %x = scf.index_switch %si -> i64
      case 1 {
        %v = func.call @do_create(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 2 {
        %v = func.call @do_write(%ctx, %st, %t) : (!llvm.ptr, !llvm.ptr, i1) -> i64
        scf.yield %v : i64
      }
      case 3 {
        %v = func.call @do_read(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 4 {
        %v = func.call @do_write(%ctx, %st, %f) : (!llvm.ptr, !llvm.ptr, i1) -> i64
        scf.yield %v : i64
      }
      case 5 {
        %v = func.call @do_id_op(%ctx, %st, %c2, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 6 {
        %v = func.call @do_id_op(%ctx, %st, %c2, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 7 {
        %v = func.call @do_snapshot(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 8 {
        %v = func.call @do_obj_snapshot(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 9 {
        %v = func.call @do_id_op(%ctx, %st, %c3, %c2) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
        scf.yield %v : i64
      }
      case 10 {
        %v = func.call @do_ls(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 11 {
        %v = func.call @do_stat(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 12 {
        %v = func.call @do_clean(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 13 {
        %v = func.call @do_get(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 14 {
        %v = func.call @do_attr(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 15 {
        %v = func.call @do_find(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      case 16 {
        %step = work.fn_addr @refs_step
        %end = work.fn_addr @refs_end
        %null2 = llvm.mlir.zero : !llvm.ptr
        %v = llvm.call @sh_xf(%ctx, %step, %end, %null2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      default {
        // The remaining subcommands (apps/cmd_objx.mlir; usage when none
        // matches).
        %v = llvm.call @obj_more(%ctx, %st) : (!llvm.ptr, !llvm.ptr) -> i64
        scf.yield %v : i64
      }
      scf.yield %x : i64
    }
    return %r : i64
  }
}
