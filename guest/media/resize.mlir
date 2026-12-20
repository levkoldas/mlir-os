// Resize-and-compress job (spec 32.7: "a large image exposes coarse tiles;
// the resize uses a compiled kernel and a bounded pool of intermediate
// tiles; the visible preview can depend on a subset of completed tiles,
// while final storage compression continues as independent children whose
// CPU time still belongs to the command").  The engine of the `resize`
// shell command (apps/cmd_media.mlir).
//
// resize_png(src, sw, sh, dw, dh, gate, gctx, out) area-scales a decoded
// sw x sh image to dw x dh and encodes it as a PNG, tile by tile:
//   * Tiles are the PNG's mARK segments (codec/pngenc.mlir, the one
//     segmented PNG writer): png_seg_count of the destination's filtered
//     bytes, about PNG_SEG_BYTES each, segment k's rows from png_mark_row.
//     One tile runs on the calling task; more spawn a task per tile
//     (children inherit the caller's job, so their CPU time is the
//     command's; sched/job.mlir progress counts tiles done of planned).
//   * Each tile scales its rows straight into the destination (the
//     streaming area scaler, media/scale.mlir), filters them
//     (png_filter_rows; a tile after the first stands alone: its first row
//     uses None or Sub only) and deflates them as one zlib segment
//     (deflate_encode: byte aligned and non-final except for the last
//     tile, pigz's scheme) with the band's Adler-32, then takes the CRC of
//     its IDAT (png_idat_crc; tile 0's starts with the zlib header).
//   * Intermediate tiles live in an asynchronous arena (mm/aarena.mlir):
//     a plan of the filtered band and its IDAT data, min(parallel width at
//     the call (sched/width.mlir: 1 + idle CPUs, 1 under host steal),
//     RESIZE_BUDGET / instance bytes, tiles) instances, at least 1.  The
//     caller acquires an instance before spawning a tile (it blocks while
//     every instance is in flight: the backpressure bounds memory to the
//     budget), and the tile task returns it after its IDAT was appended.
//   * IDATs are appended in tile order (each task waits for its turn on
//     its own wait object, which the previous tile signals) after the
//     signature, IHDR and mARK (png_head) of the PNG being assembled, a
//     GRP_CHUNK block (mm/group.mlir); the Adler-32s combine in O(1) each
//     (adler32_combine), the last tile appends the stream's Adler-32 and
//     continues its CRC over those 4 bytes, and IEND closes the file
//     (png_end).  The turn holder only copies its IDAT (png_idat_put).
//   * Preview: with a display (compositor_surface_size) and no desktop
//     (desk_hub_state null: under the desktop the command opens the result
//     in a viewer window, apps/cmd_media.mlir), every finished
//     tile scales its own rows on into a display-sized preview (the
//     preview rows it alone determines, scale_area_rows), and a tile that
//     finds no preview presented within the last frame (VIEW_FRAME_NS)
//     presents it: previews follow the completed subset of tiles and are
//     coalesced to the frame rate; the complete preview is presented last
//     (the screen presenter, render/screen.mlir: centred over a black
//     letterbox; the last one reported as "screen: presented ...").
//   * Cancellation: gate(gctx) -> 0 | -ECANCELED (the shell's sh_job_gate;
//     null: none) before each tile; a cancelled job spawns no more tiles,
//     tiles not yet working skip their work, and the result is -ECANCELED.
// The colour type is the source's (png_colour_type; area averages keep
// opaque and grey images so).  The PNG decodes to exactly scale_area's
// pixels, its segments inflate in parallel (png.mlir's mARK decode), and
// whenever the scaled pixels' own colour type is the source's it is byte
// for byte png_encode's file of them at RESIZE_LEVEL (test_resize_png).
// out = {png (GRP_CHUNK block, freed with free), tiles, instances,
// bytes per instance, previews}.  Returns the PNG's bytes | -EINVAL |
// -ENOMEM | -ECANCELED.  Cost: O(sh (sw + dw) + dh dw) scaling plus
// deflate, spread over the tiles; memory: the destination, the preview,
// the PNG and the plan instances.
module {
  llvm.mlir.global internal constant @tag_screen("screen\00")
  func.func private @sched_parallel_width() -> i64
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @wait_init(!llvm.ptr)
  llvm.func @wait_reset(!llvm.ptr)
  llvm.func @monotonic_ns() -> i64
  llvm.func @sched_job_progress(i64, i64)
  llvm.func @grp_alloc(i64, i64) -> !llvm.ptr
  llvm.func @aa_plan_new(i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @aa_acquire(!llvm.ptr) -> i64
  llvm.func @aa_buf(!llvm.ptr, i64, i64) -> !llvm.ptr
  llvm.func @aa_drop(!llvm.ptr, i64)
  llvm.func @aa_cancel(!llvm.ptr)
  llvm.func @aa_plan_free(!llvm.ptr)
  llvm.func @aa_stat(!llvm.ptr, i64) -> i64
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
  llvm.func @scale_area_rows(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area_new(!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
  llvm.func @scale_area_need(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @scale_area_push(!llvm.ptr, !llvm.ptr)
  llvm.func @scale_area_free(!llvm.ptr)
  llvm.func @png_colour_type(!llvm.ptr, i64) -> i64
  llvm.func @png_bpp(i64) -> i64
  llvm.func @png_filter_rows(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_seg_count(i64, i64) -> i64
  llvm.func @png_mark_row(i64, i64, i64) -> i64
  llvm.func @png_head(!llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @png_deflate(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
  llvm.func @png_join(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @png_place(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @png_end(!llvm.ptr, i64) -> i64
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @desk_hub_state() -> !llvm.ptr
  llvm.func @screen_show_words(!llvm.ptr, i64, i64, !llvm.ptr) -> i64

  // Scales destination rows [y0, y1) of a sw x sh source into a dw x dh
  // image; 0 | -ENOMEM.
  func.func private @scale_rows(%src: !llvm.ptr, %sw: i64, %sh: i64, %dst: !llvm.ptr, %dw: i64, %dh: i64,
                                %y0: i64, %y1: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %dstride = arith.muli %dw, %c4 : i64
    %sc = llvm.call @scale_area_new(%dst, %dstride, %sw, %sh, %dw, %dh, %y0, %y1) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, i64) -> !llvm.ptr
    %none = llvm.icmp "eq" %sc, %null : !llvm.ptr
    %r = scf.if %none -> (i64) {
      scf.yield %enomem : i64
    } else {
      %need = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %k = llvm.call @scale_area_need(%sc, %need) : (!llvm.ptr, !llvm.ptr) -> i64
      %nb = llvm.getelementptr %need[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %first = llvm.load %need : !llvm.ptr -> i64
      %end = llvm.load %nb : !llvm.ptr -> i64
      %row = arith.muli %sw, %c4 : i64
      scf.for %sy = %first to %end step %c1 : i64 {
        %so = arith.muli %sy, %row : i64
        %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.call @scale_area_push(%sc, %sp) : (!llvm.ptr, !llvm.ptr) -> ()
      }
      llvm.call @scale_area_free(%sc) : (!llvm.ptr) -> ()
      scf.yield %c0 : i64
    }
    return %r : i64
  }

  // Presents the preview unless one was presented within the last frame.
  func.func private @maybe_preview(%j: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %pv = layout.load %j, @rsz_job::@pv : !llvm.ptr -> !llvm.ptr
    %has = llvm.icmp "ne" %pv, %null : !llvm.ptr
    scf.if %has {
      %frame = layout.constant @VIEW_FRAME_NS
      %now = llvm.call @monotonic_ns() : () -> i64
      %sp = layout.addr %j, @rsz_job::@shown_ns : !llvm.ptr
      %last = llvm.load %sp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %since = arith.subi %now, %last : i64
      %due = arith.cmpi sge, %since, %frame : i64
      scf.if %due {
        %pair = llvm.cmpxchg %sp, %last, %now acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
        %won = llvm.extractvalue %pair[1] : !llvm.struct<(i64, i1)>
        scf.if %won {
          %pw = layout.load %j, @rsz_job::@pw : !llvm.ptr -> i64
          %ph = layout.load %j, @rsz_job::@ph : !llvm.ptr -> i64
          %nt = llvm.mlir.zero : !llvm.ptr
          %r = llvm.call @screen_show_words(%pv, %pw, %ph, %nt) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
          %np = layout.addr %j, @rsz_job::@previews : !llvm.ptr
          %o = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
        }
      }
    }
    return
  }

  func.func private @fail(%j: !llvm.ptr, %e: i64) {
    %c0 = arith.constant 0 : i64
    %ep = layout.addr %j, @rsz_job::@err : !llvm.ptr
    %pair = llvm.cmpxchg %ep, %c0, %e acq_rel monotonic {alignment = 8 : i64} : !llvm.ptr, i64
    return
  }

  // One tile: scale, filter and deflate its rows, then append in order.
  func.func private @tile_main(%t: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %true = arith.constant true
    %null = llvm.mlir.zero : !llvm.ptr
    %enomem = arith.constant -12 : i64
    %j = layout.load %t, @rsz_tile::@job : !llvm.ptr -> !llvm.ptr
    %i = layout.load %t, @rsz_tile::@index : !llvm.ptr -> i64
    %inst = layout.load %t, @rsz_tile::@inst : !llvm.ptr -> i64
    %plan = layout.load %j, @rsz_job::@plan : !llvm.ptr -> !llvm.ptr
    %src = layout.load %j, @rsz_job::@src : !llvm.ptr -> !llvm.ptr
    %sw = layout.load %j, @rsz_job::@sw : !llvm.ptr -> i64
    %sh = layout.load %j, @rsz_job::@sh : !llvm.ptr -> i64
    %dst = layout.load %j, @rsz_job::@dst : !llvm.ptr -> !llvm.ptr
    %dw = layout.load %j, @rsz_job::@dw : !llvm.ptr -> i64
    %dh = layout.load %j, @rsz_job::@dh : !llvm.ptr -> i64
    %ct = layout.load %j, @rsz_job::@ct : !llvm.ptr -> i64
    %tiles = layout.load %j, @rsz_job::@tiles : !llvm.ptr -> i64
    // Segment i's rows (png_mark_row; the last ends at dh).
    %y0 = llvm.call @png_mark_row(%dh, %tiles, %i) : (i64, i64, i64) -> i64
    %i1 = arith.addi %i, %c1 : i64
    %y1 = llvm.call @png_mark_row(%dh, %tiles, %i1) : (i64, i64, i64) -> i64
    %lastt = arith.subi %tiles, %c1 : i64
    %ssz = layout.size @png_idat
    %sp = llvm.alloca %ssz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %cx = layout.load %j, @rsz_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %ex = layout.load %j, @rsz_job::@err atomic acquire : !llvm.ptr -> i64
    %quiet = arith.ori %cx, %ex : i64
    %live = arith.cmpi eq, %quiet, %c0 : i64
    %have = scf.if %live -> (i1) {
      %rs = func.call @scale_rows(%src, %sw, %sh, %dst, %dw, %dh, %y0, %y1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
      // The preview rows these destination rows alone determine.
      %pv = layout.load %j, @rsz_job::@pv : !llvm.ptr -> !llvm.ptr
      %haspv = llvm.icmp "ne" %pv, %null : !llvm.ptr
      scf.if %haspv {
        %pw = layout.load %j, @rsz_job::@pw : !llvm.ptr -> i64
        %ph = layout.load %j, @rsz_job::@ph : !llvm.ptr -> i64
        %pr = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
        %pk = llvm.call @scale_area_rows(%dh, %ph, %y0, %y1, %pr) : (i64, i64, i64, i64, !llvm.ptr) -> i64
        %prb = llvm.getelementptr %pr[1] : (!llvm.ptr) -> !llvm.ptr, i64
        %py0 = llvm.load %pr : !llvm.ptr -> i64
        %py1 = llvm.load %prb : !llvm.ptr -> i64
        %any = arith.cmpi slt, %py0, %py1 : i64
        scf.if %any {
          %r = func.call @scale_rows(%dst, %dw, %dh, %pv, %pw, %ph, %py0, %py1) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
        }
      }
      %scaled = arith.cmpi eq, %rs, %c0 : i64
      %ok = scf.if %scaled -> (i1) {
        %filt = llvm.call @aa_buf(%plan, %inst, %c0) : (!llvm.ptr, i64, i64) -> !llvm.ptr
        %flen = llvm.call @png_filter_rows(%dst, %dw, %y0, %y1, %ct, %filt, %i) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
        %filtered = arith.cmpi sge, %flen, %c0 : i64
        %encoded = scf.if %filtered -> (i1) {
          %comp = llvm.call @aa_buf(%plan, %inst, %c1) : (!llvm.ptr, i64, i64) -> !llvm.ptr
          %cap1 = layout.load %j, @rsz_job::@cap1 : !llvm.ptr -> i64
          %level = layout.constant @RESIZE_LEVEL
          %rc = llvm.call @png_deflate(%sp, %filt, %flen, %comp, %cap1, %level, %i, %lastt) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, i64, i64, i64, i64) -> i64
          %success = arith.cmpi eq, %rc, %c0 : i64
          scf.yield %success : i1
        } else {
          scf.yield %filtered : i1
        }
        scf.yield %encoded : i1
      } else {
        scf.yield %scaled : i1
      }
      %bad = arith.xori %ok, %true : i1
      scf.if %bad {
        func.call @fail(%j, %enomem) : (!llvm.ptr, i64) -> ()
      }
      %dp = layout.addr %j, @rsz_job::@done : !llvm.ptr
      %o = llvm.atomicrmw add %dp, %c1 monotonic : !llvm.ptr, i64
      llvm.call @sched_job_progress(%c1, %c0) : (i64, i64) -> ()
      func.call @maybe_preview(%j) : (!llvm.ptr) -> ()
      scf.yield %ok : i1
    } else {
      scf.yield %live : i1
    }
    // Wait for this tile's turn (its own wait object: one waiter); append;
    // pass the turn on to the next tile's object.
    %w = layout.addr %t, @rsz_tile::@turn : !llvm.ptr
    %tp = layout.addr %j, @rsz_job::@turn : !llvm.ptr
    scf.while : () -> () {
      llvm.call @wait_reset(%w) : (!llvm.ptr) -> ()
      %turn = llvm.load %tp atomic acquire {alignment = 8 : i64} : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %turn, %i : i64
      %wait = arith.xori %mine, %true : i1
      scf.condition(%wait)
    } do {
      %v = work.wait %w
      scf.yield
    }
    scf.if %have {
      %ad = layout.load %j, @rsz_job::@adler : !llvm.ptr -> i64
      %sum = llvm.call @png_join(%sp, %ad, %i, %lastt) : (!llvm.ptr, i64, i64, i64) -> i64
      layout.store %sum, %j, @rsz_job::@adler : i64, !llvm.ptr
      %out = layout.load %j, @rsz_job::@out : !llvm.ptr -> !llvm.ptr
      %pos = layout.load %j, @rsz_job::@pos : !llvm.ptr -> i64
      %np = llvm.call @png_place(%out, %pos, %sp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      layout.store %np, %j, @rsz_job::@pos : i64, !llvm.ptr
    }
    %next = arith.addi %i, %c1 : i64
    llvm.store %next, %tp atomic seq_cst {alignment = 8 : i64} : i64, !llvm.ptr
    %more = arith.cmpi ult, %next, %tiles : i64
    scf.if %more {
      %tv = layout.load %j, @rsz_job::@tv : !llvm.ptr -> !llvm.ptr
      %tsz = layout.size @rsz_tile
      %no = arith.muli %next, %tsz : i64
      %nt = llvm.getelementptr %tv[%no] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %nw = layout.addr %nt, @rsz_tile::@turn : !llvm.ptr
      work.wake %nw, %c0
    }
    llvm.call @aa_drop(%plan, %inst) : (!llvm.ptr, i64) -> ()
    return %c0 : i64
  }

  func.func @resize_png(%src: !llvm.ptr, %sw: i64, %sh: i64, %dw: i64, %dh: i64, %gate: !llvm.ptr, %gctx: !llvm.ptr,
                        %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c12 = arith.constant 12 : i64
    %c64 = arith.constant 64 : i64
    %c16383 = arith.constant 16383 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %ecanceled = arith.constant -125 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %true = arith.constant true
    scf.for %k = %c0 to %c5 step %c1 : i64 {
      %p = llvm.getelementptr %out[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %c0, %p : i64, !llvm.ptr
    }
    %b0 = arith.cmpi sle, %dw, %c0 : i64
    %b1 = arith.cmpi sle, %dh, %c0 : i64
    %bad = arith.ori %b0, %b1 : i1
    cf.cond_br %bad, ^ret(%einval : i64), ^setup
  ^setup:
    %n = arith.muli %dw, %dh : i64
    %nsrc = arith.muli %sw, %sh : i64
    %ct = llvm.call @png_colour_type(%src, %nsrc) : (!llvm.ptr, i64) -> i64
    %bpp = llvm.call @png_bpp(%ct) : (i64) -> i64
    %rowb = arith.muli %dw, %bpp : i64
    %stride = arith.addi %rowb, %c1 : i64
    // Tiles: the mARK segments; the first is the tallest.
    %rawn = arith.muli %stride, %dh : i64
    %tiles = llvm.call @png_seg_count(%rawn, %dh) : (i64, i64) -> i64
    %y1 = llvm.call @png_mark_row(%dh, %tiles, %c1) : (i64, i64, i64) -> i64
    %onetile = arith.cmpi eq, %tiles, %c1 : i64
    %trows = arith.select %onetile, %dh, %y1 : i64
    // Tile buffers: the filtered band, its IDAT data (the zlib header,
    // the segment as stored blocks at worst: 5 bytes per block of at most
    // 16383 bytes and the sync marker, the Adler-32).
    %fbytes = arith.muli %trows, %stride : i64
    %nblk = arith.divui %fbytes, %c16383 : i64
    %nblk2 = arith.addi %nblk, %c2 : i64
    %ovh = arith.muli %nblk2, %c5 : i64
    %cap1a = arith.addi %fbytes, %ovh : i64
    %cap1 = arith.addi %cap1a, %c64 : i64
    %ibuf = arith.addi %cap1, %c6 : i64
    %sizes = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %from = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %to = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %s1 = llvm.getelementptr %sizes[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %f1 = llvm.getelementptr %from[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %t1 = llvm.getelementptr %to[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %fbytes, %sizes : i64, !llvm.ptr
    llvm.store %ibuf, %s1 : i64, !llvm.ptr
    llvm.store %c0, %from : i64, !llvm.ptr
    llvm.store %c1, %f1 : i64, !llvm.ptr
    llvm.store %c1, %to : i64, !llvm.ptr
    llvm.store %c2, %t1 : i64, !llvm.ptr
    // Instances: min(parallel width, the budget's worth, tiles), >= 1.
    %cpus = func.call @sched_parallel_width() : () -> i64
    %budget = layout.constant @RESIZE_BUDGET
    %ibytes = arith.addi %fbytes, %ibuf : i64
    %nfit = arith.divui %budget, %ibytes : i64
    %k0 = arith.minui %cpus, %nfit : i64
    %k1 = arith.minui %k0, %tiles : i64
    %k = arith.maxui %k1, %c1 : i64
    %plan = llvm.call @aa_plan_new(%c2, %sizes, %from, %to, %k) : (i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    // The PNG: signature, IHDR and mARK (51 bytes at most), an IDAT of
    // at most 12 + the tile buffer per tile, IEND (12).
    %segs = arith.muli %tiles, %c12 : i64
    %idat = arith.muli %tiles, %ibuf : i64
    %osz = arith.addi %segs, %idat : i64
    %o0 = arith.addi %osz, %c64 : i64
    %chunk = layout.constant @GRP_CHUNK
    %png = llvm.call @grp_alloc(%chunk, %o0) : (i64, i64) -> !llvm.ptr
    %dbytes = arith.muli %n, %c4 : i64
    %dst = llvm.call @alloc(%dbytes) : (i64) -> !llvm.ptr
    %jsz = layout.size @rsz_job
    %j = llvm.call @alloc_zeroed(%jsz) : (i64) -> !llvm.ptr
    %tsz = layout.size @rsz_tile
    %tall = arith.muli %tsz, %tiles : i64
    %tv = llvm.call @alloc_zeroed(%tall) : (i64) -> !llvm.ptr
    %m0 = llvm.icmp "eq" %plan, %null : !llvm.ptr
    %m1 = llvm.icmp "eq" %png, %null : !llvm.ptr
    %m2 = llvm.icmp "eq" %dst, %null : !llvm.ptr
    %m3 = llvm.icmp "eq" %j, %null : !llvm.ptr
    %m4 = llvm.icmp "eq" %tv, %null : !llvm.ptr
    %ma = arith.ori %m0, %m1 : i1
    %mb = arith.ori %m2, %m3 : i1
    %mc = arith.ori %ma, %mb : i1
    %oom = arith.ori %mc, %m4 : i1
    cf.cond_br %oom, ^nomem, ^preview
  ^nomem:
    %hp = arith.xori %m0, %true : i1
    scf.if %hp {
      llvm.call @aa_plan_free(%plan) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%png) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%j) : (!llvm.ptr) -> ()
    llvm.call @free(%tv) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^preview:
    // A display-fitted preview when there is a display.
    %ss = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %ssh = llvm.getelementptr %ss[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rsz = llvm.call @compositor_surface_size(%ss, %ssh) : (!llvm.ptr, !llvm.ptr) -> i64
    %disp0 = arith.cmpi eq, %rsz, %c0 : i64
    // Under the desktop the result opens in a viewer window instead.
    %hub = llvm.call @desk_hub_state() : () -> !llvm.ptr
    %nohub = llvm.icmp "eq" %hub, %null : !llvm.ptr
    %disp = arith.andi %disp0, %nohub : i1
    %pv:3 = scf.if %disp -> (!llvm.ptr, i64, i64) {
      %sw2 = llvm.load %ss : !llvm.ptr -> i64
      %sh2 = llvm.load %ssh : !llvm.ptr -> i64
      %fit = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
      %fph = llvm.getelementptr %fit[1] : (!llvm.ptr) -> !llvm.ptr, i64
      %rf = llvm.call @scale_fit(%dw, %dh, %sw2, %sh2, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
      %pw = llvm.load %fit : !llvm.ptr -> i64
      %ph = llvm.load %fph : !llvm.ptr -> i64
      %pn = arith.muli %pw, %ph : i64
      %pb = arith.muli %pn, %c4 : i64
      %p = llvm.call @alloc_zeroed(%pb) : (i64) -> !llvm.ptr
      scf.yield %p, %pw, %ph : !llvm.ptr, i64, i64
    } else {
      scf.yield %null, %c0, %c0 : !llvm.ptr, i64, i64
    }
    layout.store %src, %j, @rsz_job::@src : !llvm.ptr, !llvm.ptr
    layout.store %sw, %j, @rsz_job::@sw : i64, !llvm.ptr
    layout.store %sh, %j, @rsz_job::@sh : i64, !llvm.ptr
    layout.store %dst, %j, @rsz_job::@dst : !llvm.ptr, !llvm.ptr
    layout.store %dw, %j, @rsz_job::@dw : i64, !llvm.ptr
    layout.store %dh, %j, @rsz_job::@dh : i64, !llvm.ptr
    layout.store %ct, %j, @rsz_job::@ct : i64, !llvm.ptr
    layout.store %tiles, %j, @rsz_job::@tiles : i64, !llvm.ptr
    layout.store %plan, %j, @rsz_job::@plan : !llvm.ptr, !llvm.ptr
    layout.store %cap1, %j, @rsz_job::@cap1 : i64, !llvm.ptr
    layout.store %png, %j, @rsz_job::@out : !llvm.ptr, !llvm.ptr
    layout.store %pv#0, %j, @rsz_job::@pv : !llvm.ptr, !llvm.ptr
    layout.store %pv#1, %j, @rsz_job::@pw : i64, !llvm.ptr
    layout.store %pv#2, %j, @rsz_job::@ph : i64, !llvm.ptr
    layout.store %tv, %j, @rsz_job::@tv : !llvm.ptr, !llvm.ptr
    %hb = llvm.call @png_head(%png, %dw, %dh, %ct, %tiles) : (!llvm.ptr, i64, i64, i64, i64) -> i64
    layout.store %hb, %j, @rsz_job::@pos : i64, !llvm.ptr
    scf.for %i = %c0 to %tiles step %c1 : i64 {
      %to3 = arith.muli %i, %tsz : i64
      %t3 = llvm.getelementptr %tv[%to3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %tw = layout.addr %t3, @rsz_tile::@turn : !llvm.ptr
      llvm.call @wait_init(%tw) : (!llvm.ptr) -> ()
    }
    llvm.call @sched_job_progress(%c0, %tiles) : (i64, i64) -> ()
    // Tiles: an instance each (blocking while all are in flight), then the
    // tile's task, or the tile itself for a small image.
    %nogate = llvm.icmp "eq" %gate, %null : !llvm.ptr
    %spawned = scf.for %i = %c0 to %tiles step %c1 iter_args(%sp = %c0) -> (i64) : i64 {
      %cont = arith.cmpi eq, %sp, %i : i64
      %next = scf.if %cont -> (i64) {
        %g = scf.if %nogate -> (i64) {
          scf.yield %c0 : i64
        } else {
          %r = llvm.call %gate(%gctx) : !llvm.ptr, (!llvm.ptr) -> i64
          scf.yield %r : i64
        }
        %stop = arith.cmpi ne, %g, %c0 : i64
        %inst = scf.if %stop -> (i64) {
          layout.store %c1, %j, @rsz_job::@cancelled atomic release : i64, !llvm.ptr
          llvm.call @aa_cancel(%plan) : (!llvm.ptr) -> ()
          scf.yield %ecanceled : i64
        } else {
          %a = llvm.call @aa_acquire(%plan) : (!llvm.ptr) -> i64
          scf.yield %a : i64
        }
        %got = arith.cmpi sge, %inst, %c0 : i64
        %sp1 = scf.if %got -> (i64) {
          %to2 = arith.muli %i, %tsz : i64
          %t = llvm.getelementptr %tv[%to2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          layout.store %j, %t, @rsz_tile::@job : !llvm.ptr, !llvm.ptr
          layout.store %i, %t, @rsz_tile::@index : i64, !llvm.ptr
          layout.store %inst, %t, @rsz_tile::@inst : i64, !llvm.ptr
          %one = arith.cmpi eq, %tiles, %c1 : i64
          scf.if %one {
            %r = func.call @tile_main(%t) : (!llvm.ptr) -> i64
          } else {
            %task = work.spawn @tile_main(%t) batch
            layout.store %task, %t, @rsz_tile::@task : !llvm.ptr, !llvm.ptr
          }
          %s2 = arith.addi %sp, %c1 : i64
          scf.yield %s2 : i64
        } else {
          scf.yield %sp : i64
        }
        scf.yield %sp1 : i64
      } else {
        scf.yield %sp : i64
      }
      scf.yield %next : i64
    }
    scf.for %i = %c0 to %spawned step %c1 : i64 {
      %to2 = arith.muli %i, %tsz : i64
      %t = llvm.getelementptr %tv[%to2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %task = layout.load %t, @rsz_tile::@task : !llvm.ptr -> !llvm.ptr
      %has = llvm.icmp "ne" %task, %null : !llvm.ptr
      scf.if %has {
        %r = work.join %task
      }
    }
    %cx = layout.load %j, @rsz_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %err = layout.load %j, @rsz_job::@err atomic acquire : !llvm.ptr -> i64
    %cut = arith.cmpi ne, %cx, %c0 : i64
    %failed = arith.cmpi ne, %err, %c0 : i64
    %e0 = arith.select %failed, %err, %c0 : i64
    %status = arith.select %cut, %ecanceled, %e0 : i64
    %ok = arith.cmpi eq, %status, %c0 : i64
    %res = scf.if %ok -> (i64) {
      // Every IDAT is in; IEND closes the file.
      %pos = layout.load %j, @rsz_job::@pos : !llvm.ptr -> i64
      %total = llvm.call @png_end(%png, %pos) : (!llvm.ptr, i64) -> i64
      // The complete preview.
      %pvp = layout.load %j, @rsz_job::@pv : !llvm.ptr -> !llvm.ptr
      %haspv = llvm.icmp "ne" %pvp, %null : !llvm.ptr
      scf.if %haspv {
        %pw = layout.load %j, @rsz_job::@pw : !llvm.ptr -> i64
        %ph = layout.load %j, @rsz_job::@ph : !llvm.ptr -> i64
        %c4p = arith.constant 4 : i64
        %pstride = arith.muli %pw, %c4p : i64
        %r = llvm.call @scale_area(%dst, %dw, %dh, %pvp, %pstride, %pw, %ph) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64) -> i64
        %tag = llvm.mlir.addressof @tag_screen : !llvm.ptr
        %s = llvm.call @screen_show_words(%pvp, %pw, %ph, %tag) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %np = layout.addr %j, @rsz_job::@previews : !llvm.ptr
        %o = llvm.atomicrmw add %np, %c1 monotonic : !llvm.ptr, i64
      }
      llvm.store %png, %out : !llvm.ptr, !llvm.ptr
      scf.yield %total : i64
    } else {
      llvm.call @free(%png) : (!llvm.ptr) -> ()
      scf.yield %status : i64
    }
    %o1 = llvm.getelementptr %out[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %o2 = llvm.getelementptr %out[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %o3 = llvm.getelementptr %out[3] : (!llvm.ptr) -> !llvm.ptr, i64
    %o4 = llvm.getelementptr %out[4] : (!llvm.ptr) -> !llvm.ptr, i64
    %ib = llvm.call @aa_stat(%plan, %c0) : (!llvm.ptr, i64) -> i64
    %pvs = layout.load %j, @rsz_job::@previews atomic monotonic : !llvm.ptr -> i64
    llvm.store %tiles, %o1 : i64, !llvm.ptr
    llvm.store %k, %o2 : i64, !llvm.ptr
    llvm.store %ib, %o3 : i64, !llvm.ptr
    llvm.store %pvs, %o4 : i64, !llvm.ptr
    llvm.call @aa_plan_free(%plan) : (!llvm.ptr) -> ()
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%pv#0) : (!llvm.ptr) -> ()
    llvm.call @free(%j) : (!llvm.ptr) -> ()
    llvm.call @free(%tv) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
