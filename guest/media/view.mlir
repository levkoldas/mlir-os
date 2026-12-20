// Image viewing: format detection, decoding to opaque 0xFFRRGGBB pixels and
// presentation on the display (the `view` shell command, apps/cmd_media.mlir,
// and the splash case's fixture test).
//
// image_probe(buf, len) -> format: by magic number (PNG signature, "GIF8",
// JPEG SOI + marker, "BM", "qoif", RIFF/WEBP, Netpbm "P5"/"P6"); any other
// buffer is TGA when tga_info accepts its header (TGA has no magic).  0 for
// none of them.  Codes: 1 png, 2 gif, 3 jpeg, 4 bmp, 5 qoi, 6 webp, 7 ppm
// (P5 graymaps included), 8 tga.  O(1) besides tga_info's O(1).
// image_format_name(format) -> NUL-terminated name.
// image_size(format, buf, len, out) -> 0 | -EINVAL: out = {width, height}
// from the format's header reader (png_info, gif_info, jpeg_info,
// bmp_parse, the QOI header, webp_info, ppm_info, tga_info).  O(header).
//
// image_decode(buf, len, info, px_out) -> 0 | -EINVAL | -ENOMEM: probes,
// reads the size from the format's header, allocates width * height words
// (*px_out, caller frees) and decodes with the format's decoder
// (media/codec/*.mlir); RGBA byte output (BMP, QOI) is repacked in place.
// Pixels with alpha are composited over black (c * a / 255, rounded), so
// the result is opaque.  info = {format, width, height}; the format is set
// even when decoding fails.  O(decoder + width * height).
// image_decode_argb(buf, len, info, px_out) -> the same without the
// compositing: 0xAARRGGBB words as decoded (the `encode` shell command,
// apps/cmd_encode.mlir, re-encodes them).
//
// image_view(buf, len, cache, info, sleep, ctx) -> 0 | -EINVAL | -ENOMEM |
// -ENODEV | -ECANCELED | compositor error: decodes and presents an encoded
// image fitted to the display surface (scale_fit), centred over a black
// letterbox by the screen presenter (render/screen.mlir screen_show; the
// last present is reported as "screen: presented WxH sha256 <hex>"); the
// `view` command without the desktop.  Spec 17.5:
//   * Cache.  With cache != 0 the fitted pixels are looked up in the
//     decoded image cache first (media/imgcache.mlir), keyed by the encoded
//     file's content key (image_key: XXH64, two-level over parallel pieces
//     from 4 MiB on) and the fitted size, and put there after a complete
//     decode: showing an image again is a hash of the file and a lookup.
// image_key(buf, len) -> key: that content key (below).
//   * Background decode with partial results.  The decode runs in a child
//     task (of the caller's job); the calling task wakes once per frame
//     (VIEW_FRAME_NS) through sleep(ctx, ns) -> 0 | -ECANCELED (the shell's
//     interruptible sh_sleep; null: a plain sleep) and presents the
//     destination whenever more rows became final, so a large image fills
//     in band by band and intermediate presents never outrun the display.
//     A JPEG that needs scaling decodes in VIEW_BANDS bands with colour
//     conversion fused with area scaling (jpeg_decode_hook: each band
//     reports its final rows); every other image decodes whole and is then
//     fitted by scale_area_hook (media/scale.mlir): bands of 32
//     destination rows scaled concurrently (one work.parallel_for), each
//     reported as soon as it is final, so bands may land out of order.  Rows not yet decoded are transparent, so
//     the letterbox shows through.
//   * Cancellation.  When sleep returns nonzero the decode is told to stop:
//     JPEG bands not yet started and scaling bands not yet begun are
//     skipped; the rows already final stay on the screen and the result is
//     -ECANCELED.
//   * GPU conversion.  When the compositor converts planar Y'CbCr on the
//     GPU (compositor_ycbcr_gpu) and jpeg_ycbcr_info accepts a JPEG, its
//     planes are decoded unconverted at the source size into a planar
//     scene image (scene_ycbcr_new, jpeg_decode_ycbcr) that
//     screen_show shows at the scale_fit size (the GPU converts
//     and scales; spec 18.3), with O(decoder + source samples) CPU work and
//     no cache or partial presents; everything above applies otherwise.
// info = {format, width, height, 1 when shown from the cache, partial
// presents, destination rows final}.  O(decoder + display pixels); one
// display-sized buffer besides the decoder's.
//
// R, G, B, A byte output (BMP, QOI) becomes 0xAARRGGBB words with
// `algo.swizzle rgba_to_bgra` (media/pixkern.mlir), 8 pixels per step,
// in the same parallel chunk pass as the compositing (finish_px).
module {
  llvm.mlir.global internal constant @tag_screen("screen\00")
  llvm.mlir.global internal constant @iv_png("png\00")
  llvm.mlir.global internal constant @iv_gif("gif\00")
  llvm.mlir.global internal constant @iv_jpeg("jpeg\00")
  llvm.mlir.global internal constant @iv_bmp("bmp\00")
  llvm.mlir.global internal constant @iv_qoi("qoi\00")
  llvm.mlir.global internal constant @iv_webp("webp\00")
  llvm.mlir.global internal constant @iv_ppm("ppm\00")
  llvm.mlir.global internal constant @iv_tga("tga\00")
  llvm.mlir.global internal constant @iv_unknown("unknown\00")
  llvm.mlir.global internal constant @iv_pngsig("\89PNG")
  llvm.mlir.global internal constant @iv_gifsig("GIF8")
  llvm.mlir.global internal constant @iv_qoisig("qoif")
  llvm.mlir.global internal constant @iv_riff("RIFF")
  llvm.mlir.global internal constant @iv_webpsig("WEBP")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @png_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @png_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @gif_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_decode_hook(!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @bmp_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @bmp_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @qoi_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @webp_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @webp_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @ppm_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @ppm_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @tga_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @tga_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @scale_fit(i64, i64, i64, i64, !llvm.ptr) -> i64
  llvm.func @scale_area_hook(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @sleep_ns(i64) -> i1
  llvm.func @xxh64(!llvm.ptr, i64, i64) -> i64
  llvm.func @imgc_get(i64, i64, i64) -> !llvm.ptr
  llvm.func @imgc_put(i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @imgc_px(!llvm.ptr) -> !llvm.ptr
  llvm.func @imgc_unref(!llvm.ptr)
  llvm.func @compositor_surface_size(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @screen_show(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @screen_show_words(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @compositor_ycbcr_gpu() -> i1
  llvm.func @scene_ycbcr_new(i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @scene_image_release(!llvm.ptr)
  llvm.func @jpeg_ycbcr_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @jpeg_decode_ycbcr(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @sched_parallel_ok() -> i1

  func.func private @b8(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %q : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }

  func.func private @ld(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %q : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @st(%p: !llvm.ptr, %i: i64, %v: i64) {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %q : i64, !llvm.ptr
    return
  }

  // The 4 bytes at buf + off equal sig.
  func.func private @tag(%buf: !llvm.ptr, %len: i64, %off: i64, %sig: !llvm.ptr) -> i1 {
    %c4 = arith.constant 4 : i64
    %z = arith.constant 0 : i32
    %end = arith.addi %off, %c4 : i64
    %fits = arith.cmpi ule, %end, %len : i64
    %r = scf.if %fits -> (i1) {
      %p = llvm.getelementptr %buf[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %m = llvm.call @memcmp(%p, %sig, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %e = arith.cmpi eq, %m, %z : i32
      scf.yield %e : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @image_probe(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %c216 = arith.constant 216 : i64
    %cB = arith.constant 66 : i64
    %cM = arith.constant 77 : i64
    %cP = arith.constant 80 : i64
    %c5ch = arith.constant 53 : i64
    %c6ch = arith.constant 54 : i64
    %pngs = llvm.mlir.addressof @iv_pngsig : !llvm.ptr
    %gifs = llvm.mlir.addressof @iv_gifsig : !llvm.ptr
    %qois = llvm.mlir.addressof @iv_qoisig : !llvm.ptr
    %riff = llvm.mlir.addressof @iv_riff : !llvm.ptr
    %webps = llvm.mlir.addressof @iv_webpsig : !llvm.ptr
    %ispng = func.call @tag(%buf, %len, %c0, %pngs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %isgif = func.call @tag(%buf, %len, %c0, %gifs) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %isqoi = func.call @tag(%buf, %len, %c0, %qois) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %isriff = func.call @tag(%buf, %len, %c0, %riff) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %iswebp0 = func.call @tag(%buf, %len, %c8, %webps) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %iswebp = arith.andi %isriff, %iswebp0 : i1
    %long = arith.cmpi uge, %len, %c3 : i64
    cf.cond_br %long, ^bytes, ^tga
  ^bytes:
    %b0 = func.call @b8(%buf, %c0) : (!llvm.ptr, i64) -> i64
    %b1 = func.call @b8(%buf, %c1) : (!llvm.ptr, i64) -> i64
    %b2 = func.call @b8(%buf, %c2) : (!llvm.ptr, i64) -> i64
    %ff0 = arith.cmpi eq, %b0, %c255 : i64
    %d8 = arith.cmpi eq, %b1, %c216 : i64
    %ff2 = arith.cmpi eq, %b2, %c255 : i64
    %j0 = arith.andi %ff0, %d8 : i1
    %isjpeg = arith.andi %j0, %ff2 : i1
    %bB = arith.cmpi eq, %b0, %cB : i64
    %bM = arith.cmpi eq, %b1, %cM : i64
    %isbmp = arith.andi %bB, %bM : i1
    %pP = arith.cmpi eq, %b0, %cP : i64
    %p5 = arith.cmpi eq, %b1, %c5ch : i64
    %p6 = arith.cmpi eq, %b1, %c6ch : i64
    %p56 = arith.ori %p5, %p6 : i1
    %isppm = arith.andi %pP, %p56 : i1
    %f7 = arith.select %isppm, %c7, %c0 : i64
    %f6 = arith.select %iswebp, %c6, %f7 : i64
    %f5 = arith.select %isqoi, %c5, %f6 : i64
    %f4 = arith.select %isbmp, %c4, %f5 : i64
    %f3 = arith.select %isjpeg, %c3, %f4 : i64
    %f2 = arith.select %isgif, %c2, %f3 : i64
    %f1 = arith.select %ispng, %c1, %f2 : i64
    %known = arith.cmpi ne, %f1, %c0 : i64
    cf.cond_br %known, ^ret(%f1 : i64), ^tga
  ^tga:
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %rt = llvm.call @tga_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %istga = arith.cmpi eq, %rt, %c0 : i64
    %ft = arith.select %istga, %c8, %c0 : i64
    cf.br ^ret(%ft : i64)
  ^ret(%f: i64):
    return %f : i64
  }

  func.func @image_format_name(%f: i64) -> !llvm.ptr {
    %png = llvm.mlir.addressof @iv_png : !llvm.ptr
    %gif = llvm.mlir.addressof @iv_gif : !llvm.ptr
    %jpeg = llvm.mlir.addressof @iv_jpeg : !llvm.ptr
    %bmp = llvm.mlir.addressof @iv_bmp : !llvm.ptr
    %qoi = llvm.mlir.addressof @iv_qoi : !llvm.ptr
    %webp = llvm.mlir.addressof @iv_webp : !llvm.ptr
    %ppm = llvm.mlir.addressof @iv_ppm : !llvm.ptr
    %tga = llvm.mlir.addressof @iv_tga : !llvm.ptr
    %unknown = llvm.mlir.addressof @iv_unknown : !llvm.ptr
    cf.switch %f : i64, [
      default: ^ret(%unknown : !llvm.ptr),
      1: ^ret(%png : !llvm.ptr),
      2: ^ret(%gif : !llvm.ptr),
      3: ^ret(%jpeg : !llvm.ptr),
      4: ^ret(%bmp : !llvm.ptr),
      5: ^ret(%qoi : !llvm.ptr),
      6: ^ret(%webp : !llvm.ptr),
      7: ^ret(%ppm : !llvm.ptr),
      8: ^ret(%tga : !llvm.ptr)
    ]
  ^ret(%p: !llvm.ptr):
    return %p : !llvm.ptr
  }

  func.func @image_size(%f: i64, %buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c14 = arith.constant 14 : i64
    %einval = arith.constant -22 : i64
    %info = llvm.alloca %c8 x i64 : (i64) -> !llvm.ptr
    cf.switch %f : i64, [
      default: ^none,
      1: ^png,
      2: ^gif,
      3: ^jpeg,
      4: ^bmp,
      5: ^qoi,
      6: ^webp,
      7: ^ppm,
      8: ^tga
    ]
  ^png:
    %r1 = llvm.call @png_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r1 : i64)
  ^gif:
    %r2 = llvm.call @gif_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r2 : i64)
  ^jpeg:
    %r3 = llvm.call @jpeg_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r3 : i64)
  ^bmp:
    %r4 = llvm.call @bmp_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r4 : i64)
  ^qoi:
    // Header: "qoif", big-endian u32 width and height.
    %qlong = arith.cmpi uge, %len, %c14 : i64
    cf.cond_br %qlong, ^qoi_dims, ^none
  ^qoi_dims:
    %pw = llvm.getelementptr %buf[4] : (!llvm.ptr) -> !llvm.ptr, i8
    %ph = llvm.getelementptr %buf[8] : (!llvm.ptr) -> !llvm.ptr, i8
    %qw = func.call @be32_ld(%pw) : (!llvm.ptr) -> i64
    %qh = func.call @be32_ld(%ph) : (!llvm.ptr) -> i64
    func.call @st(%info, %c0, %qw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c1, %qh) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^got(%c0 : i64)
  ^webp:
    %r6 = llvm.call @webp_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r6 : i64)
  ^ppm:
    %r7 = llvm.call @ppm_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r7 : i64)
  ^tga:
    %r8 = llvm.call @tga_info(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    cf.br ^got(%r8 : i64)
  ^got(%r: i64):
    %ok = arith.cmpi eq, %r, %c0 : i64
    cf.cond_br %ok, ^read, ^none
  ^read:
    %w = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
    %wok = arith.cmpi sgt, %w, %c0 : i64
    %hok = arith.cmpi sgt, %h, %c0 : i64
    %pos = arith.andi %wok, %hok : i1
    cf.cond_br %pos, ^cap, ^none
  ^cap:
    %maxp = layout.constant @VIEW_MAX_PIXELS
    %room = arith.divui %maxp, %w : i64
    %fits = arith.cmpi ule, %h, %room : i64
    cf.cond_br %fits, ^store, ^none
  ^store:
    func.call @st(%out, %c0, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%out, %c1, %h) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  ^none:
    return %einval : i64
  }

  // Decodes with the format's decoder into px (n words); the decoder's
  // pixel count or a negative value.
  func.func private @run_decoder(%f: i64, %buf: !llvm.ptr, %len: i64, %px: !llvm.ptr, %n: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    cf.switch %f : i64, [
      default: ^ret(%cm1 : i64),
      1: ^png,
      2: ^gif,
      3: ^jpeg,
      4: ^bmp,
      5: ^qoi,
      6: ^webp,
      7: ^ppm,
      8: ^tga
    ]
  ^png:
    %r1 = llvm.call @png_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r1 : i64)
  ^gif:
    %r2 = llvm.call @gif_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r2 : i64)
  ^jpeg:
    %r3 = llvm.call @jpeg_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r3 : i64)
  ^bmp:
    %nb = arith.muli %n, %c4 : i64
    %r4 = llvm.call @bmp_decode(%buf, %len, %px, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r4 : i64)
  ^qoi:
    %r5 = llvm.call @qoi_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r5 : i64)
  ^webp:
    %r6 = llvm.call @webp_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r6 : i64)
  ^ppm:
    %r7 = llvm.call @ppm_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r7 : i64)
  ^tga:
    %r8 = llvm.call @tga_decode(%buf, %len, %px, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    cf.br ^ret(%r8 : i64)
  ^ret(%r: i64):
    return %r : i64
  }

  // Pixel finishing after a decoder, in place over n pixels, one pass per
  // 64 Ki-pixel chunk: swz turns R, G, B, A bytes (BMP, QOI) into
  // 0xAARRGGBB words (`algo.swizzle rgba_to_bgra`, media/pixkern.mlir, 8
  // pixels per step), comp composites over black (over_black_range); with
  // both, each chunk is swizzled and composited while it is in the cache,
  // so the image is walked once instead of twice.  The chunks run as one
  // work.parallel_for from VIEW_FIN_PAR_MIN pixels on when
  // sched_parallel_ok (sched/width.mlir), else in the caller: O(n) work,
  // O(n / P + 64 Ki) span.  Measured with test_view_over_black
  // (guest/test/media/imgpar_test.mlir: image_decode of a 2048 x 2048
  // alpha BMP, whose decode is itself parallel, and of the same pixels as
  // QOI, whose decoder is sequential, so its difference is this pass; CPUS
  // 1 vs 4, vCPUs pinned to host E-cores 12-15 under SCHED_RR, host load
  // 33-37 and swapping, 2026-12-18, one boot): image_decode of the 2048 x
  // 2048 QOI 167 ms serial (preemption disabled) against 89 ms (1.87x),
  // the BMP 148 ms on 4 CPUs; VIEW_FIN_PAR_MIN = 256 Ki pixels (4
  // chunks).
  func.func private @finish_px(%px: !llvm.ptr, %n: i64, %swz: i1, %comp: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %chunk = arith.constant 65536 : i64
    %cm1 = arith.constant 65535 : i64
    %pmin = arith.constant 262144 : i64 // VIEW_FIN_PAR_MIN
    %cnt = arith.maxsi %n, %c0 : i64
    %n1 = arith.addi %cnt, %cm1 : i64
    %nc = arith.divui %n1, %chunk : i64
    %big = arith.cmpi uge, %cnt, %pmin : i64
    %par = scf.if %big -> (i1) {
      %ok = func.call @sched_parallel_ok() : () -> i1
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    scf.if %par {
      work.parallel_for %c0 to %nc grain %c1 {
      ^bb0(%k: i64):
        func.call @finish_chunk(%px, %cnt, %k, %swz, %comp) : (!llvm.ptr, i64, i64, i1, i1) -> ()
        work.parallel_yield
      }
    } else {
      scf.for %k = %c0 to %nc step %c1 : i64 {
        func.call @finish_chunk(%px, %cnt, %k, %swz, %comp) : (!llvm.ptr, i64, i64, i1, i1) -> ()
      }
    }
    return
  }
  // Chunk k (64 Ki pixels) of finish_px.
  func.func private @finish_chunk(%px: !llvm.ptr, %n: i64, %k: i64, %swz: i1, %comp: i1) {
    %chunk = arith.constant 65536 : i64
    %lo = arith.muli %k, %chunk : i64
    %hi0 = arith.addi %lo, %chunk : i64
    %hi = arith.minui %hi0, %n : i64
    %len = arith.subi %hi, %lo : i64
    scf.if %swz {
      %p = llvm.getelementptr %px[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      algo.swizzle rgba_to_bgra %p, %p, %len
    }
    scf.if %comp {
      func.call @over_black_range(%px, %lo, %hi) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  // Composites pixels [lo, hi) over black: channels scaled by alpha / 255
  // rounded to nearest, alpha 255.  round(x / 255) for x = c a <= 255^2
  // is ((x + 128) 257) >> 16 exactly (Blinn, "Three wrongs make a right",
  // IEEE CG&A 1995; checked for every (c, a) by test_view_over_black), so
  // a vector<8xi32> step needs no division.  O(hi - lo).
  func.func private @over_black_range(%px: !llvm.ptr, %lo: i64, %hi: i64) {
    %c8 = arith.constant 8 : i64
    %v255 = arith.constant dense<255> : vector<8xi32>
    %v128 = arith.constant dense<128> : vector<8xi32>
    %v257 = arith.constant dense<257> : vector<8xi32>
    %v8 = arith.constant dense<8> : vector<8xi32>
    %v16 = arith.constant dense<16> : vector<8xi32>
    %v24 = arith.constant dense<24> : vector<8xi32>
    %vop = arith.constant dense<-16777216> : vector<8xi32>
      %len = arith.subi %hi, %lo : i64
      %m8 = arith.constant -8 : i64
      %full = arith.andi %len, %m8 : i64
      %vend = arith.addi %lo, %full : i64
      scf.for %i = %lo to %vend step %c8 : i64 {
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p {alignment = 4 : i64} : !llvm.ptr -> vector<8xi32>
        %a = arith.shrui %v, %v24 : vector<8xi32>
        %r0 = arith.shrui %v, %v16 : vector<8xi32>
        %r = arith.andi %r0, %v255 : vector<8xi32>
        %g0 = arith.shrui %v, %v8 : vector<8xi32>
        %g = arith.andi %g0, %v255 : vector<8xi32>
        %b = arith.andi %v, %v255 : vector<8xi32>
        %ra = arith.muli %r, %a : vector<8xi32>
        %ga = arith.muli %g, %a : vector<8xi32>
        %ba = arith.muli %b, %a : vector<8xi32>
        %ra1 = arith.addi %ra, %v128 : vector<8xi32>
        %ga1 = arith.addi %ga, %v128 : vector<8xi32>
        %ba1 = arith.addi %ba, %v128 : vector<8xi32>
        %ra2 = arith.muli %ra1, %v257 : vector<8xi32>
        %ga2 = arith.muli %ga1, %v257 : vector<8xi32>
        %ba2 = arith.muli %ba1, %v257 : vector<8xi32>
        %rn = arith.shrui %ra2, %v16 : vector<8xi32>
        %gn = arith.shrui %ga2, %v16 : vector<8xi32>
        %bn = arith.shrui %ba2, %v16 : vector<8xi32>
        %rs = arith.shli %rn, %v16 : vector<8xi32>
        %gs = arith.shli %gn, %v8 : vector<8xi32>
        %x1 = arith.ori %vop, %rs : vector<8xi32>
        %x2 = arith.ori %x1, %gs : vector<8xi32>
        %x3 = arith.ori %x2, %bn : vector<8xi32>
        llvm.store %x3, %p {alignment = 4 : i64} : vector<8xi32>, !llvm.ptr
      }
      %c1 = arith.constant 1 : i64
      %s255 = arith.constant 255 : i32
      %s128 = arith.constant 128 : i32
      %s257 = arith.constant 257 : i32
      %s8 = arith.constant 8 : i32
      %s16 = arith.constant 16 : i32
      %s24 = arith.constant 24 : i32
      %sop = arith.constant -16777216 : i32
      scf.for %i = %vend to %hi step %c1 : i64 {
        %p = llvm.getelementptr %px[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %v = llvm.load %p : !llvm.ptr -> i32
        %a = arith.shrui %v, %s24 : i32
        %r0 = arith.shrui %v, %s16 : i32
        %r = arith.andi %r0, %s255 : i32
        %g0 = arith.shrui %v, %s8 : i32
        %g = arith.andi %g0, %s255 : i32
        %b = arith.andi %v, %s255 : i32
        %ra = arith.muli %r, %a : i32
        %ga = arith.muli %g, %a : i32
        %ba = arith.muli %b, %a : i32
        %ra1 = arith.addi %ra, %s128 : i32
        %ga1 = arith.addi %ga, %s128 : i32
        %ba1 = arith.addi %ba, %s128 : i32
        %ra2 = arith.muli %ra1, %s257 : i32
        %ga2 = arith.muli %ga1, %s257 : i32
        %ba2 = arith.muli %ba1, %s257 : i32
        %rn = arith.shrui %ra2, %s16 : i32
        %gn = arith.shrui %ga2, %s16 : i32
        %bn = arith.shrui %ba2, %s16 : i32
        %rs = arith.shli %rn, %s16 : i32
        %gs = arith.shli %gn, %s8 : i32
        %x1 = arith.ori %sop, %rs : i32
        %x2 = arith.ori %x1, %gs : i32
        %x3 = arith.ori %x2, %bn : i32
        llvm.store %x3, %p : i32, !llvm.ptr
      }
    return
  }

  func.func @image_decode(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %px_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = func.call @decode_raw(%buf, %len, %info, %px_out) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %px = llvm.load %px_out : !llvm.ptr -> !llvm.ptr
      %w = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      %h = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      %n = arith.muli %w, %h : i64
      %f = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %isbmp = arith.cmpi eq, %f, %c4 : i64
      %isqoi = arith.cmpi eq, %f, %c5 : i64
      %rgba = arith.ori %isbmp, %isqoi : i1
      %t = arith.constant true
      func.call @finish_px(%px, %n, %rgba, %t) : (!llvm.ptr, i64, i1, i1) -> ()
    }
    return %r : i64
  }

  func.func @image_decode_argb(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %px_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %r = func.call @decode_raw(%buf, %len, %info, %px_out) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %r, %c0 : i64
    scf.if %ok {
      %px = llvm.load %px_out : !llvm.ptr -> !llvm.ptr
      %w = func.call @ld(%info, %c1) : (!llvm.ptr, i64) -> i64
      %h = func.call @ld(%info, %c2) : (!llvm.ptr, i64) -> i64
      %n = arith.muli %w, %h : i64
      %f = func.call @ld(%info, %c0) : (!llvm.ptr, i64) -> i64
      %c4 = arith.constant 4 : i64
      %c5 = arith.constant 5 : i64
      %isbmp = arith.cmpi eq, %f, %c4 : i64
      %isqoi = arith.cmpi eq, %f, %c5 : i64
      %rgba = arith.ori %isbmp, %isqoi : i1
      %fl = arith.constant false
      scf.if %rgba {
        func.call @finish_px(%px, %n, %rgba, %fl) : (!llvm.ptr, i64, i1, i1) -> ()
      }
    }
    return %r : i64
  }

  // Decodes with the format's decoder: BMP and QOI leave R, G, B, A bytes
  // (finish_px turns them into words).  As image_decode_argb otherwise.
  func.func private @decode_raw(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr, %px_out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    llvm.store %null, %px_out : !llvm.ptr, !llvm.ptr
    %f = func.call @image_probe(%buf, %len) : (!llvm.ptr, i64) -> i64
    func.call @st(%info, %c0, %f) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c1, %c0) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c2, %c0) : (!llvm.ptr, i64, i64) -> ()
    %dm = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rs = func.call @image_size(%f, %buf, %len, %dm) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %ok, ^alloc, ^bad
  ^alloc:
    %dw = func.call @ld(%dm, %c0) : (!llvm.ptr, i64) -> i64
    %dh = func.call @ld(%dm, %c1) : (!llvm.ptr, i64) -> i64
    func.call @st(%info, %c1, %dw) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c2, %dh) : (!llvm.ptr, i64, i64) -> ()
    %n = arith.muli %dw, %dh : i64
    %bytes = arith.muli %n, %c4 : i64
    %px = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %isnull = llvm.icmp "eq" %px, %null : !llvm.ptr
    cf.cond_br %isnull, ^nomem, ^decode
  ^decode:
    %r = func.call @run_decoder(%f, %buf, %len, %px, %n) : (i64, !llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %all = arith.cmpi eq, %r, %n : i64
    cf.cond_br %all, ^done, ^fail(%r : i64)
  ^done:
    llvm.store %px, %px_out : !llvm.ptr, !llvm.ptr
    return %c0 : i64
  ^fail(%e: i64):
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    // Decoders that report -ENOMEM keep it; every other failure is
    // malformed input.
    %nm = arith.cmpi eq, %e, %enomem : i64
    %err = arith.select %nm, %enomem, %einval : i64
    return %err : i64
  ^nomem:
    return %enomem : i64
  ^bad:
    return %einval : i64
  }

  // Content key of an encoded image (the decoded image cache's key):
  // XXH64 of the file, seed 0, below 4 VIEW_KEY_PIECE bytes; from there
  // XXH64 (seed = the length) over the XXH64 digests (seed = piece index)
  // of its k = min(64, ceil(len / VIEW_KEY_PIECE)) equal pieces (the last
  // one shorter), the pieces hashed as one work.parallel_for when
  // sched_parallel_ok (sched/width.mlir), else in turn: the same key either
  // way (the pieces depend on the length alone).  XXH64 itself is a
  // sequential chain (lib/hash/xxh64.mlir), so the two-level form is a
  // different function of the bytes, which a cache key may be.  O(len)
  // work, O(len / P + len / k) span, 512 bytes of stack.  Measured with
  // test_view_key (guest/test/media/imgpar_test.mlir: 1 to 16 MiB, serial
  // = preemption disabled against parallel, best of 3; 4 vCPUs pinned to
  // host E-cores 12-15 under SCHED_RR, host load 33-37, 2026-12-18), speedup
  // x100 at 1, 2, 4, 8, 16 MiB: 99, 96, 156, 278, 276; so the two-level
  // form starts at 4 MiB (VIEW_KEY_PIECE = 1 MiB).
  func.func @image_key(%buf: !llvm.ptr, %len: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %piece0 = arith.constant 1048576 : i64 // VIEW_KEY_PIECE
    %c4 = arith.constant 4 : i64
    %min = arith.muli %piece0, %c4 : i64
    %small = arith.cmpi ult, %len, %min : i64
    %r = scf.if %small -> (i64) {
      %x = llvm.call @xxh64(%buf, %len, %c0) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    } else {
      %pm1 = arith.subi %piece0, %c1 : i64
      %l1 = arith.addi %len, %pm1 : i64
      %k0 = arith.divui %l1, %piece0 : i64
      %k = arith.minui %k0, %c64 : i64
      %km1 = arith.subi %k, %c1 : i64
      %l2 = arith.addi %len, %km1 : i64
      %piece = arith.divui %l2, %k : i64
      %dig = llvm.alloca %c64 x i64 : (i64) -> !llvm.ptr
      %par = func.call @sched_parallel_ok() : () -> i1
      scf.if %par {
        work.parallel_for %c0 to %k grain %c1 {
        ^bb0(%j: i64):
          func.call @key_piece(%buf, %len, %piece, %j, %dig) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
          work.parallel_yield
        }
      } else {
        scf.for %j = %c0 to %k step %c1 : i64 {
          func.call @key_piece(%buf, %len, %piece, %j, %dig) : (!llvm.ptr, i64, i64, i64, !llvm.ptr) -> ()
        }
      }
      %db = arith.muli %k, %c8 : i64
      %x = llvm.call @xxh64(%dig, %db, %len) : (!llvm.ptr, i64, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }
  // dig[j] = XXH64 of piece j ([j piece, min((j + 1) piece, len))), seed j.
  func.func private @key_piece(%buf: !llvm.ptr, %len: i64, %piece: i64, %j: i64, %dig: !llvm.ptr) {
    %lo = arith.muli %j, %piece : i64
    %hi0 = arith.addi %lo, %piece : i64
    %hi = arith.minui %hi0, %len : i64
    %n = arith.subi %hi, %lo : i64
    %p = llvm.getelementptr %buf[%lo] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %d = llvm.call @xxh64(%p, %n, %j) : (!llvm.ptr, i64, i64) -> i64
    %dp = llvm.getelementptr %dig[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %d, %dp : i64, !llvm.ptr
    return
  }

  //===-- background view (spec 17.5) --------------------------------------===//

  // jpeg_decode_hook progress: rows [y0, y1) are final; nonzero cancels.
  func.func private @on_rows(%vj: !llvm.ptr, %y0: i64, %y1: i64) -> i64 {
    %n = arith.subi %y1, %y0 : i64
    %rp = layout.addr %vj, @view_job::@rows : !llvm.ptr
    %o = llvm.atomicrmw add %rp, %n acq_rel : !llvm.ptr, i64
    %cx = layout.load %vj, @view_job::@cancelled atomic acquire : !llvm.ptr -> i64
    return %cx : i64
  }

  func.func private @cancelled(%vj: !llvm.ptr) -> i1 {
    %c0 = arith.constant 0 : i64
    %cx = layout.load %vj, @view_job::@cancelled atomic acquire : !llvm.ptr -> i64
    %r = arith.cmpi ne, %cx, %c0 : i64
    return %r : i1
  }

  // Every other format (and an unscaled JPEG): decode whole, then fit in
  // bands of 32 destination rows run concurrently, each final when written.
  func.func private @decode_generic(%vj: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %ecanceled = arith.constant -125 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %buf = layout.load %vj, @view_job::@buf : !llvm.ptr -> !llvm.ptr
    %len = layout.load %vj, @view_job::@len : !llvm.ptr -> i64
    %w = layout.load %vj, @view_job::@w : !llvm.ptr -> i64
    %h = layout.load %vj, @view_job::@h : !llvm.ptr -> i64
    %fw = layout.load %vj, @view_job::@fw : !llvm.ptr -> i64
    %fh = layout.load %vj, @view_job::@fh : !llvm.ptr -> i64
    %dst = layout.load %vj, @view_job::@dst : !llvm.ptr -> !llvm.ptr
    %rp = layout.addr %vj, @view_job::@rows : !llvm.ptr
    %info = llvm.alloca %c6 x i64 : (i64) -> !llvm.ptr
    %pxp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %rd = func.call @image_decode(%buf, %len, %info, %pxp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %ok = arith.cmpi eq, %rd, %c0 : i64
    cf.cond_br %ok, ^fit, ^ret(%rd : i64)
  ^fit:
    %px = llvm.load %pxp : !llvm.ptr -> !llvm.ptr
    %samew = arith.cmpi eq, %fw, %w : i64
    %sameh = arith.cmpi eq, %fh, %h : i64
    %same = arith.andi %samew, %sameh : i1
    cf.cond_br %same, ^copy(%px : !llvm.ptr), ^bands(%px : !llvm.ptr)
  ^copy(%p1: !llvm.ptr):
    %n = arith.muli %fw, %fh : i64
    %bytes = arith.muli %n, %c4 : i64
    "llvm.intr.memcpy"(%dst, %p1, %bytes) <{isVolatile = false}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %o = llvm.atomicrmw add %rp, %fh acq_rel : !llvm.ptr, i64
    cf.br ^free(%p1, %c0 : !llvm.ptr, i64)
  ^bands(%p2: !llvm.ptr):
    // The banded parallel scaler; on_rows reports each finished band and
    // stops the bands not yet started once the view is cancelled.
    %dstride = arith.muli %fw, %c4 : i64
    %hook = work.fn_addr @on_rows
    %k = llvm.call @scale_area_hook(%p2, %w, %h, %dst, %dstride, %fw, %fh, %hook, %vj) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
    %bad = arith.cmpi slt, %k, %c0 : i64
    %st = arith.select %bad, %k, %c0 : i64
    cf.br ^free(%p2, %st : !llvm.ptr, i64)
  ^free(%pf: !llvm.ptr, %res: i64):
    llvm.call @free(%pf) : (!llvm.ptr) -> ()
    cf.br ^ret(%res : i64)
  ^ret(%x: i64):
    return %x : i64
  }

  // The decode task: the job's destination rows, then `done`.
  func.func private @decode_main(%vj: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %ecanceled = arith.constant -125 : i64
    %f = layout.load %vj, @view_job::@fmt : !llvm.ptr -> i64
    %w = layout.load %vj, @view_job::@w : !llvm.ptr -> i64
    %h = layout.load %vj, @view_job::@h : !llvm.ptr -> i64
    %fw = layout.load %vj, @view_job::@fw : !llvm.ptr -> i64
    %fh = layout.load %vj, @view_job::@fh : !llvm.ptr -> i64
    %isjpeg = arith.cmpi eq, %f, %c3 : i64
    %samew = arith.cmpi eq, %fw, %w : i64
    %sameh = arith.cmpi eq, %fh, %h : i64
    %same = arith.andi %samew, %sameh : i1
    %true = arith.constant true
    %notsame = arith.xori %same, %true : i1
    %fused = arith.andi %isjpeg, %notsame : i1
    // A view cancelled before this task ran decodes nothing.
    %early = func.call @cancelled(%vj) : (!llvm.ptr) -> i1
    %st = scf.if %early -> (i64) {
      scf.yield %ecanceled : i64
    } else {
    %st0 = scf.if %fused -> (i64) {
      // Colour conversion fused with scaling, band by band.
      %buf = layout.load %vj, @view_job::@buf : !llvm.ptr -> !llvm.ptr
      %len = layout.load %vj, @view_job::@len : !llvm.ptr -> i64
      %dst = layout.load %vj, @view_job::@dst : !llvm.ptr -> !llvm.ptr
      %bands = layout.constant @VIEW_BANDS
      %hook = work.fn_addr @on_rows
      %r = llvm.call @jpeg_decode_hook(%buf, %len, %dst, %fw, %fh, %bands, %hook, %vj) : (!llvm.ptr, i64, !llvm.ptr, i64, i64, i64, !llvm.ptr, !llvm.ptr) -> i64
      %n = arith.muli %fw, %fh : i64
      %all = arith.cmpi eq, %r, %n : i64
      %keep0 = arith.cmpi eq, %r, %enomem : i64
      %keep1 = arith.cmpi eq, %r, %ecanceled : i64
      %keep = arith.ori %keep0, %keep1 : i1
      %err = arith.select %keep, %r, %einval : i64
      %s = arith.select %all, %c0, %err : i64
      scf.yield %s : i64
    } else {
      %s = func.call @decode_generic(%vj) : (!llvm.ptr) -> i64
      scf.yield %s : i64
    }
    scf.yield %st0 : i64
    }
    layout.store %st, %vj, @view_job::@status : i64, !llvm.ptr
    layout.store %c1, %vj, @view_job::@done atomic release : i64, !llvm.ptr
    return %st : i64
  }

  func.func @image_view(%buf: !llvm.ptr, %len: i64, %cache: i64, %info: !llvm.ptr, %sleep: !llvm.ptr, %sctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %ecanceled = arith.constant -125 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %f = func.call @image_probe(%buf, %len) : (!llvm.ptr, i64) -> i64
    func.call @st(%info, %c0, %f) : (!llvm.ptr, i64, i64) -> ()
    scf.for %i = %c1 to %c5 step %c1 : i64 {
      func.call @st(%info, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    func.call @st(%info, %c5, %c0) : (!llvm.ptr, i64, i64) -> ()
    %dm = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %rs = func.call @image_size(%f, %buf, %len, %dm) : (i64, !llvm.ptr, i64, !llvm.ptr) -> i64
    %sok = arith.cmpi eq, %rs, %c0 : i64
    cf.cond_br %sok, ^surface, ^ret(%einval : i64)
  ^surface:
    %w = func.call @ld(%dm, %c0) : (!llvm.ptr, i64) -> i64
    %h = func.call @ld(%dm, %c1) : (!llvm.ptr, i64) -> i64
    func.call @st(%info, %c1, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c2, %h) : (!llvm.ptr, i64, i64) -> ()
    %size = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %ph = llvm.getelementptr %size[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rsz = llvm.call @compositor_surface_size(%size, %ph) : (!llvm.ptr, !llvm.ptr) -> i64
    %szok = arith.cmpi eq, %rsz, %c0 : i64
    cf.cond_br %szok, ^fit, ^ret(%rsz : i64)
  ^fit:
    %sw = llvm.load %size : !llvm.ptr -> i64
    %sh = llvm.load %ph : !llvm.ptr -> i64
    %fit = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %fph = llvm.getelementptr %fit[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %rf = llvm.call @scale_fit(%w, %h, %sw, %sh, %fit) : (i64, i64, i64, i64, !llvm.ptr) -> i64
    %fw = llvm.load %fit : !llvm.ptr -> i64
    %fh = llvm.load %fph : !llvm.ptr -> i64
    // The GPU compositor converts and scales planar Y'CbCr itself.
    %gpu = llvm.call @compositor_ycbcr_gpu() : () -> i1
    cf.cond_br %gpu, ^yinfo, ^cpu
  ^yinfo:
    %yi = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %ry = llvm.call @jpeg_ycbcr_info(%buf, %len, %yi) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %yok = arith.cmpi eq, %ry, %c0 : i64
    cf.cond_br %yok, ^planar, ^cpu
  ^planar:
    %sx = func.call @ld(%yi, %c2) : (!llvm.ptr, i64) -> i64
    %sy = func.call @ld(%yi, %c3) : (!llvm.ptr, i64) -> i64
    %full = layout.constant @YCBCR_FULL
    %fsz = layout.size @ycbcr
    %frame = llvm.alloca %fsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %img = llvm.call @scene_ycbcr_new(%w, %h, %sx, %sy, %full, %frame) : (i64, i64, i64, i64, i64, !llvm.ptr) -> !llvm.ptr
    %inull = llvm.icmp "eq" %img, %null : !llvm.ptr
    cf.cond_br %inull, ^ret(%enomem : i64), ^planes
  ^planes:
    %yrp = llvm.call @jpeg_decode_ycbcr(%buf, %len, %frame, %c0) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %pok = arith.cmpi eq, %yrp, %c0 : i64
    cf.cond_br %pok, ^gpushow, ^pbad
  ^gpushow:
    %tg = llvm.mlir.addressof @tag_screen : !llvm.ptr
    %rg_ = llvm.call @screen_show(%img, %fw, %fh, %tg) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    cf.br ^ret(%rg_ : i64)
  ^pbad:
    llvm.call @scene_image_release(%img) : (!llvm.ptr) -> ()
    %pnm = arith.cmpi eq, %yrp, %enomem : i64
    %perr = arith.select %pnm, %enomem, %einval : i64
    cf.br ^ret(%perr : i64)
  ^cpu:
    // The cache key is the encoded file's content (image_key), so an
    // object that changed is a different image.
    %cacheable = arith.cmpi ne, %cache, %c0 : i64
    %h64 = scf.if %cacheable -> (i64) {
      %x = func.call @image_key(%buf, %len) : (!llvm.ptr, i64) -> i64
      scf.yield %x : i64
    } else {
      scf.yield %c0 : i64
    }
    %id = arith.ori %h64, %c1 : i64
    cf.cond_br %cacheable, ^lookup, ^start
  ^lookup:
    %e = llvm.call @imgc_get(%id, %fw, %fh) : (i64, i64, i64) -> !llvm.ptr
    %hit = llvm.icmp "ne" %e, %null : !llvm.ptr
    cf.cond_br %hit, ^cached(%e : !llvm.ptr), ^start
  ^cached(%ce: !llvm.ptr):
    %cpx = llvm.call @imgc_px(%ce) : (!llvm.ptr) -> !llvm.ptr
    %tc = llvm.mlir.addressof @tag_screen : !llvm.ptr
    %rc = llvm.call @screen_show_words(%cpx, %fw, %fh, %tc) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    llvm.call @imgc_unref(%ce) : (!llvm.ptr) -> ()
    func.call @st(%info, %c3, %c1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c5, %fh) : (!llvm.ptr, i64, i64) -> ()
    cf.br ^ret(%rc : i64)
  ^start:
    %n = arith.muli %fw, %fh : i64
    %bytes = arith.muli %n, %c4 : i64
    %dst = llvm.call @alloc_zeroed(%bytes) : (i64) -> !llvm.ptr
    %jsz = layout.size @view_job
    %vj = llvm.call @alloc_zeroed(%jsz) : (i64) -> !llvm.ptr
    %d0 = llvm.icmp "eq" %dst, %null : !llvm.ptr
    %v0 = llvm.icmp "eq" %vj, %null : !llvm.ptr
    %oom = arith.ori %d0, %v0 : i1
    cf.cond_br %oom, ^nomem(%dst, %vj : !llvm.ptr, !llvm.ptr), ^spawn
  ^nomem(%nd: !llvm.ptr, %nv: !llvm.ptr):
    llvm.call @free(%nd) : (!llvm.ptr) -> ()
    llvm.call @free(%nv) : (!llvm.ptr) -> ()
    cf.br ^ret(%enomem : i64)
  ^spawn:
    layout.store %buf, %vj, @view_job::@buf : !llvm.ptr, !llvm.ptr
    layout.store %len, %vj, @view_job::@len : i64, !llvm.ptr
    layout.store %f, %vj, @view_job::@fmt : i64, !llvm.ptr
    layout.store %w, %vj, @view_job::@w : i64, !llvm.ptr
    layout.store %h, %vj, @view_job::@h : i64, !llvm.ptr
    layout.store %fw, %vj, @view_job::@fw : i64, !llvm.ptr
    layout.store %fh, %vj, @view_job::@fh : i64, !llvm.ptr
    layout.store %dst, %vj, @view_job::@dst : !llvm.ptr, !llvm.ptr
    // The decode runs in the background (a child of this task's job); this
    // task presents the rows finished so far at most once per frame and
    // keeps answering cancellation.
    %t = work.spawn @decode_main(%vj) batch
    %frame_ns = layout.constant @VIEW_FRAME_NS
    %nosleep = llvm.icmp "eq" %sleep, %null : !llvm.ptr
    %loop:2 = scf.while (%shown = %c0, %partial = %c0) : (i64, i64) -> (i64, i64) {
      %dn = layout.load %vj, @view_job::@done atomic acquire : !llvm.ptr -> i64
      %fin = arith.cmpi ne, %dn, %c0 : i64
      %cx = func.call @cancelled(%vj) : (!llvm.ptr) -> i1
      %stop = arith.ori %fin, %cx : i1
      %true = arith.constant true
      %go = arith.xori %stop, %true : i1
      scf.condition(%go) %shown, %partial : i64, i64
    } do {
    ^bb0(%shown: i64, %partial: i64):
      %sr = scf.if %nosleep -> (i64) {
        %s = llvm.call @sleep_ns(%frame_ns) : (i64) -> i1
        scf.yield %c0 : i64
      } else {
        %s = llvm.call %sleep(%sctx, %frame_ns) : !llvm.ptr, (!llvm.ptr, i64) -> i64
        scf.yield %s : i64
      }
      %quit = arith.cmpi ne, %sr, %c0 : i64
      scf.if %quit {
        layout.store %c1, %vj, @view_job::@cancelled atomic release : i64, !llvm.ptr
      }
      %rows = layout.load %vj, @view_job::@rows atomic acquire : !llvm.ptr -> i64
      %dn = layout.load %vj, @view_job::@done atomic acquire : !llvm.ptr -> i64
      %more = arith.cmpi ne, %rows, %shown : i64
      %running = arith.cmpi eq, %dn, %c0 : i64
      %show = arith.andi %more, %running : i1
      %np = scf.if %show -> (i64) {
        %r = llvm.call @screen_show_words(%dst, %fw, %fh, %null) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
        %p1 = arith.addi %partial, %c1 : i64
        scf.yield %p1 : i64
      } else {
        scf.yield %partial : i64
      }
      %ns = arith.select %show, %rows, %shown : i64
      scf.yield %ns, %np : i64, i64
    }
    %jr = work.join %t
    %status = layout.load %vj, @view_job::@status : !llvm.ptr -> i64
    %frows = layout.load %vj, @view_job::@rows atomic acquire : !llvm.ptr -> i64
    func.call @st(%info, %c4, %loop#1) : (!llvm.ptr, i64, i64) -> ()
    func.call @st(%info, %c5, %frows) : (!llvm.ptr, i64, i64) -> ()
    %ok = arith.cmpi eq, %status, %c0 : i64
    %cut = arith.cmpi eq, %status, %ecanceled : i64
    %present = arith.ori %ok, %cut : i1
    // A cancelled view leaves what it decoded on the screen.
    %rp = scf.if %present -> (i64) {
      %tf = llvm.mlir.addressof @tag_screen : !llvm.ptr
      %r = llvm.call @screen_show_words(%dst, %fw, %fh, %tf) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
      scf.yield %r : i64
    } else {
      scf.yield %c0 : i64
    }
    %keep = arith.andi %ok, %cacheable : i1
    scf.if %keep {
      %pe = llvm.call @imgc_put(%id, %fw, %fh, %dst) : (i64, i64, i64, !llvm.ptr) -> !llvm.ptr
      %got = llvm.icmp "ne" %pe, %null : !llvm.ptr
      scf.if %got {
        llvm.call @imgc_unref(%pe) : (!llvm.ptr) -> ()
      }
    }
    llvm.call @free(%dst) : (!llvm.ptr) -> ()
    llvm.call @free(%vj) : (!llvm.ptr) -> ()
    %shown_ok = arith.cmpi eq, %rp, %c0 : i64
    %r1 = arith.select %shown_ok, %status, %rp : i64
    cf.br ^ret(%r1 : i64)
  ^ret(%x: i64):
    return %x : i64
  }
}
