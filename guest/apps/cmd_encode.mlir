// `encode <fmt> [-q <1..100>] [-r <restart-mcus>] [-d <delay-cs>]
// [-l <0..8>] <id>...`: re-encodes stored objects into a new object of the
// default store and prints "encode: <fmt> <what> -> 0x<new id> <bytes>
// bytes" (<what>: WxH for images, "<ch>ch <rate>Hz <frames> frames" for
// audio).
//
// Formats are rows of one table (@row): name, the options the format takes
// (bit 0 -q, bit 1 -r, bit 2 -d, bit 3 several ids, bit 4 -l) and four
// functions called through work.fn_addr pointers with a layout.struct
// @enc_job:
//   prep(ctx, job) -> 0 | status   load and decode the source objects (words
//                                  job.first .. job.first + job.nids - 1),
//                                  set job.hint (first output buffer size)
//   enc(job, out, cap) -> bytes | -errno   encode into out
//   desc(ctx, job)                 the <what> part of the report
//   fin(job)                       release what prep allocated
// Image rows share img_prep (sh_obj_load, image_decode_argb from
// media/view.mlir: any decodable image, alpha kept; all sources must have
// one size), img_desc and img_fin:
// The sources are loaded in order and decoded in parallel (a task group).
//   png   png_encode (pngenc.mlir), zlib level 9
//   jpeg  jpeg_encode (jpegenc.mlir), -q quality (default 90), 4:2:0 with
//         optimal Huffman tables, -r restart interval in MCUs (default 0)
//   gif   gif_encode (gifenc.mlir) with Floyd-Steinberg dithering when
//         quantising; several ids: gif_encode_anim, one frame per id, -d
//         centiseconds per frame (default 10), looping forever
//   qoi   qoi_encode (qoienc.mlir)
//   bmp   bmp_encode (bmpenc.mlir)
// Audio rows share au_prep (one id: a PCM WAV through wav_parse /
// wav_decode_s16, an AIFF through aiff_decode_s16, or a FLAC stream
// through flac_decode_all (media/codec/flac.mlir: frames decoded in
// parallel), all to interleaved S16), au_desc
// and au_fin:
//   wav       wav_encode_s16 (16-bit PCM)
//   wav-ulaw  wav_encode_g711, mu-law    wav-alaw  wav_encode_g711, A-law
//   wav-ima   wav_encode_ima (IMA ADPCM, default block align)
//   flac      flac_encode (flacenc.mlir), -l level (default 5)
// The output buffer starts at job.hint bytes and doubles while the encoder
// reports -ENOSPC (at most 4 times).  The object goes to the shards
// round-robin and is committed (obj_create and store_commit, as `obj
// create`).
// Complexity: the decoders' and encoders'.
module {
  llvm.mlir.global internal @next_shard(0 : i64) {alignment = 8 : i64} : i64
  llvm.mlir.global external constant @sh_usage_encode() : !llvm.array<0 x i8>
  llvm.mlir.global internal constant @s_encode("encode\00")
  llvm.mlir.global internal constant @m_head("encode: \00")
  llvm.mlir.global internal constant @m_arrow(" -> 0x\00")
  llvm.mlir.global internal constant @m_bytes(" bytes\0A\00")
  llvm.mlir.global internal constant @m_size("encode: sources differ in size\00")
  llvm.mlir.global internal constant @f_png("png\00")
  llvm.mlir.global internal constant @f_jpeg("jpeg\00")
  llvm.mlir.global internal constant @f_gif("gif\00")
  llvm.mlir.global internal constant @f_qoi("qoi\00")
  llvm.mlir.global internal constant @f_bmp("bmp\00")
  llvm.mlir.global internal constant @o_q("-q\00")
  llvm.mlir.global internal constant @o_r("-r\00")
  llvm.mlir.global internal constant @o_d("-d\00")
  llvm.mlir.global internal constant @o_l("-l\00")
  llvm.mlir.global internal constant @f_wav("wav\00")
  llvm.mlir.global internal constant @f_ulaw("wav-ulaw\00")
  llvm.mlir.global internal constant @f_alaw("wav-alaw\00")
  llvm.mlir.global internal constant @f_ima("wav-ima\00")
  llvm.mlir.global internal constant @f_flac("flac\00")
  llvm.mlir.global internal constant @m_ch("ch \00")
  llvm.mlir.global internal constant @m_hz("Hz \00")
  llvm.mlir.global internal constant @m_frames(" frames\00")
  llvm.mlir.global internal constant @m_audio("encode: not a PCM WAV, AIFF or FLAC object\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sh_argc(!llvm.ptr) -> i64
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_arg_is(!llvm.ptr, i64, !llvm.ptr) -> i1
  llvm.func @sh_puts(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_putc(!llvm.ptr, i8) -> i64
  llvm.func @sh_putu(!llvm.ptr, i64) -> i64
  llvm.func @sh_puthex(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sh_fail(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @sh_usage(!llvm.ptr, !llvm.ptr) -> i64
  llvm.func @sh_obj_load(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @image_decode_argb(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_shards(!llvm.ptr) -> i64
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_encode(!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_encode_anim(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @qoi_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @bmp_encode(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @wav_decode_s16(!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_s16(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_g711(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_ima(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @aiff_decode_s16(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @flac_decode_all(!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
  llvm.func @flac_encode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64

  // ---- image sources --------------------------------------------------------

  func.func private @frame0(%job: !llvm.ptr) -> !llvm.ptr {
    %f = layout.load %job, @enc_job::@frames : !llvm.ptr -> !llvm.ptr
    %p = llvm.load %f : !llvm.ptr -> !llvm.ptr
    return %p : !llvm.ptr
  }
  func.func private @img_fin(%job: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %f = layout.load %job, @enc_job::@frames : !llvm.ptr -> !llvm.ptr
    %n = layout.load %job, @enc_job::@nids : !llvm.ptr -> i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %pp = llvm.getelementptr %f[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
      llvm.call @free(%p) : (!llvm.ptr) -> ()
    }
    llvm.call @free(%f) : (!llvm.ptr) -> ()
    return
  }
  // Decode task of one source: {buf, len, w, h, frame slot, status}.
  func.func private @img_dec(%a: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %bv = func.call @get(%a, %c0) : (!llvm.ptr, i64) -> i64
    %buf = llvm.inttoptr %bv : i64 to !llvm.ptr
    %len = func.call @get(%a, %c1) : (!llvm.ptr, i64) -> i64
    %pv = func.call @get(%a, %c4) : (!llvm.ptr, i64) -> i64
    %pp = llvm.inttoptr %pv : i64 to !llvm.ptr
    %info = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %rd = llvm.call @image_decode_argb(%buf, %len, %info, %pp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %w = func.call @get(%info, %c1) : (!llvm.ptr, i64) -> i64
    %h = func.call @get(%info, %c2) : (!llvm.ptr, i64) -> i64
    func.call @put(%a, %c2, %w) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%a, %c3, %h) : (!llvm.ptr, i64, i64) -> ()
    func.call @put(%a, %c5, %rd) : (!llvm.ptr, i64, i64) -> ()
    return %c0 : i64
  }

  // Loads every source in order (stopping at the first that fails to
  // load), decodes the loaded ones in parallel as one task group, then
  // checks them in order: the first failure is reported as a serial
  // load-decode-check loop would report it.  On failure everything decoded
  // is released (frames entries start null).
  func.func private @img_prep(%ctx: !llvm.ptr, %job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c48 = arith.constant 48 : i64
    %z8 = arith.constant 0 : i8
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_encode : !llvm.ptr
    %n = layout.load %job, @enc_job::@nids : !llvm.ptr -> i64
    %first = layout.load %job, @enc_job::@first : !llvm.ptr -> i64
    %fb = arith.muli %n, %c8 : i64
    %frames = llvm.call @alloc(%fb) : (i64) -> !llvm.ptr
    %rb = arith.muli %n, %c48 : i64
    %recs = llvm.call @alloc(%rb) : (i64) -> !llvm.ptr
    %o0 = llvm.icmp "eq" %frames, %null : !llvm.ptr
    %o1 = llvm.icmp "eq" %recs, %null : !llvm.ptr
    %oom = arith.ori %o0, %o1 : i1
    cf.cond_br %oom, ^nomem, ^load
  ^nomem:
    llvm.call @free(%frames) : (!llvm.ptr) -> ()
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    %fm = llvm.call @sh_fail(%ctx, %what, %enomem) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    return %fm : i64
  ^load:
    %u = llvm.call @memset(%frames, %z8, %fb) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %frames, %job, @enc_job::@frames : !llvm.ptr, !llvm.ptr
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    // (sources loaded, load status)
    %ld:2 = scf.while (%i = %c0, %s = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi ult, %i, %n : i64
      %ok = arith.cmpi eq, %s, %c0 : i64
      %go = arith.andi %more, %ok : i1
      scf.condition(%go) %i, %s : i64, i64
    } do {
    ^bb0(%i: i64, %s: i64):
      %word = arith.addi %first, %i : i64
      %rl = llvm.call @sh_obj_load(%ctx, %word, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
      %lok = arith.cmpi eq, %rl, %c0 : i64
      %i1 = scf.if %lok -> (i64) {
        %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
        %len = llvm.load %lenp : !llvm.ptr -> i64
        %r6 = arith.muli %i, %c6 : i64
        %rec = llvm.getelementptr %recs[%r6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %bv = llvm.ptrtoint %buf : !llvm.ptr to i64
        func.call @put(%rec, %c0, %bv) : (!llvm.ptr, i64, i64) -> ()
        func.call @put(%rec, %c1, %len) : (!llvm.ptr, i64, i64) -> ()
        %pp = llvm.getelementptr %frames[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %pv = llvm.ptrtoint %pp : !llvm.ptr to i64
        %c4 = arith.constant 4 : i64
        func.call @put(%rec, %c4, %pv) : (!llvm.ptr, i64, i64) -> ()
        %n1 = arith.addi %i, %c1 : i64
        scf.yield %n1 : i64
      } else {
        scf.yield %i : i64
      }
      scf.yield %i1, %rl : i64, i64
    }
    %g = work.group_new
    scf.for %i = %c0 to %ld#0 step %c1 : i64 {
      %r6 = arith.muli %i, %c6 : i64
      %rec = llvm.getelementptr %recs[%r6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      work.group_spawn %g, @img_dec(%rec) batch
    }
    work.group_wait %g
    %dst = scf.for %i = %c0 to %ld#0 step %c1 iter_args(%s = %c0) -> (i64) : i64 {
      %ok = arith.cmpi eq, %s, %c0 : i64
      %r = scf.if %ok -> (i64) {
        %r6 = arith.muli %i, %c6 : i64
        %rec = llvm.getelementptr %recs[%r6] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %rd = func.call @get(%rec, %c5) : (!llvm.ptr, i64) -> i64
        %dok = arith.cmpi eq, %rd, %c0 : i64
        %r3 = scf.if %dok -> (i64) {
          %wv = func.call @get(%rec, %c2) : (!llvm.ptr, i64) -> i64
          %hv = func.call @get(%rec, %c3) : (!llvm.ptr, i64) -> i64
          %isfirst = arith.cmpi eq, %i, %c0 : i64
          scf.if %isfirst {
            layout.store %wv, %job, @enc_job::@w : i64, !llvm.ptr
            layout.store %hv, %job, @enc_job::@h : i64, !llvm.ptr
          }
          %jw = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
          %jh = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
          %sw = arith.cmpi eq, %wv, %jw : i64
          %sh = arith.cmpi eq, %hv, %jh : i64
          %same = arith.andi %sw, %sh : i1
          %r4 = scf.if %same -> (i64) {
            scf.yield %c0 : i64
          } else {
            %m = llvm.mlir.addressof @m_size : !llvm.ptr
            %pm = llvm.call @sh_puts(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> i64
            %nl = arith.constant 10 : i8
            %pn = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
            scf.yield %c1 : i64
          }
          scf.yield %r4 : i64
        } else {
          %f = llvm.call @sh_fail(%ctx, %what, %rd) : (!llvm.ptr, !llvm.ptr, i64) -> i64
          scf.yield %f : i64
        }
        scf.yield %r3 : i64
      } else {
        scf.yield %s : i64
      }
      scf.yield %r : i64
    }
    llvm.call @free(%recs) : (!llvm.ptr) -> ()
    %dbad = arith.cmpi ne, %dst, %c0 : i64
    %st = arith.select %dbad, %dst, %ld#1 : i64
    %failed = arith.cmpi ne, %st, %c0 : i64
    scf.if %failed {
      func.call @img_fin(%job) : (!llvm.ptr) -> ()
    } else {
      // 4 bytes per source pixel plus 64 KiB.
      %c4 = arith.constant 4 : i64
      %c65536 = arith.constant 65536 : i64
      %jw = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
      %jh = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
      %px = arith.muli %jw, %jh : i64
      %all = arith.muli %px, %n : i64
      %b = arith.muli %all, %c4 : i64
      %hint = arith.addi %b, %c65536 : i64
      layout.store %hint, %job, @enc_job::@hint : i64, !llvm.ptr
    }
    return %st : i64
  }
  func.func private @img_desc(%ctx: !llvm.ptr, %job: !llvm.ptr) {
    %x = arith.constant 120 : i8
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %a = llvm.call @sh_putu(%ctx, %w) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @sh_putc(%ctx, %x) : (!llvm.ptr, i8) -> i64
    %c = llvm.call @sh_putu(%ctx, %h) : (!llvm.ptr, i64) -> i64
    return
  }

  // ---- encoder adapters -----------------------------------------------------

  // An option's value, dflt when it was not given.
  func.func private @opt(%v: i64, %dflt: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %unset = arith.cmpi slt, %v, %c0 : i64
    %r = arith.select %unset, %dflt, %v : i64
    return %r : i64
  }
  func.func private @enc_png(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c9 = arith.constant 9 : i64
    %px = func.call @frame0(%job) : (!llvm.ptr) -> !llvm.ptr
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %r = llvm.call @png_encode(%px, %w, %h, %c9, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @enc_jpeg(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c90 = arith.constant 90 : i64
    // JPEG_420 | JPEG_OPTIMIZE.
    %flags = arith.constant 3 : i64
    %px = func.call @frame0(%job) : (!llvm.ptr) -> !llvm.ptr
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %q0 = layout.load %job, @enc_job::@quality : !llvm.ptr -> i64
    %r0 = layout.load %job, @enc_job::@restart : !llvm.ptr -> i64
    %q = func.call @opt(%q0, %c90) : (i64, i64) -> i64
    %ri = func.call @opt(%r0, %c0) : (i64, i64) -> i64
    %r = llvm.call @jpeg_encode(%px, %w, %h, %q, %flags, %ri, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @enc_gif(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    // GIF_DITHER.
    %dither = arith.constant 1 : i64
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %n = layout.load %job, @enc_job::@nids : !llvm.ptr -> i64
    %one = arith.cmpi eq, %n, %c1 : i64
    %r = scf.if %one -> (i64) {
      %px = func.call @frame0(%job) : (!llvm.ptr) -> !llvm.ptr
      %e = llvm.call @gif_encode(%px, %w, %h, %dither, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
      scf.yield %e : i64
    } else {
      %d0 = layout.load %job, @enc_job::@delay : !llvm.ptr -> i64
      %d = func.call @opt(%d0, %c10) : (i64, i64) -> i64
      %db = arith.muli %n, %c8 : i64
      %delays = llvm.call @alloc(%db) : (i64) -> !llvm.ptr
      %oom = llvm.icmp "eq" %delays, %null : !llvm.ptr
      %e = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        scf.for %i = %c0 to %n step %c1 : i64 {
          %p = llvm.getelementptr %delays[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
          llvm.store %d, %p : i64, !llvm.ptr
        }
        %frames = layout.load %job, @enc_job::@frames : !llvm.ptr -> !llvm.ptr
        %x = llvm.call @gif_encode_anim(%frames, %n, %w, %h, %delays, %c0, %dither, %out, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
        llvm.call @free(%delays) : (!llvm.ptr) -> ()
        scf.yield %x : i64
      }
      scf.yield %e : i64
    }
    return %r : i64
  }
  func.func private @enc_qoi(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %px = func.call @frame0(%job) : (!llvm.ptr) -> !llvm.ptr
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %r = llvm.call @qoi_encode(%px, %w, %h, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @enc_bmp(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %px = func.call @frame0(%job) : (!llvm.ptr) -> !llvm.ptr
    %w = layout.load %job, @enc_job::@w : !llvm.ptr -> i64
    %h = layout.load %job, @enc_job::@h : !llvm.ptr -> i64
    %r = llvm.call @bmp_encode(%px, %w, %h, %out, %cap) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // ---- audio sources --------------------------------------------------------

  func.func private @au_fin(%job: !llvm.ptr) {
    %p = layout.load %job, @enc_job::@pcm : !llvm.ptr -> !llvm.ptr
    llvm.call @free(%p) : (!llvm.ptr) -> ()
    return
  }
  func.func private @get(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %a : !llvm.ptr -> i64
    return %v : i64
  }
  func.func private @put(%p: !llvm.ptr, %i: i64, %v: i64) {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    llvm.store %v, %a : i64, !llvm.ptr
    return
  }

  // PCM WAV to S16: (samples, frames, channels, rate) or null and -EINVAL /
  // -ENOMEM.
  func.func private @wav_s16(%buf: !llvm.ptr, %len: i64) -> (!llvm.ptr, i64, i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %einval = arith.constant -22 : i64
    %enomem = arith.constant -12 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %r = llvm.call @wav_parse(%buf, %len, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %fmt = func.call @get(%info, %c0) : (!llvm.ptr, i64) -> i64
    %ok0 = arith.cmpi eq, %r, %c0 : i64
    %pcm = arith.cmpi eq, %fmt, %c1 : i64
    %ok = arith.andi %ok0, %pcm : i1
    cf.cond_br %ok, ^alloc, ^ret(%null, %einval, %c0, %c0 : !llvm.ptr, i64, i64, i64)
  ^alloc:
    %ch = func.call @get(%info, %c1) : (!llvm.ptr, i64) -> i64
    %rate = func.call @get(%info, %c2) : (!llvm.ptr, i64) -> i64
    %bits = func.call @get(%info, %c3) : (!llvm.ptr, i64) -> i64
    %dlen = func.call @get(%info, %c7) : (!llvm.ptr, i64) -> i64
    %bps = arith.shrui %bits, %c3 : i64
    %max = arith.divui %dlen, %bps : i64
    %b0 = arith.muli %max, %c2 : i64
    %bytes = arith.maxui %b0, %c2 : i64
    %p = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %oom = llvm.icmp "eq" %p, %null : !llvm.ptr
    cf.cond_br %oom, ^ret(%null, %enomem, %c0, %c0 : !llvm.ptr, i64, i64, i64), ^decode
  ^decode:
    %n = llvm.call @wav_decode_s16(%buf, %info, %p, %max) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> i64
    %frames = arith.divui %n, %ch : i64
    cf.br ^ret(%p, %frames, %ch, %rate : !llvm.ptr, i64, i64, i64)
  ^ret(%rp: !llvm.ptr, %rf: i64, %rc: i64, %rr: i64):
    return %rp, %rf, %rc, %rr : !llvm.ptr, i64, i64, i64
  }
  func.func private @au_prep(%ctx: !llvm.ptr, %job: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c65536 = arith.constant 65536 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %what = llvm.mlir.addressof @s_encode : !llvm.ptr
    %first = layout.load %job, @enc_job::@first : !llvm.ptr -> i64
    %bufp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %lenp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %rl = llvm.call @sh_obj_load(%ctx, %first, %bufp, %lenp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
    %lok = arith.cmpi eq, %rl, %c0 : i64
    cf.cond_br %lok, ^probe, ^ret(%rl : i64)
  ^probe:
    %buf = llvm.load %bufp : !llvm.ptr -> !llvm.ptr
    %len = llvm.load %lenp : !llvm.ptr -> i64
    // Magic: "RIFF" WAV, "FORM" AIFF, "fLaC" FLAC (little-endian words).
    %long = arith.cmpi uge, %len, %c4 : i64
    %magic = scf.if %long -> (i64) {
      %m = llvm.load %buf {alignment = 1 : i64} : !llvm.ptr -> i32
      %mz = arith.extui %m : i32 to i64
      scf.yield %mz : i64
    } else {
      scf.yield %c0 : i64
    }
    %riff = arith.constant 1179011410 : i64
    %form = arith.constant 1297239878 : i64
    %flac = arith.constant 1130450022 : i64
    %fmt = llvm.alloca %c3 x i64 : (i64) -> !llvm.ptr
    %outp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %isw = arith.cmpi eq, %magic, %riff : i64
    %isa = arith.cmpi eq, %magic, %form : i64
    %isf = arith.cmpi eq, %magic, %flac : i64
    %d:4 = scf.if %isw -> (!llvm.ptr, i64, i64, i64) {
      %x:4 = func.call @wav_s16(%buf, %len) : (!llvm.ptr, i64) -> (!llvm.ptr, i64, i64, i64)
      scf.yield %x#0, %x#1, %x#2, %x#3 : !llvm.ptr, i64, i64, i64
    } else {
      // FLAC and AIFF share one convention: fmt {channels, frames, rate}
      // and *outp.
      %e = scf.if %isf -> (i64) {
        %ef = llvm.call @flac_decode_all(%buf, %len, %fmt, %outp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
        scf.yield %ef : i64
      } else {
        %ea = scf.if %isa -> (i64) {
          %eb = llvm.call @aiff_decode_s16(%buf, %len, %fmt, %outp) : (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr) -> i64
          scf.yield %eb : i64
        } else {
          scf.yield %einval : i64
        }
        scf.yield %ea : i64
      }
      %ok = arith.cmpi eq, %e, %c0 : i64
      %x:4 = scf.if %ok -> (!llvm.ptr, i64, i64, i64) {
        %p = llvm.load %outp : !llvm.ptr -> !llvm.ptr
        %ch = func.call @get(%fmt, %c0) : (!llvm.ptr, i64) -> i64
        %fr = func.call @get(%fmt, %c1) : (!llvm.ptr, i64) -> i64
        %ra = func.call @get(%fmt, %c2) : (!llvm.ptr, i64) -> i64
        scf.yield %p, %fr, %ch, %ra : !llvm.ptr, i64, i64, i64
      } else {
        scf.yield %null, %e, %c0, %c0 : !llvm.ptr, i64, i64, i64
      }
      scf.yield %x#0, %x#1, %x#2, %x#3 : !llvm.ptr, i64, i64, i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    %got = llvm.icmp "ne" %d#0, %null : !llvm.ptr
    cf.cond_br %got, ^set, ^bad(%d#1 : i64)
  ^set:
    layout.store %d#0, %job, @enc_job::@pcm : !llvm.ptr, !llvm.ptr
    layout.store %d#1, %job, @enc_job::@nframes : i64, !llvm.ptr
    layout.store %d#2, %job, @enc_job::@channels : i64, !llvm.ptr
    layout.store %d#3, %job, @enc_job::@rate : i64, !llvm.ptr
    // 2 bytes per sample plus 64 KiB: every format's worst case fits.
    %s = arith.muli %d#1, %d#2 : i64
    %b = arith.muli %s, %c2 : i64
    %hint = arith.addi %b, %c65536 : i64
    layout.store %hint, %job, @enc_job::@hint : i64, !llvm.ptr
    cf.br ^ret(%c0 : i64)
  ^bad(%e: i64):
    %isinval = arith.cmpi eq, %e, %einval : i64
    cf.cond_br %isinval, ^notaudio, ^fail(%e : i64)
  ^notaudio:
    %m = llvm.mlir.addressof @m_audio : !llvm.ptr
    %pm = llvm.call @sh_puts(%ctx, %m) : (!llvm.ptr, !llvm.ptr) -> i64
    %nl = arith.constant 10 : i8
    %pn = llvm.call @sh_putc(%ctx, %nl) : (!llvm.ptr, i8) -> i64
    cf.br ^ret(%c1 : i64)
  ^fail(%fe: i64):
    %f = llvm.call @sh_fail(%ctx, %what, %fe) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%f : i64)
  ^ret(%r: i64):
    return %r : i64
  }
  func.func private @au_desc(%ctx: !llvm.ptr, %job: !llvm.ptr) {
    %ch = layout.load %job, @enc_job::@channels : !llvm.ptr -> i64
    %rate = layout.load %job, @enc_job::@rate : !llvm.ptr -> i64
    %fr = layout.load %job, @enc_job::@nframes : !llvm.ptr -> i64
    %mc = llvm.mlir.addressof @m_ch : !llvm.ptr
    %mh = llvm.mlir.addressof @m_hz : !llvm.ptr
    %mf = llvm.mlir.addressof @m_frames : !llvm.ptr
    %a = llvm.call @sh_putu(%ctx, %ch) : (!llvm.ptr, i64) -> i64
    %b = llvm.call @sh_puts(%ctx, %mc) : (!llvm.ptr, !llvm.ptr) -> i64
    %c = llvm.call @sh_putu(%ctx, %rate) : (!llvm.ptr, i64) -> i64
    %d = llvm.call @sh_puts(%ctx, %mh) : (!llvm.ptr, !llvm.ptr) -> i64
    %e = llvm.call @sh_putu(%ctx, %fr) : (!llvm.ptr, i64) -> i64
    %f = llvm.call @sh_puts(%ctx, %mf) : (!llvm.ptr, !llvm.ptr) -> i64
    return
  }
  func.func private @au_args(%job: !llvm.ptr) -> (!llvm.ptr, i64, i64, i64) {
    %p = layout.load %job, @enc_job::@pcm : !llvm.ptr -> !llvm.ptr
    %fr = layout.load %job, @enc_job::@nframes : !llvm.ptr -> i64
    %ch = layout.load %job, @enc_job::@channels : !llvm.ptr -> i64
    %rate = layout.load %job, @enc_job::@rate : !llvm.ptr -> i64
    return %p, %fr, %ch, %rate : !llvm.ptr, i64, i64, i64
  }
  func.func private @enc_wav(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %einval = arith.constant -22 : i64
    %a:4 = func.call @au_args(%job) : (!llvm.ptr) -> (!llvm.ptr, i64, i64, i64)
    %n = arith.muli %a#1, %a#2 : i64
    %r = llvm.call @wav_encode_s16(%out, %cap, %a#2, %a#3, %c16, %a#0, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    // -1: a format wav_encode_s16 does not write (the hint always fits).
    %bad = arith.cmpi slt, %r, %c0 : i64
    %v = arith.select %bad, %einval, %r : i64
    return %v : i64
  }
  func.func private @g711(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64, %law: i64) -> i64 {
    %a:4 = func.call @au_args(%job) : (!llvm.ptr) -> (!llvm.ptr, i64, i64, i64)
    %r = llvm.call @wav_encode_g711(%a#0, %a#1, %a#2, %a#3, %law, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @enc_ulaw(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %r = func.call @g711(%job, %out, %cap, %c0) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  func.func private @enc_alaw(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c1 = arith.constant 1 : i64
    %r = func.call @g711(%job, %out, %cap, %c1) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i64
    return %r : i64
  }
  func.func private @enc_ima(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %a:4 = func.call @au_args(%job) : (!llvm.ptr) -> (!llvm.ptr, i64, i64, i64)
    %r = llvm.call @wav_encode_ima(%a#0, %a#1, %a#2, %a#3, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }
  func.func private @enc_flac(%job: !llvm.ptr, %out: !llvm.ptr, %cap: i64) -> i64 {
    %c5 = arith.constant 5 : i64
    %l0 = layout.load %job, @enc_job::@level : !llvm.ptr -> i64
    %l = func.call @opt(%l0, %c5) : (i64, i64) -> i64
    %a:4 = func.call @au_args(%job) : (!llvm.ptr) -> (!llvm.ptr, i64, i64, i64)
    %r = llvm.call @flac_encode(%a#0, %a#1, %a#2, %a#3, %l, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    return %r : i64
  }

  // ---- format table ---------------------------------------------------------

  // Row k (0..9): name, option mask, prep, enc, desc, fin; name null past
  // the end.
  func.func private @row(%k: i64) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr) {
    %null = llvm.mlir.zero : !llvm.ptr
    %m0 = arith.constant 0 : i64
    // -q, -r.
    %m_jpeg = arith.constant 3 : i64
    // -d, several ids.
    %m_gif = arith.constant 12 : i64
    // -l.
    %m_flac = arith.constant 16 : i64
    %c5 = arith.constant 5 : i64
    %img = arith.cmpi ult, %k, %c5 : i64
    %ip = work.fn_addr @img_prep
    %id = work.fn_addr @img_desc
    %if = work.fn_addr @img_fin
    %ap = work.fn_addr @au_prep
    %ad = work.fn_addr @au_desc
    %af = work.fn_addr @au_fin
    %prep = arith.select %img, %ip, %ap : !llvm.ptr
    %desc = arith.select %img, %id, %ad : !llvm.ptr
    %fin = arith.select %img, %if, %af : !llvm.ptr
    cf.switch %k : i64, [
      default: ^end,
      0: ^png,
      1: ^jpeg,
      2: ^gif,
      3: ^qoi,
      4: ^bmp,
      5: ^wav,
      6: ^ulaw,
      7: ^alaw,
      8: ^ima,
      9: ^flac
    ]
  ^wav:
    %n5 = llvm.mlir.addressof @f_wav : !llvm.ptr
    %e5 = work.fn_addr @enc_wav
    cf.br ^out(%n5, %m0, %e5 : !llvm.ptr, i64, !llvm.ptr)
  ^ulaw:
    %n6 = llvm.mlir.addressof @f_ulaw : !llvm.ptr
    %e6 = work.fn_addr @enc_ulaw
    cf.br ^out(%n6, %m0, %e6 : !llvm.ptr, i64, !llvm.ptr)
  ^alaw:
    %n7 = llvm.mlir.addressof @f_alaw : !llvm.ptr
    %e7 = work.fn_addr @enc_alaw
    cf.br ^out(%n7, %m0, %e7 : !llvm.ptr, i64, !llvm.ptr)
  ^ima:
    %n8 = llvm.mlir.addressof @f_ima : !llvm.ptr
    %e8 = work.fn_addr @enc_ima
    cf.br ^out(%n8, %m0, %e8 : !llvm.ptr, i64, !llvm.ptr)
  ^flac:
    %n9 = llvm.mlir.addressof @f_flac : !llvm.ptr
    %e9 = work.fn_addr @enc_flac
    cf.br ^out(%n9, %m_flac, %e9 : !llvm.ptr, i64, !llvm.ptr)
  ^png:
    %n0 = llvm.mlir.addressof @f_png : !llvm.ptr
    %e0 = work.fn_addr @enc_png
    cf.br ^out(%n0, %m0, %e0 : !llvm.ptr, i64, !llvm.ptr)
  ^jpeg:
    %n1 = llvm.mlir.addressof @f_jpeg : !llvm.ptr
    %e1 = work.fn_addr @enc_jpeg
    cf.br ^out(%n1, %m_jpeg, %e1 : !llvm.ptr, i64, !llvm.ptr)
  ^gif:
    %n2 = llvm.mlir.addressof @f_gif : !llvm.ptr
    %e2 = work.fn_addr @enc_gif
    cf.br ^out(%n2, %m_gif, %e2 : !llvm.ptr, i64, !llvm.ptr)
  ^qoi:
    %n3 = llvm.mlir.addressof @f_qoi : !llvm.ptr
    %e3 = work.fn_addr @enc_qoi
    cf.br ^out(%n3, %m0, %e3 : !llvm.ptr, i64, !llvm.ptr)
  ^bmp:
    %n4 = llvm.mlir.addressof @f_bmp : !llvm.ptr
    %e4 = work.fn_addr @enc_bmp
    cf.br ^out(%n4, %m0, %e4 : !llvm.ptr, i64, !llvm.ptr)
  ^end:
    cf.br ^out(%null, %m0, %null : !llvm.ptr, i64, !llvm.ptr)
  ^out(%name: !llvm.ptr, %mask: i64, %enc: !llvm.ptr):
    return %name, %mask, %prep, %enc, %desc, %fin : !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr
  }

  // Row whose name is word 1; -1 when none.
  func.func private @lookup(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %r:2 = scf.while (%k = %c0, %found = %cm1) : (i64, i64) -> (i64, i64) {
      %row:6 = func.call @row(%k) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
      %more = llvm.icmp "ne" %row#0, %null : !llvm.ptr
      %none = arith.cmpi slt, %found, %c0 : i64
      %go = arith.andi %more, %none : i1
      scf.condition(%go) %k, %found : i64, i64
    } do {
    ^bb0(%k: i64, %found: i64):
      %row:6 = func.call @row(%k) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
      %is = llvm.call @sh_arg_is(%ctx, %c1, %row#0) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %f = arith.select %is, %k, %found : i64
      %k1 = arith.addi %k, %c1 : i64
      scf.yield %k1, %f : i64, i64
    }
    return %r#1 : i64
  }

  // Options from word 2 on into job; returns the first id word, or -1 for
  // an unknown option, a missing or bad value, or one the mask forbids.
  func.func private @options(%ctx: !llvm.ptr, %job: !llvm.ptr, %mask: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %cm1 = arith.constant -1 : i64
    %dash = arith.constant 45 : i8
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %oq = llvm.mlir.addressof @o_q : !llvm.ptr
    %or = llvm.mlir.addressof @o_r : !llvm.ptr
    %od = llvm.mlir.addressof @o_d : !llvm.ptr
    %ol = llvm.mlir.addressof @o_l : !llvm.ptr
    %c16 = arith.constant 16 : i64
    %r:2 = scf.while (%i = %c2, %res = %c0) : (i64, i64) -> (i64, i64) {
      %in = arith.cmpi ult, %i, %argc : i64
      %ok = arith.cmpi eq, %res, %c0 : i64
      %isopt = scf.if %in -> (i1) {
        %a = llvm.call @sh_arg(%ctx, %i) : (!llvm.ptr, i64) -> !llvm.ptr
        %ch = llvm.load %a : !llvm.ptr -> i8
        %d = arith.cmpi eq, %ch, %dash : i8
        scf.yield %d : i1
      } else {
        %f = arith.constant false
        scf.yield %f : i1
      }
      %go = arith.andi %isopt, %ok : i1
      scf.condition(%go) %i, %res : i64, i64
    } do {
    ^bb0(%i: i64, %res: i64):
      %isq = llvm.call @sh_arg_is(%ctx, %i, %oq) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isr = llvm.call @sh_arg_is(%ctx, %i, %or) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isd = llvm.call @sh_arg_is(%ctx, %i, %od) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %isl = llvm.call @sh_arg_is(%ctx, %i, %ol) : (!llvm.ptr, i64, !llvm.ptr) -> i1
      %bitl = arith.select %isl, %c16, %c4 : i64
      %bit0 = arith.select %isr, %c2, %bitl : i64
      %bit = arith.select %isq, %c1, %bit0 : i64
      %known0 = arith.ori %isq, %isr : i1
      %known1 = arith.ori %known0, %isd : i1
      %known = arith.ori %known1, %isl : i1
      %allowed0 = arith.andi %mask, %bit : i64
      %allowed = arith.cmpi ne, %allowed0, %c0 : i64
      %vi = arith.addi %i, %c1 : i64
      %hasv = arith.cmpi ult, %vi, %argc : i64
      %k0 = arith.andi %known, %allowed : i1
      %k1 = arith.andi %k0, %hasv : i1
      %nres = scf.if %k1 -> (i64) {
        %a = llvm.call @sh_arg(%ctx, %vi) : (!llvm.ptr, i64) -> !llvm.ptr
        %al = llvm.call @sh_arglen(%ctx, %vi) : (!llvm.ptr, i64) -> i64
        %e = llvm.call @sh_parse_u64(%a, %al, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
        // Ranges: -q 1..100, -r and -d 16-bit fields (JPEG DRI, GIF
        // delay), -l 0..8.
        %vr = llvm.load %vp : !llvm.ptr -> i64
        %c100r = arith.constant 100 : i64
        %c8r = arith.constant 8 : i64
        %c65535 = arith.constant 65535 : i64
        %hi0 = arith.select %isl, %c8r, %c65535 : i64
        %hi = arith.select %isq, %c100r, %hi0 : i64
        %c1r = arith.constant 1 : i64
        %lo = arith.select %isq, %c1r, %c0 : i64
        %gelo = arith.cmpi uge, %vr, %lo : i64
        %lehi = arith.cmpi ule, %vr, %hi : i64
        %inr = arith.andi %gelo, %lehi : i1
        %parsed = arith.cmpi eq, %e, %c0 : i64
        %pok = arith.andi %parsed, %inr : i1
        %rr = scf.if %pok -> (i64) {
          %v = llvm.load %vp : !llvm.ptr -> i64
          scf.if %isq {
            layout.store %v, %job, @enc_job::@quality : i64, !llvm.ptr
          }
          scf.if %isr {
            layout.store %v, %job, @enc_job::@restart : i64, !llvm.ptr
          }
          scf.if %isd {
            layout.store %v, %job, @enc_job::@delay : i64, !llvm.ptr
          }
          scf.if %isl {
            layout.store %v, %job, @enc_job::@level : i64, !llvm.ptr
          }
          scf.yield %c0 : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %rr : i64
      } else {
        scf.yield %cm1 : i64
      }
      %i2 = arith.addi %i, %c2 : i64
      scf.yield %i2, %nres : i64, i64
    }
    %bad = arith.cmpi ne, %r#1, %c0 : i64
    %v = arith.select %bad, %cm1, %r#0 : i64
    return %v : i64
  }

  // Encodes with a growing buffer: (buffer, bytes | -errno); the buffer is
  // null on failure.
  func.func private @encode(%enc: !llvm.ptr, %job: !llvm.ptr) -> (!llvm.ptr, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %enomem = arith.constant -12 : i64
    %enospc = arith.constant -28 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %cap0 = layout.load %job, @enc_job::@hint : !llvm.ptr -> i64
    %r:4 = scf.while (%cap = %cap0, %try = %c0, %res = %enospc, %buf = %null) : (i64, i64, i64, !llvm.ptr) -> (i64, i64, i64, !llvm.ptr) {
      %full = arith.cmpi eq, %res, %enospc : i64
      %left = arith.cmpi ult, %try, %c5 : i64
      %go = arith.andi %full, %left : i1
      scf.condition(%go) %cap, %try, %res, %buf : i64, i64, i64, !llvm.ptr
    } do {
    ^bb0(%cap: i64, %try: i64, %res: i64, %buf: !llvm.ptr):
      llvm.call @free(%buf) : (!llvm.ptr) -> ()
      %nb = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
      %oom = llvm.icmp "eq" %nb, %null : !llvm.ptr
      %x = scf.if %oom -> (i64) {
        scf.yield %enomem : i64
      } else {
        %e = llvm.call %enc(%job, %nb, %cap) : !llvm.ptr, (!llvm.ptr, !llvm.ptr, i64) -> i64
        scf.yield %e : i64
      }
      %cap2 = arith.muli %cap, %c2 : i64
      %t1 = arith.addi %try, %c1 : i64
      scf.yield %cap2, %t1, %x, %nb : i64, i64, i64, !llvm.ptr
    }
    %ok = arith.cmpi sge, %r#2, %c0 : i64
    %out = scf.if %ok -> (!llvm.ptr) {
      scf.yield %r#3 : !llvm.ptr
    } else {
      llvm.call @free(%r#3) : (!llvm.ptr) -> ()
      scf.yield %null : !llvm.ptr
    }
    return %out, %r#2 : !llvm.ptr, i64
  }

  // New committed object holding buf[0, n); its id or -errno.
  func.func private @store(%buf: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %enodev = arith.constant -19 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    %r = scf.if %nost -> (i64) {
      scf.yield %enodev : i64
    } else {
      %ng = llvm.mlir.addressof @next_shard : !llvm.ptr
      %k = llvm.atomicrmw add %ng, %c1 monotonic : !llvm.ptr, i64
      %nsh = llvm.call @store_shards(%st) : (!llvm.ptr) -> i64
      %shard = arith.remui %k, %nsh : i64
      %id = llvm.call @obj_create(%st, %shard, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %bad = arith.cmpi slt, %id, %c0 : i64
      %r2 = scf.if %bad -> (i64) {
        scf.yield %id : i64
      } else {
        %cm = llvm.call @store_commit(%st, %shard) : (!llvm.ptr, i64) -> i64
        %cbad = arith.cmpi slt, %cm, %c0 : i64
        %v = arith.select %cbad, %cm, %id : i64
        scf.yield %v : i64
      }
      scf.yield %r2 : i64
    }
    return %r : i64
  }

  func.func @sh_cmd_encode(%ctx: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %cm1 = arith.constant -1 : i64
    %z8 = arith.constant 0 : i8
    %what = llvm.mlir.addressof @s_encode : !llvm.ptr
    %argc = llvm.call @sh_argc(%ctx) : (!llvm.ptr) -> i64
    %enough = arith.cmpi uge, %argc, %c3 : i64
    cf.cond_br %enough, ^fmt, ^usage
  ^usage:
    %u = llvm.mlir.addressof @sh_usage_encode : !llvm.ptr
    %ru = llvm.call @sh_usage(%ctx, %u) : (!llvm.ptr, !llvm.ptr) -> i64
    return %ru : i64
  ^fmt:
    %k = func.call @lookup(%ctx) : (!llvm.ptr) -> i64
    %known = arith.cmpi sge, %k, %c0 : i64
    cf.cond_br %known, ^opts, ^usage
  ^opts:
    %row:6 = func.call @row(%k) : (i64) -> (!llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr)
    %jsz = layout.size @enc_job
    %job = llvm.alloca %jsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %uj = llvm.call @memset(%job, %z8, %jsz) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    layout.store %cm1, %job, @enc_job::@quality : i64, !llvm.ptr
    layout.store %cm1, %job, @enc_job::@restart : i64, !llvm.ptr
    layout.store %cm1, %job, @enc_job::@delay : i64, !llvm.ptr
    layout.store %cm1, %job, @enc_job::@level : i64, !llvm.ptr
    %first = func.call @options(%ctx, %job, %row#1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %nids = arith.subi %argc, %first : i64
    %optok = arith.cmpi sge, %first, %c0 : i64
    %hasid = arith.cmpi sgt, %nids, %c0 : i64
    %several = arith.cmpi sgt, %nids, %c1 : i64
    %multi0 = arith.andi %row#1, %c8 : i64
    %multi = arith.cmpi ne, %multi0, %c0 : i64
    %true = arith.constant true
    %single = arith.xori %several, %true : i1
    %idsok = arith.ori %single, %multi : i1
    %a0 = arith.andi %optok, %hasid : i1
    %argsok = arith.andi %a0, %idsok : i1
    cf.cond_br %argsok, ^prep, ^usage
  ^prep:
    layout.store %first, %job, @enc_job::@first : i64, !llvm.ptr
    layout.store %nids, %job, @enc_job::@nids : i64, !llvm.ptr
    %ps = llvm.call %row#2(%ctx, %job) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> i64
    %pok = arith.cmpi eq, %ps, %c0 : i64
    cf.cond_br %pok, ^encode, ^ret(%ps : i64)
  ^encode:
    %enc:2 = func.call @encode(%row#3, %job) : (!llvm.ptr, !llvm.ptr) -> (!llvm.ptr, i64)
    %eok = arith.cmpi sge, %enc#1, %c0 : i64
    cf.cond_br %eok, ^store, ^fail(%enc#1 : i64)
  ^store:
    %id = func.call @store(%enc#0, %enc#1) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%enc#0) : (!llvm.ptr) -> ()
    %sok = arith.cmpi sge, %id, %c0 : i64
    cf.cond_br %sok, ^report, ^fail(%id : i64)
  ^report:
    %mh = llvm.mlir.addressof @m_head : !llvm.ptr
    %p0 = llvm.call @sh_puts(%ctx, %mh) : (!llvm.ptr, !llvm.ptr) -> i64
    %p1 = llvm.call @sh_puts(%ctx, %row#0) : (!llvm.ptr, !llvm.ptr) -> i64
    %sp = arith.constant 32 : i8
    %p2 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
    llvm.call %row#4(%ctx, %job) : !llvm.ptr, (!llvm.ptr, !llvm.ptr) -> ()
    %ma = llvm.mlir.addressof @m_arrow : !llvm.ptr
    %p3 = llvm.call @sh_puts(%ctx, %ma) : (!llvm.ptr, !llvm.ptr) -> i64
    %p4 = llvm.call @sh_puthex(%ctx, %id) : (!llvm.ptr, i64) -> i64
    %p5 = llvm.call @sh_putc(%ctx, %sp) : (!llvm.ptr, i8) -> i64
    %p6 = llvm.call @sh_putu(%ctx, %enc#1) : (!llvm.ptr, i64) -> i64
    %mb = llvm.mlir.addressof @m_bytes : !llvm.ptr
    %p7 = llvm.call @sh_puts(%ctx, %mb) : (!llvm.ptr, !llvm.ptr) -> i64
    llvm.call %row#5(%job) : !llvm.ptr, (!llvm.ptr) -> ()
    cf.br ^ret(%c0 : i64)
  ^fail(%e: i64):
    llvm.call %row#5(%job) : !llvm.ptr, (!llvm.ptr) -> ()
    %rf = llvm.call @sh_fail(%ctx, %what, %e) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    cf.br ^ret(%rf : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
