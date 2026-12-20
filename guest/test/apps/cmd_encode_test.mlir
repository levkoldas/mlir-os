// The `encode` shell command (apps/cmd_encode.mlir) through a shell session
// with a store disk (the `store` case).  Sources are PNG objects written
// with the store API: t_img_synth kind 1 (alpha ramp), kind 7 (smooth,
// opaque) and kinds 4, 6, 5 (animation frames), 97x61.  Each run must
// print exactly "encode: <fmt> 97x61 -> 0x<id> <n> bytes", and the new
// object must hold n bytes that the guest decoder turns back into the
// source: png, qoi and bmp exactly (alpha included); jpeg -q 90 -r 2 within
// 35 dB PSNR, with DRI and RST0 markers; gif -d 7 of three ids an animation
// gif_info counts 3 images of, whose first frame (5 colours) is exact.
// Every object the tests create is deleted again (other store tests count
// on low ids being free).  Bad lines: an unknown format, -q for png, two
// ids for jpeg, -q 0 for jpeg, a GIF delay past 16 bits (usage, status 2)
// and a missing object (status 1).
// test_cmd_encode_audio: a 1 s stereo 44.1 kHz S16 WAV (two tones plus
// xorshift noise, written with wav_encode_s16): `encode flac -l 8` must
// print "encode: flac 2ch 44100Hz 44100 frames -> 0x<id> <n> bytes" and
// the object must decode with flac_dec_* to exactly the source samples
// (MD5 checked), smaller than the WAV; `encode wav-ulaw` of the FLAC object
// (FLAC input) must give a G.711 WAV (format 7) of 44100 frames; `encode
// flac` of a PNG -> status 1.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @store_commit(!llvm.ptr, i64) -> i64
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_size(!llvm.ptr, i64) -> i64
  llvm.func @obj_read(!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @attr_delete_object(!llvm.ptr, i64) -> i64
  llvm.func @png_encode(!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @png_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @jpeg_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @gif_info(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @qoi_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @bmp_decode(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  func.func private @t_img_synth(!llvm.ptr, i64, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)

  llvm.mlir.global internal constant @l_png("encode png \00")
  llvm.mlir.global internal constant @l_jpeg("encode jpeg -q 90 -r 2 \00")
  llvm.mlir.global internal constant @l_gif("encode gif -d 7 \00")
  llvm.mlir.global internal constant @l_qoi("encode qoi \00")
  llvm.mlir.global internal constant @l_bmp("encode bmp \00")
  llvm.mlir.global internal constant @l_tiff("encode tiff \00")
  llvm.mlir.global internal constant @l_pngq("encode png -q 50 \00")
  llvm.mlir.global internal constant @l_jpegq0("encode jpeg -q 0 \00")
  llvm.mlir.global internal constant @l_gifd("encode gif -d 65536 \00")
  llvm.mlir.global internal constant @l_jpeg2("encode jpeg \00")
  llvm.mlir.global internal constant @l_missing("encode png 0xfff0000000000001\00")
  llvm.mlir.global internal constant @h_png("encode: png 97x61 -> 0x\00")
  llvm.mlir.global internal constant @h_jpeg("encode: jpeg 97x61 -> 0x\00")
  llvm.mlir.global internal constant @h_gif("encode: gif 97x61 -> 0x\00")
  llvm.mlir.global internal constant @h_qoi("encode: qoi 97x61 -> 0x\00")
  llvm.mlir.global internal constant @h_bmp("encode: bmp 97x61 -> 0x\00")
  llvm.mlir.global internal constant @s_bytes(" bytes\0A")
  llvm.mlir.global internal constant @l_flac("encode flac -l 8 \00")
  llvm.mlir.global internal constant @l_ulaw("encode wav-ulaw \00")
  llvm.mlir.global internal constant @l_flac0("encode flac \00")
  llvm.mlir.global internal constant @h_flac("encode: flac 2ch 44100Hz 44100 frames -> 0x\00")
  llvm.mlir.global internal constant @h_ulaw("encode: wav-ulaw 2ch 44100Hz 44100 frames -> 0x\00")
  llvm.func @wav_encode_s16(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @flac_dec_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @flac_dec_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_free(!llvm.ptr)

  func.func private @ld8(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %v = llvm.load %a : !llvm.ptr -> i8
    %r = arith.extui %v : i8 to i64
    return %r : i64
  }
  func.func private @ld32(%p: !llvm.ptr, %i: i64) -> i64 {
    %a = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %a : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  // A PNG object of t_img_synth kind at 97x61 (pixels into px); its id.
  func.func private @source(%st: !llvm.ptr, %kind: i64, %px: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c6 = arith.constant 6 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %cap = arith.constant 131072 : i64
    func.call @t_img_synth(%px, %c97, %c61, %kind) : (!llvm.ptr, i64, i64, i64) -> ()
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %n = llvm.call @png_encode(%px, %c97, %c61, %c6, %buf, %cap) : (!llvm.ptr, i64, i64, i64, !llvm.ptr, i64) -> i64
    %id = llvm.call @obj_create(%st, %c0, %buf, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %id : i64
  }
  // Deletes object id (as `obj rm`) when id >= 0.
  func.func private @drop(%st: !llvm.ptr, %id: i64) {
    %c0 = arith.constant 0 : i64
    %ok = arith.cmpi sge, %id, %c0 : i64
    scf.if %ok {
      %r = llvm.call @attr_delete_object(%st, %id) : (!llvm.ptr, i64) -> i64
    }
    return
  }
  // The id @run stored (then -1 again), dropped.
  func.func private @drop_out(%st: !llvm.ptr, %idout: !llvm.ptr) {
    %cm1 = arith.constant -1 : i64
    %id = llvm.load %idout : !llvm.ptr -> i64
    func.call @drop(%st, %id) : (!llvm.ptr, i64) -> ()
    llvm.store %cm1, %idout : i64, !llvm.ptr
    return
  }
  // prefix then " 0x<id>" for each of the n ids into line (NUL-terminated).
  func.func private @line(%line: !llvm.ptr, %prefix: !llvm.ptr, %ids: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c32 = arith.constant 32 : i64
    %sp = arith.constant 32 : i8
    %zero = arith.constant 48 : i8
    %x = arith.constant 120 : i8
    %nul = arith.constant 0 : i8
    %pl = llvm.call @strlen(%prefix) : (!llvm.ptr) -> i64
    %u = llvm.call @memcpy(%line, %prefix, %pl) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %end = scf.for %i = %c0 to %n step %c1 iter_args(%pos = %pl) -> (i64) : i64 {
      %first = arith.cmpi eq, %i, %c0 : i64
      %p1 = scf.if %first -> (i64) {
        scf.yield %pos : i64
      } else {
        %a = llvm.getelementptr %line[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        llvm.store %sp, %a : i8, !llvm.ptr
        %q = arith.addi %pos, %c1 : i64
        scf.yield %q : i64
      }
      %a0 = llvm.getelementptr %line[%p1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %zero, %a0 : i8, !llvm.ptr
      %a1 = llvm.getelementptr %a0[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %x, %a1 : i8, !llvm.ptr
      %p2 = arith.addi %p1, %c2 : i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %d = llvm.getelementptr %line[%p2] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k = llvm.call @fmt_u64(%d, %c32, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
      %p3 = arith.addi %p2, %k : i64
      scf.yield %p3 : i64
    }
    %e = llvm.getelementptr %line[%end] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nul, %e : i8, !llvm.ptr
    return
  }
  // Runs the line; when it succeeds with "<head><hex id> <n> bytes\n",
  // loads the new object into buf (cap bytes), stores its id to *idout and
  // returns its size (= n), else -1.
  func.func private @run(%line: !llvm.ptr, %head: !llvm.ptr, %st: !llvm.ptr, %buf: !llvm.ptr, %cap: i64, %idout: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c32 = arith.constant 32 : i64
    %c512 = arith.constant 512 : i64
    %cm1 = arith.constant -1 : i64
    %out = llvm.call @alloc(%c512) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%line, %out, %c512) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %hl = llvm.call @strlen(%head) : (!llvm.ptr) -> i64
    %ok0 = arith.cmpi eq, %r#0, %c0 : i64
    %long = arith.cmpi ugt, %r#1, %hl : i64
    %ok1 = arith.andi %ok0, %long : i1
    %res = scf.if %ok1 -> (i64) {
      %same = func.call @t_memeq(%out, %head, %hl) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      // Hex id up to the space, then the decimal size up to " bytes\n".
      %sp = scf.while (%i = %hl) : (i64) -> i64 {
        %in = arith.cmpi ult, %i, %r#1 : i64
        %notsp = scf.if %in -> (i1) {
          %ch = func.call @ld8(%out, %i) : (!llvm.ptr, i64) -> i64
          %ns = arith.cmpi ne, %ch, %c32 : i64
          scf.yield %ns : i1
        } else {
          %f = arith.constant false
          scf.yield %f : i1
        }
        scf.condition(%notsp) %i : i64
      } do {
      ^bb0(%i: i64):
        %i1 = arith.addi %i, %c1 : i64
        scf.yield %i1 : i64
      }
      %vp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
      %h2 = arith.subi %hl, %c1 : i64
      %h3 = arith.subi %h2, %c1 : i64
      %idp = llvm.getelementptr %out[%h3] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %idl = arith.subi %sp, %h3 : i64
      %e1 = llvm.call @sh_parse_u64(%idp, %idl, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %id = llvm.load %vp : !llvm.ptr -> i64
      llvm.store %id, %idout : i64, !llvm.ptr
      %ns = arith.addi %sp, %c1 : i64
      %tail = arith.subi %r#1, %c7 : i64
      %nl = arith.subi %tail, %ns : i64
      %np = llvm.getelementptr %out[%ns] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e2 = llvm.call @sh_parse_u64(%np, %nl, %vp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %n = llvm.load %vp : !llvm.ptr -> i64
      %tp = llvm.getelementptr %out[%tail] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %sb = llvm.mlir.addressof @s_bytes : !llvm.ptr
      %teq = func.call @t_memeq(%tp, %sb, %c7) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %p0 = arith.cmpi eq, %e1, %c0 : i64
      %p1 = arith.cmpi eq, %e2, %c0 : i64
      %a0 = arith.andi %same, %teq : i1
      %a1 = arith.andi %p0, %p1 : i1
      %parsed = arith.andi %a0, %a1 : i1
      %got = scf.if %parsed -> (i64) {
        %size = llvm.call @obj_size(%st, %id) : (!llvm.ptr, i64) -> i64
        %match = arith.cmpi eq, %size, %n : i64
        %fits = arith.cmpi ule, %n, %cap : i64
        %rd = arith.andi %match, %fits : i1
        %g = scf.if %rd -> (i64) {
          %k = llvm.call @obj_read(%st, %id, %c0, %buf, %n) : (!llvm.ptr, i64, i64, !llvm.ptr, i64) -> i64
          %kok = arith.cmpi eq, %k, %n : i64
          %v = arith.select %kok, %n, %cm1 : i64
          scf.yield %v : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %g : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %got : i64
    } else {
      scf.yield %cm1 : i64
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %res : i64
  }
  // RGBA bytes equal the words 0xAARRGGBB.
  func.func private @rgba_eq(%px: !llvm.ptr, %rgba: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %bad = scf.for %i = %c0 to %n step %c1 iter_args(%b = %c0) -> (i64) : i64 {
      %v = func.call @ld32(%px, %i) : (!llvm.ptr, i64) -> i64
      %o = arith.muli %i, %c4 : i64
      %o1 = arith.addi %o, %c1 : i64
      %o2 = arith.addi %o, %c2 : i64
      %o3 = arith.addi %o, %c3 : i64
      %r = func.call @ld8(%rgba, %o) : (!llvm.ptr, i64) -> i64
      %g = func.call @ld8(%rgba, %o1) : (!llvm.ptr, i64) -> i64
      %bl = func.call @ld8(%rgba, %o2) : (!llvm.ptr, i64) -> i64
      %a = func.call @ld8(%rgba, %o3) : (!llvm.ptr, i64) -> i64
      %as = arith.shli %a, %c24 : i64
      %rs = arith.shli %r, %c16 : i64
      %gs = arith.shli %g, %c8 : i64
      %w0 = arith.ori %as, %rs : i64
      %w1 = arith.ori %w0, %gs : i64
      %w = arith.ori %w1, %bl : i64
      %ne = arith.cmpi ne, %w, %v : i64
      %nz = arith.extui %ne : i1 to i64
      %b1 = arith.ori %b, %nz : i64
      scf.yield %b1 : i64
    }
    %ok = arith.cmpi eq, %bad, %c0 : i64
    return %ok : i1
  }
  func.func private @sse(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c255 = arith.constant 255 : i64
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %x = func.call @ld32(%a, %i) : (!llvm.ptr, i64) -> i64
      %y = func.call @ld32(%b, %i) : (!llvm.ptr, i64) -> i64
      %s = scf.for %k = %c0 to %c3 step %c1 iter_args(%t = %acc) -> (i64) : i64 {
        %sh = arith.muli %k, %c8 : i64
        %xs = arith.shrui %x, %sh : i64
        %ys = arith.shrui %y, %sh : i64
        %xv = arith.andi %xs, %c255 : i64
        %yv = arith.andi %ys, %c255 : i64
        %d = arith.subi %xv, %yv : i64
        %d2 = arith.muli %d, %d : i64
        %t1 = arith.addi %t, %d2 : i64
        scf.yield %t1 : i64
      }
      scf.yield %s : i64
    }
    return %r : i64
  }
  // Number of FF DD (DRI) and FF D0 (RST0) markers in buf[0, n): 1 when both
  // are present.
  func.func private @has_restart(%buf: !llvm.ptr, %n: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c208 = arith.constant 208 : i64
    %c221 = arith.constant 221 : i64
    %c255 = arith.constant 255 : i64
    %nm1 = arith.subi %n, %c1 : i64
    %f = scf.for %i = %c0 to %nm1 step %c1 iter_args(%m = %c0) -> (i64) : i64 {
      %a = func.call @ld8(%buf, %i) : (!llvm.ptr, i64) -> i64
      %i1 = arith.addi %i, %c1 : i64
      %b = func.call @ld8(%buf, %i1) : (!llvm.ptr, i64) -> i64
      %ff = arith.cmpi eq, %a, %c255 : i64
      %dri0 = arith.cmpi eq, %b, %c221 : i64
      %rst0 = arith.cmpi eq, %b, %c208 : i64
      %dri = arith.andi %ff, %dri0 : i1
      %rst = arith.andi %ff, %rst0 : i1
      %dz = arith.extui %dri : i1 to i64
      %rz0 = arith.extui %rst : i1 to i64
      %rz = arith.shli %rz0, %c1 : i64
      %m1 = arith.ori %m, %dz : i64
      %m2 = arith.ori %m1, %rz : i64
      scf.yield %m2 : i64
    }
    %c3 = arith.constant 3 : i64
    %both = arith.cmpi eq, %f, %c3 : i64
    return %both : i1
  }

  func.func @test_cmd_encode() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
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
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c13 = arith.constant 13 : i64
    %c14 = arith.constant 14 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c61 = arith.constant 61 : i64
    %c97 = arith.constant 97 : i64
    %c10000 = arith.constant 10000 : i64
    %lim = arith.constant 205626 : i64
    %cap = arith.constant 262144 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    %n = arith.muli %c97, %c61 : i64
    %nb = arith.muli %n, %c4 : i64
    %pa = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %ps = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %pf = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %tmp = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %line = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %ids = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %idout = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cm1i = arith.constant -1 : i64
    llvm.store %cm1i, %idout : i64, !llvm.ptr
    %ida = func.call @source(%st, %c1, %pa) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %ids7 = func.call @source(%st, %c7, %ps) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %idf0 = func.call @source(%st, %c4, %pf) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %idf1 = func.call @source(%st, %c6, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %idf2 = func.call @source(%st, %c5, %tmp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %s0 = arith.cmpi sge, %ida, %c0 : i64
    %s1 = arith.cmpi sge, %ids7, %c0 : i64
    %s2 = arith.cmpi sge, %idf2, %c0 : i64
    %s01 = arith.andi %s0, %s1 : i1
    %srcok = arith.andi %s01, %s2 : i1
    %a0 = func.call @t_expect(%c0, %srcok, %c2) : (i64, i1, i64) -> i64
    llvm.store %ida, %ids : i64, !llvm.ptr
    // png: exact, alpha kept.
    %lp = llvm.mlir.addressof @l_png : !llvm.ptr
    %hp = llvm.mlir.addressof @h_png : !llvm.ptr
    func.call @line(%line, %lp, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n1 = func.call @run(%line, %hp, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %n1p = arith.maxsi %n1, %c1 : i64
    %d1 = llvm.call @png_decode(%buf, %n1p, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q1 = func.call @t_memeq(%pa, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r1 = arith.cmpi eq, %d1, %n : i64
    %k1 = arith.andi %r1, %q1 : i1
    %a1 = func.call @t_expect(%a0, %k1, %c3) : (i64, i1, i64) -> i64
    // qoi and bmp: exact RGBA.
    %lq = llvm.mlir.addressof @l_qoi : !llvm.ptr
    %hq = llvm.mlir.addressof @h_qoi : !llvm.ptr
    func.call @line(%line, %lq, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n2 = func.call @run(%line, %hq, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %n2p = arith.maxsi %n2, %c1 : i64
    %d2 = llvm.call @qoi_decode(%buf, %n2p, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q2 = func.call @rgba_eq(%pa, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r2 = arith.cmpi eq, %d2, %n : i64
    %k2 = arith.andi %r2, %q2 : i1
    %a2 = func.call @t_expect(%a1, %k2, %c4) : (i64, i1, i64) -> i64
    %lb = llvm.mlir.addressof @l_bmp : !llvm.ptr
    %hb = llvm.mlir.addressof @h_bmp : !llvm.ptr
    func.call @line(%line, %lb, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n3 = func.call @run(%line, %hb, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %n3p = arith.maxsi %n3, %c1 : i64
    %d3 = llvm.call @bmp_decode(%buf, %n3p, %dec, %nb) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q3 = func.call @rgba_eq(%pa, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %r3 = arith.cmpi eq, %d3, %n : i64
    %k3 = arith.andi %r3, %q3 : i1
    %a3 = func.call @t_expect(%a2, %k3, %c5) : (i64, i1, i64) -> i64
    // jpeg -q 90 -r 2 of the smooth image.
    llvm.store %ids7, %ids : i64, !llvm.ptr
    %lj = llvm.mlir.addressof @l_jpeg : !llvm.ptr
    %hj = llvm.mlir.addressof @h_jpeg : !llvm.ptr
    func.call @line(%line, %lj, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n4 = func.call @run(%line, %hj, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %n4p = arith.maxsi %n4, %c2 : i64
    %d4 = llvm.call @jpeg_decode(%buf, %n4p, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %e4 = func.call @sse(%ps, %dec, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %e4s = arith.muli %e4, %c10000 : i64
    %n3x = arith.muli %n, %c3 : i64
    %bound = arith.muli %n3x, %lim : i64
    %good = arith.cmpi ule, %e4s, %bound : i64
    %r4 = arith.cmpi eq, %d4, %n : i64
    %rst = func.call @has_restart(%buf, %n4p) : (!llvm.ptr, i64) -> i1
    %k4a = arith.andi %r4, %good : i1
    %k4 = arith.andi %k4a, %rst : i1
    %a4 = func.call @t_expect(%a3, %k4, %c6) : (i64, i1, i64) -> i64
    // gif -d 7 of three frames.
    %ip1 = llvm.getelementptr %ids[1] : (!llvm.ptr) -> !llvm.ptr, i64
    %ip2 = llvm.getelementptr %ids[2] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %idf0, %ids : i64, !llvm.ptr
    llvm.store %idf1, %ip1 : i64, !llvm.ptr
    llvm.store %idf2, %ip2 : i64, !llvm.ptr
    %lg = llvm.mlir.addressof @l_gif : !llvm.ptr
    %hg = llvm.mlir.addressof @h_gif : !llvm.ptr
    func.call @line(%line, %lg, %ids, %c3) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %n5 = func.call @run(%line, %hg, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %n5p = arith.maxsi %n5, %c1 : i64
    %info = llvm.alloca %c4 x i64 : (i64) -> !llvm.ptr
    %gi = llvm.call @gif_info(%buf, %n5p, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %imgp = llvm.getelementptr %info[2] : (!llvm.ptr) -> !llvm.ptr, i64
    %imgs = llvm.load %imgp : !llvm.ptr -> i64
    %d5 = llvm.call @gif_decode(%buf, %n5p, %dec, %n) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %q5 = func.call @t_memeq(%pf, %dec, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %g0 = arith.cmpi eq, %gi, %c0 : i64
    %g1 = arith.cmpi eq, %imgs, %c3 : i64
    %g2 = arith.cmpi eq, %d5, %n : i64
    %g01 = arith.andi %g0, %g1 : i1
    %g012 = arith.andi %g01, %g2 : i1
    %k5 = arith.andi %g012, %q5 : i1
    %a5 = func.call @t_expect(%a4, %k5, %c7) : (i64, i1, i64) -> i64
    // Bad lines.
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %lt = llvm.mlir.addressof @l_tiff : !llvm.ptr
    func.call @line(%line, %lt, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b1:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a6 = func.call @t_expect_eq(%a5, %b1#0, %c2, %c8) : (i64, i64, i64, i64) -> i64
    %lpq = llvm.mlir.addressof @l_pngq : !llvm.ptr
    func.call @line(%line, %lpq, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b2:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a7 = func.call @t_expect_eq(%a6, %b2#0, %c2, %c9) : (i64, i64, i64, i64) -> i64
    %lj2 = llvm.mlir.addressof @l_jpeg2 : !llvm.ptr
    func.call @line(%line, %lj2, %ids, %c2) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b3:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a8 = func.call @t_expect_eq(%a7, %b3#0, %c2, %c10) : (i64, i64, i64, i64) -> i64
    %lq0 = llvm.mlir.addressof @l_jpegq0 : !llvm.ptr
    func.call @line(%line, %lq0, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b5:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %c12r = arith.constant 12 : i64
    %a8b = func.call @t_expect_eq(%a8, %b5#0, %c2, %c12r) : (i64, i64, i64, i64) -> i64
    %lgd = llvm.mlir.addressof @l_gifd : !llvm.ptr
    func.call @line(%line, %lgd, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b6:2 = func.call @t_sh_capture(%line, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %c13r = arith.constant 13 : i64
    %a8c = func.call @t_expect_eq(%a8b, %b6#0, %c2, %c13r) : (i64, i64, i64, i64) -> i64
    %lm = llvm.mlir.addressof @l_missing : !llvm.ptr
    %b4:2 = func.call @t_sh_capture(%lm, %out, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a9 = func.call @t_expect_eq(%a8c, %b4#0, %c1, %c11) : (i64, i64, i64, i64) -> i64
    func.call @drop(%st, %ida) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %ids7) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %idf0) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %idf1) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %idf2) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%pa) : (!llvm.ptr) -> ()
    llvm.call @free(%ps) : (!llvm.ptr) -> ()
    llvm.call @free(%pf) : (!llvm.ptr) -> ()
    llvm.call @free(%tmp) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_cmd_encode_audio() -> i64 attributes {test.cases = "store", test.timeout_ms = 120000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c16 = arith.constant 16 : i64
    %c44 = arith.constant 44 : i64
    %c61 = arith.constant 61 : i64
    %frames = arith.constant 44100 : i64
    %cap = arith.constant 524288 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %nost = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %nost, ^nostore, ^go
  ^nostore:
    return %c1 : i64
  ^go:
    // Samples: left 440 Hz, right 1 kHz triangle waves plus noise.
    %n = arith.muli %frames, %c2 : i64
    %nb = arith.muli %n, %c2 : i64
    %pcm = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %seed = arith.constant 88172645463325252 : i64
    %u = scf.for %i = %c0 to %n step %c1 iter_args(%x = %seed) -> (i64) : i64 {
      %c13 = arith.constant 13 : i64
      %c17 = arith.constant 17 : i64
      %t1 = arith.shli %x, %c13 : i64
      %x1 = arith.xori %x, %t1 : i64
      %t2 = arith.shrui %x1, %c7 : i64
      %x2 = arith.xori %x1, %t2 : i64
      %t3 = arith.shli %x2, %c17 : i64
      %x3 = arith.xori %x2, %t3 : i64
      %fr = arith.shrui %i, %c1 : i64
      %right = arith.andi %i, %c1 : i64
      %isr = arith.cmpi ne, %right, %c0 : i64
      %p100 = arith.constant 100 : i64
      %p44 = arith.constant 44 : i64
      %period = arith.select %isr, %c44, %p100 : i64
      %ph = arith.remui %fr, %period : i64
      %amp = arith.constant 600 : i64
      %v0 = arith.muli %ph, %amp : i64
      %half = arith.shrui %period, %c1 : i64
      %up = arith.cmpi ult, %ph, %half : i64
      %pa = arith.muli %period, %amp : i64
      %v1 = arith.subi %pa, %v0 : i64
      %tri = arith.select %up, %v0, %v1 : i64
      %nz0 = arith.shrui %x3, %c61 : i64
      %nz = arith.subi %nz0, %c4 : i64
      %v = arith.addi %tri, %nz : i64
      %c15000 = arith.constant 15000 : i64
      %vv = arith.subi %v, %c15000 : i64
      %p = llvm.getelementptr %pcm[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %v16 = arith.trunci %vv : i64 to i16
      llvm.store %v16, %p : i16, !llvm.ptr
      scf.yield %x3 : i64
    }
    %wcap = arith.addi %nb, %c44 : i64
    %wav = llvm.call @alloc(%wcap) : (i64) -> !llvm.ptr
    %rate = arith.constant 44100 : i64
    %wl = llvm.call @wav_encode_s16(%wav, %wcap, %c2, %rate, %c16, %pcm, %n) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %wid = llvm.call @obj_create(%st, %c0, %wav, %wl) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %cm = llvm.call @store_commit(%st, %c0) : (!llvm.ptr, i64) -> i64
    %ids = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %idout = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %cm1i = arith.constant -1 : i64
    llvm.store %cm1i, %idout : i64, !llvm.ptr
    llvm.store %wid, %ids : i64, !llvm.ptr
    %line = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %okw = arith.cmpi sge, %wid, %c0 : i64
    %a0 = func.call @t_expect(%c0, %okw, %c2) : (i64, i1, i64) -> i64
    // flac -l 8: exact.
    %lf = llvm.mlir.addressof @l_flac : !llvm.ptr
    %hf = llvm.mlir.addressof @h_flac : !llvm.ptr
    func.call @line(%line, %lf, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %fl = func.call @run(%line, %hf, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    %flp = arith.maxsi %fl, %c1 : i64
    %dec = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %d = llvm.call @flac_dec_new(%buf, %flp) : (!llvm.ptr, i64) -> !llvm.ptr
    %nod = llvm.icmp "eq" %d, %null : !llvm.ptr
    %got = scf.if %nod -> (i64) {
      scf.yield %c0 : i64
    } else {
      %k = llvm.call @flac_dec_read(%d, %dec, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %tmp = llvm.alloca %c4 x i16 : (i64) -> !llvm.ptr
      %end = llvm.call @flac_dec_read(%d, %tmp, %c1) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      llvm.call @flac_dec_free(%d) : (!llvm.ptr) -> ()
      %done = arith.cmpi eq, %end, %c0 : i64
      %v = arith.select %done, %k, %c0 : i64
      scf.yield %v : i64
    }
    %allf = arith.cmpi eq, %got, %frames : i64
    %same = func.call @t_memeq(%dec, %pcm, %nb) : (!llvm.ptr, !llvm.ptr, i64) -> i1
    %smaller = arith.cmpi slt, %fl, %wl : i64
    %k0 = arith.andi %allf, %same : i1
    %k1 = arith.andi %k0, %smaller : i1
    %a1 = func.call @t_expect(%a0, %k1, %c3) : (i64, i1, i64) -> i64
    // wav-ulaw from the FLAC object.
    %fid = llvm.load %idout : !llvm.ptr -> i64
    llvm.store %cm1i, %idout : i64, !llvm.ptr
    llvm.store %fid, %ids : i64, !llvm.ptr
    %lu = llvm.mlir.addressof @l_ulaw : !llvm.ptr
    %hu = llvm.mlir.addressof @h_ulaw : !llvm.ptr
    func.call @line(%line, %lu, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %ul = func.call @run(%line, %hu, %st, %buf, %cap, %idout) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
    func.call @drop_out(%st, %idout) : (!llvm.ptr, !llvm.ptr) -> ()
    %ulp = arith.maxsi %ul, %c1 : i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %wp = llvm.call @wav_parse(%buf, %ulp, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %fmt = llvm.load %info : !llvm.ptr -> i64
    %dlp = llvm.getelementptr %info[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %dl = llvm.load %dlp : !llvm.ptr -> i64
    %u0 = arith.cmpi eq, %wp, %c0 : i64
    %u1 = arith.cmpi eq, %fmt, %c7 : i64
    %u2 = arith.cmpi eq, %dl, %n : i64
    %u01 = arith.andi %u0, %u1 : i1
    %k2 = arith.andi %u01, %u2 : i1
    %a2 = func.call @t_expect(%a1, %k2, %c4) : (i64, i1, i64) -> i64
    // A PNG is no audio.
    %px = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %pid = func.call @source(%st, %c4, %px) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    llvm.store %pid, %ids : i64, !llvm.ptr
    %l0 = llvm.mlir.addressof @l_flac0 : !llvm.ptr
    func.call @line(%line, %l0, %ids, %c1) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    %b:2 = func.call @t_sh_capture(%line, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %a3 = func.call @t_expect_eq(%a2, %b#0, %c1, %c5) : (i64, i64, i64, i64) -> i64
    func.call @drop(%st, %wid) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %fid) : (!llvm.ptr, i64) -> ()
    func.call @drop(%st, %pid) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%px) : (!llvm.ptr) -> ()
    llvm.call @free(%pcm) : (!llvm.ptr) -> ()
    llvm.call @free(%wav) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%line) : (!llvm.ptr) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %a3 : i64
  }
}
