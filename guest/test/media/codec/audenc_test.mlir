// Audio encoders end to end (codec-audio case; tools/cases/codec-audio.sh,
// tools/audenc_check.py).
//
// The signals are tools/audenc_check.py's integer generator (SIGNALS /
// generate there; @gen here must stay in step): two-pole resonator tones
// y[n] = (c y[n-1] >> 14) - y[n-2] plus xorshift32 noise, clamped to 16
// bits:
//   0 sinenoise  stereo 44.1 kHz 16384 frames: 440 + 3150 Hz + noise; the
//                right channel 3/4 of the left + 660 Hz + noise
//   1 corr       stereo 44.1 kHz 12000 frames: right = left + small noise
//   2 silence    mono 44.1 kHz 5000 frames of zeros
//   3 square     mono 44.1 kHz 9000 frames, full-scale 441 Hz square
//   4 halfnoise  mono 44.1 kHz 8192 frames: silence, then full-scale noise
//   5 voice      mono 8 kHz 8000 frames: 300 + 1200 Hz + noise
//   6 music      stereo 22.05 kHz 10000 frames: 440 + 2500 Hz / 554 Hz
// test_audenc_host encodes sinenoise at FLAC levels 0, 5 and 8, corr at
// level 8, silence, square and halfnoise at level 5, voice as mu-law and
// A-law WAV and music as IMA ADPCM WAV.  In the guest every FLAC stream
// must decode (flac_dec_read) to exactly the source with MD5 status 1;
// sinenoise must compress below 0.7 at levels 5 and 8 with level 8 no
// larger than level 5 and level 5 smaller than level 0; the G.711 and ADPCM
// decodes (g711_ulaw / g711_alaw, adpcm_decode over the blocks) must keep
// the error energy below the signal energy / 1000 (30 dB) and / 316
// (25 dB).  Every stream is then printed as one console record
//   AUDENC:<fmt>:<name>:<frames>:<channels>:<rate>:<sha256 source>:
//          <sha256 guest decode>:<file hex>
// (fmt flac / mulaw / alaw / ima; FLAC names carry _l<level>) for the host
// checks of tools/audenc_check.py (`flac -t`, `flac -d`, ffmpeg decodes,
// reference-model bytes, SNR).  Returns 0 or the number of the first failed
// check.
module {
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @serial_out(!llvm.ptr, i64)
  llvm.func @sha256_digest(!llvm.ptr, !llvm.ptr, i64)
  llvm.func @flac_encode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @flac_dec_info(!llvm.ptr, !llvm.ptr)
  llvm.func @flac_dec_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_free(!llvm.ptr)
  llvm.func @wav_encode_g711(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_encode_ima(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @wav_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @g711_ulaw(i64) -> i64
  llvm.func @g711_alaw(i64) -> i64
  llvm.func @adpcm_decode(!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  llvm.mlir.global internal constant @sig_frames(dense<[16384, 12000, 5000, 9000, 8192, 8000, 10000]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @sig_ch(dense<[2, 2, 1, 1, 1, 1, 2]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @sig_rate(dense<[44100, 44100, 44100, 44100, 44100, 8000, 22050]> : tensor<7xi64>) : !llvm.array<7 x i64>
  llvm.mlir.global internal constant @N_SINENOISE_L0("sinenoise_l0\00")
  llvm.mlir.global internal constant @N_SINENOISE_L5("sinenoise_l5\00")
  llvm.mlir.global internal constant @N_SINENOISE_L8("sinenoise_l8\00")
  llvm.mlir.global internal constant @N_CORR_L8("corr_l8\00")
  llvm.mlir.global internal constant @N_SILENCE_L5("silence_l5\00")
  llvm.mlir.global internal constant @N_SQUARE_L5("square_l5\00")
  llvm.mlir.global internal constant @N_HALFNOISE_L5("halfnoise_l5\00")
  llvm.mlir.global internal constant @N_VOICE("voice\00")
  llvm.mlir.global internal constant @N_MUSIC("music\00")
  llvm.mlir.global internal constant @F_FLAC("flac\00")
  llvm.mlir.global internal constant @F_MULAW("mulaw\00")
  llvm.mlir.global internal constant @F_ALAW("alaw\00")
  llvm.mlir.global internal constant @F_IMA("ima\00")
  llvm.mlir.global internal constant @M_TAG("AUDENC:\00")

  func.func private @tab(%name: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %name[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %v = llvm.load %p : !llvm.ptr -> i64
    return %v : i64
  }

  func.func private @sig_param(%id: i64) -> (i64, i64, i64) {
    %f = llvm.mlir.addressof @sig_frames : !llvm.ptr
    %c = llvm.mlir.addressof @sig_ch : !llvm.ptr
    %r = llvm.mlir.addressof @sig_rate : !llvm.ptr
    %fv = func.call @tab(%f, %id) : (!llvm.ptr, i64) -> i64
    %cv = func.call @tab(%c, %id) : (!llvm.ptr, i64) -> i64
    %rv = func.call @tab(%r, %id) : (!llvm.ptr, i64) -> i64
    return %fv, %cv, %rv : i64, i64, i64
  }

  //===-- signal generator (tools/audenc_check.py generate) -----------------===//

  // Resonator step: (output, next y1, next y2).
  func.func private @tone(%c: i64, %y1: i64, %y2: i64) -> (i64, i64, i64) {
    %c14 = arith.constant 14 : i64
    %p = arith.muli %c, %y1 : i64
    %s = arith.shrsi %p, %c14 : i64
    %y = arith.subi %s, %y2 : i64
    return %y1, %y, %y1 : i64, i64, i64
  }

  func.func private @xs(%x: i32) -> i32 {
    %c13 = arith.constant 13 : i32
    %c17 = arith.constant 17 : i32
    %c5 = arith.constant 5 : i32
    %a = arith.shli %x, %c13 : i32
    %x1 = arith.xori %x, %a : i32
    %b = arith.shrui %x1, %c17 : i32
    %x2 = arith.xori %x1, %b : i32
    %c = arith.shli %x2, %c5 : i32
    %x3 = arith.xori %x2, %c : i32
    return %x3 : i32
  }

  // (x >> sh) - off for the xorshift word x read as unsigned.
  func.func private @noise(%x: i32, %sh: i64, %off: i64) -> i64 {
    %u = arith.extui %x : i32 to i64
    %s = arith.shrui %u, %sh : i64
    %v = arith.subi %s, %off : i64
    return %v : i64
  }

  func.func private @st16(%out: !llvm.ptr, %i: i64, %v: i64) {
    %lo = arith.constant -32768 : i64
    %hi = arith.constant 32767 : i64
    %a = arith.maxsi %v, %lo : i64
    %b = arith.minsi %a, %hi : i64
    %t = arith.trunci %b : i64 to i16
    %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    llvm.store %t, %p : i16, !llvm.ptr
    return
  }

  // Signal id into out (frames x channels s16).
  func.func private @gen(%id: i64, %out: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c23 = arith.constant 23 : i64
    %c24 = arith.constant 24 : i64
    %c28 = arith.constant 28 : i64
    %c50 = arith.constant 50 : i64
    %c128 = arith.constant 128 : i64
    %c256 = arith.constant 256 : i64
    %c32768 = arith.constant 32768 : i64
    %c32767 = arith.constant 32767 : i64
    %m32768 = arith.constant -32768 : i64
    %seed = arith.constant -1831433054 : i32
    %p:3 = func.call @sig_param(%id) : (i64) -> (i64, i64, i64)
    %is0 = arith.cmpi eq, %id, %c0 : i64
    %is1 = arith.cmpi eq, %id, %c1 : i64
    %pair = arith.ori %is0, %is1 : i1
    %is2 = arith.cmpi eq, %id, %c2 : i64
    %is3 = arith.cmpi eq, %id, %c3 : i64
    %is4 = arith.cmpi eq, %id, %c4 : i64
    %is5 = arith.cmpi eq, %id, %c5 : i64
    %is6 = arith.cmpi eq, %id, %c6 : i64
    cf.cond_br %pair, ^pair, ^next2
  ^pair:
    %ac = arith.constant 32704 : i64
    %as = arith.constant 752 : i64
    %bc = arith.constant 29523 : i64
    %bs = arith.constant 1302 : i64
    %cc = arith.constant 32623 : i64
    %cs = arith.constant 376 : i64
    %r0:7 = scf.for %i = %c0 to %p#0 step %c1 iter_args(%a1 = %as, %a2 = %c0, %b1 = %bs, %b2 = %c0, %d1 = %cs, %d2 = %c0, %x = %seed) -> (i64, i64, i64, i64, i64, i64, i32) : i64 {
      %ta:3 = func.call @tone(%ac, %a1, %a2) : (i64, i64, i64) -> (i64, i64, i64)
      %tb:3 = func.call @tone(%bc, %b1, %b2) : (i64, i64, i64) -> (i64, i64, i64)
      %x1 = func.call @xs(%x) : (i32) -> i32
      %nl = func.call @noise(%x1, %c23, %c256) : (i32, i64, i64) -> i64
      %ab = arith.addi %ta#0, %tb#0 : i64
      %left = arith.addi %ab, %nl : i64
      %x2 = func.call @xs(%x1) : (i32) -> i32
      %o = arith.muli %i, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      func.call @st16(%out, %o, %left) : (!llvm.ptr, i64, i64) -> ()
      %res:3 = scf.if %is0 -> (i64, i64, i64) {
        %td:3 = func.call @tone(%cc, %d1, %d2) : (i64, i64, i64) -> (i64, i64, i64)
        %l3 = arith.muli %left, %c3 : i64
        %l34 = arith.shrsi %l3, %c2 : i64
        %nr = func.call @noise(%x2, %c24, %c128) : (i32, i64, i64) -> i64
        %r1 = arith.addi %l34, %td#0 : i64
        %right = arith.addi %r1, %nr : i64
        scf.yield %right, %td#1, %td#2 : i64, i64, i64
      } else {
        %nr = func.call @noise(%x2, %c28, %c8) : (i32, i64, i64) -> i64
        %right = arith.addi %left, %nr : i64
        scf.yield %right, %d1, %d2 : i64, i64, i64
      }
      func.call @st16(%out, %o1, %res#0) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %ta#1, %ta#2, %tb#1, %tb#2, %res#1, %res#2, %x2 : i64, i64, i64, i64, i64, i64, i32
    }
    return
  ^next2:
    cf.cond_br %is2, ^silence, ^next3
  ^silence:
    scf.for %i = %c0 to %p#0 step %c1 : i64 {
      func.call @st16(%out, %i, %c0) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  ^next3:
    cf.cond_br %is3, ^square, ^next4
  ^square:
    scf.for %i = %c0 to %p#0 step %c1 : i64 {
      %q = arith.divui %i, %c50 : i64
      %odd0 = arith.andi %q, %c1 : i64
      %odd = arith.cmpi ne, %odd0, %c0 : i64
      %v = arith.select %odd, %c32767, %m32768 : i64
      func.call @st16(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  ^next4:
    cf.cond_br %is4, ^halfnoise, ^next5
  ^halfnoise:
    %half = arith.divui %p#0, %c2 : i64
    %hx = scf.for %i = %c0 to %p#0 step %c1 iter_args(%x = %seed) -> (i32) : i64 {
      %quiet = arith.cmpi ult, %i, %half : i64
      %r:2 = scf.if %quiet -> (i64, i32) {
        scf.yield %c0, %x : i64, i32
      } else {
        %x1 = func.call @xs(%x) : (i32) -> i32
        %v = func.call @noise(%x1, %c16, %c32768) : (i32, i64, i64) -> i64
        scf.yield %v, %x1 : i64, i32
      }
      func.call @st16(%out, %i, %r#0) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %r#1 : i32
    }
    return
  ^next5:
    cf.cond_br %is5, ^voice, ^music
  ^voice:
    %vac = arith.constant 31863 : i64
    %vas = arith.constant 1868 : i64
    %vbc = arith.constant 19261 : i64
    %vbs = arith.constant 2427 : i64
    %r5:5 = scf.for %i = %c0 to %p#0 step %c1 iter_args(%a1 = %vas, %a2 = %c0, %b1 = %vbs, %b2 = %c0, %x = %seed) -> (i64, i64, i64, i64, i32) : i64 {
      %ta:3 = func.call @tone(%vac, %a1, %a2) : (i64, i64, i64) -> (i64, i64, i64)
      %tb:3 = func.call @tone(%vbc, %b1, %b2) : (i64, i64, i64) -> (i64, i64, i64)
      %x1 = func.call @xs(%x) : (i32) -> i32
      %nz = func.call @noise(%x1, %c23, %c256) : (i32, i64, i64) -> i64
      %ab = arith.addi %ta#0, %tb#0 : i64
      %v = arith.addi %ab, %nz : i64
      func.call @st16(%out, %i, %v) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %ta#1, %ta#2, %tb#1, %tb#2, %x1 : i64, i64, i64, i64, i32
    }
    return
  ^music:
    %mac = arith.constant 32511 : i64
    %mas = arith.constant 1251 : i64
    %mbc = arith.constant 24799 : i64
    %mbs = arith.constant 1634 : i64
    %mcc = arith.constant 32361 : i64
    %mcs = arith.constant 1415 : i64
    %r6:7 = scf.for %i = %c0 to %p#0 step %c1 iter_args(%a1 = %mas, %a2 = %c0, %b1 = %mbs, %b2 = %c0, %d1 = %mcs, %d2 = %c0, %x = %seed) -> (i64, i64, i64, i64, i64, i64, i32) : i64 {
      %ta:3 = func.call @tone(%mac, %a1, %a2) : (i64, i64, i64) -> (i64, i64, i64)
      %tb:3 = func.call @tone(%mbc, %b1, %b2) : (i64, i64, i64) -> (i64, i64, i64)
      %td:3 = func.call @tone(%mcc, %d1, %d2) : (i64, i64, i64) -> (i64, i64, i64)
      %x1 = func.call @xs(%x) : (i32) -> i32
      %nl = func.call @noise(%x1, %c24, %c128) : (i32, i64, i64) -> i64
      %x2 = func.call @xs(%x1) : (i32) -> i32
      %nr = func.call @noise(%x2, %c24, %c128) : (i32, i64, i64) -> i64
      %ab = arith.addi %ta#0, %tb#0 : i64
      %left = arith.addi %ab, %nl : i64
      %right = arith.addi %td#0, %nr : i64
      %o = arith.muli %i, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      func.call @st16(%out, %o, %left) : (!llvm.ptr, i64, i64) -> ()
      func.call @st16(%out, %o1, %right) : (!llvm.ptr, i64, i64) -> ()
      scf.yield %ta#1, %ta#2, %tb#1, %tb#2, %td#1, %td#2, %x2 : i64, i64, i64, i64, i64, i64, i32
    }
    return
  }

  //===-- console record ----------------------------------------------------===//

  func.func private @hexdigit(%v: i64) -> i8 {
    %c10 = arith.constant 10 : i64
    %c48 = arith.constant 48 : i64
    %c87 = arith.constant 87 : i64
    %lt = arith.cmpi slt, %v, %c10 : i64
    %a = arith.addi %v, %c48 : i64
    %b = arith.addi %v, %c87 : i64
    %r = arith.select %lt, %a, %b : i64
    %t = arith.trunci %r : i64 to i8
    return %t : i8
  }

  // p[0, n) as 2n hex digits at out; returns out + 2n.
  func.func private @put_hex(%out: !llvm.ptr, %p: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %bp = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %hi = arith.shrui %b, %c4 : i64
      %lo = arith.andi %b, %c15 : i64
      %dh = func.call @hexdigit(%hi) : (i64) -> i8
      %dl = func.call @hexdigit(%lo) : (i64) -> i8
      %o = arith.muli %i, %c2 : i64
      %ph = llvm.getelementptr %out[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %dh, %ph : i8, !llvm.ptr
      %pl = llvm.getelementptr %ph[1] : (!llvm.ptr) -> !llvm.ptr, i8
      llvm.store %dl, %pl : i8, !llvm.ptr
    }
    %len = arith.muli %n, %c2 : i64
    %e = llvm.getelementptr %out[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    return %e : !llvm.ptr
  }

  // NUL-terminated s, then ':'; returns the end.
  func.func private @put_field(%out: !llvm.ptr, %s: !llvm.ptr) -> !llvm.ptr {
    %colon = arith.constant 58 : i8
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %r = llvm.call @memcpy(%out, %s, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %colon, %e : i8, !llvm.ptr
    %e1 = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
    return %e1 : !llvm.ptr
  }

  // v in decimal, then ':'; returns the end.
  func.func private @put_dec(%out: !llvm.ptr, %v: i64) -> !llvm.ptr {
    %colon = arith.constant 58 : i8
    %c24 = arith.constant 24 : i64
    %c10 = arith.constant 10 : i64
    %n = llvm.call @fmt_u64(%out, %c24, %v, %c10) : (!llvm.ptr, i64, i64, i64) -> i64
    %e = llvm.getelementptr %out[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %colon, %e : i8, !llvm.ptr
    %e1 = llvm.getelementptr %e[1] : (!llvm.ptr) -> !llvm.ptr, i8
    return %e1 : !llvm.ptr
  }

  // One AUDENC record, assembled and written with a single serial_out so
  // it stays one console record (io/serial.mlir).
  func.func private @print_record(%fmt: !llvm.ptr, %name: !llvm.ptr, %id: i64, %src: !llvm.ptr, %dec: !llvm.ptr, %blob: !llvm.ptr, %blen: i64) {
    %c2 = arith.constant 2 : i64
    %c32 = arith.constant 32 : i64
    %c64 = arith.constant 64 : i64
    %c256 = arith.constant 256 : i64
    %colon = arith.constant 58 : i8
    %nl = arith.constant 10 : i8
    %p:3 = func.call @sig_param(%id) : (i64) -> (i64, i64, i64)
    %samples = arith.muli %p#0, %p#1 : i64
    %bytes = arith.muli %samples, %c2 : i64
    %ds = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %dd = llvm.getelementptr %ds[32] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.call @sha256_digest(%ds, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @sha256_digest(%dd, %dec, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    %hex = arith.muli %blen, %c2 : i64
    %cap = arith.addi %hex, %c256 : i64
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %tag = llvm.mlir.addressof @M_TAG : !llvm.ptr
    %n = llvm.call @strlen(%tag) : (!llvm.ptr) -> i64
    %r = llvm.call @memcpy(%buf, %tag, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %q0 = llvm.getelementptr %buf[%n] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %q1 = func.call @put_field(%q0, %fmt) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %q2 = func.call @put_field(%q1, %name) : (!llvm.ptr, !llvm.ptr) -> !llvm.ptr
    %q3 = func.call @put_dec(%q2, %p#0) : (!llvm.ptr, i64) -> !llvm.ptr
    %q4 = func.call @put_dec(%q3, %p#1) : (!llvm.ptr, i64) -> !llvm.ptr
    %q5 = func.call @put_dec(%q4, %p#2) : (!llvm.ptr, i64) -> !llvm.ptr
    %q6 = func.call @put_hex(%q5, %ds, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %colon, %q6 : i8, !llvm.ptr
    %q7 = llvm.getelementptr %q6[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %q8 = func.call @put_hex(%q7, %dd, %c32) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %colon, %q8 : i8, !llvm.ptr
    %q9 = llvm.getelementptr %q8[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %q10 = func.call @put_hex(%q9, %blob, %blen) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    llvm.store %nl, %q10 : i8, !llvm.ptr
    %q11 = llvm.getelementptr %q10[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %b0 = llvm.ptrtoint %buf : !llvm.ptr to i64
    %b1 = llvm.ptrtoint %q11 : !llvm.ptr to i64
    %len = arith.subi %b1, %b0 : i64
    llvm.call @serial_out(%buf, %len) : (!llvm.ptr, i64) -> ()
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return
  }

  //===-- encode, decode, check, print -------------------------------------===//

  // FLAC round trip of signal id at level; prints the record and returns
  // (failed check or 0, stream bytes).
  func.func private @flac_case(%id: i64, %level: i64, %name: !llvm.ptr, %code: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c4096 = arith.constant 4096 : i64
    %p:3 = func.call @sig_param(%id) : (i64) -> (i64, i64, i64)
    %samples = arith.muli %p#0, %p#1 : i64
    %bytes = arith.muli %samples, %c2 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    func.call @gen(%id, %src) : (i64, !llvm.ptr) -> ()
    %cap0 = arith.muli %bytes, %c2 : i64
    %cap = arith.addi %cap0, %c4096 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %n = llvm.call @flac_encode(%src, %p#0, %p#1, %p#2, %level, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    %a1 = func.call @t_expect(%c0, %ok, %code) : (i64, i1, i64) -> i64
    %r = scf.if %ok -> (i64) {
      %d = llvm.call @flac_dec_new(%out, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %got = llvm.call @flac_dec_read(%d, %dec, %p#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %end = llvm.call @flac_dec_read(%d, %dec, %p#0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      llvm.call @flac_dec_info(%d, %info) : (!llvm.ptr, !llvm.ptr) -> ()
      %mp = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %md5 = llvm.load %mp : !llvm.ptr -> i64
      llvm.call @flac_dec_free(%d) : (!llvm.ptr) -> ()
      %k1 = arith.addi %code, %c1 : i64
      %a2 = func.call @t_expect_eq(%a1, %got, %p#0, %k1) : (i64, i64, i64, i64) -> i64
      %k2 = arith.addi %code, %c2 : i64
      %a3 = func.call @t_expect_eq(%a2, %end, %c0, %k2) : (i64, i64, i64, i64) -> i64
      %k3 = arith.addi %code, %c3 : i64
      %a4 = func.call @t_expect_eq(%a3, %md5, %c1, %k3) : (i64, i64, i64, i64) -> i64
      %same = func.call @t_memeq(%src, %dec, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %k4 = arith.addi %code, %c4 : i64
      %a5 = func.call @t_expect(%a4, %same, %k4) : (i64, i1, i64) -> i64
      %ff = llvm.mlir.addressof @F_FLAC : !llvm.ptr
      func.call @print_record(%ff, %name, %id, %src, %dec, %out, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
      scf.yield %a5 : i64
    } else {
      scf.yield %a1 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %r, %n : i64, i64
  }

  // sum src^2 > ratio * sum (src - dec)^2 over n samples.
  func.func private @snr_above(%src: !llvm.ptr, %dec: !llvm.ptr, %n: i64, %ratio: i64) -> i1 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %e:2 = scf.for %i = %c0 to %n step %c1 iter_args(%sig = %c0, %err = %c0) -> (i64, i64) : i64 {
      %sp = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %dp = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %s16 = llvm.load %sp : !llvm.ptr -> i16
      %d16 = llvm.load %dp : !llvm.ptr -> i16
      %s = arith.extsi %s16 : i16 to i64
      %d = arith.extsi %d16 : i16 to i64
      %df = arith.subi %s, %d : i64
      %s2 = arith.muli %s, %s : i64
      %d2 = arith.muli %df, %df : i64
      %ns = arith.addi %sig, %s2 : i64
      %ne = arith.addi %err, %d2 : i64
      scf.yield %ns, %ne : i64, i64
    }
    %lim = arith.muli %e#1, %ratio : i64
    %r = arith.cmpi sgt, %e#0, %lim : i64
    return %r : i1
  }

  // G.711 WAV of voice (law 0 mu-law, 1 A-law): decode, check, print.
  func.func private @g711_case(%law: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c85 = arith.constant 85 : i64
    %c255 = arith.constant 255 : i64
    %c1000 = arith.constant 1000 : i64
    %c4096 = arith.constant 4096 : i64
    %p:3 = func.call @sig_param(%c5) : (i64) -> (i64, i64, i64)
    %samples = arith.muli %p#0, %p#1 : i64
    %bytes = arith.muli %samples, %c2 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    func.call @gen(%c5, %src) : (i64, !llvm.ptr) -> ()
    %cap = arith.addi %samples, %c4096 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %n = llvm.call @wav_encode_g711(%src, %p#0, %p#1, %p#2, %law, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.call @wav_parse(%out, %n, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %pr, %c0, %code) : (i64, i64, i64, i64) -> i64
    %op = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %op : !llvm.ptr -> i64
    %isa = arith.cmpi ne, %law, %c0 : i64
    %flip = arith.select %isa, %c85, %c255 : i64
    scf.for %i = %c0 to %samples step %c1 : i64 {
      %bi = arith.addi %off, %i : i64
      %bp = llvm.getelementptr %out[%bi] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %bp : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %cw = arith.xori %b, %flip : i64
      %v = scf.if %isa -> (i64) {
        %a = llvm.call @g711_alaw(%cw) : (i64) -> i64
        scf.yield %a : i64
      } else {
        %u = llvm.call @g711_ulaw(%cw) : (i64) -> i64
        scf.yield %u : i64
      }
      %t = arith.trunci %v : i64 to i16
      %dp = llvm.getelementptr %dec[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %t, %dp : i16, !llvm.ptr
    }
    %q = func.call @snr_above(%src, %dec, %samples, %c1000) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k1 = arith.addi %code, %c1 : i64
    %a2 = func.call @t_expect(%a1, %q, %k1) : (i64, i1, i64) -> i64
    %fa = llvm.mlir.addressof @F_ALAW : !llvm.ptr
    %fm = llvm.mlir.addressof @F_MULAW : !llvm.ptr
    %fmt = arith.select %isa, %fa, %fm : !llvm.ptr
    %nv = llvm.mlir.addressof @N_VOICE : !llvm.ptr
    func.call @print_record(%fmt, %nv, %c5, %src, %dec, %out, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %a2 : i64
  }

  // IMA ADPCM WAV of music: decode every block, check, print.
  func.func private @ima_case(%code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c316 = arith.constant 316 : i64
    %c4096 = arith.constant 4096 : i64
    %p:3 = func.call @sig_param(%c6) : (i64) -> (i64, i64, i64)
    %ch = arith.addi %p#1, %c0 : i64
    %samples = arith.muli %p#0, %ch : i64
    %bytes = arith.muli %samples, %c2 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    func.call @gen(%c6, %src) : (i64, !llvm.ptr) -> ()
    %cap = arith.addi %bytes, %c4096 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %n = llvm.call @wav_encode_ima(%src, %p#0, %ch, %p#2, %c0, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %info = llvm.alloca %c9 x i64 : (i64) -> !llvm.ptr
    %pr = llvm.call @wav_parse(%out, %n, %info) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %a1 = func.call @t_expect_eq(%c0, %pr, %c0, %code) : (i64, i64, i64, i64) -> i64
    %op = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
    %off = llvm.load %op : !llvm.ptr -> i64
    %lp = llvm.getelementptr %info[7] : (!llvm.ptr) -> !llvm.ptr, i64
    %dlen = llvm.load %lp : !llvm.ptr -> i64
    %ap = llvm.getelementptr %info[8] : (!llvm.ptr) -> !llvm.ptr, i64
    %align = llvm.load %ap : !llvm.ptr -> i64
    %hdrs = arith.muli %ch, %c4 : i64
    %body = arith.subi %align, %hdrs : i64
    %perch = arith.divui %body, %ch : i64
    %twice = arith.muli %perch, %c2 : i64
    %spb = arith.addi %twice, %c1 : i64
    %groups = arith.divui %twice, %c8 : i64
    %nblk = arith.divui %dlen, %align : i64
    %tf = arith.muli %nblk, %spb : i64
    %ts = arith.muli %tf, %ch : i64
    %tb = arith.muli %ts, %c2 : i64
    %dec = llvm.call @alloc(%tb) : (i64) -> !llvm.ptr
    %st = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    %st1 = llvm.getelementptr %st[1] : (!llvm.ptr) -> !llvm.ptr, i64
    scf.for %b = %c0 to %nblk step %c1 : i64 {
      %bo0 = arith.muli %b, %align : i64
      %bo = arith.addi %off, %bo0 : i64
      %fo = arith.muli %b, %spb : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %ho0 = arith.muli %c, %c4 : i64
        %ho = arith.addi %bo, %ho0 : i64
        %hp = llvm.getelementptr %out[%ho] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %p16 = llvm.load %hp {alignment = 1 : i64} : !llvm.ptr -> i16
        %pred = arith.extsi %p16 : i16 to i64
        %ip = llvm.getelementptr %hp[2] : (!llvm.ptr) -> !llvm.ptr, i8
        %i8 = llvm.load %ip : !llvm.ptr -> i8
        %idx = arith.extui %i8 : i8 to i64
        llvm.store %pred, %st : i64, !llvm.ptr
        llvm.store %idx, %st1 : i64, !llvm.ptr
        %f0 = arith.muli %fo, %ch : i64
        %s0 = arith.addi %f0, %c : i64
        %s0p = llvm.getelementptr %dec[%s0] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %p16, %s0p : i16, !llvm.ptr
        scf.for %g = %c0 to %groups step %c1 : i64 {
          %g4 = arith.muli %g, %hdrs : i64
          %go0 = arith.addi %bo, %hdrs : i64
          %go1 = arith.addi %go0, %g4 : i64
          %go = arith.addi %go1, %ho0 : i64
          %gp = llvm.getelementptr %out[%go] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %g8 = arith.muli %g, %c8 : i64
          %fr0 = arith.addi %fo, %c1 : i64
          %fr = arith.addi %fr0, %g8 : i64
          %so0 = arith.muli %fr, %ch : i64
          %so = arith.addi %so0, %c : i64
          %dst = llvm.getelementptr %dec[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i16
          %k = llvm.call @adpcm_decode(%gp, %c4, %dst, %ch, %st) : (!llvm.ptr, i64, !llvm.ptr, i64, !llvm.ptr) -> i64
        }
      }
    }
    %enough = arith.cmpi uge, %tf, %p#0 : i64
    %k1 = arith.addi %code, %c1 : i64
    %a2 = func.call @t_expect(%a1, %enough, %k1) : (i64, i1, i64) -> i64
    %q = func.call @snr_above(%src, %dec, %samples, %c316) : (!llvm.ptr, !llvm.ptr, i64, i64) -> i1
    %k2 = arith.addi %code, %c2 : i64
    %a3 = func.call @t_expect(%a2, %q, %k2) : (i64, i1, i64) -> i64
    %fi = llvm.mlir.addressof @F_IMA : !llvm.ptr
    %nm = llvm.mlir.addressof @N_MUSIC : !llvm.ptr
    func.call @print_record(%fi, %nm, %c6, %src, %dec, %out, %n) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    return %a3 : i64
  }

  func.func private @first(%a: i64, %b: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %e = arith.cmpi ne, %a, %c0 : i64
    %r = arith.select %e, %a, %b : i64
    return %r : i64
  }

  func.func @test_audenc_host() -> i64 attributes {test.cases = "codec-audio", test.timeout_ms = 600000 : i64} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %n0 = llvm.mlir.addressof @N_SINENOISE_L0 : !llvm.ptr
    %n5 = llvm.mlir.addressof @N_SINENOISE_L5 : !llvm.ptr
    %n8 = llvm.mlir.addressof @N_SINENOISE_L8 : !llvm.ptr
    %ncr = llvm.mlir.addressof @N_CORR_L8 : !llvm.ptr
    %nsi = llvm.mlir.addressof @N_SILENCE_L5 : !llvm.ptr
    %nsq = llvm.mlir.addressof @N_SQUARE_L5 : !llvm.ptr
    %nhn = llvm.mlir.addressof @N_HALFNOISE_L5 : !llvm.ptr
    %k10 = arith.constant 10 : i64
    %k20 = arith.constant 20 : i64
    %k30 = arith.constant 30 : i64
    %k40 = arith.constant 40 : i64
    %k50 = arith.constant 50 : i64
    %k60 = arith.constant 60 : i64
    %k70 = arith.constant 70 : i64
    %k80 = arith.constant 80 : i64
    %k90 = arith.constant 90 : i64
    %k100 = arith.constant 100 : i64
    %s0:2 = func.call @flac_case(%c0, %c0, %n0, %k10) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %s5:2 = func.call @flac_case(%c0, %c5, %n5, %k20) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %s8:2 = func.call @flac_case(%c0, %c8, %n8, %k30) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %cr:2 = func.call @flac_case(%c1, %c8, %ncr, %k40) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %si:2 = func.call @flac_case(%c2, %c5, %nsi, %k50) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %sq:2 = func.call @flac_case(%c3, %c5, %nsq, %k60) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %hn:2 = func.call @flac_case(%c4, %c5, %nhn, %k70) : (i64, i64, !llvm.ptr, i64) -> (i64, i64)
    %mu = func.call @g711_case(%c0, %k80) : (i64, i64) -> i64
    %al = func.call @g711_case(%c1, %k90) : (i64, i64) -> i64
    %im = func.call @ima_case(%k100) : (i64) -> i64
    // Compression: sinenoise (16384 stereo frames = 65536 bytes) below 0.7
    // at levels 5 and 8, level 8 <= level 5 < level 0.
    %srcb = arith.constant 65536 : i64
    %lim = arith.muli %srcb, %c7 : i64
    %t5 = arith.muli %s5#1, %c10 : i64
    %t8 = arith.muli %s8#1, %c10 : i64
    %ok5 = arith.cmpi slt, %t5, %lim : i64
    %ok8 = arith.cmpi slt, %t8, %lim : i64
    %o85 = arith.cmpi sle, %s8#1, %s5#1 : i64
    %o50 = arith.cmpi slt, %s5#1, %s0#1 : i64
    %r1 = func.call @t_expect(%c0, %ok5, %c1) : (i64, i1, i64) -> i64
    %r2 = func.call @t_expect(%r1, %ok8, %c2) : (i64, i1, i64) -> i64
    %r3 = func.call @t_expect(%r2, %o85, %c3) : (i64, i1, i64) -> i64
    %r4 = func.call @t_expect(%r3, %o50, %c4) : (i64, i1, i64) -> i64
    %f9 = func.call @first(%al, %im) : (i64, i64) -> i64
    %f8 = func.call @first(%mu, %f9) : (i64, i64) -> i64
    %f7 = func.call @first(%hn#0, %f8) : (i64, i64) -> i64
    %f6 = func.call @first(%sq#0, %f7) : (i64, i64) -> i64
    %f5 = func.call @first(%si#0, %f6) : (i64, i64) -> i64
    %f4 = func.call @first(%cr#0, %f5) : (i64, i64) -> i64
    %f3 = func.call @first(%s8#0, %f4) : (i64, i64) -> i64
    %f2 = func.call @first(%s5#0, %f3) : (i64, i64) -> i64
    %f1 = func.call @first(%s0#0, %f2) : (i64, i64) -> i64
    %res = func.call @first(%f1, %r4) : (i64, i64) -> i64
    return %res : i64
  }
}
