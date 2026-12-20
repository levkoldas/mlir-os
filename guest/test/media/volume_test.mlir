// Master volume (media/volume.mlir).
//
// test_volume_law: the cubic law in Q30: 100 is exactly 2^30, 0 is 0, 50
// is 2^27 (1/8), 10 is round(2^30 / 1000), and the gain grows strictly
// with the volume.
// test_volume_unity_exact: at unity with no ramp every format snd accepts
// (1..20) is copied bit for bit (2048 pseudo-random bytes per format).
// test_volume_ramp: S16 stereo at a constant 10000 (left) and -10000
// (right), unity, then a target of volume 50 with a ramp of 480 frames:
// both channels of a frame get the same gain, the magnitude never grows
// and moves by at most 20 per frame (no step), frame 479 lands exactly on
// round(10000 / 8) = 1250 and so does every later frame, also in a second
// write; going back to unity ramps up the same way and ends in a bit-exact
// copy again.
// test_volume_formats: one sample per format at gain 1/8: U8 0x80 + 100
// -> 0x80 + 13 (12.5 rounds away from zero), S24 in 4 bytes -8000000 ->
// -1000000 sign-extended, U16 0 (full negative) -> 0x8000 - 4096, FLOAT
// 0.5 -> 0.0625 exactly, S24_3 (3 bytes) 0x7FFFFF -> 0x100000 (1048575.875
// rounds up).
// test_volume_g711: mu-law and A-law decode then encode back to the same
// code for all 256 codes (mu-law's negative zero 0x7F encodes as +0,
// 0xFF); at gain 1/8 mu-law 0x80 (+32124) becomes the code of 4016.
// test_volume_master: audio_set_volume / audio_set_mute post EV_VOLUME on
// a change only, keep volume and mute apart, move au_gain_target (0 when
// muted), and refuse 101; the master is left at 100, unmuted.
module {
  llvm.func @au_gain_law(i64) -> i64
  llvm.func @au_gain_target() -> i64
  llvm.func @au_gain_apply(!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64)
  llvm.func @au_ulaw_dec(i64) -> i64
  llvm.func @au_ulaw_enc(i64) -> i64
  llvm.func @au_alaw_dec(i64) -> i64
  llvm.func @au_alaw_enc(i64) -> i64
  llvm.func @audio_volume() -> i64
  llvm.func @audio_muted() -> i1
  llvm.func @audio_set_volume(i64) -> i64
  llvm.func @audio_set_mute(i1)
  llvm.func @evbus_subscribe() -> !llvm.ptr
  llvm.func @evbus_next(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @evbus_unsubscribe(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @t_fill_bytes(!llvm.ptr, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64

  // A ramp state at gain `cur` (no ramp running) with ramp length r.
  func.func private @state(%g: !llvm.ptr, %cur: i64, %r: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %cur, %g, @au_gain::@cur : i64, !llvm.ptr
    layout.store %cur, %g, @au_gain::@target : i64, !llvm.ptr
    layout.store %c0, %g, @au_gain::@step : i64, !llvm.ptr
    layout.store %c0, %g, @au_gain::@left : i64, !llvm.ptr
    layout.store %r, %g, @au_gain::@ramp : i64, !llvm.ptr
    return
  }

  func.func @test_volume_law() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c10 = arith.constant 10 : i64
    %c50 = arith.constant 50 : i64
    %c101 = arith.constant 101 : i64
    %c100 = arith.constant 100 : i64
    %unity = layout.constant @AU_UNITY
    %eighth = arith.constant 134217728 : i64
    %tenth3 = arith.constant 1073742 : i64
    %g100 = llvm.call @au_gain_law(%c100) : (i64) -> i64
    %g0 = llvm.call @au_gain_law(%c0) : (i64) -> i64
    %g50 = llvm.call @au_gain_law(%c50) : (i64) -> i64
    %g10 = llvm.call @au_gain_law(%c10) : (i64) -> i64
    %e1 = arith.cmpi eq, %g100, %unity : i64
    %e2 = arith.cmpi eq, %g0, %c0 : i64
    %e3 = arith.cmpi eq, %g50, %eighth : i64
    %e4 = arith.cmpi eq, %g10, %tenth3 : i64
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    %a2 = func.call @t_expect(%a1, %e2, %c2) : (i64, i1, i64) -> i64
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    %a4 = func.call @t_expect(%a3, %e4, %c4) : (i64, i1, i64) -> i64
    %up = scf.for %v = %c1 to %c101 step %c1 iter_args(%ok = %a4) -> (i64) : i64 {
      %vm = arith.subi %v, %c1 : i64
      %ga = llvm.call @au_gain_law(%vm) : (i64) -> i64
      %gb = llvm.call @au_gain_law(%v) : (i64) -> i64
      %lt = arith.cmpi slt, %ga, %gb : i64
      %x = func.call @t_expect(%ok, %lt, %c5) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    return %up : i64
  }

  func.func @test_volume_unity_exact() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c21 = arith.constant 21 : i64
    %n = arith.constant 2048 : i64
    %ramp = arith.constant 480 : i64
    %unity = layout.constant @AU_UNITY
    %gsz = layout.size @au_gain
    %g = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %src = llvm.alloca %n x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dst = llvm.alloca %n x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %r = scf.for %fmt = %c1 to %c21 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %seed = arith.addi %fmt, %c1 : i64
      func.call @t_fill_bytes(%src, %n, %seed) : (!llvm.ptr, i64, i64) -> ()
      func.call @t_fill_bytes(%dst, %n, %c21) : (!llvm.ptr, i64, i64) -> ()
      func.call @state(%g, %unity, %ramp) : (!llvm.ptr, i64, i64) -> ()
      // One channel, as many whole samples as fit 2048 bytes.
      %fi = arith.index_cast %fmt : i64 to index
      %sb = scf.index_switch %fi -> i64
      case 1 { scf.yield %c1 : i64 }
      case 2 { scf.yield %c1 : i64 }
      case 3 { scf.yield %c1 : i64 }
      case 4 { scf.yield %c1 : i64 }
      case 5 { scf.yield %c2 : i64 }
      case 6 { scf.yield %c2 : i64 }
      case 20 {
        %c8 = arith.constant 8 : i64
        scf.yield %c8 : i64
      }
      default {
        %c4 = arith.constant 4 : i64
        scf.yield %c4 : i64
      }
      // 3-byte formats (7..12): 682 samples, 2046 bytes.
      %three = arith.constant 3 : i64
      %lo = arith.constant 7 : i64
      %hi = arith.constant 12 : i64
      %ge = arith.cmpi sge, %fmt, %lo : i64
      %le = arith.cmpi sle, %fmt, %hi : i64
      %is3 = arith.andi %ge, %le : i1
      %size = arith.select %is3, %three, %sb : i64
      %frames = arith.divui %n, %size : i64
      %bytes = arith.muli %frames, %size : i64
      llvm.call @au_gain_apply(%g, %unity, %fmt, %dst, %src, %frames, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
      %d = llvm.call @memcmp(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %z = arith.constant 0 : i32
      %same = arith.cmpi eq, %d, %z : i32
      %x = func.call @t_expect(%acc, %same, %fmt) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    return %r : i64
  }

  func.func private @ld16(%p: !llvm.ptr, %i: i64) -> i64 {
    %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i16
    %v = llvm.load %q : !llvm.ptr -> i16
    %r = arith.extsi %v : i16 to i64
    return %r : i64
  }

  func.func @test_volume_ramp() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c20 = arith.constant 20 : i64
    %c50 = arith.constant 50 : i64
    %c479 = arith.constant 479 : i64
    %c1250 = arith.constant 1250 : i64
    %frames = arith.constant 1000 : i64
    %ramp = arith.constant 480 : i64
    %fmt = arith.constant 5 : i64
    %pos = arith.constant 10000 : i16
    %neg = arith.constant -10000 : i16
    %unity = layout.constant @AU_UNITY
    %gsz = layout.size @au_gain
    %g = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %ns = arith.muli %frames, %c2 : i64
    %src = llvm.alloca %ns x i16 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %dst = llvm.alloca %ns x i16 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %frames step %c1 : i64 {
      %o = arith.muli %i, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      %p0 = llvm.getelementptr %src[%o] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      %p1 = llvm.getelementptr %src[%o1] : (!llvm.ptr, i64) -> !llvm.ptr, i16
      llvm.store %pos, %p0 : i16, !llvm.ptr
      llvm.store %neg, %p1 : i16, !llvm.ptr
    }
    func.call @state(%g, %unity, %ramp) : (!llvm.ptr, i64, i64) -> ()
    %g50 = llvm.call @au_gain_law(%c50) : (i64) -> i64
    llvm.call @au_gain_apply(%g, %g50, %fmt, %dst, %src, %frames, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    // (acc, previous left sample)
    %down:2 = scf.for %i = %c0 to %frames step %c1 iter_args(%acc = %c0, %prev = %c0) -> (i64, i64) : i64 {
      %o = arith.muli %i, %c2 : i64
      %o1 = arith.addi %o, %c1 : i64
      %l = func.call @ld16(%dst, %o) : (!llvm.ptr, i64) -> i64
      %r = func.call @ld16(%dst, %o1) : (!llvm.ptr, i64) -> i64
      %nr = arith.subi %c0, %r : i64
      %same = arith.cmpi eq, %l, %nr : i64
      %x0 = func.call @t_expect(%acc, %same, %c1) : (i64, i1, i64) -> i64
      %first = arith.cmpi eq, %i, %c0 : i64
      %p = arith.constant 10000 : i64
      %pv = arith.select %first, %p, %prev : i64
      %nogrow = arith.cmpi sle, %l, %pv : i64
      %x1 = func.call @t_expect(%x0, %nogrow, %c2) : (i64, i1, i64) -> i64
      %d = arith.subi %pv, %l : i64
      %smooth = arith.cmpi sle, %d, %c20 : i64
      %x2 = func.call @t_expect(%x1, %smooth, %c3) : (i64, i1, i64) -> i64
      %after = arith.cmpi sge, %i, %c479 : i64
      %at = arith.cmpi eq, %l, %c1250 : i64
      %ntoo = arith.cmpi sgt, %l, %c1250 : i64
      %okv = arith.select %after, %at, %ntoo : i1
      %x3 = func.call @t_expect(%x2, %okv, %c4) : (i64, i1, i64) -> i64
      scf.yield %x3, %l : i64, i64
    }
    // A second write stays at the target.
    llvm.call @au_gain_apply(%g, %g50, %fmt, %dst, %src, %frames, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %steady = scf.for %i = %c0 to %ns step %c1 iter_args(%acc = %down#0) -> (i64) : i64 {
      %v = func.call @ld16(%dst, %i) : (!llvm.ptr, i64) -> i64
      %nv = arith.subi %c0, %v : i64
      %m = arith.maxsi %v, %nv : i64
      %ok = arith.cmpi eq, %m, %c1250 : i64
      %x = func.call @t_expect(%acc, %ok, %c5) : (i64, i1, i64) -> i64
      scf.yield %x : i64
    }
    // Back to unity: up by at most 20 per frame, then a plain copy.
    llvm.call @au_gain_apply(%g, %unity, %fmt, %dst, %src, %frames, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %up:2 = scf.for %i = %c0 to %frames step %c1 iter_args(%acc = %steady, %prev = %c1250) -> (i64, i64) : i64 {
      %o = arith.muli %i, %c2 : i64
      %l = func.call @ld16(%dst, %o) : (!llvm.ptr, i64) -> i64
      %d = arith.subi %l, %prev : i64
      %ok0 = arith.cmpi sge, %d, %c0 : i64
      %ok1 = arith.cmpi sle, %d, %c20 : i64
      %ok = arith.andi %ok0, %ok1 : i1
      %x = func.call @t_expect(%acc, %ok, %c6) : (i64, i1, i64) -> i64
      scf.yield %x, %l : i64, i64
    }
    %top = arith.constant 10000 : i64
    %reached = arith.cmpi eq, %up#1, %top : i64
    %a7 = func.call @t_expect(%up#0, %reached, %c7) : (i64, i1, i64) -> i64
    llvm.call @au_gain_apply(%g, %unity, %fmt, %dst, %src, %frames, %c2) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %bytes = arith.muli %ns, %c2 : i64
    %d = llvm.call @memcmp(%dst, %src, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %exact = arith.cmpi eq, %d, %z : i32
    %a8 = func.call @t_expect(%a7, %exact, %c8) : (i64, i1, i64) -> i64
    return %a8 : i64
  }

  // One sample of fmt (sample bytes n, value v as little-endian bytes)
  // through gain 1/8; the result's little-endian bytes.
  func.func private @one(%fmt: i64, %n: i64, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %eighth = arith.constant 134217728 : i64
    %gsz = layout.size @au_gain
    %g = llvm.alloca %gsz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %src = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %dst = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %v, %src : i64, !llvm.ptr
    llvm.store %c0, %dst : i64, !llvm.ptr
    func.call @state(%g, %eighth, %c1) : (!llvm.ptr, i64, i64) -> ()
    llvm.call @au_gain_apply(%g, %eighth, %fmt, %dst, %src, %c1, %c1) : (!llvm.ptr, i64, i64, !llvm.ptr, !llvm.ptr, i64, i64) -> ()
    %r = llvm.load %dst : !llvm.ptr -> i64
    return %r : i64
  }

  func.func @test_volume_formats() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c11 = arith.constant 11 : i64
    %c15 = arith.constant 15 : i64
    %c19 = arith.constant 19 : i64
    // U8 0x80 + 100 -> 0x80 + 13.
    %u8in = arith.constant 228 : i64
    %u8 = func.call @one(%c4, %c1, %u8in) : (i64, i64, i64) -> i64
    %u8w = arith.constant 141 : i64
    %e1 = arith.cmpi eq, %u8, %u8w : i64
    %a1 = func.call @t_expect(%c0, %e1, %c1) : (i64, i1, i64) -> i64
    // S24 (4 bytes) -8000000 -> -1000000, sign-extended in the container.
    %m32 = arith.constant 4294967295 : i64
    %s24in0 = arith.constant -8000000 : i64
    %s24in = arith.andi %s24in0, %m32 : i64
    %s24 = func.call @one(%c15, %c4, %s24in) : (i64, i64, i64) -> i64
    %s24w0 = arith.constant -1000000 : i64
    %s24w = arith.andi %s24w0, %m32 : i64
    %e2 = arith.cmpi eq, %s24, %s24w : i64
    %a2 = func.call @t_expect(%a1, %e2, %c2) : (i64, i1, i64) -> i64
    // U16 0 (-32768 about the midpoint) -> 0x8000 - 4096.
    %u16 = func.call @one(%c6, %c2, %c0) : (i64, i64, i64) -> i64
    %u16w = arith.constant 28672 : i64
    %e3 = arith.cmpi eq, %u16, %u16w : i64
    %a3 = func.call @t_expect(%a2, %e3, %c3) : (i64, i1, i64) -> i64
    // FLOAT 0.5 (0x3F000000) -> 0.0625 (0x3D800000).
    %fin = arith.constant 1056964608 : i64
    %f = func.call @one(%c19, %c4, %fin) : (i64, i64, i64) -> i64
    %fw = arith.constant 1031798784 : i64
    %e4 = arith.cmpi eq, %f, %fw : i64
    %a4 = func.call @t_expect(%a3, %e4, %c4) : (i64, i1, i64) -> i64
    // S24_3 0x7FFFFF -> 0x100000.
    %s3in = arith.constant 8388607 : i64
    %s3 = func.call @one(%c11, %c3, %s3in) : (i64, i64, i64) -> i64
    %s3w = arith.constant 1048576 : i64
    %e5 = arith.cmpi eq, %s3, %s3w : i64
    %a5 = func.call @t_expect(%a4, %e5, %c5) : (i64, i1, i64) -> i64
    return %a5 : i64
  }

  func.func @test_volume_g711() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c256 = arith.constant 256 : i64
    %negzero = arith.constant 127 : i64
    %poszero = arith.constant 255 : i64
    %r = scf.for %c = %c0 to %c256 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %ul = llvm.call @au_ulaw_dec(%c) : (i64) -> i64
      %ue = llvm.call @au_ulaw_enc(%ul) : (i64) -> i64
      %isnz = arith.cmpi eq, %c, %negzero : i64
      %uw = arith.select %isnz, %poszero, %c : i64
      %uok = arith.cmpi eq, %ue, %uw : i64
      %x0 = func.call @t_expect(%acc, %uok, %c1) : (i64, i1, i64) -> i64
      %al = llvm.call @au_alaw_dec(%c) : (i64) -> i64
      %ae = llvm.call @au_alaw_enc(%al) : (i64) -> i64
      %aok = arith.cmpi eq, %ae, %c : i64
      %x1 = func.call @t_expect(%x0, %aok, %c2) : (i64, i1, i64) -> i64
      scf.yield %x1 : i64
    }
    // Through the gain: code 0x80 (+32124 decoded) at 1/8 is the code of
    // round(32124 / 8) = 4016 (4015.5 rounds away from zero).
    %code = arith.constant 128 : i64
    %got = func.call @one(%c1, %c1, %code) : (i64, i64, i64) -> i64
    %v = arith.constant 4016 : i64
    %want = llvm.call @au_ulaw_enc(%v) : (i64) -> i64
    %e = arith.cmpi eq, %got, %want : i64
    %r2 = func.call @t_expect(%r, %e, %c3) : (i64, i1, i64) -> i64
    return %r2 : i64
  }

  // The next EV_VOLUME event (others skipped), or -ETIMEDOUT after 0 wait.
  func.func private @next_volume(%sub: !llvm.ptr, %ev: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %m2 = arith.constant -2 : i64
    %kv = layout.constant @EV_VOLUME
    %r = scf.while (%res = %m2) : (i64) -> i64 {
      %more = arith.cmpi eq, %res, %m2 : i64
      scf.condition(%more) %res : i64
    } do {
    ^bb0(%u: i64):
      %n = llvm.call @evbus_next(%sub, %ev, %c0) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %got = arith.cmpi sge, %n, %c0 : i64
      %k = layout.load %ev, @evbus_event::@kind : !llvm.ptr -> i64
      %mine = arith.cmpi eq, %k, %kv : i64
      %done0 = arith.andi %got, %mine : i1
      %fail = arith.cmpi slt, %n, %c0 : i64
      %done = arith.ori %done0, %fail : i1
      %v = arith.select %done, %n, %m2 : i64
      scf.yield %v : i64
    }
    return %r : i64
  }

  // Expects the next EV_VOLUME to be (vol, muted): acc or code.
  func.func private @expect_volume(%acc: i64, %sub: !llvm.ptr, %ev: !llvm.ptr, %vol: i64, %mu: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %n = func.call @next_volume(%sub, %ev) : (!llvm.ptr, !llvm.ptr) -> i64
    %got = arith.cmpi sge, %n, %c0 : i64
    %a = layout.load %ev, @evbus_event::@a : !llvm.ptr -> i64
    %b = layout.load %ev, @evbus_event::@b : !llvm.ptr -> i64
    %e1 = arith.cmpi eq, %a, %vol : i64
    %e2 = arith.cmpi eq, %b, %mu : i64
    %e0 = arith.andi %got, %e1 : i1
    %e = arith.andi %e0, %e2 : i1
    %r = func.call @t_expect(%acc, %e, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @test_volume_master() -> i64 attributes {test.cases = "base"} {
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
    %c40 = arith.constant 40 : i64
    %c100 = arith.constant 100 : i64
    %c101 = arith.constant 101 : i64
    %true = arith.constant true
    %false = arith.constant false
    %etimedout = arith.constant -110 : i64
    %einval = arith.constant -22 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %esz = layout.size @evbus_event
    %ev = llvm.alloca %esz x i8 {alignment = 8 : i64} : (i64) -> !llvm.ptr
    %sub = llvm.call @evbus_subscribe() : () -> !llvm.ptr
    %have = llvm.icmp "ne" %sub, %null : !llvm.ptr
    %a0 = func.call @t_expect(%c0, %have, %c1) : (i64, i1, i64) -> i64
    %r = scf.if %have -> (i64) {
      %s1 = llvm.call @audio_set_volume(%c40) : (i64) -> i64
      %s1ok = arith.cmpi eq, %s1, %c0 : i64
      %a1 = func.call @t_expect(%a0, %s1ok, %c2) : (i64, i1, i64) -> i64
      %a2 = func.call @expect_volume(%a1, %sub, %ev, %c40, %c0, %c3) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      // The same value again: no event.
      %s2 = llvm.call @audio_set_volume(%c40) : (i64) -> i64
      %n2 = func.call @next_volume(%sub, %ev) : (!llvm.ptr, !llvm.ptr) -> i64
      %quiet = arith.cmpi eq, %n2, %etimedout : i64
      %a3 = func.call @t_expect(%a2, %quiet, %c4) : (i64, i1, i64) -> i64
      llvm.call @audio_set_mute(%true) : (i1) -> ()
      %a4 = func.call @expect_volume(%a3, %sub, %ev, %c40, %c1, %c5) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %t0 = llvm.call @au_gain_target() : () -> i64
      %v0 = llvm.call @audio_volume() : () -> i64
      %mu = llvm.call @audio_muted() : () -> i1
      %z = arith.cmpi eq, %t0, %c0 : i64
      %kept = arith.cmpi eq, %v0, %c40 : i64
      %m0 = arith.andi %z, %kept : i1
      %m1 = arith.andi %m0, %mu : i1
      %a5 = func.call @t_expect(%a4, %m1, %c6) : (i64, i1, i64) -> i64
      llvm.call @audio_set_mute(%false) : (i1) -> ()
      %a6 = func.call @expect_volume(%a5, %sub, %ev, %c40, %c0, %c7) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      %t1 = llvm.call @au_gain_target() : () -> i64
      %g40 = llvm.call @au_gain_law(%c40) : (i64) -> i64
      %back = arith.cmpi eq, %t1, %g40 : i64
      %bad = llvm.call @audio_set_volume(%c101) : (i64) -> i64
      %refused = arith.cmpi eq, %bad, %einval : i64
      %bk = arith.andi %back, %refused : i1
      %a7 = func.call @t_expect(%a6, %bk, %c8) : (i64, i1, i64) -> i64
      %s3 = llvm.call @audio_set_volume(%c100) : (i64) -> i64
      %a8 = func.call @expect_volume(%a7, %sub, %ev, %c100, %c0, %c9) : (i64, !llvm.ptr, !llvm.ptr, i64, i64, i64) -> i64
      scf.yield %a8 : i64
    } else {
      scf.yield %a0 : i64
    }
    llvm.call @evbus_unsubscribe(%sub) : (!llvm.ptr) -> ()
    return %r : i64
  }
}
