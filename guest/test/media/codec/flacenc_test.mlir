// media/codec/flacenc: argument checks and quick round trips (the full
// signal set and host decoding run in the codec-audio case,
// audenc_test.mlir).
//
// test_flacenc_errors: -EINVAL for 0 or 9 channels, rate 0 or 2^20, level
// 9; -ENOSPC when cap is one byte short of the stream; an empty input gives
// the 42-byte "fLaC" + STREAMINFO stream, which flac_dec_new accepts and
// reads as 0 frames with MD5 status 1 (the MD5 of no bytes).
// test_flacenc_levels: a 1500-frame stereo signal (left (7 i^2 mod 4001) -
// 2000, right left / 2 + 10 (i mod 13): smooth with an exact linear
// relation, so every stereo mode is in play) at each level 0-8, three
// frames of mono and 700 frames of three channels at level 8: every stream
// must decode with flac_dec_read to exactly the input, MD5 status 1.
// Returns 0 or the number of the first failed check.
module {
  llvm.func @flac_encode(!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_new(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @flac_dec_info(!llvm.ptr, !llvm.ptr)
  llvm.func @flac_dec_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @flac_dec_free(!llvm.ptr)
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64
  func.func private @t_memeq(!llvm.ptr, !llvm.ptr, i64) -> i1

  // Frames x channels of the test signal (channel c > 1: c * 100 + i mod 7).
  func.func private @fill(%buf: !llvm.ptr, %frames: i64, %ch: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c10 = arith.constant 10 : i64
    %c13 = arith.constant 13 : i64
    %c100 = arith.constant 100 : i64
    %c2000 = arith.constant 2000 : i64
    %c4001 = arith.constant 4001 : i64
    scf.for %i = %c0 to %frames step %c1 : i64 {
      %sq = arith.muli %i, %i : i64
      %s7 = arith.muli %sq, %c7 : i64
      %m = arith.remui %s7, %c4001 : i64
      %l = arith.subi %m, %c2000 : i64
      %lh = arith.divsi %l, %c2 : i64
      %r13 = arith.remui %i, %c13 : i64
      %r10 = arith.muli %r13, %c10 : i64
      %r = arith.addi %lh, %r10 : i64
      %base = arith.muli %i, %ch : i64
      scf.for %c = %c0 to %ch step %c1 : i64 {
        %is0 = arith.cmpi eq, %c, %c0 : i64
        %is1 = arith.cmpi eq, %c, %c1 : i64
        %c100c = arith.muli %c, %c100 : i64
        %r7 = arith.remui %i, %c7 : i64
        %other = arith.addi %c100c, %r7 : i64
        %v1 = arith.select %is1, %r, %other : i64
        %v = arith.select %is0, %l, %v1 : i64
        %t = arith.trunci %v : i64 to i16
        %idx = arith.addi %base, %c : i64
        %p = llvm.getelementptr %buf[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i16
        llvm.store %t, %p : i16, !llvm.ptr
      }
    }
    return
  }

  // Encodes frames x ch of @fill at level and checks the round trip;
  // returns 0 or code.
  func.func private @roundtrip(%frames: i64, %ch: i64, %level: i64, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c7 = arith.constant 7 : i64
    %c1024 = arith.constant 1024 : i64
    %samples = arith.muli %frames, %ch : i64
    %bytes = arith.muli %samples, %c2 : i64
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %dec = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    %cap0 = arith.muli %bytes, %c2 : i64
    %cap = arith.addi %cap0, %c1024 : i64
    %out = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    func.call @fill(%src, %frames, %ch) : (!llvm.ptr, i64, i64) -> ()
    %rate = arith.constant 44100 : i64
    %n = llvm.call @flac_encode(%src, %frames, %ch, %rate, %level, %out, %cap) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %ok = arith.cmpi sgt, %n, %c0 : i64
    %r = scf.if %ok -> (i64) {
      %d = llvm.call @flac_dec_new(%out, %n) : (!llvm.ptr, i64) -> !llvm.ptr
      %got = llvm.call @flac_dec_read(%d, %dec, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %end = llvm.call @flac_dec_read(%d, %dec, %frames) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      llvm.call @flac_dec_info(%d, %info) : (!llvm.ptr, !llvm.ptr) -> ()
      %mp = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %md5 = llvm.load %mp : !llvm.ptr -> i64
      llvm.call @flac_dec_free(%d) : (!llvm.ptr) -> ()
      %same = func.call @t_memeq(%src, %dec, %bytes) : (!llvm.ptr, !llvm.ptr, i64) -> i1
      %g = arith.cmpi eq, %got, %frames : i64
      %e = arith.cmpi eq, %end, %c0 : i64
      %m = arith.cmpi eq, %md5, %c1 : i64
      %a = arith.andi %g, %e : i1
      %b = arith.andi %m, %same : i1
      %all = arith.andi %a, %b : i1
      %v = arith.select %all, %c0, %code : i64
      scf.yield %v : i64
    } else {
      scf.yield %code : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%dec) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r : i64
  }

  func.func @test_flacenc_errors() -> i64 attributes {test.pure} {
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
    %c42 = arith.constant 42 : i64
    %c100 = arith.constant 100 : i64
    %c4096 = arith.constant 4096 : i64
    %rate = arith.constant 44100 : i64
    %rbig = arith.constant 1048576 : i64
    %einval = arith.constant -22 : i64
    %enospc = arith.constant -28 : i64
    %src = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    %out = llvm.call @alloc(%c4096) : (i64) -> !llvm.ptr
    func.call @fill(%src, %c100, %c2) : (!llvm.ptr, i64, i64) -> ()
    %e1 = llvm.call @flac_encode(%src, %c100, %c0, %rate, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r1 = func.call @t_expect_eq(%c0, %e1, %einval, %c1) : (i64, i64, i64, i64) -> i64
    %e2 = llvm.call @flac_encode(%src, %c100, %c9, %rate, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r2 = func.call @t_expect_eq(%r1, %e2, %einval, %c2) : (i64, i64, i64, i64) -> i64
    %e3 = llvm.call @flac_encode(%src, %c100, %c2, %c0, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r3 = func.call @t_expect_eq(%r2, %e3, %einval, %c3) : (i64, i64, i64, i64) -> i64
    %e4 = llvm.call @flac_encode(%src, %c100, %c2, %rbig, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r4 = func.call @t_expect_eq(%r3, %e4, %einval, %c4) : (i64, i64, i64, i64) -> i64
    %e5 = llvm.call @flac_encode(%src, %c100, %c2, %rate, %c9, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r5 = func.call @t_expect_eq(%r4, %e5, %einval, %c5) : (i64, i64, i64, i64) -> i64
    %n = llvm.call @flac_encode(%src, %c100, %c2, %rate, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %short = arith.subi %n, %c1 : i64
    %e6 = llvm.call @flac_encode(%src, %c100, %c2, %rate, %c5, %out, %short) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r6 = func.call @t_expect_eq(%r5, %e6, %enospc, %c6) : (i64, i64, i64, i64) -> i64
    %e7 = llvm.call @flac_encode(%src, %c0, %c2, %rate, %c5, %out, %c4096) : (!llvm.ptr, i64, i64, i64, i64, !llvm.ptr, i64) -> i64
    %r7 = func.call @t_expect_eq(%r6, %e7, %c42, %c7) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @flac_dec_new(%out, %c42) : (!llvm.ptr, i64) -> !llvm.ptr
    %null = llvm.mlir.zero : !llvm.ptr
    %live = llvm.icmp "ne" %d, %null : !llvm.ptr
    %r8 = func.call @t_expect(%r7, %live, %c8) : (i64, i1, i64) -> i64
    %r10 = scf.if %live -> (i64) {
      %got = llvm.call @flac_dec_read(%d, %src, %c100) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %r9 = func.call @t_expect_eq(%r8, %got, %c0, %c9) : (i64, i64, i64, i64) -> i64
      %info = llvm.alloca %c7 x i64 : (i64) -> !llvm.ptr
      llvm.call @flac_dec_info(%d, %info) : (!llvm.ptr, !llvm.ptr) -> ()
      %mp = llvm.getelementptr %info[6] : (!llvm.ptr) -> !llvm.ptr, i64
      %md5 = llvm.load %mp : !llvm.ptr -> i64
      %ra = func.call @t_expect_eq(%r9, %md5, %c1, %c10) : (i64, i64, i64, i64) -> i64
      llvm.call @flac_dec_free(%d) : (!llvm.ptr) -> ()
      scf.yield %ra : i64
    } else {
      scf.yield %r8 : i64
    }
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    return %r10 : i64
  }

  func.func @test_flacenc_levels() -> i64 attributes {test.cases = "base,codec-audio,cpu-legacy,cpu-novex,cpu-variants,hpet-clock,iommu,iommu-fs,lapic-oneshot,numa,overlap,packed,smt,viommu", test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c700 = arith.constant 700 : i64
    %c1500 = arith.constant 1500 : i64
    %lv = scf.for %l = %c0 to %c9 step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %code = arith.addi %l, %c1 : i64
      %r = func.call @roundtrip(%c1500, %c2, %l, %code) : (i64, i64, i64, i64) -> i64
      %bad = arith.cmpi ne, %acc, %c0 : i64
      %n = arith.select %bad, %acc, %r : i64
      scf.yield %n : i64
    }
    %m = func.call @roundtrip(%c3, %c1, %c8, %c11) : (i64, i64, i64, i64) -> i64
    %t = func.call @roundtrip(%c700, %c3, %c8, %c12) : (i64, i64, i64, i64) -> i64
    %b1 = arith.cmpi ne, %lv, %c0 : i64
    %b2 = arith.cmpi ne, %m, %c0 : i64
    %s2 = arith.select %b2, %m, %t : i64
    %s1 = arith.select %b1, %lv, %s2 : i64
    return %s1 : i64
  }
}
