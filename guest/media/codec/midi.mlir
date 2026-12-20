// Standard MIDI File header chunk (MMA "Standard MIDI Files 1.0", 1996:
// "MThd" <length 6> <format> <ntrks> <division>, all big-endian).
//
// midi_parse_header(buf, len, info) needs len >= 14, the "MThd" tag, header
// length 6, format <= 2, ntrks > 0 and a metrical division (bit 15 clear;
// SMPTE time code divisions are rejected).  info is 3 x i64:
//   [0] format  [1] number of tracks  [2] ticks per quarter note
// Returns 3, or -1.
//
// O(1) time and space.
module {
  llvm.mlir.global internal constant @mid_mthd("MThd")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @be16_ld(!llvm.ptr) -> i64
  func.func private @be32_ld(!llvm.ptr) -> i64

  func.func @midi_parse_header(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c14 = arith.constant 14 : i64
    %smpte = arith.constant 32768 : i64
    %m1 = arith.constant -1 : i64
    %z = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c14 : i64
    %r = scf.if %big -> (i64) {
      %tag = llvm.mlir.addressof @mid_mthd : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %tag, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %tok = arith.cmpi eq, %d, %z : i32
      %lp = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %hlen = func.call @be32_ld(%lp) : (!llvm.ptr) -> i64
      %lok = arith.cmpi eq, %hlen, %c6 : i64
      %fp = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %format = func.call @be16_ld(%fp) : (!llvm.ptr) -> i64
      %np = llvm.getelementptr %buf[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %ntrks = func.call @be16_ld(%np) : (!llvm.ptr) -> i64
      %dp = llvm.getelementptr %buf[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %div = func.call @be16_ld(%dp) : (!llvm.ptr) -> i64
      %fok = arith.cmpi ule, %format, %c2 : i64
      %nok = arith.cmpi ugt, %ntrks, %c0 : i64
      %sm = arith.andi %div, %smpte : i64
      %dok = arith.cmpi eq, %sm, %c0 : i64
      %a = arith.andi %tok, %lok : i1
      %b = arith.andi %a, %fok : i1
      %c = arith.andi %b, %nok : i1
      %ok = arith.andi %c, %dok : i1
      %rr = scf.if %ok -> (i64) {
        %i0 = llvm.getelementptr %info[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %format, %i0 : i64, !llvm.ptr
        %i1 = llvm.getelementptr %info[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ntrks, %i1 : i64, !llvm.ptr
        %i2 = llvm.getelementptr %info[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %div, %i2 : i64, !llvm.ptr
        scf.yield %c3 : i64
      } else {
        scf.yield %m1 : i64
      }
      scf.yield %rr : i64
    } else {
      scf.yield %m1 : i64
    }
    return %r : i64
  }
}
