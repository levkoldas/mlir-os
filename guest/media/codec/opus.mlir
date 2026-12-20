// Ogg Opus identification header (RFC 7845 section 5.1, "OpusHead").
//
// opus_parse_head(buf, len, out[6]) -> 6 | -1
//   Needs len >= 19, the "OpusHead" magic, version 1, a non-zero channel
//   count and channel mapping family 0 or 1.  Stores
//   out = {version, channels, pre-skip, input sample rate,
//          output gain (signed Q7.8 dB), mapping family}.
// Algorithm: fixed-offset little-endian field extraction; O(1).
module {
  llvm.mlir.global internal constant @op_magic("OpusHead")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @le16_ld(!llvm.ptr) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64

  func.func @opus_parse_head(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c9 = arith.constant 9 : i64
    %c10 = arith.constant 10 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c18 = arith.constant 18 : i64
    %c19 = arith.constant 19 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c19 : i64
    %r = scf.if %big -> (i64) {
      %magic = llvm.mlir.addressof @op_magic : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %magic, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is_head = arith.cmpi eq, %d, %z32 : i32
      %r1 = scf.if %is_head -> (i64) {
        %pver = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %pch = llvm.getelementptr %buf[%c9] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vv = llvm.load %pver : !llvm.ptr -> i8
        %vc = llvm.load %pch : !llvm.ptr -> i8
        %ver = arith.extui %vv : i8 to i64
        %ch = arith.extui %vc : i8 to i64
        %v1 = arith.cmpi eq, %ver, %c1 : i64
        %has_ch = arith.cmpi ugt, %ch, %c0 : i64
        %ok = arith.andi %v1, %has_ch : i1
        %r2 = scf.if %ok -> (i64) {
          %ppre = llvm.getelementptr %buf[%c10] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %prate = llvm.getelementptr %buf[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pgain = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %pmap = llvm.getelementptr %buf[%c18] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %preskip = func.call @le16_ld(%ppre) : (!llvm.ptr) -> i64
          %rate = func.call @le32_ld(%prate) : (!llvm.ptr) -> i64
          %graw = func.call @le16_ld(%pgain) : (!llvm.ptr) -> i64
          %g16 = arith.trunci %graw : i64 to i16
          %gain = arith.extsi %g16 : i16 to i64
          %vm = llvm.load %pmap : !llvm.ptr -> i8
          %map = arith.extui %vm : i8 to i64
          %map_ok = arith.cmpi ule, %map, %c1 : i64
          %r3 = scf.if %map_ok -> (i64) {
            %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o4 = llvm.getelementptr %out[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o5 = llvm.getelementptr %out[%c5] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %ver, %out : i64, !llvm.ptr
            llvm.store %ch, %o1 : i64, !llvm.ptr
            llvm.store %preskip, %o2 : i64, !llvm.ptr
            llvm.store %rate, %o3 : i64, !llvm.ptr
            llvm.store %gain, %o4 : i64, !llvm.ptr
            llvm.store %map, %o5 : i64, !llvm.ptr
            scf.yield %c6 : i64
          } else {
            scf.yield %cm1 : i64
          }
          scf.yield %r3 : i64
        } else {
          scf.yield %cm1 : i64
        }
        scf.yield %r2 : i64
      } else {
        scf.yield %cm1 : i64
      }
      scf.yield %r1 : i64
    } else {
      scf.yield %cm1 : i64
    }
    return %r : i64
  }
}
