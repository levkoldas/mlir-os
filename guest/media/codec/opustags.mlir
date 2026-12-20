// Ogg Opus comment header (RFC 7845 section 5.2, "OpusTags"; the
// Vorbis-comment layout).
//
// opus_parse_tags(buf, len, out[4]) -> 4 | 2 | -1
//   Needs len >= 16, the "OpusTags" magic, a vendor string and the comment
//   count that fit in len.  With no comments stores out[0..1] =
//   {vendor length, 0} and returns 2.  Otherwise the first comment's length
//   field and bytes must also fit; stores out = {vendor length, comment
//   count, first comment length, offset just past the first comment} and
//   returns 4.  -1 on any violation.
// Algorithm: three bounds-checked little-endian length reads; O(1).
module {
  llvm.mlir.global internal constant @ot_magic("OpusTags")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @le32_ld(!llvm.ptr) -> i64

  func.func @opus_parse_tags(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    %big = arith.cmpi uge, %len, %c16 : i64
    %r = scf.if %big -> (i64) {
      %magic = llvm.mlir.addressof @ot_magic : !llvm.ptr
      %d = llvm.call @memcmp(%buf, %magic, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is_tags = arith.cmpi eq, %d, %z32 : i32
      %r1 = scf.if %is_tags -> (i64) {
        %pvl = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %vlen = func.call @le32_ld(%pvl) : (!llvm.ptr) -> i64
        // Offset of the comment count.
        %cnt_off = arith.addi %vlen, %c12 : i64
        %first = arith.addi %cnt_off, %c4 : i64
        %cnt_fits = arith.cmpi ule, %first, %len : i64
        %r2 = scf.if %cnt_fits -> (i64) {
          %pcnt = llvm.getelementptr %buf[%cnt_off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %count = func.call @le32_ld(%pcnt) : (!llvm.ptr) -> i64
          %body = arith.addi %first, %c4 : i64
          %clen_fits = arith.cmpi ule, %body, %len : i64
          %r3 = scf.if %clen_fits -> (i64) {
            %any = arith.cmpi ugt, %count, %c0 : i64
            %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %r4 = scf.if %any -> (i64) {
              %pcl = llvm.getelementptr %buf[%first] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %clen = func.call @le32_ld(%pcl) : (!llvm.ptr) -> i64
              %end = arith.addi %body, %clen : i64
              %fits = arith.cmpi ule, %end, %len : i64
              %r5 = scf.if %fits -> (i64) {
                %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
                llvm.store %vlen, %out : i64, !llvm.ptr
                llvm.store %count, %o1 : i64, !llvm.ptr
                llvm.store %clen, %o2 : i64, !llvm.ptr
                llvm.store %end, %o3 : i64, !llvm.ptr
                scf.yield %c4 : i64
              } else {
                scf.yield %cm1 : i64
              }
              scf.yield %r5 : i64
            } else {
              llvm.store %vlen, %out : i64, !llvm.ptr
              llvm.store %count, %o1 : i64, !llvm.ptr
              scf.yield %c2 : i64
            }
            scf.yield %r4 : i64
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
