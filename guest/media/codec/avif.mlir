// AVIF file-type box (AV1 Image File Format 1.1, section 6; ISO/IEC 14496-12
// section 4.3 "FileTypeBox").
//
// avif_parse_ftyp(buf, len, out[4]) -> 4 | -1
//   Accepts a leading "ftyp" box of at least 24 bytes that fits in len, whose
//   major brand is 'avif', 'avis' or 'avio' and whose compatible-brand list
//   is a whole number (>= 1) of 4-byte brands.  Stores
//   out = {major brand, minor version, compatible-brand count,
//          1 if 'avif' or 'avis' is among the compatible brands else 0};
//   brands are the four bytes read little-endian.  -1 on any violation.
// Algorithm: fixed-offset header checks, then a linear scan of the brands;
// O(n) in the box size, O(1) space.
module {
  llvm.mlir.global internal constant @av_ftyp("ftyp")
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  func.func private @be32_ld(!llvm.ptr) -> i64
  func.func private @le32_ld(!llvm.ptr) -> i64

  func.func @avif_parse_ftyp(%buf: !llvm.ptr, %len: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %cm1 = arith.constant -1 : i64
    %z32 = arith.constant 0 : i32
    // Brands as little-endian u32: 'avif', 'avis', 'avio'.
    %b_avif = arith.constant 1718187617 : i64
    %b_avis = arith.constant 1936291425 : i64
    %b_avio = arith.constant 1869182561 : i64
    %has_hdr = arith.cmpi uge, %len, %c24 : i64
    %r = scf.if %has_hdr -> (i64) {
      %size = func.call @be32_ld(%buf) : (!llvm.ptr) -> i64
      %typ = llvm.getelementptr %buf[%c4] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %magic = llvm.mlir.addressof @av_ftyp : !llvm.ptr
      %d = llvm.call @memcmp(%typ, %magic, %c4) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %is_ftyp = arith.cmpi eq, %d, %z32 : i32
      %big = arith.cmpi uge, %size, %c24 : i64
      %fits = arith.cmpi ule, %size, %len : i64
      %ok0 = arith.andi %is_ftyp, %big : i1
      %ok1 = arith.andi %ok0, %fits : i1
      %r1 = scf.if %ok1 -> (i64) {
        %pmaj = llvm.getelementptr %buf[%c8] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %major = func.call @le32_ld(%pmaj) : (!llvm.ptr) -> i64
        %m0 = arith.cmpi eq, %major, %b_avif : i64
        %m1 = arith.cmpi eq, %major, %b_avis : i64
        %m2 = arith.cmpi eq, %major, %b_avio : i64
        %m01 = arith.ori %m0, %m1 : i1
        %major_ok = arith.ori %m01, %m2 : i1
        %r2 = scf.if %major_ok -> (i64) {
          %pmin = llvm.getelementptr %buf[%c12] : (!llvm.ptr, i64) -> !llvm.ptr, i8
          %minor = func.call @be32_ld(%pmin) : (!llvm.ptr) -> i64
          %rest = arith.subi %size, %c16 : i64
          %frac = arith.andi %rest, %c3 : i64
          %whole = arith.cmpi eq, %frac, %c0 : i64
          %n = arith.divui %rest, %c4 : i64
          %some = arith.cmpi uge, %n, %c1 : i64
          %list_ok = arith.andi %whole, %some : i1
          %r3 = scf.if %list_ok -> (i64) {
            %list = llvm.getelementptr %buf[%c16] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            %found = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
              %off = arith.muli %i, %c4 : i64
              %pb = llvm.getelementptr %list[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %brand = func.call @le32_ld(%pb) : (!llvm.ptr) -> i64
              %e0 = arith.cmpi eq, %brand, %b_avif : i64
              %e1 = arith.cmpi eq, %brand, %b_avis : i64
              %hit = arith.ori %e0, %e1 : i1
              %next = arith.select %hit, %c1, %acc : i64
              scf.yield %next : i64
            }
            %o1 = llvm.getelementptr %out[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o2 = llvm.getelementptr %out[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            %o3 = llvm.getelementptr %out[%c3] : (!llvm.ptr, i64) -> !llvm.ptr, i64
            llvm.store %major, %out : i64, !llvm.ptr
            llvm.store %minor, %o1 : i64, !llvm.ptr
            llvm.store %n, %o2 : i64, !llvm.ptr
            llvm.store %found, %o3 : i64, !llvm.ptr
            scf.yield %c4 : i64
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
