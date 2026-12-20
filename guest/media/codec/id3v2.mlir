// ID3v2 tag header (id3.org "ID3 tag version 2.4.0 - Main Structure", 3.1:
// "ID3" <major> <revision> <flags> <4-byte synchsafe size>).
//
// id3v2_parse(buf, len, info) needs len >= 10, the "ID3" identifier, a
// major version and revision below 0xFF and synchsafe size bytes (bit 7
// clear: the header is "49 44 33 yy yy xx zz zz zz zz" with yy < 0xFF,
// zz < 0x80, 3.1).  info is 3 x i64:
//   [0] major version  [1] flags
//   [2] tag size: bytes 6..9 combined as b6 << 21 | b7 << 14 | b8 << 7 | b9
// Returns 3, or -1.
//
// O(1) time and space.
module {
  func.func private @byte_at(%p: !llvm.ptr, %off: i64) -> i64 {
    %bp = llvm.getelementptr %p[%off] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %b = llvm.load %bp : !llvm.ptr -> i8
    %r = arith.extui %b : i8 to i64
    return %r : i64
  }

  func.func @id3v2_parse(%buf: !llvm.ptr, %len: i64, %info: !llvm.ptr) -> i64 {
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
    %c14 = arith.constant 14 : i64
    %c21 = arith.constant 21 : i64
    %chI = arith.constant 73 : i64
    %chD = arith.constant 68 : i64
    %ch3 = arith.constant 51 : i64
    %m1 = arith.constant -1 : i64
    %big = arith.cmpi uge, %len, %c10 : i64
    %r = scf.if %big -> (i64) {
      %b0 = func.call @byte_at(%buf, %c0) : (!llvm.ptr, i64) -> i64
      %b1 = func.call @byte_at(%buf, %c1) : (!llvm.ptr, i64) -> i64
      %b2 = func.call @byte_at(%buf, %c2) : (!llvm.ptr, i64) -> i64
      %e0 = arith.cmpi eq, %b0, %chI : i64
      %e1 = arith.cmpi eq, %b1, %chD : i64
      %e2 = arith.cmpi eq, %b2, %ch3 : i64
      %e01 = arith.andi %e0, %e1 : i1
      %magic = arith.andi %e01, %e2 : i1
      %ver = func.call @byte_at(%buf, %c3) : (!llvm.ptr, i64) -> i64
      %rev = func.call @byte_at(%buf, %c4) : (!llvm.ptr, i64) -> i64
      %flags = func.call @byte_at(%buf, %c5) : (!llvm.ptr, i64) -> i64
      %s0 = func.call @byte_at(%buf, %c6) : (!llvm.ptr, i64) -> i64
      %s1 = func.call @byte_at(%buf, %c7) : (!llvm.ptr, i64) -> i64
      %s2 = func.call @byte_at(%buf, %c8) : (!llvm.ptr, i64) -> i64
      %s3 = func.call @byte_at(%buf, %c9) : (!llvm.ptr, i64) -> i64
      %c255 = arith.constant 255 : i64
      %c128 = arith.constant 128 : i64
      %vok = arith.cmpi ult, %ver, %c255 : i64
      %rok = arith.cmpi ult, %rev, %c255 : i64
      %sor0 = arith.ori %s0, %s1 : i64
      %sor1 = arith.ori %s2, %s3 : i64
      %sor = arith.ori %sor0, %sor1 : i64
      %top = arith.andi %sor, %c128 : i64
      %safe = arith.cmpi eq, %top, %c0 : i64
      %k0 = arith.andi %magic, %vok : i1
      %k1 = arith.andi %k0, %rok : i1
      %ok = arith.andi %k1, %safe : i1
      %rr = scf.if %ok -> (i64) {
        %t0 = arith.shli %s0, %c21 : i64
        %t1 = arith.shli %s1, %c14 : i64
        %t2 = arith.shli %s2, %c7 : i64
        %u0 = arith.ori %s3, %t2 : i64
        %u1 = arith.ori %u0, %t1 : i64
        %size = arith.ori %u1, %t0 : i64
        %i0 = llvm.getelementptr %info[%c0] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %ver, %i0 : i64, !llvm.ptr
        %i1 = llvm.getelementptr %info[%c1] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %flags, %i1 : i64, !llvm.ptr
        %i2 = llvm.getelementptr %info[%c2] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        llvm.store %size, %i2 : i64, !llvm.ptr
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
