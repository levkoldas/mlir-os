// Byte-order field access for protocol and file-format parsers and
// builders: network order (big-endian) with a byte swap, little-endian
// (native) without.  Loads and stores are unaligned (x86-64 handles those
// at full speed); each is O(1).
//
//   be16_ld(p) -> i64     be32_ld(p) -> i64     be64_ld(p) -> i64
//   be16_st(p, v)         be32_st(p, v)         be64_st(p, v)
//   le16_ld(p) -> i64     le32_ld(p) -> i64     le64_ld(p) -> i64
// Loads zero-extend; stores take the low 16/32/64 bits of v.
module {
  func.func @be16_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
    %s = llvm.intr.bswap(%v) : (i16) -> i16
    %r = arith.extui %s : i16 to i64
    return %r : i64
  }

  func.func @be32_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
    %s = llvm.intr.bswap(%v) : (i32) -> i32
    %r = arith.extui %s : i32 to i64
    return %r : i64
  }

  func.func @be64_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
    %s = llvm.intr.bswap(%v) : (i64) -> i64
    return %s : i64
  }

  func.func @be16_st(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i16
    %s = llvm.intr.bswap(%t) : (i16) -> i16
    llvm.store %s, %p {alignment = 1 : i64} : i16, !llvm.ptr
    return
  }

  func.func @be32_st(%p: !llvm.ptr, %v: i64) {
    %t = arith.trunci %v : i64 to i32
    %s = llvm.intr.bswap(%t) : (i32) -> i32
    llvm.store %s, %p {alignment = 1 : i64} : i32, !llvm.ptr
    return
  }

  func.func @be64_st(%p: !llvm.ptr, %v: i64) {
    %s = llvm.intr.bswap(%v) : (i64) -> i64
    llvm.store %s, %p {alignment = 1 : i64} : i64, !llvm.ptr
    return
  }

  func.func @le16_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i16
    %r = arith.extui %v : i16 to i64
    return %r : i64
  }

  func.func @le32_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func @le64_ld(%p: !llvm.ptr) -> i64 {
    %v = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i64
    return %v : i64
  }
}
