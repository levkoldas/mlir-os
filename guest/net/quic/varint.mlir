// QUIC variable-length integers (RFC 9000 §16, sample decoder RFC 9000
// Appendix A.1).  The two most significant bits of the first byte give the
// encoded length (00 -> 1, 01 -> 2, 10 -> 4, 11 -> 8 bytes); the remaining
// 6/14/30/62 bits hold the value in network byte order, so values range
// over 0 .. 2^62 - 1.  Decoding accepts non-minimal encodings (§16: "values
// do not need to be encoded on the minimum number of bytes").
//
//   quic_varint_len(v) -> 1 | 2 | 4 | 8, 0 when v >= 2^62
//   quic_varint_put(p, v) -> bytes written (minimal encoding) | -1 (v >= 2^62)
//   quic_varint_put_n(p, v, n) -> n | -1
//       fixed n-byte encoding (n in 1, 2, 4, 8); -1 when n is not one of
//       those or v does not fit in 8n - 2 bits (nothing written)
//   quic_varint_get(p, avail, out_ptr) -> bytes consumed (1..8) | -1
//       (avail smaller than the encoded length); *out_ptr = value (i64)
//
// Values are unsigned: negative i64 inputs count as >= 2^62.  Every call is
// O(1) (at most 8 bytes touched).
module {

  func.func @quic_varint_len(%v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %l1 = arith.constant 64 : i64
    %l2 = arith.constant 16384 : i64
    %l4 = arith.constant 1073741824 : i64
    %l8 = arith.constant 4611686018427387904 : i64
    %a = arith.cmpi ult, %v, %l1 : i64
    %b = arith.cmpi ult, %v, %l2 : i64
    %c = arith.cmpi ult, %v, %l4 : i64
    %d = arith.cmpi ult, %v, %l8 : i64
    %r8 = arith.select %d, %c8, %c0 : i64
    %r4 = arith.select %c, %c4, %r8 : i64
    %r2 = arith.select %b, %c2, %r4 : i64
    %r = arith.select %a, %c1, %r2 : i64
    return %r : i64
  }

  func.func @quic_varint_put_n(%p: !llvm.ptr, %v: i64, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c8 = arith.constant 8 : i64
    %m1 = arith.constant -1 : i64
    %is1 = arith.cmpi eq, %n, %c1 : i64
    %is2 = arith.cmpi eq, %n, %c2 : i64
    %is4 = arith.cmpi eq, %n, %c4 : i64
    %is8 = arith.cmpi eq, %n, %c8 : i64
    %o12 = arith.ori %is1, %is2 : i1
    %o48 = arith.ori %is4, %is8 : i1
    %valid = arith.ori %o12, %o48 : i1
    // Value bits: 8n - 2; the length prefix (log2 n) sits above them.
    %n8 = arith.muli %n, %c8 : i64
    %bits0 = arith.subi %n8, %c2 : i64
    // Shift amounts must stay below 64 even for invalid n.
    %bits = arith.select %valid, %bits0, %c0 : i64
    %lim = arith.shli %c1, %bits : i64
    %fits = arith.cmpi ult, %v, %lim : i64
    %ok = arith.andi %valid, %fits : i1
    cf.cond_br %ok, ^put, ^bad
  ^put:
    %p8 = arith.select %is8, %c3, %c2 : i64
    %p4 = arith.select %is4, %c2, %p8 : i64
    %p2 = arith.select %is2, %c1, %p4 : i64
    %pre = arith.select %is1, %c0, %p2 : i64
    %hi = arith.shli %pre, %bits : i64
    %enc = arith.ori %v, %hi : i64
    %nm1 = arith.subi %n, %c1 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.subi %nm1, %i : i64
      %sh = arith.muli %k, %c8 : i64
      %w = arith.shrui %enc, %sh : i64
      %b = arith.trunci %w : i64 to i8
      %dst = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %dst {alignment = 1 : i64} : i8, !llvm.ptr
    }
    return %n : i64
  ^bad:
    return %m1 : i64
  }

  func.func @quic_varint_put(%p: !llvm.ptr, %v: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %m1 = arith.constant -1 : i64
    %n = func.call @quic_varint_len(%v) : (i64) -> i64
    %none = arith.cmpi eq, %n, %c0 : i64
    cf.cond_br %none, ^bad, ^put
  ^put:
    %r = func.call @quic_varint_put_n(%p, %v, %n) : (!llvm.ptr, i64, i64) -> i64
    return %r : i64
  ^bad:
    return %m1 : i64
  }

  func.func @quic_varint_get(%p: !llvm.ptr, %avail: i64, %out: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c63 = arith.constant 63 : i64
    %m1 = arith.constant -1 : i64
    %empty = arith.cmpi eq, %avail, %c0 : i64
    cf.cond_br %empty, ^bad, ^first
  ^first:
    %b0 = llvm.load %p {alignment = 1 : i64} : !llvm.ptr -> i8
    %x0 = arith.extui %b0 : i8 to i64
    %lg = arith.shrui %x0, %c6 : i64
    %n = arith.shli %c1, %lg : i64
    %short = arith.cmpi ult, %avail, %n : i64
    cf.cond_br %short, ^bad, ^rest
  ^rest:
    %v0 = arith.andi %x0, %c63 : i64
    %v = scf.for %i = %c1 to %n step %c1 iter_args(%acc = %v0) -> (i64) : i64 {
      %src = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %src {alignment = 1 : i64} : !llvm.ptr -> i8
      %x = arith.extui %b : i8 to i64
      %s = arith.shli %acc, %c8 : i64
      %a = arith.ori %s, %x : i64
      scf.yield %a : i64
    }
    llvm.store %v, %out {alignment = 1 : i64} : i64, !llvm.ptr
    return %n : i64
  ^bad:
    return %m1 : i64
  }
}
