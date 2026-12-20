// LEB128 varints (unsigned base-128, low group first, bit 7 = more; the
// Protocol Buffers varint) and their zigzag signed form (s << 1 ^ s >> 63),
// for the column encodings of core/metrics and store/attr.
//
//   vi_encode(v, out) -> bytes written (1..10); out needs 10 bytes
//   vi_decode(buf, n, used) -> value; *used (i64) = bytes consumed, 0 when
//       the input ends inside the varint or the varint does not fit 64 bits
//       (a 10th byte above 1 or with the continuation bit); the returned
//       value is then 0
//   vi_senc(s, out) -> bytes written, zigzag of s
//   vi_sdec(buf, n, used) -> signed value; *used as vi_decode
// A caller tells failure from a value by *used, never by the value (every
// u64 is a valid result).
//
// Complexity: O(bytes); no state.
module {
  func.func @vi_encode(%v0: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %c0 = arith.constant 0 : i64
    // At most 9 continuation bytes: after 63 bits shifted out v < 2.
    %r:2 = scf.while (%v = %v0, %i = %c0) : (i64, i64) -> (i64, i64) {
      %more = arith.cmpi uge, %v, %c128 : i64
      scf.condition(%more) %v, %i : i64, i64
    } do {
    ^bb0(%v: i64, %i: i64):
      %lo = arith.andi %v, %c127 : i64
      %b = arith.ori %lo, %c128 : i64
      %t = arith.trunci %b : i64 to i8
      %p = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %p : i8, !llvm.ptr
      %v1 = arith.shrui %v, %c7 : i64
      %i1 = arith.addi %i, %c1 : i64
      scf.yield %v1, %i1 : i64, i64
    }
    %t = arith.trunci %r#0 : i64 to i8
    %p = llvm.getelementptr %out[%r#1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %t, %p : i8, !llvm.ptr
    %n = arith.addi %r#1, %c1 : i64
    return %n : i64
  }

  func.func @vi_decode(%buf: !llvm.ptr, %n: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c7 = arith.constant 7 : i64
    %c9 = arith.constant 9 : i64
    %c127 = arith.constant 127 : i64
    %c128 = arith.constant 128 : i64
    %true = arith.constant true
    %false = arith.constant false
    // (value, index, shift, done, ok)
    %r:5 = scf.while (%v = %c0, %i = %c0, %sh = %c0, %done = %false, %ok = %false)
        : (i64, i64, i64, i1, i1) -> (i64, i64, i64, i1, i1) {
      %in = arith.cmpi ult, %i, %n : i64
      %nd = arith.xori %done, %true : i1
      %go = arith.andi %in, %nd : i1
      scf.condition(%go) %v, %i, %sh, %done, %ok : i64, i64, i64, i1, i1
    } do {
    ^bb0(%v: i64, %i: i64, %sh: i64, %done: i1, %ok: i1):
      %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b8 = llvm.load %p : !llvm.ptr -> i8
      %b = arith.extui %b8 : i8 to i64
      %lo = arith.andi %b, %c127 : i64
      %x = arith.shli %lo, %sh : i64
      %v1 = arith.ori %v, %x : i64
      %cont = arith.cmpi uge, %b, %c128 : i64
      %last = arith.cmpi eq, %i, %c9 : i64
      // The 10th byte holds bit 63 only and ends the varint.
      %fits = arith.cmpi ule, %b, %c1 : i64
      %stop = arith.xori %cont, %true : i1
      %d = arith.ori %stop, %last : i1
      %good = arith.select %last, %fits, %stop : i1
      %i1 = arith.addi %i, %c1 : i64
      %sh1 = arith.addi %sh, %c7 : i64
      scf.yield %v1, %i1, %sh1, %d, %good : i64, i64, i64, i1, i1
    }
    %u = arith.select %r#4, %r#1, %c0 : i64
    llvm.store %u, %used : i64, !llvm.ptr
    %v = arith.select %r#4, %r#0, %c0 : i64
    return %v : i64
  }

  func.func @vi_senc(%s: i64, %out: !llvm.ptr) -> i64 {
    %c1 = arith.constant 1 : i64
    %c63 = arith.constant 63 : i64
    %sign = arith.shrsi %s, %c63 : i64
    %sh = arith.shli %s, %c1 : i64
    %z = arith.xori %sh, %sign : i64
    %n = func.call @vi_encode(%z, %out) : (i64, !llvm.ptr) -> i64
    return %n : i64
  }

  func.func @vi_sdec(%buf: !llvm.ptr, %n: i64, %used: !llvm.ptr) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %z = func.call @vi_decode(%buf, %n, %used) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %h = arith.shrui %z, %c1 : i64
    %lsb = arith.andi %z, %c1 : i64
    %neg = arith.subi %c0, %lsb : i64
    %s = arith.xori %h, %neg : i64
    return %s : i64
  }
}
