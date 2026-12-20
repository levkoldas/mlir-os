// TLS presentation-language cursors (RFC 8446 §3): big-endian integers of
// 1..8 bytes and length-prefixed vectors, with a sticky error flag so a
// parser or encoder runs straight-line and checks for failure once.
//
// Reader (TLS_RD_BYTES = 32, @tls_rd in guest/layout/tls_wire.mlir):
//   {base ptr, pos, end, err}
//   tls_rd_init(r, p, n)
//   tls_rd_be(r, n) -> value          n-byte big-endian integer (0 on error)
//   tls_rd_ptr(r, n) -> ptr           pointer to the next n bytes, advanced
//   tls_rd_vec(r, lb, sub)            sub := the next vector with an
//                                     lb-byte length prefix; r skips it
//   tls_rd_left(r) -> bytes remaining
//   tls_rd_err(r) -> 1 after any overrun, else 0
//   tls_rd_fail(r)                    mark the reader failed (semantic error)
// Writer (TLS_WR_BYTES = 32): {base ptr, pos, cap, err}
//   tls_wr_init(w, p, cap)
//   tls_wr_be(w, v, n)                n-byte big-endian integer
//   tls_wr_bytes(w, p, n)
//   tls_wr_skip(w, n) -> ptr          reserve n bytes, filled by the caller
//   tls_wr_open(w, lb) -> mark        reserve an lb-byte length prefix
//   tls_wr_close(w, mark, lb)         patch the prefix with pos - mark;
//                                     error when it does not fit lb bytes
//   tls_wr_pos(w) -> bytes written; tls_wr_err(w) -> 1 after any overflow
// Every operation after an error is a no-op (readers return 0 and the base
// pointer).  All operations are O(n) in the bytes moved, O(1) otherwise.
module {
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr

  func.func @tls_rd_init(%r: !llvm.ptr, %p: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    layout.store %p, %r, @tls_rd::@base : !llvm.ptr, !llvm.ptr
    layout.store %c0, %r, @tls_rd::@pos : i64, !llvm.ptr
    layout.store %n, %r, @tls_rd::@end : i64, !llvm.ptr
    layout.store %c0, %r, @tls_rd::@err : i64, !llvm.ptr
    return
  }

  func.func @tls_rd_err(%r: !llvm.ptr) -> i64 {
    %e = layout.load %r, @tls_rd::@err : !llvm.ptr -> i64
    return %e : i64
  }

  func.func @tls_rd_fail(%r: !llvm.ptr) {
    %c1 = arith.constant 1 : i64
    layout.store %c1, %r, @tls_rd::@err : i64, !llvm.ptr
    return
  }

  func.func @tls_rd_left(%r: !llvm.ptr) -> i64 {
    %pos = layout.load %r, @tls_rd::@pos : !llvm.ptr -> i64
    %end = layout.load %r, @tls_rd::@end : !llvm.ptr -> i64
    %l = arith.subi %end, %pos : i64
    return %l : i64
  }

  // Claims n bytes: returns their pointer and advances, or marks the
  // reader failed (returning the base) when fewer than n remain.
  func.func @tls_rd_ptr(%r: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %c0 = arith.constant 0 : i64
    %c16 = arith.constant 16 : i64
    %base = layout.load %r, @tls_rd::@base : !llvm.ptr -> !llvm.ptr
    %err = func.call @tls_rd_err(%r) : (!llvm.ptr) -> i64
    %left = func.call @tls_rd_left(%r) : (!llvm.ptr) -> i64
    %bad0 = arith.cmpi ne, %err, %c0 : i64
    %short = arith.cmpi ugt, %n, %left : i64
    %bad = arith.ori %bad0, %short : i1
    cf.cond_br %bad, ^fail, ^ok
  ^fail:
    func.call @tls_rd_fail(%r) : (!llvm.ptr) -> ()
    return %base : !llvm.ptr
  ^ok:
    %pos = layout.load %r, @tls_rd::@pos : !llvm.ptr -> i64
    %p = llvm.getelementptr %base[%pos] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %np = arith.addi %pos, %n : i64
    layout.store %np, %r, @tls_rd::@pos : i64, !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @tls_rd_be(%r: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %p = func.call @tls_rd_ptr(%r, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %err = func.call @tls_rd_err(%r) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %cnt = arith.select %ok, %n, %c0 : i64
    %v = scf.for %i = %c0 to %cnt step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %b = llvm.load %q : !llvm.ptr -> i8
      %w = arith.extui %b : i8 to i64
      %sh = arith.shli %acc, %c8 : i64
      %o = arith.ori %sh, %w : i64
      scf.yield %o : i64
    }
    return %v : i64
  }

  func.func @tls_rd_vec(%r: !llvm.ptr, %lb: i64, %sub: !llvm.ptr) {
    %c0 = arith.constant 0 : i64
    %len = func.call @tls_rd_be(%r, %lb) : (!llvm.ptr, i64) -> i64
    %p = func.call @tls_rd_ptr(%r, %len) : (!llvm.ptr, i64) -> !llvm.ptr
    %err = func.call @tls_rd_err(%r) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    %n = arith.select %ok, %len, %c0 : i64
    func.call @tls_rd_init(%sub, %p, %n) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    layout.store %err, %sub, @tls_rd::@err : i64, !llvm.ptr
    return
  }

  func.func @tls_wr_init(%w: !llvm.ptr, %p: !llvm.ptr, %cap: i64) {
    func.call @tls_rd_init(%w, %p, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> ()
    return
  }

  func.func @tls_wr_err(%w: !llvm.ptr) -> i64 {
    %e = func.call @tls_rd_err(%w) : (!llvm.ptr) -> i64
    return %e : i64
  }

  func.func @tls_wr_pos(%w: !llvm.ptr) -> i64 {
    %pos = layout.load %w, @tls_rd::@pos : !llvm.ptr -> i64
    return %pos : i64
  }

  func.func @tls_wr_skip(%w: !llvm.ptr, %n: i64) -> !llvm.ptr {
    %p = func.call @tls_rd_ptr(%w, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    return %p : !llvm.ptr
  }

  func.func @tls_wr_bytes(%w: !llvm.ptr, %src: !llvm.ptr, %n: i64) {
    %c0 = arith.constant 0 : i64
    %p = func.call @tls_rd_ptr(%w, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %err = func.call @tls_rd_err(%w) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    scf.if %ok {
      %r = llvm.call @memcpy(%p, %src, %n) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    }
    return
  }

  // Stores the low n bytes of v big-endian at p.
  func.func private @put_be(%p: !llvm.ptr, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    scf.for %i = %c0 to %n step %c1 : i64 {
      %k = arith.subi %n, %i : i64
      %k1 = arith.subi %k, %c1 : i64
      %sh = arith.muli %k1, %c8 : i64
      %b = arith.shrui %v, %sh : i64
      %t = arith.trunci %b : i64 to i8
      %q = llvm.getelementptr %p[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %t, %q : i8, !llvm.ptr
    }
    return
  }

  func.func @tls_wr_be(%w: !llvm.ptr, %v: i64, %n: i64) {
    %c0 = arith.constant 0 : i64
    %p = func.call @tls_rd_ptr(%w, %n) : (!llvm.ptr, i64) -> !llvm.ptr
    %err = func.call @tls_rd_err(%w) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    scf.if %ok {
      func.call @put_be(%p, %v, %n) : (!llvm.ptr, i64, i64) -> ()
    }
    return
  }

  func.func @tls_wr_open(%w: !llvm.ptr, %lb: i64) -> i64 {
    %p = func.call @tls_rd_ptr(%w, %lb) : (!llvm.ptr, i64) -> !llvm.ptr
    %pos = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
    return %pos : i64
  }

  func.func @tls_wr_close(%w: !llvm.ptr, %mark: i64, %lb: i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %err = func.call @tls_rd_err(%w) : (!llvm.ptr) -> i64
    %ok = arith.cmpi eq, %err, %c0 : i64
    scf.if %ok {
      %pos = func.call @tls_wr_pos(%w) : (!llvm.ptr) -> i64
      %len = arith.subi %pos, %mark : i64
      %bits = arith.muli %lb, %c8 : i64
      %lim = arith.shli %c1, %bits : i64
      %fits = arith.cmpi ult, %len, %lim : i64
      scf.if %fits {
        %base = layout.load %w, @tls_rd::@base : !llvm.ptr -> !llvm.ptr
        %at = arith.subi %mark, %lb : i64
        %p = llvm.getelementptr %base[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        func.call @put_be(%p, %len, %lb) : (!llvm.ptr, i64, i64) -> ()
      } else {
        func.call @tls_rd_fail(%w) : (!llvm.ptr) -> ()
      }
    }
    return
  }
}
