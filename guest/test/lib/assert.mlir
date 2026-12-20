// Assertion helpers shared by every guest test.  A test threads an error
// accumulator through its checks: the first failing check's code wins and
// later checks keep it, so the reported code names the first failure.  All
// O(1) except t_memeq, O(n).
//
//   t_expect(acc, cond, code) -> acc'       acc, else (cond ? 0 : code)
//   t_expect_eq(acc, got, want, code) -> acc'
//   t_memeq(a, b, n) -> i1                  n bytes equal
//   t_fail(msg) -> 1                        prints "test: <msg>" and fails
module {
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @puts(!llvm.ptr)
  llvm.func @putc(i8)
  llvm.mlir.global internal constant @m_prefix("test: \00")

  func.func @t_expect(%acc: i64, %cond: i1, %code: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %had = arith.cmpi ne, %acc, %c0 : i64
    %v = arith.select %cond, %c0, %code : i64
    %r = arith.select %had, %acc, %v : i64
    return %r : i64
  }

  func.func @t_expect_eq(%acc: i64, %got: i64, %want: i64, %code: i64) -> i64 {
    %eq = arith.cmpi eq, %got, %want : i64
    %r = func.call @t_expect(%acc, %eq, %code) : (i64, i1, i64) -> i64
    return %r : i64
  }

  func.func @t_memeq(%a: !llvm.ptr, %b: !llvm.ptr, %n: i64) -> i1 {
    %d = llvm.call @memcmp(%a, %b, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %z = arith.constant 0 : i32
    %e = arith.cmpi eq, %d, %z : i32
    return %e : i1
  }

  func.func @t_fail(%msg: !llvm.ptr) -> i64 {
    %p = llvm.mlir.addressof @m_prefix : !llvm.ptr
    llvm.call @puts(%p) : (!llvm.ptr) -> ()
    llvm.call @puts(%msg) : (!llvm.ptr) -> ()
    %nl = arith.constant 10 : i8
    llvm.call @putc(%nl) : (i8) -> ()
    %one = arith.constant 1 : i64
    return %one : i64
  }
}
