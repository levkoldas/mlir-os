// render/virgl: the command encoder's framing.
// test_virgl_inline_bands: a 600 x 500 R8 box (300000 bytes, more than
// one command's 16-bit payload length holds) becomes RESOURCE_INLINE_WRITEs
// of whole row bands, each a well-formed command (op 9, length within
// 65535 dwords, its box's rows following the previous band's, its bytes
// the source's), the stream ending exactly after the last; a single row
// too long for any command latches -E2BIG and emits nothing.  (A single
// command used to wrap its length field into a corrupt stream.)
// test_virgl_shader_parts: a shader of three NUL-terminated pieces is
// one CREATE_OBJECT whose text is the pieces back to back with one NUL,
// padded to a dword.  Both return 0 or the number of the first failed
// check.
module {
  llvm.mlir.global internal constant @piece_a("AB\00")
  llvm.mlir.global internal constant @piece_b("\00")
  llvm.mlir.global internal constant @piece_c("CDE\00")
  llvm.mlir.global internal constant @text_abcde("ABCDE\00\00\00")
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @virgl_new(i64) -> !llvm.ptr
  llvm.func @virgl_free(!llvm.ptr)
  llvm.func @virgl_data(!llvm.ptr) -> !llvm.ptr
  llvm.func @virgl_bytes(!llvm.ptr) -> i64
  llvm.func @virgl_error(!llvm.ptr) -> i64
  llvm.func @virgl_inline_write(!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64)
  llvm.func @virgl_shader(!llvm.ptr, i64, i64, !llvm.ptr, i64, i64)
  func.func private @t_expect(i64, i1, i64) -> i64
  func.func private @t_expect_eq(i64, i64, i64, i64) -> i64

  // Dword i of the stream at d, zero-extended.
  func.func private @dw(%d: !llvm.ptr, %i: i64) -> i64 {
    %p = llvm.getelementptr %d[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %v = llvm.load %p : !llvm.ptr -> i32
    %r = arith.extui %v : i32 to i64
    return %r : i64
  }

  func.func @test_virgl_inline_bands() -> i64 attributes {test.pure} {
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
    %c11 = arith.constant 11 : i64
    %c12 = arith.constant 12 : i64
    %c16 = arith.constant 16 : i64
    %c255 = arith.constant 255 : i64
    %c500 = arith.constant 500 : i64
    %c600 = arith.constant 600 : i64
    %maxlen = arith.constant 65535 : i64
    %bytes = arith.constant 300000 : i64
    %z32 = arith.constant 0 : i32
    %src = llvm.call @alloc(%bytes) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %bytes step %c1 : i64 {
      %v = arith.muli %i, %c7 : i64
      %b = arith.trunci %v : i64 to i8
      %p = llvm.getelementptr %src[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      llvm.store %b, %p : i8, !llvm.ptr
    }
    %e = llvm.call @virgl_new(%c16) : (i64) -> !llvm.ptr
    llvm.call @virgl_inline_write(%e, %c5, %c3, %c10, %c600, %c500, %c600, %src, %bytes) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    %err = llvm.call @virgl_error(%e) : (!llvm.ptr) -> i64
    %e1 = func.call @t_expect_eq(%c0, %err, %c0, %c1) : (i64, i64, i64, i64) -> i64
    %d = llvm.call @virgl_data(%e) : (!llvm.ptr) -> !llvm.ptr
    %nb = llvm.call @virgl_bytes(%e) : (!llvm.ptr) -> i64
    %nd = arith.divui %nb, %c4 : i64
    // Walk the commands: (dword offset, rows seen, verdict).
    %w:3 = scf.while (%off = %c0, %rows = %c0, %acc = %e1) : (i64, i64, i64) -> (i64, i64, i64) {
      %more = arith.cmpi ult, %off, %nd : i64
      %fine = arith.cmpi eq, %acc, %c0 : i64
      %go = arith.andi %more, %fine : i1
      scf.condition(%go) %off, %rows, %acc : i64, i64, i64
    } do {
    ^bb0(%off: i64, %rows: i64, %acc: i64):
      %hdr = func.call @dw(%d, %off) : (!llvm.ptr, i64) -> i64
      %op = arith.andi %hdr, %c255 : i64
      %len = arith.shrui %hdr, %c16 : i64
      %a2 = func.call @t_expect_eq(%acc, %op, %c9, %c2) : (i64, i64, i64, i64) -> i64
      %fitlen = arith.cmpi ule, %len, %maxlen : i64
      %a3 = func.call @t_expect(%a2, %fitlen, %c3) : (i64, i1, i64) -> i64
      %p0 = arith.addi %off, %c1 : i64
      %pres = func.call @dw(%d, %p0) : (!llvm.ptr, i64) -> i64
      %p4 = arith.addi %off, %c4 : i64
      %pstr = func.call @dw(%d, %p4) : (!llvm.ptr, i64) -> i64
      %p6 = arith.addi %off, %c6 : i64
      %px = func.call @dw(%d, %p6) : (!llvm.ptr, i64) -> i64
      %p7 = arith.addi %off, %c7 : i64
      %py = func.call @dw(%d, %p7) : (!llvm.ptr, i64) -> i64
      %p10 = arith.addi %off, %c10 : i64
      %ph = func.call @dw(%d, %p10) : (!llvm.ptr, i64) -> i64
      %b0 = arith.cmpi eq, %pres, %c5 : i64
      %b1 = arith.cmpi eq, %pstr, %c600 : i64
      %b2 = arith.cmpi eq, %px, %c3 : i64
      %y = arith.addi %c10, %rows : i64
      %b3 = arith.cmpi eq, %py, %y : i64
      %b01 = arith.andi %b0, %b1 : i1
      %b23 = arith.andi %b2, %b3 : i1
      %box = arith.andi %b01, %b23 : i1
      %a4 = func.call @t_expect(%a3, %box, %c4) : (i64, i1, i64) -> i64
      // The band's bytes: its rows of the source.
      %so = arith.muli %rows, %c600 : i64
      %sp = llvm.getelementptr %src[%so] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %bandb = arith.muli %ph, %c600 : i64
      %p12 = arith.addi %off, %c12 : i64
      %dp = llvm.getelementptr %d[%p12] : (!llvm.ptr, i64) -> !llvm.ptr, i32
      %dc = llvm.call @memcmp(%dp, %sp, %bandb) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %dc, %z32 : i32
      %a5 = func.call @t_expect(%a4, %same, %c5) : (i64, i1, i64) -> i64
      %l1 = arith.addi %len, %c1 : i64
      %noff = arith.addi %off, %l1 : i64
      %nrows = arith.addi %rows, %ph : i64
      scf.yield %noff, %nrows, %a5 : i64, i64, i64
    }
    %a6 = func.call @t_expect_eq(%w#2, %w#0, %nd, %c6) : (i64, i64, i64, i64) -> i64
    %a7 = func.call @t_expect_eq(%a6, %w#1, %c500, %c7) : (i64, i64, i64, i64) -> i64
    llvm.call @virgl_free(%e) : (!llvm.ptr) -> ()
    // One row longer than a command holds: -E2BIG, nothing emitted.
    %e2 = llvm.call @virgl_new(%c16) : (i64) -> !llvm.ptr
    llvm.call @virgl_inline_write(%e2, %c5, %c0, %c0, %bytes, %c1, %bytes, %src, %bytes) : (!llvm.ptr, i64, i64, i64, i64, i64, i64, !llvm.ptr, i64) -> ()
    %err2 = llvm.call @virgl_error(%e2) : (!llvm.ptr) -> i64
    %e2big = arith.constant -7 : i64
    %a8 = func.call @t_expect_eq(%a7, %err2, %e2big, %c8) : (i64, i64, i64, i64) -> i64
    %nb2 = llvm.call @virgl_bytes(%e2) : (!llvm.ptr) -> i64
    %a9 = func.call @t_expect_eq(%a8, %nb2, %c0, %c9) : (i64, i64, i64, i64) -> i64
    llvm.call @virgl_free(%e2) : (!llvm.ptr) -> ()
    llvm.call @free(%src) : (!llvm.ptr) -> ()
    return %a9 : i64
  }

  func.func @test_virgl_shader_parts() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c99 = arith.constant 99 : i64
    %tokens = arith.constant 8192 : i64
    %z32 = arith.constant 0 : i32
    %parts = llvm.alloca %c3 x !llvm.ptr : (i64) -> !llvm.ptr
    %pa = llvm.mlir.addressof @piece_a : !llvm.ptr
    %pb = llvm.mlir.addressof @piece_b : !llvm.ptr
    %pc = llvm.mlir.addressof @piece_c : !llvm.ptr
    %q1 = llvm.getelementptr %parts[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    %q2 = llvm.getelementptr %parts[2] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %pa, %parts : !llvm.ptr, !llvm.ptr
    llvm.store %pb, %q1 : !llvm.ptr, !llvm.ptr
    llvm.store %pc, %q2 : !llvm.ptr, !llvm.ptr
    %e = llvm.call @virgl_new(%c16) : (i64) -> !llvm.ptr
    llvm.call @virgl_shader(%e, %c99, %c1, %parts, %c3, %tokens) : (!llvm.ptr, i64, i64, !llvm.ptr, i64, i64) -> ()
    %d = llvm.call @virgl_data(%e) : (!llvm.ptr) -> !llvm.ptr
    %nb = llvm.call @virgl_bytes(%e) : (!llvm.ptr) -> i64
    // Header: CREATE_OBJECT (1) | SHADER (4) << 8 | 7 << 16; 8 dwords.
    %want = arith.constant 459777 : i64
    %hdr = func.call @dw(%d, %c0) : (!llvm.ptr, i64) -> i64
    %a1 = func.call @t_expect_eq(%c0, %hdr, %want, %c1) : (i64, i64, i64, i64) -> i64
    %c32 = arith.constant 32 : i64
    %a2 = func.call @t_expect_eq(%a1, %nb, %c32, %c2) : (i64, i64, i64, i64) -> i64
    // Handle, type, the text's length with its NUL, the token budget.
    %h = func.call @dw(%d, %c1) : (!llvm.ptr, i64) -> i64
    %tl = func.call @dw(%d, %c3) : (!llvm.ptr, i64) -> i64
    %tk = func.call @dw(%d, %c4) : (!llvm.ptr, i64) -> i64
    %a3 = func.call @t_expect_eq(%a2, %h, %c99, %c3) : (i64, i64, i64, i64) -> i64
    %a4 = func.call @t_expect_eq(%a3, %tl, %c6, %c4) : (i64, i64, i64, i64) -> i64
    %a5 = func.call @t_expect_eq(%a4, %tk, %tokens, %c5) : (i64, i64, i64, i64) -> i64
    %tp = llvm.getelementptr %d[%c6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
    %want_t = llvm.mlir.addressof @text_abcde : !llvm.ptr
    %cmp = llvm.call @memcmp(%tp, %want_t, %c8) : (!llvm.ptr, !llvm.ptr, i64) -> i32
    %same = arith.cmpi eq, %cmp, %z32 : i32
    %a6 = func.call @t_expect(%a5, %same, %c6) : (i64, i1, i64) -> i64
    llvm.call @virgl_free(%e) : (!llvm.ptr) -> ()
    return %a6 : i64
  }
}
