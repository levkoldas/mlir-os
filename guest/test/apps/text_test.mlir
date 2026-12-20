// Text filters on records (apps/cmd_text.mlir, apps/shell.mlir).
//
//   test_grep_split  a 5000-byte line arriving as a 4096-byte REC_TEXT
//                    piece and a REC_LINE rest, with the pattern at byte
//                    4094 (so it straddles the pieces), then a short
//                    non-matching line: grep prints the long line exactly
//                    once, whole, and exits 0
module {
  llvm.mlir.global internal constant @pat("needle\00")

  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @memcpy(!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @pipe_create(i64) -> !llvm.ptr
  llvm.func @pipe_put(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @pipe_read(!llvm.ptr, !llvm.ptr, i64) -> i64
  llvm.func @pipe_close_write(!llvm.ptr)
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @sh_cmd_grep(!llvm.ptr) -> i64
  llvm.func @sh_flush(!llvm.ptr) -> i64
  llvm.func @sh_ctx_free(!llvm.ptr)
  llvm.func @sh_session_new(i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @sh_session_free(!llvm.ptr) -> i64

  func.func @test_grep_split() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c4096 = arith.constant 4096 : i64
    %at = arith.constant 4094 : i64
    %len = arith.constant 5000 : i64
    %pcap = arith.constant 65536 : i64
    %z32 = arith.constant 0 : i32
    %x = arith.constant 120 : i8
    %y = arith.constant 121 : i8
    %nl = arith.constant 10 : i8
    %tline = layout.constant @REC_LINE
    %ttext = layout.constant @REC_TEXT
    %pat = llvm.mlir.addressof @pat : !llvm.ptr
    // The long line: 5000 x 'x' with "needle" at 4094, then '\n'.
    %in = llvm.call @alloc_zeroed(%pcap) : (i64) -> !llvm.ptr
    %u0 = llvm.call @memset(%in, %x, %len) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %np = llvm.getelementptr %in[%at] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %u1 = llvm.call @memcpy(%np, %pat, %c6) : (!llvm.ptr, !llvm.ptr, i64) -> !llvm.ptr
    %e0 = llvm.getelementptr %in[%len] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    llvm.store %nl, %e0 : i8, !llvm.ptr
    %short = llvm.getelementptr %e0[1] : (!llvm.ptr) -> !llvm.ptr, i8
    %u2 = llvm.call @memset(%short, %y, %c5) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %pin = llvm.call @pipe_create(%pcap) : (i64) -> !llvm.ptr
    %pout = llvm.call @pipe_create(%pcap) : (i64) -> !llvm.ptr
    %w1 = llvm.call @pipe_put(%pin, %ttext, %in, %c4096) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %rest = arith.subi %len, %c4096 : i64
    %rp = llvm.getelementptr %in[%c4096] : (!llvm.ptr, i64) -> !llvm.ptr, i8
    %w2 = llvm.call @pipe_put(%pin, %tline, %rp, %rest) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    %w3 = llvm.call @pipe_put(%pin, %tline, %short, %c5) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
    llvm.call @pipe_close_write(%pin) : (!llvm.ptr) -> ()
    // Stage context: grep <pat>, record input, text output.
    %size = layout.size @shell_ctx
    %ctx = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %argv = llvm.alloca %c2 x !llvm.ptr : (i64) -> !llvm.ptr
    %lens = llvm.alloca %c2 x i64 : (i64) -> !llvm.ptr
    llvm.store %pat, %argv : !llvm.ptr, !llvm.ptr
    %a1 = llvm.getelementptr %argv[1] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
    llvm.store %pat, %a1 : !llvm.ptr, !llvm.ptr
    llvm.store %c6, %lens : i64, !llvm.ptr
    %l1 = llvm.getelementptr %lens[1] : (!llvm.ptr) -> !llvm.ptr, i64
    llvm.store %c6, %l1 : i64, !llvm.ptr
    layout.store %c2, %ctx, @shell_ctx::@argc : i64, !llvm.ptr
    layout.store %argv, %ctx, @shell_ctx::@argv : !llvm.ptr, !llvm.ptr
    layout.store %lens, %ctx, @shell_ctx::@lens : !llvm.ptr, !llvm.ptr
    layout.store %pin, %ctx, @shell_ctx::@in : !llvm.ptr, !llvm.ptr
    // The text goes to a SCRIPT session whose sink is pout (freeing the
    // session closes pout's write end).
    %ks = layout.constant @SH_SESSION_SCRIPT
    %sess = llvm.call @sh_session_new(%ks, %pout) : (i64, !llvm.ptr) -> !llvm.ptr
    layout.store %sess, %ctx, @shell_ctx::@session : !llvm.ptr, !llvm.ptr
    layout.store %c1, %ctx, @shell_ctx::@bol : i64, !llvm.ptr
    %st = llvm.call @sh_cmd_grep(%ctx) : (!llvm.ptr) -> i64
    %fl = llvm.call @sh_flush(%ctx) : (!llvm.ptr) -> i64
    %fs = llvm.call @sh_session_free(%sess) : (!llvm.ptr) -> i64
    %out = llvm.call @alloc_zeroed(%pcap) : (i64) -> !llvm.ptr
    %got = scf.while (%g = %c0) : (i64) -> i64 {
      %room = arith.subi %pcap, %g : i64
      %dst = llvm.getelementptr %out[%g] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %r = llvm.call @pipe_read(%pout, %dst, %room) : (!llvm.ptr, !llvm.ptr, i64) -> i64
      %more = arith.cmpi sgt, %r, %c0 : i64
      %g2 = arith.addi %g, %r : i64
      %next = arith.select %more, %g2, %g : i64
      scf.condition(%more) %next : i64
    } do {
    ^bb0(%g: i64):
      scf.yield %g : i64
    }
    llvm.call @pipe_close_read(%pout) : (!llvm.ptr) -> ()
    llvm.call @pipe_close_read(%pin) : (!llvm.ptr) -> ()
    // Expected output: the long line and its newline, nothing else.
    %want = arith.addi %len, %c1 : i64
    %samelen = arith.cmpi eq, %got, %want : i64
    %same = scf.if %samelen -> (i1) {
      %c = llvm.call @memcmp(%out, %in, %want) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    llvm.call @free(%out) : (!llvm.ptr) -> ()
    llvm.call @sh_ctx_free(%ctx) : (!llvm.ptr) -> ()
    llvm.call @free(%in) : (!llvm.ptr) -> ()
    %w12 = arith.ori %w1, %w2 : i64
    %wall = arith.ori %w12, %w3 : i64
    %wok = arith.cmpi eq, %wall, %c0 : i64
    %stok = arith.cmpi eq, %st, %c0 : i64
    %flok = arith.cmpi eq, %fl, %c0 : i64
    %r0 = arith.select %same, %c0, %c4 : i64
    %r1 = arith.select %flok, %r0, %c3 : i64
    %r2 = arith.select %stok, %r1, %c2 : i64
    %r3 = arith.select %wok, %r2, %c1 : i64
    return %r3 : i64
  }
}
