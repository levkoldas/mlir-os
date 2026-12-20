// Command-line parser tests (apps/shellpipe.mlir).
//
//   test_shellpipe_stages  words and stages, blanks around `|`
//   test_shellpipe_quotes  '...', "..." with \" and \\, backslash escapes,
//                          joined quoting, the empty word
//   test_shellpipe_errors  empty stages, open quotes, misplaced `&`,
//                          limits (a 65535-byte line parses); blank lines;
//                          a trailing `&` marks the line background
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global internal constant @l_stages(" echo hi|sha512   abc  |  wc \00")
  llvm.mlir.global internal constant @w_echo("echo\00")
  llvm.mlir.global internal constant @w_hi("hi\00")
  llvm.mlir.global internal constant @w_sha("sha512\00")
  llvm.mlir.global internal constant @w_abc("abc\00")
  llvm.mlir.global internal constant @w_wc("wc\00")
  // a "b c" 'd|e' f\ g "x\"y\\" "" "a"'b'c
  llvm.mlir.global internal constant @l_quotes("a \22b c\22 'd|e' f\5C g \22x\5C\22y\5C\5C\22 \22\22 \22a\22'b'c\00")
  llvm.mlir.global internal constant @w_a("a\00")
  llvm.mlir.global internal constant @w_bc("b c\00")
  llvm.mlir.global internal constant @w_de("d|e\00")
  llvm.mlir.global internal constant @w_fg("f g\00")
  llvm.mlir.global internal constant @w_xy("x\22y\5C\00")
  llvm.mlir.global internal constant @w_empty("\00")
  llvm.mlir.global internal constant @w_abc2("abc\00")
  // Lines that must fail with -EINVAL, NUL-separated, ending with an empty one.
  llvm.mlir.global internal constant @l_inval("a |\00| a\00a || b\00a | | b\00'abc\00\22abc\00a \22b\5C\22\00&\00a & b\00a | &\00a &&\00\00")
  llvm.mlir.global internal constant @l_bg("echo 'a&b' \5C& &  \00")
  llvm.mlir.global internal constant @l_stages9("a|a|a|a|a|a|a|a|a\00")
  llvm.mlir.global internal constant @l_stages8("a|a|a|a|a|a|a|a\00")
  llvm.mlir.global internal constant @l_words17("a a a a a a a a a a a a a a a a a\00")
  llvm.mlir.global internal constant @l_blank(" \09  \00")

  llvm.func @free(!llvm.ptr)
  llvm.func @sp_free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @memset(!llvm.ptr, i8, i64) -> !llvm.ptr
  llvm.func @sp_new() -> !llvm.ptr
  llvm.func @sp_parse(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @sp_argc(!llvm.ptr, i64) -> i64
  llvm.func @sp_argv(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sp_lens(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sp_background(!llvm.ptr) -> i1

  func.func private @parse(%pl: !llvm.ptr, %line: !llvm.ptr) -> i64 {
    %n = llvm.call @strlen(%line) : (!llvm.ptr) -> i64
    %r = llvm.call @sp_parse(%line, %n, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    return %r : i64
  }

  // Word i of stage s equals the NUL-terminated w (length and bytes, and
  // the copy is NUL-terminated).
  func.func private @word_is(%pl: !llvm.ptr, %s: i64, %i: i64, %w: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %nul = arith.constant 0 : i8
    %argv = llvm.call @sp_argv(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %lens = llvm.call @sp_lens(%pl, %s) : (!llvm.ptr, i64) -> !llvm.ptr
    %pp = llvm.getelementptr %argv[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
    %p = llvm.load %pp : !llvm.ptr -> !llvm.ptr
    %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
    %l = llvm.load %lp : !llvm.ptr -> i64
    %wl = llvm.call @strlen(%w) : (!llvm.ptr) -> i64
    %samel = arith.cmpi eq, %l, %wl : i64
    %r = scf.if %samel -> (i1) {
      %c = llvm.call @memcmp(%p, %w, %l) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq = arith.cmpi eq, %c, %z32 : i32
      %ep = llvm.getelementptr %p[%l] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %e = llvm.load %ep : !llvm.ptr -> i8
      %term = arith.cmpi eq, %e, %nul : i8
      %ok = arith.andi %eq, %term : i1
      scf.yield %ok : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_shellpipe_stages() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %pl = llvm.call @sp_new() : () -> !llvm.ptr
    %l = llvm.mlir.addressof @l_stages : !llvm.ptr
    %n = func.call @parse(%pl, %l) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok1 = arith.cmpi eq, %n, %c3 : i64
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %a0 = llvm.call @sp_argc(%pl, %c0) : (!llvm.ptr, i64) -> i64
    %a1 = llvm.call @sp_argc(%pl, %c1) : (!llvm.ptr, i64) -> i64
    %a2 = llvm.call @sp_argc(%pl, %c2) : (!llvm.ptr, i64) -> i64
    %k0 = arith.cmpi eq, %a0, %c2 : i64
    %k1 = arith.cmpi eq, %a1, %c2 : i64
    %k2 = arith.cmpi eq, %a2, %c1 : i64
    %k01 = arith.andi %k0, %k1 : i1
    %ok2 = arith.andi %k01, %k2 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %we = llvm.mlir.addressof @w_echo : !llvm.ptr
    %wh = llvm.mlir.addressof @w_hi : !llvm.ptr
    %ws = llvm.mlir.addressof @w_sha : !llvm.ptr
    %wa = llvm.mlir.addressof @w_abc : !llvm.ptr
    %ww = llvm.mlir.addressof @w_wc : !llvm.ptr
    %b0 = func.call @word_is(%pl, %c0, %c0, %we) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %b1 = func.call @word_is(%pl, %c0, %c1, %wh) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %b2 = func.call @word_is(%pl, %c1, %c0, %ws) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %b3 = func.call @word_is(%pl, %c1, %c1, %wa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %b4 = func.call @word_is(%pl, %c2, %c0, %ww) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
    %x0 = arith.andi %b0, %b1 : i1
    %x1 = arith.andi %x0, %b2 : i1
    %x2 = arith.andi %x1, %b3 : i1
    %ok3 = arith.andi %x2, %b4 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  func.func @test_shellpipe_quotes() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %c7 = arith.constant 7 : i64
    %pl = llvm.call @sp_new() : () -> !llvm.ptr
    %l = llvm.mlir.addressof @l_quotes : !llvm.ptr
    %n = func.call @parse(%pl, %l) : (!llvm.ptr, !llvm.ptr) -> i64
    %argc = llvm.call @sp_argc(%pl, %c0) : (!llvm.ptr, i64) -> i64
    %one = arith.cmpi eq, %n, %c1 : i64
    %seven = arith.cmpi eq, %argc, %c7 : i64
    %ok1 = arith.andi %one, %seven : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %e9 = scf.if %ok1 -> (i64) {
      %wa = llvm.mlir.addressof @w_a : !llvm.ptr
      %wbc = llvm.mlir.addressof @w_bc : !llvm.ptr
      %wde = llvm.mlir.addressof @w_de : !llvm.ptr
      %wfg = llvm.mlir.addressof @w_fg : !llvm.ptr
      %wxy = llvm.mlir.addressof @w_xy : !llvm.ptr
      %wem = llvm.mlir.addressof @w_empty : !llvm.ptr
      %wab = llvm.mlir.addressof @w_abc2 : !llvm.ptr
      %b0 = func.call @word_is(%pl, %c0, %c0, %wa) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b1 = func.call @word_is(%pl, %c0, %c1, %wbc) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b2 = func.call @word_is(%pl, %c0, %c2, %wde) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b3 = func.call @word_is(%pl, %c0, %c3, %wfg) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b4 = func.call @word_is(%pl, %c0, %c4, %wxy) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b5 = func.call @word_is(%pl, %c0, %c5, %wem) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %b6 = func.call @word_is(%pl, %c0, %c6, %wab) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i1
      %c10 = arith.constant 10 : i64
      %c11 = arith.constant 11 : i64
      %c12 = arith.constant 12 : i64
      %c13 = arith.constant 13 : i64
      %c14 = arith.constant 14 : i64
      %c15 = arith.constant 15 : i64
      %c16 = arith.constant 16 : i64
      %f0 = func.call @t_expect(%e1, %b0, %c10) : (i64, i1, i64) -> i64
      %f1 = func.call @t_expect(%f0, %b1, %c11) : (i64, i1, i64) -> i64
      %f2 = func.call @t_expect(%f1, %b2, %c12) : (i64, i1, i64) -> i64
      %f3 = func.call @t_expect(%f2, %b3, %c13) : (i64, i1, i64) -> i64
      %f4 = func.call @t_expect(%f3, %b4, %c14) : (i64, i1, i64) -> i64
      %f5 = func.call @t_expect(%f4, %b5, %c15) : (i64, i1, i64) -> i64
      %f6 = func.call @t_expect(%f5, %b6, %c16) : (i64, i1, i64) -> i64
      scf.yield %f6 : i64
    } else {
      scf.yield %e1 : i64
    }
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    return %e9 : i64
  }

  func.func @test_shellpipe_errors() -> i64 attributes {test.pure} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c256 = arith.constant 256 : i64
    %einval = arith.constant -22 : i64
    %e2big = arith.constant -7 : i64
    %pl = llvm.call @sp_new() : () -> !llvm.ptr
    %bad = llvm.mlir.addressof @l_inval : !llvm.ptr
    %w:3 = scf.while (%p = %bad, %e = %c0, %k = %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %more = arith.cmpi ne, %l, %c0 : i64
      scf.condition(%more) %p, %e, %k : !llvm.ptr, i64, i64
    } do {
    ^bb0(%p2: !llvm.ptr, %e2: i64, %k2: i64):
      %l = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
      %r = llvm.call @sp_parse(%p2, %l, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %ok = arith.cmpi eq, %r, %einval : i64
      %c100 = arith.constant 100 : i64
      %code = arith.addi %c100, %k2 : i64
      %e3 = func.call @t_expect(%e2, %ok, %code) : (i64, i1, i64) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %next = llvm.getelementptr %p2[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %next, %e3, %k3 : !llvm.ptr, i64, i64
    }
    %s9 = llvm.mlir.addressof @l_stages9 : !llvm.ptr
    %r9 = func.call @parse(%pl, %s9) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok9 = arith.cmpi eq, %r9, %e2big : i64
    %e1 = func.call @t_expect(%w#1, %ok9, %c1) : (i64, i1, i64) -> i64
    %s8 = llvm.mlir.addressof @l_stages8 : !llvm.ptr
    %r8 = func.call @parse(%pl, %s8) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok8 = arith.cmpi eq, %r8, %c8 : i64
    %e2 = func.call @t_expect(%e1, %ok8, %c2) : (i64, i1, i64) -> i64
    %s17 = llvm.mlir.addressof @l_words17 : !llvm.ptr
    %r17 = func.call @parse(%pl, %s17) : (!llvm.ptr, !llvm.ptr) -> i64
    %ok17 = arith.cmpi eq, %r17, %e2big : i64
    %e3 = func.call @t_expect(%e2, %ok17, %c3) : (i64, i1, i64) -> i64
    // 65536 bytes of 'a': over the 65535-byte line limit; 65535 parse.
    %c65536 = arith.constant 65536 : i64
    %long = llvm.call @alloc(%c65536) : (i64) -> !llvm.ptr
    %ca = arith.constant 97 : i8
    %m = llvm.call @memset(%long, %ca, %c65536) : (!llvm.ptr, i8, i64) -> !llvm.ptr
    %rl = llvm.call @sp_parse(%long, %c65536, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %okl = arith.cmpi eq, %rl, %e2big : i64
    %e4 = func.call @t_expect(%e3, %okl, %c4) : (i64, i1, i64) -> i64
    %c65535 = arith.constant 65535 : i64
    %rl2 = llvm.call @sp_parse(%long, %c65535, %pl) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %lens = llvm.call @sp_lens(%pl, %c0) : (!llvm.ptr, i64) -> !llvm.ptr
    %wl = llvm.load %lens : !llvm.ptr -> i64
    %okl2a = arith.cmpi eq, %rl2, %c1 : i64
    %okl2b = arith.cmpi eq, %wl, %c65535 : i64
    %okl2 = arith.andi %okl2a, %okl2b : i1
    %c6 = arith.constant 6 : i64
    %e5 = func.call @t_expect(%e4, %okl2, %c6) : (i64, i1, i64) -> i64
    llvm.call @free(%long) : (!llvm.ptr) -> ()
    %sb = llvm.mlir.addressof @l_blank : !llvm.ptr
    %rb = func.call @parse(%pl, %sb) : (!llvm.ptr, !llvm.ptr) -> i64
    %okb0 = arith.cmpi eq, %rb, %c0 : i64
    %bgb = llvm.call @sp_background(%pl) : (!llvm.ptr) -> i1
    %t = arith.constant true
    %fgb = arith.xori %bgb, %t : i1
    %okb = arith.andi %okb0, %fgb : i1
    %e6a = func.call @t_expect(%e5, %okb, %c5) : (i64, i1, i64) -> i64
    // "echo 'a&b' \& &": three words (the quoted and escaped & are text),
    // background.
    %slb = llvm.mlir.addressof @l_bg : !llvm.ptr
    %rbg = func.call @parse(%pl, %slb) : (!llvm.ptr, !llvm.ptr) -> i64
    %bg = llvm.call @sp_background(%pl) : (!llvm.ptr) -> i1
    %argc = llvm.call @sp_argc(%pl, %c0) : (!llvm.ptr, i64) -> i64
    %okg1 = arith.cmpi eq, %rbg, %c1 : i64
    %okg2 = arith.cmpi eq, %argc, %c3 : i64
    %okg3 = arith.andi %okg1, %okg2 : i1
    %okg = arith.andi %okg3, %bg : i1
    %c7 = arith.constant 7 : i64
    %e6 = func.call @t_expect(%e6a, %okg, %c7) : (i64, i1, i64) -> i64
    llvm.call @sp_free(%pl) : (!llvm.ptr) -> ()
    return %e6 : i64
  }
}
