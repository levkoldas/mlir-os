// Shell tests: the generated command hash and whole command lines run
// in shell sessions with the last stage's output captured in a pipe
// (test/lib/shell.mlir).
//
//   test_shell_mph       sh_cmd_lookup finds every command of the table at
//                        its index and rejects unknown names (prefixes,
//                        extensions, same length, case, empty)
//   test_shell_mph_bench sh_cmd_lookup throughput: 5 passes, each 20000
//                        rounds over every command name (hits) and over
//                        the rejected names below (misses); prints
//                        "shmph: hit <h> miss <m> (ns/lookup x100)" per
//                        pass and checks the sums of the returned indices
//   test_shell_pipeline  single commands and pipelines of 2 and 3 stages
//                        (echo, help, grep, head, wc), an unknown command
//                        (127, nothing runs) and a parse error (2), their
//                        errors in the session's text
//   test_shell_epipe     `rng 4096 | head 1`: head stops after one line
//                        while rng still has more than the pipe holds; rng
//                        gets -EPIPE and the pipeline completes
//   test_shell_parse_u64 decimal, 0x hex, overflow and junk
//   test_shell_args      a stage's words through sh_arg / sh_arglen /
//                        sh_arg_u64 / sh_arg_word: past argc a word is ""
//                        (length 0, a number -EINVAL), also at index 16
//                        just past a full 16-word stage; sh_errname names
//                        every Linux errno it is asked for (EPROTO,
//                        EOPNOTSUPP, EHWPOISON) and nothing else (0, 41,
//                        134, positive values)
module {
  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  // Rejected names, NUL-separated, ending with an empty name.
  llvm.mlir.global internal constant @bad_names("hel\00helpx\00HELP\00obj2\00pz\00wd\00ob\00poweroffx\00zzzzzzzz\00 help\00\00")
  llvm.mlir.global internal constant @mb0("shmph: hit \00")
  llvm.mlir.global internal constant @mb1(" miss \00")
  llvm.mlir.global internal constant @mb2(" (ns/lookup x100)\0A\00")
  llvm.func @monotonic_ns() -> i64
  llvm.func @alloc_zeroed(i64) -> !llvm.ptr
  llvm.func @sh_arg(!llvm.ptr, i64) -> !llvm.ptr
  llvm.func @sh_arglen(!llvm.ptr, i64) -> i64
  llvm.func @sh_errname(i64) -> !llvm.ptr
  func.func private @sh_arg_u64(!llvm.ptr, i64) -> (i64, i64)
  func.func private @sh_arg_word(!llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.mlir.global internal constant @a_words("cmd\00on\00off\00\00")
  llvm.mlir.global internal constant @a_num("0x2a\00")
  llvm.mlir.global internal constant @a_off("off\00")
  llvm.mlir.global internal constant @e_proto("EPROTO\00")
  llvm.mlir.global internal constant @e_opnotsupp("EOPNOTSUPP\00")
  llvm.mlir.global internal constant @e_hwpoison("EHWPOISON\00")
  llvm.func @puts(!llvm.ptr)
  llvm.func @putu64(i64)

  llvm.mlir.global internal constant @l_echo("echo  hello   world\00")
  llvm.mlir.global internal constant @o_echo("hello world\0A\00")
  llvm.mlir.global internal constant @l_wc3("echo hello world | grep world | wc\00")
  llvm.mlir.global internal constant @o_wc3("1 2 12\0A\00")
  llvm.mlir.global internal constant @l_nomatch("echo hello | grep xyz\00")
  llvm.mlir.global internal constant @o_empty("\00")
  llvm.mlir.global internal constant @l_helpobj("help | grep poweroff\00")
  llvm.mlir.global internal constant @o_helpobj("poweroff  SCMI system shutdown, else ACPI soft-off (S5)\0A\00")
  llvm.mlir.global internal constant @l_head("help | head 2 | wc\00")
  llvm.mlir.global internal constant @o_head("2 13 101\0A\00")
  llvm.mlir.global internal constant @l_helpwc("help | grep poweroff | wc\00")
  llvm.mlir.global internal constant @o_helpwc("1 8 56\0A\00")
  llvm.mlir.global internal constant @l_quoted("echo 'a | b' \22c\22 | grep '|'\00")
  llvm.mlir.global internal constant @o_quoted("a | b c\0A\00")
  llvm.mlir.global internal constant @l_unknown("echo x | nosuchcmd\00")
  llvm.mlir.global internal constant @l_badparse("echo 'open\00")
  llvm.mlir.global internal constant @o_unknown("nosuchcmd: command not found\0A\00")
  llvm.mlir.global internal constant @o_badparse("sh: bad command line: EINVAL\0A\00")
  llvm.mlir.global internal constant @l_empty("   \00")
  llvm.mlir.global internal constant @l_rng("rng 4096 | head 1\00")

  llvm.mlir.global internal constant @n_dec("18446744073709551615\00")
  llvm.mlir.global internal constant @n_over("18446744073709551616\00")
  llvm.mlir.global internal constant @n_hex("0x00ff00000000002A\00")
  llvm.mlir.global internal constant @n_hexover("0x10000000000000000\00")
  llvm.mlir.global internal constant @n_junk("12a\00")
  llvm.mlir.global internal constant @n_bare("0x\00")

  llvm.func @alloc(i64) -> !llvm.ptr
  llvm.func @free(!llvm.ptr)
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @sh_cmd_lookup(!llvm.ptr, i64) -> i64
  llvm.func @sh_parse_u64(!llvm.ptr, i64, !llvm.ptr) -> i64
  func.func private @t_sh_capture(!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
  func.func private @t_sh_expect(!llvm.ptr, i64, !llvm.ptr) -> i1

  func.func @test_shell_mph() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %cm1 = arith.constant -1 : i64
    %cg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    // At least the commands the pipelines below use; the exact set comes
    // from guest/apps/commands.txt and grows with it.
    %ncmds = arith.constant 13 : i64
    %count = arith.cmpi uge, %n, %ncmds : i64
    %e0 = func.call @t_expect(%c0, %count, %c1) : (i64, i1, i64) -> i64
    %e1 = scf.for %i = %c0 to %n step %c1 iter_args(%e = %e0) -> (i64) : i64 {
      %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %len = llvm.load %lp : !llvm.ptr -> i64
      %k = llvm.call @sh_cmd_lookup(%name, %len) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %k, %i : i64
      %c100 = arith.constant 100 : i64
      %code = arith.addi %c100, %i : i64
      %e2 = func.call @t_expect(%e, %ok, %code) : (i64, i1, i64) -> i64
      scf.yield %e2 : i64
    }
    // Rejections: walk the NUL-separated list up to its empty name, then
    // look the empty name up too.
    %bad = llvm.mlir.addressof @bad_names : !llvm.ptr
    %w:3 = scf.while (%p = %bad, %e = %e1, %k = %c0) : (!llvm.ptr, i64, i64) -> (!llvm.ptr, i64, i64) {
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %more = arith.cmpi ne, %l, %c0 : i64
      scf.condition(%more) %p, %e, %k : !llvm.ptr, i64, i64
    } do {
    ^bb0(%p2: !llvm.ptr, %e2: i64, %k2: i64):
      %l = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
      %r = llvm.call @sh_cmd_lookup(%p2, %l) : (!llvm.ptr, i64) -> i64
      %ok = arith.cmpi eq, %r, %cm1 : i64
      %c200 = arith.constant 200 : i64
      %code = arith.addi %c200, %k2 : i64
      %e3 = func.call @t_expect(%e2, %ok, %code) : (i64, i1, i64) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %next = llvm.getelementptr %p2[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %next, %e3, %k3 : !llvm.ptr, i64, i64
    }
    %re = llvm.call @sh_cmd_lookup(%w#0, %c0) : (!llvm.ptr, i64) -> i64
    %okempty = arith.cmpi eq, %re, %cm1 : i64
    %c299 = arith.constant 299 : i64
    %e4 = func.call @t_expect(%w#1, %okempty, %c299) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  // One timed pass: `reps` rounds of sh_cmd_lookup over the m words
  // (pointers ws, lengths ls); returns (elapsed ns, sum of the results).
  func.func private @mph_pass(%ws: !llvm.ptr, %ls: !llvm.ptr, %m: i64, %reps: i64) -> (i64, i64) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %t0 = llvm.call @monotonic_ns() : () -> i64
    %s = scf.for %r = %c0 to %reps step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %s2 = scf.for %j = %c0 to %m step %c1 iter_args(%b = %a) -> (i64) : i64 {
        %wp = llvm.getelementptr %ws[%j] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
        %w = llvm.load %wp : !llvm.ptr -> !llvm.ptr
        %lp = llvm.getelementptr %ls[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %l = llvm.load %lp : !llvm.ptr -> i64
        %k = llvm.call @sh_cmd_lookup(%w, %l) : (!llvm.ptr, i64) -> i64
        %b2 = arith.addi %b, %k : i64
        scf.yield %b2 : i64
      }
      scf.yield %s2 : i64
    }
    %t1 = llvm.call @monotonic_ns() : () -> i64
    %d = arith.subi %t1, %t0 : i64
    return %d, %s : i64, i64
  }

  func.func @test_shell_mph_bench() -> i64 attributes {test.cases = "base"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c5 = arith.constant 5 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %c100 = arith.constant 100 : i64
    %reps = arith.constant 20000 : i64
    %cg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %n = llvm.load %cg : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %nb = arith.muli %n, %c8 : i64
    %hw = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    %hl = llvm.call @alloc(%nb) : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %n step %c1 : i64 {
      %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %lp = llvm.getelementptr %tbl[%i, 1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %len = llvm.load %lp : !llvm.ptr -> i64
      %wp = llvm.getelementptr %hw[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %name, %wp : !llvm.ptr, !llvm.ptr
      %wl = llvm.getelementptr %hl[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %len, %wl : i64, !llvm.ptr
    }
    // The rejected names, the final empty one included (at most 16).
    %mw = llvm.alloca %c16 x !llvm.ptr : (i64) -> !llvm.ptr
    %ml = llvm.alloca %c16 x i64 : (i64) -> !llvm.ptr
    %bad = llvm.mlir.addressof @bad_names : !llvm.ptr
    %bw:2 = scf.while (%p = %bad, %k = %c0) : (!llvm.ptr, i64) -> (!llvm.ptr, i64) {
      %l = llvm.call @strlen(%p) : (!llvm.ptr) -> i64
      %wp = llvm.getelementptr %mw[%k] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %p, %wp : !llvm.ptr, !llvm.ptr
      %wl = llvm.getelementptr %ml[%k] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %l, %wl : i64, !llvm.ptr
      %more = arith.cmpi ne, %l, %c0 : i64
      scf.condition(%more) %p, %k : !llvm.ptr, i64
    } do {
    ^bb0(%p2: !llvm.ptr, %k2: i64):
      %l = llvm.call @strlen(%p2) : (!llvm.ptr) -> i64
      %l1 = arith.addi %l, %c1 : i64
      %next = llvm.getelementptr %p2[%l1] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %k3 = arith.addi %k2, %c1 : i64
      scf.yield %next, %k3 : !llvm.ptr, i64
    }
    %m = arith.addi %bw#1, %c1 : i64
    // Expected sums per pass: reps * n (n - 1) / 2 hits, -reps * m misses.
    %n1 = arith.subi %n, %c1 : i64
    %tri = arith.muli %n, %n1 : i64
    %half = arith.divui %tri, %c2 : i64
    %hsum = arith.muli %half, %reps : i64
    %mneg = arith.subi %c0, %m : i64
    %msum = arith.muli %mneg, %reps : i64
    %hops = arith.muli %n, %reps : i64
    %mops = arith.muli %m, %reps : i64
    %e = scf.for %q = %c0 to %c5 step %c1 iter_args(%e0 = %c0) -> (i64) : i64 {
      %h:2 = func.call @mph_pass(%hw, %hl, %n, %reps) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %x:2 = func.call @mph_pass(%mw, %ml, %m, %reps) : (!llvm.ptr, !llvm.ptr, i64, i64) -> (i64, i64)
      %h100 = arith.muli %h#0, %c100 : i64
      %hns = arith.divui %h100, %hops : i64
      %x100 = arith.muli %x#0, %c100 : i64
      %xns = arith.divui %x100, %mops : i64
      %s0 = llvm.mlir.addressof @mb0 : !llvm.ptr
      llvm.call @puts(%s0) : (!llvm.ptr) -> ()
      llvm.call @putu64(%hns) : (i64) -> ()
      %s1 = llvm.mlir.addressof @mb1 : !llvm.ptr
      llvm.call @puts(%s1) : (!llvm.ptr) -> ()
      llvm.call @putu64(%xns) : (i64) -> ()
      %s2 = llvm.mlir.addressof @mb2 : !llvm.ptr
      llvm.call @puts(%s2) : (!llvm.ptr) -> ()
      %okh = arith.cmpi eq, %h#1, %hsum : i64
      %okx = arith.cmpi eq, %x#1, %msum : i64
      %ok = arith.andi %okh, %okx : i1
      %e1 = func.call @t_expect(%e0, %ok, %c1) : (i64, i1, i64) -> i64
      scf.yield %e1 : i64
    }
    llvm.call @free(%hw) : (!llvm.ptr) -> ()
    llvm.call @free(%hl) : (!llvm.ptr) -> ()
    return %e : i64
  }

  func.func @test_shell_pipeline() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c127 = arith.constant 127 : i64
    %l1 = llvm.mlir.addressof @l_echo : !llvm.ptr
    %o1 = llvm.mlir.addressof @o_echo : !llvm.ptr
    %ok1 = func.call @t_sh_expect(%l1, %c0, %o1) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @l_wc3 : !llvm.ptr
    %o2 = llvm.mlir.addressof @o_wc3 : !llvm.ptr
    %ok2 = func.call @t_sh_expect(%l2, %c0, %o2) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @l_nomatch : !llvm.ptr
    %oe = llvm.mlir.addressof @o_empty : !llvm.ptr
    %ok3 = func.call @t_sh_expect(%l3, %c1, %oe) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c3 = arith.constant 3 : i64
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @l_helpobj : !llvm.ptr
    %o4 = llvm.mlir.addressof @o_helpobj : !llvm.ptr
    %ok4 = func.call @t_sh_expect(%l4, %c0, %o4) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c4 = arith.constant 4 : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %l5 = llvm.mlir.addressof @l_head : !llvm.ptr
    %o5 = llvm.mlir.addressof @o_head : !llvm.ptr
    %ok5 = func.call @t_sh_expect(%l5, %c0, %o5) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c5 = arith.constant 5 : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %l6 = llvm.mlir.addressof @l_helpwc : !llvm.ptr
    %o6 = llvm.mlir.addressof @o_helpwc : !llvm.ptr
    %ok6 = func.call @t_sh_expect(%l6, %c0, %o6) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c6 = arith.constant 6 : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    %l7 = llvm.mlir.addressof @l_quoted : !llvm.ptr
    %o7 = llvm.mlir.addressof @o_quoted : !llvm.ptr
    %ok7 = func.call @t_sh_expect(%l7, %c0, %o7) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c7 = arith.constant 7 : i64
    %e7 = func.call @t_expect(%e6, %ok7, %c7) : (i64, i1, i64) -> i64
    %l8 = llvm.mlir.addressof @l_unknown : !llvm.ptr
    %o8 = llvm.mlir.addressof @o_unknown : !llvm.ptr
    %ok8 = func.call @t_sh_expect(%l8, %c127, %o8) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c8 = arith.constant 8 : i64
    %e8 = func.call @t_expect(%e7, %ok8, %c8) : (i64, i1, i64) -> i64
    %l9 = llvm.mlir.addressof @l_badparse : !llvm.ptr
    %o9 = llvm.mlir.addressof @o_badparse : !llvm.ptr
    %ok9 = func.call @t_sh_expect(%l9, %c2, %o9) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c9 = arith.constant 9 : i64
    %e9 = func.call @t_expect(%e8, %ok9, %c9) : (i64, i1, i64) -> i64
    %l10 = llvm.mlir.addressof @l_empty : !llvm.ptr
    %ok10 = func.call @t_sh_expect(%l10, %c0, %oe) : (!llvm.ptr, i64, !llvm.ptr) -> i1
    %c10 = arith.constant 10 : i64
    %e10 = func.call @t_expect(%e9, %ok10, %c10) : (i64, i1, i64) -> i64
    return %e10 : i64
  }

  func.func @test_shell_epipe() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c64 = arith.constant 64 : i64
    %c65 = arith.constant 65 : i64
    %cap = arith.constant 8192 : i64
    %nl = arith.constant 10 : i8
    %l = llvm.mlir.addressof @l_rng : !llvm.ptr
    %buf = llvm.call @alloc(%cap) : (i64) -> !llvm.ptr
    %r:2 = func.call @t_sh_capture(%l, %buf, %cap) : (!llvm.ptr, !llvm.ptr, i64) -> (i64, i64)
    %st0 = arith.cmpi eq, %r#0, %c0 : i64
    %e1 = func.call @t_expect(%c0, %st0, %c1) : (i64, i1, i64) -> i64
    %len = arith.cmpi eq, %r#1, %c65 : i64
    %e2 = func.call @t_expect(%e1, %len, %c2) : (i64, i1, i64) -> i64
    %e3 = scf.if %len -> (i64) {
      // 64 lowercase hex digits and a newline.
      %d0 = arith.constant 48 : i8
      %d9 = arith.constant 57 : i8
      %la = arith.constant 97 : i8
      %lf = arith.constant 102 : i8
      %hex = scf.for %i = %c0 to %c64 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
        %p = llvm.getelementptr %buf[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i8
        %b = llvm.load %p : !llvm.ptr -> i8
        %g0 = arith.cmpi uge, %b, %d0 : i8
        %g1 = arith.cmpi ule, %b, %d9 : i8
        %g2 = arith.cmpi uge, %b, %la : i8
        %g3 = arith.cmpi ule, %b, %lf : i8
        %dig = arith.andi %g0, %g1 : i1
        %let = arith.andi %g2, %g3 : i1
        %okc = arith.ori %dig, %let : i1
        %inc = arith.select %okc, %c0, %c1 : i64
        %a2 = arith.addi %a, %inc : i64
        scf.yield %a2 : i64
      }
      %lp = llvm.getelementptr %buf[%c64] : (!llvm.ptr, i64) -> !llvm.ptr, i8
      %lb = llvm.load %lp : !llvm.ptr -> i8
      %endnl = arith.cmpi eq, %lb, %nl : i8
      %allhex = arith.cmpi eq, %hex, %c0 : i64
      %good = arith.andi %endnl, %allhex : i1
      %e = func.call @t_expect(%e2, %good, %c3) : (i64, i1, i64) -> i64
      scf.yield %e : i64
    } else {
      scf.yield %e2 : i64
    }
    llvm.call @free(%buf) : (!llvm.ptr) -> ()
    return %e3 : i64
  }

  // (parse result, value) of a NUL-terminated string.
  func.func private @num(%s: !llvm.ptr) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %v = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    llvm.store %c0, %v : i64, !llvm.ptr
    %n = llvm.call @strlen(%s) : (!llvm.ptr) -> i64
    %e = llvm.call @sh_parse_u64(%s, %n, %v) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %x = llvm.load %v : !llvm.ptr -> i64
    return %e, %x : i64, i64
  }

  func.func @test_shell_parse_u64() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c6 = arith.constant 6 : i64
    %einval = arith.constant -22 : i64
    %max = arith.constant -1 : i64
    %hexv = arith.constant 71776119061217322 : i64
    %s1 = llvm.mlir.addressof @n_dec : !llvm.ptr
    %r1:2 = func.call @num(%s1) : (!llvm.ptr) -> (i64, i64)
    %a1 = arith.cmpi eq, %r1#0, %c0 : i64
    %b1 = arith.cmpi eq, %r1#1, %max : i64
    %ok1 = arith.andi %a1, %b1 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %s2 = llvm.mlir.addressof @n_over : !llvm.ptr
    %r2:2 = func.call @num(%s2) : (!llvm.ptr) -> (i64, i64)
    %ok2 = arith.cmpi eq, %r2#0, %einval : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %s3 = llvm.mlir.addressof @n_hex : !llvm.ptr
    %r3:2 = func.call @num(%s3) : (!llvm.ptr) -> (i64, i64)
    %a3 = arith.cmpi eq, %r3#0, %c0 : i64
    %b3 = arith.cmpi eq, %r3#1, %hexv : i64
    %ok3 = arith.andi %a3, %b3 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %s4 = llvm.mlir.addressof @n_hexover : !llvm.ptr
    %r4:2 = func.call @num(%s4) : (!llvm.ptr) -> (i64, i64)
    %ok4 = arith.cmpi eq, %r4#0, %einval : i64
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    %s5 = llvm.mlir.addressof @n_junk : !llvm.ptr
    %r5:2 = func.call @num(%s5) : (!llvm.ptr) -> (i64, i64)
    %ok5 = arith.cmpi eq, %r5#0, %einval : i64
    %e5 = func.call @t_expect(%e4, %ok5, %c5) : (i64, i1, i64) -> i64
    %s6 = llvm.mlir.addressof @n_bare : !llvm.ptr
    %r6:2 = func.call @num(%s6) : (!llvm.ptr) -> (i64, i64)
    %ok6 = arith.cmpi eq, %r6#0, %einval : i64
    %e6 = func.call @t_expect(%e5, %ok6, %c6) : (i64, i1, i64) -> i64
    return %e6 : i64
  }

  // errno's name is the NUL-terminated want.
  func.func private @named(%err: i64, %want: !llvm.ptr) -> i1 {
    %z32 = arith.constant 0 : i32
    %null = llvm.mlir.zero : !llvm.ptr
    %n = llvm.call @sh_errname(%err) : (i64) -> !llvm.ptr
    %has = llvm.icmp "ne" %n, %null : !llvm.ptr
    %r = scf.if %has -> (i1) {
      %ln = llvm.call @strlen(%n) : (!llvm.ptr) -> i64
      %lw = llvm.call @strlen(%want) : (!llvm.ptr) -> i64
      %ll = arith.cmpi eq, %ln, %lw : i64
      %c = llvm.call @memcmp(%n, %want, %lw) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %eq0 = arith.cmpi eq, %c, %z32 : i32
      %eq = arith.andi %ll, %eq0 : i1
      scf.yield %eq : i1
    } else {
      %f = arith.constant false
      scf.yield %f : i1
    }
    return %r : i1
  }

  func.func @test_shell_args() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c42 = arith.constant 42 : i64
    %cm1 = arith.constant -1 : i64
    %einval = arith.constant -22 : i64
    %z8 = arith.constant 0 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    // A full stage: 16 words "cmd 0x2a off off ... off", its arrays laid
    // out as the parser lays them out (argv[16] then len[16]), so reading
    // either array at 16 would read the other one.
    %size = layout.size @shell_ctx
    %ctx = llvm.call @alloc_zeroed(%size) : (i64) -> !llvm.ptr
    %c256 = arith.constant 256 : i64
    %arrays = llvm.call @alloc_zeroed(%c256) : (i64) -> !llvm.ptr
    %lens = llvm.getelementptr %arrays[16] : (!llvm.ptr) -> !llvm.ptr, i64
    %wcmd = llvm.mlir.addressof @a_words : !llvm.ptr
    %wnum = llvm.mlir.addressof @a_num : !llvm.ptr
    %woff = llvm.mlir.addressof @a_off : !llvm.ptr
    scf.for %i = %c0 to %c16 step %c1 : i64 {
      %first = arith.cmpi eq, %i, %c0 : i64
      %second = arith.cmpi eq, %i, %c1 : i64
      %w0 = arith.select %second, %wnum, %woff : !llvm.ptr
      %w = arith.select %first, %wcmd, %w0 : !llvm.ptr
      %l0 = arith.select %second, %c4, %c3 : i64
      %l = arith.select %first, %c3, %l0 : i64
      %ap = llvm.getelementptr %arrays[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr
      llvm.store %w, %ap : !llvm.ptr, !llvm.ptr
      %lp = llvm.getelementptr %lens[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %l, %lp : i64, !llvm.ptr
    }
    layout.store %c16, %ctx, @shell_ctx::@argc : i64, !llvm.ptr
    layout.store %arrays, %ctx, @shell_ctx::@argv : !llvm.ptr, !llvm.ptr
    layout.store %lens, %ctx, @shell_ctx::@lens : !llvm.ptr, !llvm.ptr
    // In range.
    %n1:2 = func.call @sh_arg_u64(%ctx, %c1) : (!llvm.ptr, i64) -> (i64, i64)
    %a1 = arith.cmpi eq, %n1#0, %c42 : i64
    %b1 = arith.cmpi eq, %n1#1, %c0 : i64
    %k15 = func.call @sh_arg_word(%ctx, %c5, %wcmd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %d1 = arith.cmpi eq, %k15, %c2 : i64
    %ab1 = arith.andi %a1, %b1 : i1
    %ok1 = arith.andi %ab1, %d1 : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Word 16, just past the stage: "", 0, -EINVAL, -1.
    %p16 = llvm.call @sh_arg(%ctx, %c16) : (!llvm.ptr, i64) -> !llvm.ptr
    %nn = llvm.icmp "ne" %p16, %null : !llvm.ptr
    %b16 = scf.if %nn -> (i8) {
      %b = llvm.load %p16 : !llvm.ptr -> i8
      scf.yield %b : i8
    } else {
      %bad = arith.constant 1 : i8
      scf.yield %bad : i8
    }
    %empty = arith.cmpi eq, %b16, %z8 : i8
    %l16 = llvm.call @sh_arglen(%ctx, %c16) : (!llvm.ptr, i64) -> i64
    %zl = arith.cmpi eq, %l16, %c0 : i64
    %n16:2 = func.call @sh_arg_u64(%ctx, %c16) : (!llvm.ptr, i64) -> (i64, i64)
    %inv = arith.cmpi eq, %n16#1, %einval : i64
    %w16 = func.call @sh_arg_word(%ctx, %c16, %wcmd) : (!llvm.ptr, i64, !llvm.ptr) -> i64
    %nw = arith.cmpi eq, %w16, %cm1 : i64
    %ok2a = arith.andi %nn, %empty : i1
    %ok2b = arith.andi %zl, %inv : i1
    %ok2c = arith.andi %ok2a, %ok2b : i1
    %ok2 = arith.andi %ok2c, %nw : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    llvm.call @free(%arrays) : (!llvm.ptr) -> ()
    llvm.call @free(%ctx) : (!llvm.ptr) -> ()
    // errno names.
    %m71 = arith.constant -71 : i64
    %m95 = arith.constant -95 : i64
    %m133 = arith.constant -133 : i64
    %ep = llvm.mlir.addressof @e_proto : !llvm.ptr
    %eo = llvm.mlir.addressof @e_opnotsupp : !llvm.ptr
    %eh = llvm.mlir.addressof @e_hwpoison : !llvm.ptr
    %x1 = func.call @named(%m71, %ep) : (i64, !llvm.ptr) -> i1
    %x2 = func.call @named(%m95, %eo) : (i64, !llvm.ptr) -> i1
    %x3 = func.call @named(%m133, %eh) : (i64, !llvm.ptr) -> i1
    %x12 = arith.andi %x1, %x2 : i1
    %ok3 = arith.andi %x12, %x3 : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %m41 = arith.constant -41 : i64
    %m134 = arith.constant -134 : i64
    %u0 = llvm.call @sh_errname(%c0) : (i64) -> !llvm.ptr
    %u1 = llvm.call @sh_errname(%m41) : (i64) -> !llvm.ptr
    %u2 = llvm.call @sh_errname(%m134) : (i64) -> !llvm.ptr
    %u3 = llvm.call @sh_errname(%c5) : (i64) -> !llvm.ptr
    %v0 = llvm.icmp "eq" %u0, %null : !llvm.ptr
    %v1 = llvm.icmp "eq" %u1, %null : !llvm.ptr
    %v2 = llvm.icmp "eq" %u2, %null : !llvm.ptr
    %v3 = llvm.icmp "eq" %u3, %null : !llvm.ptr
    %v01 = arith.andi %v0, %v1 : i1
    %v23 = arith.andi %v2, %v3 : i1
    %ok4 = arith.andi %v01, %v23 : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }
}
