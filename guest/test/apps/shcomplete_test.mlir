// Tab completion (apps/shcomplete.mlir).
//
//   test_complete_word   the word before the cursor and its kind: command
//                        position at the line start and after `|`, an
//                        argument elsewhere (also an empty one)
//   test_complete_query  "h" streams exactly the commands starting with
//                        'h' (as many as the registry has); "" streams the
//                        first three of all commands, then the reader
//                        closes and the query task stops (it is joined)
//   test_complete_objects  object ids: a word of "0x" and hex digits
//                        streams exactly the store's ids whose hex starts
//                        with them (checked against a walk of every id),
//                        "0x" every id, and a word no id can start with
//                        ("q", "0xg") none
module {
  llvm.mlir.global external constant @sh_cmd_table() : !llvm.array<0 x struct<(ptr, i64, ptr, ptr)>>
  llvm.mlir.global external constant @sh_cmd_count() : i64
  llvm.mlir.global internal constant @l_his("his\00")
  llvm.mlir.global internal constant @l_pipe("echo a | gr\00")
  llvm.mlir.global internal constant @l_obj("obj read 0x\00")
  llvm.mlir.global internal constant @l_blank("echo  \00")
  llvm.mlir.global internal constant @w_h("h")
  llvm.mlir.global internal constant @w_q("q")
  llvm.mlir.global internal constant @w_0xg("0xg")
  llvm.mlir.global internal constant @m_nostore("no default store\00")

  func.func private @t_expect(i64, i1, i64) -> i64
  llvm.func @strlen(!llvm.ptr) -> i64
  llvm.func @pipe_get(!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
  llvm.func @pipe_close_read(!llvm.ptr)
  llvm.func @sh_complete_word(!llvm.ptr, i64, i64, !llvm.ptr) -> i64
  llvm.func @sh_complete_start(i64, !llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
  llvm.func @t_skip(!llvm.ptr) -> i64
  llvm.func @memcmp(!llvm.ptr, !llvm.ptr, i64) -> i32
  llvm.func @fmt_u64(!llvm.ptr, i64, i64, i64) -> i64
  llvm.func @store_default() -> !llvm.ptr
  llvm.func @obj_create(!llvm.ptr, i64, !llvm.ptr, i64) -> i64
  llvm.func @obj_delete(!llvm.ptr, i64) -> i64
  llvm.func @obj_next(!llvm.ptr, i64, !llvm.ptr) -> i64

  // (kind, start) for the whole NUL-terminated line, cursor at its end.
  func.func private @word(%l: !llvm.ptr) -> (i64, i64) {
    %c1 = arith.constant 1 : i64
    %n = llvm.call @strlen(%l) : (!llvm.ptr) -> i64
    %sp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %k = llvm.call @sh_complete_word(%l, %n, %n, %sp) : (!llvm.ptr, i64, i64, !llvm.ptr) -> i64
    %s = llvm.load %sp : !llvm.ptr -> i64
    return %k, %s : i64, i64
  }

  func.func private @is(%k: i64, %s: i64, %wk: i64, %ws: i64) -> i1 {
    %a = arith.cmpi eq, %k, %wk : i64
    %b = arith.cmpi eq, %s, %ws : i64
    %r = arith.andi %a, %b : i1
    return %r : i1
  }

  func.func @test_complete_word() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c6 = arith.constant 6 : i64
    %c9 = arith.constant 9 : i64
    %l1 = llvm.mlir.addressof @l_his : !llvm.ptr
    %r1:2 = func.call @word(%l1) : (!llvm.ptr) -> (i64, i64)
    %ok1 = func.call @is(%r1#0, %r1#1, %c0, %c0) : (i64, i64, i64, i64) -> i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    %l2 = llvm.mlir.addressof @l_pipe : !llvm.ptr
    %r2:2 = func.call @word(%l2) : (!llvm.ptr) -> (i64, i64)
    %ok2 = func.call @is(%r2#0, %r2#1, %c0, %c9) : (i64, i64, i64, i64) -> i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    %l3 = llvm.mlir.addressof @l_obj : !llvm.ptr
    %r3:2 = func.call @word(%l3) : (!llvm.ptr) -> (i64, i64)
    %ok3 = func.call @is(%r3#0, %r3#1, %c1, %c9) : (i64, i64, i64, i64) -> i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    %l4 = llvm.mlir.addressof @l_blank : !llvm.ptr
    %r4:2 = func.call @word(%l4) : (!llvm.ptr) -> (i64, i64)
    %ok4 = func.call @is(%r4#0, %r4#1, %c1, %c6) : (i64, i64, i64, i64) -> i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    return %e4 : i64
  }

  func.func @test_complete_query() -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c64 = arith.constant 64 : i64
    %hch = arith.constant 104 : i8
    %null = llvm.mlir.zero : !llvm.ptr
    // Commands starting with 'h' in the registry.
    %nkg = llvm.mlir.addressof @sh_cmd_count : !llvm.ptr
    %nk = llvm.load %nkg : !llvm.ptr -> i64
    %tbl = llvm.mlir.addressof @sh_cmd_table : !llvm.ptr
    %want = scf.for %i = %c0 to %nk step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %np = llvm.getelementptr %tbl[%i, 0] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(ptr, i64, ptr, ptr)>
      %name = llvm.load %np : !llvm.ptr -> !llvm.ptr
      %b = llvm.load %name : !llvm.ptr -> i8
      %h = arith.cmpi eq, %b, %hch : i8
      %inc = arith.extui %h : i1 to i64
      %a2 = arith.addi %a, %inc : i64
      scf.yield %a2 : i64
    }
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %wh = llvm.mlir.addressof @w_h : !llvm.ptr
    %p = llvm.call @sh_complete_start(%c0, %wh, %c1, %c0, %tp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %res:2 = scf.while (%n = %c0, %bad = %c0) : (i64, i64) -> (i64, i64) {
      %t = llvm.call @pipe_get(%p, %buf, %c64, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %t, %c0 : i64
      %b = llvm.load %buf : !llvm.ptr -> i8
      %isrec = arith.cmpi eq, %t, %c1 : i64
      %ish = arith.cmpi eq, %b, %hch : i8
      %good = arith.andi %isrec, %ish : i1
      %inc = arith.select %good, %c0, %c1 : i64
      %bad2 = arith.addi %bad, %inc : i64
      %n2 = arith.addi %n, %c1 : i64
      scf.condition(%got) %n2, %bad2 : i64, i64
    } do {
    ^bb0(%n3: i64, %b3: i64):
      scf.yield %n3, %b3 : i64, i64
    }
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %t1 = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %j1 = work.join %t1
    // The loop counted the end of stream too.
    %count = arith.subi %res#0, %c1 : i64
    %ok1a = arith.cmpi eq, %count, %want : i64
    %okbad = arith.cmpi eq, %res#1, %c1 : i64
    %ok1b = arith.cmpi ugt, %want, %c2 : i64
    %ok1c = arith.andi %ok1a, %okbad : i1
    %ok1 = arith.andi %ok1c, %ok1b : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // Every command, but the reader stops after three.
    %q = llvm.call @sh_complete_start(%c0, %wh, %c0, %c0, %tp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %g = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %c0) -> (i64) : i64 {
      %t = llvm.call @pipe_get(%q, %buf, %c64, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %one = arith.cmpi eq, %t, %c1 : i64
      %inc = arith.extui %one : i1 to i64
      %a2 = arith.addi %a, %inc : i64
      scf.yield %a2 : i64
    }
    llvm.call @pipe_close_read(%q) : (!llvm.ptr) -> ()
    %t2 = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %j2 = work.join %t2
    %ok2 = arith.cmpi eq, %g, %c3 : i64
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    return %e2 : i64
  }

  // Candidates an object query for w[0, n) streams: (count, all start
  // with w).
  func.func private @objq(%w: !llvm.ptr, %n: i64) -> (i64, i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c64 = arith.constant 64 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant true
    %kobj = layout.constant @SH_COMPLETE_OBJECT
    %tp = llvm.alloca %c1 x !llvm.ptr : (i64) -> !llvm.ptr
    %buf = llvm.alloca %c64 x i8 : (i64) -> !llvm.ptr
    %lp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %p = llvm.call @sh_complete_start(%kobj, %w, %n, %c0, %tp) : (i64, !llvm.ptr, i64, i64, !llvm.ptr) -> !llvm.ptr
    %r:3 = scf.while (%k = %c0, %ok = %t, %go = %t) : (i64, i1, i1) -> (i64, i1, i1) {
      scf.condition(%go) %k, %ok, %go : i64, i1, i1
    } do {
    ^bb0(%k2: i64, %ok2: i1, %g2: i1):
      %ty = llvm.call @pipe_get(%p, %buf, %c64, %lp) : (!llvm.ptr, !llvm.ptr, i64, !llvm.ptr) -> i64
      %got = arith.cmpi sgt, %ty, %c0 : i64
      %l = llvm.load %lp : !llvm.ptr -> i64
      %long = arith.cmpi uge, %l, %n : i64
      %d = llvm.call @memcmp(%buf, %w, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %d, %z32 : i32
      %pre = arith.andi %long, %same : i1
      %t2 = arith.constant true
      %ngot = arith.xori %got, %t2 : i1
      %fine = arith.ori %ngot, %pre : i1
      %ok3 = arith.andi %ok2, %fine : i1
      %inc = arith.extui %got : i1 to i64
      %k3 = arith.addi %k2, %inc : i64
      scf.yield %k3, %ok3, %got : i64, i1, i1
    }
    llvm.call @pipe_close_read(%p) : (!llvm.ptr) -> ()
    %task = llvm.load %tp : !llvm.ptr -> !llvm.ptr
    %j = work.join %task
    return %r#0, %r#1 : i64, i1
  }

  // Ids of the store whose "0x<hex>" starts with w[0, n), by a walk over
  // every object.
  func.func private @brute(%st: !llvm.ptr, %w: !llvm.ptr, %n: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %z32 = arith.constant 0 : i32
    %t = arith.constant true
    %idp = llvm.alloca %c1 x i64 : (i64) -> !llvm.ptr
    %text = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %zero = arith.constant 48 : i8
    %xx = arith.constant 120 : i8
    llvm.store %zero, %text : i8, !llvm.ptr
    %t1 = llvm.getelementptr %text[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %xx, %t1 : i8, !llvm.ptr
    %t2 = llvm.getelementptr %text[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %r:3 = scf.while (%from = %c0, %k = %c0, %go = %t) : (i64, i64, i1) -> (i64, i64, i1) {
      scf.condition(%go) %from, %k, %go : i64, i64, i1
    } do {
    ^bb0(%f2: i64, %k2: i64, %g2: i1):
      %e = llvm.call @obj_next(%st, %f2, %idp) : (!llvm.ptr, i64, !llvm.ptr) -> i64
      %found = arith.cmpi eq, %e, %c0 : i64
      %id = llvm.load %idp : !llvm.ptr -> i64
      %h = llvm.call @fmt_u64(%t2, %c24, %id, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
      %tl = arith.addi %h, %c2 : i64
      %long = arith.cmpi uge, %tl, %n : i64
      %d = llvm.call @memcmp(%text, %w, %n) : (!llvm.ptr, !llvm.ptr, i64) -> i32
      %same = arith.cmpi eq, %d, %z32 : i32
      %m0 = arith.andi %long, %same : i1
      %m = arith.andi %m0, %found : i1
      %inc = arith.extui %m : i1 to i64
      %k3 = arith.addi %k2, %inc : i64
      %next = arith.addi %id, %c1 : i64
      scf.yield %next, %k3, %found : i64, i64, i1
    }
    return %r#1 : i64
  }

  func.func @test_complete_objects() -> i64 attributes {test.cases = "store"} {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c5 = arith.constant 5 : i64
    %c16 = arith.constant 16 : i64
    %c24 = arith.constant 24 : i64
    %c32 = arith.constant 32 : i64
    %c40 = arith.constant 40 : i64
    %null = llvm.mlir.zero : !llvm.ptr
    %st = llvm.call @store_default() : () -> !llvm.ptr
    %none = llvm.icmp "eq" %st, %null : !llvm.ptr
    cf.cond_br %none, ^skip, ^run
  ^skip:
    %why = llvm.mlir.addressof @m_nostore : !llvm.ptr
    %sk = llvm.call @t_skip(%why) : (!llvm.ptr) -> i64
    cf.br ^ret(%sk : i64)
  ^run:
    // 40 objects: consecutive ids, so a prefix of the first one's hex
    // without its last digit matches several.
    %ids = llvm.alloca %c40 x i64 : (i64) -> !llvm.ptr
    %one = llvm.alloca %c1 x i8 : (i64) -> !llvm.ptr
    scf.for %i = %c0 to %c40 step %c1 : i64 {
      %b = arith.trunci %i : i64 to i8
      llvm.store %b, %one : i8, !llvm.ptr
      %id = llvm.call @obj_create(%st, %c0, %one, %c1) : (!llvm.ptr, i64, !llvm.ptr, i64) -> i64
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      llvm.store %id, %ip : i64, !llvm.ptr
    }
    %first = llvm.load %ids : !llvm.ptr -> i64
    %made = arith.cmpi sge, %first, %c0 : i64
    %w = llvm.alloca %c32 x i8 : (i64) -> !llvm.ptr
    %zero = arith.constant 48 : i8
    %xx = arith.constant 120 : i8
    llvm.store %zero, %w : i8, !llvm.ptr
    %w1 = llvm.getelementptr %w[1] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.store %xx, %w1 : i8, !llvm.ptr
    %w2 = llvm.getelementptr %w[2] : (!llvm.ptr) -> !llvm.ptr, i8
    %h = llvm.call @fmt_u64(%w2, %c24, %first, %c16) : (!llvm.ptr, i64, i64, i64) -> i64
    %full = arith.addi %h, %c2 : i64
    // "0x" and every digit but the last (at least one digit).
    %cut0 = arith.subi %full, %c1 : i64
    %cut = arith.maxui %cut0, %c3 : i64
    %q1:2 = func.call @objq(%w, %cut) : (!llvm.ptr, i64) -> (i64, i1)
    %b1 = func.call @brute(%st, %w, %cut) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok1a = arith.cmpi eq, %q1#0, %b1 : i64
    %ok1b = arith.cmpi uge, %q1#0, %c1 : i64
    %ok1c = arith.andi %ok1a, %ok1b : i1
    %ok1d = arith.andi %ok1c, %q1#1 : i1
    %ok1 = arith.andi %ok1d, %made : i1
    %e1 = func.call @t_expect(%c0, %ok1, %c1) : (i64, i1, i64) -> i64
    // The whole id: itself (and longer ids it prefixes).
    %q2:2 = func.call @objq(%w, %full) : (!llvm.ptr, i64) -> (i64, i1)
    %b2 = func.call @brute(%st, %w, %full) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok2a = arith.cmpi eq, %q2#0, %b2 : i64
    %ok2b = arith.cmpi uge, %q2#0, %c1 : i64
    %ok2c = arith.andi %ok2a, %ok2b : i1
    %ok2 = arith.andi %ok2c, %q2#1 : i1
    %e2 = func.call @t_expect(%e1, %ok2, %c2) : (i64, i1, i64) -> i64
    // "0x": every object.
    %q3:2 = func.call @objq(%w, %c2) : (!llvm.ptr, i64) -> (i64, i1)
    %b3 = func.call @brute(%st, %w, %c2) : (!llvm.ptr, !llvm.ptr, i64) -> i64
    %ok3a = arith.cmpi eq, %q3#0, %b3 : i64
    %ok3b = arith.cmpi uge, %q3#0, %c40 : i64
    %ok3 = arith.andi %ok3a, %ok3b : i1
    %e3 = func.call @t_expect(%e2, %ok3, %c3) : (i64, i1, i64) -> i64
    // Words no id can start with.
    %wq = llvm.mlir.addressof @w_q : !llvm.ptr
    %q4:2 = func.call @objq(%wq, %c1) : (!llvm.ptr, i64) -> (i64, i1)
    %wg = llvm.mlir.addressof @w_0xg : !llvm.ptr
    %q5:2 = func.call @objq(%wg, %c3) : (!llvm.ptr, i64) -> (i64, i1)
    %z4 = arith.cmpi eq, %q4#0, %c0 : i64
    %z5 = arith.cmpi eq, %q5#0, %c0 : i64
    %ok4 = arith.andi %z4, %z5 : i1
    %e4 = func.call @t_expect(%e3, %ok4, %c4) : (i64, i1, i64) -> i64
    scf.for %i = %c0 to %c40 step %c1 : i64 {
      %ip = llvm.getelementptr %ids[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
      %id = llvm.load %ip : !llvm.ptr -> i64
      %d = llvm.call @obj_delete(%st, %id) : (!llvm.ptr, i64) -> i64
    }
    cf.br ^ret(%e4 : i64)
  ^ret(%r: i64):
    return %r : i64
  }
}
